import * as tf from '@tensorflow/tfjs-node';
import { io } from '@tensorflow/tfjs-core';
import { Injectable, Logger } from '@nestjs/common';
import { EventEmitter2 } from '@nestjs/event-emitter';
import { DatabaseService } from '../../shared/infrastructure/database/database.service';

// Quantos animes "não assistidos" usamos por usuário para ensinar a rede o que NÃO recomendar.
// Negative sampling: sem exemplos negativos, a rede aprenderia a dar score 1 para tudo.
const NEGATIVES_PER_USER = 20;

// Quantos usuários processamos por vez — controla o uso de memória.
// 100 usuários × ~30 pares cada = ~3.000 pares por batch (~50MB de tensor).
// Aumentar esse valor acelera o treino mas consome mais RAM.
const USER_BATCH_SIZE = 100;

// Quantas vezes o modelo vê cada batch durante o treino.
// Mais epochs = modelo aprende melhor por batch, mas pode overfittar.
const EPOCHS_PER_BATCH = 5;

// Quantos usuários amostrar para treinar o classificador de clusters.
// Não precisamos de todos — 5.000 já é suficiente para aprender a distribuição.
const CLUSTER_SAMPLE_SIZE = 5000;

// Epochs do classificador de clusters — rede menor, converge mais rápido.
const CLUSTER_EPOCHS = 10;

// Não usado diretamente aqui, mas documenta a constante simétrica do service de recomendação.
const TOP_CLUSTERS_PER_USER = 5;

@Injectable()
export class TrainingModelService {
  private readonly logger = new Logger(TrainingModelService.name);

  // Flag para evitar dois treinos simultâneos (o treino é pesado e stateful).
  isTraining = false;

  constructor(
    private readonly databaseService: DatabaseService,
    private readonly eventEmitter: EventEmitter2,
  ) {}

  /**
   * Ponto de entrada do treinamento completo.
   * Executa em sequência:
   * 1. Modelo principal — classificação binária (gostou / não gostou)
   * 2. Classificador de clusters — aprende quais grupos de animes cada perfil de usuário prefere
   *
   * O EventEmitter notifica o controller via SSE para atualizar os gráficos no frontend.
   */
  async train(): Promise<void> {
    if (this.isTraining) return;
    this.isTraining = true;

    try {
      const { animeVectorMap, userIds, allAnimeIds } =
        await this.loadBaseData();

      // dimensions = tamanho do vetor de um anime (todos têm o mesmo tamanho após o seed).
      // O input da rede é dimensions * 2 porque concatenamos userVector + animeVector.
      const dimensions = animeVectorMap.values().next().value.length;
      const model = this.createModel(dimensions * 2);

      await this.trainIncrementally(
        model,
        userIds,
        allAnimeIds,
        animeVectorMap,
        dimensions,
      );
      await this.saveModel(model);
      model.dispose(); // libera memória antes de treinar o próximo modelo

      // Treina o classificador de clusters com os mesmos dados base.
      // Depende dos clusters criados pelo AnimeClusterSeeder no seed.
      await this.trainClusterClassifier(userIds, animeVectorMap, dimensions);

      this.eventEmitter.emit('training.done');
      this.logger.log('Treino concluído e modelo salvo.');
    } finally {
      this.isTraining = false;
    }
  }

  /**
   * Carrega os dados que ficam em memória durante todo o treino:
   * - animeVectorMap: Map<animeId, vector> para acesso O(1) ao vetor de qualquer anime
   * - userIds: apenas usuários com pelo menos um rating >= 7 (outros não têm perfil útil)
   * - allAnimeIds: usado para sortear os exemplos negativos
   */
  private async loadBaseData() {
    const animes = await this.databaseService.anime.findMany({
      where: { vector: { isEmpty: false } },
      select: { id: true, vector: true },
    });

    const animeVectorMap = new Map(animes.map((a) => [a.id, a.vector]));

    const users = await this.databaseService.user.findMany({
      select: { id: true },
      where: { ratings: { some: { rating: { gte: 7 } } } },
    });

    this.logger.log(`Animes: ${animes.length} | Usuários: ${users.length}`);

    return {
      animeVectorMap,
      userIds: users.map((u) => u.id),
      allAnimeIds: animes.map((a) => a.id),
    };
  }

  /**
   * Cria a arquitetura do modelo principal.
   *
   * É uma rede de classificação binária:
   * - Entrada: vetor do usuário concatenado com vetor do anime (dimensions * 2)
   * - Saída: um número entre 0 e 1 (probabilidade de o usuário gostar do anime)
   *
   * Arquitetura: 128 → 64 → 32 → 1
   * - ReLU nas camadas ocultas: aprende relações não-lineares entre os vetores
   * - Sigmoid na saída: mapeia para [0, 1] interpretável como probabilidade
   * - Adam com lr=0.001: otimizador adaptativo, bom para treino incremental
   * - binaryCrossentropy: loss correta para classificação binária (labels 0 ou 1)
   */
  private createModel(inputDimension: number): tf.Sequential {
    const model = tf.sequential();
    model.add(
      tf.layers.dense({
        inputShape: [inputDimension],
        units: 128,
        activation: 'relu',
      }),
    );
    model.add(tf.layers.dense({ units: 64, activation: 'relu' }));
    model.add(tf.layers.dense({ units: 32, activation: 'relu' }));
    model.add(tf.layers.dense({ units: 1, activation: 'sigmoid' }));
    model.compile({
      optimizer: tf.train.adam(0.001),
      loss: 'binaryCrossentropy',
      metrics: ['accuracy'],
    });
    return model;
  }

  /**
   * Treina o modelo incrementalmente — um batch de usuários por vez.
   *
   * Por que incremental?
   * Com ~69k usuários, montar todos os pares de treino de uma vez esgotaria a RAM.
   * Processando USER_BATCH_SIZE usuários por vez, o consumo de memória é controlado:
   * os tensores são criados, usados e descartados a cada iteração.
   *
   * O modelo acumula o aprendizado entre os batches — é o mesmo objeto `model`
   * sendo atualizado progressivamente, não reiniciado.
   */
  private async trainIncrementally(
    model: tf.Sequential,
    userIds: number[],
    allAnimeIds: number[],
    animeVectorMap: Map<number, number[]>,
    dimensions: number,
  ): Promise<void> {
    const totalBatches = Math.ceil(userIds.length / USER_BATCH_SIZE);

    for (let i = 0; i < userIds.length; i += USER_BATCH_SIZE) {
      const batchIds = userIds.slice(i, i + USER_BATCH_SIZE);
      const batchNumber = i / USER_BATCH_SIZE + 1;

      const { inputs, labels } = await this.buildBatchData(
        batchIds,
        allAnimeIds,
        animeVectorMap,
        dimensions,
      );
      if (inputs.length === 0) continue;

      // Converte arrays JS para tensores TensorFlow.
      // xs: shape [numPares, dimensions*2]
      // ys: shape [numPares, 1] — label 0 ou 1
      const xs = tf.tensor2d(inputs);
      const ys = tf.tensor2d(labels, [labels.length, 1]);

      await model.fit(xs, ys, {
        epochs: EPOCHS_PER_BATCH,
        batchSize: 32,
        shuffle: true,
        verbose: 0,
        callbacks: {
          onEpochEnd: (_epoch, logs) => {
            // Emite o progresso via EventEmitter → Controller → SSE → frontend.
            // O frontend usa esses dados para atualizar os gráficos em tempo real.
            this.eventEmitter.emit('training.progress', {
              batch: batchNumber,
              totalBatches,
              epoch: _epoch + 1,
              loss: Number(logs.loss.toFixed(4)),
              acc: Number(logs.acc.toFixed(4)),
            });
          },
        },
      });

      // Descarta os tensores imediatamente após o treino do batch.
      // Tensores TF.js alocam memória no backend nativo (C++) e não são
      // liberados pelo garbage collector do Node.js automaticamente.
      xs.dispose();
      ys.dispose();
    }
  }

  /**
   * Treina o classificador de clusters (segundo modelo).
   *
   * Objetivo: dado o perfil do usuário (userVector), prever quais clusters
   * de animes ele prefere — sem precisar rodar o modelo principal em tudo.
   *
   * Arquitetura: input(dimensions) → 64 → 32 → numClusters (softmax)
   * - Entrada: apenas o userVector (não concatena com anime)
   * - Saída: distribuição de probabilidade sobre os N clusters
   * - softmax: garante que as probabilidades somem 1
   * - categoricalCrossentropy: loss para classificação multi-classe
   *
   * Labels (soft labels):
   * Em vez de um label hard (cluster = 7), usamos a distribuição real dos clusters
   * dos animes que o usuário curtiu. Se ele gostou de 3 animes do cluster 7 e 2 do
   * cluster 12, o label é [0, 0, ..., 0.6, ..., 0.4, ...].
   * Isso permite que o modelo aprenda preferências parciais por múltiplos clusters.
   */
  private async trainClusterClassifier(
    userIds: number[],
    animeVectorMap: Map<number, number[]>,
    dimensions: number,
  ): Promise<void> {
    const numClusters = await this.databaseService.animeCluster.count();

    if (numClusters === 0) {
      this.logger.warn(
        'Nenhum cluster encontrado. Execute o seed antes de treinar.',
      );
      return;
    }

    this.logger.log(
      `Treinando classificador de clusters (${numClusters} clusters)...`,
    );

    // Mapa de animeId → clusterId para construir os soft labels.
    const animeClusterEntries = await this.databaseService.anime.findMany({
      where: { clusterId: { not: null }, vector: { isEmpty: false } },
      select: { id: true, clusterId: true },
    });
    const animeClusterMap = new Map(
      animeClusterEntries.map((a) => [a.id, a.clusterId]),
    );

    // Amostra aleatória de usuários — não precisamos de todos para treinar o classificador.
    const sampledIds = [...userIds]
      .sort(() => Math.random() - 0.5)
      .slice(0, CLUSTER_SAMPLE_SIZE);

    const users = await this.databaseService.user.findMany({
      where: { id: { in: sampledIds } },
      select: { ratings: { select: { animeId: true, rating: true } } },
    });

    const inputs: number[][] = [];
    const labels: number[][] = [];

    for (const user of users) {
      const positiveIds = user.ratings
        .filter((r) => r.rating >= 7)
        .map((r) => r.animeId);
      if (positiveIds.length === 0) continue;

      const userVector = this.calcUserVector(
        positiveIds,
        animeVectorMap,
        dimensions,
      );

      // Conta quantos dos animes curtidos pertencem a cada cluster.
      const clusterCounts = new Array(numClusters).fill(0);
      for (const animeId of positiveIds) {
        const clusterId = animeClusterMap.get(animeId);
        if (clusterId !== null && clusterId !== undefined) {
          clusterCounts[clusterId]++;
        }
      }

      const total = clusterCounts.reduce((s, v) => s + v, 0);
      if (total === 0) continue;

      // Normaliza a contagem para uma distribuição de probabilidade (soft label).
      // Ex: [3, 0, 2, ...] com total=5 → [0.6, 0, 0.4, ...]
      const softLabel = clusterCounts.map((v) => v / total);

      inputs.push(userVector);
      labels.push(softLabel);
    }

    if (inputs.length === 0) {
      this.logger.warn(
        'Sem dados suficientes para treinar o classificador de clusters.',
      );
      return;
    }

    this.logger.log(`Treinando com ${inputs.length} usuários...`);

    const clusterModel = tf.sequential();
    clusterModel.add(
      tf.layers.dense({
        inputShape: [dimensions],
        units: 64,
        activation: 'relu',
      }),
    );
    clusterModel.add(tf.layers.dense({ units: 32, activation: 'relu' }));
    // Softmax na saída: cada neurônio representa a probabilidade de preferência
    // pelo cluster correspondente. Os valores somam 1.
    clusterModel.add(
      tf.layers.dense({ units: numClusters, activation: 'softmax' }),
    );
    clusterModel.compile({
      optimizer: tf.train.adam(0.001),
      loss: 'categoricalCrossentropy',
      metrics: ['accuracy'],
    });

    const xs = tf.tensor2d(inputs);
    const ys = tf.tensor2d(labels);

    await clusterModel.fit(xs, ys, {
      epochs: CLUSTER_EPOCHS,
      batchSize: 64,
      shuffle: true,
      verbose: 0,
      callbacks: {
        onEpochEnd: (epoch, logs) => {
          this.logger.log(
            `Cluster classifier epoch ${epoch + 1}/${CLUSTER_EPOCHS} — loss: ${logs.loss.toFixed(4)}`,
          );
        },
      },
    });

    xs.dispose();
    ys.dispose();

    await this.saveClusterModel(clusterModel, numClusters);
    clusterModel.dispose();

    this.logger.log('Classificador de clusters salvo.');
  }

  /**
   * Monta os pares de treino para um batch de usuários.
   *
   * Para cada usuário, gera:
   * - Exemplos positivos (label=1): [userVector + animeVector] para cada anime curtido (nota >= 7)
   * - Exemplos negativos (label=0): [userVector + animeVector] para N animes aleatórios não assistidos
   *
   * O balanceamento positivo/negativo é importante:
   * - Sem negativos: a rede aprende a dar score 1 para tudo
   * - Sem positivos: a rede aprende a dar score 0 para tudo
   * - Com NEGATIVES_PER_USER=20 por usuário, a proporção fica ~1:20 (positivo:negativo)
   */
  private async buildBatchData(
    userIds: number[],
    allAnimeIds: number[],
    animeVectorMap: Map<number, number[]>,
    dimensions: number,
  ): Promise<{ inputs: number[][]; labels: number[] }> {
    const inputs: number[][] = [];
    const labels: number[] = [];

    const users = await this.databaseService.user.findMany({
      where: { id: { in: userIds } },
      select: { ratings: { select: { animeId: true, rating: true } } },
    });

    for (const user of users) {
      // Set para verificação O(1) — evita que animes assistidos sejam negativos.
      const watchedIds = new Set(user.ratings.map((r) => r.animeId));
      const positiveIds = user.ratings
        .filter((r) => r.rating >= 7)
        .map((r) => r.animeId);
      if (positiveIds.length === 0) continue;

      // userVector = média dos vetores dos animes bem avaliados.
      // Representa o perfil de gosto do usuário.
      const userVector = this.calcUserVector(
        positiveIds,
        animeVectorMap,
        dimensions,
      );

      // Exemplos positivos: o usuário gostou desse anime → label 1
      for (const animeId of positiveIds) {
        const animeVector = animeVectorMap.get(animeId);
        if (!animeVector) continue;
        inputs.push([...userVector, ...animeVector]);
        labels.push(1);
      }

      // Exemplos negativos: animes que o usuário nunca assistiu → label 0
      // Embaralha todos os animes não assistidos e pega os N primeiros.
      const negatives = allAnimeIds
        .filter((id) => !watchedIds.has(id))
        .sort(() => Math.random() - 0.5)
        .slice(0, NEGATIVES_PER_USER);

      for (const animeId of negatives) {
        const animeVector = animeVectorMap.get(animeId);
        if (!animeVector) continue;
        inputs.push([...userVector, ...animeVector]);
        labels.push(0);
      }
    }

    return { inputs, labels };
  }

  /**
   * Serializa e salva o modelo principal no banco de dados.
   *
   * O TensorFlow.js usa um IOHandler customizado para interceptar o save:
   * em vez de gravar em disco, capturamos os artifacts (topologia + pesos)
   * e os armazenamos no PostgreSQL como JSON + Bytes.
   *
   * Isso permite carregar o modelo em qualquer instância da aplicação
   * sem dependência de sistema de arquivos.
   */
  private async saveModel(model: tf.Sequential): Promise<void> {
    let savedArtifacts: io.ModelArtifacts;

    await model.save(
      io.withSaveHandler(async (artifacts) => {
        savedArtifacts = artifacts;
        return {
          modelArtifactsInfo: {
            dateSaved: new Date(),
            modelTopologyType: 'JSON',
          },
        };
      }),
    );

    await this.databaseService.trainedModel.create({
      data: {
        modelJson: {
          modelTopology: savedArtifacts.modelTopology,
          weightSpecs: savedArtifacts.weightSpecs,
        } as object,
        weights: Buffer.from(savedArtifacts.weightData as ArrayBuffer),
      },
    });
  }

  // Mesma lógica de saveModel(), mas para o classificador de clusters.
  // Armazena também o numClusters para validação ao carregar.
  private async saveClusterModel(
    model: tf.Sequential,
    numClusters: number,
  ): Promise<void> {
    let savedArtifacts: io.ModelArtifacts;

    await model.save(
      io.withSaveHandler(async (artifacts) => {
        savedArtifacts = artifacts;
        return {
          modelArtifactsInfo: {
            dateSaved: new Date(),
            modelTopologyType: 'JSON',
          },
        };
      }),
    );

    await this.databaseService.clusterModel.create({
      data: {
        modelJson: {
          modelTopology: savedArtifacts.modelTopology,
          weightSpecs: savedArtifacts.weightSpecs,
        } as object,
        weights: Buffer.from(savedArtifacts.weightData as ArrayBuffer),
        numClusters,
      },
    });
  }

  /**
   * Calcula o vetor do usuário como a média aritmética posição a posição
   * dos vetores dos animes que ele avaliou com nota >= 7.
   *
   * Intuição: se o usuário gosta de animes de Action e Adventure,
   * as dimensões correspondentes a esses gêneros ficam altas no userVector.
   * O modelo aprende a associar esse padrão com recomendações positivas.
   */
  private calcUserVector(
    animeIds: number[],
    animeVectorMap: Map<number, number[]>,
    dimensions: number,
  ): number[] {
    const vectors = animeIds
      .map((id) => animeVectorMap.get(id))
      .filter(Boolean);
    if (vectors.length === 0) return new Array(dimensions).fill(0);
    return vectors[0].map(
      (_, i) => vectors.reduce((sum, v) => sum + v[i], 0) / vectors.length,
    );
  }
}

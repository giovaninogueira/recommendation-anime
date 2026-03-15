import * as tf from '@tensorflow/tfjs-node';
import { io } from '@tensorflow/tfjs-core';
import { Command, CommandRunner } from 'nest-commander';
import { DatabaseService } from '../../shared/infrastructure/database/database.service';
import { Logger } from '@nestjs/common';

// quantos animes "não assistidos" usamos por usuário para ensinar a rede o que NÃO recomendar
const NEGATIVES_PER_USER = 20;

// quantos usuários processamos por vez — controla o uso de memória
// 100 usuários × ~30 pares cada = ~3000 pares por batch (~50MB de tensor)
const USER_BATCH_SIZE = 100;

// quantas vezes o modelo vê cada batch durante o treino
const EPOCHS_PER_BATCH = 5;

@Command({
  name: 'training-model',
  description: 'Train a machine learning model',
})
export class TrainingModelCommand extends CommandRunner {
  private readonly logger: Logger = new Logger(TrainingModelCommand.name);

  constructor(private readonly databaseService: DatabaseService) {
    super();
  }

  async run(): Promise<void> {
    // passo 1: carrega animes e IDs dos usuários do banco
    const { animeVectorMap, userIds, allAnimeIds } = await this.loadBaseData();

    // tamanho do vetor de um anime (todos têm o mesmo tamanho)
    const dimensions = animeVectorMap.values().next().value.length;

    // passo 2: cria a rede neural com o tamanho correto de entrada
    // input = vetorUsuário + vetorAnime → dimensions * 2
    const model = this.createModel(dimensions * 2);

    // passo 3: treina incrementalmente — um batch de usuários por vez
    // nunca acumula todos os dados na memória ao mesmo tempo
    await this.trainIncrementally(
      model,
      userIds,
      allAnimeIds,
      animeVectorMap,
      dimensions,
    );

    // passo 4: salva o modelo treinado no banco
    await this.saveModel(model);

    this.logger.log('Treino concluído e modelo salvo.');
  }

  // carrega os dados base necessários para o treino
  private async loadBaseData() {
    // busca todos os animes que já têm vetor calculado
    // o vetor é a representação numérica do anime (genres, type, rating, episodes)
    const animes = await this.databaseService.anime.findMany({
      where: { vector: { isEmpty: false } },
      select: { id: true, vector: true },
    });

    // cria um Map para acessar o vetor de qualquer anime pelo id em O(1)
    // em vez de fazer .find() toda vez
    const animeVectorMap = new Map(animes.map((a) => [a.id, a.vector]));

    // busca apenas usuários que têm pelo menos um anime bem avaliado (>= 7)
    // usuários sem boas avaliações não têm perfil útil para treino
    const users = await this.databaseService.user.findMany({
      select: { id: true },
      where: { ratings: { some: { rating: { gte: 7 } } } },
    });

    this.logger.log(`Animes carregados: ${animes.length}`);
    this.logger.log(`Usuários selecionados: ${users.length}`);

    return {
      animeVectorMap,
      userIds: users.map((u) => u.id),
      allAnimeIds: animes.map((a) => a.id),
    };
  }

  // cria a arquitetura da rede neural
  // é uma rede de classificação binária: gostou (1) ou não (0)
  private createModel(inputDimension: number): tf.Sequential {
    const model = tf.sequential();

    // camada 1: extrai padrões complexos do input
    model.add(
      tf.layers.dense({
        inputShape: [inputDimension],
        units: 128,
        activation: 'relu',
      }),
    );

    // camada 2: refina os padrões aprendidos
    model.add(tf.layers.dense({ units: 64, activation: 'relu' }));

    // camada 3: comprime para representação mais abstrata
    model.add(tf.layers.dense({ units: 32, activation: 'relu' }));

    // saída: um número entre 0 e 1 (probabilidade de gostar do anime)
    model.add(tf.layers.dense({ units: 1, activation: 'sigmoid' }));

    // binaryCrossentropy é a loss correta para classificação binária (0 ou 1)
    model.compile({
      optimizer: tf.train.adam(0.001),
      loss: 'binaryCrossentropy',
      metrics: ['accuracy'],
    });

    this.logger.log(`Modelo criado — input: ${inputDimension} dimensões`);

    return model;
  }

  // treina o modelo um batch de usuários por vez
  // a memória usada em qualquer momento é só a do batch atual (~50MB)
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

      // monta os pares de treino apenas para os usuários deste batch
      const { inputs, labels } = await this.buildBatchData(
        batchIds,
        allAnimeIds,
        animeVectorMap,
        dimensions,
      );

      if (inputs.length === 0) continue;

      // converte arrays JS para tensores do TensorFlow
      const xs = tf.tensor2d(inputs);
      const ys = tf.tensor2d(labels, [labels.length, 1]);

      this.logger.log(
        `Batch ${batchNumber}/${totalBatches} — ${inputs.length} pares`,
      );

      // treina o modelo com os dados deste batch
      // verbose: 1 faz o TF.js imprimir loss e accuracy em tempo real por epoch
      await model.fit(xs, ys, {
        epochs: EPOCHS_PER_BATCH,
        batchSize: 32,
        shuffle: true,
        verbose: 1,
      });

      xs.dispose();
      ys.dispose();
    }
  }

  // monta os pares de treino para um batch de usuários
  // retorna inputs (vetorUsuário + vetorAnime) e labels (1 ou 0)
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
      select: {
        ratings: { select: { animeId: true, rating: true } },
      },
    });

    for (const user of users) {
      // todos os animes que o usuário assistiu (não podem ser negativos)
      const watchedIds = new Set(user.ratings.map((r) => r.animeId));

      // animes avaliados com nota alta — exemplos positivos (label = 1)
      const positiveIds = user.ratings
        .filter((r) => r.rating >= 7)
        .map((r) => r.animeId);

      if (positiveIds.length === 0) continue;

      // vetor do usuário = média dos vetores dos animes que ele gostou
      // representa o "gosto médio" do usuário no espaço vetorial
      const userVector = this.calcUserVector(
        positiveIds,
        animeVectorMap,
        dimensions,
      );

      // exemplos positivos: o usuário gostou → label 1
      for (const animeId of positiveIds) {
        const animeVector = animeVectorMap.get(animeId);
        if (!animeVector) continue;
        inputs.push([...userVector, ...animeVector]);
        labels.push(1);
      }

      // exemplos negativos: animes aleatórios não assistidos → label 0
      // ensinamos a rede o que NÃO recomendar
      const negatives = allAnimeIds
        .filter((id) => !watchedIds.has(id)) // só os que não assistiu
        .sort(() => Math.random() - 0.5) // embaralha aleatoriamente
        .slice(0, NEGATIVES_PER_USER); // pega N aleatórios

      for (const animeId of negatives) {
        const animeVector = animeVectorMap.get(animeId);
        if (!animeVector) continue;
        inputs.push([...userVector, ...animeVector]);
        labels.push(0);
      }
    }

    return { inputs, labels };
  }

  // salva o modelo treinado no banco de dados
  // o TF.js serializa em modelJson (arquitetura) + weights (pesos binários)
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
        modelJson: savedArtifacts.modelTopology as object,
        weights: Buffer.from(savedArtifacts.weightData as ArrayBuffer),
      },
    });

    this.logger.log('Modelo salvo no banco.');
  }

  // calcula o vetor médio do usuário a partir dos animes que ele gostou
  // ex: gostou de [Action, Thriller] e [Action, Romance]
  //     → vetor médio representa "gosta de Action com outros gêneros"
  private calcUserVector(
    animeIds: number[],
    animeVectorMap: Map<number, number[]>,
    dimensions: number,
  ): number[] {
    const vectors = animeIds
      .map((id) => animeVectorMap.get(id))
      .filter(Boolean);

    if (vectors.length === 0) return new Array(dimensions).fill(0);

    // para cada posição do vetor, calcula a média entre todos os animes
    return vectors[0].map(
      (_, i) => vectors.reduce((sum, v) => sum + v[i], 0) / vectors.length,
    );
  }
}

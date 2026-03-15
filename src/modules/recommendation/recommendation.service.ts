import * as tf from '@tensorflow/tfjs-node';
import { io } from '@tensorflow/tfjs-core';
import { Injectable } from '@nestjs/common';
import { DatabaseService } from '../../shared/infrastructure/database/database.service';

// Quantos clusters o classificador seleciona para o estágio 1 da inferência.
// Com 20 clusters totais e TOP_CLUSTERS = 5, avaliamos ~25% dos animes
// em vez de 100% — redução significativa no custo computacional.
const TOP_CLUSTERS = 5;

@Injectable()
export class RecommendationService {
  constructor(private readonly db: DatabaseService) {}

  async createUser(name: string) {
    // Mantém o id sequencial manualmente para compatibilidade com os ids
    // do rating.csv, que já chegam numerados no dataset original.
    const agg = await this.db.user.aggregate({ _max: { id: true } });
    const nextId = (agg._max.id ?? 0) + 1;
    return this.db.user.create({ data: { id: nextId, name } });
  }

  async searchAnimes(query: string) {
    return this.db.anime.findMany({
      where: { name: { contains: query, mode: 'insensitive' } },
      select: { id: true, name: true, genres: true },
      take: 10,
    });
  }

  /**
   * Pipeline de recomendação em 3 estágios:
   *
   * 1. Calcula o userVector — representação numérica do gosto do usuário
   * 2. Usa o classificador de clusters para selecionar os clusters mais relevantes
   *    (filtra de ~12k para ~3k candidatos sem rodar o modelo pesado)
   * 3. Roda o modelo principal apenas nos candidatos filtrados e retorna o top 15
   */
  async predict(watchedAnimes: { animeId: number; rating: number }[]) {
    const watchedIds = watchedAnimes.map((a) => a.animeId);

    // Busca apenas os vetores dos animes que o usuário já assistiu.
    // Não precisamos de todos os 12k animes aqui — só os que ele informou,
    // pois são esses que definem o perfil (userVector).
    const watchedAnimeData = await this.db.anime.findMany({
      where: { id: { in: watchedIds }, vector: { isEmpty: false } },
      select: { id: true, vector: true },
    });

    const animeMap = new Map(watchedAnimeData.map((a) => [a.id, a]));

    // Só animes com nota >= 7 entram no cálculo do perfil.
    // Animes mal avaliados não representam o gosto do usuário.
    const highRated = watchedAnimes.filter((a) => a.rating >= 7);
    const srcVectors = highRated
      .map((a) => animeMap.get(a.animeId)?.vector)
      .filter(Boolean);

    // Sem animes bem avaliados não há como calcular o perfil do usuário.
    if (srcVectors.length === 0) return [];

    const dimensions = srcVectors[0].length;

    // userVector = média aritmética posição a posição dos vetores dos animes curtidos.
    // Representa o "centro de gravidade" do gosto do usuário no espaço vetorial.
    // Ex: se o usuário gosta de Action e Adventure, essas dimensões ficam altas.
    const userVector = srcVectors[0].map(
      (_, i) => srcVectors.reduce((s, v) => s + v[i], 0) / srcVectors.length,
    );

    // ESTÁGIO 1: classificador de clusters
    // Identifica os TOP_CLUSTERS grupos de animes mais compatíveis com o perfil do usuário.
    // Isso evita rodar o modelo principal em todos os 12k animes.
    const candidateClusterIds = await this.selectClusters(userVector);

    // ESTÁGIO 2: busca somente os animes dos clusters selecionados
    // excluindo o que o usuário já assistiu.
    const candidates = await this.db.anime.findMany({
      where: {
        vector: { isEmpty: false },
        id: { notIn: watchedIds },
        // Se não houver ClusterModel treinado ainda, candidateClusterIds
        // vem vazio e esse filtro é omitido — fallback para todos os animes.
        ...(candidateClusterIds.length > 0
          ? { clusterId: { in: candidateClusterIds } }
          : {}),
      },
      select: {
        id: true,
        name: true,
        genres: true,
        type: true,
        rating: true,
        vector: true,
      },
    });

    if (candidates.length === 0) return [];

    // ESTÁGIO 3: modelo principal
    // Monta um tensor com [userVector + animeVector] para cada candidato
    // e roda tudo de uma vez (batch inference no TensorFlow.js).
    // O resultado é um score entre 0 e 1 — probabilidade de o usuário gostar.
    const model = await this.loadModel();
    const inputs = candidates.map((a) => [...userVector, ...a.vector]);
    const xs = tf.tensor2d(inputs);
    const predTensor = model.predict(xs) as tf.Tensor;
    const scores = predTensor.dataSync();

    // Libera memória do TensorFlow — tensores não são coletados pelo GC do Node.
    xs.dispose();
    predTensor.dispose();
    model.dispose();

    return candidates
      .map((a, i) => ({
        id: a.id,
        name: a.name,
        genres: a.genres,
        type: a.type,
        rating: a.rating,
        score: scores[i],
      }))
      .sort((a, b) => b.score - a.score)
      .slice(0, 15);
  }

  /**
   * Estágio 1 da inferência: seleciona quais clusters são mais relevantes para o usuário.
   *
   * O ClusterModel é uma rede neural pequena (treinada junto com o modelo principal)
   * que aprendeu a mapear userVector → distribuição de probabilidade sobre os clusters.
   *
   * Retorna os índices dos TOP_CLUSTERS clusters com maior probabilidade.
   * Se não houver ClusterModel salvo, retorna array vazio (fallback sem filtragem).
   */
  private async selectClusters(userVector: number[]): Promise<number[]> {
    const clusterModel = await this.loadClusterModel();
    if (!clusterModel) return [];

    // Transforma o userVector em tensor e obtém as probabilidades por cluster.
    // A saída tem shape [1, numClusters] com valores somando 1 (softmax).
    const userTensor = tf.tensor2d([userVector]);
    const scoresTensor = clusterModel.predict(userTensor) as tf.Tensor;
    const scores = Array.from(scoresTensor.dataSync());

    userTensor.dispose();
    scoresTensor.dispose();
    clusterModel.dispose();

    // Ordena os clusters pelo score e retorna os TOP_CLUSTERS índices.
    return scores
      .map((score, idx) => ({ score, idx }))
      .sort((a, b) => b.score - a.score)
      .slice(0, TOP_CLUSTERS)
      .map((item) => item.idx);
  }

  /**
   * Carrega o modelo principal (classificador binário) do banco de dados.
   *
   * O TensorFlow.js serializa o modelo em duas partes:
   * - modelTopology: arquitetura JSON (camadas, shapes, ativações)
   * - weightSpecs + weightData: pesos numéricos em formato binário
   *
   * O IOHandler customizado permite carregar essas partes diretamente
   * de variáveis em memória, sem precisar de arquivos no disco.
   */
  private async loadModel(): Promise<tf.LayersModel> {
    const trained = await this.db.trainedModel.findFirst({
      orderBy: { trainedAt: 'desc' },
    });

    if (!trained)
      throw new Error('Nenhum modelo treinado encontrado no banco.');

    const json = trained.modelJson as any;
    const modelTopology: object = json.modelTopology ?? json;
    const weightSpecs: io.WeightsManifestEntry[] | undefined = json.weightSpecs;

    if (!weightSpecs) {
      throw new Error(
        'Modelo salvo em formato antigo (sem weightSpecs). Treine novamente.',
      );
    }

    // O Prisma retorna Bytes como Buffer do Node.
    // Precisamos do ArrayBuffer puro para o TensorFlow.js.
    const buf = trained.weights;
    const weightData = buf.buffer.slice(
      buf.byteOffset,
      buf.byteOffset + buf.byteLength,
    );

    const handler: io.IOHandler = {
      load: async () => ({ modelTopology, weightSpecs, weightData }),
    };

    return tf.loadLayersModel(handler);
  }

  /**
   * Carrega o classificador de clusters do banco de dados.
   * Mesma lógica de desserialização do loadModel().
   * Retorna null se não houver ClusterModel salvo — o sistema funciona
   * sem ele, mas avaliará todos os animes (sem a otimização de clusters).
   */
  private async loadClusterModel(): Promise<tf.LayersModel | null> {
    const trained = await this.db.clusterModel.findFirst({
      orderBy: { trainedAt: 'desc' },
    });

    if (!trained) return null;

    const json = trained.modelJson as any;
    const modelTopology: object = json.modelTopology ?? json;
    const weightSpecs: io.WeightsManifestEntry[] | undefined = json.weightSpecs;

    if (!weightSpecs) return null;

    const buf = trained.weights;
    const weightData = buf.buffer.slice(
      buf.byteOffset,
      buf.byteOffset + buf.byteLength,
    );

    const handler: io.IOHandler = {
      load: async () => ({ modelTopology, weightSpecs, weightData }),
    };

    return tf.loadLayersModel(handler);
  }
}

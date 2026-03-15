import { PrismaClient } from '../../../src/shared/infrastructure/database/models';

// Número de clusters para o K-Means.
// Com 12k animes e 20 clusters, cada cluster tem ~600 animes em média.
// Na inferência, selecionamos TOP_CLUSTERS=5 clusters → ~3k candidatos (25% do total).
// Aumentar esse número cria grupos mais específicos, mas reduz menos os candidatos.
const NUM_CLUSTERS = 20;

// Número máximo de iterações do K-Means.
// Na prática costuma convergir antes — o loop para quando nenhum anime muda de cluster.
const MAX_ITERATIONS = 50;

export class AnimeClusterSeeder {
  constructor(private readonly prisma: PrismaClient) {}

  async run(): Promise<void> {
    console.log('Iniciando clusterização K-Means dos animes...');

    // Carrega apenas os vetores — não precisamos dos outros campos do anime aqui.
    const animes = await this.prisma.anime.findMany({
      where: { vector: { isEmpty: false } },
      select: { id: true, vector: true },
    });

    if (animes.length === 0) {
      console.log(
        'Nenhum anime com vetor encontrado. Pule o anime-vector seeder primeiro.',
      );
      return;
    }

    const vectors = animes.map((a) => a.vector);

    // Executa K-Means e recebe:
    // - centroids: vetor representativo de cada cluster (ponto médio)
    // - assignments: para cada anime, o índice do cluster ao qual pertence
    const { centroids, assignments } = this.kMeans(vectors, NUM_CLUSTERS);

    // Recria os clusters (apaga os anteriores para garantir consistência).
    await this.prisma.animeCluster.deleteMany();

    for (let i = 0; i < NUM_CLUSTERS; i++) {
      await this.prisma.animeCluster.create({
        data: { id: i, centroid: centroids[i] },
      });
    }

    // Atualiza cada anime com o ID do cluster ao qual foi atribuído.
    // Feito em batches para não estourar o limite de conexões simultâneas.
    const BATCH_SIZE = 500;
    for (let i = 0; i < animes.length; i += BATCH_SIZE) {
      const batch = animes.slice(i, i + BATCH_SIZE);
      await Promise.all(
        batch.map((anime, j) =>
          this.prisma.anime.update({
            where: { id: anime.id },
            data: { clusterId: assignments[i + j] },
          }),
        ),
      );
      console.log(
        `Clusters atribuídos: ${Math.min(i + BATCH_SIZE, animes.length)}/${animes.length}`,
      );
    }

    // Exibe quantos animes ficaram em cada cluster — útil para verificar
    // se a distribuição está balanceada ou se algum cluster ficou vazio.
    const distribution = new Array(NUM_CLUSTERS).fill(0);
    assignments.forEach((c) => distribution[c]++);
    console.log('Distribuição por cluster:', distribution);
    console.log('Clusterização concluída.');
  }

  /**
   * Algoritmo K-Means clássico.
   *
   * Ideia: agrupa os N vetores em K grupos de forma que vetores similares
   * (próximos no espaço vetorial) fiquem no mesmo grupo.
   *
   * Passos:
   * 1. Inicializa K centroides com K animes aleatórios
   * 2. Para cada anime, calcula a distância para todos os centroides
   *    e atribui ao centroide mais próximo
   * 3. Recalcula cada centroide como a média dos animes atribuídos a ele
   * 4. Repete até nenhum anime mudar de cluster (convergência) ou MAX_ITERATIONS
   *
   * Por que distância euclidiana ao quadrado (euclideanDistanceSq)?
   * Para comparação relativa de distâncias, a raiz quadrada é desnecessária.
   * Evita uma operação cara em cada uma das ~240k comparações por iteração.
   */
  private kMeans(
    vectors: number[][],
    k: number,
  ): { centroids: number[][]; assignments: number[] } {
    const n = vectors.length;
    const dims = vectors[0].length;

    // Inicialização aleatória: escolhe K animes como centroides iniciais.
    // Evita inicializar com zeros que poderia criar clusters degenerados.
    const shuffledIndices = Array.from({ length: n }, (_, i) => i).sort(
      () => Math.random() - 0.5,
    );
    const centroids = shuffledIndices.slice(0, k).map((i) => [...vectors[i]]);
    const assignments = new Array(n).fill(0);

    for (let iter = 0; iter < MAX_ITERATIONS; iter++) {
      let changed = false;

      // PASSO DE ATRIBUIÇÃO: cada anime vai para o cluster cujo centroide
      // está mais próximo no espaço vetorial.
      for (let i = 0; i < n; i++) {
        let minDist = Infinity;
        let best = 0;
        for (let c = 0; c < k; c++) {
          const dist = this.euclideanDistanceSq(vectors[i], centroids[c]);
          if (dist < minDist) {
            minDist = dist;
            best = c;
          }
        }
        if (assignments[i] !== best) {
          assignments[i] = best;
          changed = true; // ao menos um anime mudou → continua iterando
        }
      }

      // Critério de parada: nenhum anime mudou de cluster → convergiu.
      if (!changed) {
        console.log(`K-Means convergiu na iteração ${iter + 1}`);
        break;
      }

      // PASSO DE ATUALIZAÇÃO: recalcula cada centroide como a média
      // de todos os animes atribuídos a ele.
      const sums = Array.from({ length: k }, () => new Array(dims).fill(0));
      const counts = new Array(k).fill(0);

      for (let i = 0; i < n; i++) {
        const c = assignments[i];
        counts[c]++;
        for (let d = 0; d < dims; d++) {
          sums[c][d] += vectors[i][d];
        }
      }

      for (let c = 0; c < k; c++) {
        if (counts[c] > 0) {
          // Média de cada dimensão do centroide.
          centroids[c] = sums[c].map((v) => v / counts[c]);
        }
        // Se counts[c] === 0, o cluster ficou vazio — mantém o centroide anterior.
      }
    }

    return { centroids, assignments };
  }

  /**
   * Distância euclidiana ao quadrado entre dois vetores.
   *
   * Fórmula: Σ (a[i] - b[i])²
   *
   * Usamos o quadrado (sem √) porque:
   * - Só precisamos comparar distâncias relativas (qual é menor)
   * - √ não muda a ordem — se dist(A,C)² < dist(B,C)², então dist(A,C) < dist(B,C)
   * - Evita uma operação cara repetida ~240k vezes por iteração do K-Means
   */
  private euclideanDistanceSq(a: number[], b: number[]): number {
    let sum = 0;
    for (let i = 0; i < a.length; i++) {
      const diff = a[i] - b[i];
      sum += diff * diff;
    }
    return sum;
  }
}

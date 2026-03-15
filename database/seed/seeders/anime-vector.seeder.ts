import {
  Anime,
  PrismaClient,
} from '../../../src/shared/infrastructure/database/models';

// Normalização min-max: transforma qualquer valor para o intervalo [0, 1].
// Usado para rating e episódios, garantindo que nenhuma feature domine
// as outras por ter valores absolutos maiores.
const normalize = (value, min, max) => (value - min) / (max - min || 1);

interface Context {
  genresIndex: Record<string, number>;  // { "Action": 0, "Comedy": 1, ... }
  typesIndex: Record<string, number>;   // { "TV": 0, "Movie": 1, ... }
  minRating: number;
  maxRating: number;
  minEpisodes: number;
  maxEpisodes: number;
  numGenres: number;
  numTypes: number;
  dimensions: number; // tamanho total do vetor: 2 + numTypes + numGenres
}

export class AnimeVectorSeeder {
  constructor(private readonly prisma: PrismaClient) {}

  async run(): Promise<void> {
    const animes = await this.prisma.anime.findMany();

    // O contexto é construído a partir de TODOS os animes para garantir
    // que os índices de gênero/tipo sejam consistentes entre si.
    // Se fosse construído por batch, animes em batches diferentes
    // poderiam ter dimensões incompatíveis.
    const context = this.buildContext(animes);
    const BATCH_SIZE = 500;

    for (let i = 0; i < animes.length; i += BATCH_SIZE) {
      const batch = animes.slice(i, i + BATCH_SIZE);
      await Promise.all(
        batch.map((anime) =>
          this.prisma.anime.update({
            where: { id: anime.id },
            data: { vector: this.encodeAnime(anime, context) },
          }),
        ),
      );
    }

    // Salva o contexto no banco para uso futuro (ex: normalizar novos animes
    // com os mesmos parâmetros de min/max do dataset original).
    await this.prisma.modelContext.create({
      data: {
        genresIndex: context.genresIndex,
        typesIndex: context.typesIndex,
        minRating: context.minRating,
        maxRating: context.maxRating,
        minEpisodes: context.minEpisodes,
        maxEpisodes: context.maxEpisodes,
      },
    });
  }

  /**
   * Transforma um anime em um vetor numérico de dimensão fixa.
   *
   * Estrutura do vetor:
   * [rating_norm, episodios_norm, tipo_0, tipo_1, ..., tipo_N, genero_0, ..., genero_M]
   *
   * - rating_norm e episodios_norm: valores contínuos entre 0 e 1 (min-max)
   * - tipo_*: one-hot encoding — apenas uma posição é 1, o restante é 0
   *   Ex: se TV=0, Movie=1, OVA=2 e o anime é Movie → [0, 1, 0]
   * - genero_*: multi-hot encoding — múltiplas posições podem ser 1
   *   Ex: um anime de Action e Comedy → [1, 1, 0, 0, ...]
   *
   * Todos os animes têm vetores do mesmo tamanho, independente de quantos
   * gêneros possuem — isso é obrigatório para o TensorFlow.js.
   */
  encodeAnime(anime: Anime, ctx: Context): number[] {
    // Usa o valor mínimo como fallback para animes sem rating/episódios,
    // em vez de deixar 0 que poderia ser confundido com um valor real.
    const rating: number = normalize(
      anime.rating ?? ctx.minRating,
      ctx.minRating,
      ctx.maxRating,
    );

    const episodes: number = normalize(
      anime.episodes ?? ctx.minEpisodes,
      ctx.minEpisodes,
      ctx.maxEpisodes,
    );

    // One-hot para o tipo: vetor de zeros com 1 apenas na posição do tipo do anime.
    const typeVector: number[] = Array<number>(ctx.numTypes).fill(0);
    if (anime.type && ctx.typesIndex[anime.type] !== undefined) {
      typeVector[ctx.typesIndex[anime.type]] = 1;
    }

    // Multi-hot para os gêneros: um anime pode ter vários gêneros simultaneamente.
    const genreVector: number[] = new Array(ctx.numGenres).fill(0) as number[];
    anime.genres.forEach((genre) => {
      if (ctx.genresIndex[genre] !== undefined) {
        genreVector[ctx.genresIndex[genre]] = 1;
      }
    });

    return [rating, episodes, ...typeVector, ...genreVector];
  }

  /**
   * Constrói o contexto de normalização a partir de todos os animes.
   *
   * O contexto define:
   * - Quais gêneros existem e seus índices no vetor (genresIndex)
   * - Quais tipos existem e seus índices (typesIndex)
   * - Os valores mínimo e máximo de rating e episódios para normalização
   *
   * É essencial que o mesmo contexto seja usado tanto no seed quanto
   * na inferência — caso contrário os vetores ficariam em escalas diferentes
   * e o modelo daria resultados incorretos.
   */
  buildContext(animes: Anime[]) {
    // Set garante gêneros e tipos únicos; a ordem é determinística.
    const allGenres = [...new Set(animes.flatMap((a) => a.genres))];
    const allTypes = [...new Set(animes.map((a) => a.type).filter(Boolean))];

    // Mapeamento "nome → índice" para localizar rapidamente a posição
    // de cada gênero/tipo dentro do vetor durante o encoding.
    const genresIndex = Object.fromEntries(allGenres.map((g, i) => [g, i]));
    const typesIndex = Object.fromEntries(
      allTypes.map((t, i) => [t, i]),
    ) as Record<string, number>;

    const ratings = animes.map((a) => a.rating).filter(Boolean);
    const episodes = animes.map((a) => a.episodes).filter(Boolean);

    return {
      genresIndex,
      typesIndex,
      minRating: Math.min(...ratings),
      maxRating: Math.max(...ratings),
      minEpisodes: Math.min(...episodes),
      maxEpisodes: Math.max(...episodes),
      numGenres: allGenres.length,
      numTypes: allTypes.length,
      // Ex: 2 valores contínuos + 6 tipos + 44 gêneros = 52 dimensões
      dimensions: 2 + allTypes.length + allGenres.length,
    };
  }
}

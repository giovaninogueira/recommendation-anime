import { PrismaClient } from '../../../src/shared/infrastructure/database/models';
import csvtojson from 'csvtojson';
import path from 'path';

const CSV_FILE_PATH = path.join(__dirname, '..', '..', 'dataset', 'anime.csv');
const BATCH_SIZE = 500;

interface AnimeCsv {
  anime_id: string;
  name: string;
  genre: string;
  type: string;
  episodes: string;
  rating: string;
  members: string;
}

export class AnimeSeeder {
  constructor(private readonly prisma: PrismaClient) {}

  async run(): Promise<void> {
    const animes: AnimeCsv[] = await csvtojson().fromFile(CSV_FILE_PATH);

    for (let i = 0; i < animes.length; i += BATCH_SIZE) {
      const batch = animes.slice(i, i + BATCH_SIZE);
      await this.prisma.anime.createMany({
        data: batch.map((anime) => ({
          id: Number.parseInt(anime.anime_id),
          name: anime.name,
          genres: anime.genre.split(',').map((genre) => genre.trim()),
          type: anime.type,
          episodes: Number.parseInt(anime.episodes) || null,
          rating: Number.parseFloat(anime.rating) || null,
          members: Number.parseInt(anime.members) || null,
        })),
        skipDuplicates: true,
      });
    }

    console.log(`Animes seeded: ${animes.length}`);
  }
}

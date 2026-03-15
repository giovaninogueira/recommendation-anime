import 'dotenv/config';
import { Pool } from 'pg';
import { PrismaPg } from '@prisma/adapter-pg';
import { PrismaClient } from '../../src/shared/infrastructure/database/models';
import { AnimeSeeder } from './seeders/anime.seeder';
import { AnimeVectorSeeder } from './seeders/anime-vector.seeder';
import { AnimeClusterSeeder } from './seeders/anime-cluster.seeder';
import { UserRatingSeeder } from './seeders/user-rating.seeder';

const connectionString = `${process.env.DATABASE_URL}`;
const pool = new Pool({ connectionString });
const adapter = new PrismaPg(pool);
const prisma = new PrismaClient({ adapter });

async function main() {
  const animeSeeder = new AnimeSeeder(prisma);
  const userRatingSeeder = new UserRatingSeeder(prisma, pool);
  const animeVectorSeeder = new AnimeVectorSeeder(prisma);
  const animeClusterSeeder = new AnimeClusterSeeder(prisma);

  await animeSeeder.run();
  await userRatingSeeder.run();
  await animeVectorSeeder.run();
  await animeClusterSeeder.run();
}

main()
  .then(async () => {
    await prisma.$disconnect();
    await pool.end();
  })
  .catch(async (e) => {
    console.error(e);
    await prisma.$disconnect();
    await pool.end();
    process.exit(1);
  });

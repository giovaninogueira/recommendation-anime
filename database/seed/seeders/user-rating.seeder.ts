import { PrismaClient } from '../../../src/shared/infrastructure/database/models';
import { faker } from '@faker-js/faker';
import path from 'path';
import fs from 'fs';
import { Pool, PoolClient } from 'pg';
import copyFrom from 'pg-copy-streams';
import { pipeline } from 'stream/promises';

const CSV_FILE_PATH = path.join(__dirname, '..', '..', 'dataset', 'rating.csv');
const BATCH_SIZE = 1000;
const MIN_RATINGS_PER_USER = 5;
const MAX_USERS = 10_000;

export class UserRatingSeeder {
  private client: PoolClient;

  constructor(
    private readonly prisma: PrismaClient,
    private readonly pool: Pool,
  ) {}

  async run(): Promise<void> {
    this.client = await this.pool.connect();

    try {
      await this.createTempTable();
      await this.copyCSVToTempTable();
      await this.seedUsers();
      await this.seedRatings();
    } finally {
      await this.client.query('DROP TABLE IF EXISTS ratings_import');
      this.client.release();
    }
  }

  private async createTempTable(): Promise<void> {
    await this.client.query(`
      CREATE TEMP TABLE ratings_import (
        user_id  INT,
        anime_id INT,
        rating   INT
      )
    `);
    console.log('Temp table created');
  }

  private async copyCSVToTempTable(): Promise<void> {
    const copyStream = this.client.query(
      copyFrom.from(
        `COPY ratings_import (user_id, anime_id, rating) FROM STDIN CSV HEADER DELIMITER ','`,
      ),
    );
    const fileStream = fs.createReadStream(CSV_FILE_PATH);
    await pipeline(fileStream, copyStream);
    console.log('CSV copied to temp table');
  }

  private async seedUsers(): Promise<void> {
    // busca usuários qualificados direto via SQL — sem ler o CSV em Node
    const { rows } = await this.client.query<{ user_id: number }>(`
      SELECT user_id
      FROM ratings_import
      WHERE rating != -1
      GROUP BY user_id
      HAVING COUNT(*) >= ${MIN_RATINGS_PER_USER}
      LIMIT ${MAX_USERS}
    `);

    const userIds = rows.map((r) => r.user_id);

    for (let i = 0; i < userIds.length; i += BATCH_SIZE) {
      const batch = userIds.slice(i, i + BATCH_SIZE);
      await this.prisma.user.createMany({
        data: batch.map((userId) => ({
          id: userId,
          name: `${faker.person.firstName()} ${faker.person.lastName()}`,
        })),
        skipDuplicates: true,
      });
    }

    console.log(`Users seeded: ${userIds.length}`);
  }

  private async seedRatings(): Promise<void> {
    // insere direto via SQL — sem criar objetos JavaScript por linha
    const { rowCount } = await this.client.query(`
      INSERT INTO "Rating" ("userId", "animeId", rating)
      SELECT ri.user_id, ri.anime_id, ri.rating
      FROM ratings_import ri
      WHERE ri.rating != -1
        AND EXISTS (SELECT 1 FROM "User" u WHERE u.id = ri.user_id)
        AND EXISTS (SELECT 1 FROM "Anime" a WHERE a.id = ri.anime_id)
      ON CONFLICT DO NOTHING
    `);

    console.log(`Ratings seeded: ${rowCount}`);
  }
}

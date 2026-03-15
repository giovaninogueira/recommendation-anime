import 'dotenv/config';
import { Module } from '@nestjs/common';
import { DatabaseModule } from '../../../shared/infrastructure/database/database.module';
import { TrainingModelModule } from '../../../modules/training-model/training-model.module';

@Module({
  imports: [DatabaseModule, TrainingModelModule],
  controllers: [],
  providers: [],
})
export class AppCliModule {}

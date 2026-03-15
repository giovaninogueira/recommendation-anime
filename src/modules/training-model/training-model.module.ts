import { Module } from '@nestjs/common';
import { TrainingModelCommand } from './training-model.commander';
import { TrainingModelService } from './training-model.service';
import { TrainingModelController } from './training-model.controller';

@Module({
  controllers: [TrainingModelController],
  providers: [TrainingModelCommand, TrainingModelService],
  exports: [TrainingModelService],
})
export class TrainingModelModule {}

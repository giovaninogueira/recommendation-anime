import 'dotenv/config';
import { Module } from '@nestjs/common';
import { EventEmitterModule } from '@nestjs/event-emitter';
import { ServeStaticModule } from '@nestjs/serve-static';
import { join } from 'path';
import { DatabaseModule } from '../../../shared/infrastructure/database/database.module';
import { TrainingModelModule } from '../../../modules/training-model/training-model.module';
import { RecommendationModule } from '../../../modules/recommendation/recommendation.module';

@Module({
  imports: [
    // disponibiliza o EventEmitter para toda a aplicação
    EventEmitterModule.forRoot(),

    // serve os arquivos estáticos da pasta public/ em /
    ServeStaticModule.forRoot({
      rootPath: join(process.cwd(), 'src', 'public'),
    }),

    DatabaseModule,
    TrainingModelModule,
    RecommendationModule,
  ],
  controllers: [],
  providers: [],
})
export class AppModule {}

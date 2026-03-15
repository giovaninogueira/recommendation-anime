import { NestFactory } from '@nestjs/core';
import { AppModule } from './modules/app-http.bootstrap.module';
import { DocumentBuilder, SwaggerModule } from '@nestjs/swagger';
import { validatorConfig } from '../config/validator.config';

async function bootstrap() {
  const app = await NestFactory.create(AppModule);

  app.enableCors({
    origin: process.env.CORS_ORIGIN,
    credentials: true,
  });

  validatorConfig(app);

  const config = new DocumentBuilder()
    .setTitle('API Recomendações de animes')
    .setDescription('Documentação da API')
    .setVersion('1.0')
    .addBearerAuth()
    .build();

  const documentFactory = SwaggerModule.createDocument(app, config);
  SwaggerModule.setup('api', app, documentFactory);

  await app.listen(process.env.PORT ?? 3000);
}

void bootstrap();

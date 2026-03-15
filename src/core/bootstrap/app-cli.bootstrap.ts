import { CommandFactory } from 'nest-commander';
import { Logger } from '@nestjs/common';
import { AppCliModule } from './modules/app-cli.bootstrap.module';

async function bootstrap() {
  await CommandFactory.run(AppCliModule, new Logger());
}

bootstrap();

import {
  BadRequestException,
  INestApplication,
  ValidationPipe,
} from '@nestjs/common';

export const validatorConfig = (app: INestApplication) => {
  app.useGlobalPipes(
    new ValidationPipe({
      whitelist: true,
      forbidNonWhitelisted: true,
      transform: true,
      exceptionFactory: (errors) => {
        const formattedErrors = errors.reduce((acc, error) => {
          const field = error.property;
          const messages = error.constraints
            ? Object.values(error.constraints)
            : ['Invalid value'];

          acc[field] = messages;
          return acc;
        }, {});

        return new BadRequestException({
          message: 'Validation failed',
          error: 'Bad Request',
          statusCode: 400,
          fields: formattedErrors,
        });
      },
    }),
  );
};

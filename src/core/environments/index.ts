export const DATABASE_URL = process.env.DATABASE_URL;
export const JWT_SECRET = process.env.JWT_SECRET;
export const JWT_EXPIRES_IN = process.env.JWT_EXPIRES_IN as
  | '1d'
  | '60min'
  | '60s';

export const URL_REDIRECT_AFTER_LOGIN = process.env.URL_REDIRECT_AFTER_LOGIN;
export const HTTP_ONLY = Boolean(process.env.HTTP_ONLY);
export const SECURE = Boolean(process.env.SECURE);
export const SAME_SITE = process.env.SAME_SITE as 'lax' | 'strict' | 'none';

export const AWS_REGION = process.env.AWS_REGION ?? 'us-east-1';
export const AWS_ACCESS_KEY_ID = process.env.AWS_ACCESS_KEY_ID ?? 'test';
export const AWS_SECRET_ACCESS_KEY = process.env.AWS_SECRET_ACCESS_KEY ?? 'test';
export const AWS_S3_BUCKET = process.env.AWS_S3_BUCKET ?? 'casacarnescruz-uploads';
export const AWS_ENDPOINT_URL = process.env.AWS_ENDPOINT_URL;

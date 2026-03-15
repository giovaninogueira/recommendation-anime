# Sistema de Recomendação de Animes

Sistema de recomendação de animes baseado em machine learning com redes neurais, construído com NestJS, TensorFlow.js e PostgreSQL.

O sistema aprende o perfil de gosto do usuário a partir dos animes que ele assistiu e suas notas, e sugere novos animes que ele provavelmente vai gostar.

---

## Sumário

- [Visão Geral da Arquitetura](#visão-geral-da-arquitetura)
- [Tecnologias](#tecnologias)
- [Pré-requisitos](#pré-requisitos)
- [Estrutura do Projeto](#estrutura-do-projeto)
- [Banco de Dados](#banco-de-dados)
- [Passo a Passo: Configuração do Ambiente](#passo-a-passo-configuração-do-ambiente)
- [Passo a Passo: Pipeline de Dados](#passo-a-passo-pipeline-de-dados)
- [Passo a Passo: Treinamento](#passo-a-passo-treinamento)
- [Passo a Passo: Executando a API](#passo-a-passo-executando-a-api)
- [Como o Sistema Funciona](#como-o-sistema-funciona)
- [API Reference](#api-reference)
- [Frontend](#frontend)
- [Scripts Disponíveis](#scripts-disponíveis)
- [Fluxo Completo](#fluxo-completo-do-zero-ao-funcionando)

---

## Visão Geral da Arquitetura

O sistema usa um pipeline de machine learning em 3 fases:

```
┌─────────────────────────────────────────────────────────────────┐
│  FASE 1: SEED (preparação dos dados)                            │
│                                                                 │
│  anime.csv ──► AnimeSeeder ──► tabela Anime                     │
│  rating.csv ──► UserRatingSeeder ──► tabelas User + Rating      │
│  vetores ──► AnimeVectorSeeder ──► Anime.vector                 │
│  clusters ──► AnimeClusterSeeder ──► tabela AnimeCluster        │
└─────────────────────────────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────────────┐
│  FASE 2: TREINAMENTO                                            │
│                                                                 │
│  Modelo Principal (binário)                                     │
│  [userVector + animeVector] ──► rede 128→64→32→1 ──► gostou?   │
│                                                                 │
│  Classificador de Clusters                                      │
│  [userVector] ──► rede 64→32→20 ──► quais clusters prefere?    │
└─────────────────────────────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────────────┐
│  FASE 3: INFERÊNCIA (recomendação)                              │
│                                                                 │
│  animes assistidos                                              │
│       │                                                         │
│       ▼                                                         │
│  userVector (média dos vetores dos animes nota >= 7)            │
│       │                                                         │
│       ▼                                                         │
│  classificador de clusters ──► top 5 clusters (~3k animes)      │
│       │                                                         │
│       ▼                                                         │
│  modelo principal ──► score para cada candidato                 │
│       │                                                         │
│       ▼                                                         │
│  top 15 recomendações                                           │
└─────────────────────────────────────────────────────────────────┘
```

### Por que 2 modelos?

A abordagem ingênua seria rodar o modelo principal nos 12.000 animes do dataset para cada requisição. Com a abordagem de 2 estágios:

- **Estágio 1 (Classificador de Clusters):** usa K-Means para agrupar os animes em 20 clusters durante o seed. O classificador (rede neural pequena) aprende quais clusters cada perfil de usuário prefere. Na inferência, identifica os top 5 clusters mais relevantes em milissegundos.
- **Estágio 2 (Modelo Principal):** roda apenas nos ~3.000 animes dos clusters selecionados, não nos 12.000. Redução de ~75% no número de animes avaliados, sem perder qualidade significativa nas recomendações.

---

## Tecnologias

| Tecnologia | Versão | Uso |
|---|---|---|
| Node.js | >= 18 | Runtime |
| TypeScript | ^5.9 | Linguagem |
| NestJS | ^11 | Framework HTTP e DI |
| TensorFlow.js Node | ^4.22 | Redes neurais |
| PostgreSQL | 15 | Banco de dados |
| Prisma | ^7.5 | ORM |
| Docker | qualquer | Container do PostgreSQL |

---

## Pré-requisitos

- Node.js >= 18
- npm >= 9
- Docker e Docker Compose
- ~2GB de RAM disponível para o treinamento

---

## Estrutura do Projeto

```
task_recomendation_courses/
├── src/
│   ├── core/
│   │   └── bootstrap/
│   │       ├── app-http.bootstrap.ts       # Entrada da API HTTP
│   │       └── app-cli.bootstrap.ts        # Entrada do CLI de treino
│   ├── modules/
│   │   ├── recommendation/
│   │   │   ├── recommendation.controller.ts  # Endpoints REST
│   │   │   ├── recommendation.service.ts     # Lógica de predição (2 estágios)
│   │   │   └── recommendation.module.ts
│   │   └── training-model/
│   │       ├── training-model.controller.ts  # Endpoint SSE + start
│   │       ├── training-model.service.ts     # Treino modelo principal + clusters
│   │       ├── training-model.commander.ts   # Comando CLI de treino
│   │       └── training-model.module.ts
│   └── shared/
│       └── infrastructure/
│           └── database/
│               ├── database.service.ts       # Wrapper Prisma
│               └── prisma/                   # Client gerado
├── database/
│   ├── schema.prisma                         # Schema do banco
│   ├── migrations/                           # Migrations SQL
│   ├── dataset/
│   │   ├── anime.csv                         # 12.295 animes
│   │   └── rating.csv                        # 7.8 milhões de ratings
│   └── seed/
│       ├── seed.ts                           # Orquestrador do seed
│       └── seeders/
│           ├── anime.seeder.ts               # Importa animes do CSV
│           ├── anime-vector.seeder.ts        # Gera vetores numéricos
│           ├── anime-cluster.seeder.ts       # Agrupa em clusters (K-Means)
│           └── user-rating.seeder.ts         # Importa usuários e ratings
├── dockerfiles/
│   └── docker-compose.dev.yml               # PostgreSQL 15
├── .env                                      # Variáveis de ambiente
└── package.json
```

---

## Banco de Dados

### Schema

```
Anime
├── id          Int      (PK — mesmo do dataset)
├── name        String
├── genres      String[]
├── type        String?  (TV, Movie, OVA, ...)
├── episodes    Int?
├── rating      Float?
├── members     Int?
├── vector      Float[]  (vetor numérico gerado no seed)
└── clusterId   Int?     (FK para AnimeCluster)

AnimeCluster
├── id          Int      (PK — índice 0..19)
└── centroid    Float[]  (vetor centroide do cluster)

User
├── id          Int      (PK — mesmo user_id do rating.csv)
└── name        String   (gerado via faker)

Rating
├── userId      Int      (FK User)
├── animeId     Int      (FK Anime)
└── rating      Int      (nota 1–10)

TrainedModel
├── id          Int      (PK autoincrement)
├── modelJson   Json     (topologia + weightSpecs da rede principal)
├── weights     Bytes    (pesos binários)
└── trainedAt   DateTime

ClusterModel
├── id          Int      (PK autoincrement)
├── modelJson   Json     (topologia + weightSpecs do classificador)
├── weights     Bytes    (pesos binários)
├── numClusters Int
└── trainedAt   DateTime

ModelContext
├── id          Int      (PK autoincrement)
├── genresIndex Json     (mapeamento gênero → índice)
├── typesIndex  Json     (mapeamento tipo → índice)
├── minRating   Float
├── maxRating   Float
├── minEpisodes Float
├── maxEpisodes Float
└── createdAt   DateTime
```

---

## Passo a Passo: Configuração do Ambiente

### 1. Clone e instale as dependências

```bash
git clone <url-do-repositorio>
cd task_recomendation_courses
npm install
```

### 2. Configure as variáveis de ambiente

Crie o arquivo `.env` na raiz do projeto:

```env
NODE_ENV=development
PORT=3000
DATABASE_URL=postgresql://postgres:postgres123@localhost:5432/recommendation_anime_db
```

### 3. Suba o PostgreSQL com Docker

```bash
npm run setup:local
```

Isso executa o `docker-compose.dev.yml` e sobe um container PostgreSQL 15 com:
- Banco: `recommendation_anime_db`
- Usuário: `postgres`
- Senha: `postgres123`
- Porta: `5432`

Para verificar que o container está rodando:

```bash
docker ps
```

---

## Passo a Passo: Pipeline de Dados

### 4. Execute a migration

Cria todas as tabelas no banco de dados:

```bash
npm run database:migrate -- init
```

Regenera o cliente Prisma com os tipos atualizados:

```bash
npm run database:generate
```

### 5. Baixe o dataset

O dataset não está incluso no repositório. Faça o download em:

**https://www.kaggle.com/datasets/CooperUnion/anime-recommendations-database**

Após o download, extraia os arquivos e coloque-os em `database/dataset/`:

```
database/
└── dataset/
    ├── anime.csv       ← 12.295 animes
    └── rating.csv      ← 7,8 milhões de avaliações
```

### 6. Execute o seed

Importa os dados dos CSVs e prepara os dados para o treinamento. O seed executa 4 etapas em sequência:

```bash
npm run database:seed
```

**O que acontece internamente:**

**Etapa 1 — AnimeSeeder** (~1 min)
- Lê `database/dataset/anime.csv` (12.295 linhas)
- Insere todos os animes na tabela `Anime` via bulk insert (`COPY`)

**Etapa 2 — UserRatingSeeder** (~10-20 min)
- Lê `database/dataset/rating.csv` (7.813.737 linhas)
- Insere usuários na tabela `User` com nomes gerados via faker
- Insere todos os ratings na tabela `Rating` via bulk insert (`COPY`)

**Etapa 3 — AnimeVectorSeeder** (~2 min)
- Lê todos os animes do banco
- Constrói o contexto de normalização:
  - Coleta todos os gêneros únicos → cria mapeamento `gênero → índice`
  - Coleta todos os tipos únicos → cria mapeamento `tipo → índice`
  - Calcula min/max de rating e episódios para normalização
- Para cada anime, gera um vetor numérico com a estrutura:
  ```
  [rating_normalizado, episodios_normalizados, ...tipo_onehot, ...generos_onehot]
  ```
  Exemplo: se há 6 tipos e 44 gêneros, o vetor tem 52 dimensões
- Salva o vetor em `Anime.vector` em batches de 500
- Salva o contexto em `ModelContext` (necessário para normalizar novos animes)

**Etapa 4 — AnimeClusterSeeder** (~5-10 min)
- Carrega todos os vetores dos animes
- Executa K-Means com 20 clusters e até 50 iterações:
  - Inicializa 20 centroides com animes aleatórios
  - Itera: atribui cada anime ao centroide mais próximo → recalcula centroides
  - Para quando nenhum anime muda de cluster (convergência)
- Salva os 20 centroides na tabela `AnimeCluster`
- Atualiza `Anime.clusterId` para cada anime em batches de 500
- Exibe a distribuição de animes por cluster ao final

---

## Passo a Passo: Treinamento

O treinamento é feito pelo painel web. Com a API rodando, acesse `http://localhost:3000` e clique em **"Iniciar Treinamento"** no painel esquerdo.

O frontend conecta no endpoint SSE `/training/progress` e exibe gráficos de loss e accuracy em tempo real usando Chart.js.

**O que acontece internamente:**

**Etapa 1 — Carrega dados base**
- Carrega todos os vetores dos animes em memória como um `Map<animeId, vector>`
- Carrega IDs de todos os usuários que têm pelo menos 1 rating >= 7

**Etapa 2 — Treino incremental do modelo principal** (o mais demorado)

Arquitetura da rede:
```
Input (dimensions * 2)  ← vetor usuário concatenado com vetor anime
    │
    ▼
Dense(128, relu)         ← extrai padrões complexos
    │
    ▼
Dense(64, relu)          ← refina os padrões
    │
    ▼
Dense(32, relu)          ← comprime para representação abstrata
    │
    ▼
Dense(1, sigmoid)        ← probabilidade de gostar (0 a 1)
```

Para cada batch de 100 usuários:
1. Calcula o `userVector` = média dos vetores dos animes com nota >= 7
2. Monta exemplos **positivos**: `[userVector + animeVector]` → label `1` (para cada anime que o usuário gostou)
3. Monta exemplos **negativos**: `[userVector + animeVector]` → label `0` (para 20 animes aleatórios não assistidos — ensina o que NÃO recomendar)
4. Treina o modelo por 5 epochs neste batch
5. Libera os tensores da memória e passa para o próximo batch
6. A cada epoch, emite os dados de loss e accuracy via EventEmitter → SSE → gráficos no frontend

**Etapa 3 — Treino do classificador de clusters**

Arquitetura da rede:
```
Input (dimensions)       ← só o vetor do usuário
    │
    ▼
Dense(64, relu)
    │
    ▼
Dense(32, relu)
    │
    ▼
Dense(20, softmax)       ← probabilidade de preferir cada cluster
```

- Amostra até 5.000 usuários
- Para cada usuário, cria um **soft label**: distribuição de probabilidade sobre os 20 clusters baseada em quais clusters os animes bem avaliados pertencem
  - Exemplo: se 3 dos 5 animes curtidos estão no cluster 7 e 2 no cluster 12 → label `[0, 0, ..., 0.6, ..., 0.4, ...]`
- Treina por 10 epochs com batch size 64
- Loss: `categoricalCrossentropy` (classificação multi-classe)

**Etapa 4 — Salva os modelos**
- Serializa topologia + pesos do modelo principal → `TrainedModel`
- Serializa topologia + pesos do classificador → `ClusterModel`
- Emite evento `training.done` → frontend exibe mensagem de conclusão

---

## Passo a Passo: Executando a API

### 7. Inicie o servidor

Modo desenvolvimento (com hot reload):
```bash
npm run start:dev
```

Modo produção:
```bash
npm run build
npm run start:prod
```

A API estará disponível em `http://localhost:3000`.

---

## Como o Sistema Funciona

### Vetorização dos Animes

Cada anime é representado como um vetor numérico de dimensão fixa:

```
[rating_norm, episodios_norm, tipo_0, tipo_1, ..., tipo_N, genero_0, genero_1, ..., genero_M]
```

- `rating_norm`: nota média normalizada entre 0 e 1
- `episodios_norm`: número de episódios normalizado entre 0 e 1
- `tipo_*`: one-hot encoding do tipo (TV, Movie, OVA, Special, ONA, Music)
- `genero_*`: one-hot encoding dos gêneros (Action, Comedy, Drama, ...)

Com o dataset atual (~44 gêneros e ~6 tipos), cada vetor tem **~52 dimensões**.

### Perfil do Usuário (userVector)

O vetor do usuário é calculado na hora da inferência como a **média aritmética** dos vetores dos animes que ele avaliou com nota >= 7:

```
userVector = (vector_anime1 + vector_anime2 + ... + vector_animeN) / N
```

Isso representa o "gosto médio" do usuário no espaço vetorial dos animes. Usuários que gostam de animes de ação terão a dimensão de ação alta no seu vetor.

### Clusterização K-Means

Os 12.000 animes são agrupados em 20 clusters matematicamente similares. Dois animes ficam no mesmo cluster quando seus vetores são próximos — isso significa que têm perfis parecidos em termos de rating, episódios, gêneros e tipo.

O K-Means funciona assim:
1. Escolhe 20 animes aleatórios como centroides iniciais
2. Atribui cada anime ao centroide mais próximo (distância euclidiana)
3. Recalcula cada centroide como a média dos animes atribuídos a ele
4. Repete até nenhum anime mudar de cluster (convergência)

### Inferência em 2 Estágios

**Estágio 1 — Seleção de Clusters:**
```
userVector ──► ClusterModel ──► [0.8, 0.05, 0.7, 0.02, ...] (softmax)
                                  └─ top 5 índices = clusters candidatos
```
Resultado: lista de 5 IDs de clusters (ex: [7, 12, 3, 0, 18])

**Estágio 2 — Ranking:**
```
SELECT * FROM "Anime"
WHERE "clusterId" IN (7, 12, 3, 0, 18)
  AND id NOT IN (animes_já_assistidos)

Para cada candidato:
  input = [userVector..., animeVector...]
  score = TrainedModel.predict(input)   ← número entre 0 e 1

Retorna os 15 com maior score
```

---

## API Reference

### POST /users
Cria um novo usuário.

**Body:**
```json
{ "name": "João Silva" }
```

**Response:**
```json
{ "id": 73517, "name": "João Silva" }
```

---

### GET /animes?search=naruto
Busca animes pelo nome (mínimo 2 caracteres, retorna até 10).

**Response:**
```json
[
  { "id": 20, "name": "Naruto", "genres": ["Action", "Adventure", "Comedy"] },
  { "id": 1735, "name": "Naruto: Shippuuden", "genres": ["Action", "Adventure"] }
]
```

---

### POST /recommendations/predict
Retorna os 15 animes recomendados para um perfil de usuário.

**Body:**
```json
{
  "watchedAnimes": [
    { "animeId": 20, "rating": 9 },
    { "animeId": 1535, "rating": 10 },
    { "animeId": 16498, "rating": 8 }
  ]
}
```

**Response:**
```json
[
  {
    "id": 11757,
    "name": "Sword Art Online",
    "genres": ["Action", "Adventure", "Fantasy"],
    "type": "TV",
    "rating": 7.83,
    "score": 0.9421
  }
]
```

> **Obs:** A nota (rating) informada pelo usuário é usada apenas para filtrar quais animes entram no cálculo do `userVector` (só >= 7). Quanto mais animes com nota alta informados, mais preciso é o perfil.

---

### POST /training/start
Inicia o treinamento em background. Responde imediatamente.

**Response:**
```json
{ "message": "Treino iniciado." }
```

---

### GET /training/progress
Endpoint SSE. O frontend conecta aqui para receber atualizações em tempo real durante o treinamento.

**Eventos emitidos durante o treino:**
```json
{ "batch": 1, "totalBatches": 694, "epoch": 3, "loss": 0.4821, "acc": 0.7634 }
```

**Evento ao finalizar:**
```json
{ "done": true }
```

---

## Frontend

Acesse `http://localhost:3000` no navegador após iniciar a API.

A interface é dividida em dois painéis:

**Painel esquerdo — Treinamento:**
- Botão para iniciar o treinamento via API
- Gráfico de Loss em tempo real (Chart.js)
- Gráfico de Accuracy em tempo real (Chart.js)
- Os dados chegam via SSE sem necessidade de recarregar a página

**Painel direito — Recomendação:**
- Campo para buscar animes pelo nome
- Adicionar animes à lista com uma nota de 5 a 10
- Botão para gerar recomendações
- Lista das 15 recomendações com nome, gêneros, tipo, nota média e score do modelo

---

## Scripts Disponíveis

| Script | Descrição |
|---|---|
| `npm run setup:local` | Sobe o container PostgreSQL via Docker Compose |
| `npm run database:migrate -- <nome>` | Cria e aplica uma nova migration |
| `npm run database:generate` | Regenera o cliente Prisma |
| `npm run database:seed` | Executa o seed completo (animes + ratings + vetores + clusters) |
| `npm run database:reset` | Reseta o banco e reaplica todas as migrations (apaga os dados) |
| `npm run database:studio` | Abre o Prisma Studio para inspecionar o banco visualmente |
| `npm run start:dev` | Inicia a API em modo desenvolvimento com hot reload |
| `npm run start:prod` | Inicia a API em modo produção |
| `npm run build` | Compila o TypeScript para `dist/` |
| `npm run lint` | Executa o ESLint com auto-fix |
| `npm test` | Executa os testes com Jest |

---

## Fluxo Completo (do zero ao funcionando)

```bash
# 1. Instalar dependências
npm install

# 2. Configurar .env
# Crie o arquivo .env com o conteúdo da seção "Configuração do Ambiente"

# 3. Subir o banco
npm run setup:local

# 4. Criar as tabelas
npm run database:migrate -- init

# 5. Gerar o cliente Prisma
npm run database:generate

# 5. Baixar o dataset e colocar os CSVs em database/dataset/
# https://www.kaggle.com/datasets/CooperUnion/anime-recommendations-database

# 6. Importar os dados (demora ~20-30 min na primeira vez)
npm run database:seed

# 7. Subir a API
npm run start:dev

# 8. Acessar o frontend e iniciar o treinamento pelo painel
# http://localhost:3000
# → Clique em "Iniciar Treinamento" no painel esquerdo
# → Acompanhe os gráficos de loss e accuracy em tempo real
# → Aguarde a mensagem de conclusão antes de usar as recomendações
```

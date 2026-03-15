-- CreateTable
CREATE TABLE "Anime" (
    "id" INTEGER NOT NULL,
    "name" TEXT NOT NULL,
    "genres" TEXT[],
    "type" TEXT,
    "episodes" INTEGER,
    "rating" DOUBLE PRECISION,
    "members" INTEGER,
    "vector" DOUBLE PRECISION[],
    "clusterId" INTEGER,

    CONSTRAINT "Anime_pkey" PRIMARY KEY ("id")
);

-- CreateTable
CREATE TABLE "AnimeCluster" (
    "id" INTEGER NOT NULL,
    "centroid" DOUBLE PRECISION[],

    CONSTRAINT "AnimeCluster_pkey" PRIMARY KEY ("id")
);

-- CreateTable
CREATE TABLE "ClusterModel" (
    "id" SERIAL NOT NULL,
    "modelJson" JSONB NOT NULL,
    "weights" BYTEA NOT NULL,
    "numClusters" INTEGER NOT NULL,
    "trainedAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "ClusterModel_pkey" PRIMARY KEY ("id")
);

-- CreateTable
CREATE TABLE "User" (
    "id" INTEGER NOT NULL,
    "name" TEXT NOT NULL,

    CONSTRAINT "User_pkey" PRIMARY KEY ("id")
);

-- CreateTable
CREATE TABLE "Rating" (
    "userId" INTEGER NOT NULL,
    "animeId" INTEGER NOT NULL,
    "rating" INTEGER NOT NULL,

    CONSTRAINT "Rating_pkey" PRIMARY KEY ("userId","animeId")
);

-- CreateTable
CREATE TABLE "TrainedModel" (
    "id" SERIAL NOT NULL,
    "modelJson" JSONB NOT NULL,
    "weights" BYTEA NOT NULL,
    "trainedAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "TrainedModel_pkey" PRIMARY KEY ("id")
);

-- CreateTable
CREATE TABLE "ModelContext" (
    "id" SERIAL NOT NULL,
    "genresIndex" JSONB NOT NULL,
    "typesIndex" JSONB NOT NULL,
    "minRating" DOUBLE PRECISION NOT NULL,
    "maxRating" DOUBLE PRECISION NOT NULL,
    "minEpisodes" DOUBLE PRECISION NOT NULL,
    "maxEpisodes" DOUBLE PRECISION NOT NULL,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "ModelContext_pkey" PRIMARY KEY ("id")
);

-- AddForeignKey
ALTER TABLE "Anime" ADD CONSTRAINT "Anime_clusterId_fkey" FOREIGN KEY ("clusterId") REFERENCES "AnimeCluster"("id") ON DELETE SET NULL ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "Rating" ADD CONSTRAINT "Rating_userId_fkey" FOREIGN KEY ("userId") REFERENCES "User"("id") ON DELETE RESTRICT ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "Rating" ADD CONSTRAINT "Rating_animeId_fkey" FOREIGN KEY ("animeId") REFERENCES "Anime"("id") ON DELETE RESTRICT ON UPDATE CASCADE;

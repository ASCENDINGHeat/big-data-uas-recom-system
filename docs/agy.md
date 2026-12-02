### Architectural Trade-Off Matrix

| Approach                                                            | Time Complexity (All-Pairs)      | Space / Shuffle Overhead                                  | Continuous Feature Support (`year`, `runtime`, `rating`, `votes`) | Operational Failure Modes on Docker Desktop                                                     |
| ------------------------------------------------------------------- | -------------------------------- | --------------------------------------------------------- | ----------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| **Brute-Force Cross-Join Cosine**                                   | $O(N^2 \cdot d)$                 | $O(N^2)$ shuffle spill                                    | Native                                                            | OOM / disk exhaustion above ~50k movies ($2.5 \times 10^9$ pairs).                              |
| **`MinHashLSH` (Jaccard)**                                          | $O(N \cdot L + K_{\text{cand}})$ | Low (sparse binary)                                       | Requires lossy discretization/binning                             | Throws `IllegalArgumentException` on all-zero vectors (missing metadata).                       |
| **Weighted L2-Normalized `BucketedRandomProjectionLSH` (Selected)** | $O(N \cdot L + K_{\text{cand}})$ | Moderate (controlled by `bucketLength` & `numHashTables`) | Native (via `StandardScaler` + L2 block normalization)            | Too-large `bucketLength` degrades toward $O(N^2)$ candidate buckets; too-small degrades recall. |

**Mathematical Basis:** For any two L2-normalized unit vectors $\hat{u}, \hat{v} \in \mathbb{R}^d$, Euclidean distance maps monotonically to Cosine Similarity:

$$\Vert{}\hat{u} - \hat{v}\Vert{}_2^2 = 2(1 - \cos\theta) \implies \cos\theta = 1 - \frac{d_{\text{euclidean}}^2}{2}$$

Normalizing each feature modality (`genres`, `director`, `actors`, `title`, `numerical`) to unit L2 norm _before_ applying modality weights prevents high-cardinality vocabularies (actors) from drowning out low-cardinality signals (genres, numericals).

---

### Project Structure

Create the following directory layout on Windows. Ensure all files use **LF (`\n`)** line endings (CRLF breaks `hadoop.env` parsing inside Linux containers).

```text
movie-recsys-spark/
├── config/
│   └── hadoop.env
├── data/
│   └── movies.tsv
├── jobs/
│   └── content_recommender.py
├── Dockerfile.spark
└── docker-compose.yml

```

---

### 1. Infrastructure Configuration (Windows Docker Desktop)

#### `config/hadoop.env`

Configures HDFS NameNode and DataNode via the official `apache/hadoop:3.3.6` `envtoconf.py` entrypoint. `dfs.permissions.enabled=false` prevents UID mismatch write failures between the Spark container (`uid=185`) and HDFS (`uid=1000`).

```env
CORE-SITE.XML_fs.defaultFS=hdfs://namenode:9000
CORE-SITE.XML_fs.default.name=hdfs://namenode:9000
HDFS-SITE.XML_dfs.namenode.rpc-address=namenode:9000
HDFS-SITE.XML_dfs.replication=1
HDFS-SITE.XML_dfs.namenode.name.dir=/tmp/hadoop-root/dfs/name
HDFS-SITE.XML_dfs.datanode.data.dir=/tmp/hadoop-root/dfs/data
HDFS-SITE.XML_dfs.permissions.enabled=false
HDFS-SITE.XML_dfs.namenode.datanode.registration.ip-hostname-check=false

```

#### `Dockerfile.spark`

The official `apache/spark:3.5.3-python3` image omits `numpy`, which `pyspark.ml.linalg` strictly requires at runtime.

```dockerfile
FROM apache/spark:3.5.3-python3

USER root
RUN pip install --no-cache-dir numpy==1.26.4
USER spark

```

#### `docker-compose.yml`

Uses Docker named volumes (`namenode_data`, `datanode_data`) so HDFS storage resides on the WSL2 ext4 virtual disk rather than NTFS bind mounts (which cause `chmod` failures and severe I/O degradation on Windows Docker Desktop). Explicit memory limits prevent WSL2 OOM kills.

```yaml
services:
  namenode:
    image: apache/hadoop:3.3.6
    container_name: namenode
    hostname: namenode
    command: ["hdfs", "namenode"]
    ports:
      - "9870:9870"
      - "9000:9000"
    env_file:
      - ./config/hadoop.env
    environment:
      ENSURE_NAMENODE_DIR: /tmp/hadoop-root/dfs/name
      HADOOP_HEAPSIZE_MAX: 1024m
    volumes:
      - namenode_data:/tmp/hadoop-root/dfs/name
      - ./data:/data:ro
    networks:
      - recsys-net
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:9870/"]
      interval: 15s
      timeout: 5s
      retries: 10

  datanode:
    image: apache/hadoop:3.3.6
    container_name: datanode
    hostname: datanode
    command: ["hdfs", "datanode"]
    ports:
      - "9864:9864"
    env_file:
      - ./config/hadoop.env
    environment:
      HADOOP_HEAPSIZE_MAX: 1024m
    volumes:
      - datanode_data:/tmp/hadoop-root/dfs/data
    depends_on:
      namenode:
        condition: service_healthy
    networks:
      - recsys-net

  spark-master:
    build:
      context: .
      dockerfile: Dockerfile.spark
    container_name: spark-master
    hostname: spark-master
    command: >
      /opt/spark/bin/spark-class
      org.apache.spark.deploy.master.Master
      --host spark-master
      --port 7077
      --webui-port 8080
    ports:
      - "8080:8080"
      - "7077:7077"
      - "4040:4040"
    environment:
      SPARK_MASTER_HOST: spark-master
      SPARK_DAEMON_MEMORY: 512m
      HADOOP_USER_NAME: hadoop
    volumes:
      - ./jobs:/opt/spark-jobs:ro
    depends_on:
      namenode:
        condition: service_healthy
    networks:
      - recsys-net
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8080/"]
      interval: 10s
      timeout: 5s
      retries: 10

  spark-worker-1:
    build:
      context: .
      dockerfile: Dockerfile.spark
    container_name: spark-worker-1
    hostname: spark-worker-1
    command: >
      /opt/spark/bin/spark-class
      org.apache.spark.deploy.worker.Worker
      spark://spark-master:7077
      --webui-port 8081
      --cores 2
      --memory 2g
    ports:
      - "8081:8081"
    environment:
      SPARK_WORKER_CORES: 2
      SPARK_WORKER_MEMORY: 2g
      HADOOP_USER_NAME: hadoop
    volumes:
      - ./jobs:/opt/spark-jobs:ro
    depends_on:
      spark-master:
        condition: service_healthy
    networks:
      - recsys-net

  spark-worker-2:
    build:
      context: .
      dockerfile: Dockerfile.spark
    container_name: spark-worker-2
    hostname: spark-worker-2
    command: >
      /opt/spark/bin/spark-class
      org.apache.spark.deploy.worker.Worker
      spark://spark-master:7077
      --webui-port 8082
      --cores 2
      --memory 2g
    ports:
      - "8082:8082"
    environment:
      SPARK_WORKER_CORES: 2
      SPARK_WORKER_MEMORY: 2g
      HADOOP_USER_NAME: hadoop
    volumes:
      - ./jobs:/opt/spark-jobs:ro
    depends_on:
      spark-master:
        condition: service_healthy
    networks:
      - recsys-net

volumes:
  namenode_data:
  datanode_data:

networks:
  recsys-net:
    driver: bridge
```

---

### 2. PySpark MLlib Content-Based Filtering Pipeline

#### `jobs/content_recommender.py`

Key implementation details:

- **Zero Python UDFs:** All string cleaning, entity splitting (`"Christopher Nolan, Jonathan Nolan"` $\rightarrow$ `["christopher_nolan", "jonathan_nolan"]`), and Bayesian rating calculations execute natively in Catalyst JVM codegen.
- **Two-Stage Native Pipeline:** Stage 1 extracts `CountVectorizer` + `IDF` + L2 `Normalizer` per text/entity modality and `Imputer` + `StandardScaler` + L2 `Normalizer` for numeric features. Stage 2 dynamically reads fitted vocabulary dimensions, applies `ElementwiseProduct` scalar weights, assembles the unified feature vector, re-normalizes to unit L2 norm, and fits `BucketedRandomProjectionLSH`.
- **Defensive Guards:** Drops empty modalities (if `minDF` filters out all tokens on small datasets), handles IMDb `\N` null markers, deduplicates `Movie_id`, and supports both batch Top-K Parquet export to HDFS and single-movie nearest-neighbor queries.

```python
import argparse
import sys
from typing import Dict, List, Tuple

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import (
    BucketedRandomProjectionLSH,
    BucketedRandomProjectionLSHModel,
    CountVectorizer,
    CountVectorizerModel,
    ElementwiseProduct,
    IDF,
    Imputer,
    Normalizer,
    RegexTokenizer,
    StandardScaler,
    StopWordsRemover,
    VectorAssembler,
)
from pyspark.ml.linalg import Vectors
from pyspark.sql import Column, DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType


MODALITY_WEIGHTS: Dict[str, float] = {
    "genres": 0.35,
    "director": 0.25,
    "actors": 0.20,
    "title": 0.10,
    "numeric": 0.10,
}


def build_raw_schema() -> StructType:
    return StructType(
        [
            StructField("Movie_id", StringType(), nullable=False),
            StructField("title", StringType(), nullable=True),
            StructField("year", StringType(), nullable=True),
            StructField("runtime", StringType(), nullable=True),
            StructField("genres", StringType(), nullable=True),
            StructField("rating", StringType(), nullable=True),
            StructField("votes", StringType(), nullable=True),
            StructField("director", StringType(), nullable=True),
            StructField("actors", StringType(), nullable=True),
        ]
    )


def normalize_entity_array(col_name: str, delimiter_regex: str = r"[,|]") -> Column:
    """Split multi-valued entity strings and collapse internal spaces to prevent token collisions."""
    raw = F.trim(F.col(col_name))
    split_arr = F.when(
        raw.isNull() | (raw == "") | (raw == "\\N"),
        F.array().cast("array<string>"),
    ).otherwise(F.split(raw, delimiter_regex))

    cleaned_arr = F.transform(
        split_arr,
        lambda x: F.regexp_replace(
            F.regexp_replace(F.lower(F.trim(x)), r"[^a-z0-9\s]", ""),
            r"\s+",
            "_",
        ),
    )
    return F.filter(cleaned_arr, lambda x: F.length(x) > 0)


def cast_numeric_or_null(col_name: str, target_type) -> Column:
    cleaned = F.trim(F.col(col_name))
    return F.when(
        cleaned.isNull() | (cleaned == "") | (cleaned == "\\N"),
        F.lit(None).cast(target_type),
    ).otherwise(cleaned.cast(target_type))


def load_and_clean_movies(
    spark: SparkSession,
    input_path: str,
    sep: str,
    min_votes_quantile: float,
) -> DataFrame:
    df = (
        spark.read.option("header", "true")
        .option("sep", sep)
        .option("quote", '"')
        .option("escape", '"')
        .option("mode", "DROPMALFORMED")
        .schema(build_raw_schema())
        .csv(input_path)
    )

    df = (
        df.filter(F.col("Movie_id").isNotNull() & (F.trim(F.col("Movie_id")) != ""))
        .dropDuplicates(["Movie_id"])
        .withColumn("title_clean", F.coalesce(F.trim(F.col("title")), F.lit("")))
        .withColumn("year_num", cast_numeric_or_null("year", DoubleType()))
        .withColumn("runtime_num", cast_numeric_or_null("runtime", DoubleType()))
        .withColumn("rating_num", cast_numeric_or_null("rating", DoubleType()))
        .withColumn("votes_num", cast_numeric_or_null("votes", DoubleType()))
        .withColumn("genres_arr", normalize_entity_array("genres"))
        .withColumn("director_arr", normalize_entity_array("director"))
        .withColumn("actors_arr", normalize_entity_array("actors"))
    )

    # Compute IMDb Bayesian weighted rating constants C (mean rating) and m (votes quantile)
    stats = df.agg(
        F.avg("rating_num").alias("mean_rating"),
        F.percentile_approx("votes_num", min_votes_quantile, 10000).alias("min_votes"),
    ).collect()[0]

    mean_rating = float(stats["mean_rating"]) if stats["mean_rating"] is not None else 6.0
    min_votes = float(stats["min_votes"]) if stats["min_votes"] is not None else 100.0
    if min_votes <= 0.0:
        min_votes = 1.0

    df = (
        df.withColumn(
            "log_votes",
            F.when(F.col("votes_num").isNotNull() & (F.col("votes_num") >= 0), F.log1p(F.col("votes_num")))
            .otherwise(F.lit(None).cast(DoubleType())),
        )
        .withColumn(
            "weighted_rating",
            F.when(
                F.col("rating_num").isNotNull() & F.col("votes_num").isNotNull() & (F.col("votes_num") >= 0),
                (F.col("votes_num") / (F.col("votes_num") + F.lit(min_votes))) * F.col("rating_num")
                + (F.lit(min_votes) / (F.col("votes_num") + F.lit(min_votes))) * F.lit(mean_rating),
            ).otherwise(F.lit(None).cast(DoubleType())),
        )
    )

    return df


def build_and_fit_feature_pipelines(
    df: DataFrame,
    min_df: float,
    max_vocab_actors: int,
    max_vocab_directors: int,
    max_vocab_title: int,
    lsh_tables: int,
    bucket_length: float,
) -> Tuple[PipelineModel, PipelineModel, BucketedRandomProjectionLSHModel, DataFrame]:
    # Stage 1: Per-modality extraction and L2 normalization
    stage1_stages = [
        # Title NLP
        RegexTokenizer(inputCol="title_clean", outputCol="title_raw_tokens", pattern=r"\W+", minTokenLength=2),
        StopWordsRemover(inputCol="title_raw_tokens", outputCol="title_tokens"),
        CountVectorizer(inputCol="title_tokens", outputCol="title_tf", minDF=min_df, vocabSize=max_vocab_title),
        IDF(inputCol="title_tf", outputCol="title_tfidf"),
        Normalizer(inputCol="title_tfidf", outputCol="title_norm", p=2.0),
        # Genres
        CountVectorizer(inputCol="genres_arr", outputCol="genres_tf", minDF=1.0, vocabSize=256),
        IDF(inputCol="genres_tf", outputCol="genres_tfidf"),
        Normalizer(inputCol="genres_tfidf", outputCol="genres_norm", p=2.0),
        # Directors
        CountVectorizer(inputCol="director_arr", outputCol="director_tf", minDF=min_df, vocabSize=max_vocab_directors),
        IDF(inputCol="director_tf", outputCol="director_tfidf"),
        Normalizer(inputCol="director_tfidf", outputCol="director_norm", p=2.0),
        # Actors
        CountVectorizer(inputCol="actors_arr", outputCol="actors_tf", minDF=min_df, vocabSize=max_vocab_actors),
        IDF(inputCol="actors_tf", outputCol="actors_tfidf"),
        Normalizer(inputCol="actors_tfidf", outputCol="actors_norm", p=2.0),
        # Numerical features
        Imputer(
            inputCols=["year_num", "runtime_num", "weighted_rating", "log_votes"],
            outputCols=["year_imp", "runtime_imp", "weighted_rating_imp", "log_votes_imp"],
            strategy="median",
        ),
        VectorAssembler(
            inputCols=["year_imp", "runtime_imp", "weighted_rating_imp", "log_votes_imp"],
            outputCol="numeric_raw",
            handleInvalid="keep",
        ),
        StandardScaler(inputCol="numeric_raw", outputCol="numeric_scaled", withMean=True, withStd=True),
        Normalizer(inputCol="numeric_scaled", outputCol="numeric_norm", p=2.0),
    ]

    stage1_model = Pipeline(stages=stage1_stages).fit(df)
    stage1_df = stage1_model.transform(df)

    # Extract fitted vocabulary sizes from CountVectorizerModels to build exact ElementwiseProduct scaling vectors
    vocab_dims: Dict[str, int] = {}
    for stage in stage1_model.stages:
        if isinstance(stage, CountVectorizerModel):
            out_col = stage.getOutputCol()
            modality = out_col.replace("_tf", "")
            vocab_dims[modality] = len(stage.vocabulary)

    # Numeric block has 4 fixed dimensions
    vocab_dims["numeric"] = 4

    stage2_stages = []
    weighted_cols: List[str] = []

    for modality, weight in MODALITY_WEIGHTS.items():
        dim = vocab_dims.get(modality, 0)
        if dim <= 0:
            print(f"[WARN] Skipping modality '{modality}' (empty vocabulary).", file=sys.stderr)
            continue
        in_col = f"{modality}_norm"
        out_col = f"{modality}_weighted"
        stage2_stages.append(
            ElementwiseProduct(
                scalingVec=Vectors.dense([weight] * dim),
                inputCol=in_col,
                outputCol=out_col,
            )
        )
        weighted_cols.append(out_col)

    if not weighted_cols:
        raise RuntimeError("All feature modalities produced empty vocabularies. Check input data and --min-df.")

    stage2_stages.extend(
        [
            VectorAssembler(inputCols=weighted_cols, outputCol="combined_features"),
            Normalizer(inputCol="combined_features", outputCol="features", p=2.0),
        ]
    )

    stage2_model = Pipeline(stages=stage2_stages).fit(stage1_df)
    featured_df = stage2_model.transform(stage1_df).select(
        "Movie_id",
        "title",
        "year_num",
        "genres",
        "rating_num",
        "votes_num",
        "director",
        "features",
    ).cache()

    # Materialize cache before LSH fitting
    row_count = featured_df.count()
    print(f"[INFO] Featurized {row_count} movies across modalities: {weighted_cols}")

    lsh = BucketedRandomProjectionLSH(
        inputCol="features",
        outputCol="hashes",
        bucketLength=bucket_length,
        numHashTables=lsh_tables,
        seed=42,
    )
    lsh_model = lsh.fit(featured_df)

    return stage1_model, stage2_model, lsh_model, featured_df


def generate_batch_recommendations(
    lsh_model: BucketedRandomProjectionLSHModel,
    featured_df: DataFrame,
    distance_threshold: float,
    top_k: int,
) -> DataFrame:
    """Compute approximate Top-K cosine-similar movies for all movies via LSH self-join."""
    joined = lsh_model.approxSimilarityJoin(
        featured_df,
        featured_df,
        threshold=distance_threshold,
        distCol="euclidean_dist",
    )

    scored = (
        joined.filter(F.col("datasetA.Movie_id") != F.col("datasetB.Movie_id"))
        .select(
            F.col("datasetA.Movie_id").alias("source_movie_id"),
            F.col("datasetA.title").alias("source_title"),
            F.col("datasetB.Movie_id").alias("recommended_movie_id"),
            F.col("datasetB.title").alias("recommended_title"),
            F.col("datasetB.genres").alias("recommended_genres"),
            F.col("datasetB.rating_num").alias("recommended_rating"),
            (F.lit(1.0) - (F.pow(F.col("euclidean_dist"), 2) / F.lit(2.0))).alias("cosine_similarity"),
        )
    )

    window_spec = Window.partitionBy("source_movie_id").orderBy(
        F.col("cosine_similarity").desc(),
        F.col("recommended_rating").desc_nulls_last(),
    )

    top_k_df = (
        scored.withColumn("rank", F.row_number().over(window_spec))
        .filter(F.col("rank") <= top_k)
    )
    return top_k_df


def query_single_movie(
    lsh_model: BucketedRandomProjectionLSHModel,
    featured_df: DataFrame,
    movie_id: str,
    top_k: int,
) -> DataFrame:
    target_rows = featured_df.filter(F.col("Movie_id") == movie_id).select("title", "features").limit(1).collect()
    if not target_rows:
        raise ValueError(f"Movie_id '{movie_id}' not found in dataset.")

    target_title = target_rows[0]["title"]
    target_vec = target_rows[0]["features"]
    print(f"[INFO] Querying Top-{top_k} recommendations for [{movie_id}] {target_title}")

    neighbors = (
        lsh_model.approxNearestNeighbors(featured_df, target_vec, numNearestNeighbors=top_k + 1, distCol="euclidean_dist")
        .filter(F.col("Movie_id") != movie_id)
        .withColumn("cosine_similarity", F.lit(1.0) - (F.pow(F.col("euclidean_dist"), 2) / F.lit(2.0)))
        .select("Movie_id", "title", "year_num", "genres", "rating_num", "director", "cosine_similarity")
        .orderBy(F.col("cosine_similarity").desc())
        .limit(top_k)
    )
    return neighbors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Spark MLlib Content-Based Movie Recommender")
    parser.add_argument("--input", required=True, help="HDFS input path (e.g., hdfs://namenode:9000/data/movies.tsv)")
    parser.add_argument("--output", required=True, help="HDFS output directory for Parquet recommendations and models")
    parser.add_argument("--sep", default="\t", help="Field delimiter (default: tab)")
    parser.add_argument("--top-k", type=int, default=10, help="Number of recommendations per movie")
    parser.add_argument("--min-df", type=float, default=2.0, help="Minimum document frequency for CountVectorizer")
    parser.add_argument("--max-vocab-actors", type=int, default=20000, help="Max actor vocabulary size")
    parser.add_argument("--max-vocab-directors", type=int, default=10000, help="Max director vocabulary size")
    parser.add_argument("--max-vocab-title", type=int, default=15000, help="Max title token vocabulary size")
    parser.add_argument("--lsh-tables", type=int, default=5, help="Number of LSH hash tables")
    parser.add_argument("--bucket-length", type=float, default=1.5, help="LSH bucket length (higher = higher recall, slower)")
    parser.add_argument(
        "--distance-threshold",
        type=float,
        default=1.15,
        help="Max Euclidean distance for batch join (1.15 => cosine >= 0.34)",
    )
    parser.add_argument("--min-votes-quantile", type=float, default=0.70, help="Votes quantile for Bayesian rating")
    parser.add_argument("--query-id", default=None, help="Optional single Movie_id to query instead of full batch join")
    parser.add_argument("--save-models", action="store_true", help="Persist fitted Spark MLlib models to HDFS")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    spark = (
        SparkSession.builder.appName("MovieContentBasedRecommender")
        .config("spark.hadoop.fs.defaultFS", "hdfs://namenode:9000")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.sql.shuffle.partitions", "32")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    try:
        movies_df = load_and_clean_movies(
            spark=spark,
            input_path=args.input,
            sep=args.sep,
            min_votes_quantile=args.min_votes_quantile,
        )

        stage1_model, stage2_model, lsh_model, featured_df = build_and_fit_feature_pipelines(
            df=movies_df,
            min_df=args.min_df,
            max_vocab_actors=args.max_vocab_actors,
            max_vocab_directors=args.max_vocab_directors,
            max_vocab_title=args.max_vocab_title,
            lsh_tables=args.lsh_tables,
            bucket_length=args.bucket_length,
        )

        if args.save_models:
            stage1_model.write().overwrite().save(f"{args.output}/models/stage1_extractors")
            stage2_model.write().overwrite().save(f"{args.output}/models/stage2_assembler")
            lsh_model.write().overwrite().save(f"{args.output}/models/lsh_model")
            featured_df.write.mode("overwrite").parquet(f"{args.output}/movie_features.parquet")
            print(f"[INFO] Saved models and feature vectors to {args.output}")

        if args.query_id:
            recs = query_single_movie(lsh_model, featured_df, args.query_id, args.top_k)
            recs.show(args.top_k, truncate=False)
        else:
            batch_recs = generate_batch_recommendations(
                lsh_model=lsh_model,
                featured_df=featured_df,
                distance_threshold=args.distance_threshold,
                top_k=args.top_k,
            )
            out_parquet = f"{args.output}/recommendations.parquet"
            batch_recs.write.mode("overwrite").parquet(out_parquet)
            print(f"[INFO] Wrote batch Top-{args.top_k} recommendations to {out_parquet}")
            batch_recs.show(20, truncate=False)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()

```

---

### 3. Execution Workflow (Windows PowerShell)

#### Step 1: Enforce LF Line Endings on `hadoop.env`

```powershell
(Get-Content .\config\hadoop.env -Raw) -replace "`r`n","`n" | Set-Content .\config\hadoop.env -NoNewline

```

#### Step 2: Build and Start the Cluster

```powershell
docker compose up -d --build

```

Verify services are healthy:

- HDFS NameNode UI: `http://localhost:9870` (confirm 1 Live DataNode under _Datanodes_)
- Spark Master UI: `http://localhost:8080` (confirm 2 Alive Workers, 4 total cores, 4 GiB total memory)

#### Step 3: Ingest Dataset into HDFS

Place your dataset at `.\data\movies.tsv`, then push it from the NameNode container into HDFS:

```powershell
docker exec namenode hdfs dfs -mkdir -p /data /output
docker exec namenode hdfs dfs -put -f /data/movies.tsv /data/movies.tsv
docker exec namenode hdfs dfs -ls -h /data

```

#### Step 4: Submit the Spark MLlib Job

**Mode A — Full Batch Top-10 Recommendations (Saved to HDFS as Parquet + Models):**

```powershell
docker exec spark-master /opt/spark/bin/spark-submit `
  --master spark://spark-master:7077 `
  --deploy-mode client `
  --driver-memory 1g `
  --executor-memory 1536m `
  --total-executor-cores 4 `
  /opt/spark-jobs/content_recommender.py `
  --input hdfs://namenode:9000/data/movies.tsv `
  --output hdfs://namenode:9000/output/recsys `
  --top-k 10 `
  --min-df 2 `
  --lsh-tables 5 `
  --bucket-length 1.5 `
  --distance-threshold 1.15 `
  --save-models

```

_(If your file is comma-separated instead of tab-separated, append `--sep ","`. For tiny test datasets under 100 rows, set `--min-df 1`.)_

**Mode B — Single Movie Query (Interactive Console Output):**

```powershell
docker exec spark-master /opt/spark/bin/spark-submit `
  --master spark://spark-master:7077 `
  --driver-memory 1g `
  --executor-memory 1536m `
  /opt/spark-jobs/content_recommender.py `
  --input hdfs://namenode:9000/data/movies.tsv `
  --output hdfs://namenode:9000/output/recsys `
  --query-id tt1375666 `
  --top-k 10

```

#### Step 5: Verify HDFS Output

```powershell
docker exec namenode hdfs dfs -ls -h /output/recsys/recommendations.parquet

```

---

### Operational Tuning & Edge Cases

- **Memory Pressure on Docker Desktop:** If workers exit with code `137` (OOMKilled), either increase WSL2 memory in `%USERPROFILE%\.wslconfig` (`memory=8GB`) or reduce `--lsh-tables` (e.g., to `3`) and tighten `--distance-threshold` (e.g., to `0.95`, corresponding to $\cos\theta \ge 0.55$).
- **Cold-Start / Sparse Rows:** Movies missing `director` and `actors` still produce valid unit vectors from `genres`, `title`, and imputed numerical features; `BucketedRandomProjectionLSH` handles zero-subspace blocks without throwing exceptions.
- **Duplicate Candidates Across LSH Tables:** `approxSimilarityJoin` internally deduplicates `(datasetA, datasetB)` pairs across hash tables and retains the exact Euclidean distance, so no post-join deduplication is required.

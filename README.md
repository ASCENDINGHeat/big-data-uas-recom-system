# IMDb Content-Based Movie Recommendation System

End-to-end Big Data pipeline for content-based movie recommendation using **DuckDB** (low-memory ETL), **Apache Hadoop HDFS** (distributed storage), and **Apache Spark MLlib** (`BucketedRandomProjectionLSH` over weighted, L2-normalized multi-modal feature vectors).

---

## Project Structure

```text
.
├── conf/
│   ├── core-site.xml          # HDFS fs.defaultFS (hdfs://namenode:8020)
│   └── hdfs-site.xml          # HDFS replication, storage paths, permissions
├── data/
│   ├── raw/                   # Raw IMDb *.tsv.gz files (gitignored)
│   ├── movies.tsv             # Cleaned full movie dataset (271,477 rows, gitignored)
│   └── movies_sample_5k.tsv   # 5,500-row random sample for low-RAM testing (gitignored)
├── docs/
│   └── agy.md                 # Original architecture notes & reference design
├── jobs/
│   └── content_recommender.py # PySpark MLlib TF-IDF + LSH recommendation pipeline
├── scripts/
│   └── join_imdb.py           # Memory-bounded DuckDB ETL join script
├── Dockerfile.spark           # apache/spark:3.5.6 + python3-numpy + curl
├── docker-compose.yml         # HDFS (1 NameNode, 2 DataNodes) + Spark (1 Master, 2 Workers)
├── .gitignore
└── README.md
```

---

## Prerequisites

- **Linux** with Docker Engine & Docker Compose (`docker compose`)
- **Python 3** (standard library only; no external pip packages needed)
- **DuckDB CLI** (`/usr/bin/duckdb`)
- Raw IMDb non-commercial datasets placed in `data/raw/`:
  - `title.basics.tsv.gz`
  - `title.ratings.tsv.gz`
  - `title.crew.tsv.gz`
  - `title.principals.tsv.gz`
  - `name.basics.tsv.gz`
  - *(Note: `title.akas.tsv.gz` and `title.episode.tsv.gz` are skipped automatically.)*

---

## Step 1: ETL & Null-Row Removal (DuckDB)

[`scripts/join_imdb.py`](scripts/join_imdb.py) streams the `.tsv.gz` files directly through the native `duckdb` CLI with bounded RAM (`--memory-limit 2GB`, `--threads 2`, `preserve_insertion_order = false`, and workspace disk spill), drops all rows containing `\N` / `NULL` values, resolves `nconst` IDs to director and top-billed actor names, and writes `data/movies.tsv`.

**Full clean dataset (`271,477` movies, `0` null rows):**
```bash
python3 scripts/join_imdb.py --memory-limit 2GB --threads 2
```

**Optional: Create a 5,500-row random sample for low-RAM local testing:**
```bash
duckdb :memory: -bail -c "COPY (SELECT * FROM read_csv('data/movies.tsv', delim='\t', header=true, quote='', escape='') USING SAMPLE 5500 ROWS (reservoir, 42)) TO 'data/movies_sample_5k.tsv' (FORMAT CSV, DELIMITER '\t', HEADER true);"
```

*(Alternatively, filter by popularity with `python3 scripts/join_imdb.py --min-votes 500`.)*

---

## Step 2: Start the HDFS + Spark Cluster

```bash
docker compose up -d --build
```

### Cluster Web UIs

| Service | URL |
| --- | --- |
| HDFS NameNode | `http://localhost:9870` |
| HDFS DataNode 1 / 2 | `http://localhost:9864` / `http://localhost:9865` |
| Spark Master | `http://localhost:8080` |
| Spark Worker 1 / 2 | `http://localhost:8081` / `http://localhost:8082` |
| Spark App UI (active job) | `http://localhost:4040` |

---

## Step 3: Ingest Dataset into HDFS

```bash
docker exec namenode /opt/hadoop/bin/hdfs dfs -mkdir -p /data /output
docker exec namenode /opt/hadoop/bin/hdfs dfs -put -f /data/movies_sample_5k.tsv /data/movies_sample_5k.tsv
docker exec namenode /opt/hadoop/bin/hdfs dfs -ls -h /data
```

---

## Step 4: Run Spark MLlib Content-Based Recommender

### Mode A — Single-Movie Query (Interactive Console Output)

Example using `tt0266697` (*Kill Bill: Vol. 1*) from `movies_sample_5k.tsv`:

```bash
docker exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --driver-memory 1g --executor-memory 1536m /opt/spark-jobs/content_recommender.py --input hdfs://namenode:8020/data/movies_sample_5k.tsv --output hdfs://namenode:8020/output/recsys_5k --shuffle-partitions 16 --query-id tt0266697 --top-k 10
```

### Mode B — Batch Top-10 Recommendations (Parquet + Saved Models in HDFS)

```bash
docker exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --deploy-mode client --driver-memory 1g --executor-memory 1536m --total-executor-cores 4 /opt/spark-jobs/content_recommender.py --input hdfs://namenode:8020/data/movies_sample_5k.tsv --output hdfs://namenode:8020/output/recsys_5k --top-k 10 --lsh-tables 3 --bucket-length 0.3 --distance-threshold 0.95 --shuffle-partitions 32 --save-models
```

Verify output in HDFS:
```bash
docker exec namenode /opt/hadoop/bin/hdfs dfs -ls -h /output/recsys_5k
```

---

## Pipeline Architecture & Tuning Notes

- **Feature Modalities & Weights:** Each modality is independently L2-normalized before applying $\sqrt{w_m}$ scaling so linear contributions to cosine similarity match:
  - `genres` (35%), `director` (25%), `actors` (20%), `title` (10%), `numeric` (`year`, `runtime`, Bayesian `weighted_rating`, `log_votes` — 10%).
- **Cosine Similarity via LSH:** Because the assembled feature vector is re-normalized to unit L2 norm ($\|\hat{u}\|_2 = 1$), Euclidean distance from `BucketedRandomProjectionLSH` maps monotonically to cosine similarity:
  $$\cos\theta = 1 - \frac{d_{\text{euclidean}}^2}{2}$$
- **Memory Tuning:** For larger catalogs, lower `--bucket-length` (e.g. `0.2`–`0.3`), tighten `--distance-threshold` (e.g. `0.95` $\Rightarrow \cos\theta \ge 0.55$), reduce `--lsh-tables` (e.g. `3`), or pre-filter by `--min-votes` in `scripts/join_imdb.py`.

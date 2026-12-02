# IMDb Content-Based Movie Recommendation System

An end-to-end Big Data pipeline for content-based movie recommendation built on **DuckDB** (memory-bounded out-of-core ETL), **Apache Hadoop HDFS** (distributed storage), and **Apache Spark MLlib** (`BucketedRandomProjectionLSH` over weighted, L2-normalized multi-modal feature vectors).

---

## Table of Contents

1. [System Architecture](#system-architecture)
2. [Project Structure](#project-structure)
3. [Dataset Specification](#dataset-specification)
4. [Recommendation Methodology](#recommendation-methodology)
5. [Cluster & Container Specification](#cluster--container-specification)
6. [Prerequisites](#prerequisites)
7. [Step-by-Step Execution Guide](#step-by-step-execution-guide)
8. [CLI Reference](#cli-reference)
9. [Windows (Docker Desktop & WSL2) Guide](#windows-docker-desktop--wsl2-guide)
10. [Performance Tuning & Troubleshooting](#performance-tuning--troubleshooting)

---

## System Architecture

```mermaid
flowchart LR
    RAW["Raw IMDb *.tsv.gz<br/>(~2.0 GB compressed)"] -->|"DuckDB CLI<br/>(2 GB RAM limit, disk spill)"| ETL["scripts/join_imdb.py<br/>Filter movies, drop NULLs,<br/>resolve nconst → names"]
    ETL --> TSV["data/movies.tsv (271,477 rows)<br/>data/movies_sample_5k.tsv (5,500 rows)"]
    TSV -->|"hdfs dfs -put"| HDFS["Apache Hadoop HDFS<br/>1 NameNode + 2 DataNodes<br/>(hdfs://namenode:8020)"]
    HDFS -->|"Spark Standalone<br/>1 Master + 2 Workers"| S1["Stage 1: Per-Modality<br/>TF-IDF / StandardScaler<br/>+ L2 Normalization"]
    S1 --> S2["Stage 2: sqrt(w) Weighting<br/>+ VectorAssembler<br/>+ Unit L2 Normalization"]
    S2 --> LSH["BucketedRandomProjectionLSH"]
    LSH -->|"Mode A: --query-id"| Q["Single-Movie Top-K<br/>(Console Output)"]
    LSH -->|"Mode B: Batch Join"| OUT["HDFS Parquet Output<br/>recommendations.parquet<br/>+ Saved MLlib Models"]
```

---

## Project Structure

```text
.
├── api/
│   ├── static/
│   │   └── index.html         # Interactive Demo Web UI (served at /)
│   ├── app.py                 # FastAPI REST service (HDFS Parquet + TF-IDF fallback)
│   ├── Dockerfile             # Lightweight python:3.12-slim API container
│   └── requirements.txt       # API Python dependencies
├── conf/
│   ├── core-site.xml          # HDFS fs.defaultFS (hdfs://namenode:8020)
│   └── hdfs-site.xml          # Replication factor, data dirs, HTTP addresses, permissions
├── data/
│   ├── raw/                   # Raw IMDb *.tsv.gz archives (gitignored)
│   ├── movies.tsv             # Cleaned full movie dataset (271,477 rows, 54.6 MB)
│   ├── imdb_movies_clean.tsv  # Popular movies (votes >= 1,000; 47,431 rows, 6.2 MB)
│   └── movies_sample_5k.tsv   # Reproducible 5,500-row random sample (1.1 MB)
├── docs/
│   └── agy.md                 # Original reference design & architecture notes
├── jobs/
│   └── content_recommender.py # PySpark MLlib feature pipeline & LSH recommender
├── scripts/
│   └── join_imdb.py           # Zero-dependency Python wrapper around native DuckDB CLI
├── Dockerfile.spark           # apache/spark:3.5.6 + python3-numpy + curl
├── docker-compose.yml         # HDFS + Spark Standalone cluster definition
├── .gitignore
└── README.md
```

---

## Dataset Specification

### Raw IMDb Source Files (`data/raw/`)

Downloaded from the [IMDb Non-Commercial Datasets](https://datasets.imdbws.com/):

| File | Compressed Size | Used? | Purpose in Pipeline |
| --- | --- | --- | --- |
| `title.basics.tsv.gz` | ~231 MB | Yes | Core movie metadata (`tconst`, `titleType='movie'`, `primaryTitle`, `startYear`, `runtimeMinutes`, `genres`) |
| `title.ratings.tsv.gz` | ~8.8 MB | Yes | `averageRating` and `numVotes` |
| `title.crew.tsv.gz` | ~84 MB | Yes | Director `nconst` IDs per title |
| `title.principals.tsv.gz` | ~793 MB | Yes | Top-billed `actor`/`actress` `nconst` IDs ordered by `ordering` |
| `name.basics.tsv.gz` | ~314 MB | Yes | Resolves `nconst` IDs to human-readable `primaryName` |
| `title.akas.tsv.gz` | ~526 MB | No | Localized/alternate regional titles (not needed for content similarity) |
| `title.episode.tsv.gz` | ~56 MB | No | TV episode hierarchy (pipeline filters strictly to `titleType = 'movie'`) |

### Cleaned Output Schema (`data/movies.tsv` & `data/movies_sample_5k.tsv`)

All `\N` markers and empty strings are removed via `INNER JOIN` + `NOT NULL` filtering. Embedded tabs, newlines, and literal double-quotes are sanitized so Spark's TSV parser never drops rows.

| Column | Type | Source | Cleaning / Transformation |
| --- | --- | --- | --- |
| `Movie_id` | `string` | `title.basics.tconst` | Non-null, deduplicated primary key |
| `title` | `string` | `title.basics.primaryTitle` | Trimmed; tabs, CR/LF, and `"` stripped |
| `year` | `int` | `title.basics.startYear` | Cast to integer; non-null |
| `runtime` | `int` | `title.basics.runtimeMinutes` | Cast to integer; strictly `> 0` |
| `genres` | `string` | `title.basics.genres` | Comma-separated genre tags; non-null |
| `rating` | `double` | `title.ratings.averageRating` | Cast to double; non-null |
| `votes` | `bigint` | `title.ratings.numVotes` | Cast to integer; `>= --min-votes` |
| `director` | `string` | `title.crew` + `name.basics` | Comma-separated distinct director names; non-null |
| `actors` | `string` | `title.principals` + `name.basics` | Top `--max-actors` (default `10`) ordered by billing `ordering`; non-null |

### Included Datasets

| Dataset | Rows | Null Rows | File Size | Recommended Use |
| --- | --- | --- | --- | --- |
| `data/movies.tsv` | 271,477 | 0 | 54.6 MB | Full IMDb catalog (requires higher RAM or `--min-votes` filtering for batch LSH) |
| `data/imdb_movies_clean.tsv` | 47,431 | 0 | 6.2 MB | Curated popular catalog (`votes >= 1,000`), reformatted to TSV with nulls and duplicate cast removed |
| `data/movies_sample_5k.tsv` | 5,500 | 0 | 1.1 MB | Fast local testing & low-RAM batch LSH verification (reservoir sample, seed `42`) |

Notable titles in `data/movies_sample_5k.tsv` for `--query-id` testing:
- `tt0266697` — *Kill Bill: Vol. 1* (2003)
- `tt6966692` — *Green Book* (2018)
- `tt11286314` — *Don't Look Up* (2021)
- `tt1477834` — *Aquaman* (2018)
- `tt1408101` — *Star Trek Into Darkness* (2013)

---

## Recommendation Methodology

### Algorithm Selection

| Approach | Complexity (All-Pairs) | Continuous Features | Notes |
| --- | --- | --- | --- |
| Brute-Force Cross-Join | $O(N^2 \cdot d)$ | Native | Explodes memory/shuffle above ~50k movies |
| `MinHashLSH` (Jaccard) | $O(N \cdot L + K_{\text{cand}})$ | Lossy binning required | Fails on all-zero sparse vectors |
| **Weighted L2-Normalized `BucketedRandomProjectionLSH` (Used)** | $O(N \cdot L + K_{\text{cand}})$ | Native (`StandardScaler`) | Exact cosine recovery from Euclidean distance; handles sparse/cold-start rows |

### Feature Engineering Pipeline (`jobs/content_recommender.py`)

All transformations execute natively in Spark Catalyst JVM codegen (**zero Python UDFs**):

1. **Entity Normalization:** Splits multi-valued fields (`genres`, `director`, `actors`) on `,`/`|`, lowercases, removes punctuation, and replaces internal whitespace with `_` (e.g., `"Quentin Tarantino"` $\rightarrow$ `quentin_tarantino`) to prevent cross-entity token collisions.
2. **Bayesian Weighted Rating & Log Votes:**

   ```math
   \text{weighted\_rating} = \frac{v}{v + m} \cdot R + \frac{m}{v + m} \cdot C
   ```

   where $R$ is `rating`, $v$ is `votes`, $C$ is the catalog mean rating, and $m$ is the `--min-votes-quantile` (default `0.70`) vote threshold. Vote counts are also log-transformed via $\ln(1 + v)$.
3. **Stage 1 — Per-Modality Extraction & L2 Normalization:**
   - `title`: `RegexTokenizer` $\rightarrow$ `StopWordsRemover` $\rightarrow$ `CountVectorizer` $\rightarrow$ `IDF` $\rightarrow$ L2 `Normalizer`
   - `genres`, `director`, `actors`: `CountVectorizer` $\rightarrow$ `IDF` $\rightarrow$ L2 `Normalizer`
   - `numeric` (`year`, `runtime`, `weighted_rating`, `log_votes`): median `Imputer` $\rightarrow$ `VectorAssembler` $\rightarrow$ `StandardScaler` $\rightarrow$ L2 `Normalizer`
4. **Stage 2 — Modality Weighting & Assembly:**
   Each unit-norm modality vector $\hat{u}_m$ is scaled by $\sqrt{w_m}$ via `ElementwiseProduct` so that its contribution to the final dot product (cosine similarity) equals $w_m$ linearly:

   | Modality | Weight ($w_m$) | Scaling Factor ($\sqrt{w_m}$) |
   | --- | --- | --- |
   | `genres` | `0.35` | `0.5916` |
   | `director` | `0.25` | `0.5000` |
   | `actors` | `0.20` | `0.4472` |
   | `title` | `0.10` | `0.3162` |
   | `numeric` | `0.10` | `0.3162` |

   The weighted blocks are concatenated with `VectorAssembler` and re-normalized to unit L2 norm ($\Vert \hat{v} \Vert_2 = 1$).
5. **Cosine Similarity from LSH Euclidean Distance:**
   For unit vectors $\hat{u}, \hat{v} \in \mathbb{R}^d$:

   ```math
   \Vert \hat{u} - \hat{v} \Vert_2^2 = 2(1 - \cos\theta) \implies \cos\theta = 1 - \frac{d_{\text{euclidean}}^2}{2}
   ```

---

## Cluster & Container Specification

Defined in [`docker-compose.yml`](docker-compose.yml) on bridge network `bigdata-net`:

| Service | Image | Role | Memory / Cores | Host Ports |
| --- | --- | --- | --- | --- |
| `namenode` | `apache/hadoop:3.4.3` | HDFS NameNode (auto-formats on first start) | `1024m` heap | `9870` (UI), `8020` (RPC) |
| `datanode1` | `apache/hadoop:3.4.3` | HDFS DataNode 1 (alias `datanode`) | `1024m` heap | `9864` (UI) |
| `datanode2` | `apache/hadoop:3.4.3` | HDFS DataNode 2 | `1024m` heap | `9865` (UI) |
| `spark-master` | `movie-recsys-spark:3.5.6` | Spark Standalone Master | `512m` daemon | `8080` (UI), `7077` (RPC), `4040` (App UI) |
| `spark-worker-1` | `movie-recsys-spark:3.5.6` | Spark Worker 1 | `2g` / 2 cores | `8081` (UI) |
| `spark-worker-2` | `movie-recsys-spark:3.5.6` | Spark Worker 2 | `2g` / 2 cores | `8082` (UI) |
| `recsys-api` | `movie-recsys-api:latest` | FastAPI Demo API & Web UI | ~150 MB | `8000` (UI & `/docs`) |

[`Dockerfile.spark`](Dockerfile.spark) extends `apache/spark:3.5.6` with `python3-numpy` (required by `pyspark.ml.linalg`) and `curl` (used by container healthchecks).

---

## Prerequisites

- **OS:** Linux (tested with Docker Engine + Docker Compose v2)
- **Python 3:** Standard library only (no `pip` packages required for ETL)
- **DuckDB CLI:** `/usr/bin/duckdb` (tested with `v2.0.1`)
- **RAM:** At least 6–8 GB available host RAM for running the 6-container HDFS + Spark stack comfortably

---

## Step-by-Step Execution Guide

All commands below are written as single lines for safe copy-pasting in `bash` and `zsh`.

### 1. (Optional) Regenerate Joined Dataset from Raw IMDb Archives

Skip this step if you are using the pre-built `data/movies.tsv` or `data/movies_sample_5k.tsv` already in `data/`.

```bash
python3 scripts/join_imdb.py --memory-limit 2GB --threads 2
```

To generate a smaller catalog filtered by vote count (e.g. movies with at least 500 votes):
```bash
python3 scripts/join_imdb.py --min-votes 500 --output data/movies_v500.tsv --memory-limit 2GB --threads 2
```

To recreate the 5,500-row random test sample:
```bash
duckdb :memory: -bail -c "COPY (SELECT * FROM read_csv('data/movies.tsv', delim='\t', header=true, quote='', escape='') USING SAMPLE 5500 ROWS (reservoir, 42)) TO 'data/movies_sample_5k.tsv' (FORMAT CSV, DELIMITER '\t', HEADER true);"
```

### 2. Build and Start the Cluster

```bash
docker compose up -d --build
```

Verify containers and Web UIs:
- Check container health: `docker compose ps`
- HDFS NameNode UI: `http://localhost:9870` (confirm 2 live DataNodes)
- Spark Master UI: `http://localhost:8080` (confirm 2 alive Workers, 4 cores, 4 GiB total memory)

### 3. Ingest Dataset into HDFS

```bash
docker exec namenode /opt/hadoop/bin/hdfs dfs -mkdir -p /data /output
```
```bash
docker exec namenode /opt/hadoop/bin/hdfs dfs -put -f /data/movies_sample_5k.tsv /data/movies_sample_5k.tsv
```
```bash
docker exec namenode /opt/hadoop/bin/hdfs dfs -ls -h /data
```

*(To ingest the full dataset instead, replace `movies_sample_5k.tsv` with `movies.tsv`.)*

### 4. Run Spark MLlib Recommendations

#### Mode A — Single-Movie Nearest-Neighbor Query (Fast Interactive Test)

Query Top-10 movies similar to `tt0266697` (*Kill Bill: Vol. 1*):
```bash
docker exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --driver-memory 1g --executor-memory 1536m /opt/spark-jobs/content_recommender.py --input hdfs://namenode:8020/data/movies_sample_5k.tsv --output hdfs://namenode:8020/output/recsys_5k --shuffle-partitions 16 --query-id tt0266697 --top-k 10
```

#### Mode B — Full Batch Top-10 Parquet Export + Model Persistence

```bash
docker exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --deploy-mode client --driver-memory 1g --executor-memory 1536m --total-executor-cores 4 /opt/spark-jobs/content_recommender.py --input hdfs://namenode:8020/data/movies_sample_5k.tsv --output hdfs://namenode:8020/output/recsys_5k --top-k 10 --lsh-tables 3 --bucket-length 0.3 --distance-threshold 0.95 --shuffle-partitions 32 --save-models
```

### 5. Verify HDFS Outputs & Open the Demo UI / API

```bash
docker exec namenode /opt/hadoop/bin/hdfs dfs -ls -h /output/recsys_5k
```
```bash
docker exec namenode /opt/hadoop/bin/hdfs dfs -ls -h /output/recsys_5k/recommendations.parquet
```

Open the interactive Demo Web UI or REST API docs in your browser:
- **Demo Web UI:** `http://localhost:8000` (click **Sync HDFS** after running Mode B to load Spark's `recommendations.parquet` via WebHDFS)
- **Swagger / OpenAPI Docs:** `http://localhost:8000/docs`

#### REST API Endpoints

| Method & Endpoint | Description |
| --- | --- |
| `GET /` | Interactive Demo Web UI |
| `GET /api/health` | Catalog count & HDFS Parquet sync status |
| `GET /api/movies/search?q=inception&limit=10` | Search by title, director, actor, or `Movie_id` |
| `GET /api/movies/popular?limit=12&genre=Action` | Top popular movies (optional genre filter) |
| `GET /api/movies/{movie_id}` | Full metadata for a single movie |
| `GET /api/recommendations/{movie_id}?top_k=10` | Top-K recommendations (`spark_hdfs_parquet` or `tfidf_fallback`) |
| `POST /api/reload?hdfs_path=/output/...` | Re-sync `recommendations.parquet` from HDFS without restarting |

### 6. Stop / Clean Up Cluster

```bash
# Stop containers (preserves HDFS volumes)
docker compose down

# Stop containers AND delete HDFS volumes
docker compose down -v
```

---

## CLI Reference

### `scripts/join_imdb.py`

| Flag | Default | Description |
| --- | --- | --- |
| `--input-dir` | `./data/raw` | Directory containing raw IMDb `*.tsv.gz` files |
| `--output` | `./data/movies.tsv` | Output path (`.tsv`, `.tsv.gz`, or `.parquet`) |
| `--memory-limit` | `2GB` | DuckDB RAM cap (e.g., `1GB`, `2GB`, `4GB`) |
| `--threads` | `2` | DuckDB worker threads (fewer threads = lower peak RAM) |
| `--temp-dir` | `./.duckdb_tmp` | Disk spill directory (avoids RAM-backed Linux `/tmp` tmpfs) |
| `--min-votes` | `0` | Minimum `numVotes` filter |
| `--max-actors` | `10` | Maximum top-billed actors/actresses kept per movie |
| `--include-adult` | `false` | Include `isAdult = 1` titles |
| `--duckdb-bin` | auto (`PATH`) | Explicit path to `duckdb` CLI binary |

### `jobs/content_recommender.py`

| Flag | Default | Description |
| --- | --- | --- |
| `--input` | *(required)* | HDFS input path (`.tsv`, `.csv`, or `.parquet`) |
| `--output` | *(required)* | HDFS output directory for Parquet & models |
| `--sep` | `\t` | Field delimiter for CSV/TSV inputs |
| `--top-k` | `10` | Number of recommendations per movie |
| `--min-df` | `2.0` | Minimum document frequency for `CountVectorizer` (use `1` on tiny datasets) |
| `--max-vocab-actors` | `20000` | Maximum actor vocabulary size |
| `--max-vocab-directors` | `10000` | Maximum director vocabulary size |
| `--max-vocab-title` | `15000` | Maximum title token vocabulary size |
| `--lsh-tables` | `5` | Number of `BucketedRandomProjectionLSH` hash tables |
| `--bucket-length` | `0.3` | LSH bucket width for unit-norm vectors |
| `--distance-threshold` | `0.95` | Max Euclidean distance in batch join (`0.95` $\Rightarrow \cos\theta \ge 0.55$) |
| `--min-votes-quantile` | `0.70` | Quantile $m$ used in Bayesian weighted rating |
| `--shuffle-partitions` | `128` | `spark.sql.shuffle.partitions` value |
| `--query-id` | `None` | Run single-movie query for this `Movie_id` instead of batch join |
| `--save-models` | `false` | Persist Stage 1, Stage 2, LSH models and `movie_features.parquet` to HDFS |

---

## Windows (Docker Desktop & WSL2) Guide

The repository enforces LF line endings via [`.gitattributes`](.gitattributes), uses Docker named volumes for HDFS (avoiding NTFS `chmod`/`chown` issues), and uses POSIX paths inside [`scripts/join_imdb.py`](scripts/join_imdb.py).

1. **Enable WSL2 backend & allocate RAM:** Create or edit `%USERPROFILE%\.wslconfig`:
   ```ini
   [wsl2]
   memory=8GB
   processors=4
   ```
   Apply with `wsl --shutdown` in PowerShell, then restart Docker Desktop.
2. **Install DuckDB CLI (if running ETL natively on Windows):**
   ```powershell
   winget install DuckDB.cli
   python scripts\join_imdb.py --memory-limit 2GB --threads 2
   ```
   *(If `duckdb.exe` is not in `PATH`, pass `--duckdb-bin "C:\path\to\duckdb.exe"`.)*
3. **PowerShell vs. Git Bash:**
   - **PowerShell:** All single-line `docker compose` and `docker exec` commands in this README work as-is.
   - **Git Bash (MSYS2):** Prefix `docker exec` commands with `MSYS_NO_PATHCONV=1` so Git Bash does not rewrite Linux container paths (`/opt/spark/...` $\rightarrow$ `C:/Program Files/Git/...`):
     ```bash
     MSYS_NO_PATHCONV=1 docker exec namenode /opt/hadoop/bin/hdfs dfs -ls -h /data
     ```
4. **Best Performance:** Clone and run inside WSL2's native Linux filesystem (e.g., `~/big-data-uas-recom-system`, rather than `/mnt/c/...`) so Docker mounts avoid NTFS I/O overhead.

---

## Performance Tuning & Troubleshooting

- **Cluster hangs or OOMs on the full 271k dataset:**
  Batch `approxSimilarityJoin` across 271,477 movies generates a massive candidate shuffle on a 4 GB local Spark cluster. Use `data/movies_sample_5k.tsv` for local testing, or generate a filtered catalog (`python3 scripts/join_imdb.py --min-votes 500`), lower `--lsh-tables` to `3`, keep `--bucket-length` around `0.2`–`0.3`, and tighten `--distance-threshold` to `0.85`–`0.95`.
- **Why `--bucket-length` must stay small (`0.2`–`0.4`):**
  For unit-norm vectors ($\Vert \hat{v} \Vert_2 = 1$), each random Gaussian projection is distributed as $\mathcal{N}(0, 1)$. A large bucket length (such as `1.5`) hashes ~87% of all movies into just two buckets, collapsing LSH back into an $O(N^2)$ cross-join.
- **`zsh: command not found: --master`:**
  Occurs when copying multiline commands with trailing spaces after `\`. Use the single-line commands provided in this README.
- **`WARN NativeCodeLoader: Unable to load native-hadoop library`:**
  Harmless informational warning inside the Spark container; Java fallback codecs are used automatically.
- **HDFS `SafeModeException` right after `docker compose up`:**
  Wait 10–15 seconds for `datanode1` and `datanode2` to register with `namenode`, then retry `hdfs dfs -put`.

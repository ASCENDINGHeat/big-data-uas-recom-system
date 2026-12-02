"""FastAPI recommendation service & Demo UI backend.

Serves movie search, metadata, and Top-K content-based recommendations:
  1. Primary source: Precomputed Spark MLlib `recommendations.parquet` fetched
     from Hadoop HDFS via WebHDFS (no JVM required in the API container).
  2. Fallback source: In-memory weighted L2-normalized TF-IDF + cosine
     similarity mirroring `jobs/content_recommender.py` when HDFS Parquet is
     not yet generated or does not contain a queried movie.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import duckdb
import httpx
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, normalize


MOVIES_TSV = Path(os.getenv("MOVIES_TSV", "/data/imdb_movies_clean.tsv"))
HDFS_WEBHDFS_URL = os.getenv("HDFS_WEBHDFS_URL", "http://namenode:9870").rstrip("/")
HDFS_RECS_PATH = os.getenv("HDFS_RECS_PATH", "/output/recsys_5k/recommendations.parquet")
STATIC_DIR = Path(__file__).resolve().parent / "static"

MODALITY_WEIGHTS = {
    "genres": 0.35,
    "director": 0.25,
    "actors": 0.20,
    "title": 0.10,
    "numeric": 0.10,
}


def _normalize_entities(val: str) -> str:
    if not val:
        return ""
    tokens = []
    for part in re.split(r"[,|]", val):
        cleaned = re.sub(r"[^a-z0-9\s]", "", part.strip().lower())
        cleaned = re.sub(r"\s+", "_", cleaned).strip("_")
        if cleaned:
            tokens.append(cleaned)
    return " ".join(tokens)


class RecommenderStore:
    def __init__(self) -> None:
        self.con = duckdb.connect(":memory:")
        self.movies_by_id: dict[str, dict[str, Any]] = {}
        self.movie_ids: list[str] = []
        self.id_to_idx: dict[str, int] = {}
        self.feature_matrix: csr_matrix | None = None

        self.hdfs_loaded: bool = False
        self.hdfs_pair_count: int = 0
        self.hdfs_error: str | None = None
        self._parquet_tmp_dir: Path | None = None

    def load_catalog(self) -> None:
        if not MOVIES_TSV.is_file():
            raise FileNotFoundError(f"Movies TSV not found at {MOVIES_TSV}")

        tsv_sql = MOVIES_TSV.resolve().as_posix().replace("'", "''")
        self.con.execute(
            f"""
            CREATE OR REPLACE TABLE movies AS
            SELECT
                TRIM(Movie_id) AS movie_id,
                TRIM(title) AS title,
                TRY_CAST(year AS INTEGER) AS year,
                TRY_CAST(runtime AS INTEGER) AS runtime,
                TRIM(genres) AS genres,
                TRY_CAST(rating AS DOUBLE) AS rating,
                TRY_CAST(votes AS BIGINT) AS votes,
                TRIM(director) AS director,
                TRIM(actors) AS actors
            FROM read_csv('{tsv_sql}', delim='\t', header=true, quote='', escape='')
            WHERE Movie_id IS NOT NULL AND TRIM(Movie_id) <> ''
            """
        )

        rows = self.con.execute(
            """
            SELECT movie_id, title, year, runtime, genres, rating, votes, director, actors
            FROM movies
            """
        ).fetchall()

        self.movies_by_id.clear()
        self.movie_ids.clear()
        self.id_to_idx.clear()

        titles, genres_list, directors_list, actors_list = [], [], [], []
        years, runtimes, ratings, votes_list = [], [], [], []

        for idx, r in enumerate(rows):
            rec = {
                "movie_id": r[0],
                "title": r[1],
                "year": r[2],
                "runtime": r[3],
                "genres": [g.strip() for g in (r[4] or "").split(",") if g.strip()],
                "genres_raw": r[4] or "",
                "rating": r[5],
                "votes": r[6],
                "director": r[7] or "",
                "actors": [a.strip() for a in (r[8] or "").split(",") if a.strip()],
            }
            self.movies_by_id[rec["movie_id"]] = rec
            self.movie_ids.append(rec["movie_id"])
            self.id_to_idx[rec["movie_id"]] = idx

            titles.append(rec["title"])
            genres_list.append(_normalize_entities(rec["genres_raw"]))
            directors_list.append(_normalize_entities(rec["director"]))
            actors_list.append(_normalize_entities(r[8] or ""))
            years.append(float(r[2] or 2000))
            runtimes.append(float(r[3] or 100))
            ratings.append(float(r[5] or 6.0))
            votes_list.append(float(r[6] or 0))

        self._build_fallback_index(
            titles, genres_list, directors_list, actors_list, years, runtimes, ratings, votes_list
        )

    def _build_fallback_index(
        self,
        titles: list[str],
        genres_list: list[str],
        directors_list: list[str],
        actors_list: list[str],
        years: list[float],
        runtimes: list[float],
        ratings: list[float],
        votes_list: list[float],
    ) -> None:
        blocks = []

        def add_text_block(corpus: list[str], weight: float, max_features: int, min_df: int = 2) -> None:
            vec = TfidfVectorizer(
                token_pattern=r"(?u)\b\w+\b",
                min_df=min_df,
                max_features=max_features,
                norm="l2",
            )
            try:
                mat = vec.fit_transform(corpus)
                if mat.shape[1] > 0:
                    blocks.append(mat * math.sqrt(weight))
            except ValueError:
                pass

        add_text_block(genres_list, MODALITY_WEIGHTS["genres"], max_features=256, min_df=1)
        add_text_block(directors_list, MODALITY_WEIGHTS["director"], max_features=10000, min_df=2)
        add_text_block(actors_list, MODALITY_WEIGHTS["actors"], max_features=20000, min_df=2)
        add_text_block(titles, MODALITY_WEIGHTS["title"], max_features=15000, min_df=2)

        votes_arr = np.array(votes_list, dtype=np.float64)
        ratings_arr = np.array(ratings, dtype=np.float64)
        mean_rating = float(np.mean(ratings_arr)) if len(ratings_arr) else 6.0
        min_votes = max(float(np.quantile(votes_arr, 0.70)) if len(votes_arr) else 100.0, 1.0)
        weighted_rating = (votes_arr / (votes_arr + min_votes)) * ratings_arr + (
            min_votes / (votes_arr + min_votes)
        ) * mean_rating
        log_votes = np.log1p(np.maximum(votes_arr, 0.0))

        num_mat = np.column_stack([years, runtimes, weighted_rating, log_votes])
        num_scaled = StandardScaler().fit_transform(num_mat)
        num_norm = normalize(num_scaled, norm="l2") * math.sqrt(MODALITY_WEIGHTS["numeric"])
        blocks.append(csr_matrix(num_norm))

        combined = hstack(blocks, format="csr")
        self.feature_matrix = normalize(combined, norm="l2", copy=False)

    def sync_hdfs_parquet(self, hdfs_path: str | None = None) -> dict[str, Any]:
        target_path = (hdfs_path or HDFS_RECS_PATH).lstrip("/")
        list_url = f"{HDFS_WEBHDFS_URL}/webhdfs/v1/{target_path}?op=LISTSTATUS"

        tmp_dir = Path(tempfile.mkdtemp(prefix="hdfs_recs_"))
        try:
            with httpx.Client(timeout=15.0, follow_redirects=True) as client:
                resp = client.get(list_url)
                if resp.status_code != 200:
                    raise RuntimeError(f"WebHDFS LISTSTATUS returned HTTP {resp.status_code}")

                statuses = resp.json().get("FileStatuses", {}).get("FileStatus", [])
                parquet_files = [
                    s["pathSuffix"]
                    for s in statuses
                    if s.get("type") == "FILE" and s.get("pathSuffix", "").endswith(".parquet")
                ]
                if not parquet_files:
                    raise RuntimeError(f"No .parquet part files found at hdfs://namenode:8020/{target_path}")

                for fname in parquet_files:
                    open_url = f"{HDFS_WEBHDFS_URL}/webhdfs/v1/{target_path}/{fname}?op=OPEN"
                    with client.stream("GET", open_url) as r:
                        r.raise_for_status()
                        with open(tmp_dir / fname, "wb") as fh:
                            for chunk in r.iter_bytes():
                                fh.write(chunk)

            glob_sql = (tmp_dir / "*.parquet").as_posix().replace("'", "''")
            self.con.execute(
                f"""
                CREATE OR REPLACE TABLE hdfs_recs AS
                SELECT
                    source_movie_id,
                    recommended_movie_id,
                    CAST(cosine_similarity AS DOUBLE) AS cosine_similarity,
                    CAST(rank AS INTEGER) AS rank
                FROM read_parquet('{glob_sql}')
                """
            )
            self.hdfs_pair_count = int(self.con.execute("SELECT COUNT(*) FROM hdfs_recs").fetchone()[0])
            self.hdfs_loaded = self.hdfs_pair_count > 0
            self.hdfs_error = None

            if self._parquet_tmp_dir and self._parquet_tmp_dir.exists():
                shutil.rmtree(self._parquet_tmp_dir, ignore_errors=True)
            self._parquet_tmp_dir = tmp_dir
        except Exception as exc:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            self.hdfs_loaded = False
            self.hdfs_pair_count = 0
            self.hdfs_error = str(exc)

        return {
            "hdfs_loaded": self.hdfs_loaded,
            "hdfs_path": f"/{target_path}",
            "hdfs_pair_count": self.hdfs_pair_count,
            "hdfs_error": self.hdfs_error,
        }

    def recommend(self, movie_id: str, top_k: int) -> tuple[str, list[dict[str, Any]]]:
        if movie_id not in self.movies_by_id:
            raise KeyError(movie_id)

        if self.hdfs_loaded:
            rows = self.con.execute(
                """
                SELECT recommended_movie_id, cosine_similarity
                FROM hdfs_recs
                WHERE source_movie_id = ?
                ORDER BY rank ASC
                LIMIT ?
                """,
                [movie_id, top_k],
            ).fetchall()
            if rows:
                results = []
                for rec_id, sim in rows:
                    if rec_id in self.movies_by_id:
                        item = dict(self.movies_by_id[rec_id])
                        item["cosine_similarity"] = round(float(sim), 4)
                        results.append(item)
                if results:
                    return "spark_hdfs_parquet", results

        assert self.feature_matrix is not None
        idx = self.id_to_idx[movie_id]
        query_vec = self.feature_matrix[idx]
        scores = (self.feature_matrix @ query_vec.T).toarray().ravel()
        scores[idx] = -1.0

        k = min(top_k, len(scores) - 1)
        top_indices = np.argpartition(-scores, k)[:k]
        top_indices = top_indices[np.argsort(-scores[top_indices])]

        results = []
        for i in top_indices:
            rec = dict(self.movies_by_id[self.movie_ids[int(i)]])
            rec["cosine_similarity"] = round(float(scores[int(i)]), 4)
            results.append(rec)
        return "tfidf_fallback", results

    def close(self) -> None:
        self.con.close()
        if self._parquet_tmp_dir and self._parquet_tmp_dir.exists():
            shutil.rmtree(self._parquet_tmp_dir, ignore_errors=True)


store = RecommenderStore()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    store.load_catalog()
    store.sync_hdfs_parquet()
    yield
    store.close()


app = FastAPI(
    title="IMDb Content-Based Movie Recommender API",
    version="1.0.0",
    description="REST API & Demo UI serving Spark MLlib HDFS Parquet recommendations with live TF-IDF fallback.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
def serve_ui() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "dataset": str(MOVIES_TSV),
        "movie_count": len(store.movies_by_id),
        "hdfs_loaded": store.hdfs_loaded,
        "hdfs_path": HDFS_RECS_PATH,
        "hdfs_pair_count": store.hdfs_pair_count,
        "hdfs_error": store.hdfs_error,
    }


@app.post("/api/reload")
def reload_hdfs(hdfs_path: str | None = Query(default=None, description="Optional HDFS Parquet directory override")) -> dict[str, Any]:
    return store.sync_hdfs_parquet(hdfs_path=hdfs_path)


@app.get("/api/movies/search")
def search_movies(
    q: str = Query(..., min_length=1, description="Search by movie title, director, actor, or Movie_id"),
    limit: int = Query(10, ge=1, le=50),
) -> list[dict[str, Any]]:
    pattern = f"%{q.strip()}%"
    exact = q.strip().lower()
    rows = store.con.execute(
        """
        SELECT movie_id
        FROM movies
        WHERE LOWER(movie_id) = ?
           OR title ILIKE ?
           OR director ILIKE ?
           OR actors ILIKE ?
        ORDER BY
            CASE
                WHEN LOWER(movie_id) = ? THEN 0
                WHEN LOWER(title) = ? THEN 1
                WHEN LOWER(title) LIKE ? THEN 2
                ELSE 3
            END,
            votes DESC NULLS LAST
        LIMIT ?
        """,
        [exact, pattern, pattern, pattern, exact, exact, f"{exact}%", limit],
    ).fetchall()
    return [store.movies_by_id[r[0]] for r in rows]


@app.get("/api/movies/popular")
def popular_movies(
    limit: int = Query(12, ge=1, le=50),
    genre: str | None = Query(default=None, description="Optional genre filter (e.g., Action, Sci-Fi)"),
) -> list[dict[str, Any]]:
    if genre:
        rows = store.con.execute(
            """
            SELECT movie_id FROM movies
            WHERE genres ILIKE ?
            ORDER BY votes DESC NULLS LAST, rating DESC NULLS LAST
            LIMIT ?
            """,
            [f"%{genre.strip()}%", limit],
        ).fetchall()
    else:
        rows = store.con.execute(
            """
            SELECT movie_id FROM movies
            ORDER BY votes DESC NULLS LAST, rating DESC NULLS LAST
            LIMIT ?
            """,
            [limit],
        ).fetchall()
    return [store.movies_by_id[r[0]] for r in rows]


@app.get("/api/movies/{movie_id}")
def get_movie(movie_id: str) -> dict[str, Any]:
    movie = store.movies_by_id.get(movie_id)
    if not movie:
        raise HTTPException(status_code=404, detail=f"Movie '{movie_id}' not found")
    return movie


@app.get("/api/recommendations/{movie_id}")
def get_recommendations(
    movie_id: str,
    top_k: int = Query(10, ge=1, le=30),
) -> dict[str, Any]:
    if movie_id not in store.movies_by_id:
        raise HTTPException(status_code=404, detail=f"Movie '{movie_id}' not found")
    source, recs = store.recommend(movie_id, top_k=top_k)
    return {
        "source_engine": source,
        "query_movie": store.movies_by_id[movie_id],
        "top_k": len(recs),
        "recommendations": recs,
    }

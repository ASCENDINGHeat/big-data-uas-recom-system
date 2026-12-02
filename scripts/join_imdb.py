#!/usr/bin/env python3
"""Memory-efficient DuckDB ETL script to join IMDb gzipped TSV datasets.

Uses the native `duckdb` CLI (no external Python packages required) to stream
the raw IMDb `.tsv.gz` files directly without decompressing to disk, filter to
movies with complete non-null metadata, resolve director and actor IDs
(`nconst`) to names, and write a clean TSV (or Parquet) matching the schema
expected by `content_recommender.py` in `agy.md`:

    Movie_id, title, year, runtime, genres, rating, votes, director, actors

Unused IMDb files (`title.akas.tsv.gz`, `title.episode.tsv.gz`) are skipped.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path


REQUIRED_FILES = (
    "title.basics.tsv.gz",
    "title.ratings.tsv.gz",
    "title.crew.tsv.gz",
    "title.principals.tsv.gz",
    "name.basics.tsv.gz",
)


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Join IMDb gzipped TSVs and drop null-valued rows using DuckDB."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=repo_root / "data" / "raw",
        help="Directory containing IMDb *.tsv.gz files (default: ./data/raw).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "data" / "movies.tsv",
        help="Output file path (.tsv, .tsv.gz, or .parquet). Default: ./data/movies.tsv",
    )
    parser.add_argument(
        "--memory-limit",
        default="2GB",
        help="DuckDB memory limit, e.g. '1GB', '2GB', '4GB' (default: 2GB).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=2,
        help="Number of DuckDB worker threads; fewer threads = lower peak RAM (default: 2).",
    )
    parser.add_argument(
        "--temp-dir",
        type=Path,
        default=repo_root / ".duckdb_tmp",
        help=(
            "Disk spill directory for out-of-core joins. Defaults to a workspace "
            "subdirectory instead of /tmp (which is often RAM-backed tmpfs on Linux)."
        ),
    )
    parser.add_argument(
        "--min-votes",
        type=int,
        default=0,
        help="Optional minimum numVotes threshold (default: 0, keeps all rated movies).",
    )
    parser.add_argument(
        "--max-actors",
        type=int,
        default=10,
        help="Maximum number of top-billed actors/actresses per movie (default: 10).",
    )
    parser.add_argument(
        "--include-adult",
        action="store_true",
        help="Include adult titles (isAdult = 1). Excluded by default.",
    )
    parser.add_argument(
        "--duckdb-bin",
        default=None,
        help="Path to duckdb CLI binary (default: auto-detected from PATH).",
    )
    return parser.parse_args()


def sql_escape_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "''")


def build_join_query(
    input_dir: Path,
    min_votes: int,
    max_actors: int,
    include_adult: bool,
) -> str:
    basics_path = sql_escape_path(input_dir / "title.basics.tsv.gz")
    ratings_path = sql_escape_path(input_dir / "title.ratings.tsv.gz")
    crew_path = sql_escape_path(input_dir / "title.crew.tsv.gz")
    principals_path = sql_escape_path(input_dir / "title.principals.tsv.gz")
    names_path = sql_escape_path(input_dir / "name.basics.tsv.gz")

    adult_filter = "" if include_adult else "AND b.isAdult = '0'"

    return f"""
    WITH raw_basics AS (
        SELECT
            tconst,
            titleType,
            primaryTitle,
            isAdult,
            TRY_CAST(startYear AS INTEGER) AS startYear,
            TRY_CAST(runtimeMinutes AS INTEGER) AS runtimeMinutes,
            genres
        FROM read_csv(
            '{basics_path}',
            delim = '\t',
            header = true,
            nullstr = '\\N',
            quote = '',
            escape = '',
            auto_detect = false,
            columns = {{
                'tconst': 'VARCHAR',
                'titleType': 'VARCHAR',
                'primaryTitle': 'VARCHAR',
                'originalTitle': 'VARCHAR',
                'isAdult': 'VARCHAR',
                'startYear': 'VARCHAR',
                'endYear': 'VARCHAR',
                'runtimeMinutes': 'VARCHAR',
                'genres': 'VARCHAR'
            }}
        )
    ),
    raw_ratings AS (
        SELECT
            tconst,
            TRY_CAST(averageRating AS DOUBLE) AS averageRating,
            TRY_CAST(numVotes AS BIGINT) AS numVotes
        FROM read_csv(
            '{ratings_path}',
            delim = '\t',
            header = true,
            nullstr = '\\N',
            quote = '',
            escape = '',
            auto_detect = false,
            columns = {{
                'tconst': 'VARCHAR',
                'averageRating': 'VARCHAR',
                'numVotes': 'VARCHAR'
            }}
        )
    ),
    valid_movies AS (
        SELECT
            b.tconst,
            TRIM(REGEXP_REPLACE(b.primaryTitle, '[\\t\\r\\n"]+', ' ', 'g')) AS title,
            b.startYear AS year,
            b.runtimeMinutes AS runtime,
            TRIM(b.genres) AS genres,
            r.averageRating AS rating,
            r.numVotes AS votes
        FROM raw_basics b
        INNER JOIN raw_ratings r
            ON b.tconst = r.tconst
        WHERE b.titleType = 'movie'
            {adult_filter}
            AND b.tconst IS NOT NULL AND TRIM(b.tconst) <> ''
            AND b.primaryTitle IS NOT NULL AND TRIM(b.primaryTitle) <> ''
            AND b.startYear IS NOT NULL
            AND b.runtimeMinutes IS NOT NULL AND b.runtimeMinutes > 0
            AND b.genres IS NOT NULL AND TRIM(b.genres) <> ''
            AND r.averageRating IS NOT NULL
            AND r.numVotes IS NOT NULL AND r.numVotes >= {int(min_votes)}
    ),
    raw_names AS (
        SELECT
            nconst,
            TRIM(REGEXP_REPLACE(primaryName, '[\\t\\r\\n"]+', ' ', 'g')) AS primaryName
        FROM read_csv(
            '{names_path}',
            delim = '\t',
            header = true,
            nullstr = '\\N',
            quote = '',
            escape = '',
            auto_detect = false,
            columns = {{
                'nconst': 'VARCHAR',
                'primaryName': 'VARCHAR',
                'birthYear': 'VARCHAR',
                'deathYear': 'VARCHAR',
                'primaryProfession': 'VARCHAR',
                'knownForTitles': 'VARCHAR'
            }}
        )
        WHERE nconst IS NOT NULL
            AND primaryName IS NOT NULL
            AND TRIM(primaryName) <> ''
    ),
    raw_crew AS (
        SELECT
            tconst,
            directors
        FROM read_csv(
            '{crew_path}',
            delim = '\t',
            header = true,
            nullstr = '\\N',
            quote = '',
            escape = '',
            auto_detect = false,
            columns = {{
                'tconst': 'VARCHAR',
                'directors': 'VARCHAR',
                'writers': 'VARCHAR'
            }}
        )
        WHERE directors IS NOT NULL AND TRIM(directors) <> ''
    ),
    movie_directors AS (
        SELECT
            c.tconst,
            STRING_AGG(DISTINCT n.primaryName, ', ') AS director
        FROM raw_crew c
        INNER JOIN valid_movies m
            ON c.tconst = m.tconst
        CROSS JOIN UNNEST(STRING_SPLIT(c.directors, ',')) AS d(nconst)
        INNER JOIN raw_names n
            ON TRIM(d.nconst) = n.nconst
        GROUP BY c.tconst
    ),
    raw_principals AS (
        SELECT
            tconst,
            TRY_CAST(ordering AS INTEGER) AS ordering,
            nconst,
            category
        FROM read_csv(
            '{principals_path}',
            delim = '\t',
            header = true,
            nullstr = '\\N',
            quote = '',
            escape = '',
            auto_detect = false,
            columns = {{
                'tconst': 'VARCHAR',
                'ordering': 'VARCHAR',
                'nconst': 'VARCHAR',
                'category': 'VARCHAR',
                'job': 'VARCHAR',
                'characters': 'VARCHAR'
            }}
        )
        WHERE category IN ('actor', 'actress')
            AND tconst IS NOT NULL
            AND nconst IS NOT NULL
    ),
    ranked_actors AS (
        SELECT
            p.tconst,
            n.primaryName,
            p.ordering,
            ROW_NUMBER() OVER (
                PARTITION BY p.tconst
                ORDER BY p.ordering ASC NULLS LAST, n.primaryName ASC
            ) AS actor_rank
        FROM raw_principals p
        INNER JOIN valid_movies m
            ON p.tconst = m.tconst
        INNER JOIN raw_names n
            ON p.nconst = n.nconst
    ),
    movie_actors AS (
        SELECT
            tconst,
            STRING_AGG(primaryName, ', ' ORDER BY actor_rank ASC) AS actors
        FROM ranked_actors
        WHERE actor_rank <= {int(max_actors)}
        GROUP BY tconst
    )
    SELECT
        m.tconst AS Movie_id,
        m.title,
        m.year,
        m.runtime,
        m.genres,
        m.rating,
        m.votes,
        d.director,
        a.actors
    FROM valid_movies m
    INNER JOIN movie_directors d
        ON m.tconst = d.tconst
    INNER JOIN movie_actors a
        ON m.tconst = a.tconst
    WHERE m.title <> ''
        AND d.director IS NOT NULL AND TRIM(d.director) <> ''
        AND a.actors IS NOT NULL AND TRIM(a.actors) <> ''
    """


def run_duckdb(duckdb_bin: str, sql: str, extra_args: list[str] | None = None) -> str:
    cmd = [duckdb_bin, ":memory:", "-bail"]
    if extra_args:
        cmd.extend(extra_args)
    proc = subprocess.run(
        cmd,
        input=sql,
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"duckdb exited with code {proc.returncode}")
    return proc.stdout.strip()


def main() -> int:
    args = parse_args()

    duckdb_bin = args.duckdb_bin or shutil.which("duckdb")
    if not duckdb_bin:
        print("[ERROR] 'duckdb' CLI binary not found in PATH.", file=sys.stderr)
        return 1

    missing = [f for f in REQUIRED_FILES if not (args.input_dir / f).is_file()]
    if missing:
        print(
            f"[ERROR] Missing required IMDb files in {args.input_dir}: {', '.join(missing)}",
            file=sys.stderr,
        )
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.temp_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    try:
        query = build_join_query(
            input_dir=args.input_dir,
            min_votes=args.min_votes,
            max_actors=args.max_actors,
            include_adult=args.include_adult,
        )

        out_path_sql = sql_escape_path(args.output)
        suffixes = [s.lower() for s in args.output.suffixes]

        if suffixes and suffixes[-1] == ".parquet":
            copy_opts = "(FORMAT PARQUET, COMPRESSION ZSTD)"
            verify_src = f"read_parquet('{out_path_sql}')"
        elif suffixes[-2:] == [".tsv", ".gz"]:
            copy_opts = "(FORMAT CSV, DELIMITER '\t', HEADER true, COMPRESSION GZIP)"
            verify_src = (
                f"read_csv('{out_path_sql}', delim='\t', header=true, quote='', escape='')"
            )
        else:
            copy_opts = "(FORMAT CSV, DELIMITER '\t', HEADER true)"
            verify_src = (
                f"read_csv('{out_path_sql}', delim='\t', header=true, quote='', escape='')"
            )

        etl_sql = f"""
        SET memory_limit = '{args.memory_limit}';
        SET threads = {int(args.threads)};
        SET temp_directory = '{sql_escape_path(args.temp_dir)}';
        SET preserve_insertion_order = false;
        COPY ({query}) TO '{out_path_sql}' {copy_opts};
        """

        print(
            f"[INFO] Running DuckDB join via {duckdb_bin} "
            f"(memory_limit={args.memory_limit}, threads={args.threads}, "
            f"min_votes={args.min_votes}, max_actors={args.max_actors})..."
        )
        run_duckdb(duckdb_bin, etl_sql)

        verify_sql = f"""
        SELECT
            COUNT(*),
            COUNT(*) FILTER (
                WHERE Movie_id IS NULL OR title IS NULL OR year IS NULL
                   OR runtime IS NULL OR genres IS NULL OR rating IS NULL
                   OR votes IS NULL OR director IS NULL OR actors IS NULL
            )
        FROM {verify_src};
        """
        counts_out = run_duckdb(duckdb_bin, verify_sql, extra_args=["-csv", "-noheader"])
        row_count_str, null_rows_str = counts_out.splitlines()[-1].split(",")
        row_count, null_rows = int(row_count_str), int(null_rows_str)

        elapsed = time.monotonic() - t0
        size_mb = args.output.stat().st_size / (1024 * 1024)
        print(
            f"[INFO] Done in {elapsed:.1f}s -> {args.output} "
            f"({row_count:,} movies, {null_rows} null rows, {size_mb:.1f} MB)"
        )
        return 0
    except RuntimeError as exc:
        print(f"[ERROR] DuckDB execution failed:\n{exc}", file=sys.stderr)
        return 1
    finally:
        shutil.rmtree(args.temp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
In-process DuckDB CPU & DuckDB Sirius baseline benchmark for ClickBench Phase 0 & Phase 1
queries (Q0, Q1, Q2, Q3, Q6, Q7, Q19, Q29).

Usage:
  uv run --with duckdb python3 scripts/bench_clickbench.py ./clickbench_numeric/hits_numeric.csv --iters 10
  uv run --with duckdb python3 scripts/bench_clickbench.py /path/to/hits.parquet --iters 10 --sirius
"""

import argparse
from pathlib import Path
import time
import duckdb


def build_queries() -> list[tuple[str, str]]:
    q29_terms = ["SUM(ResolutionWidth)"] + [
        f"SUM(ResolutionWidth + {k})" for k in range(1, 90)
    ]
    return [
        ("Q0", "SELECT COUNT(*) FROM hits"),
        ("Q1", "SELECT COUNT(*) FROM hits WHERE AdvEngineID <> 0"),
        ("Q2", "SELECT SUM(AdvEngineID), COUNT(*), AVG(ResolutionWidth) FROM hits"),
        ("Q3", "SELECT AVG(UserID) FROM hits"),
        ("Q6", "SELECT MIN(EventDate), MAX(EventDate) FROM hits"),
        (
            "Q7",
            "SELECT AdvEngineID, COUNT(*) FROM hits WHERE AdvEngineID <> 0 GROUP BY AdvEngineID ORDER BY COUNT(*) DESC",
        ),
        (
            "Q15",
            "SELECT UserID, COUNT(*) FROM hits GROUP BY UserID ORDER BY COUNT(*) DESC LIMIT 10",
        ),
        ("Q19", "SELECT UserID FROM hits WHERE UserID = 435090932899640449"),
        ("Q29", f"SELECT {', '.join(q29_terms)} FROM hits"),
        (
            "Q31",
            "SELECT SearchEngineID, ClientIP, COUNT(*) AS c, SUM(IsRefresh), AVG(ResolutionWidth) FROM hits GROUP BY SearchEngineID, ClientIP ORDER BY c DESC LIMIT 10",
        ),
        (
            "Q32",
            "SELECT WatchID, ClientIP, COUNT(*) AS c, SUM(IsRefresh), AVG(ResolutionWidth) FROM hits GROUP BY WatchID, ClientIP ORDER BY c DESC LIMIT 10",
        ),
        (
            "Q35",
            "SELECT ClientIP, ClientIP - 1, ClientIP - 2, ClientIP - 3, COUNT(*) AS c FROM hits GROUP BY ClientIP, ClientIP - 1, ClientIP - 2, ClientIP - 3 ORDER BY c DESC LIMIT 10",
        ),
        (
            "Q40",
            "SELECT TraficSourceID, SearchEngineID, AdvEngineID, COUNT(*) AS PageViews FROM hits WHERE CounterID = 62 AND EventDate >= '2013-07-01' AND EventDate <= '2013-07-31' AND IsRefresh = 0 AND DontCountHits = 0 GROUP BY TraficSourceID, SearchEngineID, AdvEngineID ORDER BY PageViews DESC LIMIT 10",
        ),
        (
            "Q41",
            "SELECT URLHash, EventDate, COUNT(*) AS PageViews FROM hits WHERE CounterID = 62 AND EventDate >= '2013-07-01' AND EventDate <= '2013-07-31' AND IsRefresh = 0 AND TraficSourceID IN (-1, 6) AND RefererHash = 3594120000172545465 GROUP BY URLHash, EventDate ORDER BY PageViews DESC LIMIT 10",
        ),
        (
            "Q_EXT",
            "SELECT EXTRACT(YEAR FROM EventDate) AS y, EXTRACT(MONTH FROM EventDate) AS m, COUNT(*) AS c FROM hits WHERE YEAR(EventDate) = 2013 GROUP BY y, m ORDER BY y, m",
        ),
    ]


def percentile(sorted_vals: list[float], p: float) -> float:
    idx = round((len(sorted_vals) - 1) * p)
    return sorted_vals[min(idx, len(sorted_vals) - 1)]


def format_result_preview(rows: list[tuple]) -> str:
    if not rows:
        return "(0 rows)"
    if len(rows) == 1:
        r = rows[0]
        if len(r) <= 3:
            return ", ".join(str(x) for x in r)
        return f"{r[0]}, {r[1]}, ... ({len(r)} cols)"
    return f"{len(rows)} rows (top: {rows[0]})"


def main():
    parser = argparse.ArgumentParser(
        description="DuckDB CPU / Sirius baseline for ClickBench Phase 0 & 1 queries"
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to hits_numeric.csv or hits.parquet",
    )
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument(
        "--pause-ms",
        type=int,
        default=0,
        help="Optional sleep duration in ms before each warm iteration",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional row limit when loading the table",
    )
    parser.add_argument(
        "--sirius",
        action="store_true",
        help="Enable DuckDB Sirius GPU extension",
    )
    args = parser.parse_args()

    con = duckdb.connect(":memory:")
    if args.sirius:
        print("Installing & loading DuckDB Sirius GPU extension...")
        con.execute("INSTALL httpfs; LOAD httpfs; SET http_timeout = 900;")
        con.execute("INSTALL sirius; LOAD sirius;")
        try:
            status = con.execute("SELECT * FROM sirius_status()").fetchall()
            print(f"Sirius status: {status}")
        except Exception:
            pass

    src = args.input_path.resolve().as_posix()
    limit_clause = f" LIMIT {args.limit}" if args.limit is not None else ""
    t0 = time.perf_counter()
    if args.input_path.suffix.lower() == ".parquet":
        con.execute(
            f"""
            CREATE TABLE hits AS
            SELECT
                CAST(WatchID AS BIGINT) AS WatchID,
                CAST(AdvEngineID AS SMALLINT) AS AdvEngineID,
                CAST(ResolutionWidth AS SMALLINT) AS ResolutionWidth,
                CAST(UserID AS BIGINT) AS UserID,
                CAST(
                    CASE
                        WHEN typeof(EventDate) IN ('USMALLINT', 'SMALLINT', 'INTEGER', 'UINTEGER', 'BIGINT')
                        THEN DATE '1970-01-01' + CAST(EventDate AS INTEGER)
                        ELSE CAST(EventDate AS DATE)
                    END AS DATE
                ) AS EventDate,
                CASE
                    WHEN typeof(EventTime) IN ('INTEGER', 'UINTEGER', 'BIGINT', 'UBIGINT')
                    THEN to_timestamp(CAST(EventTime AS BIGINT))
                    ELSE CAST(EventTime AS TIMESTAMP)
                END AS EventTime,
                CAST(CounterID AS INTEGER) AS CounterID,
                CAST(ClientIP AS INTEGER) AS ClientIP,
                CAST(RegionID AS INTEGER) AS RegionID,
                CAST(IsRefresh AS SMALLINT) AS IsRefresh,
                CAST(DontCountHits AS SMALLINT) AS DontCountHits,
                CAST(TraficSourceID AS TINYINT) AS TraficSourceID,
                CAST(SearchEngineID AS SMALLINT) AS SearchEngineID,
                CAST(URLHash AS BIGINT) AS URLHash,
                CAST(RefererHash AS BIGINT) AS RefererHash
            FROM read_parquet('{src}'){limit_clause}
            """
        )
    else:
        con.execute(
            f"""
            CREATE TABLE hits AS
            SELECT * FROM read_csv('{src}', header=true){limit_clause}
            """
        )
    load_ms = (time.perf_counter() - t0) * 1e3
    num_rows = con.execute("SELECT COUNT(*) FROM hits").fetchone()[0]
    print(f"Loaded {num_rows:,} rows into in-memory DuckDB in {load_ms:.2f} ms\n")

    if args.pause_ms > 0:
        print(f"Warm iterations: {args.iters} (pause={args.pause_ms}ms between iterations)\n")
    print(f"{'Query':<8} {'Cold (ms)':>10} {'p50 (ms)':>10} {'p99 (ms)':>10}  {'Result'}")
    print("-" * 78)

    pause_s = args.pause_ms / 1000.0 if args.pause_ms > 0 else 0.0
    for name, sql in build_queries():
        t_cold = time.perf_counter()
        result = con.execute(sql).fetchall()
        cold_ms = (time.perf_counter() - t_cold) * 1e3

        warm = []
        for _ in range(args.iters):
            if pause_s > 0.0:
                time.sleep(pause_s)
            t1 = time.perf_counter()
            r = con.execute(sql).fetchall()
            warm.append((time.perf_counter() - t1) * 1e3)
            assert len(r) == len(result)

        warm.sort()
        p50 = percentile(warm, 0.50)
        p99 = percentile(warm, 0.99)
        print(
            f"{name:<8} {cold_ms:>10.3f} {p50:>10.3f} {p99:>10.3f}  {format_result_preview(result)}"
        )


if __name__ == "__main__":
    main()

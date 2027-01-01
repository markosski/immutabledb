#!/usr/bin/env python3
"""
DuckDB baseline benchmark matching `src/bin/bench.rs`.

Usage:
  1. Export the exact same synthetic dataset from Rust:
       cargo run --release --bin immutabledb-bench -- --rows 10000000 --export-csv /tmp/customers.csv
  2. Run DuckDB on it:
       python3 scripts/bench_duckdb.py /tmp/customers.csv --iters 10
"""

import argparse
import statistics
import time

import duckdb

QUERIES = [
    (
        "q1_bool_eq_cnt",
        "SELECT COUNT(*) FROM customers WHERE married = true AND owns_house = true AND state = 5",
    ),
    (
        "q2_age_bool_cnt",
        "SELECT COUNT(*) FROM customers WHERE age >= 30 AND married = true AND owns_house = true",
    ),
    (
        "q3_age_bool_sum",
        "SELECT SUM(income) FROM customers WHERE age >= 30 AND married = true AND owns_house = true",
    ),
    (
        "q4_inc_50pct_sum",
        "SELECT SUM(income) FROM customers WHERE income >= 500000",
    ),
    (
        "q5_sparse_01pct_sum",
        "SELECT SUM(income) FROM customers WHERE income >= 990000 AND age >= 60 AND married = true AND owns_house = true",
    ),
    (
        "q6_between_sum",
        "SELECT SUM(income) FROM customers WHERE age BETWEEN 30 AND 59 AND married = true AND owns_house = true",
    ),
]


def percentile(sorted_vals, p):
    idx = round((len(sorted_vals) - 1) * p)
    return sorted_vals[min(idx, len(sorted_vals) - 1)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", help="Path to exported customers CSV")
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument(
        "--pause-ms",
        type=int,
        default=0,
        help="Optional sleep duration in ms before each warm iteration (for interactive wake-up latency)",
    )
    parser.add_argument("--sirius", action="store_true", help="Enable DuckDB Sirius GPU extension")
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
    t0 = time.perf_counter()
    con.execute(
        f"""
        CREATE TABLE customers AS
        SELECT
            age::UTINYINT AS age,
            income::UINTEGER AS income,
            state::UTINYINT AS state,
            married::BOOLEAN AS married,
            owns_house::BOOLEAN AS owns_house
        FROM read_csv('{args.csv_path}', header=true)
        """
    )
    load_ms = (time.perf_counter() - t0) * 1e3
    num_rows = con.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
    print(f"Loaded {num_rows:,} rows into in-memory DuckDB in {load_ms:.2f} ms\n")

    if args.pause_ms > 0:
        print(f"Warm iterations: {args.iters} (pause={args.pause_ms}ms between iterations)\n")
    print(f"{'Query':<22} {'Cold (ms)':>10} {'p50 (ms)':>10} {'p99 (ms)':>10} {'Result':>18}")
    print("-" * 74)

    pause_s = args.pause_ms / 1000.0 if args.pause_ms > 0 else 0.0
    for name, sql in QUERIES:
        t_cold = time.perf_counter()
        result = con.execute(sql).fetchone()[0]
        cold_ms = (time.perf_counter() - t_cold) * 1e3

        warm = []
        for _ in range(args.iters):
            if pause_s > 0.0:
                time.sleep(pause_s)
            t1 = time.perf_counter()
            r = con.execute(sql).fetchone()[0]
            warm.append((time.perf_counter() - t1) * 1e3)
            assert r == result

        warm.sort()
        p50 = percentile(warm, 0.50)
        p99 = percentile(warm, 0.99)
        print(f"{name:<22} {cold_ms:>10.3f} {p50:>10.3f} {p99:>10.3f} {result:>18}")


if __name__ == "__main__":
    main()

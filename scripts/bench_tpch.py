#!/usr/bin/env python3
"""
Generate official TPC-H `lineitem` data via DuckDB's built-in `tpch` extension,
benchmark DuckDB on official TPC-H Q6 and Q1, and optionally export the compact
binary file for `immutabledb-tpch`.

Usage:
  uv run --with duckdb --with numpy python3 scripts/bench_tpch.py --sf 10 --export lineitem_sf10.bin --iters 20
"""

import argparse
import struct
import time

import duckdb
import numpy as np

Q6_SQL = """
SELECT
    SUM(l_extendedprice * l_discount) AS revenue
FROM lineitem
WHERE l_shipdate >= DATE '1994-01-01'
  AND l_shipdate <  DATE '1995-01-01'
  AND l_discount BETWEEN 0.05 AND 0.07
  AND l_quantity < 24
"""

Q1_SQL = """
SELECT
    l_returnflag,
    l_linestatus,
    COUNT(*) AS count_order,
    SUM(l_quantity) AS sum_qty,
    SUM(l_extendedprice) AS sum_base_price,
    SUM(l_extendedprice * (1 - l_discount)) AS sum_disc_price,
    SUM(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge
FROM lineitem
WHERE l_shipdate <= DATE '1998-09-02'
GROUP BY l_returnflag, l_linestatus
ORDER BY l_returnflag, l_linestatus
"""


def percentile(sorted_vals, p):
    idx = round((len(sorted_vals) - 1) * p)
    return sorted_vals[min(idx, len(sorted_vals) - 1)]


def export_lineitem_bin(con, out_path):
    t0 = time.perf_counter()
    cols = con.execute(
        """
        SELECT
            CAST(datediff('day', DATE '1990-01-01', l_shipdate) AS USMALLINT) AS shipdate,
            CAST(l_quantity AS UTINYINT) AS quantity,
            CAST(ROUND(l_discount * 100) AS UTINYINT) AS discount,
            CAST(ROUND(l_tax * 100) AS UTINYINT) AS tax,
            CAST(ROUND(l_extendedprice * 100) AS UINTEGER) AS extendedprice,
            CAST(CASE l_returnflag WHEN 'A' THEN 0 WHEN 'N' THEN 1 ELSE 2 END AS UTINYINT) AS returnflag,
            CAST(CASE l_linestatus WHEN 'F' THEN 0 ELSE 1 END AS UTINYINT) AS linestatus
        FROM lineitem
        """
    ).fetchnumpy()

    n = len(cols["shipdate"])
    with open(out_path, "wb") as f:
        f.write(b"TPCHLI01")
        f.write(struct.pack("<Q", n))
        f.write(np.ascontiguousarray(cols["shipdate"], dtype="<u2").tobytes())
        f.write(np.ascontiguousarray(cols["quantity"], dtype="<u1").tobytes())
        f.write(np.ascontiguousarray(cols["discount"], dtype="<u1").tobytes())
        f.write(np.ascontiguousarray(cols["tax"], dtype="<u1").tobytes())
        f.write(np.ascontiguousarray(cols["extendedprice"], dtype="<u4").tobytes())
        f.write(np.ascontiguousarray(cols["returnflag"], dtype="<u1").tobytes())
        f.write(np.ascontiguousarray(cols["linestatus"], dtype="<u1").tobytes())

    dt_ms = (time.perf_counter() - t0) * 1e3
    print(f"Exported {n:,} lineitem rows to {out_path} in {dt_ms:.2f} ms")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sf", type=float, default=1.0, help="TPC-H scale factor (1≈6M, 10≈60M)")
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument(
        "--pause-ms",
        type=int,
        default=0,
        help="Optional sleep duration in ms before each warm iteration (for interactive wake-up latency)",
    )
    parser.add_argument("--export", type=str, default=None, help="Export binary lineitem path")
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
    con.execute("INSTALL tpch; LOAD tpch;")
    con.execute(f"CALL dbgen(sf={args.sf});")
    gen_ms = (time.perf_counter() - t0) * 1e3
    num_rows = con.execute("SELECT COUNT(*) FROM lineitem").fetchone()[0]
    print(f"Generated TPC-H SF={args.sf} ({num_rows:,} lineitem rows) in {gen_ms:.2f} ms\n")

    if args.export:
        export_lineitem_bin(con, args.export)
        print()

    if args.pause_ms > 0:
        print(f"Warm iterations: {args.iters} (pause={args.pause_ms}ms between iterations)\n")
    print(f"{'Query':<12} {'Cold (ms)':>10} {'p50 (ms)':>10} {'p99 (ms)':>10} {'Result':>22}")
    print("-" * 68)

    pause_s = args.pause_ms / 1000.0 if args.pause_ms > 0 else 0.0

    # Q6
    t_c = time.perf_counter()
    q6_res = con.execute(Q6_SQL).fetchone()[0]
    q6_cold = (time.perf_counter() - t_c) * 1e3
    q6_warm = []
    for _ in range(args.iters):
        if pause_s > 0.0:
            time.sleep(pause_s)
        t = time.perf_counter()
        r = con.execute(Q6_SQL).fetchone()[0]
        q6_warm.append((time.perf_counter() - t) * 1e3)
        assert r == q6_res
    q6_warm.sort()
    print(
        f"{'TPC-H Q6':<12} {q6_cold:>10.3f} {percentile(q6_warm, 0.50):>10.3f} "
        f"{percentile(q6_warm, 0.99):>10.3f} {float(q6_res):>22.4f}"
    )

    # Q1
    t_c = time.perf_counter()
    q1_res = con.execute(Q1_SQL).fetchall()
    q1_cold = (time.perf_counter() - t_c) * 1e3
    q1_warm = []
    for _ in range(args.iters):
        if pause_s > 0.0:
            time.sleep(pause_s)
        t = time.perf_counter()
        r = con.execute(Q1_SQL).fetchall()
        q1_warm.append((time.perf_counter() - t) * 1e3)
        assert r == q1_res
    q1_warm.sort()
    total_orders = sum(row[2] for row in q1_res)
    print(
        f"{'TPC-H Q1':<12} {q1_cold:>10.3f} {percentile(q1_warm, 0.50):>10.3f} "
        f"{percentile(q1_warm, 0.99):>10.3f} {f'{len(q1_res)} groups ({total_orders} rows)':>22}"
    )

    print("\nDuckDB TPC-H Q1 Groups:")
    print(
        f"{'RF':<4} {'LS':<4} {'count_order':>12} {'sum_qty':>12} "
        f"{'sum_base_price':>16} {'sum_disc_price':>18} {'sum_charge':>18}"
    )
    for row in q1_res:
        print(
            f"{row[0]:<4} {row[1]:<4} {int(row[2]):>12} {int(row[3]):>12} "
            f"{float(row[4]):>16.2f} {float(row[5]):>18.4f} {float(row[6]):>18.4f}"
        )


if __name__ == "__main__":
    main()

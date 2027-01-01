# CPU Optimization Benchmark Log (vs DuckDB 2.0.1)

**Hardware:** Apple M4 (10 cores: 4 P-cores + 6 E-cores)  
**Dataset:** TPC-H SF=10 (`lineitem`, 59,986,052 rows across 60 × 1M-row segments in `./tpch_db_cpu`)  
**Workload:** `tpch_sf10/tpch_query.sql` (`--iters 20`: 1 cold + 20 warm iterations)
- **Q6:** `SELECT SUM(l_extendedprice * l_discount) FROM lineitem WHERE l_shipdate >= 1461 AND l_shipdate < 1826 AND l_discount BETWEEN 5 AND 7 AND l_quantity < 24` (~1.9% selectivity, exact result `12301136360101`)
- **Q1:** `SELECT l_returnflag, l_linestatus, COUNT(*), SUM(l_quantity), SUM(l_extendedprice), AVG(l_quantity), AVG(l_extendedprice), AVG(l_discount) FROM lineitem WHERE l_shipdate <= 3166 GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus` (~98.6% selectivity, 4 groups)

---

## Reference Baseline: DuckDB 2.0.1 (CPU, in-memory)

| Query | Cold (ms) | Warm Min (ms) | Warm p50 (ms) | Warm p95 (ms) | Warm p99 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **TPC-H Q6** | 274.735 | 22.902 | **25.053** | 181.147 | 181.147 |
| **TPC-H Q1** | 183.384 | 58.607 | **60.615** | 157.174 | 157.174 |

---

## Incremental ImmutableDB CPU Optimization Progression

### Stage 0 — Baseline (`3084682`, morsel parallelism)

| Query | Cold (ms) | Warm Min (ms) | Warm p50 (ms) | Warm p95 (ms) | Warm p99 (ms) | vs DuckDB p50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **TPC-H Q6** | 19.283 | 2.771 | **3.031** | 4.497 | 5.199 | **8.27× faster** |
| **TPC-H Q1** | 147.329 | 119.566 | **125.519** | 130.525 | 136.263 | **0.48× (2.07× slower)** |

### Stage 1 — Eliminate nested Rayon in morsels + zone-map `must_match_filter` + `lto = "thin"`

Changes:
- Added single-threaded `*_seq` methods on `BitSlicedIndex` (`gte_seq`, `between_seq`, `eq_seq`, `sum_masked_seq`, etc.) and raw scan helpers so morsel workers never spawn nested Rayon tasks on cold misses or simple aggregates.
- Wired `SegmentZoneMap::must_match_filter` into `eval_filter_morsel` and made `execute_aggs_with_mask` accept `Option<&Bitmap>` to skip `Bitmap::new_ones` allocation when all rows match.
- Enabled `[profile.release] lto = "thin"` and `codegen-units = 1`.

| Query | Cold (ms) | Warm Min (ms) | Warm p50 (ms) | Warm p95 (ms) | Warm p99 (ms) | vs Stage 0 p50 | vs DuckDB p50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **TPC-H Q6** | 16.226 | 2.635 | **2.700** | 3.060 | 3.477 | **-10.9% (1.12×)** | **9.28× faster** |
| **TPC-H Q1** | 126.140 | 119.856 | **123.558** | 136.357 | 137.375 | **-1.6% (1.02×)** | **0.49× (2.04× slower)** |

### Stage 2 — Direct-indexed perfect-hash `GROUP BY` + untagged SoA accumulators + `SUM`/`AVG` dedup + dense branchless words + thread-local table reuse

Changes:
- Added `DirectGroupSpec` / `DirectGroupTable` (perfect-hash direct indexing from zone-map bounds when domain product ≤ 4096) and upgraded `FastGroupTable` to untagged `SoaAccumulators` (`Vec<u64>` counts + flat `Vec<i64>` per unique agg).
- Added `DedupAggPlan` to share `SUM(x)` accumulators with `AVG(x)` and a single group row count.
- Added branchless dense-word masked accumulation (`popcount >= 24`) to avoid the serial `trailing_zeros` dependency chain on high-selectivity filters like Q1 (98.6% selectivity where ~60% of 64-bit words have 1–3 zero bits).
- Reused a single thread-local `MorselAggAcc` across all segments per Rayon worker in `try_fold`.

| Query | Cold (ms) | Warm Min (ms) | Warm p50 (ms) | Warm p95 (ms) | Warm p99 (ms) | vs Stage 0 p50 | vs DuckDB p50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **TPC-H Q6** | 15.675 | 2.645 | **2.710** | 3.017 | 3.408 | **-10.6% (1.12×)** | **9.24× faster** |
| **TPC-H Q1** | 53.987 | 48.516 | **51.256** | 57.438 | 59.193 | **-59.2% (2.45×)** | **1.18× faster** |

### Stage 3 — Sub-segment 128K-row CPU morsels + fused on-the-fly `Filter::And`

Changes:
- Split 1M-row segments into 2,048-word (~128K-row) CPU morsels (480 morsels for SF=10) for balanced work-stealing across Apple M4's 4 P-cores + 6 E-cores.
- Kept `Filter::And` leaf bitmaps un-materialized in `ResolvedMask::AndAll` and fused bitwise AND word-by-word in registers during expression/aggregate execution (zero 125 KB intermediate bitmap allocations).
- Upgraded ungrouped `MorselAggAcc` to avoid per-morsel `HashMap` merging.

| Query | Cold (ms) | Warm Min (ms) | Warm p50 (ms) | Warm p95 (ms) | Warm p99 (ms) | vs Stage 0 p50 | vs DuckDB p50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **TPC-H Q6** | 18.525 | 2.997 | **3.195** | 3.580 | 4.315 | +5.4% (extra barrier) | **7.84× faster** |
| **TPC-H Q1** | 58.570 | 40.825 | **41.579** | 45.950 | 50.570 | **-66.9% (3.02×)** | **1.46× faster** |

### Stage 4 — Single-lock warm cache resolution + fused `SUM(col_a * col_b)` & fused single-pass `DirectGroupTable`

Changes:
- Resolved all warm-cached segment filters under a single lock acquisition before the morsel fan-out (`try_resolve_filter_cached` + `BitmapCache::get_if_present`), eliminating both 240× mutex contention and the Phase-1 Rayon barrier on warm queries.
- Added a specialized single-pass fused `SUM(col_a * col_b)` kernel (`try_eval_fused_mul_sum`) with branchless multi-bitmap word AND, skipped redundant `count_ones` scans when no `COUNT(*)`/simple-col agg is present, and eliminated per-morsel heap allocations in `execute_ungrouped_range_into_acc`.
- Added a single-pass fused inner loop for direct-indexed 2×`u8` `GROUP BY` with `SUM` columns (eliminating the `slots[64]` stack array and fusing 5 loops into 1 pass over each 64-row word).

| Query | Cold (ms) | Warm Min (ms) | Warm p50 (ms) | Warm p95 (ms) | Warm p99 (ms) | vs Stage 0 p50 | vs DuckDB p50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **TPC-H Q6** | 16.102 | 2.880 | **2.917** | 3.249 | 3.262 | **-3.8% (1.04×, p99 -37.3%)** | **8.59× faster** |
| **TPC-H Q1** | 25.982 | 19.338 | **19.851** | 20.825 | 21.444 | **-84.2% (6.32×)** | **3.05× faster** |

---

## Summary Table (Apple M4, TPC-H SF=10, 60M `lineitem` Rows)

| Stage | Q6 Cold (ms) | Q6 Warm p50 (ms) | Q6 vs DuckDB | Q1 Cold (ms) | Q1 Warm p50 (ms) | Q1 vs DuckDB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **DuckDB 2.0.1 (ref)** | 274.735 | 25.053 | 1.00× | 183.384 | 60.615 | 1.00× |
| **Stage 0 (Baseline)** | 19.283 | 3.031 | 8.27× | 147.329 | 125.519 | 0.48× |
| **Stage 1 (No nested Rayon + `must_match` + LTO)** | 16.226 | 2.700 | 9.28× | 126.140 | 123.558 | 0.49× |
| **Stage 2 (Direct-indexed SoA + dedup + dense words)** | 15.675 | 2.710 | 9.24× | 53.987 | 51.256 | 1.18× |
| **Stage 3 (128K-row morsels + fused `AND`)** | 18.525 | 3.195 | 7.84× | 58.570 | 41.579 | 1.46× |
| **Stage 4 (Single-lock cache + fused kernels)** | **16.102** | **2.917** | **8.59×** | **25.982** | **19.851** | **3.05×** |

---

## Interactive Paced Benchmark (`--iters 20 --pause-ms 500`)

Measures single-user interactive wake-up latency with a 500 ms idle sleep before each warm iteration (capturing OS DVFS ramp-up, thread-pool wakeup, and L2/SLC cooling). DuckDB run via `scripts/bench_tpch.py --sf 10 --iters 20 --pause-ms 500`; ImmutableDB run via `immutabledb-sql --data-dir ./tpch_db_cpu --cpu-only --iters 20 --pause-ms 500 -f ./tpch_sf10/tpch_query.sql`.

| Query | DuckDB Cold (ms) | DuckDB p50 (ms) | DuckDB p99 (ms) | ImmutableDB Cold (ms) | ImmutableDB min (ms) | ImmutableDB p50 (ms) | ImmutableDB p95 (ms) | ImmutableDB p99 (ms) | Speedup vs DuckDB (p50 / p99) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **TPC-H Q6** | 576.766 | 40.427 | 144.742 | **15.069** | 8.678 | **14.397** | 16.203 | **18.289** | **2.81× / 7.91×** |
| **TPC-H Q1** | 783.856 | 379.495 | 521.150 | **38.468** | 31.607 | **40.229** | 42.578 | **43.067** | **9.43× / 12.10×** |

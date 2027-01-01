# TPC-H Benchmarking Guide

This document explains how to generate TPC-H datasets (CSV and binary) and run TPC-H benchmarks across all four execution modes:

1. **DuckDB CPU**
2. **DuckDB Sirius (GPU)**
3. **ImmutableDB CPU**
4. **ImmutableDB GPU (CUDA)**

---

## Prerequisites

- **Rust toolchain** (`cargo` / `rustc`)
- **[`uv`](https://docs.astral.sh/uv/)** (or Python 3 with `duckdb` and `numpy`)
- **For GPU modes (DuckDB Sirius & ImmutableDB GPU):**
  - Linux (`x86_64` or `arm64`) with an NVIDIA GPU (Compute Capability 7.5+)
  - NVIDIA CUDA Toolkit (CUDA 12.8+ / 13.x for `cudarc`/NVRTC and DuckDB Sirius)
  - DuckDB `>= 2.0.1` for the Sirius GPU extension

---

## Step 1: Generate TPC-H CSV Files

Use [scripts/gen_tpch_csv.py](scripts/gen_tpch_csv.py) to generate official TPC-H CSV files via DuckDB's built-in `tpch` extension, encoded in `immutabledb`'s fixed-point / integer format, along with ready-to-run `tpch_load.sql` and `tpch_query.sql` scripts:

```bash
# Scale Factor 1 (~6M lineitem rows)
uv run --with duckdb python3 scripts/gen_tpch_csv.py --sf 1 --out-dir ./tpch_sf1

# Scale Factor 10 (~60M lineitem rows)
uv run --with duckdb python3 scripts/gen_tpch_csv.py --sf 10 --out-dir ./tpch_sf10

# Optional: also export orders.csv and customer.csv
uv run --with duckdb python3 scripts/gen_tpch_csv.py --sf 10 --out-dir ./tpch_sf10 --all-tables
```

This produces:
- `./tpch_sf10/lineitem.csv` (plus `orders.csv` and `customer.csv` if `--all-tables` is passed)
- `./tpch_sf10/tpch_load.sql` (`CREATE TABLE`, `COPY FROM`, `OPTIMIZE`, `SHOW TABLES`)
- `./tpch_sf10/tpch_query.sql` (TPC-H Q6 & Q1 SQL queries)

### Fixed-Point / Integer Encodings Used in CSVs

| Column(s) | Encoding | SQL Type |
| --- | --- | --- |
| `l_shipdate`, `l_commitdate`, `l_receiptdate`, `o_orderdate` | Days since `1990-01-01` (`1994-01-01` = `1461`, `1995-01-01` = `1826`, `1998-09-02` = `3166`) | `SMALLINT` (`u16`) |
| `l_extendedprice`, `o_totalprice` | Cents (`ROUND(val * 100)`) | `INT` (`u32`) |
| `l_discount`, `l_tax` | Integer percent (`ROUND(val * 100)`, `0..10`) | `TINYINT` (`u8`) |
| `l_returnflag` | `'A' -> 0`, `'N' -> 1`, `'R' -> 2` | `TINYINT` (`u8`) |
| `l_linestatus` | `'F' -> 0`, `'O' -> 1` | `TINYINT` (`u8`) |

---

## Step 2: Run TPC-H Benchmarks (4 Modes)

### Mode 1: DuckDB CPU

Run official TPC-H Q6 and Q1 on DuckDB's CPU engine (reports cold, warm p50, and warm p99 latencies). Pass `--pause-ms 500` to measure interactive wake-up latency instead of tight-loop steady-state throughput:

```bash
# Steady-state tight loop (pause=0)
uv run --with duckdb --with numpy python3 scripts/bench_tpch.py \
  --sf 10 --iters 20

# Interactive paced mode (500 ms idle pause between warm iterations)
uv run --with duckdb --with numpy python3 scripts/bench_tpch.py \
  --sf 10 --iters 20 --pause-ms 500
```

To benchmark DuckDB CPU directly on the generated CSV file instead of `dbgen`:

```bash
uv run --with duckdb python3 -c "
import duckdb, time
con = duckdb.connect(':memory:')
t0 = time.perf_counter()
con.execute(\"CREATE TABLE lineitem AS SELECT * FROM read_csv('./tpch_sf10/lineitem.csv', header=true)\")
print(f'CSV load: {(time.perf_counter()-t0)*1e3:.2f} ms')
for name, sql in [
    ('Q6', 'SELECT SUM(l_extendedprice * l_discount) FROM lineitem WHERE l_shipdate >= 1461 AND l_shipdate < 1826 AND l_discount BETWEEN 5 AND 7 AND l_quantity < 24'),
    ('Q1', 'SELECT l_returnflag, l_linestatus, COUNT(*), SUM(l_quantity), SUM(l_extendedprice), AVG(l_quantity), AVG(l_extendedprice), AVG(l_discount) FROM lineitem WHERE l_shipdate <= 3166 GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus'),
]:
    times = []
    for _ in range(21):
        t = time.perf_counter()
        con.execute(sql).fetchall()
        times.append((time.perf_counter() - t) * 1e3)
    warm = sorted(times[1:])
    print(f'{name}: cold={times[0]:.3f} ms, p50={warm[len(warm)//2]:.3f} ms')
"
```

---

### Mode 2: DuckDB Sirius (GPU)

Enable the DuckDB Sirius GPU extension via `--sirius` (automatically runs `INSTALL sirius; LOAD sirius;` and reports `sirius_status()`):

```bash
uv run --with duckdb --with numpy python3 scripts/bench_tpch.py \
  --sf 10 --iters 20 --sirius
```

> **Note:** On first run, `LOAD sirius` downloads the matching CUDA runtime package (`http_timeout` is set to 900s in `scripts/bench_tpch.py`). Any operators not supported by Sirius automatically fall back to DuckDB CPU.

---

### Mode 3: ImmutableDB CPU (`immutabledb-sql`)

First run: loads `./tpch_sf10/lineitem.csv` via `COPY`, compiles immutable BSI segments with `OPTIMIZE`, and persists them to `--data-dir`:

```bash
cargo run --release --bin immutabledb-sql -- \
  --data-dir ./tpch_db_cpu --cpu-only -f ./tpch_sf10/tpch_load.sql
```

Then (and on any subsequent runs), reload the compiled segments directly without re-parsing the CSV and benchmark Q6 & Q1 with `--iters 20` (1 cold + 20 warm SQL iterations, apples-to-apples with DuckDB). Add `--pause-ms 500` for interactive wake-up latency:

```bash
# Steady-state tight loop (pause=0)
cargo run --release --bin immutabledb-sql -- \
  --data-dir ./tpch_db_cpu --cpu-only --iters 20 -f ./tpch_sf10/tpch_query.sql

# Interactive paced mode (500 ms idle pause between warm iterations)
cargo run --release --bin immutabledb-sql -- \
  --data-dir ./tpch_db_cpu --cpu-only --iters 20 --pause-ms 500 -f ./tpch_sf10/tpch_query.sql
```

Or run individual queries via `-e`:

```bash
# TPC-H Q6
cargo run --release --bin immutabledb-sql -- \
  --data-dir ./tpch_db_cpu --cpu-only --iters 20 \
  -e "SELECT SUM(l_extendedprice * l_discount) FROM lineitem WHERE l_shipdate >= 1461 AND l_shipdate < 1826 AND l_discount BETWEEN 5 AND 7 AND l_quantity < 24;"

# TPC-H Q1
cargo run --release --bin immutabledb-sql -- \
  --data-dir ./tpch_db_cpu --cpu-only --iters 20 \
  -e "SELECT l_returnflag, l_linestatus, COUNT(*), SUM(l_quantity), SUM(l_extendedprice), AVG(l_quantity), AVG(l_extendedprice), AVG(l_discount) FROM lineitem WHERE l_shipdate <= 3166 GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus;"
```

---

### Mode 4: ImmutableDB GPU (CUDA, `immutabledb-sql`)

Build with `--features cuda` and specify `--vram-budget-mb` (default `4096`):

```bash
# 1. Load + OPTIMIZE
cargo run --release --features cuda --bin immutabledb-sql -- \
  --data-dir ./tpch_db_gpu --vram-budget-mb 4096 -f ./tpch_sf10/tpch_load.sql

# 2. Query / benchmark (Q6 + Q1)
cargo run --release --features cuda --bin immutabledb-sql -- \
  --data-dir ./tpch_db_gpu --vram-budget-mb 4096 --iters 20 -f ./tpch_sf10/tpch_query.sql
```

Or run individual queries via `-e`:

```bash
# TPC-H Q6
cargo run --release --features cuda --bin immutabledb-sql -- \
  --data-dir ./tpch_db_gpu --vram-budget-mb 4096 --iters 20 \
  -e "SELECT SUM(l_extendedprice * l_discount) FROM lineitem WHERE l_shipdate >= 1461 AND l_shipdate < 1826 AND l_discount BETWEEN 5 AND 7 AND l_quantity < 24;"

# TPC-H Q1
cargo run --release --features cuda --bin immutabledb-sql -- \
  --data-dir ./tpch_db_gpu --vram-budget-mb 4096 --iters 20 \
  -e "SELECT l_returnflag, l_linestatus, COUNT(*), SUM(l_quantity), SUM(l_extendedprice), AVG(l_quantity), AVG(l_extendedprice), AVG(l_discount) FROM lineitem WHERE l_shipdate <= 3166 GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus;"
```

---

## Quick Reference

| Mode | Command |
| --- | --- |
| **Generate CSVs** | `uv run --with duckdb python3 scripts/gen_tpch_csv.py --sf 10 --out-dir ./tpch_sf10` |
| **1. DuckDB CPU** | `uv run --with duckdb --with numpy python3 scripts/bench_tpch.py --sf 10 --iters 20` |
| **2. DuckDB Sirius (GPU)** | `uv run --with duckdb --with numpy python3 scripts/bench_tpch.py --sf 10 --iters 20 --sirius` |
| **3a. ImmutableDB CPU (Load)** | `cargo run --release --bin immutabledb-sql -- --data-dir ./tpch_db_cpu --cpu-only -f ./tpch_sf10/tpch_load.sql` |
| **3b. ImmutableDB CPU (Query)** | `cargo run --release --bin immutabledb-sql -- --data-dir ./tpch_db_cpu --cpu-only --iters 20 -f ./tpch_sf10/tpch_query.sql` |
| **4a. ImmutableDB GPU (Load)** | `cargo run --release --features cuda --bin immutabledb-sql -- --data-dir ./tpch_db_gpu --vram-budget-mb 4096 -f ./tpch_sf10/tpch_load.sql` |
| **4b. ImmutableDB GPU (Query)** | `cargo run --release --features cuda --bin immutabledb-sql -- --data-dir ./tpch_db_gpu --vram-budget-mb 4096 --iters 20 -f ./tpch_sf10/tpch_query.sql` |

---

# Recorded Benchmark Results

## Phase 1 Benchmarks (100M Rows)

**Hardware:** Linux x86_64 — Intel Core i5-12600K (10C/16T: 6 P-cores + 4 E-cores), 32 GB RAM, NVIDIA GeForce RTX 4060 (8 GB VRAM, 272 GB/s peak bandwidth, Driver 620.73.04), CUDA 13.5  
**Dataset:** 100,000,000 synthetic `customers` rows (`age: u8`, `income: u32`, `state: u8`, `married: bool`, `owns_house: bool`)  
**Verification:** Bit-exact identical results verified across `CpuBackend`, `CudaBackend` (all 5 strategies), and `DuckDB 2.0.1` (in-memory).

## Upfront Build & Load Costs (Excluded from Query Timings)

| Step | Time | Size |
| --- | ---: | ---: |
| Synthetic segment build (`raw + BSI + state_eq`) | 1,616.95 ms | 1,585.5 MB (`raw=596.0`, `bsi=393.4`, `state_eq=596.0`) |
| Save binary segment to disk | 308.87 ms | 1,585.5 MB |
| Upload segment to GPU VRAM (`load_segment`) | 304.59 ms | 1,585.5 MB (~5.2 GB/s PCIe) |
| DuckDB CSV load into in-memory table | 1,531.86 ms | 100M rows |

## Query Latency Comparison (p50 ms, 20 warm iterations)

| Query | DuckDB 2.0.1 (CPU) | CPU Best | CUDA `raw-fused` | CUDA `bsi` (cold) | CUDA `cached-bitmaps` | CUDA `bsi+cache` | Best CUDA vs DuckDB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q1_bool_eq_cnt` (~0.4%) | 14.669 ms | 13.738 ms | 2.632 ms | 0.751 ms | **0.157 ms** | **0.158 ms** | **93.4×** |
| `q2_age_bool_cnt` (~14%) | 16.410 ms | 3.102 ms | 2.641 ms | 0.750 ms | **0.157 ms** | **0.159 ms** | **104.5×** |
| `q3_age_bool_sum` (~14%) | 25.473 ms | 14.311 ms | 3.182 ms | 1.765 ms | 1.917 ms | **1.376 ms** | **18.5×** |
| `q4_inc_50pct_sum` (~50%) | 13.775 ms | 8.778 ms | 3.495 ms | 1.889 ms | 1.789 ms | **1.029 ms** | **13.4×** |
| `q5_sparse_01pct_sum` (~0.1%) | 21.543 ms | 10.704 ms | 4.157 ms | 1.997 ms | 1.243 ms | **0.756 ms** | **28.5×** |
| `q6_between_sum` (~6%) | 24.403 ms | 14.000 ms | 3.137 ms | 2.262 ms | 1.581 ms | **1.374 ms** | **17.8×** |

## Bandwidth Observations

- Dense CUDA bitmap/BSI kernels reached **236–278 GB/s** effective throughput against the RTX 4060's 272 GB/s theoretical peak.
- Sparse `q5_sparse_01pct_sum` reached **412.1 GB/s** effective throughput on `CUDA bsi+cache` by skipping zero `u64` words in the selection mask.
- Even with an empty cache (**cold**), `CUDA bsi` beat `CUDA raw-fused` by **1.4×–3.5×** on every query and beat DuckDB by **7.3×–21.9×**.

---

## Official TPC-H Benchmarks (SF=10, 59,986,052 `lineitem` Rows)

**Hardware:** Linux x86_64 — Intel Core i5-12600K (10C/16T: 6 P-cores + 4 E-cores), 32 GB RAM, NVIDIA GeForce RTX 4060 (8 GB VRAM), CUDA 13.5  
**Segment memory:** `raw=629.3 MB`, `bsi=357.5 MB`, `total=986.8 MB` (`load_segment=248.14 ms`)  
**Verification:** Exact match to the last decimal place across DuckDB 2.0.1, CPU, and CUDA on Q6 (`1230113636.0101`) and all 4 groups of Q1 (`59,142,609` rows).

| Query | DuckDB 2.0.1 (CPU) | CPU Best | CUDA `raw-fused` | CUDA `bsi` (cold) | CUDA `bsi+cache` (warm) | Best CUDA vs DuckDB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **TPC-H Q6** (~1.9% sel, `SUM(p * d)`) | 34.725 ms | 10.383 ms | 1.266 ms | 2.278 ms | **1.006 ms** | **34.5×** |
| **TPC-H Q1** (~98.6% sel, 4-group `GROUP BY`) | 144.181 ms | 15.509 ms | 5.568 ms | 4.708 ms | **4.244 ms** | **34.0×** |

### Key Takeaways from TPC-H
- **Hybrid `BSI + Predicate Cache + Masked Raw Expression` won BOTH Q6 and Q1 on GPU:**
  - On **Q6** (cross-column `SUM(price * discount)`), `CUDA bsi+cache` hit **~1.0 ms** (**34.5×** faster than DuckDB), proving that caching BSI predicate bitmaps accelerates even multi-column arithmetic queries.
  - On **Q1** (98.6% selectivity, 4-group `GROUP BY` with 8 simultaneous aggregates), eliminating shared-memory atomic contention via per-thread register accumulators dropped CUDA latency from `23.4 ms` → **`4.244 ms`** (**34.0×** faster than DuckDB), and reading the `7.5 MB` cached `l_shipdate` bitmap beat rescanning the `120 MB` raw `u16` `l_shipdate` column (`4.24 ms` vs `5.57 ms`).

---

## Official CPU-Mode TPC-H Benchmarks (Apple M4, SF=10, 59,986,052 `lineitem` Rows)

**Hardware:** Apple M4 (10 cores: 4 P-cores + 6 E-cores), CPU-only (`--cpu-only`, 60 × 1M-row segments in `./tpch_db_cpu`)  
**Engines:** `ImmutableDB` (`immutabledb-sql`, `--iters 20`) vs `DuckDB 2.0.1` (CPU, in-memory)  
**Verification:** Bit-exact identical results verified on Q6 (`1230113636.0101` / `12301136360101`) and all 4 Q1 groups (`59,142,609` matching rows).

### 1. Steady-State Tight Loop (`--iters 20 --pause-ms 0`)

Measures peak steady-state throughput with hot CPU clocks, awake worker threads, and warm L2/SLC (DuckDB run on the identical fixed-point `lineitem.csv` schema & SQL):

| Query | DuckDB Cold (ms) | DuckDB Warm p50 (ms) | ImmutableDB Cold (ms) | ImmutableDB Warm p50 (ms) | ImmutableDB Warm p99 (ms) | Speedup vs DuckDB (p50) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **TPC-H Q6** (~1.9% sel, `SUM(p * d)`) | 274.735 | 25.053 | 16.102 | **2.917** | 3.262 | **8.59×** |
| **TPC-H Q1** (~98.6% sel, 4-group `GROUP BY`) | 183.384 | 60.615 | 25.982 | **19.851** | 21.444 | **3.05×** |

### 2. Interactive Paced Mode (`--iters 20 --pause-ms 500`)

Measures single-user interactive / BI dashboard wake-up latency with a 500 ms idle pause before every warm iteration (includes OS DVFS frequency ramp-up, thread-pool wakeup, and partial cache cooling; DuckDB run via `scripts/bench_tpch.py --sf 10 --iters 20 --pause-ms 500`):

| Query | DuckDB Cold (ms) | DuckDB Warm p50 (ms) | DuckDB Warm p99 (ms) | ImmutableDB Cold (ms) | ImmutableDB Warm p50 (ms) | ImmutableDB Warm p99 (ms) | Speedup vs DuckDB (p50 / p99) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **TPC-H Q6** (~1.9% sel) | 576.766 | 40.427 | 144.742 | **15.069** | **14.397** | **18.289** | **2.81× / 7.91×** |
| **TPC-H Q1** (~98.6% sel) | 783.856 | 379.495 | 521.150 | **38.468** | **40.229** | **43.067** | **9.43× / 12.10×** |

> **Note on `pause=0` vs `pause=500ms` discrepancy on macOS (Apple Silicon):** The jump from `2.9 → 14.4 ms` (Q6) and `19.9 → 40.2 ms` (Q1) on Apple M4 is driven by macOS power management rather than engine overhead. During a 500 ms idle window, macOS aggressively drops CPU cluster frequencies (DVFS), parks P-cores, and sleeps Rayon/DuckDB worker threads; when a sub-20 ms query wakes from idle, waking threads initially land on E-cores before migrating to ramping P-cores, and L2/SLC caches cool. By contrast, on the Linux x86_64 desktop (fast hardware P-state scaling without aggressive laptop P-core parking), the exact same 500 ms pause adds only ~0.4 ms.
>
> **Note on Q1 schemas:** In the interactive run above, `scripts/bench_tpch.py` executes official DuckDB `dbgen` `DECIMAL` Q1 (including `sum_disc_price` and `sum_charge`), while `immutabledb-sql` runs the fixed-point integer Q1 in `tpch_sf10/tpch_query.sql` (`COUNT/SUM/AVG`). Full incremental optimization history is recorded in [docs/cpu_optimization_log.md](docs/cpu_optimization_log.md).

---

## Official CPU-Mode TPC-H Benchmarks (Linux x86_64, SF=10, 59,986,052 `lineitem` Rows)

**Hardware:** Linux x86_64 — Intel Core i5-12600K (10 cores: 6 P-cores + 4 E-cores / 16 threads), 32 GB RAM (31 GiB usable), CPU-only (`--cpu-only`, 60 × 1M-row segments)  
**Engines:** `ImmutableDB` (`immutabledb-sql`, `--iters 20`) vs `DuckDB 2.0.1` (`scripts/bench_tpch.py --sf 10 --iters 20`)  
**Verification:** Bit-exact identical results on Q6 (`1230113636.0101` / `12301136360101`) and all 4 Q1 groups (`59,142,609` matching rows).

### 1. Steady-State Tight Loop (`--iters 20 --pause-ms 0`)

| Query | DuckDB Cold (ms) | DuckDB Warm p50 (ms) | DuckDB Warm p99 (ms) | ImmutableDB Cold (ms) | ImmutableDB Warm p50 (ms) | ImmutableDB Warm p99 (ms) | Speedup vs DuckDB (p50 / p99) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **TPC-H Q6** (~1.9% sel) | 40.525 | 34.652 | 35.401 | **15.569** | **6.445** | **6.953** | **5.38× / 5.09×** |
| **TPC-H Q1** (~98.6% sel) | 144.596 | 141.791 | 150.975 | **19.106** | **15.643** | **16.212** | **9.06× / 9.31×** |

### 2. Interactive Paced Mode (`--iters 20 --pause-ms 500`)

| Query | DuckDB Cold (ms) | DuckDB Warm p50 (ms) | DuckDB Warm p99 (ms) | ImmutableDB Cold (ms) | ImmutableDB Warm p50 (ms) | ImmutableDB Warm p99 (ms) | Speedup vs DuckDB (p50 / p99) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **TPC-H Q6** (~1.9% sel) | 35.139 | 34.629 | 36.337 | **15.357** | **6.869** | **7.199** | **5.04× / 5.05×** |
| **TPC-H Q1** (~98.6% sel) | 152.751 | 141.694 | 155.934 | **21.166** | **15.994** | **16.848** | **8.86× / 9.26×** |

*Unlike macOS on Apple Silicon (where aggressive DVFS/P-core parking adds ~11–20 ms after a 500 ms idle pause), Linux adds only ~0.4 ms of wake-up overhead (`6.45 → 6.87 ms` on Q6, `15.64 → 15.99 ms` on Q1).*

---

## Official GPU-Mode TPC-H Benchmarks (Linux x86_64 + CUDA, SF=10, 59,986,052 `lineitem` Rows)

**Hardware:** Linux x86_64 — Intel Core i5-12600K (10C/16T), 32 GB RAM, NVIDIA GeForce RTX 4060 (8 GB VRAM, 272 GB/s peak bandwidth, Driver 620.73.04), CUDA 13.5 (60 × 1M-row segments in VRAM)  
**Engines:** `ImmutableDB CUDA` (`immutabledb-sql --iters 20`) vs `DuckDB 2.0.1 Sirius` (`scripts/bench_tpch.py --sf 10 --iters 20 --sirius`) and `DuckDB 2.0.1 CPU`

| Query | DuckDB CPU p50 (ms) | DuckDB Sirius Cold / p50 / p99 (ms) | ImmutableDB CUDA Cold / p50 / p99 (ms) | CUDA vs DuckDB CPU (p50) | CUDA vs Sirius (p50) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **TPC-H Q6** (~1.9% sel) | 34.652 | 36.054 / 35.027 / 36.248 | **6.996** / **1.554** / **2.222** | **22.30×** | **22.54×** |
| **TPC-H Q1** (~98.6% sel) | 141.791 | 213.883 / 215.243 / 236.510 | 82.746* / **11.149** / **12.122** | **12.72×** | **19.31×** |

*\*Q1 cold time includes one-time NVRTC JIT compilation (`jit_compiled=1`, ~70 ms) because Q1 was run ad-hoc rather than via `PREPARE`; warm iterations incur 0 ms compile time (`min=10.193 ms`, `p50=11.149 ms`). Q6 (`min=1.280 ms`, `p50=1.554 ms`) uses fused 4-bitmap `AND` inside the Tier 2 NVRTC kernel.*

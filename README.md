# immutabledb

Experimental GPU-native analytical query engine built around **immutable data segments**, Bit-Sliced Indexes (BSIs), and predicate bitmap caching.

See [DESIGN.md](DESIGN.md) for the architecture overview and Architecture Decision Records ([docs/adr/](docs/adr/)).

## Prerequisites

- Rust toolchain (`rustc` / `cargo`)
- **For CUDA benchmarks:** NVIDIA CUDA toolkit (for `cudarc` / NVRTC) on a CUDA-capable GPU
- **For DuckDB baseline:** [`uv`](https://docs.astral.sh/uv/) (or Python 3 with `duckdb` installed)

## Running Tests

```bash
cargo test
```

## Benchmarking

### 1. CPU-Only (macOS / Linux)

```bash
cargo run --release --bin immutabledb-bench -- --rows 10000000 --iters 10 --backend cpu
```

### 2. CUDA + CPU Bit-Exact Verification & Shootout (Linux / NVIDIA GPU)

Quick 10M-row sanity check (verifies CUDA matches CPU bit-for-bit across all queries and strategies):

```bash
cargo run --release --features cuda --bin immutabledb-bench -- \
  --rows 10000000 --iters 10 --backend both
```

Full 100M-row benchmark (saves compiled binary segment for fast reruns and exports CSV for DuckDB):

```bash
cargo run --release --features cuda --bin immutabledb-bench -- \
  --rows 100000000 --iters 20 --backend both \
  --save-segment customers_100m.seg \
  --export-csv customers_100m.csv
```

Subsequent runs can reload the prebuilt segment directly:

```bash
cargo run --release --features cuda --bin immutabledb-bench -- \
  --load-segment customers_100m.seg --iters 20 --backend cuda
```

> **VRAM note:** On 100M rows with all indexes enabled (`raw + BSI + state_eq`), segment VRAM footprint is ~1.55 GB plus the predicate bitmap cache (`--cache-mb`, default `1024`), fitting comfortably in an 8 GB GPU.

### 3. DuckDB Baseline (Same Dataset)

```bash
uv run --with duckdb python3 scripts/bench_duckdb.py customers_100m.csv --iters 20
```

Both `immutabledb-bench` and `scripts/bench_duckdb.py` report data load time separately and time **only** in-memory / VRAM-resident query execution (cold, warm p50, warm p99).

### 4. Official TPC-H Benchmarks (Q6 & Q1)

Generate official TPC-H `lineitem` data via DuckDB (`--sf 10` ≈ 60M rows, `--sf 20` ≈ 120M rows) and benchmark DuckDB:

```bash
uv run --with duckdb --with numpy python3 scripts/bench_tpch.py --sf 10 --export lineitem_sf10.bin --iters 20
```

Run `immutabledb-tpch` on the exact same dataset (verifying bit-exact CUDA vs CPU results):

```bash
cargo run --release --features cuda --bin immutabledb-tpch -- \
  --input lineitem_sf10.bin --iters 20 --backend both
```

### 5. Phase 2 Demo (Staged Mutations, Manual `OPTIMIZE`, Zone-Map Pruning & Hybrid GPU/CPU Execution)

Run on CPU (macOS / Linux):

```bash
cargo run --release --bin immutabledb-phase2 -- --rows 400000 --segments 4
```

Run on CUDA (Linux / NVIDIA GPU) — set `--vram-budget-mb` smaller than the working set to exercise concurrent hybrid VRAM (CUDA) + Host-RAM (CPU) execution and heat-based promotion:

```bash
cargo run --release --features cuda --bin immutabledb-phase2 -- \
  --rows 4000000 --segments 4 --vram-budget-mb 64
```

### 6. Phase 3 Interactive SQL REPL, DDL, & CSV Loader (`immutabledb-sql`)

Starts clean with zero hardcoded tables — define schemas with standard SQL `CREATE TABLE`, bulk-load CSVs with `COPY ... FROM`, publish with `OPTIMIZE`, and query with Tier 1 / Tier 2 `PREPARE` + `EXECUTE`:

```bash
cargo run --release --features cuda --bin immutabledb-sql -- --segment-rows 1000000 --vram-budget-mb 4096
```

Example session (or pass `-f script.sql` / `-e "..."` to run non-interactively):

```sql
CREATE TABLE customers (
    id INT PRIMARY KEY,
    age TINYINT,
    state UTINYINT,
    income INT,
    married BOOLEAN,
    owns_house BOOLEAN
);

COPY customers FROM 'customers.csv' (FORMAT CSV, HEADER true);
OPTIMIZE customers;

-- Tier 1 pre-compiled primitives (0 ms compile):
SELECT state, COUNT(*), SUM(income), MIN(age), MAX(age), AVG(income)
FROM customers
WHERE age >= 30 AND married = true
GROUP BY state
ORDER BY state
LIMIT 10;

-- Tier 2 NVRTC JIT with zero cold-start via PREPARE / EXECUTE:
PREPARE weighted AS
    SELECT SUM(income * ($1 - age)) AS score
    FROM customers
    WHERE age >= $2;

EXECUTE weighted(100, 30);
```

# immutabledb

Experimental GPU-native analytical query engine built around **immutable data segments**, Bit-Sliced Indexes (BSIs), and predicate bitmap caching.

See [DESIGN.md](DESIGN.md) for the architecture overview, [SQL.md](SQL.md) for the full SQL reference, and Architecture Decision Records ([docs/adr/](docs/adr/)).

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

### 6. Interactive SQL Engine, DDL, CSV Loading & Durable `--data-dir` (`immutabledb-sql`)

`immutabledb-sql` starts with an empty catalog (no hardcoded schemas or datasets). Pass `--data-dir ./mydb` to persist table schemas, compiled BSI `.seg` files, atomic `manifest.json` snapshots, and un-optimized staged mutations via `pwal` (ADR-0011):

```bash
# Durable mode on CUDA (drop `--features cuda` or pass `--cpu-only` on macOS/CPU-only):
cargo run --release --features cuda --bin immutabledb-sql -- \
  --data-dir ./mydb --segment-rows 1000000 --vram-budget-mb 4096

# Non-interactive script execution:
cargo run --release --bin immutabledb-sql -- --data-dir ./mydb -f init.sql
cargo run --release --bin immutabledb-sql -- --data-dir ./mydb -e "SHOW TABLES; SELECT COUNT(*) FROM customers;"
```

#### Creating & Inspecting Tables

Supported SQL column types:

| SQL Types | Internal Representation | BSI Indexed |
| --- | --- | --- |
| `BOOLEAN`, `BOOL` | 1-bit packed bitmap | N/A (native bitmap) |
| `TINYINT`, `UTINYINT`, `UINT8` | `u8` (0–255) | Yes |
| `SMALLINT`, `USMALLINT`, `UINT16` | `u16` (0–65,535) | Yes |
| `INT`, `INTEGER`, `UINT32`, `BIGINT` | `u32` (0–4,294,967,295) | Yes |

```sql
CREATE TABLE customers (
    id INT PRIMARY KEY,
    age TINYINT,
    state UTINYINT,
    income INT,
    married BOOLEAN,
    owns_house BOOLEAN
);

-- Also supports `CREATE TABLE IF NOT EXISTS ...`, table-level `PRIMARY KEY (id)`,
-- `SHOW TABLES;`, `DESCRIBE customers;`, and `DROP TABLE [IF EXISTS] customers;`.
SHOW TABLES;
DESCRIBE customers;
```

#### Loading Data (CSV Bulk `COPY`, `INSERT`, `UPDATE`, `DELETE` + `OPTIMIZE`)

All writes (`COPY`, `INSERT`, `UPDATE`, `DELETE`) are staged in the append log (`pwal` when `--data-dir` is set) and remain invisible to live queries until you run `OPTIMIZE <table>;` to compile immutable BSI segments and atomically publish a new `Manifest` (ADR-0009, ADR-0011):

```sql
-- Bulk-load from CSV (PostgreSQL / DuckDB compliant COPY syntax):
COPY customers FROM 'customers.csv' (FORMAT CSV, HEADER true);

-- Optional column list, custom delimiter, or headerless CSV:
-- COPY customers (id, age, state, income, married, owns_house)
--   FROM 'customers.tsv' (FORMAT CSV, HEADER false, DELIMITER '	');

-- Row-level DML (also staged until OPTIMIZE):
INSERT INTO customers VALUES (1000001, 34, 12, 125000, true, true);
UPDATE customers SET income = 150000 WHERE id = 1000001;
DELETE FROM customers WHERE id = 42;

-- Compile staged data into immutable BSI segments and publish atomically:
OPTIMIZE customers;
```

> **Restart durability:** With `--data-dir ./mydb`, restarting `immutabledb-sql` reloads compiled `.seg` files directly (no CSV re-parsing or BSI recompilation) and automatically replays any un-optimized `pwal` mutations back into the staging log.

#### Querying (Tier 1 Pre-Compiled Primitives & Tier 2 `PREPARE` / `EXECUTE`)

```sql
-- Tier 1 pre-compiled primitives (0 ms compile time):
SELECT state, COUNT(*) AS cnt, SUM(income) AS total, MIN(age), MAX(age), AVG(income)
FROM customers
WHERE age >= 30 AND married = true
GROUP BY state
ORDER BY total DESC
LIMIT 10;

-- Tier 2 NVRTC JIT for arbitrary cross-column arithmetic with zero cold-start via PREPARE / EXECUTE:
PREPARE weighted AS
    SELECT SUM(income * ($1 - age)) AS score
    FROM customers
    WHERE age >= $2;

EXECUTE weighted(100, 30);
```

#### Generating TPC-H CSVs for SQL Benchmarking

Use [scripts/gen_tpch_csv.py](scripts/gen_tpch_csv.py) to generate official TPC-H CSVs (`lineitem.csv`, plus optional `--all-tables` for `orders.csv` & `customer.csv`) and auto-generated `tpch_load.sql` & `tpch_query.sql` scripts:

```bash
# Generate TPC-H SF=1 (~6M rows) or SF=10 (~60M rows) CSVs + SQL scripts:
uv run --with duckdb python3 scripts/gen_tpch_csv.py --sf 1 --out-dir ./tpch_sf1

# 1. Load via CREATE TABLE + COPY + OPTIMIZE:
cargo run --release --features cuda --bin immutabledb-sql -- \
  --data-dir ./tpch_db -f ./tpch_sf1/tpch_load.sql

# 2. Run TPC-H Q6 & Q1 SQL benchmarks:
cargo run --release --features cuda --bin immutabledb-sql -- \
  --data-dir ./tpch_db --iters 20 -f ./tpch_sf1/tpch_query.sql
```

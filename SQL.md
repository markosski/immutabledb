# immutabledb SQL Reference

`immutabledb` provides an analytical SQL interface via the `immutabledb-sql` CLI/REPL and the Rust `Catalog::execute_sql` API. Queries execute over immutable Bit-Sliced Index (BSI) segments on GPU (CUDA) and/or CPU using a **Two-Tier Execution Engine** (ADR-0010).

---

## Quick Reference

| Category | Supported Statements |
| --- | --- |
| **DDL & Introspection** | `CREATE TABLE [IF NOT EXISTS]`, `DROP TABLE [IF EXISTS]`, `SHOW TABLES`, `DESCRIBE <table>` / `DESC <table>` |
| **Ingestion & DML** | `COPY <table> [(cols)] FROM '<file>' (...)`, `INSERT INTO ... VALUES ...`, `UPDATE ... SET ... WHERE <pk> = <val>`, `DELETE FROM ... WHERE <pk> = <val>` |
| **Publishing** | `OPTIMIZE [<table>]` |
| **VRAM Management** | `ALTER TABLE <table> SET VRAM PRIORITY HOT \| NORMAL \| COLD`, `SHOW VRAM`, `REBALANCE VRAM` |
| **Queries** | `SELECT ... FROM <table> [WHERE ...] [GROUP BY ...] [ORDER BY ...] [LIMIT n]` |
| **Prepared Statements** | `PREPARE <name> AS <SELECT ...>`, `EXECUTE <name> [(p1, p2, ...)]` |

---

## Supported Data Types

All integer columns are stored as unsigned fixed-width integers and automatically receive a Bit-Sliced Index (BSI). Boolean columns are stored natively as 1-bit packed bitmaps.

| SQL Type Aliases | Internal Type | Range | BSI Indexed |
| --- | --- | --- | --- |
| `BOOLEAN`, `BOOL` | 1-bit packed bitmap | `true` / `false` | Native bitmap |
| `TINYINT`, `UTINYINT`, `UINT8`, `U8`, `INT8` | `u8` | `0` – `255` | Yes |
| `SMALLINT`, `USMALLINT`, `UINT16`, `U16`, `INT16` | `u16` | `0` – `65,535` | Yes |
| `INT`, `INTEGER`, `UINTEGER`, `UINT32`, `U32`, `INT4`, `INT32`, `BIGINT`, `INT64`, `UINT64` | `u32` | `0` – `4,294,967,295` | Yes |

> **Note:** `BIGINT` / `INT64` / `UINT64` currently map internally to `u32`. Floating-point (`FLOAT`/`DOUBLE`), `DECIMAL`, `DATE`/`TIMESTAMP`, and string (`VARCHAR`/`TEXT`) columns are not yet supported; encode dates as integer epoch days and decimals as scaled integers (see `scripts/gen_tpch_csv.py`).

---

## DDL & Catalog Introspection

### `CREATE TABLE`
Supports column-level `PRIMARY KEY`, table-level `PRIMARY KEY (col)`, and `IF NOT EXISTS`. If no `PRIMARY KEY` is specified, the first integer column is selected automatically.

```sql
CREATE TABLE IF NOT EXISTS customers (
    id INT PRIMARY KEY,
    age TINYINT,
    state UTINYINT,
    income INT,
    married BOOLEAN,
    owns_house BOOLEAN
);

-- Table-level primary key syntax:
CREATE TABLE orders (
    order_id INT,
    customer_id INT,
    amount INT,
    PRIMARY KEY (order_id)
);
```

### `DROP TABLE`
Removes the table from the catalog, deletes its on-disk directory (in `--data-dir` mode), releases its VRAM back to the shared catalog budget, and triggers a VRAM rebalance.

```sql
DROP TABLE orders;
DROP TABLE IF EXISTS orders;
```

### `SHOW TABLES` & `DESCRIBE`
```sql
SHOW TABLES;          -- Lists rows, vram/segments, priority, VRAM bytes, pending mutations, manifest version
DESCRIBE customers;   -- Lists columns, internal types, and BSI index flags
DESC customers;       -- Shorthand for DESCRIBE
```

---

## Data Loading, Mutations & `OPTIMIZE`

All writes (`COPY`, `INSERT`, `UPDATE`, `DELETE`) are **staged** in the append log (persisted to `pwal` when `--data-dir` is enabled) and remain **invisible to live queries** until you run `OPTIMIZE`. This guarantees lock-free, zero-contention analytical queries over immutable segments (ADR-0009, ADR-0011).

### `COPY ... FROM` (Bulk CSV Ingestion)
Uses PostgreSQL / DuckDB-compatible `COPY` syntax and streams directly into columnar batches:

```sql
COPY customers FROM 'customers.csv' (FORMAT CSV, HEADER true);

-- Explicit column order, headerless file, custom single-byte ASCII delimiter:
COPY customers (id, age, state, income, married, owns_house)
    FROM 'customers.tsv' (FORMAT CSV, HEADER false, DELIMITER '	');
```

- Supported options: `FORMAT CSV` (default), `HEADER true|false` (default `true`), `DELIMITER '<char>'` (default `,`).

### `INSERT`, `UPDATE`, `DELETE`
```sql
-- Single or multi-row INSERT (optional column list must include all schema columns):
INSERT INTO customers VALUES (1000001, 34, 12, 125000, true, true);
INSERT INTO customers (id, age, state, income, married, owns_house)
    VALUES (1000002, 41, 7, 98000, false, true),
           (1000003, 29, 12, 110000, true, false);

-- UPDATE and DELETE require a single primary-key equality predicate:
UPDATE customers SET income = 150000, married = true WHERE id = 1000001;
DELETE FROM customers WHERE id = 42;
```

### `OPTIMIZE`
Compiles all staged mutations for a table into new immutable BSI segments, writes them to disk (in `--data-dir` mode), pre-warms top-K hot predicate bitmaps, atomically swaps the `Manifest`, retires replaced segments, purges old WAL segments, and rebalances VRAM.

```sql
OPTIMIZE customers;
OPTIMIZE;             -- Shorthand when the catalog has only 1 table
```

---

## VRAM Priority & Residency Management

`Catalog` enforces a **shared catalog-wide VRAM budget** (`--vram-budget-mb`) across all tables. Each table has a persisted VRAM priority (`vram_priority` in `catalog.json`):

| Priority | Behavior |
| --- | --- |
| `HOT` | Loaded into VRAM first on startup; can evict `NORMAL` tables' segments when VRAM is tight. |
| `NORMAL` | Default. Claims remaining VRAM after `HOT` tables; evicted first (coldest segments first) under pressure. |
| `COLD` | Never uploaded to VRAM; always stays in Host RAM (CPU execution). Immediately evicted if demoted from `HOT`/`NORMAL`. |

```sql
-- Change a table's VRAM priority (persisted in catalog.json & rebalances immediately):
ALTER TABLE customers SET VRAM PRIORITY HOT;
ALTER TABLE archive   SET VRAM PRIORITY COLD;
ALTER TABLE staging   SET VRAM PRIORITY = NORMAL;  -- optional '='

-- Inspect shared VRAM budget and per-table residency:
SHOW VRAM;

-- Manually trigger a cross-table VRAM rebalance pass:
REBALANCE VRAM;
```

---

## Queries (`SELECT`)

`immutabledb` supports both **row-level projections** (`SELECT *`, `SELECT col1, col2`, arithmetic expressions) and **analytical aggregate queries** (`COUNT`, `SUM`, `MIN`, `MAX`, `AVG`, `GROUP BY`) over a single table.

### Row-Level Projections
- `SELECT * FROM <table> [WHERE ...] [ORDER BY ...] [LIMIT n]`
- `SELECT col1, col2 AS alias, col3 * 2 AS expr FROM <table> [WHERE ...] [ORDER BY ...] [LIMIT n]`
- `LIMIT` is optional; when omitted on a row-level projection, a default `LIMIT 1000` is applied automatically. Specify an explicit `LIMIT N` to request fewer or more rows.
- When `LIMIT N` is used without `ORDER BY`, execution stops early as soon as `N` matching rows are collected.

### Analytical Aggregate Queries
When a query uses `GROUP BY` or any aggregate function, every projected column must be either a `GROUP BY` column or an aggregate function:
- `COUNT(*)`
- `SUM(<expr>)`
- `MIN(<expr>)`
- `MAX(<expr>)`
- `AVG(<expr>)`

### Two-Tier Execution (ADR-0010)
The planner automatically classifies each query:
- **Tier 1 (`Tier1(pre-compiled)`):** `COUNT(*)` and simple single-column aggregates (`SUM(col)`, `MIN(col)`, `MAX(col)`, `AVG(col)`). Uses startup-compiled BSI/bitmap/group-by primitives with **0 ms compile time**.
- **Tier 2 (`Tier2(NVRTC-JIT)`):** Arbitrary cross-column integer arithmetic inside aggregates using `+`, `-`, `*`, `/`, unary `-`, and parentheses `(...)` (e.g. `SUM(extendedprice * (100 - discount))`). Compiled via NVRTC JIT and cached by normalized expression shape.

### `WHERE` Predicates
- **Integer comparisons:** `=`, `!=` / `<>`, `<`, `<=`, `>`, `>=`, `BETWEEN <lo> AND <hi>`, `NOT BETWEEN <lo> AND <hi>`
- **Boolean predicates:** `col = true`, `col = false`, `col != true`, or bare `col` (equivalent to `col = true`)
- **Boolean logic:** `AND`, `OR`, `NOT`, and arbitrary parentheses `(...)`
- **Zone-map pruning:** Segments whose min/max bounds cannot match the filter are skipped before scanning.

### `GROUP BY`, `ORDER BY`, `LIMIT`
- `GROUP BY col1, col2, ...` — groups by one or more table columns.
- `ORDER BY <alias | column | 1-based ordinal> [ASC | DESC], ...`
- `LIMIT <n>`

### Examples
```sql
-- Tier 1 filtered aggregation with GROUP BY, ORDER BY, and LIMIT:
SELECT state,
       COUNT(*) AS cnt,
       SUM(income) AS total_income,
       MIN(age) AS min_age,
       MAX(age) AS max_age,
       AVG(income) AS avg_income
FROM customers
WHERE age BETWEEN 25 AND 55 AND married AND NOT (state = 0)
GROUP BY state
ORDER BY total_income DESC
LIMIT 10;

-- Tier 2 cross-column arithmetic (TPC-H Q6 style):
SELECT SUM(l_extendedprice * l_discount) AS revenue
FROM lineitem
WHERE l_shipdate >= 8766
  AND l_shipdate < 9131
  AND l_discount BETWEEN 5 AND 7
  AND l_quantity < 24;
```

---

## Prepared Statements (`PREPARE` / `EXECUTE`)

`PREPARE` parses, validates, and eagerly JIT-compiles any Tier 2 GPU kernels upfront so `EXECUTE` runs with **0 ms parse/compile overhead**. Supports 1-indexed integer parameters (`$1`, `$2`, ...) in both `WHERE` predicates and aggregate arithmetic expressions.

```sql
PREPARE weighted_score AS
    SELECT state,
           COUNT(*) AS cnt,
           SUM(income * ($1 - age)) AS score
    FROM customers
    WHERE age >= $2 AND married = true
    GROUP BY state
    ORDER BY score DESC
    LIMIT 5;

EXECUTE weighted_score(100, 30);
EXECUTE weighted_score(120, 40);
```

- Parameters are 64-bit signed integers (`i64`) in arithmetic expressions; parameters bound to unsigned integer `WHERE` predicates must be non-negative.

---

## Current Limitations

The following SQL features are **not yet supported**:
- **Non-aggregated row projections:** `SELECT *` or projecting ungrouped raw columns without an aggregate function.
- **Multi-table queries:** `JOIN`, `UNION`, subqueries, and CTEs (`WITH ...`).
- **Post-aggregation filtering:** `HAVING`, `DISTINCT`, `COUNT(DISTINCT ...)`, window functions.
- **Column-to-column filters:** `WHERE col_a > col_b` (right-hand side of `WHERE` comparisons must be a literal or `$N` parameter).
- **Bulk/predicate DML:** `UPDATE` and `DELETE` currently require `WHERE <primary_key> = <literal>` (no range deletes or full-table updates).
- **Data types & NULLs:** No `NULL` values, `VARCHAR`/`TEXT`, `FLOAT`/`DOUBLE`, `DECIMAL`, or `DATE`/`TIMESTAMP` types.
- **Export:** `COPY ... TO` is not yet supported.

---

## Running SQL via `immutabledb-sql`

```bash
# Interactive REPL with durable storage and 4 GB shared VRAM budget:
cargo run --release --features cuda --bin immutabledb-sql -- \
  --data-dir ./mydb --segment-rows 1000000 --vram-budget-mb 4096

# Execute a SQL script file:
cargo run --release --bin immutabledb-sql -- --data-dir ./mydb -f query.sql

# Execute inline semicolon-separated statements and benchmark 20 warm iterations:
cargo run --release --bin immutabledb-sql -- \
  --data-dir ./mydb --iters 20 -e "SHOW VRAM; SELECT COUNT(*) FROM customers;"
```

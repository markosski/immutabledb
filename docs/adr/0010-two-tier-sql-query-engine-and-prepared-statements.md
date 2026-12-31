# ADR-0010: Two-Tier SQL Query Engine and Prepared Statements

- **Status:** Accepted
- **Date:** 2026-12-31

## Context

Through Phases 1 and 2, `immutabledb` validated its core GPU BSI + predicate `BitmapCache` execution model (`0.16 ms` `COUNT`, `1 ms` `SUM` on 100M rows; `34×` faster than DuckDB on TPC-H Q6 & Q1) and added multi-segment `Manifest` management, zone-map pruning, hybrid VRAM/Host-RAM execution, staged append-log mutations, and manual `OPTIMIZE` (ADR-0008, ADR-0009).

However, queries currently require constructing a Rust AST limited to `COUNT` and `SUM(col)`, while cross-column expressions and grouped aggregations (TPC-H Q6, Q1) rely on hand-written dataset-specific CUDA kernels.

To support arbitrary analytical SQL without sacrificing sub-millisecond latency, we face a classic GPU query-compilation trade-off:
- **Runtime JIT compilation (NVRTC)** takes ~5–20 ms per unique kernel — **6×–60× slower** than executing a 0.16–1.5 ms query.
- **Purely pre-compiled operators** avoid compile latency (`0 ms`), but cannot handle arbitrary cross-column arithmetic expressions (`SUM(price * (100 - discount) * (100 + tax))`) without materializing wide intermediate columns to VRAM.

## Decision

Adopt a **Two-Tier SQL Query Engine** paired with **Prepared Statements (`PREPARE` / `PreparedQuery`)** to eliminate runtime compile cold starts:

### 1. SQL Frontend & Unified Logical Planner
- Parse analytical SQL (`SELECT`, `WHERE`, `GROUP BY`, `ORDER BY`, `LIMIT`) and DML/admin commands (`INSERT`, `UPDATE`, `DELETE`, `OPTIMIZE`, `PREPARE`, `EXECUTE`) using `sqlparser-rs`.
- Route `WHERE` filters through per-segment min/max zone-map pruning (ADR-0008) and `BsiWithCache` (ADR-0006), regardless of whether the projection/aggregation executes in Tier 1 or Tier 2.

### 2. Tier 1 — Dataset-Agnostic Pre-Compiled Primitives (`0 ms` Compile Time)
- Maintain a compact, schema-agnostic library of CUDA kernels in `src/backend/cuda/kernels.cu` (and matching CPU implementations) compiled **once at engine startup** and reused across all tables, segments, and queries:
  - **Filtering & Boolean Logic:** `bsi_gte`, `bsi_eq`, `bitmap_and`, `bitmap_or`, `bitmap_not`, `bitmap_and_not`.
  - **Scalar Aggregations:** `COUNT` (`bitmap_popcount`), `SUM(col)` (`bsi_sum_masked`), **`MIN(col)` / `MAX(col)`** (BSI MSB→LSB bit-plane narrowing, zero raw column scan), and **`AVG(col)`** (associative `(sum, count)` partial-aggregate merge across VRAM and Host-RAM segments).
  - **General Low-Cardinality `GROUP BY`:** Generic register-pinned grouped aggregation kernels parameterized by `(group_key_col, agg_col, num_groups, where_mask)` so queries like `SELECT state, COUNT(*), SUM(income) ... GROUP BY state` execute at full GPU speed with `0 ms` compile overhead.

### 3. Tier 2 — Parameterized NVRTC JIT Kernel Cache (Arbitrary Expressions)
- When a query contains arbitrary cross-column arithmetic in `SELECT` / `SUM(expr)` / `GROUP BY` that cannot be expressed via Tier 1 primitives:
  - Use Tier 1 BSI + `BitmapCache` to produce the `WHERE` mask bitmap.
  - Generate a minimal masked CUDA kernel for the expression AST, compile it via NVRTC, and cache the resulting `CudaModule` keyed by **normalized expression AST shape** (passing runtime constants and column pointers as kernel arguments).
  - Repeated queries with the same expression shape (even with different filter literals or constants) reuse the cached module with `0 ms` compile overhead.

### 4. Prepared Statements (`PREPARE` / `PreparedQuery`) for Zero Cold-Start Execution
- Expose an explicit `prepare(sql) -> PreparedQuery` (and SQL `PREPARE name AS ...` / `EXECUTE name(...)`) lifecycle:
  - **`prepare()`** parses, validates against `TableSchema`, plans, and **eagerly compiles & caches any required Tier 2 NVRTC kernel ahead of time** (and optionally pre-warms static `WHERE` predicates in `BitmapCache`).
  - **`execute(&prepared, params)`** skips SQL parsing, planning, and NVRTC compilation completely, guaranteeing **0 ms compile cold start** even on the very first live execution.

## Consequences

- **Positive:**
  - Most analytical SQL queries (`COUNT`, `SUM`, `MIN`, `MAX`, `AVG`, low-cardinality `GROUP BY`) execute entirely in Tier 1 with **0 ms compile latency** even on ad-hoc first runs.
  - Arbitrary cross-column expressions (including TPC-H Q6 and Q1) require zero hand-written dataset-specific kernels while achieving near-VRAM-bandwidth execution.
  - `PREPARE` / `PreparedQuery` eliminates first-query JIT stalls for latency-sensitive dashboards and serving workloads.
- **Negative / Trade-offs:**
  - Ad-hoc (unprepared) Tier 2 queries still incur a one-time ~5–20 ms NVRTC compile penalty the first time a new expression shape is encountered.
  - Requires keeping CPU fallback expression evaluation bit-exact with generated CUDA Tier 2 kernels for hybrid VRAM + Host-RAM execution (ADR-0008).

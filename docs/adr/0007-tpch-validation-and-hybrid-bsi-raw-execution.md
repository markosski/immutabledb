# ADR-0007: TPC-H Validation and Hybrid BSI + Raw Expression Execution

- **Status:** Accepted
- **Date:** 2026-12-31

## Context

Phase 1 benchmarks (ADR-0006) showed that `BSI + Predicate Bitmap Cache` won across all 6 synthetic `COUNT` and single-column `SUM` queries on 100M rows. Before generalizing that into a permanent storage decision, we need to validate against standardized **TPC-H** analytical queries that expose two workloads where pure BSI has structural limitations:

1. **Cross-column arithmetic expressions** — e.g., TPC-H Q6 (`SUM(l_extendedprice * l_discount)`) and TPC-H Q1 (`SUM(l_extendedprice * (1 - l_discount) * (1 + l_tax))`). Pure BSI cannot multiply two bit-sliced columns without reconstructing per-row values.
2. **Multi-aggregate `GROUP BY` at high selectivity** — e.g., TPC-H Q1 (`WHERE l_shipdate <= '1998-09-02'`, ~98.5% selectivity, 4 groups, 8 simultaneous aggregates).

## Decision

1. **Benchmark Official TPC-H Data (`lineitem`, Q6 & Q1):**
   - Generate official TPC-H `lineitem` data using DuckDB's built-in `tpch` extension (`CALL dbgen(sf=N)`), supporting SF=1 (6M rows) for local validation and SF=10/20 (60M–120M rows) for RTX 4060 benchmarks.
   - Store decimal columns as exact fixed-point integers (`l_extendedprice` in cents as `u32`, `l_discount` and `l_tax` in percent as `u8`, `l_shipdate` as days since 1990-01-01 as `u16`, `l_quantity` as `u8`, `l_returnflag` / `l_linestatus` as dense `u8` codes) so results are exact with zero floating-point drift.

2. **Compare Three GPU Execution Paths on Q6 and Q1:**
   - **CUDA Raw Fused:** Single kernel reading raw columns and computing predicates + expressions + group-by in registers.
   - **CUDA BSI Filter + Masked Raw Expression:** BSI evaluates range predicates into a selection bitmap `M`, then a coalesced masked kernel computes the multi-column arithmetic / group-by over raw columns.
   - **CUDA BSI + Predicate Cache + Masked Raw Expression:** Warm predicate cache hit for `M` + masked raw expression kernel.

## Consequences

- **Positive:**
  - Directly measures whether BSI filtering + predicate caching still adds value when the aggregation itself requires raw columns (cross-column multiplication) or high-selectivity `GROUP BY`.
  - Establishes an official industry benchmark baseline (TPC-H Q6 & Q1) against DuckDB 2.0.1.
- **Negative / Trade-offs:**
  - Adds `u16` column support and two TPC-H-specific expression kernels (masked multiply-sum and 6-slot group-by) until a general expression bytecode/JIT is introduced in a later phase.

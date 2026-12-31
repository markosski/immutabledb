# ADR-0002: Immutable Segment Architecture and Phase 1 PoC Scope

- **Status:** Accepted
- **Date:** 2026-12-31

## Context

General-purpose analytical databases and GPU query engines must balance query speed with mutable ingestion, concurrency control, and broad SQL coverage. Our core hypothesis is that **treating data preparation as a compilation step**—spending upfront compute to produce heavily optimized, immutable, GPU-resident representations—can yield significantly faster analytical queries.

At the same time, a purely static snapshot engine has limited practical utility if new data can never be added. However, building ingestion, crash-safe manifests, and background compaction before proving the core GPU execution performance thesis risks premature complexity.

## Decision

### Target End-State Architecture (Recorded for Later Phases)
Adopt **immutability at the segment level** with **append-only ingestion at the database level**—*"data becomes progressively more optimized as it ages"*:
- **Active Append Buffer:** Mutable, basic columnar layout for recent writes; queryable against a stable prefix via conventional column scans.
- **Sealed Segments:** Immutable once flushed; queryable with basic statistics/encodings.
- **Optimized Segments:** Produced asynchronously by an `OPTIMIZE` compilation pass that merges smaller segments (tiered sizes, e.g., L0/L1/L2), reorders rows for locality, builds bitmap / bit-sliced / hierarchical indexes, and caches hot predicates.
- **Atomic Manifest Replacement:** Reference-counted segment manifests (e.g., `ArcSwap` in-memory + durable manifest publication) provide lock-free snapshot isolation without row-level MVCC or WAL mutation complexity.
- **Workload-Driven Adaptation:** Observed query predicates can guide which bitmaps, projections, and clustering keys are materialized during optimization.

### Phase 1 (PoC) Scope
Focus first on **validating the core performance hypothesis** on immutable segments before building the mutable append buffer or background optimizer:
- **Data model:** Single table, single immutable segment (or fixed set of segments), ~100M synthetic records.
- **Column types:** Integers and booleans.
- **Predicates & operators:** Equality, range comparisons (`<`, `<=`, `>`, `>=`, `BETWEEN`), boolean `AND`, `OR`, `NOT`.
- **Aggregations:** `COUNT(*)` and `SUM(col)` over filtered rows.
- **Benchmarks:** Compare four execution paths on the same dataset:
  1. DuckDB (established CPU baseline)
  2. Rust CPU bitmap/columnar engine (specialized CPU baseline)
  3. CUDA fused column scan (conventional GPU execution)
  4. CUDA bitmap / bit-sliced engine (immutable-optimized GPU execution)
- **Explicitly deferred past Phase 1:** SQL parser, active append buffer, background `OPTIMIZE` scheduler, distributed execution, joins, high-cardinality `GROUP BY`, sorting, and full-row materialization of large result sets.

## Consequences

- **Positive:**
  - Keeps Phase 1 tightly focused on measuring real hardware performance (latency, bandwidth utilization, VRAM footprint, cold vs. warm queries).
  - Designing around immutable `Segment` and `Manifest` primitives from day 1 ensures Phase 2 (append buffer + background `OPTIMIZE`) slots in cleanly without rewriting the execution engine.
- **Negative / Trade-offs:**
  - Phase 1 will not support live writes or SQL strings; queries will be constructed programmatically.

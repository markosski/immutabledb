# ADR-0004: Execution Model, Query Interface, and Phase 1 Persistence

- **Status:** Accepted
- **Date:** 2026-12-31

## Context

To benchmark our core hypothesis fairly in Phase 1 without getting bogged down in SQL frontends, JIT compiler infrastructure, or production storage format versioning, we need a minimal but realistic query interface, execution model, and snapshot persistence mechanism.

## Decision

1. **Programmatic Query AST (No SQL Parser in Phase 1):**
   - Queries are expressed via a typed Rust AST / builder supporting:
     - Predicates: `Eq`, `Ne`, `Lt`, `LtEq`, `Gt`, `GtEq`, `Between`
     - Boolean combinators: `And`, `Or`, `Not`
     - Aggregations: `Count`, `Sum(column)`
   - SQL parsing is explicitly deferred until after Phase 1 benchmarks validate the engine.

2. **Execution Strategies:**
   - **Bitmap / BSI Execution Engine (Primary Thesis):** General-purpose operator suite (`AND`, `OR`, `NOT`, `XOR`, BSI range comparison, `POPCOUNT` reduction, BSI `SUM`, and masked raw-column `SUM`) implemented on both CPU and CUDA backends.
   - **Fused Column Scan Baseline:** Rather than building an NVRTC runtime JIT compiler in Phase 1, implement hand-written / parameterized fused CUDA (and CPU) kernels for our benchmark query shapes. This gives an accurate upper bound for conventional fused GPU execution without delaying the PoC. NVRTC / JIT fusion is deferred to a later phase.

3. **Simple Binary Snapshot Persistence (Phase 1):**
   - Support compiling synthetic or imported datasets in memory and saving/loading immutable segments using a simple, `mmap`-friendly binary layout (metadata header + 128-byte aligned raw buffer blobs).
   - Provide a lightweight exporter (Parquet or CSV) so DuckDB benchmarks run against the exact same generated dataset.
   - Formal versioned file formats, compression codecs, and crash-safe manifest logs are deferred to Phase 2.

## Consequences

- **Positive:**
  - Keeps Phase 1 focused on execution throughput and memory bandwidth rather than parser or JIT compiler boilerplate.
  - Fast benchmark iteration: 100M-row segments can be compiled once and reloaded quickly across runs.
  - Apples-to-apples comparison with DuckDB on identical data.
- **Negative / Trade-offs:**
  - Fused column scan benchmarks are limited to the parameterized/hand-written query shapes in Phase 1 until dynamic kernel compilation is added.

# ADR-0005: Predicate Bitmap Caching, Project Layout, and Benchmark Matrix

- **Status:** Accepted
- **Date:** 2026-12-31

## Context

In our follow-up design discussion comparing **Fused Column Scans**, **Precomputed Bitmaps**, and **Bit-Sliced Indexes (BSIs)**, we identified a key hybrid strategy:

- On a cold query (cache miss), a fused column scan over a wide column (e.g., `u32` `income`, 400 MB for 100M rows) can persist the resulting 1-bit-per-row predicate bitmap (12.5 MB) for only ~3% extra memory traffic.
- On subsequent warm queries containing that predicate, reading the 12.5 MB bitmap reduces memory traffic by up to **32×** compared to rescanning the raw column.
- Because every uncompressed bitmap for a segment has identical size, cache management is straightforward and can use **cost-weighted LFU/LRU (`frequency × bytes_saved`)**, an **admission policy** (e.g., persist on second hit or explicit policy), and **automatic reclamation** when immutable segments are replaced.

We also need a concrete project layout and benchmark matrix that builds and tests cleanly on macOS (CPU) while enabling the CUDA backend on Linux (RTX 4060) via a feature flag.

## Decision

### 1. Predicate Bitmap Cache & Pruning Policy
- Cache bitmaps keyed by `(segment_id, canonical_predicate)`.
- Enforce a configurable memory budget (`max_bytes`).
- Support configurable admission (`min_hits`, default `1` for explicit persist benchmarks or `2` to filter one-hit wonders) and **cost-weighted eviction** prioritizing `hits × bytes_saved_per_scan` (with LRU tie-breaking) so wide-column predicates (`u32`/`u64`) and hot predicates stay resident over cheap `u8` predicates.
- Boolean columns are already bitmaps and are never duplicated in the cache.

### 2. Project Layout (Single Crate with Optional `cuda` Feature)
```text
immutabledb/
├── Cargo.toml
├── src/
│   ├── lib.rs
│   ├── bitmap.rs        # 128B-aligned u64 Bitmap (zero-padded tail)
│   ├── bsi.rs           # Bit-Sliced Index compiler & exact k bit-planes
│   ├── segment.rs       # Immutable Segment (raw cols + BSIs + binary save/load)
│   ├── cache.rs         # Predicate BitmapCache (budget + cost-weighted eviction)
│   ├── query.rs         # Typed Query AST (Filter, Predicate, Agg::Count/Sum)
│   ├── datagen.rs       # Deterministic synthetic dataset generator (+ CSV export for DuckDB)
│   ├── backend/
│   │   ├── mod.rs       # ExecutionBackend trait, Strategy enum, ExecutionResult
│   │   ├── cpu.rs       # CPU Raw Fused, Fused+Cache, Cached Bitmaps, BSI
│   │   └── cuda/        # #[cfg(feature = "cuda")] cudarc host + .cu kernels
│   └── bin/bench.rs     # Benchmark CLI (p50/p99, GB/s, memory/VRAM, build time)
└── scripts/
    └── bench_duckdb.py  # DuckDB baseline over the exact same exported dataset
```

### 3. Benchmark Dataset & 6-Mode Shootout
- **Synthetic `customers` table** (configurable row count; `1M` for dev, `100M` for full benchmarks):
  - `age: u8` (`0..100`, raw + 7-bit BSI)
  - `income: u32` (`0..1_000_000`, raw + 20-bit BSI)
  - `state: u8` (`0..50`, raw + per-value equality bitmaps)
  - `married: bool` (packed bitmap)
  - `owns_house: bool` (packed bitmap)
- **Six benchmarked execution modes** across selectivity (`~0.1%`, `~10%`, `~50%`) and predicate counts (`1`, `3`, `5`):
  1. DuckDB (warm in-memory CPU baseline)
  2. Rust CPU (raw fused scan, cached bitmaps, BSI)
  3. CUDA Fused Raw Scan (cold, no cache)
  4. CUDA Fused Raw Scan + Persist Bitmap (measures cache-write overhead)
  5. CUDA Cached Bitmaps (warm cache hit)
  6. CUDA BSI (cold range + BSI `SUM`)

## Consequences

- **Positive:**
  - Single Cargo crate keeps iteration fast while `#[cfg(feature = "cuda")]` ensures zero CUDA dependencies on macOS.
  - Every execution strategy is directly comparable on the exact same `Segment` and `Query` AST, with `CpuBackend` acting as the bit-exact correctness oracle.
- **Negative / Trade-offs:**
  - If the project grows significantly in Phase 2 (append buffer, manifests, SQL), splitting into a multi-crate workspace may become worthwhile.

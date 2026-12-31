# immutabledb Design

Initial design discussion was captured here: https://chatgpt.com/share/6b36830c-5da0-83e8-a910-cfa7e7a9d4be

## Overview

`immutabledb` is an experimental GPU-native analytical query engine built around **immutable data segments**. Rather than optimizing a general-purpose mutable database for GPU offload, `immutabledb` treats segment/snapshot creation as an ahead-of-time compilation step—investing upfront work in physical layout, bitmap indexes, bit-sliced indexes, and clustering so repeated analytical queries execute at near-memory-bandwidth speed.

### Architectural Direction
- **End state:** Append-only at the database level, immutable at the segment level (`Active Append Buffer -> Sealed Segment -> Optimized Segment`), with atomic manifest swaps and background `OPTIMIZE` compilation passes.
- **Phase 1 (PoC):** Prove the core execution thesis on a single immutable table (~100M synthetic rows, integer & boolean columns, filter + `COUNT`/`SUM`) across swappable CPU and CUDA backends, benchmarked against DuckDB.

## Architecture Decision Records (ADRs)

| ADR | Title | Status |
| --- | --- | --- |
| [ADR-0001](docs/adr/0001-host-language-and-swappable-execution-backends.md) | Host Language and Swappable Execution Backends | Accepted |
| [ADR-0002](docs/adr/0002-immutable-segment-architecture-and-poc-scope.md) | Immutable Segment Architecture and Phase 1 PoC Scope | Accepted |
| [ADR-0003](docs/adr/0003-physical-data-representation-and-index-formats.md) | Physical Data Representation and Index Formats | Accepted |
| [ADR-0004](docs/adr/0004-execution-model-query-interface-and-persistence.md) | Execution Model, Query Interface, and Phase 1 Persistence | Accepted |
| [ADR-0005](docs/adr/0005-predicate-bitmap-cache-layout-and-benchmarks.md) | Predicate Bitmap Caching, Project Layout, and Benchmark Matrix | Accepted |
| [ADR-0006](docs/adr/0006-bsi-plus-predicate-cache-as-primary-gpu-strategy.md) | Adopt BSI + Predicate Bitmap Cache as Primary GPU Execution Strategy | Accepted |
| [ADR-0007](docs/adr/0007-tpch-validation-and-hybrid-bsi-raw-execution.md) | TPC-H Validation and Hybrid BSI + Raw Expression Execution | Accepted |
| [ADR-0008](docs/adr/0008-tiered-residency-and-hybrid-gpu-cpu-spilling.md) | Tiered Residency and Hybrid GPU/CPU Spilling Model | Accepted |
| [ADR-0009](docs/adr/0009-staged-append-log-mutations-and-manual-optimize.md) | Staged Append-Log Mutations and Manual `OPTIMIZE` Publish (Option A) | Accepted |
| [ADR-0010](docs/adr/0010-two-tier-sql-query-engine-and-prepared-statements.md) | Two-Tier SQL Query Engine and Prepared Statements | Accepted |
| [ADR-0011](docs/adr/0011-durable-data-dir-persistence-and-pwal-staging-wal.md) | Durable `--data-dir` Persistence with Atomic Manifests and `pwal` Staging WAL | Accepted |

## Benchmarks

See [BENCHMARKS.md](BENCHMARKS.md) for the Phase 1 100M-row RTX 4060 vs. CPU vs. DuckDB 2.0.1 results.

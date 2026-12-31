# ADR-0006: Adopt BSI + Predicate Bitmap Cache as Primary GPU Execution Strategy

- **Status:** Accepted
- **Date:** 2026-12-31

## Context

Phase 1 benchmarks on 100M synthetic rows (RTX 4060 + DuckDB 2.0.1, see [BENCHMARKS.md](../../BENCHMARKS.md)) tested five GPU execution strategies head-to-head: `raw-fused`, `fused+persist`, `cached-bitmaps`, `bsi`, and `bsi+cache`.

The measured results showed two clear outcomes:
1. **Cold path (cache miss):** `CUDA bsi` outperformed `CUDA raw-fused` on **every query** (`1.4×–3.5×` faster) because exact bit-width bit-planes (`7`-bit `age`, `20`-bit `income`) transfer significantly fewer bytes than byte/word-aligned raw columns and avoid per-row branching.
2. **Warm path (cache hit):** Cached predicate bitmaps reduced 100M-row `COUNT` queries to **0.158 ms** (`93×–103×` faster than DuckDB), while `BSI` `SUM` (`∑ 2^k · popcount(M & B_k)` with zero-word skipping) beat raw masked `SUM` across every selectivity tested (`0.1%`, `6%`, `14%`, `50%`), hitting **0.76–1.38 ms** (`13×–28×` faster than DuckDB).

## Decision

1. **Primary Execution Strategy:** Standardize on **`BSI + Predicate Bitmap Cache` (`BsiWithCache`)** as the default GPU execution strategy for optimized immutable segments:
   - Evaluate cached / precomputed predicates directly from VRAM bitmaps.
   - Evaluate uncached integer predicates via Bit-Sliced Indexes (admitting hot/high-savings bitmaps into `BitmapCache` under the cost-weighted eviction policy from ADR-0005).
   - Use fused multi-bitmap `AND + __popcll` kernels for `COUNT` (zero intermediate bitmap writes).
   - Use zero-word-skipping BSI `SUM` for integer aggregations.
2. **Keep Raw Columns Only Where Needed:** Raw columnar arrays remain valuable for unoptimized append buffers / L0 segments (Phase 2) and for non-BSI operations (e.g., returning raw row values), but optimized L2 GPU segments can operate primarily on bitmaps + BSIs.

## Consequences

- **Positive:**
  - Single unified strategy wins both cold and warm paths across `COUNT` and `SUM` without needing an NVRTC JIT compiler for arbitrary fused raw scans.
  - Lower VRAM footprint for optimized segments when raw numeric columns do not need to be resident in VRAM alongside BSIs.
- **Negative / Trade-offs:**
  - Very wide high-entropy columns (e.g., full 64-bit random integers or floating-point values) may still favor raw/bit-packed scans over 64-plane BSIs; we will evaluate those when adding `f64`/wide-int support.

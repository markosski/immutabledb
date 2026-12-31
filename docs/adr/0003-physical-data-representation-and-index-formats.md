# ADR-0003: Physical Data Representation and Index Formats

- **Status:** Accepted
- **Date:** 2026-12-31

## Context

The initial brainstorm explored representing each predicate as a 2D matrix with hashed identifiers. However, GPU memory controllers achieve peak bandwidth through coalesced linear reads across warps, and immutable snapshots allow dense ordinal addressing without hash collisions or empty slots.

Additionally, an immutable segment can afford to store multiple physical representations of the same logical column (raw arrays, bitmaps, bit-sliced indexes, and precomputed predicate bitmaps) so the query planner can choose the cheapest execution path.

## Decision

1. **Contiguous 1D Columnar Layout with Dense Ordinals:**
   - Discard 2D hashed matrices in favor of contiguous 1D columnar arrays indexed by dense internal row ordinals `0..num_rows`.
   - External IDs (if present) are stored as a regular column rather than used as physical addresses.

2. **Alignment and Tail Padding:**
   - Align all column and bitmap buffers to **128 bytes** (matching GPU cache lines / warp memory transactions and SIMD widths).
   - Pad all bitmaps to a multiple of **64 rows** (`u64` word granularity), with trailing padding bits strictly guaranteed to be `0`. This eliminates tail-masking and bounds branches inside bitwise operations and `popcount` reductions.

3. **Multi-Representation Columns:**
   A single logical column within an immutable segment may store one or more physical representations:
   - **Boolean:** Packed `u64` bitmap (`1 bit/row`, 12.5 MB per 100M rows).
   - **Integer (`u8`, `u16`, `u32`, `u64`):**
     - *Raw dense array:* Contiguous little-endian typed array for fused column scans and masked reductions.
     - *Bit-Sliced Index (BSI):* `k` packed `u64` bitmaps (one slice per significant bit, e.g., 7 slices for `age` in `0..127`, 20–32 slices for `income`). Enables bitmap-only range comparisons (`<`, `<=`, `>`, `>=`, `BETWEEN`) and `SUM` via `∑ 2^k · popcount(M & B_k)`.
     - *Precomputed predicate bitmaps (optional):* Materialized bitmaps for hot equality or threshold predicates (e.g., `age >= 30`), reducing predicate evaluation to a single memory read + bitwise `AND`.

4. **Deferral of Hierarchical Block Bitmaps & Clustering:**
   - Start Phase 1 with flat `u64` bitmaps and BSIs so we establish clean baseline measurements.
   - Defer hierarchical block-level bitmaps (`any_set` / `all_set` per 65,536-row block) and multidimensional row clustering (Z-order / Hilbert / sort keys) to a follow-up iteration, since coarse block skipping primarily benefits clustered/skewed distributions rather than uniformly random synthetic data.

## Consequences

- **Positive:**
  - Maximizes memory coalescing on CUDA and enables clean auto-vectorization / SIMD on CPU.
  - Zero-padded `u64` bitmap tails simplify both CPU and GPU kernels and prevent subtle off-by-one `popcount` bugs.
  - Multi-representation columns let us directly benchmark raw column scans vs. BSIs vs. precomputed bitmaps on the exact same segment.
- **Negative / Trade-offs:**
  - Storing raw columns alongside BSIs and precomputed bitmaps increases memory/VRAM footprint; the segment compiler will allow toggling which representations are built per column.

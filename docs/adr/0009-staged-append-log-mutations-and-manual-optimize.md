# ADR-0009: Staged Append-Log Mutations and Manual `OPTIMIZE` Publish (Option A)

- **Status:** Accepted
- **Date:** 2026-12-31

## Context

Supporting `INSERT`, `UPDATE`, and `DELETE` in an immutable-segment engine introduces a fundamental trade-off between **write visibility (freshness)** and **query-path simplicity/performance**:

- If `DELETE` appends a tombstone and `UPDATE` appends a newer version of a key, querying both existing segments and un-optimized appended records simultaneously would require query-time primary-key deduplication (expensive, similar to ClickHouse `FINAL`) or maintaining a live key→`(segment_id, row_id)` index + `alive_mask` bitmaps on every write.
- `immutabledb`'s core value proposition is extreme analytical query speed (`0.16 ms` `COUNT`, `1 ms` `SUM` on 100M rows) via pure GPU BSI + zero-invalidation predicate bitmap caching.

## Decision

Adopt **Option A — Staged Append-Log Mutations Applied Only on Manual `OPTIMIZE`**:

1. **Orthogonal Staged Mutations:**
   - All `INSERT`, `UPDATE` (new row version for the same key), and `DELETE` (tombstone marker for the key) operations are appended to a staging log / buffer without modifying live segments or maintaining a write-time primary-key lookup index.
2. **Queries Read Published Optimized Segments Only:**
   - Query execution reads **strictly** from the current published `Manifest` of immutable, optimized segments — never scanning the un-optimized staging log.
   - Guarantees **zero** query-time deduplication overhead and ensures 100% of queries execute on optimized GPU BSI + cached predicate bitmaps.
3. **Manual `OPTIMIZE` Reconciliation & Atomic Publish:**
   - Staged modifications are reconciled (applying inserts, superseding updated keys, removing tombstoned rows) and compiled into new immutable BSI segments only when an explicit **`OPTIMIZE`** command is invoked.
   - `OPTIMIZE` runs compilation on background CPU threads and uploads new segments on a dedicated CUDA copy stream so live queries against the current `Manifest` are not blocked.
   - **Cache Pre-Warming Before Swap:** Before atomically publishing the new `Manifest` (via `ArcSwap`), `OPTIMIZE` pre-materializes the top-K hottest predicates from the retiring segments' `BitmapCache` onto the replacement segment(s) to avoid post-swap cache-miss latency spikes.
   - **Tiered Isolation:** Untouched immutable segments remain intact across `OPTIMIZE` runs, preserving their VRAM residency and cached bitmaps.
   - Once in-flight queries referencing the previous `Manifest` complete, retired segments and their cached bitmaps are reclaimed automatically.

## Consequences

- **Positive:**
  - Keeps the query execution engine completely free of MVCC, tombstones, primary-key deduplication, and mixed-buffer merge complexity.
  - Preserves maximum GPU query throughput and sub-millisecond latency at all times.
  - Cleanly fits analytical serving / BI snapshot / materialized-cube workloads where explicit batch publishing is natural.
- **Negative / Trade-offs:**
  - Eventual visibility: staged `INSERT`/`UPDATE`/`DELETE` mutations are not visible to queries until `OPTIMIZE` completes and publishes a new `Manifest`.
  - Requires ~10–15% VRAM headroom during `OPTIMIZE` while old and replacement segments briefly coexist during atomic manifest swap.
- **Future Optionality:**
  - Does not preclude adding optional per-segment `alive_mask` bitmaps (Option B) in a future phase if real-time read-your-writes visibility is ever required.

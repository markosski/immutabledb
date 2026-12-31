# ADR-0011: Durable `--data-dir` Persistence with Atomic Manifests and `pwal` Staging WAL

- **Status:** Accepted
- **Date:** 2026-12-31

## Context

With Phases 1–3 and the multi-table SQL `Catalog` (`CREATE TABLE`, `COPY ... FROM`, `OPTIMIZE`, `SELECT`, `PREPARE`/`EXECUTE`) complete, `immutabledb` still operates purely in memory unless segments are manually saved/loaded via `Segment::save`/`Segment::load`.

To make `immutabledb` a durable, instant-restart analytical database while preserving its immutable-segment execution model (ADR-0009 Option A), we need persistence for two distinct states:
1. **Published state:** Table schemas (`Catalog`), versioned `Manifest`s, and compiled immutable `.seg` files (raw columns + BSIs + zone maps).
2. **Staged un-optimized mutations:** `INSERT`, `UPDATE`, `DELETE`, and `COPY` batches that have been acknowledged to the user but not yet published via manual `OPTIMIZE`.

## Decision

Adopt a **two-layer durable `--data-dir` storage architecture** combining **atomic manifest swaps** for published segments with **`pwal`** (partitioned segmented WAL) for staged mutations:

### 1. Directory Layout
```
<data-dir>/
├── catalog.json                  # Atomic rename: table schemas + WalPartitionId assignments
├── wal/                          # pwal WalLocalFile (one partition per table)
└── tables/
    └── <table_name>/
        ├── manifest.json         # Atomic rename: version, checkpoint_lsn, active segment IDs
        └── segments/
            └── seg_<id>.seg      # Compiled immutable Segment snapshots
```

### 2. Crash-Safe `OPTIMIZE` via Atomic Manifest Swap (No Page-Level WAL)
- New immutable `.seg` files are written completely and flushed to disk **before** `manifest.json` is updated.
- `manifest.json` is updated atomically via `write manifest.json.tmp` → `sync_all()` → `rename`, recording the new `version`, active segment IDs, and `checkpoint_lsn`.
- After the atomic swap succeeds, retired `.seg` files are unlinked and `pwal::purge_segments(partition, BeforeLsn(checkpoint_lsn))` reclaims old WAL segments.
- On crash mid-`OPTIMIZE`, the previous `manifest.json` remains intact and orphan `.seg` files are cleaned up on startup.

### 3. Durable Staging Log via `pwal`
- Every table receives a unique `WalPartitionId` in `catalog.json`.
- Staged DML (`INSERT`, `UPDATE`/`Patch`, `DELETE`) appends a `WalEntry::Mutation` record to `pwal` and syncs (`io_sync`).
- Bulk `COPY` appends chunked `WalEntry::BulkChunk(ColumnarBatch)` records (avoiding per-row WAL overhead on millions of rows).
- On restart (`Catalog::open(data_dir, config)`):
  1. Reload `catalog.json` and each table's `manifest.json` + compiled `.seg` files directly (instant restart — zero BSI recompilation).
  2. Stream `pwal` records strictly after `manifest.checkpoint_lsn` (`stream_from_lsn(..., is_exclusive = true)`) back into `StagingLog`, preserving all acknowledged pre-`OPTIMIZE` writes.

## Consequences

- **Positive:**
  - Instant restarts: compiled BSI segments reload from `.seg` files in milliseconds without re-ingesting CSVs or rebuilding BSIs.
  - Full durability for both published (`OPTIMIZE`) and staged (`INSERT`/`UPDATE`/`DELETE`/`COPY`) writes with zero impact on the live query execution path.
  - Reuses `pwal`'s segmented rotation, per-table partitioning, LSN tracking, and `BeforeLsn` segment purging.
- **Negative / Trade-offs:**
  - Adds `pwal`, `bincode`, and `tokio` (for `pwal`'s async file I/O) as dependencies; bridged synchronously via an embedded `tokio::runtime::Runtime` inside `StagingWal`.

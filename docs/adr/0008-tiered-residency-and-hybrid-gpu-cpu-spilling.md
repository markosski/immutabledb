# ADR-0008: Tiered Residency and Hybrid GPU/CPU Spilling Model

- **Status:** Accepted
- **Date:** 2026-12-31

## Context

Phase 1 and TPC-H SF=10 benchmarks on an NVIDIA RTX 4060 (8 GB VRAM, PCIe Gen4 ×8) demonstrated both the upside of VRAM-resident immutable segments and the reality of PCIe transfer limits:

- **VRAM-resident CUDA (`bsi+cache`):** `0.16 ms` on 100M-row `COUNT`, `1.01 ms` on TPC-H Q6 (60M rows), `4.24 ms` on TPC-H Q1 (60M rows) — saturating 237–278 GB/s VRAM bandwidth.
- **Host→VRAM PCIe transfer:** ~5.2 GB/s (~80–250 ms for 60M-row segment columns), which also explains why streaming GPU engines like DuckDB + Sirius (`85.7 ms` Q6, `179.6 ms` Q1) were slower than in-memory DuckDB CPU (`34.7 ms` Q6, `144.2 ms` Q1) on scan-bound queries.
- **Host-RAM CPU (`immutabledb` CPU backend):** `10.4 ms` on TPC-H Q6 and `15.5 ms` on TPC-H Q1 — already 3.3×–9.3× faster than DuckDB CPU and ~8× faster than paying PCIe transfer overhead for a one-off cold query.

As datasets grow beyond single-GPU VRAM capacity, `immutabledb` must degrade gracefully without forcing every query through a PCIe bottleneck.

## Decision

Adopt a **3-tier storage residency model** paired with **cost-based hybrid GPU/CPU execution**:

### 1. Segment- and Column-Level Tiering
Residency is managed independently per `(segment_id, column_or_index)` rather than all-or-nothing per table:
- **Hot Tier (GPU VRAM):** Hot segments, hot predicate bitmaps (`BitmapCache`), and compact BSIs of frequently queried columns.
- **Warm Tier (Pinned Host RAM):** Older segments and cold/raw columns (e.g., wide raw arrays, strings, archive segments).
- **Cold Tier (NVMe SSD / Object Storage):** Historical immutable segments whose lightweight **min/max zone maps** and partition metadata remain resident in Host RAM for upfront segment pruning.

### 2. Cost-Based Hybrid Execution (VRAM on CUDA + RAM on CPU in Parallel)
When a query spans segments across tiers, the planner dispatches each surviving segment (after zone-map pruning) according to residency and a simple cost model:
- **VRAM-resident segment:** Always execute on **CUDA**.
- **Host-RAM-resident segment:**
  - If `est_cpu_ms < est_pcie_ms + est_gpu_ms` (typical for scan/filter/aggregate queries on consumer PCIe): execute directly on **CPU** in parallel with CUDA's VRAM segments, then merge associative partial aggregates (`COUNT`, `SUM`, `MIN`, `MAX`, `GROUP BY`).
  - Otherwise (compute-heavy queries or high-bandwidth PCIe Gen5 / NVLink-C2C interconnects): stream only the referenced columns/bit-planes to CUDA using pinned host memory and double-buffered CUDA streams.

### 3. Asynchronous Heat-Based Promotion & Eviction
- Track segment/column access frequency (heat) across queries.
- Once a warm Host-RAM segment exceeds a promotion threshold, asynchronously upload it to VRAM in the background (evicting the coldest VRAM segment under an LFU/LRU budget) so subsequent queries execute at full VRAM speed without stalling the triggering query.

### 4. Multi-GPU Scale-Out Compatibility
- Because immutable segments and associative partial aggregations require zero cross-segment coordination during scans, sharding hot segments across multiple GPUs (or nodes) follows the exact same partial-merge execution model.

## Consequences

- **Positive:**
  - Avoids the streaming PCIe cliff when working sets exceed VRAM capacity.
  - Exploits the swappable `ExecutionBackend` design (ADR-0001) so CPU and CUDA cooperate on the exact same physical `Segment` layout.
  - Keeps VRAM dedicated to high-value, compact BSIs and hot predicate bitmaps (~418 MB per 100M rows for BSI-only tables).
- **Negative / Trade-offs:**
  - Requires maintaining a residency directory / VRAM budget manager and associative partial-aggregate merge logic in the Phase 2 query executor.

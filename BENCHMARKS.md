# Phase 1 Benchmarks (100M Rows)

**Hardware:** Linux x86_64 + NVIDIA RTX 4060 (8 GB VRAM, 272 GB/s peak bandwidth), CUDA 13.5  
**Dataset:** 100,000,000 synthetic `customers` rows (`age: u8`, `income: u32`, `state: u8`, `married: bool`, `owns_house: bool`)  
**Verification:** Bit-exact identical results verified across `CpuBackend`, `CudaBackend` (all 5 strategies), and `DuckDB 2.0.1` (in-memory).

## Upfront Build & Load Costs (Excluded from Query Timings)

| Step | Time | Size |
| --- | ---: | ---: |
| Synthetic segment build (`raw + BSI + state_eq`) | 1,616.95 ms | 1,585.5 MB (`raw=596.0`, `bsi=393.4`, `state_eq=596.0`) |
| Save binary segment to disk | 308.87 ms | 1,585.5 MB |
| Upload segment to GPU VRAM (`load_segment`) | 304.59 ms | 1,585.5 MB (~5.2 GB/s PCIe) |
| DuckDB CSV load into in-memory table | 1,531.86 ms | 100M rows |

## Query Latency Comparison (p50 ms, 20 warm iterations)

| Query | DuckDB 2.0.1 (CPU) | CPU Best | CUDA `raw-fused` | CUDA `bsi` (cold) | CUDA `cached-bitmaps` | CUDA `bsi+cache` | Best CUDA vs DuckDB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q1_bool_eq_cnt` (~0.4%) | 14.669 ms | 13.738 ms | 2.632 ms | 0.751 ms | **0.157 ms** | **0.158 ms** | **93.4×** |
| `q2_age_bool_cnt` (~14%) | 16.410 ms | 3.102 ms | 2.641 ms | 0.750 ms | **0.157 ms** | **0.159 ms** | **104.5×** |
| `q3_age_bool_sum` (~14%) | 25.473 ms | 14.311 ms | 3.182 ms | 1.765 ms | 1.917 ms | **1.376 ms** | **18.5×** |
| `q4_inc_50pct_sum` (~50%) | 13.775 ms | 8.778 ms | 3.495 ms | 1.889 ms | 1.789 ms | **1.029 ms** | **13.4×** |
| `q5_sparse_01pct_sum` (~0.1%) | 21.543 ms | 10.704 ms | 4.157 ms | 1.997 ms | 1.243 ms | **0.756 ms** | **28.5×** |
| `q6_between_sum` (~6%) | 24.403 ms | 14.000 ms | 3.137 ms | 2.262 ms | 1.581 ms | **1.374 ms** | **17.8×** |

## Bandwidth Observations

- Dense CUDA bitmap/BSI kernels reached **236–278 GB/s** effective throughput against the RTX 4060's 272 GB/s theoretical peak.
- Sparse `q5_sparse_01pct_sum` reached **412.1 GB/s** effective throughput on `CUDA bsi+cache` by skipping zero `u64` words in the selection mask.
- Even with an empty cache (**cold**), `CUDA bsi` beat `CUDA raw-fused` by **1.4×–3.5×** on every query and beat DuckDB by **7.3×–21.9×**.

---

## Official TPC-H Benchmarks (SF=10, 59,986,052 `lineitem` Rows)

**Hardware:** Linux x86_64 + NVIDIA RTX 4060 (8 GB VRAM), CUDA 13.5  
**Segment memory:** `raw=629.3 MB`, `bsi=357.5 MB`, `total=986.8 MB` (`load_segment=248.14 ms`)  
**Verification:** Exact match to the last decimal place across DuckDB 2.0.1, CPU, and CUDA on Q6 (`1230113636.0101`) and all 4 groups of Q1 (`59,142,609` rows).

| Query | DuckDB 2.0.1 (CPU) | CPU Best | CUDA `raw-fused` | CUDA `bsi` (cold) | CUDA `bsi+cache` (warm) | Best CUDA vs DuckDB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **TPC-H Q6** (~1.9% sel, `SUM(p * d)`) | 34.725 ms | 10.383 ms | 1.266 ms | 2.278 ms | **1.006 ms** | **34.5×** |
| **TPC-H Q1** (~98.6% sel, 4-group `GROUP BY`) | 144.181 ms | 15.509 ms | 5.568 ms | 4.708 ms | **4.244 ms** | **34.0×** |

### Key Takeaways from TPC-H
- **Hybrid `BSI + Predicate Cache + Masked Raw Expression` won BOTH Q6 and Q1 on GPU:**
  - On **Q6** (cross-column `SUM(price * discount)`), `CUDA bsi+cache` hit **~1.0 ms** (**34.5×** faster than DuckDB), proving that caching BSI predicate bitmaps accelerates even multi-column arithmetic queries.
  - On **Q1** (98.6% selectivity, 4-group `GROUP BY` with 8 simultaneous aggregates), eliminating shared-memory atomic contention via per-thread register accumulators dropped CUDA latency from `23.4 ms` → **`4.244 ms`** (**34.0×** faster than DuckDB), and reading the `7.5 MB` cached `l_shipdate` bitmap beat rescanning the `120 MB` raw `u16` `l_shipdate` column (`4.24 ms` vs `5.57 ms`).

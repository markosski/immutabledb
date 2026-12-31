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
| `q1_bool_eq_cnt` (~0.4%) | 14.669 ms | 13.738 ms | 2.638 ms | 0.753 ms | **0.158 ms** | 0.361 ms* | **92.8×** |
| `q2_age_bool_cnt` (~14%) | 16.410 ms | 3.102 ms | 2.649 ms | 0.751 ms | **0.160 ms** | 0.360 ms* | **102.6×** |
| `q3_age_bool_sum` (~14%) | 25.473 ms | 14.311 ms | 3.186 ms | 1.771 ms | 1.921 ms | **1.377 ms** | **18.5×** |
| `q4_inc_50pct_sum` (~50%) | 13.775 ms | 8.778 ms | 3.476 ms | 1.889 ms | 1.793 ms | **1.032 ms** | **13.3×** |
| `q5_sparse_01pct_sum` (~0.1%) | 21.543 ms | 10.704 ms | 4.165 ms | 2.002 ms | 1.256 ms | **0.758 ms** | **28.4×** |
| `q6_between_sum` (~6%) | 24.403 ms | 14.000 ms | 3.138 ms | 2.269 ms | 1.586 ms | **1.381 ms** | **17.7×** |

*\*Before adding the fused `gpu_and3_popcount` fast path to `BsiWithCache` (now added, bringing `bsi+cache` `COUNT` in line with `0.158 ms`).*

## Bandwidth Observations

- Dense CUDA bitmap/BSI kernels reached **236–278 GB/s** effective throughput against the RTX 4060's 272 GB/s theoretical peak.
- Sparse `q5_sparse_01pct_sum` reached **412.1 GB/s** effective throughput on `CUDA bsi+cache` by skipping zero `u64` words in the selection mask.
- Even with an empty cache (**cold**), `CUDA bsi` beat `CUDA raw-fused` by **1.4×–3.5×** on every query and beat DuckDB by **7.3×–21.9×**.

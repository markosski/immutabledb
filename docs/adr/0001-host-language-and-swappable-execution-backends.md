# ADR-0001: Host Language and Swappable Execution Backends

- **Status:** Accepted
- **Date:** 2026-12-31

## Context

`immutabledb` is an experimental GPU-native analytical query engine designed to exploit data immutability for sub-millisecond predicate evaluation and aggregation. Development happens across multiple environments (including macOS locally and a Linux machine with an NVIDIA RTX 4060), and we need both:

1. Direct access to low-level GPU primitives (64-bit bitwise operations, `__popcll`, warp-level ballot/shuffle reductions, coalesced memory reads) to evaluate whether GPU-native immutable layouts beat established CPU engines.
2. A fast, ergonomic local development, testing, and benchmarking loop without requiring a CUDA GPU on every machine.
3. A specialized CPU bitmap/columnar implementation to serve as both a correctness oracle and a fair baseline alongside DuckDB.

## Decision

1. **Host Language:** Use **Rust** for the core storage engine, segment compiler, query planner, and benchmark harness.
2. **Swappable Backend Abstraction:** Define a backend-agnostic `ExecutionBackend` trait (and GPU-agnostic, cache/warp-aligned 1D buffer layouts) so compute backends can be swapped cleanly without changing segment formats or query plans.
3. **Initial Backends:** Focus initially on two backends:
   - **CPU backend** (Rust scalar/SIMD): Always available, used for local macOS development, unit/property testing (correctness oracle), and as the specialized CPU bitmap baseline.
   - **CUDA backend** (via `cudarc` + CUDA C++/PTX kernels, behind a Cargo feature flag such as `cuda`): Primary high-performance GPU target on Linux/NVIDIA hardware.
4. **Future Backends:** Other GPU backends (e.g., Metal or `wgpu`) may be added later behind the same trait if needed, without redesigning the storage format.

## Consequences

- **Positive:**
  - Full compilation and test suite run locally on macOS without CUDA toolkits installed.
  - Every CUDA kernel can be cross-checked against the CPU backend for bit-exact results.
  - CUDA gives unrestricted access to 64-bit bitmap instructions and warp-level intrinsics for maximum bandwidth utilization.
- **Negative / Trade-offs:**
  - Requires keeping the `ExecutionBackend` boundary clean so CUDA-specific optimizations (like stream pipelining, pinned host memory, or fused kernel dispatch) are not overly constrained by the trait.
  - CUDA kernels must be maintained separately from the Rust CPU implementations.

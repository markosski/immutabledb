use crate::expr::{AggKind, ExprShape, NormalizedExpr};
use crate::storage::ColumnType;
use cudarc::driver::{CudaContext, CudaFunction, CudaModule};
use cudarc::nvrtc::compile_ptx;
use std::collections::HashMap;
use std::sync::Arc;

pub struct CompiledJitKernel {
    _module: Arc<CudaModule>,
    pub func: CudaFunction,
}

/// Tier 2 NVRTC JIT kernel cache keyed by normalized [`ExprShape`] (ADR-0010).
/// Keeps compiled `CudaModule`s alive and guarantees 0 ms compile overhead on
/// repeated queries or after `prepare_sql()`.
#[derive(Default)]
pub struct JitKernelCache {
    entries: HashMap<ExprShape, CompiledJitKernel>,
}

impl JitKernelCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn contains(&self, shape: &ExprShape) -> bool {
        self.entries.contains_key(shape)
    }

    /// Returns `(function, did_compile_now)`.
    pub fn get_or_compile(
        &mut self,
        ctx: &Arc<CudaContext>,
        shape: &ExprShape,
    ) -> Result<(&CudaFunction, bool), String> {
        if self.entries.contains_key(shape) {
            return Ok((&self.entries[shape].func, false));
        }

        let src = generate_masked_agg_kernel(shape);
        let ptx = compile_ptx(&src)
            .map_err(|e| format!("Tier 2 NVRTC compilation failed: {e}\n--- CUDA SRC ---\n{src}"))?;
        let module = ctx
            .load_module(ptx)
            .map_err(|e| format!("Tier 2 load_module failed: {e}"))?;
        let func = module
            .load_function("jit_masked_agg")
            .map_err(|e| format!("Tier 2 load_function failed: {e}"))?;

        self.entries.insert(
            shape.clone(),
            CompiledJitKernel {
                _module: module,
                func,
            },
        );
        Ok((&self.entries[shape].func, true))
    }
}

fn emit_expr_cuda(expr: &NormalizedExpr, col_types: &[ColumnType]) -> String {
    match expr {
        NormalizedExpr::Col(idx) => match col_types[*idx] {
            ColumnType::Bool => format!("((int64_t)((c{idx}[r >> 6] >> (r & 63)) & 1ULL))"),
            ColumnType::U8 | ColumnType::U16 | ColumnType::U32 => format!("((int64_t)c{idx}[r])"),
        },
        NormalizedExpr::Const(idx) => format!("k{idx}"),
        NormalizedExpr::Binary { left, op, right } => {
            let l = emit_expr_cuda(left, col_types);
            let r = emit_expr_cuda(right, col_types);
            match op {
                crate::expr::ArithOp::Div => {
                    format!("(({r}) == 0LL ? 0LL : ({l}) / ({r}))")
                }
                _ => format!("(({l}) {} ({r}))", op.cuda_symbol()),
            }
        }
    }
}

/// Generate a standalone NVRTC-compatible masked CUDA aggregation kernel
/// (no system `#include` headers) for any normalized [`ExprShape`].
pub fn generate_masked_agg_kernel(shape: &ExprShape) -> String {
    let mut params = String::new();
    params.push_str("    const uint64_t* __restrict__ mask,\n");
    params.push_str("    size_t num_words,\n");
    for (i, ct) in shape.col_types.iter().enumerate() {
        let ctype = match ct {
            ColumnType::Bool => "const uint64_t*",
            ColumnType::U8 => "const uint8_t*",
            ColumnType::U16 => "const uint16_t*",
            ColumnType::U32 => "const uint32_t*",
        };
        params.push_str(&format!("    {ctype} __restrict__ c{i},\n"));
    }
    for i in 0..shape.num_consts {
        params.push_str(&format!("    int64_t k{i},\n"));
    }
    params.push_str("    int64_t* __restrict__ out_acc,\n");
    params.push_str("    uint64_t* __restrict__ out_cnt\n");

    let expr_code = emit_expr_cuda(&shape.body, &shape.col_types);

    let (init_acc, update_acc, reduce_op, atomic_merge) = match shape.agg_kind {
        AggKind::Sum | AggKind::Avg | AggKind::Count => (
            "int64_t local_acc = 0LL;",
            "local_acc += val; local_cnt += 1ULL;",
            "s_acc[threadIdx.x] += s_acc[threadIdx.x + s];",
            "atomicAdd((unsigned long long*)out_acc, (unsigned long long)s_acc[0]);",
        ),
        AggKind::Min => (
            "int64_t local_acc = 9223372036854775807LL;",
            "if (val < local_acc) local_acc = val; local_cnt += 1ULL;",
            "if (s_acc[threadIdx.x + s] < s_acc[threadIdx.x]) s_acc[threadIdx.x] = s_acc[threadIdx.x + s];",
            "atomic_min_i64(out_acc, s_acc[0]);",
        ),
        AggKind::Max => (
            "int64_t local_acc = (-9223372036854775807LL - 1LL);",
            "if (val > local_acc) local_acc = val; local_cnt += 1ULL;",
            "if (s_acc[threadIdx.x + s] > s_acc[threadIdx.x]) s_acc[threadIdx.x] = s_acc[threadIdx.x + s];",
            "atomic_max_i64(out_acc, s_acc[0]);",
        ),
    };

    format!(
        r#"typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef long long int64_t;

__device__ __forceinline__ void atomic_min_i64(int64_t* addr, int64_t val) {{
    unsigned long long* uaddr = (unsigned long long*)addr;
    unsigned long long old = *uaddr, assumed;
    do {{
        assumed = old;
        if ((int64_t)assumed <= val) break;
        old = atomicCAS(uaddr, assumed, (unsigned long long)val);
    }} while (assumed != old);
}}

__device__ __forceinline__ void atomic_max_i64(int64_t* addr, int64_t val) {{
    unsigned long long* uaddr = (unsigned long long*)addr;
    unsigned long long old = *uaddr, assumed;
    do {{
        assumed = old;
        if ((int64_t)assumed >= val) break;
        old = atomicCAS(uaddr, assumed, (unsigned long long)val);
    }} while (assumed != old);
}}

extern "C" __global__ void jit_masked_agg(
{params}) {{
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)blockDim.x * gridDim.x;
    {init_acc}
    uint64_t local_cnt = 0ULL;

    for (size_t w = tid; w < num_words; w += stride) {{
        uint64_t m = mask[w];
        if (m == 0ULL) continue;
        size_t base = w << 6;
        while (m != 0ULL) {{
            int bit = __ffsll((long long)m) - 1;
            size_t r = base + (size_t)bit;
            int64_t val = {expr_code};
            {update_acc}
            m &= m - 1ULL;
        }}
    }}

    __shared__ int64_t s_acc[256];
    __shared__ uint64_t s_cnt[256];
    s_acc[threadIdx.x] = local_acc;
    s_cnt[threadIdx.x] = local_cnt;
    __syncthreads();

    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {{
        if (threadIdx.x < s) {{
            {reduce_op}
            s_cnt[threadIdx.x] += s_cnt[threadIdx.x + s];
        }}
        __syncthreads();
    }}

    if (threadIdx.x == 0 && s_cnt[0] > 0ULL) {{
        {atomic_merge}
        atomicAdd((unsigned long long*)out_cnt, (unsigned long long)s_cnt[0]);
    }}
}}
"#
    )
}

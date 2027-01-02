use crate::expr::{AggKind, ExprShape, NormalizedExpr};
use crate::storage::ColumnType;
use cudarc::driver::{CudaContext, CudaFunction, CudaModule};
use cudarc::nvrtc::compile_ptx;
use std::collections::HashMap;
use std::sync::Arc;

/// Maximum number of `Filter::And` bitmaps fused directly into a single NVRTC kernel.
pub const MAX_FUSED_MASKS: usize = 8;

/// Maximum `num_slots * (1 + num_unique_aggs)` eligible for register-private
/// per-thread accumulation (zero shared-memory atomics in the hot scan loop).
pub const REGISTER_GROUP_MAX_WORDS: usize = 48;

/// Maximum `num_slots` eligible for register-private scalar `switch(g)` codegen.
pub const REGISTER_GROUP_MAX_SLOTS: usize = 16;

/// Maximum `num_slots * (1 + num_unique_aggs)` eligible for shared-memory
/// perfect-hash GPU `GROUP BY` (4096 × 8 B = 32 KiB static shared memory).
pub const SHARED_GROUP_MAX_WORDS: usize = 4_096;

pub struct CompiledJitKernel {
    _module: Arc<CudaModule>,
    pub func: CudaFunction,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct MaskedAggJitKey {
    shape: ExprShape,
    num_masks: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GroupedAggOpKind {
    Sum,
    Min,
    Max,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GroupedAggExprShape {
    pub kind: GroupedAggOpKind,
    pub body: NormalizedExpr,
}

/// Schema- and domain-parameterized shape for a general-purpose NVRTC
/// perfect-hash `GROUP BY` kernel (handles 1..=N integer/bool key columns,
/// arbitrary deduplicated aggregate expressions, and 0..=8 fused AND masks).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GroupedJitShape {
    pub key_col_types: Vec<ColumnType>,
    pub val_col_types: Vec<ColumnType>,
    pub num_consts: usize,
    pub aggs: Vec<GroupedAggExprShape>,
    pub num_masks: usize,
    pub num_slots: usize,
}

impl GroupedJitShape {
    /// Total 64-bit accumulator words per block (`num_slots * (1 + aggs.len())`).
    pub fn total_acc_words(&self) -> usize {
        self.num_slots.saturating_mul(1 + self.aggs.len())
    }

    /// Returns `true` when this shape uses thread-private register accumulators
    /// with a compile-time `switch (g)` (zero shared-memory atomics in the scan).
    pub fn uses_register_mode(&self) -> bool {
        self.num_slots <= REGISTER_GROUP_MAX_SLOTS
            && self.total_acc_words() <= REGISTER_GROUP_MAX_WORDS
    }
}

/// Tier 2 NVRTC JIT kernel cache keyed by normalized expression & group shapes (ADR-0010).
/// Keeps compiled `CudaModule`s alive and guarantees 0 ms compile overhead on
/// repeated queries or after `prepare_sql()`.
#[derive(Default)]
pub struct JitKernelCache {
    masked_entries: HashMap<MaskedAggJitKey, CompiledJitKernel>,
    grouped_entries: HashMap<GroupedJitShape, CompiledJitKernel>,
}

impl JitKernelCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.masked_entries.len() + self.grouped_entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.masked_entries.is_empty() && self.grouped_entries.is_empty()
    }

    pub fn contains(&self, shape: &ExprShape, num_masks: usize) -> bool {
        self.masked_entries.contains_key(&MaskedAggJitKey {
            shape: shape.clone(),
            num_masks,
        })
    }

    /// Returns `(function, did_compile_now)` for an ungrouped masked expression aggregate.
    pub fn get_or_compile(
        &mut self,
        ctx: &Arc<CudaContext>,
        shape: &ExprShape,
        num_masks: usize,
    ) -> Result<(&CudaFunction, bool), String> {
        let key = MaskedAggJitKey {
            shape: shape.clone(),
            num_masks,
        };
        if self.masked_entries.contains_key(&key) {
            return Ok((&self.masked_entries[&key].func, false));
        }

        let src = generate_masked_agg_kernel(shape, num_masks);
        let ptx = compile_ptx(&src)
            .map_err(|e| format!("Tier 2 NVRTC compilation failed: {e}\n--- CUDA SRC ---\n{src}"))?;
        let module = ctx
            .load_module(ptx)
            .map_err(|e| format!("Tier 2 load_module failed: {e}"))?;
        let func = module
            .load_function("jit_masked_agg")
            .map_err(|e| format!("Tier 2 load_function failed: {e}"))?;

        self.masked_entries.insert(
            key.clone(),
            CompiledJitKernel {
                _module: module,
                func,
            },
        );
        Ok((&self.masked_entries[&key].func, true))
    }

    /// Returns `(function, did_compile_now)` for a general perfect-hash grouped aggregate.
    pub fn get_or_compile_grouped(
        &mut self,
        ctx: &Arc<CudaContext>,
        shape: &GroupedJitShape,
    ) -> Result<(&CudaFunction, bool), String> {
        if self.grouped_entries.contains_key(shape) {
            return Ok((&self.grouped_entries[shape].func, false));
        }

        let src = generate_grouped_agg_kernel(shape);
        let ptx = compile_ptx(&src).map_err(|e| {
            format!("Tier 2 grouped NVRTC compilation failed: {e}\n--- CUDA SRC ---\n{src}")
        })?;
        let module = ctx
            .load_module(ptx)
            .map_err(|e| format!("Tier 2 grouped load_module failed: {e}"))?;
        let func = module
            .load_function("jit_grouped_agg")
            .map_err(|e| format!("Tier 2 grouped load_function failed: {e}"))?;

        self.grouped_entries.insert(
            shape.clone(),
            CompiledJitKernel {
                _module: module,
                func,
            },
        );
        Ok((&self.grouped_entries[shape].func, true))
    }
}

fn col_ptr_type(ct: ColumnType) -> &'static str {
    match ct {
        ColumnType::Bool => "const uint64_t*",
        ColumnType::U8 => "const uint8_t*",
        ColumnType::U16 => "const uint16_t*",
        ColumnType::U32 => "const uint32_t*",
        ColumnType::U64 => "const uint64_t*",
        ColumnType::I8 => "const int8_t*",
        ColumnType::I16 => "const int16_t*",
        ColumnType::I32 | ColumnType::Date => "const int32_t*",
        ColumnType::I64 | ColumnType::Timestamp => "const int64_t*",
    }
}

fn emit_key_read_cuda(idx: usize, ct: ColumnType) -> String {
    match ct {
        ColumnType::Bool => format!("((uint64_t)((gk{idx}[r >> 6] >> (r & 63)) & 1ULL))"),
        ColumnType::U8 | ColumnType::U16 | ColumnType::U32 | ColumnType::U64 => {
            format!("((uint64_t)gk{idx}[r])")
        }
        ColumnType::I8
        | ColumnType::I16
        | ColumnType::I32
        | ColumnType::I64
        | ColumnType::Date
        | ColumnType::Timestamp => format!("((uint64_t)(int64_t)gk{idx}[r])"),
    }
}

fn emit_expr_cuda(expr: &NormalizedExpr, col_types: &[ColumnType]) -> String {
    match expr {
        NormalizedExpr::Col(idx) => match col_types[*idx] {
            ColumnType::Bool => format!("((int64_t)((c{idx}[r >> 6] >> (r & 63)) & 1ULL))"),
            ColumnType::U8
            | ColumnType::U16
            | ColumnType::U32
            | ColumnType::U64
            | ColumnType::I8
            | ColumnType::I16
            | ColumnType::I32
            | ColumnType::I64
            | ColumnType::Date
            | ColumnType::Timestamp => format!("((int64_t)c{idx}[r])"),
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

const CUDA_PREAMBLE: &str = r#"typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef signed char int8_t;
typedef short int16_t;
typedef int int32_t;
typedef long long int64_t;

__device__ __forceinline__ void atomic_min_i64(int64_t* addr, int64_t val) {
    unsigned long long* uaddr = (unsigned long long*)addr;
    unsigned long long old = *uaddr, assumed;
    do {
        assumed = old;
        if ((int64_t)assumed <= val) break;
        old = atomicCAS(uaddr, assumed, (unsigned long long)val);
    } while (assumed != old);
}

__device__ __forceinline__ void atomic_max_i64(int64_t* addr, int64_t val) {
    unsigned long long* uaddr = (unsigned long long*)addr;
    unsigned long long old = *uaddr, assumed;
    do {
        assumed = old;
        if ((int64_t)assumed >= val) break;
        old = atomicCAS(uaddr, assumed, (unsigned long long)val);
    } while (assumed != old);
}

__device__ __forceinline__ uint64_t warp_reduce_sum_u64(uint64_t v) {
    v += __shfl_down_sync(0xffffffffU, v, 16);
    v += __shfl_down_sync(0xffffffffU, v, 8);
    v += __shfl_down_sync(0xffffffffU, v, 4);
    v += __shfl_down_sync(0xffffffffU, v, 2);
    v += __shfl_down_sync(0xffffffffU, v, 1);
    return v;
}

__device__ __forceinline__ int64_t warp_reduce_sum_i64(int64_t v) {
    v += __shfl_down_sync(0xffffffffU, v, 16);
    v += __shfl_down_sync(0xffffffffU, v, 8);
    v += __shfl_down_sync(0xffffffffU, v, 4);
    v += __shfl_down_sync(0xffffffffU, v, 2);
    v += __shfl_down_sync(0xffffffffU, v, 1);
    return v;
}

__device__ __forceinline__ int64_t warp_reduce_min_i64(int64_t v) {
    int64_t o;
    o = __shfl_down_sync(0xffffffffU, v, 16); if (o < v) v = o;
    o = __shfl_down_sync(0xffffffffU, v, 8);  if (o < v) v = o;
    o = __shfl_down_sync(0xffffffffU, v, 4);  if (o < v) v = o;
    o = __shfl_down_sync(0xffffffffU, v, 2);  if (o < v) v = o;
    o = __shfl_down_sync(0xffffffffU, v, 1);  if (o < v) v = o;
    return v;
}

__device__ __forceinline__ int64_t warp_reduce_max_i64(int64_t v) {
    int64_t o;
    o = __shfl_down_sync(0xffffffffU, v, 16); if (o > v) v = o;
    o = __shfl_down_sync(0xffffffffU, v, 8);  if (o > v) v = o;
    o = __shfl_down_sync(0xffffffffU, v, 4);  if (o > v) v = o;
    o = __shfl_down_sync(0xffffffffU, v, 2);  if (o > v) v = o;
    o = __shfl_down_sync(0xffffffffU, v, 1);  if (o > v) v = o;
    return v;
}
"#;

/// Generate a standalone NVRTC-compatible masked CUDA aggregation kernel
/// (no system `#include` headers) for any normalized [`ExprShape`] with
/// `num_masks == 0` (unfiltered) or `1..=8` fused AND bitmaps.
///
/// Output layout: `out_buf[0] = acc`, `out_buf[1] = cnt` (single 16-byte DtoH).
pub fn generate_masked_agg_kernel(shape: &ExprShape, num_masks: usize) -> String {
    let mut params = String::new();
    if num_masks == 0 {
        params.push_str("    size_t num_rows,\n");
    } else {
        for i in 0..num_masks {
            params.push_str(&format!("    const uint64_t* __restrict__ mask{i},\n"));
        }
        params.push_str("    size_t num_words,\n");
    }
    for (i, &ct) in shape.col_types.iter().enumerate() {
        params.push_str(&format!("    {} __restrict__ c{i},\n", col_ptr_type(ct)));
    }
    for i in 0..shape.num_consts {
        params.push_str(&format!("    int64_t k{i},\n"));
    }
    params.push_str("    int64_t* __restrict__ out_buf\n");

    let expr_code = emit_expr_cuda(&shape.body, &shape.col_types);

    let (init_acc, update_acc, reduce_op, atomic_merge) = match shape.agg_kind {
        AggKind::Sum | AggKind::Avg | AggKind::Count => (
            "int64_t local_acc = 0LL;",
            "local_acc += val; local_cnt += 1ULL;",
            "s_acc[threadIdx.x] += s_acc[threadIdx.x + s];",
            "atomicAdd((unsigned long long*)&out_buf[0], (unsigned long long)s_acc[0]);",
        ),
        AggKind::Min => (
            "int64_t local_acc = 9223372036854775807LL;",
            "if (val < local_acc) local_acc = val; local_cnt += 1ULL;",
            "if (s_acc[threadIdx.x + s] < s_acc[threadIdx.x]) s_acc[threadIdx.x] = s_acc[threadIdx.x + s];",
            "atomic_min_i64(&out_buf[0], s_acc[0]);",
        ),
        AggKind::Max => (
            "int64_t local_acc = (-9223372036854775807LL - 1LL);",
            "if (val > local_acc) local_acc = val; local_cnt += 1ULL;",
            "if (s_acc[threadIdx.x + s] > s_acc[threadIdx.x]) s_acc[threadIdx.x] = s_acc[threadIdx.x + s];",
            "atomic_max_i64(&out_buf[0], s_acc[0]);",
        ),
    };

    let scan_loop = if num_masks == 0 {
        format!(
            r#"    for (size_t r = tid; r < num_rows; r += stride) {{
        int64_t val = {expr_code};
        {update_acc}
    }}"#
        )
    } else {
        let mask_expr = (0..num_masks)
            .map(|i| format!("mask{i}[w]"))
            .collect::<Vec<_>>()
            .join(" & ");
        format!(
            r#"    for (size_t w = tid; w < num_words; w += stride) {{
        uint64_t m = {mask_expr};
        if (m == 0ULL) continue;
        size_t base = w << 6;
        while (m != 0ULL) {{
            int bit = __ffsll((long long)m) - 1;
            size_t r = base + (size_t)bit;
            int64_t val = {expr_code};
            {update_acc}
            m &= m - 1ULL;
        }}
    }}"#
        )
    };

    format!(
        r#"{CUDA_PREAMBLE}
extern "C" __global__ void jit_masked_agg(
{params}) {{
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)blockDim.x * gridDim.x;
    {init_acc}
    uint64_t local_cnt = 0ULL;

{scan_loop}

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
        atomicAdd((unsigned long long*)&out_buf[1], (unsigned long long)s_cnt[0]);
    }}
}}
"#
    )
}

fn agg_init_literal(kind: GroupedAggOpKind) -> &'static str {
    match kind {
        GroupedAggOpKind::Sum => "0LL",
        GroupedAggOpKind::Min => "9223372036854775807LL",
        GroupedAggOpKind::Max => "(-9223372036854775807LL - 1LL)",
    }
}

/// Generate a standalone NVRTC-compatible general perfect-hash `GROUP BY` kernel
/// supporting 1..=N integer/bool key columns, arbitrary deduplicated aggregate
/// expressions, and 0..=8 fused AND masks.
///
/// Global output layout (SoA, length = `num_slots * (1 + aggs.len())`):
/// - `out_buf[0 * num_slots + g]` = group row count (`u64` bits in `i64`)
/// - `out_buf[(1 + a) * num_slots + g]` = accumulator for `aggs[a]`
pub fn generate_grouped_agg_kernel(shape: &GroupedJitShape) -> String {
    let g_count = shape.num_slots;
    let mut params = String::new();
    for i in 0..shape.num_masks {
        params.push_str(&format!("    const uint64_t* __restrict__ mask{i},\n"));
    }
    params.push_str("    size_t num_rows,\n");
    for (i, &ct) in shape.key_col_types.iter().enumerate() {
        params.push_str(&format!("    {} __restrict__ gk{i},\n", col_ptr_type(ct)));
    }
    for i in 0..shape.key_col_types.len() {
        params.push_str(&format!("    uint64_t kmin{i},\n"));
        params.push_str(&format!("    uint64_t kstride{i},\n"));
    }
    for (i, &ct) in shape.val_col_types.iter().enumerate() {
        params.push_str(&format!("    {} __restrict__ c{i},\n", col_ptr_type(ct)));
    }
    for i in 0..shape.num_consts {
        params.push_str(&format!("    int64_t k{i},\n"));
    }
    params.push_str("    int64_t* __restrict__ out_buf\n");

    // Slot computation for row `r`: ((key0 - kmin0) * kstride0 + ...)
    let slot_terms: Vec<String> = shape
        .key_col_types
        .iter()
        .enumerate()
        .map(|(i, &ct)| {
            let rd = emit_key_read_cuda(i, ct);
            format!("(({rd} - kmin{i}) * kstride{i})")
        })
        .collect();
    let slot_expr = if slot_terms.is_empty() {
        "0ULL".to_string()
    } else {
        slot_terms.join(" + ")
    };

    // Evaluate all unique aggregate expressions for row `r`.
    let mut eval_vals = String::new();
    for (a, agg) in shape.aggs.iter().enumerate() {
        let code = emit_expr_cuda(&agg.body, &shape.val_col_types);
        eval_vals.push_str(&format!("            int64_t v{a} = {code};\n"));
    }

    let mask_guard_open = if shape.num_masks == 0 {
        String::new()
    } else {
        let mask_expr = (0..shape.num_masks)
            .map(|i| format!("mask{i}[w]"))
            .collect::<Vec<_>>()
            .join(" & ");
        format!(
            "        size_t w = r >> 6;\n        uint64_t m = {mask_expr};\n        if ((m >> (r & 63)) & 1ULL) {{\n"
        )
    };
    let mask_guard_close = if shape.num_masks == 0 {
        String::new()
    } else {
        "        }\n".to_string()
    };

    if shape.uses_register_mode() {
        // Mode A: scalar thread-private register accumulators + compile-time switch(g).
        // Zero shared-memory atomic contention during the scan loop.
        let mut decl_regs = String::new();
        for g in 0..g_count {
            decl_regs.push_str(&format!("    uint64_t c_{g} = 0ULL;\n"));
            for (a, agg) in shape.aggs.iter().enumerate() {
                decl_regs.push_str(&format!(
                    "    int64_t a{a}_{g} = {};\n",
                    agg_init_literal(agg.kind)
                ));
            }
        }

        let mut switch_cases = String::new();
        for g in 0..g_count {
            switch_cases.push_str(&format!("                case {g}: c_{g} += 1ULL; "));
            for (a, agg) in shape.aggs.iter().enumerate() {
                match agg.kind {
                    GroupedAggOpKind::Sum => {
                        switch_cases.push_str(&format!("a{a}_{g} += v{a}; "));
                    }
                    GroupedAggOpKind::Min => {
                        switch_cases.push_str(&format!("if (v{a} < a{a}_{g}) a{a}_{g} = v{a}; "));
                    }
                    GroupedAggOpKind::Max => {
                        switch_cases.push_str(&format!("if (v{a} > a{a}_{g}) a{a}_{g} = v{a}; "));
                    }
                }
            }
            switch_cases.push_str("break;\n");
        }

        let mut smem_decl = format!("    __shared__ uint64_t s_cnt[{g_count}];\n");
        let mut smem_init = "        s_cnt[g] = 0ULL;\n".to_string();
        let mut smem_merge = String::new();
        let mut global_flush =
            "            atomicAdd((unsigned long long*)&out_buf[g], (unsigned long long)s_cnt[g]);\n"
                .to_string();
        for (a, agg) in shape.aggs.iter().enumerate() {
            smem_decl.push_str(&format!("    __shared__ int64_t s_a{a}[{g_count}];\n"));
            smem_init.push_str(&format!(
                "        s_a{a}[g] = {};\n",
                agg_init_literal(agg.kind)
            ));
            let offset = (1 + a) * g_count;
            match agg.kind {
                GroupedAggOpKind::Sum => {
                    global_flush.push_str(&format!(
                        "            atomicAdd((unsigned long long*)&out_buf[{offset} + g], (unsigned long long)s_a{a}[g]);\n"
                    ));
                }
                GroupedAggOpKind::Min => {
                    global_flush.push_str(&format!(
                        "            atomic_min_i64(&out_buf[{offset} + g], s_a{a}[g]);\n"
                    ));
                }
                GroupedAggOpKind::Max => {
                    global_flush.push_str(&format!(
                        "            atomic_max_i64(&out_buf[{offset} + g], s_a{a}[g]);\n"
                    ));
                }
            }
        }
        for g in 0..g_count {
            smem_merge.push_str(&format!(
                "    {{\n        uint64_t _wc = warp_reduce_sum_u64(c_{g});\n"
            ));
            for (a, agg) in shape.aggs.iter().enumerate() {
                let reduce_fn = match agg.kind {
                    GroupedAggOpKind::Sum => "warp_reduce_sum_i64",
                    GroupedAggOpKind::Min => "warp_reduce_min_i64",
                    GroupedAggOpKind::Max => "warp_reduce_max_i64",
                };
                smem_merge.push_str(&format!(
                    "        int64_t _wa{a} = {reduce_fn}(a{a}_{g});\n"
                ));
            }
            smem_merge.push_str(&format!(
                "        if ((threadIdx.x & 31) == 0 && _wc > 0ULL) {{\n            atomicAdd((unsigned long long*)&s_cnt[{g}], (unsigned long long)_wc);\n"
            ));
            for (a, agg) in shape.aggs.iter().enumerate() {
                match agg.kind {
                    GroupedAggOpKind::Sum => {
                        smem_merge.push_str(&format!(
                            "            atomicAdd((unsigned long long*)&s_a{a}[{g}], (unsigned long long)_wa{a});\n"
                        ));
                    }
                    GroupedAggOpKind::Min => {
                        smem_merge.push_str(&format!(
                            "            atomic_min_i64(&s_a{a}[{g}], _wa{a});\n"
                        ));
                    }
                    GroupedAggOpKind::Max => {
                        smem_merge.push_str(&format!(
                            "            atomic_max_i64(&s_a{a}[{g}], _wa{a});\n"
                        ));
                    }
                }
            }
            smem_merge.push_str("        }\n    }\n");
        }

        format!(
            r#"{CUDA_PREAMBLE}
extern "C" __global__ void jit_grouped_agg(
{params}) {{
{decl_regs}
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)blockDim.x * gridDim.x;
    for (size_t r = tid; r < num_rows; r += stride) {{
{mask_guard_open}            int g = (int)({slot_expr});
{eval_vals}            switch (g) {{
{switch_cases}            }}
{mask_guard_close}    }}

{smem_decl}
    for (int g = (int)threadIdx.x; g < {g_count}; g += (int)blockDim.x) {{
{smem_init}    }}
    __syncthreads();

{smem_merge}    __syncthreads();

    for (int g = (int)threadIdx.x; g < {g_count}; g += (int)blockDim.x) {{
        if (s_cnt[g] > 0ULL) {{
{global_flush}        }}
    }}
}}
"#
        )
    } else {
        // Mode B: shared-memory atomic accumulation (supports up to 4096 accumulator words).
        let mut smem_decl = format!("    __shared__ uint64_t s_cnt[{g_count}];\n");
        let mut smem_init = "        s_cnt[g] = 0ULL;\n".to_string();
        let mut smem_acc = "            atomicAdd((unsigned long long*)&s_cnt[g], 1ULL);\n".to_string();
        let mut global_flush =
            "            atomicAdd((unsigned long long*)&out_buf[g], (unsigned long long)s_cnt[g]);\n"
                .to_string();

        for (a, agg) in shape.aggs.iter().enumerate() {
            smem_decl.push_str(&format!("    __shared__ int64_t s_a{a}[{g_count}];\n"));
            smem_init.push_str(&format!(
                "        s_a{a}[g] = {};\n",
                agg_init_literal(agg.kind)
            ));
            let offset = (1 + a) * g_count;
            match agg.kind {
                GroupedAggOpKind::Sum => {
                    smem_acc.push_str(&format!(
                        "            atomicAdd((unsigned long long*)&s_a{a}[g], (unsigned long long)v{a});\n"
                    ));
                    global_flush.push_str(&format!(
                        "            atomicAdd((unsigned long long*)&out_buf[{offset} + g], (unsigned long long)s_a{a}[g]);\n"
                    ));
                }
                GroupedAggOpKind::Min => {
                    smem_acc.push_str(&format!("            atomic_min_i64(&s_a{a}[g], v{a});\n"));
                    global_flush.push_str(&format!(
                        "            atomic_min_i64(&out_buf[{offset} + g], s_a{a}[g]);\n"
                    ));
                }
                GroupedAggOpKind::Max => {
                    smem_acc.push_str(&format!("            atomic_max_i64(&s_a{a}[g], v{a});\n"));
                    global_flush.push_str(&format!(
                        "            atomic_max_i64(&out_buf[{offset} + g], s_a{a}[g]);\n"
                    ));
                }
            }
        }

        format!(
            r#"{CUDA_PREAMBLE}
extern "C" __global__ void jit_grouped_agg(
{params}) {{
{smem_decl}
    for (int g = (int)threadIdx.x; g < {g_count}; g += (int)blockDim.x) {{
{smem_init}    }}
    __syncthreads();

    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)blockDim.x * gridDim.x;
    for (size_t r = tid; r < num_rows; r += stride) {{
{mask_guard_open}            int g = (int)({slot_expr});
{eval_vals}{smem_acc}{mask_guard_close}    }}
    __syncthreads();

    for (int g = (int)threadIdx.x; g < {g_count}; g += (int)blockDim.x) {{
        if (s_cnt[g] > 0ULL) {{
{global_flush}        }}
    }}
}}
"#
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::ArithOp;

    #[test]
    fn generates_fused_multi_mask_and_unfiltered_masked_agg_kernels() {
        let shape = ExprShape {
            col_types: vec![ColumnType::U32, ColumnType::U8],
            num_consts: 0,
            agg_kind: AggKind::Sum,
            body: NormalizedExpr::Binary {
                left: Box::new(NormalizedExpr::Col(0)),
                op: ArithOp::Mul,
                right: Box::new(NormalizedExpr::Col(1)),
            },
        };

        let src4 = generate_masked_agg_kernel(&shape, 4);
        assert!(src4.contains("mask0[w] & mask1[w] & mask2[w] & mask3[w]"));
        assert!(src4.contains("int64_t* __restrict__ out_buf"));
        assert!(!src4.contains("out_cnt"));

        let src0 = generate_masked_agg_kernel(&shape, 0);
        assert!(src0.contains("for (size_t r = tid; r < num_rows; r += stride)"));
        assert!(!src0.contains("mask0"));
    }

    #[test]
    fn generates_register_and_shared_mode_grouped_kernels() {
        let reg_shape = GroupedJitShape {
            key_col_types: vec![ColumnType::U8, ColumnType::U8],
            val_col_types: vec![ColumnType::U8, ColumnType::U32],
            num_consts: 0,
            aggs: vec![
                GroupedAggExprShape {
                    kind: GroupedAggOpKind::Sum,
                    body: NormalizedExpr::Col(0),
                },
                GroupedAggExprShape {
                    kind: GroupedAggOpKind::Max,
                    body: NormalizedExpr::Col(1),
                },
            ],
            num_masks: 2,
            num_slots: 6,
        };
        assert!(reg_shape.uses_register_mode());
        let reg_src = generate_grouped_agg_kernel(&reg_shape);
        assert!(reg_src.contains("switch (g)"));
        assert!(reg_src.contains("warp_reduce_sum_u64"));
        assert!(reg_src.contains("warp_reduce_max_i64"));
        assert!(reg_src.contains("mask0[w] & mask1[w]"));
        assert!(reg_src.contains("kmin0"));
        assert!(reg_src.contains("kstride1"));

        let smem_shape = GroupedJitShape {
            key_col_types: vec![ColumnType::U16],
            val_col_types: vec![ColumnType::U32],
            num_consts: 0,
            aggs: vec![GroupedAggExprShape {
                kind: GroupedAggOpKind::Sum,
                body: NormalizedExpr::Col(0),
            }],
            num_masks: 0,
            num_slots: 500,
        };
        assert!(!smem_shape.uses_register_mode());
        let smem_src = generate_grouped_agg_kernel(&smem_shape);
        assert!(!smem_src.contains("switch (g)"));
        assert!(smem_src.contains("__shared__ uint64_t s_cnt[500]"));
        assert!(smem_src.contains("__shared__ int64_t s_a0[500]"));
    }
}

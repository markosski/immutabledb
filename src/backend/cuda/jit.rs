use crate::expr::{AggKind, ExprShape, NormalizedCaseCond, NormalizedExpr, TemporalUnit};
use crate::query::CompareOp;
use crate::storage::{ColumnType, char_storage_width};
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

/// Maximum VRAM scratch budget (bytes) for a GPU global-memory hash GROUP BY table.
/// Keeps hash aggregation safe on 8 GB GPUs (e.g. RTX 4060); larger tables fall back to CPU.
pub const GPU_HASH_GROUP_MAX_BYTES: usize = 256 * 1024 * 1024;

/// Sentinel key used by single-key (`K == 1`) lock-free GPU hash GROUP BY.
/// Rows whose actual key equals `GPU_HASH_EMPTY_KEY` accumulate into slot `cap`.
pub const GPU_HASH_EMPTY_KEY: i64 = i64::MAX;

/// Schema- and domain-parameterized shape for a general-purpose NVRTC
/// perfect-hash `GROUP BY` kernel (handles 1..=N key expressions,
/// arbitrary deduplicated aggregate expressions, and 0..=8 fused AND masks).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GroupedJitShape {
    pub col_types: Vec<ColumnType>,
    pub num_consts: usize,
    pub key_exprs: Vec<NormalizedExpr>,
    pub aggs: Vec<GroupedAggExprShape>,
    pub num_masks: usize,
    pub num_slots: usize,
}

/// Schema-parameterized shape for a GPU global-memory open-addressing hash `GROUP BY` kernel
/// (handles high-cardinality 1..=N key expressions, arbitrary aggregate expressions, and 0..=8 masks).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HashGroupedJitShape {
    pub col_types: Vec<ColumnType>,
    pub num_consts: usize,
    pub key_exprs: Vec<NormalizedExpr>,
    pub aggs: Vec<GroupedAggExprShape>,
    pub num_masks: usize,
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
    hash_grouped_entries: HashMap<HashGroupedJitShape, CompiledJitKernel>,
}

impl JitKernelCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.masked_entries.len() + self.grouped_entries.len() + self.hash_grouped_entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.masked_entries.is_empty()
            && self.grouped_entries.is_empty()
            && self.hash_grouped_entries.is_empty()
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

    /// Returns `(function, did_compile_now)` for a high-cardinality GPU global-memory hash `GROUP BY`.
    pub fn get_or_compile_hash_grouped(
        &mut self,
        ctx: &Arc<CudaContext>,
        shape: &HashGroupedJitShape,
    ) -> Result<(&CudaFunction, bool), String> {
        if self.hash_grouped_entries.contains_key(shape) {
            return Ok((&self.hash_grouped_entries[shape].func, false));
        }

        let src = generate_hash_grouped_agg_kernel(shape);
        let ptx = compile_ptx(&src).map_err(|e| {
            format!("Tier 2 hash-grouped NVRTC compilation failed: {e}\n--- CUDA SRC ---\n{src}")
        })?;
        let module = ctx
            .load_module(ptx)
            .map_err(|e| format!("Tier 2 hash-grouped load_module failed: {e}"))?;
        let func = module
            .load_function("jit_hash_grouped_agg")
            .map_err(|e| format!("Tier 2 hash-grouped load_function failed: {e}"))?;

        self.hash_grouped_entries.insert(
            shape.clone(),
            CompiledJitKernel {
                _module: module,
                func,
            },
        );
        Ok((&self.hash_grouped_entries[shape].func, true))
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
        ColumnType::Char(len) => match char_storage_width(len) {
            1 => "const uint8_t*",
            2 => "const uint16_t*",
            4 => "const uint32_t*",
            _ => "const uint64_t*",
        },
        ColumnType::Varchar(_) => "const uint32_t*",
    }
}

fn emit_case_cond_cuda(cond: &NormalizedCaseCond, col_types: &[ColumnType]) -> String {
    match cond {
        NormalizedCaseCond::Cmp {
            left,
            op,
            right,
            high,
        } => {
            let l = emit_expr_cuda(left, col_types);
            let r = emit_expr_cuda(right, col_types);
            match op {
                CompareOp::Eq => format!("(({l}) == ({r}))"),
                CompareOp::Ne => format!("(({l}) != ({r}))"),
                CompareOp::Lt => format!("(({l}) < ({r}))"),
                CompareOp::LtEq => format!("(({l}) <= ({r}))"),
                CompareOp::Gt => format!("(({l}) > ({r}))"),
                CompareOp::GtEq => format!("(({l}) >= ({r}))"),
                CompareOp::Between => {
                    let hi = high
                        .as_ref()
                        .map(|h| emit_expr_cuda(h, col_types))
                        .unwrap_or_else(|| r.clone());
                    format!("((({l}) >= ({r})) && (({l}) <= ({hi})))")
                }
            }
        }
        NormalizedCaseCond::And(cs) => {
            let parts: Vec<String> = cs
                .iter()
                .map(|c| emit_case_cond_cuda(c, col_types))
                .collect();
            format!("({})", parts.join(" && "))
        }
        NormalizedCaseCond::Or(cs) => {
            let parts: Vec<String> = cs
                .iter()
                .map(|c| emit_case_cond_cuda(c, col_types))
                .collect();
            format!("({})", parts.join(" || "))
        }
        NormalizedCaseCond::Not(inner) => {
            format!("(!({}))", emit_case_cond_cuda(inner, col_types))
        }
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
            | ColumnType::Timestamp
            | ColumnType::Char(_)
            | ColumnType::Varchar(_) => format!("((int64_t)c{idx}[r])"),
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
        NormalizedExpr::Extract { part, unit, expr } => {
            let inner = emit_expr_cuda(expr, col_types);
            let code = part.cuda_code();
            match unit {
                TemporalUnit::Days => format!("extract_civil_part(({inner}), {code})"),
                TemporalUnit::Seconds => format!("extract_ts_part(({inner}), {code})"),
            }
        }
        NormalizedExpr::Case { whens, else_expr } => {
            let mut acc = emit_expr_cuda(else_expr, col_types);
            for (cond, then_expr) in whens.iter().rev() {
                let c = emit_case_cond_cuda(cond, col_types);
                let t = emit_expr_cuda(then_expr, col_types);
                acc = format!("(({c}) ? ({t}) : ({acc}))");
            }
            acc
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

__device__ __forceinline__ int64_t extract_civil_part(int64_t days, int part) {
    if (part >= 3) return 0LL;
    int64_t z = days + 719468LL;
    int64_t era = (z >= 0LL ? z : z - 146096LL) / 146097LL;
    uint64_t doe = (uint64_t)(z - era * 146097LL);
    uint64_t yoe = (doe - doe / 1460ULL + doe / 36524ULL - doe / 146096ULL) / 365ULL;
    int64_t y = (int64_t)yoe + era * 400LL;
    uint64_t doy = doe - (365ULL * yoe + yoe / 4ULL - yoe / 100ULL);
    uint64_t mp = (5ULL * doy + 2ULL) / 153ULL;
    uint64_t d = doy - (153ULL * mp + 2ULL) / 5ULL + 1ULL;
    uint64_t m = mp < 10ULL ? mp + 3ULL : mp - 9ULL;
    y += (m <= 2ULL ? 1LL : 0LL);
    if (part == 0) return y;
    if (part == 1) return (int64_t)m;
    return (int64_t)d;
}

__device__ __forceinline__ int64_t extract_ts_part(int64_t secs, int part) {
    int64_t rem = secs % 86400LL;
    int64_t days = secs / 86400LL;
    if (rem < 0LL) {
        rem += 86400LL;
        days -= 1LL;
    }
    if (part == 3) return rem / 3600LL;
    if (part == 4) return (rem % 3600LL) / 60LL;
    if (part == 5) return rem % 60LL;
    return extract_civil_part(days, part);
}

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
    for i in 0..shape.key_exprs.len() {
        params.push_str(&format!("    uint64_t kmin{i},\n"));
        params.push_str(&format!("    uint64_t kstride{i},\n"));
    }
    for (i, &ct) in shape.col_types.iter().enumerate() {
        params.push_str(&format!("    {} __restrict__ c{i},\n", col_ptr_type(ct)));
    }
    for i in 0..shape.num_consts {
        params.push_str(&format!("    int64_t k{i},\n"));
    }
    params.push_str("    int64_t* __restrict__ out_buf\n");

    // Slot computation for row `r`: (((uint64_t)key0 - kmin0) * kstride0 + ...)
    let slot_terms: Vec<String> = shape
        .key_exprs
        .iter()
        .enumerate()
        .map(|(i, kexpr)| {
            let rd = emit_expr_cuda(kexpr, &shape.col_types);
            format!("((((uint64_t)({rd})) - kmin{i}) * kstride{i})")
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
        let code = emit_expr_cuda(&agg.body, &shape.col_types);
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

/// Generate a CUDA C kernel (`jit_hash_grouped_agg`) for high-cardinality global-memory
/// open-addressing hash `GROUP BY` (1..=N key expressions, arbitrary aggregate expressions,
/// and 0..=8 fused AND bitmaps).
///
/// - For `K == 1`: 100% lock-free `atomicCAS` on `ht_keys[slot]` with a dedicated sentinel
///   slot at index `ht_cap` for rows whose key equals `GPU_HASH_EMPTY_KEY`.
/// - For `K >= 2`: `ht_state` (`0 = EMPTY, 1 = WRITING, 2 = READY`) with `__threadfence()`
///   and an `overflow_flag` that cleanly signals host retry / CPU fallback if probe length
///   exceeds `MAX_PROBES`.
pub fn generate_hash_grouped_agg_kernel(shape: &HashGroupedJitShape) -> String {
    let num_keys = shape.key_exprs.len();
    assert!(num_keys >= 1, "hash grouped kernel requires >= 1 key");

    let mut params = String::new();
    for i in 0..shape.num_masks {
        params.push_str(&format!("    const uint64_t* __restrict__ mask{i},\n"));
    }
    params.push_str("    size_t num_rows,\n");
    for (i, &ct) in shape.col_types.iter().enumerate() {
        params.push_str(&format!("    {} __restrict__ c{i},\n", col_ptr_type(ct)));
    }
    for i in 0..shape.num_consts {
        params.push_str(&format!("    int64_t k{i},\n"));
    }
    params.push_str("    uint32_t ht_cap,\n");
    params.push_str("    uint32_t* __restrict__ ht_state,\n");
    params.push_str("    int64_t* __restrict__ ht_keys,\n");
    params.push_str("    uint64_t* __restrict__ ht_cnt,\n");
    params.push_str("    int64_t* __restrict__ ht_aggs,\n");
    params.push_str("    uint32_t* __restrict__ overflow_flag\n");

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

    let mut eval_keys = String::new();
    for (i, kexpr) in shape.key_exprs.iter().enumerate() {
        let code = emit_expr_cuda(kexpr, &shape.col_types);
        eval_keys.push_str(&format!("            int64_t gk{i} = {code};\n"));
    }

    let mut eval_vals = String::new();
    for (a, agg) in shape.aggs.iter().enumerate() {
        let code = emit_expr_cuda(&agg.body, &shape.col_types);
        eval_vals.push_str(&format!("            int64_t v{a} = {code};\n"));
    }

    let out_stride_expr = if num_keys == 1 {
        "((size_t)ht_cap + 1ULL)"
    } else {
        "((size_t)ht_cap)"
    };
    let mut agg_updates =
        "            atomicAdd((unsigned long long*)&ht_cnt[found_slot], 1ULL);\n".to_string();
    for (a, agg) in shape.aggs.iter().enumerate() {
        let dst = format!("&ht_aggs[(size_t){a} * {out_stride_expr} + found_slot]");
        match agg.kind {
            GroupedAggOpKind::Sum => {
                agg_updates.push_str(&format!(
                    "            atomicAdd((unsigned long long*)({dst}), (unsigned long long)v{a});\n"
                ));
            }
            GroupedAggOpKind::Min => {
                agg_updates.push_str(&format!("            atomic_min_i64({dst}, v{a});\n"));
            }
            GroupedAggOpKind::Max => {
                agg_updates.push_str(&format!("            atomic_max_i64({dst}, v{a});\n"));
            }
        }
    }

    let probe_body = if num_keys == 1 {
        format!(
            r#"            size_t found_slot = (size_t)ht_cap;
            const int64_t EMPTY_K = {empty_k}LL;
            if (gk0 != EMPTY_K) {{
                uint64_t h = (uint64_t)gk0 * 0x9E3779B97F4A7C15ULL;
                h ^= h >> 32;
                uint32_t ht_mask = ht_cap - 1U;
                uint32_t slot = (uint32_t)h & ht_mask;
                bool ok = false;
                for (uint32_t p = 0U; p < 128U; ++p) {{
                    unsigned long long prev = atomicCAS(
                        (unsigned long long*)&ht_keys[slot],
                        (unsigned long long)EMPTY_K,
                        (unsigned long long)gk0
                    );
                    if ((int64_t)prev == EMPTY_K || (int64_t)prev == gk0) {{
                        found_slot = (size_t)slot;
                        ok = true;
                        break;
                    }}
                    slot = (slot + 1U) & ht_mask;
                }}
                if (!ok) {{
                    atomicExch(overflow_flag, 1U);
                    return;
                }}
            }}
"#,
            empty_k = GPU_HASH_EMPTY_KEY
        )
    } else {
        let mut hash_mix = "            uint64_t h = 0x9E3779B97F4A7C15ULL;\n".to_string();
        let mut write_keys = String::new();
        let mut cmp_terms = Vec::with_capacity(num_keys);
        for i in 0..num_keys {
            hash_mix.push_str(&format!(
                "            h = (h ^ (uint64_t)gk{i}) * 0xBF58476D1CE4E5B9ULL; h ^= h >> 27;\n"
            ));
            write_keys.push_str(&format!(
                "                        ht_keys[(size_t)slot * {num_keys}ULL + {i}ULL] = gk{i};\n"
            ));
            cmp_terms.push(format!(
                "ht_keys[(size_t)slot * {num_keys}ULL + {i}ULL] == gk{i}"
            ));
        }
        let cmp_expr = cmp_terms.join(" && ");
        format!(
            r#"{hash_mix}            h ^= h >> 31;
            uint32_t ht_mask = ht_cap - 1U;
            uint32_t slot = (uint32_t)h & ht_mask;
            size_t found_slot = 0ULL;
            bool ok = false;
            for (uint32_t p = 0U; p < 128U; ++p) {{
                uint32_t st = atomicAdd(&ht_state[slot], 0U);
                if (st == 0U) {{
                    uint32_t old = atomicCAS(&ht_state[slot], 0U, 1U);
                    if (old == 0U) {{
{write_keys}                        __threadfence();
                        atomicExch(&ht_state[slot], 2U);
                        found_slot = (size_t)slot;
                        ok = true;
                        break;
                    }}
                    st = old;
                }}
                while (st == 1U) {{
                    st = atomicAdd(&ht_state[slot], 0U);
                }}
                if (st == 2U && ({cmp_expr})) {{
                    found_slot = (size_t)slot;
                    ok = true;
                    break;
                }}
                slot = (slot + 1U) & ht_mask;
            }}
            if (!ok) {{
                atomicExch(overflow_flag, 1U);
                return;
            }}
"#
        )
    };

    format!(
        r#"{CUDA_PREAMBLE}
extern "C" __global__ void jit_hash_grouped_agg(
{params}) {{
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)blockDim.x * gridDim.x;
    for (size_t r = tid; r < num_rows; r += stride) {{
        if (*overflow_flag != 0U) return;
{mask_guard_open}{eval_keys}{eval_vals}{probe_body}{agg_updates}{mask_guard_close}    }}
}}
"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{ArithOp, DatePart};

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
            col_types: vec![ColumnType::U8, ColumnType::U8, ColumnType::U8, ColumnType::U32],
            num_consts: 0,
            key_exprs: vec![NormalizedExpr::Col(0), NormalizedExpr::Col(1)],
            aggs: vec![
                GroupedAggExprShape {
                    kind: GroupedAggOpKind::Sum,
                    body: NormalizedExpr::Col(2),
                },
                GroupedAggExprShape {
                    kind: GroupedAggOpKind::Max,
                    body: NormalizedExpr::Col(3),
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
            col_types: vec![ColumnType::Date, ColumnType::U32],
            num_consts: 0,
            key_exprs: vec![NormalizedExpr::Extract {
                part: DatePart::Year,
                unit: TemporalUnit::Days,
                expr: Box::new(NormalizedExpr::Col(0)),
            }],
            aggs: vec![GroupedAggExprShape {
                kind: GroupedAggOpKind::Sum,
                body: NormalizedExpr::Col(1),
            }],
            num_masks: 0,
            num_slots: 500,
        };
        assert!(!smem_shape.uses_register_mode());
        let smem_src = generate_grouped_agg_kernel(&smem_shape);
        assert!(!smem_src.contains("switch (g)"));
        assert!(smem_src.contains("__shared__ uint64_t s_cnt[500]"));
        assert!(smem_src.contains("__shared__ int64_t s_a0[500]"));
        assert!(smem_src.contains("extract_civil_part"));

        let hash1 = HashGroupedJitShape {
            col_types: vec![ColumnType::I64],
            num_consts: 0,
            key_exprs: vec![NormalizedExpr::Col(0)],
            aggs: vec![],
            num_masks: 0,
        };
        let h1_src = generate_hash_grouped_agg_kernel(&hash1);
        assert!(h1_src.contains("jit_hash_grouped_agg"));
        assert!(h1_src.contains("atomicCAS"));

        let hash2 = HashGroupedJitShape {
            col_types: vec![ColumnType::I32, ColumnType::I32],
            num_consts: 1,
            key_exprs: vec![
                NormalizedExpr::Col(0),
                NormalizedExpr::Binary {
                    left: Box::new(NormalizedExpr::Col(0)),
                    op: ArithOp::Sub,
                    right: Box::new(NormalizedExpr::Const(0)),
                },
            ],
            aggs: vec![GroupedAggExprShape {
                kind: GroupedAggOpKind::Sum,
                body: NormalizedExpr::Col(1),
            }],
            num_masks: 1,
        };
        let h2_src = generate_hash_grouped_agg_kernel(&hash2);
        assert!(h2_src.contains("__threadfence()"));
        assert!(h2_src.contains("overflow_flag"));

        // Verify CASE WHEN codegen emits nested ternary expressions.
        let case_shape = ExprShape {
            col_types: vec![ColumnType::I32, ColumnType::Char(1)],
            num_consts: 3,
            agg_kind: AggKind::Sum,
            body: NormalizedExpr::Case {
                whens: vec![(
                    NormalizedCaseCond::Cmp {
                        left: Box::new(NormalizedExpr::Col(1)),
                        op: CompareOp::Eq,
                        right: Box::new(NormalizedExpr::Const(0)),
                        high: None,
                    },
                    NormalizedExpr::Col(0),
                )],
                else_expr: Box::new(NormalizedExpr::Const(1)),
            },
        };
        let case_src = generate_masked_agg_kernel(&case_shape, 0);
        assert!(case_src.contains("const uint8_t* c1"));
        assert!(case_src.contains("(((((int64_t)c1[r]) == (k0))) ? (((int64_t)c0[r])) : (k1))"));
    }
}

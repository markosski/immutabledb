pub mod jit;

use crate::backend::{AggPlanItem, ExecutionBackend, ExecutionResult, SegmentAggOutput, Strategy};
use crate::bitmap::Bitmap;
use crate::cache::{BitmapCache, CacheKey, CachePolicy, CacheStats};
use crate::expr::{
    AggKind, BoundExpr, BoundGroupKey, ExprShape, NormalizedCaseCond, NormalizedExpr,
    PartialAggState,
};
use crate::query::{Aggregation, CompareOp, Filter, Predicate, Query};
use crate::segment::{ColumnData, DictCodeRange, DictCodes, Segment, StringDict};
use crate::storage::ColumnType;
use crate::tpch::{TpchQ1Group, TpchQ1Result, DATE_1994_01_01, DATE_1995_01_01, DATE_1998_09_02};
use crate::zonemap::SegmentZoneMap;
use jit::{
    GroupedAggExprShape, GroupedAggOpKind, GroupedJitShape, HashGroupedJitShape,
    GPU_HASH_EMPTY_KEY, GPU_HASH_GROUP_MAX_BYTES, MAX_FUSED_MASKS, SHARED_GROUP_MAX_WORDS,
};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtrMut, DriverError,
    LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::compile_ptx;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

const KERNEL_SRC: &str = include_str!("kernels.cu");
const BLOCK_SIZE: u32 = 256;

const KERNEL_NAMES: &[&str] = &[
    "bitmap_and",
    "bitmap_or",
    "bitmap_and_not",
    "bitmap_not",
    "bitmap_popcount",
    "bitmap_and2_popcount",
    "bitmap_and3_popcount",
    "eval_u8_to_bitmap",
    "eval_u16_to_bitmap",
    "eval_u32_to_bitmap",
    "eval_u64_to_bitmap",
    "eval_i8_to_bitmap",
    "eval_i16_to_bitmap",
    "eval_i32_to_bitmap",
    "eval_i64_to_bitmap",
    "fused_scan_u8_bool2_count",
    "fused_scan_u8_bool2_sum_u32",
    "masked_sum_u32",
    "masked_sum_u8",
    "bsi_gte",
    "bsi_eq",
    "bsi_sum_masked",
    "fused_tpch_q6",
    "masked_sum_mul_u32_u8",
    "fused_tpch_q1",
    "masked_tpch_q1",
    "bsi_slice_any",
    "bsi_slice_narrow",
    "grouped_agg_u8_count",
    "grouped_agg_u8_u8",
    "grouped_agg_u8_u16",
    "grouped_agg_u8_u32",
];

pub struct CudaBsi {
    pub bit_width: usize,
    /// Contiguous `[bit_width * num_words]` device buffer.
    pub slices_flat: CudaSlice<u64>,
    pub byte_len: usize,
}

pub enum CudaDictCodes {
    U8(CudaSlice<u8>),
    U16(CudaSlice<u16>),
    U32(CudaSlice<u32>),
}

pub enum CudaColumn {
    Bool {
        bitmap: Arc<CudaSlice<u64>>,
        byte_len: usize,
    },
    U8 {
        raw: CudaSlice<u8>,
        raw_bytes: usize,
        bsi: Option<CudaBsi>,
        eq_bitmaps: Option<Vec<Arc<CudaSlice<u64>>>>,
    },
    U16 {
        raw: CudaSlice<u16>,
        raw_bytes: usize,
        bsi: Option<CudaBsi>,
    },
    U32 {
        raw: CudaSlice<u32>,
        raw_bytes: usize,
        bsi: Option<CudaBsi>,
    },
    U64 {
        raw: CudaSlice<u64>,
        raw_bytes: usize,
        bsi: Option<CudaBsi>,
    },
    I8 {
        raw: CudaSlice<i8>,
        raw_bytes: usize,
        bsi: Option<CudaBsi>,
    },
    I16 {
        raw: CudaSlice<i16>,
        raw_bytes: usize,
        bsi: Option<CudaBsi>,
    },
    I32 {
        raw: CudaSlice<i32>,
        raw_bytes: usize,
        bsi: Option<CudaBsi>,
    },
    I64 {
        raw: CudaSlice<i64>,
        raw_bytes: usize,
        bsi: Option<CudaBsi>,
    },
    DictString {
        dict: Arc<StringDict>,
        codes: CudaDictCodes,
        raw_bytes: usize,
        bsi: Option<CudaBsi>,
    },
}

impl CudaColumn {
    pub fn vram_bytes(&self) -> usize {
        match self {
            CudaColumn::Bool { byte_len, .. } => *byte_len,
            CudaColumn::U8 {
                raw_bytes,
                bsi,
                eq_bitmaps,
                ..
            } => {
                let eq_bytes = eq_bitmaps
                    .as_ref()
                    .map(|v| v.iter().map(|b| b.len() * 8).sum::<usize>())
                    .unwrap_or(0);
                *raw_bytes + bsi.as_ref().map(|b| b.byte_len).unwrap_or(0) + eq_bytes
            }
            CudaColumn::U16 { raw_bytes, bsi, .. }
            | CudaColumn::U32 { raw_bytes, bsi, .. }
            | CudaColumn::U64 { raw_bytes, bsi, .. }
            | CudaColumn::I8 { raw_bytes, bsi, .. }
            | CudaColumn::I16 { raw_bytes, bsi, .. }
            | CudaColumn::I32 { raw_bytes, bsi, .. }
            | CudaColumn::I64 { raw_bytes, bsi, .. }
            | CudaColumn::DictString { raw_bytes, bsi, .. } => {
                *raw_bytes + bsi.as_ref().map(|b| b.byte_len).unwrap_or(0)
            }
        }
    }
}

pub struct CudaResidentSegment {
    pub id: u64,
    pub num_rows: usize,
    pub num_words: usize,
    pub columns: BTreeMap<String, CudaColumn>,
    pub vram_bytes: usize,
}

impl CudaResidentSegment {
    pub fn empty(id: u64, num_rows: usize) -> Self {
        Self {
            id,
            num_rows,
            num_words: Bitmap::word_count_for(num_rows),
            columns: BTreeMap::new(),
            vram_bytes: 0,
        }
    }

    pub fn has_column(&self, name: &str) -> bool {
        self.columns.contains_key(name)
    }

    pub fn insert_column(&mut self, name: String, col: CudaColumn) -> usize {
        let added = col.vram_bytes();
        if let Some(old) = self.columns.insert(name, col) {
            self.vram_bytes = self.vram_bytes.saturating_sub(old.vram_bytes());
        }
        self.vram_bytes = self.vram_bytes.saturating_add(added);
        added
    }

    pub fn remove_column(&mut self, name: &str) -> usize {
        if let Some(old) = self.columns.remove(name) {
            let freed = old.vram_bytes();
            self.vram_bytes = self.vram_bytes.saturating_sub(freed);
            freed
        } else {
            0
        }
    }
}

pub struct CudaBackend {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    _module: Arc<CudaModule>,
    funcs: HashMap<&'static str, CudaFunction>,
    cache: BitmapCache<Arc<CudaSlice<u64>>>,
    jit_cache: jit::JitKernelCache,
}

impl CudaBackend {
    pub fn new(device_ordinal: usize, policy: CachePolicy) -> Result<Self, String> {
        let ctx = CudaContext::new(device_ordinal)
            .map_err(|e| format!("failed to initialize CUDA device {device_ordinal}: {e}"))?;
        let stream = ctx.default_stream();
        let ptx = compile_ptx(KERNEL_SRC)
            .map_err(|e| format!("NVRTC failed to compile kernels.cu: {e}"))?;
        let module = ctx
            .load_module(ptx)
            .map_err(|e| format!("failed to load PTX module: {e}"))?;

        let mut funcs = HashMap::with_capacity(KERNEL_NAMES.len());
        for &name in KERNEL_NAMES {
            let f = module
                .load_function(name)
                .map_err(|e| format!("failed to load CUDA kernel {name}: {e}"))?;
            funcs.insert(name, f);
        }

        Ok(Self {
            ctx,
            stream,
            _module: module,
            funcs,
            cache: BitmapCache::new(policy),
            jit_cache: jit::JitKernelCache::new(),
        })
    }

    /// Eagerly compile and cache a Tier 2 NVRTC kernel for `shape` during `PREPARE`
    /// so live execution incurs 0 ms compile overhead (ADR-0010).
    pub fn prepare_tier2_shape(
        &mut self,
        shape: &ExprShape,
        num_masks: usize,
    ) -> Result<bool, String> {
        let (_, compiled) = self
            .jit_cache
            .get_or_compile(&self.ctx, shape, num_masks.min(MAX_FUSED_MASKS))?;
        Ok(compiled)
    }

    pub fn jit_cache_len(&self) -> usize {
        self.jit_cache.len()
    }

    #[inline]
    fn func(&self, name: &str) -> &CudaFunction {
        self.funcs
            .get(name)
            .unwrap_or_else(|| panic!("missing loaded CUDA kernel: {name}"))
    }

    fn grid_for_words(n_words: usize) -> LaunchConfig {
        let blocks = n_words.div_ceil(BLOCK_SIZE as usize).min(65_535).max(1) as u32;
        LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    fn grid_for_rows(num_rows: usize) -> LaunchConfig {
        let blocks = num_rows.div_ceil(BLOCK_SIZE as usize).max(1) as u32;
        LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    fn grid_for_tpch_q1() -> LaunchConfig {
        LaunchConfig {
            grid_dim: (512, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    fn op_code(op: CompareOp) -> i32 {
        match op {
            CompareOp::Eq => 0,
            CompareOp::Ne => 1,
            CompareOp::Lt => 2,
            CompareOp::LtEq => 3,
            CompareOp::Gt => 4,
            CompareOp::GtEq => 5,
            CompareOp::Between => 6,
        }
    }

    fn alloc_zero_bitmap(&self, num_words: usize) -> Result<CudaSlice<u64>, String> {
        self.stream
            .alloc_zeros::<u64>(num_words)
            .map_err(|e| format!("CUDA alloc_zeros bitmap failed: {e}"))
    }

    fn read_u64_scalar(&self, dev_scalar: &CudaSlice<u64>) -> Result<u64, String> {
        let host = self
            .stream
            .clone_dtoh(dev_scalar)
            .map_err(|e| format!("CUDA clone_dtoh failed: {e}"))?;
        Ok(host[0])
    }

    fn gpu_and(
        &self,
        a: &CudaSlice<u64>,
        b: &CudaSlice<u64>,
        num_words: usize,
    ) -> Result<CudaSlice<u64>, String> {
        let mut out = self.alloc_zero_bitmap(num_words)?;
        let f = self.func("bitmap_and");
        let mut bld = self.stream.launch_builder(f);
        bld.arg(a).arg(b).arg(&mut out).arg(&num_words);
        unsafe { bld.launch(Self::grid_for_words(num_words)) }
            .map_err(|e| format!("bitmap_and launch failed: {e}"))?;
        Ok(out)
    }

    fn gpu_or(
        &self,
        a: &CudaSlice<u64>,
        b: &CudaSlice<u64>,
        num_words: usize,
    ) -> Result<CudaSlice<u64>, String> {
        let mut out = self.alloc_zero_bitmap(num_words)?;
        let f = self.func("bitmap_or");
        let mut bld = self.stream.launch_builder(f);
        bld.arg(a).arg(b).arg(&mut out).arg(&num_words);
        unsafe { bld.launch(Self::grid_for_words(num_words)) }
            .map_err(|e| format!("bitmap_or launch failed: {e}"))?;
        Ok(out)
    }

    fn gpu_and_not(
        &self,
        a: &CudaSlice<u64>,
        b: &CudaSlice<u64>,
        num_words: usize,
    ) -> Result<CudaSlice<u64>, String> {
        let mut out = self.alloc_zero_bitmap(num_words)?;
        let f = self.func("bitmap_and_not");
        let mut bld = self.stream.launch_builder(f);
        bld.arg(a).arg(b).arg(&mut out).arg(&num_words);
        unsafe { bld.launch(Self::grid_for_words(num_words)) }
            .map_err(|e| format!("bitmap_and_not launch failed: {e}"))?;
        Ok(out)
    }

    fn gpu_not(
        &self,
        a: &CudaSlice<u64>,
        num_rows: usize,
        num_words: usize,
    ) -> Result<CudaSlice<u64>, String> {
        let mut out = self.alloc_zero_bitmap(num_words)?;
        let tail_mask = Bitmap::tail_mask(num_rows);
        let f = self.func("bitmap_not");
        let mut bld = self.stream.launch_builder(f);
        bld.arg(a).arg(&mut out).arg(&num_words).arg(&tail_mask);
        unsafe { bld.launch(Self::grid_for_words(num_words)) }
            .map_err(|e| format!("bitmap_not launch failed: {e}"))?;
        Ok(out)
    }

    fn gpu_popcount(&self, a: &CudaSlice<u64>, num_words: usize) -> Result<u64, String> {
        let mut out = self
            .stream
            .alloc_zeros::<u64>(1)
            .map_err(|e| format!("alloc scalar failed: {e}"))?;
        let f = self.func("bitmap_popcount");
        let mut bld = self.stream.launch_builder(f);
        bld.arg(a).arg(&mut out).arg(&num_words);
        unsafe { bld.launch(Self::grid_for_words(num_words)) }
            .map_err(|e| format!("bitmap_popcount launch failed: {e}"))?;
        self.read_u64_scalar(&out)
    }

    fn gpu_and3_popcount(
        &self,
        a: &CudaSlice<u64>,
        b: &CudaSlice<u64>,
        c: &CudaSlice<u64>,
        num_words: usize,
    ) -> Result<u64, String> {
        let mut out = self
            .stream
            .alloc_zeros::<u64>(1)
            .map_err(|e| format!("alloc scalar failed: {e}"))?;
        let f = self.func("bitmap_and3_popcount");
        let mut bld = self.stream.launch_builder(f);
        bld.arg(a).arg(b).arg(c).arg(&mut out).arg(&num_words);
        unsafe { bld.launch(Self::grid_for_words(num_words)) }
            .map_err(|e| format!("bitmap_and3_popcount launch failed: {e}"))?;
        self.read_u64_scalar(&out)
    }

    fn gpu_eval_pred_raw(
        &self,
        res: &CudaResidentSegment,
        pred: &Predicate,
    ) -> Result<(CudaSlice<u64>, usize), String> {
        match pred {
            Predicate::Bool { column, value } => match res.columns.get(column) {
                Some(CudaColumn::Bool { bitmap, byte_len }) => {
                    if *value {
                        let out = self
                            .stream
                            .clone_dtod(bitmap.as_ref())
                            .map_err(|e| format!("dtod copy failed: {e}"))?;
                        Ok((out, *byte_len))
                    } else {
                        let out = self.gpu_not(bitmap.as_ref(), res.num_rows, res.num_words)?;
                        Ok((out, *byte_len))
                    }
                }
                _ => Err(format!("missing bool column on GPU: {column}")),
            },
            Predicate::Int {
                column,
                op,
                value,
                high,
            } => {
                let mut out = self.alloc_zero_bitmap(res.num_words)?;
                let op_i = Self::op_code(*op);
                let hi = high.unwrap_or(*value);
                let num_rows = res.num_rows;
                let (out_ptr, _guard) = out.device_ptr_mut(&self.stream);
                match res.columns.get(column) {
                    Some(CudaColumn::U8 { raw, raw_bytes, .. }) => {
                        let f = self.func("eval_u8_to_bitmap");
                        let mut bld = self.stream.launch_builder(f);
                        bld.arg(raw)
                            .arg(&op_i)
                            .arg(value)
                            .arg(&hi)
                            .arg(&out_ptr)
                            .arg(&num_rows);
                        unsafe { bld.launch(Self::grid_for_rows(num_rows)) }
                            .map_err(|e| format!("eval_u8_to_bitmap failed: {e}"))?;
                        drop(_guard);
                        Ok((out, *raw_bytes))
                    }
                    Some(CudaColumn::U16 { raw, raw_bytes, .. }) => {
                        let f = self.func("eval_u16_to_bitmap");
                        let mut bld = self.stream.launch_builder(f);
                        bld.arg(raw)
                            .arg(&op_i)
                            .arg(value)
                            .arg(&hi)
                            .arg(&out_ptr)
                            .arg(&num_rows);
                        unsafe { bld.launch(Self::grid_for_rows(num_rows)) }
                            .map_err(|e| format!("eval_u16_to_bitmap failed: {e}"))?;
                        drop(_guard);
                        Ok((out, *raw_bytes))
                    }
                    Some(CudaColumn::U32 { raw, raw_bytes, .. }) => {
                        let f = self.func("eval_u32_to_bitmap");
                        let mut bld = self.stream.launch_builder(f);
                        bld.arg(raw)
                            .arg(&op_i)
                            .arg(value)
                            .arg(&hi)
                            .arg(&out_ptr)
                            .arg(&num_rows);
                        unsafe { bld.launch(Self::grid_for_rows(num_rows)) }
                            .map_err(|e| format!("eval_u32_to_bitmap failed: {e}"))?;
                        drop(_guard);
                        Ok((out, *raw_bytes))
                    }
                    Some(CudaColumn::U64 { raw, raw_bytes, .. }) => {
                        let f = self.func("eval_u64_to_bitmap");
                        let mut bld = self.stream.launch_builder(f);
                        bld.arg(raw)
                            .arg(&op_i)
                            .arg(value)
                            .arg(&hi)
                            .arg(&out_ptr)
                            .arg(&num_rows);
                        unsafe { bld.launch(Self::grid_for_rows(num_rows)) }
                            .map_err(|e| format!("eval_u64_to_bitmap failed: {e}"))?;
                        drop(_guard);
                        Ok((out, *raw_bytes))
                    }
                    _ => Err(format!("missing int column on GPU: {column}")),
                }
            }
            Predicate::SignedInt {
                column,
                op,
                value,
                high,
            } => {
                let mut out = self.alloc_zero_bitmap(res.num_words)?;
                let op_i = Self::op_code(*op);
                let hi = high.unwrap_or(*value);
                let num_rows = res.num_rows;
                let (out_ptr, _guard) = out.device_ptr_mut(&self.stream);
                match res.columns.get(column) {
                    Some(CudaColumn::I8 { raw, raw_bytes, .. }) => {
                        let f = self.func("eval_i8_to_bitmap");
                        let mut bld = self.stream.launch_builder(f);
                        bld.arg(raw)
                            .arg(&op_i)
                            .arg(value)
                            .arg(&hi)
                            .arg(&out_ptr)
                            .arg(&num_rows);
                        unsafe { bld.launch(Self::grid_for_rows(num_rows)) }
                            .map_err(|e| format!("eval_i8_to_bitmap failed: {e}"))?;
                        drop(_guard);
                        Ok((out, *raw_bytes))
                    }
                    Some(CudaColumn::I16 { raw, raw_bytes, .. }) => {
                        let f = self.func("eval_i16_to_bitmap");
                        let mut bld = self.stream.launch_builder(f);
                        bld.arg(raw)
                            .arg(&op_i)
                            .arg(value)
                            .arg(&hi)
                            .arg(&out_ptr)
                            .arg(&num_rows);
                        unsafe { bld.launch(Self::grid_for_rows(num_rows)) }
                            .map_err(|e| format!("eval_i16_to_bitmap failed: {e}"))?;
                        drop(_guard);
                        Ok((out, *raw_bytes))
                    }
                    Some(CudaColumn::I32 { raw, raw_bytes, .. }) => {
                        let f = self.func("eval_i32_to_bitmap");
                        let mut bld = self.stream.launch_builder(f);
                        bld.arg(raw)
                            .arg(&op_i)
                            .arg(value)
                            .arg(&hi)
                            .arg(&out_ptr)
                            .arg(&num_rows);
                        unsafe { bld.launch(Self::grid_for_rows(num_rows)) }
                            .map_err(|e| format!("eval_i32_to_bitmap failed: {e}"))?;
                        drop(_guard);
                        Ok((out, *raw_bytes))
                    }
                    Some(CudaColumn::I64 { raw, raw_bytes, .. }) => {
                        let f = self.func("eval_i64_to_bitmap");
                        let mut bld = self.stream.launch_builder(f);
                        bld.arg(raw)
                            .arg(&op_i)
                            .arg(value)
                            .arg(&hi)
                            .arg(&out_ptr)
                            .arg(&num_rows);
                        unsafe { bld.launch(Self::grid_for_rows(num_rows)) }
                            .map_err(|e| format!("eval_i64_to_bitmap failed: {e}"))?;
                        drop(_guard);
                        Ok((out, *raw_bytes))
                    }
                    _ => Err(format!("missing signed int column on GPU: {column}")),
                }
            }
            Predicate::String {
                column,
                op,
                value,
                high,
            } => {
                let Some(CudaColumn::DictString {
                    dict,
                    codes,
                    raw_bytes,
                    ..
                }) = res.columns.get(column)
                else {
                    return Err(format!("missing dictionary string column on GPU: {column}"));
                };
                let range = dict.resolve_op(*op, value, high.as_deref());
                self.gpu_eval_dict_range_raw(codes, *raw_bytes, range, false, res.num_rows, res.num_words)
            }
            Predicate::StringPrefix {
                column,
                prefix,
                negated,
            } => {
                let Some(CudaColumn::DictString {
                    dict,
                    codes,
                    raw_bytes,
                    ..
                }) = res.columns.get(column)
                else {
                    return Err(format!("missing dictionary string column on GPU: {column}"));
                };
                let range = dict.resolve_prefix(prefix, *negated);
                self.gpu_eval_dict_range_raw(codes, *raw_bytes, range, *negated, res.num_rows, res.num_words)
            }
        }
    }

    fn gpu_eval_dict_range_raw(
        &self,
        codes: &CudaDictCodes,
        raw_bytes: usize,
        range: DictCodeRange,
        negate_between: bool,
        num_rows: usize,
        num_words: usize,
    ) -> Result<(CudaSlice<u64>, usize), String> {
        match range {
            DictCodeRange::None => Ok((self.alloc_zero_bitmap(num_words)?, 0)),
            DictCodeRange::All => {
                let z = self.alloc_zero_bitmap(num_words)?;
                Ok((self.gpu_not(&z, num_rows, num_words)?, 0))
            }
            DictCodeRange::Pred { op, value, high } => {
                let mut out = self.alloc_zero_bitmap(num_words)?;
                let op_i = Self::op_code(op);
                let hi = high.unwrap_or(value);
                let (out_ptr, _guard) = out.device_ptr_mut(&self.stream);
                match codes {
                    CudaDictCodes::U8(raw) => {
                        let f = self.func("eval_u8_to_bitmap");
                        let mut bld = self.stream.launch_builder(f);
                        bld.arg(raw).arg(&op_i).arg(&value).arg(&hi).arg(&out_ptr).arg(&num_rows);
                        unsafe { bld.launch(Self::grid_for_rows(num_rows)) }
                            .map_err(|e| format!("eval_u8_to_bitmap (dict) failed: {e}"))?;
                    }
                    CudaDictCodes::U16(raw) => {
                        let f = self.func("eval_u16_to_bitmap");
                        let mut bld = self.stream.launch_builder(f);
                        bld.arg(raw).arg(&op_i).arg(&value).arg(&hi).arg(&out_ptr).arg(&num_rows);
                        unsafe { bld.launch(Self::grid_for_rows(num_rows)) }
                            .map_err(|e| format!("eval_u16_to_bitmap (dict) failed: {e}"))?;
                    }
                    CudaDictCodes::U32(raw) => {
                        let f = self.func("eval_u32_to_bitmap");
                        let mut bld = self.stream.launch_builder(f);
                        bld.arg(raw).arg(&op_i).arg(&value).arg(&hi).arg(&out_ptr).arg(&num_rows);
                        unsafe { bld.launch(Self::grid_for_rows(num_rows)) }
                            .map_err(|e| format!("eval_u32_to_bitmap (dict) failed: {e}"))?;
                    }
                }
                drop(_guard);
                if negate_between && op == CompareOp::Between {
                    out = self.gpu_not(&out, num_rows, num_words)?;
                }
                Ok((out, raw_bytes))
            }
        }
    }

    fn gpu_eval_signed_bsi(
        &self,
        bsi: &CudaBsi,
        bits: u32,
        op: CompareOp,
        value: i64,
        high: Option<i64>,
        num_rows: usize,
        num_words: usize,
    ) -> Result<CudaSlice<u64>, String> {
        let (min_v, max_v) = match bits {
            8 => (i64::from(i8::MIN), i64::from(i8::MAX)),
            16 => (i64::from(i16::MIN), i64::from(i16::MAX)),
            32 => (i64::from(i32::MIN), i64::from(i32::MAX)),
            64 => (i64::MIN, i64::MAX),
            _ => unreachable!("unsupported signed bit width {bits}"),
        };
        let all_zeros = || self.alloc_zero_bitmap(num_words);
        let all_ones = || {
            let z = self.alloc_zero_bitmap(num_words)?;
            self.gpu_not(&z, num_rows, num_words)
        };
        match op {
            CompareOp::Eq => {
                if value < min_v || value > max_v {
                    return all_zeros();
                }
                let enc = crate::bsi::BitSlicedIndex::encode_signed(value, bits);
                self.gpu_bsi_eval(bsi, op, enc, None, num_rows, num_words)
            }
            CompareOp::Ne => {
                if value < min_v || value > max_v {
                    return all_ones();
                }
                let enc = crate::bsi::BitSlicedIndex::encode_signed(value, bits);
                self.gpu_bsi_eval(bsi, op, enc, None, num_rows, num_words)
            }
            CompareOp::Lt => {
                if value <= min_v {
                    return all_zeros();
                }
                if value > max_v {
                    return all_ones();
                }
                let enc = crate::bsi::BitSlicedIndex::encode_signed(value, bits);
                self.gpu_bsi_eval(bsi, op, enc, None, num_rows, num_words)
            }
            CompareOp::LtEq => {
                if value < min_v {
                    return all_zeros();
                }
                if value >= max_v {
                    return all_ones();
                }
                let enc = crate::bsi::BitSlicedIndex::encode_signed(value, bits);
                self.gpu_bsi_eval(bsi, op, enc, None, num_rows, num_words)
            }
            CompareOp::Gt => {
                if value < min_v {
                    return all_ones();
                }
                if value >= max_v {
                    return all_zeros();
                }
                let enc = crate::bsi::BitSlicedIndex::encode_signed(value, bits);
                self.gpu_bsi_eval(bsi, op, enc, None, num_rows, num_words)
            }
            CompareOp::GtEq => {
                if value <= min_v {
                    return all_ones();
                }
                if value > max_v {
                    return all_zeros();
                }
                let enc = crate::bsi::BitSlicedIndex::encode_signed(value, bits);
                self.gpu_bsi_eval(bsi, op, enc, None, num_rows, num_words)
            }
            CompareOp::Between => {
                let hi = high.unwrap_or(value);
                if value > hi || hi < min_v || value > max_v {
                    return all_zeros();
                }
                let lo_c = crate::bsi::BitSlicedIndex::encode_signed(value.max(min_v), bits);
                let hi_c = crate::bsi::BitSlicedIndex::encode_signed(hi.min(max_v), bits);
                self.gpu_bsi_eval(bsi, op, lo_c, Some(hi_c), num_rows, num_words)
            }
        }
    }

    fn gpu_eval_pred_bsi(
        &self,
        res: &CudaResidentSegment,
        pred: &Predicate,
    ) -> Result<(CudaSlice<u64>, usize), String> {
        match pred {
            Predicate::Bool { .. } => self.gpu_eval_pred_raw(res, pred),
            Predicate::Int {
                column,
                op,
                value,
                high,
            } => match res.columns.get(column) {
                Some(CudaColumn::U8 { bsi: Some(b), .. })
                | Some(CudaColumn::U16 { bsi: Some(b), .. })
                | Some(CudaColumn::U32 { bsi: Some(b), .. })
                | Some(CudaColumn::U64 { bsi: Some(b), .. }) => {
                    let bm =
                        self.gpu_bsi_eval(b, *op, *value, *high, res.num_rows, res.num_words)?;
                    Ok((bm, b.byte_len))
                }
                Some(CudaColumn::I8 { bsi: Some(b), .. }) => Ok((
                    self.gpu_eval_signed_bsi(
                        b,
                        8,
                        *op,
                        *value as i64,
                        high.map(|h| h as i64),
                        res.num_rows,
                        res.num_words,
                    )?,
                    b.byte_len,
                )),
                Some(CudaColumn::I16 { bsi: Some(b), .. }) => Ok((
                    self.gpu_eval_signed_bsi(
                        b,
                        16,
                        *op,
                        *value as i64,
                        high.map(|h| h as i64),
                        res.num_rows,
                        res.num_words,
                    )?,
                    b.byte_len,
                )),
                Some(CudaColumn::I32 { bsi: Some(b), .. }) => Ok((
                    self.gpu_eval_signed_bsi(
                        b,
                        32,
                        *op,
                        *value as i64,
                        high.map(|h| h as i64),
                        res.num_rows,
                        res.num_words,
                    )?,
                    b.byte_len,
                )),
                Some(CudaColumn::I64 { bsi: Some(b), .. }) => Ok((
                    self.gpu_eval_signed_bsi(
                        b,
                        64,
                        *op,
                        *value as i64,
                        high.map(|h| h as i64),
                        res.num_rows,
                        res.num_words,
                    )?,
                    b.byte_len,
                )),
                _ => Err(format!("missing BSI on GPU for column: {column}")),
            },
            Predicate::SignedInt {
                column,
                op,
                value,
                high,
            } => match res.columns.get(column) {
                Some(CudaColumn::I8 { bsi: Some(b), .. }) => Ok((
                    self.gpu_eval_signed_bsi(b, 8, *op, *value, *high, res.num_rows, res.num_words)?,
                    b.byte_len,
                )),
                Some(CudaColumn::I16 { bsi: Some(b), .. }) => Ok((
                    self.gpu_eval_signed_bsi(b, 16, *op, *value, *high, res.num_rows, res.num_words)?,
                    b.byte_len,
                )),
                Some(CudaColumn::I32 { bsi: Some(b), .. }) => Ok((
                    self.gpu_eval_signed_bsi(b, 32, *op, *value, *high, res.num_rows, res.num_words)?,
                    b.byte_len,
                )),
                Some(CudaColumn::I64 { bsi: Some(b), .. }) => Ok((
                    self.gpu_eval_signed_bsi(b, 64, *op, *value, *high, res.num_rows, res.num_words)?,
                    b.byte_len,
                )),
                _ => Err(format!("missing signed BSI on GPU for column: {column}")),
            },
            Predicate::String {
                column,
                op,
                value,
                high,
            } => {
                let Some(CudaColumn::DictString {
                    dict,
                    codes,
                    raw_bytes,
                    bsi,
                }) = res.columns.get(column)
                else {
                    return Err(format!("missing dictionary string column on GPU: {column}"));
                };
                let range = dict.resolve_op(*op, value, high.as_deref());
                match (range, bsi) {
                    (DictCodeRange::None, _) => Ok((self.alloc_zero_bitmap(res.num_words)?, 0)),
                    (DictCodeRange::All, _) => {
                        let z = self.alloc_zero_bitmap(res.num_words)?;
                        Ok((self.gpu_not(&z, res.num_rows, res.num_words)?, 0))
                    }
                    (DictCodeRange::Pred { op, value, high }, Some(b)) => {
                        let bm =
                            self.gpu_bsi_eval(b, op, value, high, res.num_rows, res.num_words)?;
                        Ok((bm, b.byte_len))
                    }
                    (r, None) => self.gpu_eval_dict_range_raw(
                        codes,
                        *raw_bytes,
                        r,
                        false,
                        res.num_rows,
                        res.num_words,
                    ),
                }
            }
            Predicate::StringPrefix {
                column,
                prefix,
                negated,
            } => {
                let Some(CudaColumn::DictString {
                    dict,
                    codes,
                    raw_bytes,
                    bsi,
                }) = res.columns.get(column)
                else {
                    return Err(format!("missing dictionary string column on GPU: {column}"));
                };
                let range = dict.resolve_prefix(prefix, *negated);
                match (range, bsi) {
                    (DictCodeRange::None, _) => Ok((self.alloc_zero_bitmap(res.num_words)?, 0)),
                    (DictCodeRange::All, _) => {
                        let z = self.alloc_zero_bitmap(res.num_words)?;
                        Ok((self.gpu_not(&z, res.num_rows, res.num_words)?, 0))
                    }
                    (DictCodeRange::Pred { op, value, high }, Some(b)) => {
                        let mut bm =
                            self.gpu_bsi_eval(b, op, value, high, res.num_rows, res.num_words)?;
                        if *negated && op == CompareOp::Between {
                            bm = self.gpu_not(&bm, res.num_rows, res.num_words)?;
                        }
                        Ok((bm, b.byte_len))
                    }
                    (r, None) => self.gpu_eval_dict_range_raw(
                        codes,
                        *raw_bytes,
                        r,
                        *negated,
                        res.num_rows,
                        res.num_words,
                    ),
                }
            }
        }
    }

    fn gpu_bsi_gte(
        &self,
        bsi: &CudaBsi,
        threshold: u64,
        num_rows: usize,
        num_words: usize,
    ) -> Result<CudaSlice<u64>, String> {
        let mut out = self.alloc_zero_bitmap(num_words)?;
        if threshold == 0 {
            let zero = self.alloc_zero_bitmap(num_words)?;
            return self.gpu_not(&zero, num_rows, num_words);
        }
        let max_val = if bsi.bit_width == 64 {
            u64::MAX
        } else {
            (1u64 << bsi.bit_width) - 1
        };
        if threshold > max_val {
            return Ok(out);
        }
        let bw = bsi.bit_width as i32;
        let low_bit = threshold.trailing_zeros() as i32;
        let tail_mask = Bitmap::tail_mask(num_rows);
        let f = self.func("bsi_gte");
        let mut bld = self.stream.launch_builder(f);
        bld.arg(&bsi.slices_flat)
            .arg(&bw)
            .arg(&low_bit)
            .arg(&threshold)
            .arg(&mut out)
            .arg(&num_words)
            .arg(&tail_mask);
        unsafe { bld.launch(Self::grid_for_words(num_words)) }
            .map_err(|e| format!("bsi_gte failed: {e}"))?;
        Ok(out)
    }

    fn gpu_bsi_eval(
        &self,
        bsi: &CudaBsi,
        op: CompareOp,
        value: u64,
        high: Option<u64>,
        num_rows: usize,
        num_words: usize,
    ) -> Result<CudaSlice<u64>, String> {
        match op {
            CompareOp::GtEq => self.gpu_bsi_gte(bsi, value, num_rows, num_words),
            CompareOp::Gt => match value.checked_add(1) {
                Some(t) => self.gpu_bsi_gte(bsi, t, num_rows, num_words),
                None => self.alloc_zero_bitmap(num_words),
            },
            CompareOp::Lt => {
                let ge = self.gpu_bsi_gte(bsi, value, num_rows, num_words)?;
                self.gpu_not(&ge, num_rows, num_words)
            }
            CompareOp::LtEq => {
                let gt = match value.checked_add(1) {
                    Some(t) => self.gpu_bsi_gte(bsi, t, num_rows, num_words)?,
                    None => self.alloc_zero_bitmap(num_words)?,
                };
                self.gpu_not(&gt, num_rows, num_words)
            }
            CompareOp::Eq => {
                let mut out = self.alloc_zero_bitmap(num_words)?;
                let bw = bsi.bit_width as i32;
                let tail_mask = Bitmap::tail_mask(num_rows);
                let f = self.func("bsi_eq");
                let mut bld = self.stream.launch_builder(f);
                bld.arg(&bsi.slices_flat)
                    .arg(&bw)
                    .arg(&value)
                    .arg(&mut out)
                    .arg(&num_words)
                    .arg(&tail_mask);
                unsafe { bld.launch(Self::grid_for_words(num_words)) }
                    .map_err(|e| format!("bsi_eq failed: {e}"))?;
                Ok(out)
            }
            CompareOp::Ne => {
                let eq = self.gpu_bsi_eval(bsi, CompareOp::Eq, value, None, num_rows, num_words)?;
                self.gpu_not(&eq, num_rows, num_words)
            }
            CompareOp::Between => {
                let hi = high.unwrap_or(value);
                let ge = self.gpu_bsi_gte(bsi, value, num_rows, num_words)?;
                let gt = match hi.checked_add(1) {
                    Some(t) => self.gpu_bsi_gte(bsi, t, num_rows, num_words)?,
                    None => return Ok(ge),
                };
                self.gpu_and_not(&ge, &gt, num_words)
            }
        }
    }

    fn gpu_masked_sum_raw(
        &self,
        res: &CudaResidentSegment,
        col_name: &str,
        mask: &CudaSlice<u64>,
    ) -> Result<(u64, usize), String> {
        let mut out = self
            .stream
            .alloc_zeros::<u64>(1)
            .map_err(|e| format!("alloc scalar failed: {e}"))?;
        let mask_bytes = res.num_words * 8;
        let num_rows = res.num_rows;
        match res.columns.get(col_name) {
            Some(CudaColumn::U32 { raw, raw_bytes, .. }) => {
                let f = self.func("masked_sum_u32");
                let mut bld = self.stream.launch_builder(f);
                bld.arg(raw).arg(mask).arg(&mut out).arg(&num_rows);
                unsafe { bld.launch(Self::grid_for_words(num_rows)) }
                    .map_err(|e| format!("masked_sum_u32 failed: {e}"))?;
                Ok((self.read_u64_scalar(&out)?, mask_bytes + *raw_bytes))
            }
            Some(CudaColumn::U8 { raw, raw_bytes, .. }) => {
                let f = self.func("masked_sum_u8");
                let mut bld = self.stream.launch_builder(f);
                bld.arg(raw).arg(mask).arg(&mut out).arg(&num_rows);
                unsafe { bld.launch(Self::grid_for_words(num_rows)) }
                    .map_err(|e| format!("masked_sum_u8 failed: {e}"))?;
                Ok((self.read_u64_scalar(&out)?, mask_bytes + *raw_bytes))
            }
            _ => Err(format!("missing numeric sum column on GPU: {col_name}")),
        }
    }

    fn gpu_masked_sum_bsi(
        &self,
        res: &CudaResidentSegment,
        col_name: &str,
        mask: &CudaSlice<u64>,
    ) -> Result<(u64, usize), String> {
        let (bsi, signed_bits) = match res.columns.get(col_name) {
            Some(CudaColumn::U8 { bsi: Some(b), .. })
            | Some(CudaColumn::U16 { bsi: Some(b), .. })
            | Some(CudaColumn::U32 { bsi: Some(b), .. })
            | Some(CudaColumn::U64 { bsi: Some(b), .. })
            | Some(CudaColumn::DictString { bsi: Some(b), .. }) => (b, None),
            Some(CudaColumn::I8 { bsi: Some(b), .. }) => (b, Some(8u32)),
            Some(CudaColumn::I16 { bsi: Some(b), .. }) => (b, Some(16u32)),
            Some(CudaColumn::I32 { bsi: Some(b), .. }) => (b, Some(32u32)),
            Some(CudaColumn::I64 { bsi: Some(b), .. }) => (b, Some(64u32)),
            _ => return Err(format!("missing BSI for sum column on GPU: {col_name}")),
        };
        let mut out = self
            .stream
            .alloc_zeros::<u64>(1)
            .map_err(|e| format!("alloc scalar failed: {e}"))?;
        let bw = bsi.bit_width as i32;
        let num_words = res.num_words;
        let f = self.func("bsi_sum_masked");
        let mut bld = self.stream.launch_builder(f);
        bld.arg(&bsi.slices_flat)
            .arg(&bw)
            .arg(mask)
            .arg(&mut out)
            .arg(&num_words);
        unsafe { bld.launch(Self::grid_for_words(num_words)) }
            .map_err(|e| format!("bsi_sum_masked failed: {e}"))?;
        let raw_sum = self.read_u64_scalar(&out)?;
        let sum = match signed_bits {
            Some(bits) => {
                let cnt = self.gpu_popcount(mask, num_words)?;
                crate::bsi::BitSlicedIndex::decode_signed_sum(raw_sum, cnt, bits) as u64
            }
            None => raw_sum,
        };
        Ok((sum, res.num_words * 8 + bsi.byte_len))
    }

    /// Specialized single-kernel fused path for `u8_pred AND bool1 AND bool2` (COUNT or SUM u32),
    /// with optional persistence of the `u8_pred` bitmap into `BitmapCache`.
    fn try_fused_u8_bool2(
        &mut self,
        res: &CudaResidentSegment,
        query: &Query,
        persist_cache: bool,
    ) -> Result<Option<ExecutionResult>, String> {
        let Some(preds) = query.filter.as_conjunction() else {
            return Ok(None);
        };
        if preds.len() != 3 {
            return Ok(None);
        }
        let mut u8_pred: Option<&Predicate> = None;
        let mut bool_preds: Vec<(&str, bool)> = Vec::new();
        for &p in &preds {
            match p {
                Predicate::Bool { column, value } => bool_preds.push((column.as_str(), *value)),
                Predicate::Int { column, .. } => {
                    if matches!(res.columns.get(column), Some(CudaColumn::U8 { .. })) {
                        u8_pred = Some(p);
                    }
                }
                Predicate::SignedInt { .. }
                | Predicate::String { .. }
                | Predicate::StringPrefix { .. } => {}
            }
        }
        let (Some(u8_p), 2) = (u8_pred, bool_preds.len()) else {
            return Ok(None);
        };
        let Predicate::Int {
            column: u8_col_name,
            op,
            value,
            high,
        } = u8_p
        else {
            return Ok(None);
        };
        let Some(CudaColumn::U8 {
            raw: u8_raw,
            raw_bytes: u8_bytes,
            ..
        }) = res.columns.get(u8_col_name)
        else {
            return Ok(None);
        };
        let Some(CudaColumn::Bool {
            bitmap: b1,
            byte_len: b1_bytes,
        }) = res.columns.get(bool_preds[0].0)
        else {
            return Ok(None);
        };
        let Some(CudaColumn::Bool {
            bitmap: b2,
            byte_len: b2_bytes,
        }) = res.columns.get(bool_preds[1].0)
        else {
            return Ok(None);
        };

        let key = CacheKey {
            segment_id: res.id,
            predicate: u8_p.clone(),
        };
        let bitmap_bytes = res.num_words * 8;

        // If persist_cache is enabled and already in cache, use the warm bitmap path!
        if persist_cache {
            if let Some(cached_u8) = self.cache.get(&key).cloned() {
                if bool_preds[0].1 && bool_preds[1].1 {
                    match &query.agg {
                        Aggregation::Count => {
                            let count = self.gpu_and3_popcount(
                                cached_u8.as_ref(),
                                b1.as_ref(),
                                b2.as_ref(),
                                res.num_words,
                            )?;
                            return Ok(Some(ExecutionResult {
                                value: count,
                                bytes_accessed: bitmap_bytes * 3,
                                cache_hits: 3,
                                cache_misses: 0,
                            }));
                        }
                        Aggregation::Sum(sum_col_name) => {
                            let tmp = self.gpu_and(cached_u8.as_ref(), b1.as_ref(), res.num_words)?;
                            let mask = self.gpu_and(&tmp, b2.as_ref(), res.num_words)?;
                            let (sum, sum_bytes) =
                                self.gpu_masked_sum_raw(res, sum_col_name, &mask)?;
                            return Ok(Some(ExecutionResult {
                                value: sum,
                                bytes_accessed: bitmap_bytes * 3 + sum_bytes,
                                cache_hits: 3,
                                cache_misses: 0,
                            }));
                        }
                    }
                }
            }
        }

        let admit = persist_cache && self.cache.record_miss_and_should_admit(&key);
        let mut persist_buf = if admit {
            Some(self.alloc_zero_bitmap(res.num_words)?)
        } else {
            None
        };

        let mut out_scalar = self
            .stream
            .alloc_zeros::<u64>(1)
            .map_err(|e| format!("alloc scalar failed: {e}"))?;
        let mut bytes_accessed = *u8_bytes + *b1_bytes + *b2_bytes;
        if admit {
            bytes_accessed += bitmap_bytes;
        }

        let op_i = Self::op_code(*op);
        let hi = high.unwrap_or(*value);
        let b1_want = bool_preds[0].1 as i32;
        let b2_want = bool_preds[1].1 as i32;
        let num_rows = res.num_rows;

        let (persist_ptr, _persist_guard) = match persist_buf.as_mut() {
            Some(b) => {
                let (p, g) = b.device_ptr_mut(&self.stream);
                (p, Some(g))
            }
            None => (0u64, None),
        };

        match &query.agg {
            Aggregation::Count => {
                let f = self.func("fused_scan_u8_bool2_count");
                let mut bld = self.stream.launch_builder(f);
                bld.arg(u8_raw)
                    .arg(&op_i)
                    .arg(value)
                    .arg(&hi)
                    .arg(b1.as_ref())
                    .arg(&b1_want)
                    .arg(b2.as_ref())
                    .arg(&b2_want)
                    .arg(&persist_ptr)
                    .arg(&mut out_scalar)
                    .arg(&num_rows);
                unsafe { bld.launch(Self::grid_for_rows(num_rows)) }
                    .map_err(|e| format!("fused_scan_u8_bool2_count failed: {e}"))?;
            }
            Aggregation::Sum(sum_col_name) => {
                let Some(CudaColumn::U32 {
                    raw: sum_raw,
                    raw_bytes: sum_bytes,
                    ..
                }) = res.columns.get(sum_col_name)
                else {
                    return Ok(None);
                };
                bytes_accessed += *sum_bytes;
                let f = self.func("fused_scan_u8_bool2_sum_u32");
                let mut bld = self.stream.launch_builder(f);
                bld.arg(u8_raw)
                    .arg(&op_i)
                    .arg(value)
                    .arg(&hi)
                    .arg(b1.as_ref())
                    .arg(&b1_want)
                    .arg(b2.as_ref())
                    .arg(&b2_want)
                    .arg(sum_raw)
                    .arg(&persist_ptr)
                    .arg(&mut out_scalar)
                    .arg(&num_rows);
                unsafe { bld.launch(Self::grid_for_rows(num_rows)) }
                    .map_err(|e| format!("fused_scan_u8_bool2_sum_u32 failed: {e}"))?;
            }
        }
        drop(_persist_guard);

        let total = self.read_u64_scalar(&out_scalar)?;
        if let Some(buf) = persist_buf {
            self.cache
                .insert(key, Arc::new(buf), bitmap_bytes, *u8_bytes);
        }

        Ok(Some(ExecutionResult {
            value: total,
            bytes_accessed,
            cache_hits: if persist_cache { 2 } else { 0 },
            cache_misses: if persist_cache { 1 } else { 0 },
        }))
    }

    fn resolve_pred_cached(
        &mut self,
        res: &CudaResidentSegment,
        pred: &Predicate,
        use_bsi: bool,
        use_cache: bool,
        bytes_accessed: &mut usize,
        hits: &mut u64,
        misses: &mut u64,
    ) -> Result<Arc<CudaSlice<u64>>, String> {
        let bitmap_bytes = res.num_words * 8;
        if let Predicate::Bool {
            column,
            value: true,
        } = pred
        {
            if let Some(CudaColumn::Bool { bitmap, .. }) = res.columns.get(column) {
                *bytes_accessed += bitmap_bytes;
                if use_cache {
                    *hits += 1;
                }
                return Ok(Arc::clone(bitmap));
            }
        }
        if use_cache {
            if let Predicate::Int {
                column,
                op: CompareOp::Eq,
                value,
                ..
            } = pred
            {
                if let Some(CudaColumn::U8 {
                    eq_bitmaps: Some(bms),
                    ..
                }) = res.columns.get(column)
                {
                    if let Some(bm) = bms.get(*value as usize) {
                        *bytes_accessed += bitmap_bytes;
                        *hits += 1;
                        return Ok(Arc::clone(bm));
                    }
                }
            }
            let key = CacheKey {
                segment_id: res.id,
                predicate: pred.clone(),
            };
            if let Some(bm) = self.cache.get(&key) {
                *bytes_accessed += bitmap_bytes;
                *hits += 1;
                return Ok(Arc::clone(bm));
            }
            *misses += 1;
            let admit = self.cache.record_miss_and_should_admit(&key);
            let (bm, scan_bytes) = if use_bsi {
                self.gpu_eval_pred_bsi(res, pred)?
            } else {
                self.gpu_eval_pred_raw(res, pred)?
            };
            *bytes_accessed += scan_bytes + bitmap_bytes;
            let bm = Arc::new(bm);
            if admit {
                self.cache
                    .insert(key, Arc::clone(&bm), bitmap_bytes, scan_bytes);
            }
            return Ok(bm);
        }

        let (bm, scan_bytes) = if use_bsi {
            self.gpu_eval_pred_bsi(res, pred)?
        } else {
            self.gpu_eval_pred_raw(res, pred)?
        };
        *bytes_accessed += scan_bytes + bitmap_bytes;
        Ok(Arc::new(bm))
    }

    fn eval_filter_gpu(
        &mut self,
        res: &CudaResidentSegment,
        filter: &Filter,
        use_bsi: bool,
        use_cache: bool,
        bytes_accessed: &mut usize,
        hits: &mut u64,
        misses: &mut u64,
    ) -> Result<Arc<CudaSlice<u64>>, String> {
        match filter {
            Filter::Pred(p) => {
                self.resolve_pred_cached(res, p, use_bsi, use_cache, bytes_accessed, hits, misses)
            }
            Filter::And(children) => {
                let mut iter = children.iter();
                let first = iter.next().ok_or_else(|| "empty AND".to_string())?;
                let mut acc = self.eval_filter_gpu(
                    res,
                    first,
                    use_bsi,
                    use_cache,
                    bytes_accessed,
                    hits,
                    misses,
                )?;
                for c in iter {
                    let rhs = self.eval_filter_gpu(
                        res,
                        c,
                        use_bsi,
                        use_cache,
                        bytes_accessed,
                        hits,
                        misses,
                    )?;
                    acc = Arc::new(self.gpu_and(acc.as_ref(), rhs.as_ref(), res.num_words)?);
                }
                Ok(acc)
            }
            Filter::Or(children) => {
                let mut iter = children.iter();
                let first = iter.next().ok_or_else(|| "empty OR".to_string())?;
                let mut acc = self.eval_filter_gpu(
                    res,
                    first,
                    use_bsi,
                    use_cache,
                    bytes_accessed,
                    hits,
                    misses,
                )?;
                for c in iter {
                    let rhs = self.eval_filter_gpu(
                        res,
                        c,
                        use_bsi,
                        use_cache,
                        bytes_accessed,
                        hits,
                        misses,
                    )?;
                    acc = Arc::new(self.gpu_or(acc.as_ref(), rhs.as_ref(), res.num_words)?);
                }
                Ok(acc)
            }
            Filter::Not(inner) => {
                let bm = self.eval_filter_gpu(
                    res,
                    inner,
                    use_bsi,
                    use_cache,
                    bytes_accessed,
                    hits,
                    misses,
                )?;
                Ok(Arc::new(self.gpu_not(
                    bm.as_ref(),
                    res.num_rows,
                    res.num_words,
                )?))
            }
        }
    }
    pub(crate) fn load_segment_if_fits(
        &self,
        segment: &Segment,
        bytes: usize,
    ) -> Result<Option<CudaResidentSegment>, String> {
        let (free, total) = self
            .ctx
            .mem_get_info()
            .map_err(|e| format!("failed to read CUDA memory availability: {e}"))?;
        // Leave device memory for query scratch space, caches, and other GPU users.
        if bytes > free.saturating_sub(total / 10) {
            return Ok(None);
        }
        match self.upload_segment(segment) {
            Ok(resident) => Ok(Some(resident)),
            Err((_, error))
                if error.0 == cudarc::driver::sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY =>
            {
                // Any partially uploaded columns were dropped. Flush their queued frees.
                self.stream.synchronize().map_err(|e| {
                    format!("CUDA synchronize after upload allocation failure: {e}")
                })?;
                Ok(None)
            }
            Err((operation, error)) => Err(format!("{operation}: {error}")),
        }
    }

    fn upload_segment(
        &self,
        segment: &Segment,
    ) -> Result<CudaResidentSegment, (String, DriverError)> {
        let num_words = Bitmap::word_count_for(segment.num_rows);
        let mut columns = BTreeMap::new();
        let mut vram_bytes = 0usize;

        let upload_bsi =
            |bsi: &crate::bsi::BitSlicedIndex| -> Result<CudaBsi, (String, DriverError)> {
                let mut flat = Vec::with_capacity(bsi.bit_width() * num_words);
                for s in bsi.slices() {
                    flat.extend_from_slice(s.words());
                }
                let byte_len = flat.len() * 8;
                let slices_flat = self
                    .stream
                    .clone_htod(&flat)
                    .map_err(|e| ("htod BSI failed".into(), e))?;
                Ok(CudaBsi {
                    bit_width: bsi.bit_width(),
                    slices_flat,
                    byte_len,
                })
            };

        for (name, col) in &segment.columns {
            let gpu_col = match col {
                ColumnData::Bool { bitmap } => {
                    let dev_bm = self
                        .stream
                        .clone_htod(bitmap.words())
                        .map_err(|e| (format!("htod bool {name} failed"), e))?;
                    let byte_len = bitmap.byte_len();
                    vram_bytes += byte_len;
                    CudaColumn::Bool {
                        bitmap: Arc::new(dev_bm),
                        byte_len,
                    }
                }
                ColumnData::U8 {
                    raw,
                    bsi,
                    eq_bitmaps,
                } => {
                    let dev_raw = self
                        .stream
                        .clone_htod(raw.as_slice())
                        .map_err(|e| (format!("htod u8 {name} failed"), e))?;
                    vram_bytes += raw.byte_len();
                    let dev_bsi = match bsi {
                        Some(b) => {
                            let cb = upload_bsi(b)?;
                            vram_bytes += cb.byte_len;
                            Some(cb)
                        }
                        None => None,
                    };
                    let dev_eq = match eq_bitmaps {
                        Some(bms) => {
                            let mut out = Vec::with_capacity(bms.len());
                            for bm in bms {
                                let d = self
                                    .stream
                                    .clone_htod(bm.words())
                                    .map_err(|e| ("htod eq bitmap failed".into(), e))?;
                                vram_bytes += bm.byte_len();
                                out.push(Arc::new(d));
                            }
                            Some(out)
                        }
                        None => None,
                    };
                    CudaColumn::U8 {
                        raw: dev_raw,
                        raw_bytes: raw.byte_len(),
                        bsi: dev_bsi,
                        eq_bitmaps: dev_eq,
                    }
                }
                ColumnData::U16 { raw, bsi } => {
                    let dev_raw = self
                        .stream
                        .clone_htod(raw.as_slice())
                        .map_err(|e| (format!("htod u16 {name} failed"), e))?;
                    vram_bytes += raw.byte_len();
                    let dev_bsi = match bsi {
                        Some(b) => {
                            let cb = upload_bsi(b)?;
                            vram_bytes += cb.byte_len;
                            Some(cb)
                        }
                        None => None,
                    };
                    CudaColumn::U16 {
                        raw: dev_raw,
                        raw_bytes: raw.byte_len(),
                        bsi: dev_bsi,
                    }
                }
                ColumnData::U32 { raw, bsi } => {
                    let dev_raw = self
                        .stream
                        .clone_htod(raw.as_slice())
                        .map_err(|e| (format!("htod u32 {name} failed"), e))?;
                    vram_bytes += raw.byte_len();
                    let dev_bsi = match bsi {
                        Some(b) => {
                            let cb = upload_bsi(b)?;
                            vram_bytes += cb.byte_len;
                            Some(cb)
                        }
                        None => None,
                    };
                    CudaColumn::U32 {
                        raw: dev_raw,
                        raw_bytes: raw.byte_len(),
                        bsi: dev_bsi,
                    }
                }
                ColumnData::U64 { raw, bsi } => {
                    let dev_raw = self
                        .stream
                        .clone_htod(raw.as_slice())
                        .map_err(|e| (format!("htod u64 {name} failed"), e))?;
                    vram_bytes += raw.byte_len();
                    let dev_bsi = match bsi {
                        Some(b) => {
                            let cb = upload_bsi(b)?;
                            vram_bytes += cb.byte_len;
                            Some(cb)
                        }
                        None => None,
                    };
                    CudaColumn::U64 {
                        raw: dev_raw,
                        raw_bytes: raw.byte_len(),
                        bsi: dev_bsi,
                    }
                }
                ColumnData::I8 { raw, bsi } => {
                    let dev_raw = self
                        .stream
                        .clone_htod(raw.as_slice())
                        .map_err(|e| (format!("htod i8 {name} failed"), e))?;
                    vram_bytes += raw.byte_len();
                    let dev_bsi = match bsi {
                        Some(b) => {
                            let cb = upload_bsi(b)?;
                            vram_bytes += cb.byte_len;
                            Some(cb)
                        }
                        None => None,
                    };
                    CudaColumn::I8 {
                        raw: dev_raw,
                        raw_bytes: raw.byte_len(),
                        bsi: dev_bsi,
                    }
                }
                ColumnData::I16 { raw, bsi } => {
                    let dev_raw = self
                        .stream
                        .clone_htod(raw.as_slice())
                        .map_err(|e| (format!("htod i16 {name} failed"), e))?;
                    vram_bytes += raw.byte_len();
                    let dev_bsi = match bsi {
                        Some(b) => {
                            let cb = upload_bsi(b)?;
                            vram_bytes += cb.byte_len;
                            Some(cb)
                        }
                        None => None,
                    };
                    CudaColumn::I16 {
                        raw: dev_raw,
                        raw_bytes: raw.byte_len(),
                        bsi: dev_bsi,
                    }
                }
                ColumnData::I32 { raw, bsi } => {
                    let dev_raw = self
                        .stream
                        .clone_htod(raw.as_slice())
                        .map_err(|e| (format!("htod i32 {name} failed"), e))?;
                    vram_bytes += raw.byte_len();
                    let dev_bsi = match bsi {
                        Some(b) => {
                            let cb = upload_bsi(b)?;
                            vram_bytes += cb.byte_len;
                            Some(cb)
                        }
                        None => None,
                    };
                    CudaColumn::I32 {
                        raw: dev_raw,
                        raw_bytes: raw.byte_len(),
                        bsi: dev_bsi,
                    }
                }
                ColumnData::I64 { raw, bsi } => {
                    let dev_raw = self
                        .stream
                        .clone_htod(raw.as_slice())
                        .map_err(|e| (format!("htod i64 {name} failed"), e))?;
                    vram_bytes += raw.byte_len();
                    let dev_bsi = match bsi {
                        Some(b) => {
                            let cb = upload_bsi(b)?;
                            vram_bytes += cb.byte_len;
                            Some(cb)
                        }
                        None => None,
                    };
                    CudaColumn::I64 {
                        raw: dev_raw,
                        raw_bytes: raw.byte_len(),
                        bsi: dev_bsi,
                    }
                }
                ColumnData::DictString { dict, codes, bsi } => {
                    let dev_codes = match codes {
                        DictCodes::U8(raw) => CudaDictCodes::U8(
                            self.stream
                                .clone_htod(raw.as_slice())
                                .map_err(|e| (format!("htod dict u8 {name} failed"), e))?,
                        ),
                        DictCodes::U16(raw) => CudaDictCodes::U16(
                            self.stream
                                .clone_htod(raw.as_slice())
                                .map_err(|e| (format!("htod dict u16 {name} failed"), e))?,
                        ),
                        DictCodes::U32(raw) => CudaDictCodes::U32(
                            self.stream
                                .clone_htod(raw.as_slice())
                                .map_err(|e| (format!("htod dict u32 {name} failed"), e))?,
                        ),
                    };
                    let raw_bytes = codes.byte_len();
                    vram_bytes += raw_bytes;
                    let dev_bsi = match bsi {
                        Some(b) => {
                            let cb = upload_bsi(b)?;
                            vram_bytes += cb.byte_len;
                            Some(cb)
                        }
                        None => None,
                    };
                    CudaColumn::DictString {
                        dict: Arc::clone(dict),
                        codes: dev_codes,
                        raw_bytes,
                        bsi: dev_bsi,
                    }
                }
            };
            columns.insert(name.clone(), gpu_col);
        }

        self.stream
            .synchronize()
            .map_err(|e| ("CUDA synchronize after load_segment failed".into(), e))?;

        Ok(CudaResidentSegment {
            id: segment.id,
            num_rows: segment.num_rows,
            num_words,
            columns,
            vram_bytes,
        })
    }

    /// Upload a single column from `segment` into GPU VRAM for per-column tiered residency.
    pub fn upload_column(
        &self,
        segment: &Segment,
        col_name: &str,
    ) -> Result<(CudaColumn, usize), String> {
        let col = segment
            .column(col_name)
            .ok_or_else(|| format!("segment {} missing column '{col_name}'", segment.id))?;
        let num_words = Bitmap::word_count_for(segment.num_rows);

        let upload_bsi = |bsi: &crate::bsi::BitSlicedIndex| -> Result<CudaBsi, String> {
            let mut flat = Vec::with_capacity(bsi.bit_width() * num_words);
            for s in bsi.slices() {
                flat.extend_from_slice(s.words());
            }
            let byte_len = flat.len() * std::mem::size_of::<u64>();
            let slices_flat = self
                .stream
                .clone_htod(&flat)
                .map_err(|e| format!("htod BSI failed for '{col_name}': {e}"))?;
            Ok(CudaBsi {
                bit_width: bsi.bit_width(),
                slices_flat,
                byte_len,
            })
        };

        let gpu_col = match col {
            ColumnData::Bool { bitmap } => {
                let dev_bm = self
                    .stream
                    .clone_htod(bitmap.words())
                    .map_err(|e| format!("htod bool {col_name} failed: {e}"))?;
                CudaColumn::Bool {
                    bitmap: Arc::new(dev_bm),
                    byte_len: bitmap.byte_len(),
                }
            }
            ColumnData::U8 {
                raw,
                bsi,
                eq_bitmaps,
            } => {
                let dev_raw = self
                    .stream
                    .clone_htod(raw.as_slice())
                    .map_err(|e| format!("htod u8 {col_name} failed: {e}"))?;
                let dev_bsi = bsi.as_ref().map(upload_bsi).transpose()?;
                let dev_eq = match eq_bitmaps {
                    Some(bms) => {
                        let mut out = Vec::with_capacity(bms.len());
                        for bm in bms {
                            let d = self
                                .stream
                                .clone_htod(bm.words())
                                .map_err(|e| format!("htod eq bitmap failed: {e}"))?;
                            out.push(Arc::new(d));
                        }
                        Some(out)
                    }
                    None => None,
                };
                CudaColumn::U8 {
                    raw: dev_raw,
                    raw_bytes: raw.byte_len(),
                    bsi: dev_bsi,
                    eq_bitmaps: dev_eq,
                }
            }
            ColumnData::U16 { raw, bsi } => CudaColumn::U16 {
                raw: self
                    .stream
                    .clone_htod(raw.as_slice())
                    .map_err(|e| format!("htod u16 {col_name} failed: {e}"))?,
                raw_bytes: raw.byte_len(),
                bsi: bsi.as_ref().map(upload_bsi).transpose()?,
            },
            ColumnData::U32 { raw, bsi } => CudaColumn::U32 {
                raw: self
                    .stream
                    .clone_htod(raw.as_slice())
                    .map_err(|e| format!("htod u32 {col_name} failed: {e}"))?,
                raw_bytes: raw.byte_len(),
                bsi: bsi.as_ref().map(upload_bsi).transpose()?,
            },
            ColumnData::U64 { raw, bsi } => CudaColumn::U64 {
                raw: self
                    .stream
                    .clone_htod(raw.as_slice())
                    .map_err(|e| format!("htod u64 {col_name} failed: {e}"))?,
                raw_bytes: raw.byte_len(),
                bsi: bsi.as_ref().map(upload_bsi).transpose()?,
            },
            ColumnData::I8 { raw, bsi } => CudaColumn::I8 {
                raw: self
                    .stream
                    .clone_htod(raw.as_slice())
                    .map_err(|e| format!("htod i8 {col_name} failed: {e}"))?,
                raw_bytes: raw.byte_len(),
                bsi: bsi.as_ref().map(upload_bsi).transpose()?,
            },
            ColumnData::I16 { raw, bsi } => CudaColumn::I16 {
                raw: self
                    .stream
                    .clone_htod(raw.as_slice())
                    .map_err(|e| format!("htod i16 {col_name} failed: {e}"))?,
                raw_bytes: raw.byte_len(),
                bsi: bsi.as_ref().map(upload_bsi).transpose()?,
            },
            ColumnData::I32 { raw, bsi } => CudaColumn::I32 {
                raw: self
                    .stream
                    .clone_htod(raw.as_slice())
                    .map_err(|e| format!("htod i32 {col_name} failed: {e}"))?,
                raw_bytes: raw.byte_len(),
                bsi: bsi.as_ref().map(upload_bsi).transpose()?,
            },
            ColumnData::I64 { raw, bsi } => CudaColumn::I64 {
                raw: self
                    .stream
                    .clone_htod(raw.as_slice())
                    .map_err(|e| format!("htod i64 {col_name} failed: {e}"))?,
                raw_bytes: raw.byte_len(),
                bsi: bsi.as_ref().map(upload_bsi).transpose()?,
            },
            ColumnData::DictString { dict, codes, bsi } => {
                let dev_codes = match codes {
                    DictCodes::U8(raw) => CudaDictCodes::U8(
                        self.stream
                            .clone_htod(raw.as_slice())
                            .map_err(|e| format!("htod dict u8 {col_name} failed: {e}"))?,
                    ),
                    DictCodes::U16(raw) => CudaDictCodes::U16(
                        self.stream
                            .clone_htod(raw.as_slice())
                            .map_err(|e| format!("htod dict u16 {col_name} failed: {e}"))?,
                    ),
                    DictCodes::U32(raw) => CudaDictCodes::U32(
                        self.stream
                            .clone_htod(raw.as_slice())
                            .map_err(|e| format!("htod dict u32 {col_name} failed: {e}"))?,
                    ),
                };
                CudaColumn::DictString {
                    dict: Arc::clone(dict),
                    codes: dev_codes,
                    raw_bytes: codes.byte_len(),
                    bsi: bsi.as_ref().map(upload_bsi).transpose()?,
                }
            }
        };
        let bytes = gpu_col.vram_bytes();
        self.stream
            .synchronize()
            .map_err(|e| format!("CUDA synchronize after upload_column '{col_name}' failed: {e}"))?;
        Ok((gpu_col, bytes))
    }
}

impl ExecutionBackend for CudaBackend {
    type Resident = CudaResidentSegment;

    fn name(&self) -> &'static str {
        "cuda"
    }

    fn clear_cache(&mut self) {
        self.cache.clear();
    }

    fn evict_segment_cache(&mut self, segment_id: u64) {
        self.cache.evict_segment(segment_id);
    }

    fn top_k_cached_predicates(&self, segment_id: u64, k: usize) -> Vec<Predicate> {
        self.cache.top_k_predicates_for_segment(segment_id, k)
    }

    fn prewarm_predicates(
        &mut self,
        res: &Self::Resident,
        predicates: &[Predicate],
    ) -> Result<usize, String> {
        let mut warmed = 0usize;
        let mut bytes = 0usize;
        let mut hits = 0u64;
        let mut misses = 0u64;
        for pred in predicates {
            let use_bsi = match res.columns.get(pred.column()) {
                Some(CudaColumn::U8 { bsi: Some(_), .. })
                | Some(CudaColumn::U16 { bsi: Some(_), .. })
                | Some(CudaColumn::U32 { bsi: Some(_), .. }) => true,
                _ => false,
            };
            self.resolve_pred_cached(res, pred, use_bsi, true, &mut bytes, &mut hits, &mut misses)?;
            warmed += 1;
        }
        Ok(warmed)
    }

    fn cache_stats(&self) -> CacheStats {
        self.cache.stats()
    }

    fn load_segment(&self, segment: Arc<Segment>) -> Result<Self::Resident, String> {
        self.upload_segment(&segment)
            .map_err(|(operation, error)| format!("{operation}: {error}"))
    }

    fn execute(
        &mut self,
        res: &Self::Resident,
        query: &Query,
        strategy: Strategy,
    ) -> Result<ExecutionResult, String> {
        match strategy {
            Strategy::RawFusedScan => {
                if let Some(r) = self.try_fused_u8_bool2(res, query, false)? {
                    return Ok(r);
                }
                let mut bytes = 0;
                let mut hits = 0;
                let mut misses = 0;
                let mask = self.eval_filter_gpu(
                    res,
                    &query.filter,
                    false,
                    false,
                    &mut bytes,
                    &mut hits,
                    &mut misses,
                )?;
                let value = match &query.agg {
                    Aggregation::Count => self.gpu_popcount(mask.as_ref(), res.num_words)?,
                    Aggregation::Sum(c) => {
                        let (s, sb) = self.gpu_masked_sum_raw(res, c, mask.as_ref())?;
                        bytes += sb;
                        s
                    }
                };
                Ok(ExecutionResult {
                    value,
                    bytes_accessed: bytes,
                    cache_hits: hits,
                    cache_misses: misses,
                })
            }
            Strategy::FusedScanPersistCache => {
                if let Some(r) = self.try_fused_u8_bool2(res, query, true)? {
                    return Ok(r);
                }
                self.execute(res, query, Strategy::CachedBitmaps)
            }
            Strategy::CachedBitmaps => {
                let mut bytes = 0;
                let mut hits = 0;
                let mut misses = 0;
                if let (Some(preds), Aggregation::Count) =
                    (query.filter.as_conjunction(), &query.agg)
                {
                    if preds.len() == 3 {
                        let b0 = self.resolve_pred_cached(
                            res,
                            preds[0],
                            false,
                            true,
                            &mut bytes,
                            &mut hits,
                            &mut misses,
                        )?;
                        let b1 = self.resolve_pred_cached(
                            res,
                            preds[1],
                            false,
                            true,
                            &mut bytes,
                            &mut hits,
                            &mut misses,
                        )?;
                        let b2 = self.resolve_pred_cached(
                            res,
                            preds[2],
                            false,
                            true,
                            &mut bytes,
                            &mut hits,
                            &mut misses,
                        )?;
                        let value = self.gpu_and3_popcount(
                            b0.as_ref(),
                            b1.as_ref(),
                            b2.as_ref(),
                            res.num_words,
                        )?;
                        return Ok(ExecutionResult {
                            value,
                            bytes_accessed: bytes,
                            cache_hits: hits,
                            cache_misses: misses,
                        });
                    }
                }
                let mask = self.eval_filter_gpu(
                    res,
                    &query.filter,
                    false,
                    true,
                    &mut bytes,
                    &mut hits,
                    &mut misses,
                )?;
                let value = match &query.agg {
                    Aggregation::Count => self.gpu_popcount(mask.as_ref(), res.num_words)?,
                    Aggregation::Sum(c) => {
                        let (s, sb) = self.gpu_masked_sum_raw(res, c, mask.as_ref())?;
                        bytes += sb;
                        s
                    }
                };
                Ok(ExecutionResult {
                    value,
                    bytes_accessed: bytes,
                    cache_hits: hits,
                    cache_misses: misses,
                })
            }
            Strategy::Bsi => {
                let mut bytes = 0;
                let mut hits = 0;
                let mut misses = 0;
                let mask = self.eval_filter_gpu(
                    res,
                    &query.filter,
                    true,
                    false,
                    &mut bytes,
                    &mut hits,
                    &mut misses,
                )?;
                let value = match &query.agg {
                    Aggregation::Count => self.gpu_popcount(mask.as_ref(), res.num_words)?,
                    Aggregation::Sum(c) => {
                        let (s, sb) = self.gpu_masked_sum_bsi(res, c, mask.as_ref())?;
                        bytes += sb;
                        s
                    }
                };
                Ok(ExecutionResult {
                    value,
                    bytes_accessed: bytes,
                    cache_hits: hits,
                    cache_misses: misses,
                })
            }
            Strategy::BsiWithCache => {
                let mut bytes = 0;
                let mut hits = 0;
                let mut misses = 0;
                if let (Some(preds), Aggregation::Count) =
                    (query.filter.as_conjunction(), &query.agg)
                {
                    if preds.len() == 3 {
                        let b0 = self.resolve_pred_cached(
                            res,
                            preds[0],
                            true,
                            true,
                            &mut bytes,
                            &mut hits,
                            &mut misses,
                        )?;
                        let b1 = self.resolve_pred_cached(
                            res,
                            preds[1],
                            true,
                            true,
                            &mut bytes,
                            &mut hits,
                            &mut misses,
                        )?;
                        let b2 = self.resolve_pred_cached(
                            res,
                            preds[2],
                            true,
                            true,
                            &mut bytes,
                            &mut hits,
                            &mut misses,
                        )?;
                        let value = self.gpu_and3_popcount(
                            b0.as_ref(),
                            b1.as_ref(),
                            b2.as_ref(),
                            res.num_words,
                        )?;
                        return Ok(ExecutionResult {
                            value,
                            bytes_accessed: bytes,
                            cache_hits: hits,
                            cache_misses: misses,
                        });
                    }
                }
                let mask = self.eval_filter_gpu(
                    res,
                    &query.filter,
                    true,
                    true,
                    &mut bytes,
                    &mut hits,
                    &mut misses,
                )?;
                let value = match &query.agg {
                    Aggregation::Count => self.gpu_popcount(mask.as_ref(), res.num_words)?,
                    Aggregation::Sum(c) => {
                        let (s, sb) = self.gpu_masked_sum_bsi(res, c, mask.as_ref())?;
                        bytes += sb;
                        s
                    }
                };
                Ok(ExecutionResult {
                    value,
                    bytes_accessed: bytes,
                    cache_hits: hits,
                    cache_misses: misses,
                })
            }
        }
    }

    fn execute_tpch_q6(
        &mut self,
        res: &Self::Resident,
        strategy: Strategy,
    ) -> Result<ExecutionResult, String> {
        let num_rows = res.num_rows;
        let Some(CudaColumn::U16 {
            raw: shipdate,
            raw_bytes: sd_bytes,
            ..
        }) = res.columns.get("l_shipdate")
        else {
            return Err("missing GPU u16 l_shipdate".into());
        };
        let Some(CudaColumn::U8 {
            raw: discount,
            raw_bytes: disc_bytes,
            ..
        }) = res.columns.get("l_discount")
        else {
            return Err("missing GPU u8 l_discount".into());
        };
        let Some(CudaColumn::U8 {
            raw: quantity,
            raw_bytes: qty_bytes,
            ..
        }) = res.columns.get("l_quantity")
        else {
            return Err("missing GPU u8 l_quantity".into());
        };
        let Some(CudaColumn::U32 {
            raw: price,
            raw_bytes: price_bytes,
            ..
        }) = res.columns.get("l_extendedprice")
        else {
            return Err("missing GPU u32 l_extendedprice".into());
        };

        if strategy == Strategy::RawFusedScan {
            let mut out = self
                .stream
                .alloc_zeros::<u64>(1)
                .map_err(|e| format!("alloc scalar failed: {e}"))?;
            let d_lo = DATE_1994_01_01;
            let d_hi = DATE_1995_01_01;
            let disc_lo = 5u8;
            let disc_hi = 7u8;
            let qty_hi = 24u8;
            let f = self.func("fused_tpch_q6");
            let mut bld = self.stream.launch_builder(f);
            bld.arg(shipdate)
                .arg(discount)
                .arg(quantity)
                .arg(price)
                .arg(&d_lo)
                .arg(&d_hi)
                .arg(&disc_lo)
                .arg(&disc_hi)
                .arg(&qty_hi)
                .arg(&mut out)
                .arg(&num_rows);
            unsafe { bld.launch(Self::grid_for_words(num_rows)) }
                .map_err(|e| format!("fused_tpch_q6 failed: {e}"))?;
            let value = self.read_u64_scalar(&out)?;
            return Ok(ExecutionResult {
                value,
                bytes_accessed: *sd_bytes + *disc_bytes + *qty_bytes + *price_bytes,
                cache_hits: 0,
                cache_misses: 0,
            });
        }

        let use_cache = matches!(strategy, Strategy::BsiWithCache | Strategy::CachedBitmaps);
        let filter = Filter::and(vec![
            crate::query::col("l_shipdate")
                .between(DATE_1994_01_01 as u64, (DATE_1995_01_01 - 1) as u64),
            crate::query::col("l_discount").between(5, 7),
            crate::query::col("l_quantity").lt(24),
        ]);
        let mut bytes = 0usize;
        let mut hits = 0u64;
        let mut misses = 0u64;
        let mask = self.eval_filter_gpu(
            res,
            &filter,
            true,
            use_cache,
            &mut bytes,
            &mut hits,
            &mut misses,
        )?;

        let mut out = self
            .stream
            .alloc_zeros::<u64>(1)
            .map_err(|e| format!("alloc scalar failed: {e}"))?;
        let f = self.func("masked_sum_mul_u32_u8");
        let mut bld = self.stream.launch_builder(f);
        bld.arg(price)
            .arg(discount)
            .arg(mask.as_ref())
            .arg(&mut out)
            .arg(&num_rows);
        unsafe { bld.launch(Self::grid_for_words(num_rows)) }
            .map_err(|e| format!("masked_sum_mul_u32_u8 failed: {e}"))?;
        let value = self.read_u64_scalar(&out)?;
        bytes += res.num_words * 8 + *price_bytes + *disc_bytes;

        Ok(ExecutionResult {
            value,
            bytes_accessed: bytes,
            cache_hits: hits,
            cache_misses: misses,
        })
    }

    fn execute_tpch_q1(
        &mut self,
        res: &Self::Resident,
        strategy: Strategy,
    ) -> Result<TpchQ1Result, String> {
        let num_rows = res.num_rows;
        let Some(CudaColumn::U16 { raw: shipdate, .. }) = res.columns.get("l_shipdate") else {
            return Err("missing GPU u16 l_shipdate".into());
        };
        let Some(CudaColumn::U8 { raw: quantity, .. }) = res.columns.get("l_quantity") else {
            return Err("missing GPU u8 l_quantity".into());
        };
        let Some(CudaColumn::U32 { raw: price, .. }) = res.columns.get("l_extendedprice") else {
            return Err("missing GPU u32 l_extendedprice".into());
        };
        let Some(CudaColumn::U8 { raw: discount, .. }) = res.columns.get("l_discount") else {
            return Err("missing GPU u8 l_discount".into());
        };
        let Some(CudaColumn::U8 { raw: tax, .. }) = res.columns.get("l_tax") else {
            return Err("missing GPU u8 l_tax".into());
        };
        let Some(CudaColumn::U8 {
            raw: returnflag, ..
        }) = res.columns.get("l_returnflag")
        else {
            return Err("missing GPU u8 l_returnflag".into());
        };
        let Some(CudaColumn::U8 {
            raw: linestatus, ..
        }) = res.columns.get("l_linestatus")
        else {
            return Err("missing GPU u8 l_linestatus".into());
        };

        let mut out_groups = self
            .stream
            .alloc_zeros::<u64>(36)
            .map_err(|e| format!("alloc q1 groups failed: {e}"))?;

        if strategy == Strategy::RawFusedScan {
            let max_d = DATE_1998_09_02;
            let f = self.func("fused_tpch_q1");
            let mut bld = self.stream.launch_builder(f);
            bld.arg(shipdate)
                .arg(quantity)
                .arg(price)
                .arg(discount)
                .arg(tax)
                .arg(returnflag)
                .arg(linestatus)
                .arg(&max_d)
                .arg(&mut out_groups)
                .arg(&num_rows);
            unsafe { bld.launch(Self::grid_for_tpch_q1()) }
                .map_err(|e| format!("fused_tpch_q1 failed: {e}"))?;
        } else {
            let use_cache = matches!(strategy, Strategy::BsiWithCache | Strategy::CachedBitmaps);
            let filter = crate::query::col("l_shipdate").lte(DATE_1998_09_02 as u64);
            let mut bytes = 0usize;
            let mut hits = 0u64;
            let mut misses = 0u64;
            let mask = self.eval_filter_gpu(
                res,
                &filter,
                true,
                use_cache,
                &mut bytes,
                &mut hits,
                &mut misses,
            )?;
            let f = self.func("masked_tpch_q1");
            let mut bld = self.stream.launch_builder(f);
            bld.arg(mask.as_ref())
                .arg(quantity)
                .arg(price)
                .arg(discount)
                .arg(tax)
                .arg(returnflag)
                .arg(linestatus)
                .arg(&mut out_groups)
                .arg(&num_rows);
            unsafe { bld.launch(Self::grid_for_tpch_q1()) }
                .map_err(|e| format!("masked_tpch_q1 failed: {e}"))?;
        }

        let host = self
            .stream
            .clone_dtoh(&out_groups)
            .map_err(|e| format!("clone_dtoh q1 groups failed: {e}"))?;

        let mut groups = Vec::new();
        for rf in 0..3u8 {
            for ls in 0..2u8 {
                let base = ((rf as usize) * 2 + (ls as usize)) * 6;
                if host[base] > 0 {
                    groups.push(TpchQ1Group {
                        returnflag: rf,
                        linestatus: ls,
                        count_order: host[base],
                        sum_qty: host[base + 1],
                        sum_base_price_cents: host[base + 2],
                        sum_disc_price_e4: host[base + 3],
                        sum_charge_e6: host[base + 4],
                        sum_disc_pct: host[base + 5],
                    });
                }
            }
        }
        Ok(TpchQ1Result { groups })
    }
}

/// General N-column perfect-hash domain derived from segment zone maps for GPU `GROUP BY`.
#[derive(Debug, Clone)]
pub(crate) struct GpuGroupDomain {
    pub mins: Vec<u64>,
    pub strides: Vec<u64>,
    pub total_slots: usize,
}

impl GpuGroupDomain {
    pub(crate) fn from_zone_maps(
        group_by: &[BoundGroupKey],
        zone_maps: &[&SegmentZoneMap],
        max_slots: usize,
    ) -> Option<Self> {
        if group_by.is_empty() || zone_maps.is_empty() || max_slots == 0 {
            return None;
        }
        let mut mins = Vec::with_capacity(group_by.len());
        let mut ranges = Vec::with_capacity(group_by.len());
        let mut total_slots = 1usize;

        for key in group_by {
            let mut min_v = i64::MAX;
            let mut max_v = i64::MIN;
            let mut saw_any = false;
            for zm in zone_maps {
                if zm.num_rows == 0 {
                    continue;
                }
                let (lo, hi) = key.zone_map_bounds(zm)?;
                min_v = min_v.min(lo);
                max_v = max_v.max(hi);
                saw_any = true;
            }
            if !saw_any || max_v < min_v {
                return None;
            }
            let span = (i128::from(max_v) - i128::from(min_v)) + 1;
            let range = u64::try_from(span).ok()?;
            let range_usize = usize::try_from(range).ok()?;
            total_slots = total_slots.checked_mul(range_usize)?;
            if total_slots == 0 || total_slots > max_slots {
                return None;
            }
            mins.push(min_v as u64);
            ranges.push(range);
        }

        let mut strides = vec![1u64; ranges.len()];
        for i in (0..ranges.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1].checked_mul(ranges[i + 1])?;
        }

        Some(Self {
            mins,
            strides,
            total_slots,
        })
    }

    fn decode_key(&self, slot: usize) -> Vec<i64> {
        let mut rem = slot as u64;
        let mut key = Vec::with_capacity(self.mins.len());
        for i in 0..self.mins.len() {
            let offset = rem / self.strides[i];
            rem %= self.strides[i];
            key.push((self.mins[i] + offset) as i64);
        }
        key
    }
}

enum GpuResolvedMask {
    All,
    Single(Arc<CudaSlice<u64>>),
    AndAll(Vec<Arc<CudaSlice<u64>>>),
}

impl GpuResolvedMask {
    fn num_masks(&self) -> usize {
        match self {
            GpuResolvedMask::All => 0,
            GpuResolvedMask::Single(_) => 1,
            GpuResolvedMask::AndAll(v) => v.len(),
        }
    }
}

fn collect_pruned_and_children<'a>(
    filter: &'a Filter,
    zone_map: Option<&SegmentZoneMap>,
    out: &mut Vec<&'a Filter>,
) {
    match filter {
        Filter::And(children) => {
            for c in children {
                collect_pruned_and_children(c, zone_map, out);
            }
        }
        Filter::Pred(p) => {
            if zone_map.is_some_and(|zm| zm.must_match_predicate(p)) {
                return;
            }
            out.push(filter);
        }
        other => {
            if zone_map.is_some_and(|zm| zm.must_match_filter(other)) {
                return;
            }
            out.push(other);
        }
    }
}

fn cuda_col_type(col: &CudaColumn) -> ColumnType {
    match col {
        CudaColumn::Bool { .. } => ColumnType::Bool,
        CudaColumn::U8 { .. } => ColumnType::U8,
        CudaColumn::U16 { .. } => ColumnType::U16,
        CudaColumn::U32 { .. } => ColumnType::U32,
        CudaColumn::U64 { .. } => ColumnType::U64,
        CudaColumn::I8 { .. } => ColumnType::I8,
        CudaColumn::I16 { .. } => ColumnType::I16,
        CudaColumn::I32 { .. } => ColumnType::I32,
        CudaColumn::I64 { .. } => ColumnType::I64,
        CudaColumn::DictString { codes, .. } => match codes {
            CudaDictCodes::U8(_) => ColumnType::U8,
            CudaDictCodes::U16(_) => ColumnType::U16,
            CudaDictCodes::U32(_) => ColumnType::U32,
        },
    }
}

fn remap_case_cond(
    cond: &NormalizedCaseCond,
    col_map: &[usize],
    const_offset: usize,
) -> NormalizedCaseCond {
    match cond {
        NormalizedCaseCond::Cmp {
            left,
            op,
            right,
            high,
        } => NormalizedCaseCond::Cmp {
            left: Box::new(remap_normalized_expr(left, col_map, const_offset)),
            op: *op,
            right: Box::new(remap_normalized_expr(right, col_map, const_offset)),
            high: high
                .as_ref()
                .map(|h| Box::new(remap_normalized_expr(h, col_map, const_offset))),
        },
        NormalizedCaseCond::And(cs) => NormalizedCaseCond::And(
            cs.iter()
                .map(|c| remap_case_cond(c, col_map, const_offset))
                .collect(),
        ),
        NormalizedCaseCond::Or(cs) => NormalizedCaseCond::Or(
            cs.iter()
                .map(|c| remap_case_cond(c, col_map, const_offset))
                .collect(),
        ),
        NormalizedCaseCond::Not(inner) => {
            NormalizedCaseCond::Not(Box::new(remap_case_cond(inner, col_map, const_offset)))
        }
    }
}

fn remap_normalized_expr(
    expr: &NormalizedExpr,
    col_map: &[usize],
    const_offset: usize,
) -> NormalizedExpr {
    match expr {
        NormalizedExpr::Col(idx) => NormalizedExpr::Col(col_map[*idx]),
        NormalizedExpr::Const(idx) => NormalizedExpr::Const(const_offset + *idx),
        NormalizedExpr::Binary { left, op, right } => NormalizedExpr::Binary {
            left: Box::new(remap_normalized_expr(left, col_map, const_offset)),
            op: *op,
            right: Box::new(remap_normalized_expr(right, col_map, const_offset)),
        },
        NormalizedExpr::Extract { part, unit, expr } => NormalizedExpr::Extract {
            part: *part,
            unit: *unit,
            expr: Box::new(remap_normalized_expr(expr, col_map, const_offset)),
        },
        NormalizedExpr::Case { whens, else_expr } => NormalizedExpr::Case {
            whens: whens
                .iter()
                .map(|(c, e)| {
                    (
                        remap_case_cond(c, col_map, const_offset),
                        remap_normalized_expr(e, col_map, const_offset),
                    )
                })
                .collect(),
            else_expr: Box::new(remap_normalized_expr(else_expr, col_map, const_offset)),
        },
    }
}

#[derive(Clone, Copy)]
enum GroupedOutMap {
    Count,
    Sum(usize),
    Avg(usize),
    Min(usize),
    Max(usize),
}

struct PreparedGroupedJitPlan {
    col_names: Vec<String>,
    col_types: Vec<ColumnType>,
    consts: Vec<i64>,
    key_exprs: Vec<NormalizedExpr>,
    unique_aggs: Vec<GroupedAggExprShape>,
    out_map: Vec<GroupedOutMap>,
}

impl PreparedGroupedJitPlan {
    fn build(
        res: &CudaResidentSegment,
        group_by: &[BoundGroupKey],
        aggs: &[AggPlanItem],
    ) -> Result<Option<Self>, String> {
        let mut col_names: Vec<String> = Vec::new();
        let mut col_types: Vec<ColumnType> = Vec::new();
        let mut col_idx: HashMap<String, usize> = HashMap::new();
        let mut consts: Vec<i64> = Vec::new();
        let mut key_exprs: Vec<NormalizedExpr> = Vec::with_capacity(group_by.len());
        let mut unique_aggs: Vec<GroupedAggExprShape> = Vec::new();
        let mut out_map: Vec<GroupedOutMap> = Vec::with_capacity(aggs.len());

        let mut intern_col = |name: &str| -> Result<usize, String> {
            if let Some(&idx) = col_idx.get(name) {
                return Ok(idx);
            }
            let c = res
                .columns
                .get(name)
                .ok_or_else(|| format!("missing column '{name}' on GPU for grouped JIT"))?;
            let idx = col_names.len();
            col_names.push(name.to_string());
            col_types.push(cuda_col_type(c));
            col_idx.insert(name.to_string(), idx);
            Ok(idx)
        };

        for key in group_by {
            let mut kmap = Vec::with_capacity(key.col_names.len());
            for cn in &key.col_names {
                kmap.push(intern_col(cn)?);
            }
            let const_offset = consts.len();
            consts.extend_from_slice(&key.consts);
            key_exprs.push(remap_normalized_expr(&key.body, &kmap, const_offset));
        }

        for agg in aggs {
            if agg.kind == AggKind::Count {
                out_map.push(GroupedOutMap::Count);
                continue;
            }
            let op_kind = match agg.kind {
                AggKind::Sum | AggKind::Avg => GroupedAggOpKind::Sum,
                AggKind::Min => GroupedAggOpKind::Min,
                AggKind::Max => GroupedAggOpKind::Max,
                AggKind::Count => unreachable!(),
            };
            let body = if let Some(cn) = agg.expr.as_ref().and_then(|e| e.as_simple_column()) {
                let idx = intern_col(cn)?;
                NormalizedExpr::Col(idx)
            } else if let Some(bound) = &agg.bound {
                let mut cmap = Vec::with_capacity(bound.col_names.len());
                for cn in &bound.col_names {
                    cmap.push(intern_col(cn)?);
                }
                let const_offset = consts.len();
                consts.extend_from_slice(&bound.consts);
                remap_normalized_expr(&bound.shape.body, &cmap, const_offset)
            } else {
                return Ok(None);
            };

            let candidate = GroupedAggExprShape {
                kind: op_kind,
                body,
            };
            let u_idx = if let Some(pos) = unique_aggs.iter().position(|u| u == &candidate) {
                pos
            } else {
                let pos = unique_aggs.len();
                unique_aggs.push(candidate);
                pos
            };
            out_map.push(match agg.kind {
                AggKind::Sum => GroupedOutMap::Sum(u_idx),
                AggKind::Avg => GroupedOutMap::Avg(u_idx),
                AggKind::Min => GroupedOutMap::Min(u_idx),
                AggKind::Max => GroupedOutMap::Max(u_idx),
                AggKind::Count => unreachable!(),
            });
        }

        Ok(Some(Self {
            col_names,
            col_types,
            consts,
            key_exprs,
            unique_aggs,
            out_map,
        }))
    }

    fn total_acc_words(&self, num_slots: usize) -> usize {
        num_slots.saturating_mul(1 + self.unique_aggs.len())
    }

    fn shape_for(&self, num_masks: usize, num_slots: usize) -> GroupedJitShape {
        GroupedJitShape {
            col_types: self.col_types.clone(),
            num_consts: self.consts.len(),
            key_exprs: self.key_exprs.clone(),
            aggs: self.unique_aggs.clone(),
            num_masks,
            num_slots,
        }
    }

    fn hash_shape_for(&self, num_masks: usize) -> HashGroupedJitShape {
        HashGroupedJitShape {
            col_types: self.col_types.clone(),
            num_consts: self.consts.len(),
            key_exprs: self.key_exprs.clone(),
            aggs: self.unique_aggs.clone(),
            num_masks,
        }
    }

    fn hash_table_bytes(&self, cap: usize) -> usize {
        let num_keys = self.key_exprs.len();
        let stride = if num_keys == 1 { cap + 1 } else { cap };
        let state_bytes = if num_keys == 1 { 4 } else { cap * 4 };
        let keys_bytes = cap * num_keys * 8;
        let cnt_bytes = stride * 8;
        let agg_bytes = stride * self.unique_aggs.len().max(1) * 8;
        state_bytes + keys_bytes + cnt_bytes + agg_bytes
    }

    fn decode_hash_out(
        &self,
        cap: usize,
        host_keys: &[i64],
        host_cnt: &[u64],
        host_aggs: &[i64],
    ) -> HashMap<Vec<i64>, Vec<PartialAggState>> {
        let num_keys = self.key_exprs.len();
        let stride = if num_keys == 1 { cap + 1 } else { cap };
        let mut groups = HashMap::new();
        for slot in 0..stride {
            let cnt = host_cnt[slot];
            if cnt == 0 {
                continue;
            }
            let key_vec = if num_keys == 1 {
                if slot == cap {
                    vec![GPU_HASH_EMPTY_KEY]
                } else {
                    vec![host_keys[slot]]
                }
            } else {
                host_keys[slot * num_keys..(slot + 1) * num_keys].to_vec()
            };
            let mut states = Vec::with_capacity(self.out_map.len());
            for &m in &self.out_map {
                let st = match m {
                    GroupedOutMap::Count => PartialAggState::Count(cnt),
                    GroupedOutMap::Sum(u) => PartialAggState::Sum {
                        sum: host_aggs[u * stride + slot],
                        count: cnt,
                    },
                    GroupedOutMap::Avg(u) => PartialAggState::Avg {
                        sum: i128::from(host_aggs[u * stride + slot]),
                        count: cnt,
                    },
                    GroupedOutMap::Min(u) => PartialAggState::Min(Some(host_aggs[u * stride + slot])),
                    GroupedOutMap::Max(u) => PartialAggState::Max(Some(host_aggs[u * stride + slot])),
                };
                states.push(st);
            }
            groups.insert(key_vec, states);
        }
        groups
    }

    fn alloc_out_buf(
        &self,
        stream: &Arc<CudaStream>,
        num_slots: usize,
    ) -> Result<CudaSlice<i64>, String> {
        let total_words = self.total_acc_words(num_slots);
        let mut init_host = vec![0i64; total_words];
        for (a, u) in self.unique_aggs.iter().enumerate() {
            let init_val = match u.kind {
                GroupedAggOpKind::Sum => 0i64,
                GroupedAggOpKind::Min => i64::MAX,
                GroupedAggOpKind::Max => i64::MIN,
            };
            if init_val != 0 {
                let base = (1 + a) * num_slots;
                init_host[base..base + num_slots].fill(init_val);
            }
        }
        stream
            .clone_htod(&init_host)
            .map_err(|e| format!("htod grouped out_buf failed: {e}"))
    }

    fn decode_out_buf(
        &self,
        host: &[i64],
        domain: &GpuGroupDomain,
    ) -> HashMap<Vec<i64>, Vec<PartialAggState>> {
        let num_slots = domain.total_slots;
        let mut groups: HashMap<Vec<i64>, Vec<PartialAggState>> = HashMap::new();
        for g in 0..num_slots {
            let cnt = host[g] as u64;
            if cnt == 0 {
                continue;
            }
            let mut states = Vec::with_capacity(self.out_map.len());
            for &m in &self.out_map {
                let st = match m {
                    GroupedOutMap::Count => PartialAggState::Count(cnt),
                    GroupedOutMap::Sum(u) => PartialAggState::Sum {
                        sum: host[(1 + u) * num_slots + g],
                        count: cnt,
                    },
                    GroupedOutMap::Avg(u) => PartialAggState::Avg {
                        sum: i128::from(host[(1 + u) * num_slots + g]),
                        count: cnt,
                    },
                    GroupedOutMap::Min(u) => PartialAggState::Min(Some(host[(1 + u) * num_slots + g])),
                    GroupedOutMap::Max(u) => PartialAggState::Max(Some(host[(1 + u) * num_slots + g])),
                };
                states.push(st);
            }
            groups.insert(domain.decode_key(g), states);
        }
        groups
    }
}

impl CudaBackend {
    fn resolve_filter_gpu(
        &mut self,
        res: &CudaResidentSegment,
        zone_map: Option<&SegmentZoneMap>,
        filter: Option<&Filter>,
        use_bsi: bool,
        use_cache: bool,
        bytes_accessed: &mut usize,
        hits: &mut u64,
        misses: &mut u64,
    ) -> Result<GpuResolvedMask, String> {
        let Some(f) = filter else {
            return Ok(GpuResolvedMask::All);
        };
        if zone_map.is_some_and(|zm| zm.must_match_filter(f)) {
            return Ok(GpuResolvedMask::All);
        }
        if matches!(f, Filter::And(_)) {
            let mut leaves = Vec::new();
            collect_pruned_and_children(f, zone_map, &mut leaves);
            if leaves.is_empty() {
                return Ok(GpuResolvedMask::All);
            }
            if leaves.len() == 1 {
                let bm = self.eval_filter_gpu(
                    res,
                    leaves[0],
                    use_bsi,
                    use_cache,
                    bytes_accessed,
                    hits,
                    misses,
                )?;
                return Ok(GpuResolvedMask::Single(bm));
            }
            let mut masks = Vec::with_capacity(leaves.len().min(MAX_FUSED_MASKS));
            for leaf in leaves {
                let bm = self.eval_filter_gpu(
                    res,
                    leaf,
                    use_bsi,
                    use_cache,
                    bytes_accessed,
                    hits,
                    misses,
                )?;
                if masks.len() < MAX_FUSED_MASKS {
                    masks.push(bm);
                } else {
                    let last = masks.pop().expect("non-empty masks");
                    let combined =
                        Arc::new(self.gpu_and(last.as_ref(), bm.as_ref(), res.num_words)?);
                    masks.push(combined);
                }
            }
            return Ok(GpuResolvedMask::AndAll(masks));
        }
        let bm = self.eval_filter_gpu(res, f, use_bsi, use_cache, bytes_accessed, hits, misses)?;
        Ok(GpuResolvedMask::Single(bm))
    }

    fn materialize_gpu_mask(
        &self,
        res: &CudaResidentSegment,
        resolved: &GpuResolvedMask,
    ) -> Result<Arc<CudaSlice<u64>>, String> {
        match resolved {
            GpuResolvedMask::All => {
                let zero = self.alloc_zero_bitmap(res.num_words)?;
                Ok(Arc::new(self.gpu_not(&zero, res.num_rows, res.num_words)?))
            }
            GpuResolvedMask::Single(bm) => Ok(Arc::clone(bm)),
            GpuResolvedMask::AndAll(masks) => {
                let mut iter = masks.iter();
                let first = iter.next().ok_or_else(|| "empty AndAll mask".to_string())?;
                let mut acc = Arc::clone(first);
                for m in iter {
                    acc = Arc::new(self.gpu_and(acc.as_ref(), m.as_ref(), res.num_words)?);
                }
                Ok(acc)
            }
        }
    }

    /// Execute an aggregate query across a batch of GPU-resident segments using a single
    /// shared `out_buf` and asynchronous stream pipelining (1 HtoD + 1 DtoH for the entire
    /// batch instead of per-segment synchronous round-trips).
    ///
    /// Returns `Ok(Some(out))` if executed on GPU, or `Ok(None)` if the `GROUP BY` shape
    /// exceeds GPU shared memory and should fall back to the CPU morsel engine.
    pub(crate) fn execute_aggs_batch(
        &mut self,
        segments: &[(&CudaResidentSegment, &SegmentZoneMap)],
        filter: Option<&Filter>,
        group_by: &[BoundGroupKey],
        aggs: &[AggPlanItem],
        strategy: Strategy,
    ) -> Result<Option<SegmentAggOutput>, String> {
        if segments.is_empty() {
            return Ok(Some(SegmentAggOutput {
                groups: HashMap::new(),
                bytes_accessed: 0,
                cache_hits: 0,
                cache_misses: 0,
                jit_compiled: 0,
            }));
        }

        let use_bsi = matches!(strategy, Strategy::Bsi | Strategy::BsiWithCache);
        let use_cache = !matches!(strategy, Strategy::RawFusedScan | Strategy::Bsi);

        // Fast Path A: Ungrouped batch where every aggregate is a Tier 2 expression.
        // All segments accumulate asynchronously into one shared [acc, cnt] buffer per agg.
        if group_by.is_empty()
            && !aggs.is_empty()
            && aggs.iter().all(|a| {
                a.kind != AggKind::Count
                    && a.expr.as_ref().and_then(|e| e.as_simple_column()).is_none()
                    && a.bound.is_some()
            })
        {
            let mut out_bufs = Vec::with_capacity(aggs.len());
            for agg in aggs {
                let bound = agg.bound.as_ref().expect("checked is_some");
                let init_acc: i64 = match bound.shape.agg_kind {
                    AggKind::Min => i64::MAX,
                    AggKind::Max => i64::MIN,
                    _ => 0,
                };
                let buf = self
                    .stream
                    .clone_htod(&[init_acc, 0i64])
                    .map_err(|e| format!("htod batch out_buf failed: {e}"))?;
                out_bufs.push(buf);
            }

            let mut bytes_accessed = 0usize;
            let mut hits = 0u64;
            let mut misses = 0u64;
            let mut jit_compiled = 0usize;
            // Keep any temporary/uncached mask buffers alive until final DtoH synchronizes.
            let mut keep_alive_masks = Vec::with_capacity(segments.len());

            for &(res, zm) in segments {
                let resolved_mask = self.resolve_filter_gpu(
                    res,
                    Some(zm),
                    filter,
                    use_bsi,
                    use_cache,
                    &mut bytes_accessed,
                    &mut hits,
                    &mut misses,
                )?;
                for (agg_idx, agg) in aggs.iter().enumerate() {
                    let bound = agg.bound.as_ref().expect("checked is_some");
                    let (eb, compiled) = self.launch_jit_masked_agg_into(
                        res,
                        bound,
                        &resolved_mask,
                        &mut out_bufs[agg_idx],
                    )?;
                    bytes_accessed += eb;
                    if compiled {
                        jit_compiled += 1;
                    }
                }
                keep_alive_masks.push(resolved_mask);
            }

            let mut states = Vec::with_capacity(aggs.len());
            for (agg_idx, agg) in aggs.iter().enumerate() {
                let bound = agg.bound.as_ref().expect("checked is_some");
                let host = self
                    .stream
                    .clone_dtoh(&out_bufs[agg_idx])
                    .map_err(|e| format!("dtoh batch out_buf failed: {e}"))?;
                let acc = host[0];
                let cnt = host[1] as u64;
                let st = match bound.shape.agg_kind {
                    AggKind::Count => PartialAggState::Count(cnt),
                    AggKind::Sum => PartialAggState::Sum {
                        sum: acc,
                        count: cnt,
                    },
                    AggKind::Avg => PartialAggState::Avg {
                        sum: i128::from(acc),
                        count: cnt,
                    },
                    AggKind::Min => PartialAggState::Min(if cnt > 0 { Some(acc) } else { None }),
                    AggKind::Max => PartialAggState::Max(if cnt > 0 { Some(acc) } else { None }),
                };
                states.push(st);
            }
            drop(keep_alive_masks);

            let mut groups = HashMap::with_capacity(1);
            groups.insert(Vec::new(), states);
            return Ok(Some(SegmentAggOutput {
                groups,
                bytes_accessed,
                cache_hits: hits,
                cache_misses: misses,
                jit_compiled,
            }));
        }

        // Fast Path B: General perfect-hash grouped batch.
        // All segments accumulate asynchronously into ONE shared SoA out_buf (1 HtoD + 1 DtoH).
        if !group_by.is_empty() {
            let zms: Vec<&SegmentZoneMap> = segments.iter().map(|&(_, zm)| zm).collect();
            if let Some(domain) =
                GpuGroupDomain::from_zone_maps(group_by, &zms, SHARED_GROUP_MAX_WORDS)
            {
                if let Some(plan) = PreparedGroupedJitPlan::build(segments[0].0, group_by, aggs)? {
                    if plan.total_acc_words(domain.total_slots) <= SHARED_GROUP_MAX_WORDS {
                        let mut out_buf = plan.alloc_out_buf(&self.stream, domain.total_slots)?;
                        let mut bytes_accessed = 0usize;
                        let mut hits = 0u64;
                        let mut misses = 0u64;
                        let mut jit_compiled = 0usize;
                        let mut keep_alive_masks = Vec::with_capacity(segments.len());

                        for &(res, zm) in segments {
                            let resolved_mask = self.resolve_filter_gpu(
                                res,
                                Some(zm),
                                filter,
                                use_bsi,
                                use_cache,
                                &mut bytes_accessed,
                                &mut hits,
                                &mut misses,
                            )?;
                            let (gb, compiled) = self.launch_jit_grouped_agg_into(
                                res,
                                &resolved_mask,
                                &domain,
                                &plan,
                                &mut out_buf,
                            )?;
                            bytes_accessed += gb;
                            if compiled {
                                jit_compiled += 1;
                            }
                            keep_alive_masks.push(resolved_mask);
                        }

                        let host = self
                            .stream
                            .clone_dtoh(&out_buf)
                            .map_err(|e| format!("dtoh batch grouped out_buf failed: {e}"))?;
                        drop(keep_alive_masks);

                        let groups = plan.decode_out_buf(&host, &domain);
                        return Ok(Some(SegmentAggOutput {
                            groups,
                            bytes_accessed,
                            cache_hits: hits,
                            cache_misses: misses,
                            jit_compiled,
                        }));
                    }
                }
            }
        }

        // Fallback: per-segment execution (e.g. ungrouped simple BSI column aggs or
        // single-column u8 GROUP BY without a zone-map domain).
        let zms: Vec<&SegmentZoneMap> = segments.iter().map(|&(_, zm)| zm).collect();
        let group_domain = GpuGroupDomain::from_zone_maps(group_by, &zms, SHARED_GROUP_MAX_WORDS);
        let mut merged = SegmentAggOutput {
            groups: HashMap::new(),
            bytes_accessed: 0,
            cache_hits: 0,
            cache_misses: 0,
            jit_compiled: 0,
        };
        for &(res, zm) in segments {
            let Some(out) = self.execute_aggs(
                res,
                Some(zm),
                group_domain.as_ref(),
                filter,
                group_by,
                aggs,
                strategy,
            )?
            else {
                return Ok(None);
            };
            merged.bytes_accessed += out.bytes_accessed;
            merged.cache_hits += out.cache_hits;
            merged.cache_misses += out.cache_misses;
            merged.jit_compiled += out.jit_compiled;
            for (k, states) in out.groups {
                match merged.groups.get_mut(&k) {
                    Some(existing) => {
                        for (a, b) in existing.iter_mut().zip(states) {
                            a.merge(b);
                        }
                    }
                    None => {
                        merged.groups.insert(k, states);
                    }
                }
            }
        }
        Ok(Some(merged))
    }

    /// Phase 3 unified Tier 1 + Tier 2 aggregate executor on CUDA (ADR-0010).
    /// Returns `Ok(Some(out))` if executed on GPU, or `Ok(None)` if the `GROUP BY`
    /// shape requires CPU fallback (e.g. high-cardinality keys exceeding shared memory).
    pub(crate) fn execute_aggs(
        &mut self,
        res: &CudaResidentSegment,
        zone_map: Option<&SegmentZoneMap>,
        group_domain: Option<&GpuGroupDomain>,
        filter: Option<&Filter>,
        group_by: &[BoundGroupKey],
        aggs: &[AggPlanItem],
        strategy: Strategy,
    ) -> Result<Option<SegmentAggOutput>, String> {
        let mut bytes_accessed = 0usize;
        let mut hits = 0u64;
        let mut misses = 0u64;
        let mut jit_compiled = 0usize;

        let use_bsi = matches!(strategy, Strategy::Bsi | Strategy::BsiWithCache);
        let use_cache = !matches!(strategy, Strategy::RawFusedScan | Strategy::Bsi);
        let resolved_mask = self.resolve_filter_gpu(
            res,
            zone_map,
            filter,
            use_bsi,
            use_cache,
            &mut bytes_accessed,
            &mut hits,
            &mut misses,
        )?;

        if group_by.is_empty() {
            let needs_row_count = aggs.iter().any(|agg| {
                agg.kind == AggKind::Count
                    || (matches!(agg.kind, AggKind::Sum | AggKind::Avg)
                        && agg
                            .expr
                            .as_ref()
                            .and_then(|e| e.as_simple_column())
                            .is_some())
            });

            let mut materialized_mask: Option<Arc<CudaSlice<u64>>> = None;
            let row_count = if needs_row_count {
                match &resolved_mask {
                    GpuResolvedMask::All => res.num_rows as u64,
                    _ => {
                        let m = self.materialize_gpu_mask(res, &resolved_mask)?;
                        let c = self.gpu_popcount(m.as_ref(), res.num_words)?;
                        materialized_mask = Some(m);
                        c
                    }
                }
            } else {
                0
            };

            let mut simple_sums: HashMap<&str, u64> = HashMap::new();
            let mut states = Vec::with_capacity(aggs.len());
            for agg in aggs {
                let st = match agg.kind {
                    AggKind::Count => PartialAggState::Count(row_count),
                    _ => {
                        if let Some(col_name) = agg.expr.as_ref().and_then(|e| e.as_simple_column())
                        {
                            let mask_arc = match &materialized_mask {
                                Some(m) => Arc::clone(m),
                                None => {
                                    let m = self.materialize_gpu_mask(res, &resolved_mask)?;
                                    materialized_mask = Some(Arc::clone(&m));
                                    m
                                }
                            };
                            match agg.kind {
                                AggKind::Sum => {
                                    let s = if let Some(&cached) = simple_sums.get(col_name) {
                                        cached
                                    } else {
                                        let (s, sb) =
                                            self.gpu_masked_sum_bsi(res, col_name, mask_arc.as_ref())?;
                                        bytes_accessed += sb;
                                        simple_sums.insert(col_name, s);
                                        s
                                    };
                                    PartialAggState::Sum {
                                        sum: s as i64,
                                        count: row_count,
                                    }
                                }
                                AggKind::Avg => {
                                    let s = if let Some(&cached) = simple_sums.get(col_name) {
                                        cached
                                    } else {
                                        let (s, sb) =
                                            self.gpu_masked_sum_bsi(res, col_name, mask_arc.as_ref())?;
                                        bytes_accessed += sb;
                                        simple_sums.insert(col_name, s);
                                        s
                                    };
                                    PartialAggState::Avg {
                                        sum: i128::from(s as i64),
                                        count: row_count,
                                    }
                                }
                                AggKind::Min => {
                                    let (v, mb) = self.gpu_bsi_min_max(
                                        res,
                                        col_name,
                                        mask_arc.as_ref(),
                                        false,
                                    )?;
                                    bytes_accessed += mb;
                                    PartialAggState::Min(v.map(|x| x as i64))
                                }
                                AggKind::Max => {
                                    let (v, mb) = self.gpu_bsi_min_max(
                                        res,
                                        col_name,
                                        mask_arc.as_ref(),
                                        true,
                                    )?;
                                    bytes_accessed += mb;
                                    PartialAggState::Max(v.map(|x| x as i64))
                                }
                                AggKind::Count => unreachable!(),
                            }
                        } else if let Some(bound) = &agg.bound {
                            let (st, eb, compiled) =
                                self.gpu_jit_masked_agg(res, bound, &resolved_mask)?;
                            bytes_accessed += eb;
                            if compiled {
                                jit_compiled += 1;
                            }
                            st
                        } else {
                            return Err(format!("missing expression for aggregate '{}'", agg.alias));
                        }
                    }
                };
                states.push(st);
            }
            let mut groups = HashMap::with_capacity(1);
            groups.insert(Vec::new(), states);
            return Ok(Some(SegmentAggOutput {
                groups,
                bytes_accessed,
                cache_hits: hits,
                cache_misses: misses,
                jit_compiled,
            }));
        }

        // General zone-map perfect-hash multi-column GROUP BY via NVRTC JIT:
        // handles any 1..=N integer/bool key columns, arbitrary expressions, and
        // fused multi-bitmap AND in a single GPU pass whenever slots * (1 + U) <= 4096.
        let local_domain;
        let active_domain = if let Some(d) = group_domain {
            Some(d)
        } else if let Some(zm) = zone_map {
            local_domain =
                GpuGroupDomain::from_zone_maps(group_by, &[zm], SHARED_GROUP_MAX_WORDS);
            local_domain.as_ref()
        } else {
            None
        };

        if let Some(domain) = active_domain {
            if let Some((groups, gb, compiled)) =
                self.gpu_jit_grouped_agg(res, &resolved_mask, group_by, domain, aggs)?
            {
                bytes_accessed += gb;
                if compiled {
                    jit_compiled += 1;
                }
                return Ok(Some(SegmentAggOutput {
                    groups,
                    bytes_accessed,
                    cache_hits: hits,
                    cache_misses: misses,
                    jit_compiled,
                }));
            }
        }

        // Fallback Tier 1 single-column u8 GROUP BY when no zone map was supplied.
        if group_by.len() == 1 {
            if let Some(col_name) = group_by[0].as_simple_column() {
                let mask_arc = self.materialize_gpu_mask(res, &resolved_mask)?;
                if let Some((groups, gb)) =
                    self.gpu_grouped_agg_u8(res, mask_arc.as_ref(), col_name, aggs)?
                {
                    bytes_accessed += gb;
                    return Ok(Some(SegmentAggOutput {
                        groups,
                        bytes_accessed,
                        cache_hits: hits,
                        cache_misses: misses,
                        jit_compiled,
                    }));
                }
            }
        }

        // High-cardinality GPU global-memory hash GROUP BY (Phase 2).
        // Automatically enforces the VRAM scratch budget (`GPU_HASH_GROUP_MAX_BYTES`)
        // and falls back cleanly to CPU on overflow or budget exceedance.
        if let Some((groups, gb, compiled)) =
            self.gpu_jit_hash_grouped_agg(res, &resolved_mask, group_by, aggs)?
        {
            bytes_accessed += gb;
            if compiled {
                jit_compiled += 1;
            }
            return Ok(Some(SegmentAggOutput {
                groups,
                bytes_accessed,
                cache_hits: hits,
                cache_misses: misses,
                jit_compiled,
            }));
        }

        // Exceeded VRAM scratch budget or probe limit -> caller runs CPU fallback seamlessly.
        Ok(None)
    }

    fn gpu_bsi_min_max(
        &self,
        res: &CudaResidentSegment,
        col_name: &str,
        mask: &CudaSlice<u64>,
        is_max: bool,
    ) -> Result<(Option<u64>, usize), String> {
        if self.gpu_popcount(mask, res.num_words)? == 0 {
            return Ok((None, res.num_words * 8));
        }
        let (bsi, signed_bits) = match res.columns.get(col_name) {
            Some(CudaColumn::U8 { bsi: Some(b), .. })
            | Some(CudaColumn::U16 { bsi: Some(b), .. })
            | Some(CudaColumn::U32 { bsi: Some(b), .. })
            | Some(CudaColumn::U64 { bsi: Some(b), .. })
            | Some(CudaColumn::DictString { bsi: Some(b), .. }) => (b, None),
            Some(CudaColumn::I8 { bsi: Some(b), .. }) => (b, Some(8u32)),
            Some(CudaColumn::I16 { bsi: Some(b), .. }) => (b, Some(16u32)),
            Some(CudaColumn::I32 { bsi: Some(b), .. }) => (b, Some(32u32)),
            Some(CudaColumn::I64 { bsi: Some(b), .. }) => (b, Some(64u32)),
            _ => return Err(format!("missing BSI on GPU for MIN/MAX column '{col_name}'")),
        };

        let mut candidates = self
            .stream
            .clone_dtod(mask)
            .map_err(|e| format!("clone_dtod mask failed: {e}"))?;
        let want_one: i32 = if is_max { 1 } else { 0 };
        let num_words = res.num_words;
        let cfg = Self::grid_for_words(num_words);
        let f_any = self.func("bsi_slice_any");
        let f_narrow = self.func("bsi_slice_narrow");

        let mut result = 0u64;
        for k in (0..bsi.bit_width).rev() {
            let slice_view = bsi
                .slices_flat
                .slice(k * num_words..(k + 1) * num_words);
            let mut flag = self
                .stream
                .alloc_zeros::<u32>(1)
                .map_err(|e| format!("alloc flag failed: {e}"))?;
            let mut bld = self.stream.launch_builder(f_any);
            bld.arg(&candidates)
                .arg(&slice_view)
                .arg(&want_one)
                .arg(&mut flag)
                .arg(&num_words);
            unsafe { bld.launch(cfg) }.map_err(|e| format!("bsi_slice_any failed: {e}"))?;

            let host_flag = self
                .stream
                .clone_dtoh(&flag)
                .map_err(|e| format!("dtoh flag failed: {e}"))?;
            if host_flag[0] != 0 {
                if is_max {
                    result |= 1u64 << k;
                }
                let mut nbld = self.stream.launch_builder(f_narrow);
                nbld.arg(&mut candidates)
                    .arg(&slice_view)
                    .arg(&want_one)
                    .arg(&num_words);
                unsafe { nbld.launch(cfg) }
                    .map_err(|e| format!("bsi_slice_narrow failed: {e}"))?;
            } else if !is_max {
                result |= 1u64 << k;
            }
        }

        let decoded = match signed_bits {
            Some(bits) => crate::bsi::BitSlicedIndex::decode_signed(result, bits) as u64,
            None => result,
        };
        Ok((Some(decoded), res.num_words * 8 + bsi.byte_len))
    }

    fn launch_jit_masked_agg_into(
        &mut self,
        res: &CudaResidentSegment,
        bound: &BoundExpr,
        resolved_mask: &GpuResolvedMask,
        out_buf: &mut CudaSlice<i64>,
    ) -> Result<(usize, bool), String> {
        let num_masks = resolved_mask.num_masks();
        let (func, compiled) =
            self.jit_cache
                .get_or_compile(&self.ctx, &bound.shape, num_masks)?;
        let func = func.clone();

        let num_words = res.num_words;
        let num_rows = res.num_rows;
        let mut bytes_accessed = num_masks * num_words * 8;

        let mut bld = self.stream.launch_builder(&func);
        match resolved_mask {
            GpuResolvedMask::All => {
                bld.arg(&num_rows);
            }
            GpuResolvedMask::Single(m) => {
                bld.arg(m.as_ref()).arg(&num_words);
            }
            GpuResolvedMask::AndAll(ms) => {
                for m in ms {
                    bld.arg(m.as_ref());
                }
                bld.arg(&num_words);
            }
        }
        for name in &bound.col_names {
            match res.columns.get(name) {
                Some(CudaColumn::Bool { bitmap, byte_len }) => {
                    bytes_accessed += *byte_len;
                    bld.arg(bitmap.as_ref());
                }
                Some(CudaColumn::U8 { raw, raw_bytes, .. }) => {
                    bytes_accessed += *raw_bytes;
                    bld.arg(raw);
                }
                Some(CudaColumn::U16 { raw, raw_bytes, .. }) => {
                    bytes_accessed += *raw_bytes;
                    bld.arg(raw);
                }
                Some(CudaColumn::U32 { raw, raw_bytes, .. }) => {
                    bytes_accessed += *raw_bytes;
                    bld.arg(raw);
                }
                Some(CudaColumn::U64 { raw, raw_bytes, .. }) => {
                    bytes_accessed += *raw_bytes;
                    bld.arg(raw);
                }
                Some(CudaColumn::I8 { raw, raw_bytes, .. }) => {
                    bytes_accessed += *raw_bytes;
                    bld.arg(raw);
                }
                Some(CudaColumn::I16 { raw, raw_bytes, .. }) => {
                    bytes_accessed += *raw_bytes;
                    bld.arg(raw);
                }
                Some(CudaColumn::I32 { raw, raw_bytes, .. }) => {
                    bytes_accessed += *raw_bytes;
                    bld.arg(raw);
                }
                Some(CudaColumn::I64 { raw, raw_bytes, .. }) => {
                    bytes_accessed += *raw_bytes;
                    bld.arg(raw);
                }
                Some(CudaColumn::DictString {
                    codes, raw_bytes, ..
                }) => {
                    bytes_accessed += *raw_bytes;
                    match codes {
                        CudaDictCodes::U8(raw) => {
                            bld.arg(raw);
                        }
                        CudaDictCodes::U16(raw) => {
                            bld.arg(raw);
                        }
                        CudaDictCodes::U32(raw) => {
                            bld.arg(raw);
                        }
                    }
                }
                None => return Err(format!("missing column '{name}' on GPU for Tier 2 JIT")),
            }
        }
        for k in &bound.consts {
            bld.arg(k);
        }
        bld.arg(out_buf);

        let work_items = if num_masks == 0 { num_rows } else { num_words };
        let cfg = LaunchConfig {
            grid_dim: (
                work_items.div_ceil(BLOCK_SIZE as usize).min(1024).max(1) as u32,
                1,
                1,
            ),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { bld.launch(cfg) }
            .map_err(|e| format!("Tier 2 jit_masked_agg launch failed: {e}"))?;
        Ok((bytes_accessed, compiled))
    }

    fn gpu_jit_masked_agg(
        &mut self,
        res: &CudaResidentSegment,
        bound: &BoundExpr,
        resolved_mask: &GpuResolvedMask,
    ) -> Result<(PartialAggState, usize, bool), String> {
        let init_acc: i64 = match bound.shape.agg_kind {
            AggKind::Min => i64::MAX,
            AggKind::Max => i64::MIN,
            _ => 0,
        };
        let mut out_buf = self
            .stream
            .clone_htod(&[init_acc, 0i64])
            .map_err(|e| format!("htod out_buf failed: {e}"))?;

        let (bytes_accessed, compiled) =
            self.launch_jit_masked_agg_into(res, bound, resolved_mask, &mut out_buf)?;

        let host = self
            .stream
            .clone_dtoh(&out_buf)
            .map_err(|e| format!("dtoh out_buf failed: {e}"))?;
        let acc = host[0];
        let cnt = host[1] as u64;

        let state = match bound.shape.agg_kind {
            AggKind::Count => PartialAggState::Count(cnt),
            AggKind::Sum => PartialAggState::Sum {
                sum: acc,
                count: cnt,
            },
            AggKind::Avg => PartialAggState::Avg {
                sum: i128::from(acc),
                count: cnt,
            },
            AggKind::Min => PartialAggState::Min(if cnt > 0 { Some(acc) } else { None }),
            AggKind::Max => PartialAggState::Max(if cnt > 0 { Some(acc) } else { None }),
        };
        Ok((state, bytes_accessed, compiled))
    }

    fn launch_jit_grouped_agg_into(
        &mut self,
        res: &CudaResidentSegment,
        resolved_mask: &GpuResolvedMask,
        domain: &GpuGroupDomain,
        plan: &PreparedGroupedJitPlan,
        out_buf: &mut CudaSlice<i64>,
    ) -> Result<(usize, bool), String> {
        let shape = plan.shape_for(resolved_mask.num_masks(), domain.total_slots);
        let (func, compiled) = self.jit_cache.get_or_compile_grouped(&self.ctx, &shape)?;
        let func = func.clone();

        let num_rows = res.num_rows;
        let mut bytes_accessed = resolved_mask.num_masks() * res.num_words * 8;

        let mut bld = self.stream.launch_builder(&func);
        match resolved_mask {
            GpuResolvedMask::All => {}
            GpuResolvedMask::Single(m) => {
                bld.arg(m.as_ref());
            }
            GpuResolvedMask::AndAll(ms) => {
                for m in ms {
                    bld.arg(m.as_ref());
                }
            }
        }
        bld.arg(&num_rows);

        for i in 0..domain.mins.len() {
            bld.arg(&domain.mins[i]);
            bld.arg(&domain.strides[i]);
        }
        for name in &plan.col_names {
            match res.columns.get(name) {
                Some(CudaColumn::Bool { bitmap, byte_len }) => {
                    bytes_accessed += *byte_len;
                    bld.arg(bitmap.as_ref());
                }
                Some(CudaColumn::U8 { raw, raw_bytes, .. }) => {
                    bytes_accessed += *raw_bytes;
                    bld.arg(raw);
                }
                Some(CudaColumn::U16 { raw, raw_bytes, .. }) => {
                    bytes_accessed += *raw_bytes;
                    bld.arg(raw);
                }
                Some(CudaColumn::U32 { raw, raw_bytes, .. }) => {
                    bytes_accessed += *raw_bytes;
                    bld.arg(raw);
                }
                Some(CudaColumn::U64 { raw, raw_bytes, .. }) => {
                    bytes_accessed += *raw_bytes;
                    bld.arg(raw);
                }
                Some(CudaColumn::I8 { raw, raw_bytes, .. }) => {
                    bytes_accessed += *raw_bytes;
                    bld.arg(raw);
                }
                Some(CudaColumn::I16 { raw, raw_bytes, .. }) => {
                    bytes_accessed += *raw_bytes;
                    bld.arg(raw);
                }
                Some(CudaColumn::I32 { raw, raw_bytes, .. }) => {
                    bytes_accessed += *raw_bytes;
                    bld.arg(raw);
                }
                Some(CudaColumn::I64 { raw, raw_bytes, .. }) => {
                    bytes_accessed += *raw_bytes;
                    bld.arg(raw);
                }
                Some(CudaColumn::DictString {
                    codes, raw_bytes, ..
                }) => {
                    bytes_accessed += *raw_bytes;
                    match codes {
                        CudaDictCodes::U8(raw) => {
                            bld.arg(raw);
                        }
                        CudaDictCodes::U16(raw) => {
                            bld.arg(raw);
                        }
                        CudaDictCodes::U32(raw) => {
                            bld.arg(raw);
                        }
                    }
                }
                None => return Err(format!("missing column '{name}' on GPU")),
            }
        }
        for k in &plan.consts {
            bld.arg(k);
        }
        bld.arg(out_buf);

        let cfg = if shape.uses_register_mode() {
            LaunchConfig {
                grid_dim: (num_rows.div_ceil(128).min(512).max(1) as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            }
        } else {
            LaunchConfig {
                grid_dim: (
                    num_rows.div_ceil(BLOCK_SIZE as usize).min(512).max(1) as u32,
                    1,
                    1,
                ),
                block_dim: (BLOCK_SIZE, 1, 1),
                shared_mem_bytes: 0,
            }
        };
        unsafe { bld.launch(cfg) }
            .map_err(|e| format!("Tier 2 jit_grouped_agg launch failed: {e}"))?;
        Ok((bytes_accessed, compiled))
    }

    fn gpu_jit_grouped_agg(
        &mut self,
        res: &CudaResidentSegment,
        resolved_mask: &GpuResolvedMask,
        group_by: &[BoundGroupKey],
        domain: &GpuGroupDomain,
        aggs: &[AggPlanItem],
    ) -> Result<Option<(HashMap<Vec<i64>, Vec<PartialAggState>>, usize, bool)>, String> {
        let Some(plan) = PreparedGroupedJitPlan::build(res, group_by, aggs)? else {
            return Ok(None);
        };
        if plan.total_acc_words(domain.total_slots) > SHARED_GROUP_MAX_WORDS {
            return Ok(None);
        }
        let mut out_buf = plan.alloc_out_buf(&self.stream, domain.total_slots)?;
        let (bytes_accessed, compiled) =
            self.launch_jit_grouped_agg_into(res, resolved_mask, domain, &plan, &mut out_buf)?;
        let host = self
            .stream
            .clone_dtoh(&out_buf)
            .map_err(|e| format!("dtoh grouped out_buf failed: {e}"))?;
        let groups = plan.decode_out_buf(&host, domain);
        Ok(Some((groups, bytes_accessed, compiled)))
    }

    fn gpu_jit_hash_grouped_agg(
        &mut self,
        res: &CudaResidentSegment,
        resolved_mask: &GpuResolvedMask,
        group_by: &[BoundGroupKey],
        aggs: &[AggPlanItem],
    ) -> Result<Option<(HashMap<Vec<i64>, Vec<PartialAggState>>, usize, bool)>, String> {
        let Some(plan) = PreparedGroupedJitPlan::build(res, group_by, aggs)? else {
            return Ok(None);
        };
        let num_keys = plan.key_exprs.len();
        if num_keys == 0 {
            return Ok(None);
        }

        let shape = plan.hash_shape_for(resolved_mask.num_masks());
        let (func, compiled) = self
            .jit_cache
            .get_or_compile_hash_grouped(&self.ctx, &shape)?;
        let func = func.clone();

        // Start with a conservative power-of-two capacity (`next_power_of_two(num_rows.min(65536) * 2)`)
        // and double on overflow up to the VRAM scratch budget (`GPU_HASH_GROUP_MAX_BYTES`).
        let mut cap = res.num_rows.clamp(1_024, 262_144).next_power_of_two() * 2;
        if plan.hash_table_bytes(cap) > GPU_HASH_GROUP_MAX_BYTES {
            cap = 65_536;
            if plan.hash_table_bytes(cap) > GPU_HASH_GROUP_MAX_BYTES {
                return Ok(None);
            }
        }

        let num_rows = res.num_rows;
        let num_aggs = plan.unique_aggs.len().max(1);

        loop {
            if plan.hash_table_bytes(cap) > GPU_HASH_GROUP_MAX_BYTES {
                return Ok(None);
            }
            let stride = if num_keys == 1 { cap + 1 } else { cap };
            let mut ht_state: CudaSlice<u32> = self
                .stream
                .alloc_zeros(if num_keys == 1 { 1 } else { cap })
                .map_err(|e| format!("alloc ht_state failed: {e}"))?;
            let mut ht_keys: CudaSlice<i64> = if num_keys == 1 {
                let init = vec![GPU_HASH_EMPTY_KEY; cap];
                self.stream
                    .clone_htod(&init)
                    .map_err(|e| format!("htod ht_keys failed: {e}"))?
            } else {
                self.stream
                    .alloc_zeros(cap * num_keys)
                    .map_err(|e| format!("alloc ht_keys failed: {e}"))?
            };
            let mut ht_cnt: CudaSlice<u64> = self
                .stream
                .alloc_zeros(stride)
                .map_err(|e| format!("alloc ht_cnt failed: {e}"))?;
            let mut ht_aggs: CudaSlice<i64> = {
                let mut init = vec![0i64; num_aggs * stride];
                for (a, u) in plan.unique_aggs.iter().enumerate() {
                    let v = match u.kind {
                        GroupedAggOpKind::Sum => 0i64,
                        GroupedAggOpKind::Min => i64::MAX,
                        GroupedAggOpKind::Max => i64::MIN,
                    };
                    if v != 0 {
                        init[a * stride..(a + 1) * stride].fill(v);
                    }
                }
                self.stream
                    .clone_htod(&init)
                    .map_err(|e| format!("htod ht_aggs failed: {e}"))?
            };
            let mut overflow_flag: CudaSlice<u32> = self
                .stream
                .alloc_zeros(1)
                .map_err(|e| format!("alloc overflow_flag failed: {e}"))?;

            let mut bytes_accessed = resolved_mask.num_masks() * res.num_words * 8;
            let ht_cap_u32 = u32::try_from(cap).map_err(|_| "ht_cap overflow".to_string())?;

            let mut bld = self.stream.launch_builder(&func);
            match resolved_mask {
                GpuResolvedMask::All => {}
                GpuResolvedMask::Single(m) => {
                    bld.arg(m.as_ref());
                }
                GpuResolvedMask::AndAll(ms) => {
                    for m in ms {
                        bld.arg(m.as_ref());
                    }
                }
            }
            bld.arg(&num_rows);
            for name in &plan.col_names {
                match res.columns.get(name) {
                    Some(CudaColumn::Bool { bitmap, byte_len }) => {
                        bytes_accessed += *byte_len;
                        bld.arg(bitmap.as_ref());
                    }
                    Some(CudaColumn::U8 { raw, raw_bytes, .. }) => {
                        bytes_accessed += *raw_bytes;
                        bld.arg(raw);
                    }
                    Some(CudaColumn::U16 { raw, raw_bytes, .. }) => {
                        bytes_accessed += *raw_bytes;
                        bld.arg(raw);
                    }
                    Some(CudaColumn::U32 { raw, raw_bytes, .. }) => {
                        bytes_accessed += *raw_bytes;
                        bld.arg(raw);
                    }
                    Some(CudaColumn::U64 { raw, raw_bytes, .. }) => {
                        bytes_accessed += *raw_bytes;
                        bld.arg(raw);
                    }
                    Some(CudaColumn::I8 { raw, raw_bytes, .. }) => {
                        bytes_accessed += *raw_bytes;
                        bld.arg(raw);
                    }
                    Some(CudaColumn::I16 { raw, raw_bytes, .. }) => {
                        bytes_accessed += *raw_bytes;
                        bld.arg(raw);
                    }
                    Some(CudaColumn::I32 { raw, raw_bytes, .. }) => {
                        bytes_accessed += *raw_bytes;
                        bld.arg(raw);
                    }
                    Some(CudaColumn::I64 { raw, raw_bytes, .. }) => {
                        bytes_accessed += *raw_bytes;
                        bld.arg(raw);
                    }
                    Some(CudaColumn::DictString {
                        codes, raw_bytes, ..
                    }) => {
                        bytes_accessed += *raw_bytes;
                        match codes {
                            CudaDictCodes::U8(raw) => {
                                bld.arg(raw);
                            }
                            CudaDictCodes::U16(raw) => {
                                bld.arg(raw);
                            }
                            CudaDictCodes::U32(raw) => {
                                bld.arg(raw);
                            }
                        }
                    }
                    None => return Err(format!("missing column '{name}' on GPU")),
                }
            }
            for k in &plan.consts {
                bld.arg(k);
            }
            bld.arg(&ht_cap_u32);
            bld.arg(&mut ht_state);
            bld.arg(&mut ht_keys);
            bld.arg(&mut ht_cnt);
            bld.arg(&mut ht_aggs);
            bld.arg(&mut overflow_flag);

            let cfg = LaunchConfig {
                grid_dim: (
                    num_rows.div_ceil(BLOCK_SIZE as usize).min(1024).max(1) as u32,
                    1,
                    1,
                ),
                block_dim: (BLOCK_SIZE, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe { bld.launch(cfg) }
                .map_err(|e| format!("Tier 2 jit_hash_grouped_agg launch failed: {e}"))?;

            let ovf = self
                .stream
                .clone_dtoh(&overflow_flag)
                .map_err(|e| format!("dtoh overflow_flag failed: {e}"))?;
            if ovf[0] != 0 {
                let next_cap = cap.saturating_mul(2);
                if next_cap == cap || plan.hash_table_bytes(next_cap) > GPU_HASH_GROUP_MAX_BYTES {
                    return Ok(None);
                }
                cap = next_cap;
                continue;
            }

            let host_keys = self
                .stream
                .clone_dtoh(&ht_keys)
                .map_err(|e| format!("dtoh ht_keys failed: {e}"))?;
            let host_cnt = self
                .stream
                .clone_dtoh(&ht_cnt)
                .map_err(|e| format!("dtoh ht_cnt failed: {e}"))?;
            let host_aggs = self
                .stream
                .clone_dtoh(&ht_aggs)
                .map_err(|e| format!("dtoh ht_aggs failed: {e}"))?;

            let groups = plan.decode_hash_out(cap, &host_keys, &host_cnt, &host_aggs);
            return Ok(Some((groups, bytes_accessed, compiled)));
        }
    }

    fn gpu_grouped_agg_u8(
        &self,
        res: &CudaResidentSegment,
        mask: &CudaSlice<u64>,
        group_col: &str,
        aggs: &[AggPlanItem],
    ) -> Result<Option<(HashMap<Vec<i64>, Vec<PartialAggState>>, usize)>, String> {
        let (key_raw, key_bytes) = match res.columns.get(group_col) {
            Some(CudaColumn::U8 { raw, raw_bytes, .. }) => (raw, *raw_bytes),
            _ => return Ok(None),
        };
        // Only handle simple column aggregates in Tier 1 grouped kernel.
        for agg in aggs {
            if agg.kind != AggKind::Count {
                let Some(cn) = agg.expr.as_ref().and_then(|e| e.as_simple_column()) else {
                    return Ok(None);
                };
                if !matches!(
                    res.columns.get(cn),
                    Some(CudaColumn::U8 { .. } | CudaColumn::U16 { .. } | CudaColumn::U32 { .. })
                ) {
                    return Ok(None);
                }
            }
        }

        let num_words = res.num_words;
        let cfg = LaunchConfig {
            grid_dim: (num_words.div_ceil(BLOCK_SIZE as usize).min(512).max(1) as u32, 1, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut bytes_accessed = num_words * 8 + key_bytes;

        // Deduplicate per-column GPU grouped scans (e.g. SUM(income), AVG(income), MIN(income), MAX(income)
        // on the same column run only ONE kernel!).
        struct ColGroupStats {
            cnt: Vec<u64>,
            sum: Vec<u64>,
            min: Vec<u64>,
            max: Vec<u64>,
        }
        let mut col_stats: HashMap<String, ColGroupStats> = HashMap::new();
        let mut count_only: Option<Vec<u64>> = None;

        for agg in aggs {
            if agg.kind == AggKind::Count {
                if count_only.is_none() {
                    let mut out_cnt = self
                        .stream
                        .alloc_zeros::<u64>(256)
                        .map_err(|e| format!("alloc group cnt failed: {e}"))?;
                    let f = self.func("grouped_agg_u8_count");
                    let mut bld = self.stream.launch_builder(f);
                    bld.arg(mask).arg(key_raw).arg(&mut out_cnt).arg(&num_words);
                    unsafe { bld.launch(cfg) }
                        .map_err(|e| format!("grouped_agg_u8_count failed: {e}"))?;
                    count_only = Some(
                        self.stream
                            .clone_dtoh(&out_cnt)
                            .map_err(|e| format!("dtoh group cnt failed: {e}"))?,
                    );
                }
            } else if let Some(cn) = agg.expr.as_ref().and_then(|e| e.as_simple_column()) {
                if !col_stats.contains_key(cn) {
                    let mut out_cnt = self
                        .stream
                        .alloc_zeros::<u64>(256)
                        .map_err(|e| format!("alloc group cnt failed: {e}"))?;
                    let mut out_sum = self
                        .stream
                        .alloc_zeros::<u64>(256)
                        .map_err(|e| format!("alloc group sum failed: {e}"))?;
                    let mut out_min = self
                        .stream
                        .clone_htod(&vec![u64::MAX; 256])
                        .map_err(|e| format!("htod group min failed: {e}"))?;
                    let mut out_max = self
                        .stream
                        .alloc_zeros::<u64>(256)
                        .map_err(|e| format!("alloc group max failed: {e}"))?;

                    match res.columns.get(cn) {
                        Some(CudaColumn::U8 { raw, raw_bytes, .. }) => {
                            bytes_accessed += *raw_bytes;
                            let f = self.func("grouped_agg_u8_u8");
                            let mut bld = self.stream.launch_builder(f);
                            bld.arg(mask)
                                .arg(key_raw)
                                .arg(raw)
                                .arg(&mut out_cnt)
                                .arg(&mut out_sum)
                                .arg(&mut out_min)
                                .arg(&mut out_max)
                                .arg(&num_words);
                            unsafe { bld.launch(cfg) }
                                .map_err(|e| format!("grouped_agg_u8_u8 failed: {e}"))?;
                        }
                        Some(CudaColumn::U16 { raw, raw_bytes, .. }) => {
                            bytes_accessed += *raw_bytes;
                            let f = self.func("grouped_agg_u8_u16");
                            let mut bld = self.stream.launch_builder(f);
                            bld.arg(mask)
                                .arg(key_raw)
                                .arg(raw)
                                .arg(&mut out_cnt)
                                .arg(&mut out_sum)
                                .arg(&mut out_min)
                                .arg(&mut out_max)
                                .arg(&num_words);
                            unsafe { bld.launch(cfg) }
                                .map_err(|e| format!("grouped_agg_u8_u16 failed: {e}"))?;
                        }
                        Some(CudaColumn::U32 { raw, raw_bytes, .. }) => {
                            bytes_accessed += *raw_bytes;
                            let f = self.func("grouped_agg_u8_u32");
                            let mut bld = self.stream.launch_builder(f);
                            bld.arg(mask)
                                .arg(key_raw)
                                .arg(raw)
                                .arg(&mut out_cnt)
                                .arg(&mut out_sum)
                                .arg(&mut out_min)
                                .arg(&mut out_max)
                                .arg(&num_words);
                            unsafe { bld.launch(cfg) }
                                .map_err(|e| format!("grouped_agg_u8_u32 failed: {e}"))?;
                        }
                        _ => return Ok(None),
                    }

                    let cnt = self
                        .stream
                        .clone_dtoh(&out_cnt)
                        .map_err(|e| format!("dtoh group cnt failed: {e}"))?;
                    let sum = self
                        .stream
                        .clone_dtoh(&out_sum)
                        .map_err(|e| format!("dtoh group sum failed: {e}"))?;
                    let min = self
                        .stream
                        .clone_dtoh(&out_min)
                        .map_err(|e| format!("dtoh group min failed: {e}"))?;
                    let max = self
                        .stream
                        .clone_dtoh(&out_max)
                        .map_err(|e| format!("dtoh group max failed: {e}"))?;
                    col_stats.insert(cn.to_string(), ColGroupStats { cnt, sum, min, max });
                }
            }
        }

        // Determine active groups from any computed count vector.
        let mut groups: HashMap<Vec<i64>, Vec<PartialAggState>> = HashMap::new();
        for g in 0..256usize {
            let active = count_only
                .as_ref()
                .map(|v| v[g] > 0)
                .or_else(|| col_stats.values().next().map(|s| s.cnt[g] > 0))
                .unwrap_or(false);
            if !active {
                continue;
            }
            let mut states = Vec::with_capacity(aggs.len());
            for agg in aggs {
                let st = match agg.kind {
                    AggKind::Count => {
                        let c = count_only
                            .as_ref()
                            .map(|v| v[g])
                            .unwrap_or_else(|| col_stats.values().next().map(|s| s.cnt[g]).unwrap_or(0));
                        PartialAggState::Count(c)
                    }
                    _ => {
                        let cn = agg.expr.as_ref().unwrap().as_simple_column().unwrap();
                        let s = &col_stats[cn];
                        match agg.kind {
                            AggKind::Sum => PartialAggState::Sum {
                                sum: s.sum[g] as i64,
                                count: s.cnt[g],
                            },
                            AggKind::Avg => PartialAggState::Avg {
                                sum: i128::from(s.sum[g] as i64),
                                count: s.cnt[g],
                            },
                            AggKind::Min => PartialAggState::Min(Some(s.min[g] as i64)),
                            AggKind::Max => PartialAggState::Max(Some(s.max[g] as i64)),
                            AggKind::Count => unreachable!(),
                        }
                    }
                };
                states.push(st);
            }
            groups.insert(vec![g as i64], states);
        }

        Ok(Some((groups, bytes_accessed)))
    }
}

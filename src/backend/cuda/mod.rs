use crate::backend::{ExecutionBackend, ExecutionResult, Strategy};
use crate::bitmap::Bitmap;
use crate::cache::{BitmapCache, CacheKey, CachePolicy, CacheStats};
use crate::query::{Aggregation, CompareOp, Filter, Predicate, Query};
use crate::segment::{ColumnData, Segment};
use crate::tpch::{TpchQ1Group, TpchQ1Result, DATE_1994_01_01, DATE_1995_01_01, DATE_1998_09_02};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtrMut, LaunchConfig,
    PushKernelArg,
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
    "eval_u32_to_bitmap",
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
];

pub struct CudaBsi {
    pub bit_width: usize,
    /// Contiguous `[bit_width * num_words]` device buffer.
    pub slices_flat: CudaSlice<u64>,
    pub byte_len: usize,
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
}

pub struct CudaResidentSegment {
    pub id: u64,
    pub num_rows: usize,
    pub num_words: usize,
    pub columns: BTreeMap<String, CudaColumn>,
    pub vram_bytes: usize,
}

pub struct CudaBackend {
    _ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    _module: Arc<CudaModule>,
    funcs: HashMap<&'static str, CudaFunction>,
    cache: BitmapCache<Arc<CudaSlice<u64>>>,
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
            _ctx: ctx,
            stream,
            _module: module,
            funcs,
            cache: BitmapCache::new(policy),
        })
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
                    _ => Err(format!("missing int column on GPU: {column}")),
                }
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
            } => {
                let bsi = match res.columns.get(column) {
                    Some(CudaColumn::U8 { bsi: Some(b), .. })
                    | Some(CudaColumn::U16 { bsi: Some(b), .. })
                    | Some(CudaColumn::U32 { bsi: Some(b), .. }) => b,
                    _ => return Err(format!("missing BSI on GPU for column: {column}")),
                };
                let bm = self.gpu_bsi_eval(bsi, *op, *value, *high, res.num_rows, res.num_words)?;
                Ok((bm, bsi.byte_len))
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
        let bsi = match res.columns.get(col_name) {
            Some(CudaColumn::U8 { bsi: Some(b), .. })
            | Some(CudaColumn::U16 { bsi: Some(b), .. })
            | Some(CudaColumn::U32 { bsi: Some(b), .. }) => b,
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
        Ok((
            self.read_u64_scalar(&out)?,
            res.num_words * 8 + bsi.byte_len,
        ))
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
        let num_words = Bitmap::word_count_for(segment.num_rows);
        let mut columns = BTreeMap::new();
        let mut vram_bytes = 0usize;

        let upload_bsi = |bsi: &crate::bsi::BitSlicedIndex| -> Result<CudaBsi, String> {
            let mut flat = Vec::with_capacity(bsi.bit_width() * num_words);
            for s in bsi.slices() {
                flat.extend_from_slice(s.words());
            }
            let byte_len = flat.len() * 8;
            let slices_flat = self
                .stream
                .clone_htod(&flat)
                .map_err(|e| format!("htod BSI failed: {e}"))?;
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
                        .map_err(|e| format!("htod bool {name} failed: {e}"))?;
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
                        .map_err(|e| format!("htod u8 {name} failed: {e}"))?;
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
                                    .map_err(|e| format!("htod eq bitmap failed: {e}"))?;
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
                        .map_err(|e| format!("htod u16 {name} failed: {e}"))?;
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
                        .map_err(|e| format!("htod u32 {name} failed: {e}"))?;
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
            };
            columns.insert(name.clone(), gpu_col);
        }

        self.stream
            .synchronize()
            .map_err(|e| format!("CUDA synchronize after load_segment failed: {e}"))?;

        Ok(CudaResidentSegment {
            id: segment.id,
            num_rows: segment.num_rows,
            num_words,
            columns,
            vram_bytes,
        })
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

use crate::backend::{ExecutionBackend, ExecutionResult, Strategy};
use crate::bitmap::Bitmap;
use crate::cache::{BitmapCache, CacheKey, CachePolicy, CacheStats};
use crate::query::{Aggregation, CompareOp, Filter, Predicate, Query};
use crate::segment::{ColumnData, Segment};
use cudarc::driver::{CudaDevice, CudaSlice, DevicePtr, DevicePtrMut, LaunchAsync, LaunchConfig};
use cudarc::nvrtc::compile_ptx;
use std::collections::BTreeMap;
use std::sync::Arc;

const KERNEL_SRC: &str = include_str!("kernels.cu");
const MODULE_NAME: &str = "immutabledb_kernels";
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
    dev: Arc<CudaDevice>,
    cache: BitmapCache<Arc<CudaSlice<u64>>>,
}

impl CudaBackend {
    pub fn new(device_ordinal: usize, policy: CachePolicy) -> Result<Self, String> {
        let dev = CudaDevice::new(device_ordinal)
            .map_err(|e| format!("failed to initialize CUDA device {device_ordinal}: {e}"))?;
        let ptx = compile_ptx(KERNEL_SRC)
            .map_err(|e| format!("NVRTC failed to compile kernels.cu: {e}"))?;
        dev.load_ptx(ptx, MODULE_NAME, KERNEL_NAMES)
            .map_err(|e| format!("failed to load PTX module: {e}"))?;
        Ok(Self {
            dev,
            cache: BitmapCache::new(policy),
        })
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
        self.dev
            .alloc_zeros::<u64>(num_words)
            .map_err(|e| format!("CUDA alloc_zeros bitmap failed: {e}"))
    }

    fn read_u64_scalar(&self, dev_scalar: &CudaSlice<u64>) -> Result<u64, String> {
        let host = self
            .dev
            .dtoh_sync_copy(dev_scalar)
            .map_err(|e| format!("CUDA dtoh_sync_copy failed: {e}"))?;
        Ok(host[0])
    }

    fn gpu_and(
        &self,
        a: &CudaSlice<u64>,
        b: &CudaSlice<u64>,
        num_words: usize,
    ) -> Result<CudaSlice<u64>, String> {
        let mut out = self.alloc_zero_bitmap(num_words)?;
        let f = self.dev.get_func(MODULE_NAME, "bitmap_and").unwrap();
        unsafe { f.launch(Self::grid_for_words(num_words), (a, b, &mut out, num_words)) }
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
        let f = self.dev.get_func(MODULE_NAME, "bitmap_or").unwrap();
        unsafe { f.launch(Self::grid_for_words(num_words), (a, b, &mut out, num_words)) }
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
        let f = self.dev.get_func(MODULE_NAME, "bitmap_and_not").unwrap();
        unsafe { f.launch(Self::grid_for_words(num_words), (a, b, &mut out, num_words)) }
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
        let f = self.dev.get_func(MODULE_NAME, "bitmap_not").unwrap();
        let tail_mask = Bitmap::tail_mask(num_rows);
        unsafe {
            f.launch(
                Self::grid_for_words(num_words),
                (a, &mut out, num_words, tail_mask),
            )
        }
        .map_err(|e| format!("bitmap_not launch failed: {e}"))?;
        Ok(out)
    }

    fn gpu_popcount(&self, a: &CudaSlice<u64>, num_words: usize) -> Result<u64, String> {
        let mut out = self
            .dev
            .alloc_zeros::<u64>(1)
            .map_err(|e| format!("alloc scalar failed: {e}"))?;
        let f = self.dev.get_func(MODULE_NAME, "bitmap_popcount").unwrap();
        unsafe { f.launch(Self::grid_for_words(num_words), (a, &mut out, num_words)) }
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
            .dev
            .alloc_zeros::<u64>(1)
            .map_err(|e| format!("alloc scalar failed: {e}"))?;
        let f = self
            .dev
            .get_func(MODULE_NAME, "bitmap_and3_popcount")
            .unwrap();
        unsafe {
            f.launch(
                Self::grid_for_words(num_words),
                (a, b, c, &mut out, num_words),
            )
        }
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
                            .dev
                            .dtod_sync_copy(bitmap.as_ref())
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
                let out_ptr = *out.device_ptr_mut();
                let op_i = Self::op_code(*op);
                let hi = high.unwrap_or(*value);
                match res.columns.get(column) {
                    Some(CudaColumn::U8 { raw, raw_bytes, .. }) => {
                        let f = self.dev.get_func(MODULE_NAME, "eval_u8_to_bitmap").unwrap();
                        unsafe {
                            f.launch(
                                Self::grid_for_rows(res.num_rows),
                                (raw, op_i, *value, hi, out_ptr, res.num_rows),
                            )
                        }
                        .map_err(|e| format!("eval_u8_to_bitmap failed: {e}"))?;
                        Ok((out, *raw_bytes))
                    }
                    Some(CudaColumn::U32 { raw, raw_bytes, .. }) => {
                        let f = self
                            .dev
                            .get_func(MODULE_NAME, "eval_u32_to_bitmap")
                            .unwrap();
                        unsafe {
                            f.launch(
                                Self::grid_for_rows(res.num_rows),
                                (raw, op_i, *value, hi, out_ptr, res.num_rows),
                            )
                        }
                        .map_err(|e| format!("eval_u32_to_bitmap failed: {e}"))?;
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
        let low_bit = threshold.trailing_zeros() as i32;
        let tail_mask = Bitmap::tail_mask(num_rows);
        let f = self.dev.get_func(MODULE_NAME, "bsi_gte").unwrap();
        unsafe {
            f.launch(
                Self::grid_for_words(num_words),
                (
                    &bsi.slices_flat,
                    bsi.bit_width as i32,
                    low_bit,
                    threshold,
                    &mut out,
                    num_words,
                    tail_mask,
                ),
            )
        }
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
                let tail_mask = Bitmap::tail_mask(num_rows);
                let f = self.dev.get_func(MODULE_NAME, "bsi_eq").unwrap();
                unsafe {
                    f.launch(
                        Self::grid_for_words(num_words),
                        (
                            &bsi.slices_flat,
                            bsi.bit_width as i32,
                            value,
                            &mut out,
                            num_words,
                            tail_mask,
                        ),
                    )
                }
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
            .dev
            .alloc_zeros::<u64>(1)
            .map_err(|e| format!("alloc scalar failed: {e}"))?;
        let mask_bytes = res.num_words * 8;
        match res.columns.get(col_name) {
            Some(CudaColumn::U32 { raw, raw_bytes, .. }) => {
                let f = self.dev.get_func(MODULE_NAME, "masked_sum_u32").unwrap();
                unsafe {
                    f.launch(
                        Self::grid_for_words(res.num_rows.min(65_535 * BLOCK_SIZE as usize)),
                        (raw, mask, &mut out, res.num_rows),
                    )
                }
                .map_err(|e| format!("masked_sum_u32 failed: {e}"))?;
                Ok((self.read_u64_scalar(&out)?, mask_bytes + *raw_bytes))
            }
            Some(CudaColumn::U8 { raw, raw_bytes, .. }) => {
                let f = self.dev.get_func(MODULE_NAME, "masked_sum_u8").unwrap();
                unsafe {
                    f.launch(
                        Self::grid_for_words(res.num_rows.min(65_535 * BLOCK_SIZE as usize)),
                        (raw, mask, &mut out, res.num_rows),
                    )
                }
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
            | Some(CudaColumn::U32 { bsi: Some(b), .. }) => b,
            _ => return Err(format!("missing BSI for sum column on GPU: {col_name}")),
        };
        let mut out = self
            .dev
            .alloc_zeros::<u64>(1)
            .map_err(|e| format!("alloc scalar failed: {e}"))?;
        let f = self.dev.get_func(MODULE_NAME, "bsi_sum_masked").unwrap();
        unsafe {
            f.launch(
                Self::grid_for_words(res.num_words),
                (
                    &bsi.slices_flat,
                    bsi.bit_width as i32,
                    mask,
                    &mut out,
                    res.num_words,
                ),
            )
        }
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
                if let Aggregation::Count = query.agg {
                    if bool_preds[0].1 && bool_preds[1].1 {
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
                }
            }
        }

        let admit = persist_cache && self.cache.record_miss_and_should_admit(&key);
        let mut persist_buf = if admit {
            Some(self.alloc_zero_bitmap(res.num_words)?)
        } else {
            None
        };
        let persist_ptr: u64 = persist_buf
            .as_mut()
            .map(|b| *b.device_ptr_mut())
            .unwrap_or(0);

        let mut out_scalar = self
            .dev
            .alloc_zeros::<u64>(1)
            .map_err(|e| format!("alloc scalar failed: {e}"))?;
        let mut bytes_accessed = *u8_bytes + *b1_bytes + *b2_bytes;
        if admit {
            bytes_accessed += bitmap_bytes;
        }

        match &query.agg {
            Aggregation::Count => {
                let f = self
                    .dev
                    .get_func(MODULE_NAME, "fused_scan_u8_bool2_count")
                    .unwrap();
                unsafe {
                    f.launch(
                        Self::grid_for_rows(res.num_rows),
                        (
                            u8_raw,
                            Self::op_code(*op),
                            *value,
                            high.unwrap_or(*value),
                            b1.as_ref(),
                            bool_preds[0].1 as i32,
                            b2.as_ref(),
                            bool_preds[1].1 as i32,
                            persist_ptr,
                            &mut out_scalar,
                            res.num_rows,
                        ),
                    )
                }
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
                let f = self
                    .dev
                    .get_func(MODULE_NAME, "fused_scan_u8_bool2_sum_u32")
                    .unwrap();
                unsafe {
                    f.launch(
                        Self::grid_for_rows(res.num_rows),
                        (
                            u8_raw,
                            Self::op_code(*op),
                            *value,
                            high.unwrap_or(*value),
                            b1.as_ref(),
                            bool_preds[0].1 as i32,
                            b2.as_ref(),
                            bool_preds[1].1 as i32,
                            sum_raw,
                            persist_ptr,
                            &mut out_scalar,
                            res.num_rows,
                        ),
                    )
                }
                .map_err(|e| format!("fused_scan_u8_bool2_sum_u32 failed: {e}"))?;
            }
        }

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
        // Precomputed bool / equality bitmaps
        if let Predicate::Bool { column, value: true } = pred {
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
                .dev
                .htod_sync_copy(&flat)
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
                        .dev
                        .htod_sync_copy(bitmap.words())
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
                        .dev
                        .htod_sync_copy(raw.as_slice())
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
                                    .dev
                                    .htod_sync_copy(bm.words())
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
                ColumnData::U32 { raw, bsi } => {
                    let dev_raw = self
                        .dev
                        .htod_sync_copy(raw.as_slice())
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
                // Fast path: 3-predicate conjunction + COUNT => single fused 3-way AND+popcount kernel!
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
}

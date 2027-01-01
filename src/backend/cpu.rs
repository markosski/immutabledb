use crate::backend::{AggPlanItem, ExecutionBackend, ExecutionResult, SegmentAggOutput, Strategy};
use crate::bitmap::{AlignedVec, Bitmap};
use crate::cache::{BitmapCache, CacheKey, CachePolicy, CacheStats};
use crate::expr::{
    eval_masked_expr_agg_cpu, eval_masked_expr_agg_cpu_seq, eval_norm_batch_contig,
    eval_norm_batch_sel, AggKind, NormalizedExpr, PartialAggState, EXPR_BATCH,
};
use crate::query::{Aggregation, CompareOp, Filter, Predicate, Query};
use crate::segment::{ColumnData, Segment};
use crate::tpch::{TpchQ1Group, TpchQ1Result, DATE_1994_01_01, DATE_1995_01_01, DATE_1998_09_02};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

const PARALLEL_WORD_THRESHOLD: usize = 2_048;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExecMode {
    Parallel,
    Sequential,
}

pub struct CpuResidentSegment {
    pub segment: Arc<Segment>,
}

pub struct CpuBackend {
    cache: BitmapCache<Arc<Bitmap>>,
}

impl CpuBackend {
    pub fn new(policy: CachePolicy) -> Self {
        Self {
            cache: BitmapCache::new(policy),
        }
    }

    /// Evaluate a `Filter` against a segment, returning `(matching_bitmap, cache_hits, cache_misses)`.
    pub fn eval_filter(
        &mut self,
        seg: &Segment,
        filter: &Filter,
        strategy: Strategy,
    ) -> Result<(Arc<Bitmap>, u64, u64), String> {
        let mut bytes_accessed = 0usize;
        let mut hits = 0u64;
        let mut misses = 0u64;
        let mask = match strategy {
            Strategy::Bsi => Arc::new(eval_filter_bsi(seg, filter, &mut bytes_accessed)?),
            Strategy::BsiWithCache => self.eval_filter_bitmap(
                seg,
                filter,
                true,
                &mut bytes_accessed,
                &mut hits,
                &mut misses,
            )?,
            _ => self.eval_filter_bitmap(
                seg,
                filter,
                false,
                &mut bytes_accessed,
                &mut hits,
                &mut misses,
            )?,
        };
        Ok((mask, hits, misses))
    }

    /// Phase 3 unified Tier 1 + Tier 2 aggregate executor on CPU (supports
    /// `COUNT`, `SUM`, `MIN`, `MAX`, `AVG`, arbitrary expressions, and `GROUP BY`).
    pub fn execute_aggs(
        &mut self,
        resident: &CpuResidentSegment,
        filter: Option<&Filter>,
        group_by: &[String],
        aggs: &[AggPlanItem],
        strategy: Strategy,
    ) -> Result<SegmentAggOutput, String> {
        let seg = &resident.segment;
        let mut bytes_accessed = 0usize;
        let mut hits = 0u64;
        let mut misses = 0u64;

        let mask = match filter {
            Some(f) => match strategy {
                Strategy::Bsi => Arc::new(eval_filter_bsi(seg, f, &mut bytes_accessed)?),
                Strategy::BsiWithCache => self.eval_filter_bitmap(
                    seg,
                    f,
                    true,
                    &mut bytes_accessed,
                    &mut hits,
                    &mut misses,
                )?,
                _ => self.eval_filter_bitmap(
                    seg,
                    f,
                    false,
                    &mut bytes_accessed,
                    &mut hits,
                    &mut misses,
                )?,
            },
            None => Arc::new(Bitmap::new_ones(seg.num_rows)),
        };

        execute_aggs_with_mask(
            seg,
            &mask,
            group_by,
            aggs,
            bytes_accessed,
            hits,
            misses,
            ExecMode::Parallel,
        )
    }

    /// Morsel-driven per-segment CPU aggregate executor designed to be called
    /// concurrently across multiple segments from a single outer Rayon `par_iter`.
    /// Acquires `cpu_lock` only for nanosecond predicate-bitmap cache lookups/inserts
    /// and runs all bitmap operations and aggregations sequentially on the caller thread
    /// with zero nested Rayon barriers.
    pub fn execute_aggs_morsel(
        cpu_lock: &Mutex<CpuBackend>,
        seg: &Segment,
        filter: Option<&Filter>,
        group_by: &[String],
        aggs: &[AggPlanItem],
        strategy: Strategy,
    ) -> Result<SegmentAggOutput, String> {
        let mut bytes_accessed = 0usize;
        let mut hits = 0u64;
        let mut misses = 0u64;

        let mask = match filter {
            Some(f) => eval_filter_morsel(
                cpu_lock,
                seg,
                f,
                strategy,
                &mut bytes_accessed,
                &mut hits,
                &mut misses,
            )?,
            None => Arc::new(Bitmap::new_ones(seg.num_rows)),
        };

        execute_aggs_with_mask(
            seg,
            &mask,
            group_by,
            aggs,
            bytes_accessed,
            hits,
            misses,
            ExecMode::Sequential,
        )
    }
}

fn eval_filter_morsel(
    cpu_lock: &Mutex<CpuBackend>,
    seg: &Segment,
    filter: &Filter,
    strategy: Strategy,
    bytes_accessed: &mut usize,
    hits: &mut u64,
    misses: &mut u64,
) -> Result<Arc<Bitmap>, String> {
    match filter {
        Filter::Pred(pred) => {
            if matches!(strategy, Strategy::Bsi) {
                let (bm, b) = eval_pred_bsi(seg, pred)?;
                *bytes_accessed += b;
                return Ok(Arc::new(bm));
            }
            let bitmap_bytes = Bitmap::word_count_for(seg.num_rows) * 8;
            if let Some(pre) = lookup_precomputed_bitmap(seg, pred) {
                *bytes_accessed += bitmap_bytes;
                *hits += 1;
                return Ok(pre);
            }
            let key = CacheKey {
                segment_id: seg.id,
                predicate: pred.clone(),
            };
            let cached = {
                let mut cpu = cpu_lock.lock().expect("cpu backend lock poisoned");
                cpu.cache.get(&key).cloned()
            };
            if let Some(bm) = cached {
                *bytes_accessed += bitmap_bytes;
                *hits += 1;
                return Ok(bm);
            }
            *misses += 1;
            let admit = {
                let mut cpu = cpu_lock.lock().expect("cpu backend lock poisoned");
                cpu.cache.record_miss_and_should_admit(&key)
            };
            let (bm, saved_bytes) = if matches!(strategy, Strategy::BsiWithCache) {
                eval_pred_bsi(seg, pred)?
            } else {
                let raw_bytes = seg
                    .column(pred.column())
                    .map(|c| c.raw_byte_len())
                    .ok_or_else(|| format!("missing column: {}", pred.column()))?;
                (eval_pred_to_bitmap_raw(seg, pred), raw_bytes)
            };
            *bytes_accessed += saved_bytes + bitmap_bytes;
            let bm = Arc::new(bm);
            if admit {
                let mut cpu = cpu_lock.lock().expect("cpu backend lock poisoned");
                cpu.cache
                    .insert(key, Arc::clone(&bm), bm.byte_len(), saved_bytes);
            }
            Ok(bm)
        }
        Filter::And(children) => {
            let mut iter = children.iter();
            let first = iter
                .next()
                .ok_or_else(|| "empty AND filter".to_string())?;
            let first_bm = eval_filter_morsel(
                cpu_lock,
                seg,
                first,
                strategy,
                bytes_accessed,
                hits,
                misses,
            )?;
            let Some(second) = iter.next() else {
                return Ok(first_bm);
            };
            let second_bm = eval_filter_morsel(
                cpu_lock,
                seg,
                second,
                strategy,
                bytes_accessed,
                hits,
                misses,
            )?;
            let mut acc = first_bm.and_seq(&second_bm);
            for c in iter {
                let rhs = eval_filter_morsel(
                    cpu_lock,
                    seg,
                    c,
                    strategy,
                    bytes_accessed,
                    hits,
                    misses,
                )?;
                acc.and_assign_seq(&rhs);
            }
            Ok(Arc::new(acc))
        }
        Filter::Or(children) => {
            let mut iter = children.iter();
            let first = iter.next().ok_or_else(|| "empty OR filter".to_string())?;
            let first_bm = eval_filter_morsel(
                cpu_lock,
                seg,
                first,
                strategy,
                bytes_accessed,
                hits,
                misses,
            )?;
            let Some(second) = iter.next() else {
                return Ok(first_bm);
            };
            let second_bm = eval_filter_morsel(
                cpu_lock,
                seg,
                second,
                strategy,
                bytes_accessed,
                hits,
                misses,
            )?;
            let mut acc = first_bm.or_seq(&second_bm);
            for c in iter {
                let rhs = eval_filter_morsel(
                    cpu_lock,
                    seg,
                    c,
                    strategy,
                    bytes_accessed,
                    hits,
                    misses,
                )?;
                acc.or_assign_seq(&rhs);
            }
            Ok(Arc::new(acc))
        }
        Filter::Not(inner) => {
            let bm = eval_filter_morsel(
                cpu_lock,
                seg,
                inner,
                strategy,
                bytes_accessed,
                hits,
                misses,
            )?;
            Ok(Arc::new(bm.not_seq()))
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal aggregate helper passing segment context and cache counters"
)]
fn execute_aggs_with_mask(
    seg: &Segment,
    mask: &Bitmap,
    group_by: &[String],
    aggs: &[AggPlanItem],
    mut bytes_accessed: usize,
    hits: u64,
    misses: u64,
    mode: ExecMode,
) -> Result<SegmentAggOutput, String> {
    if group_by.is_empty() {
        let row_count = match mode {
            ExecMode::Parallel => mask.count_ones(),
            ExecMode::Sequential => mask.count_ones_seq(),
        };
        let mut states = Vec::with_capacity(aggs.len());
        for agg in aggs {
            let st = match agg.kind {
                AggKind::Count => PartialAggState::Count(row_count),
                _ => {
                    if let Some(col_name) = agg.expr.as_ref().and_then(|e| e.as_simple_column()) {
                        match agg.kind {
                            AggKind::Sum => {
                                let (s, sb) = masked_sum_bsi_or_raw(seg, col_name, mask)?;
                                bytes_accessed += sb;
                                PartialAggState::Sum {
                                    sum: s as i64,
                                    count: row_count,
                                }
                            }
                            AggKind::Avg => {
                                let (s, sb) = masked_sum_bsi_or_raw(seg, col_name, mask)?;
                                bytes_accessed += sb;
                                PartialAggState::Avg {
                                    sum: s as i64,
                                    count: row_count,
                                }
                            }
                            AggKind::Min => {
                                let (v, mb) = masked_minmax_bsi_or_raw(seg, col_name, mask, false)?;
                                bytes_accessed += mb;
                                PartialAggState::Min(v.map(|x| x as i64))
                            }
                            AggKind::Max => {
                                let (v, mb) = masked_minmax_bsi_or_raw(seg, col_name, mask, true)?;
                                bytes_accessed += mb;
                                PartialAggState::Max(v.map(|x| x as i64))
                            }
                            AggKind::Count => unreachable!(),
                        }
                    } else if let Some(bound) = &agg.bound {
                        let (st, eb) = match mode {
                            ExecMode::Parallel => eval_masked_expr_agg_cpu(seg, bound, mask)?,
                            ExecMode::Sequential => eval_masked_expr_agg_cpu_seq(seg, bound, mask)?,
                        };
                        bytes_accessed += eb;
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
        return Ok(SegmentAggOutput {
            groups,
            bytes_accessed,
            cache_hits: hits,
            cache_misses: misses,
            jit_compiled: 0,
        });
    }

    // General GROUP BY on CPU (vectorized 64-row batched execution + flat open-addressed
    // hash table for 1-2 group columns, zero per-row heap allocations).
    let group_cols: Vec<&ColumnData> = group_by
        .iter()
        .map(|c| {
            seg.column(c)
                .ok_or_else(|| format!("missing GROUP BY column '{c}'"))
        })
        .collect::<Result<Vec<_>, _>>()?;

    enum CpuAggEval<'a> {
        Count,
        SimpleCol(&'a ColumnData),
        Bound(Vec<&'a ColumnData>, &'a [i64], &'a NormalizedExpr),
    }

    let agg_kinds: Vec<AggKind> = aggs.iter().map(|a| a.kind).collect();
    let agg_evals: Vec<(AggKind, CpuAggEval)> = aggs
        .iter()
        .map(|a| -> Result<_, String> {
            if a.kind == AggKind::Count {
                return Ok((AggKind::Count, CpuAggEval::Count));
            }
            if let Some(col_name) = a.expr.as_ref().and_then(|e| e.as_simple_column()) {
                let c = seg
                    .column(col_name)
                    .ok_or_else(|| format!("missing agg column '{col_name}'"))?;
                Ok((a.kind, CpuAggEval::SimpleCol(c)))
            } else if let Some(b) = &a.bound {
                let cols = b
                    .col_names
                    .iter()
                    .map(|cn| {
                        seg.column(cn)
                            .ok_or_else(|| format!("missing expr column '{cn}'"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok((a.kind, CpuAggEval::Bound(cols, &b.consts, &b.shape.body)))
            } else {
                Err(format!("missing expression for aggregate '{}'", a.alias))
            }
        })
        .collect::<Result<Vec<_>, _>>()?;

    for c in &group_cols {
        bytes_accessed += c.raw_byte_len();
    }
    bytes_accessed += mask.byte_len();

    let m_words = mask.words();
    let num_rows = seg.num_rows;
    let num_aggs = agg_evals.len();
    let chunk_w = 1024;

    let groups: HashMap<Vec<i64>, Vec<PartialAggState>> = if group_cols.len() <= 2 {
        // Fast path: pack 1 or 2 columns (all ColumnData types fit in u32) into a single u64
        // key inside a flat open-addressed hash table (zero per-row heap allocations).
        let c0 = group_cols[0];
        let c1 = group_cols.get(1).copied();

        let eval_fast_range = |ws: usize, we: usize| -> FastGroupTable {
            let mut table = FastGroupTable::new(&agg_kinds);
            let mut sel = [0usize; EXPR_BATCH];
            let mut sel_len = 0usize;
            let mut keys = [0u64; EXPR_BATCH];
            let mut slots = [0usize; EXPR_BATCH];
            let mut vals = [0i64; EXPR_BATCH];

            let flush_sel = |table: &mut FastGroupTable,
                             sel: &[usize],
                             keys: &mut [u64; EXPR_BATCH],
                             slots: &mut [usize; EXPR_BATCH],
                             vals: &mut [i64; EXPR_BATCH]| {
                let n = sel.len();
                if n == 0 {
                    return;
                }
                fill_packed_keys_sel(c0, c1, sel, keys);
                for i in 0..n {
                    slots[i] = table.get_or_insert_slot(keys[i]);
                }
                for (agg_idx, (_, eval)) in agg_evals.iter().enumerate() {
                    match eval {
                        CpuAggEval::Count => {
                            for &slot in &slots[..n] {
                                if let PartialAggState::Count(cnt) =
                                    table.state_mut(slot, agg_idx)
                                {
                                    *cnt += 1;
                                }
                            }
                        }
                        CpuAggEval::SimpleCol(col) => {
                            read_col_batch_sel(col, sel, vals);
                            for i in 0..n {
                                update_partial(table.state_mut(slots[i], agg_idx), vals[i]);
                            }
                        }
                        CpuAggEval::Bound(cols, consts, body) => {
                            eval_norm_batch_sel(body, cols, consts, sel, vals);
                            for i in 0..n {
                                update_partial(table.state_mut(slots[i], agg_idx), vals[i]);
                            }
                        }
                    }
                }
            };

            for (w_off, &word) in m_words[ws..we].iter().enumerate() {
                let mut m = word;
                if m == 0 {
                    continue;
                }
                let base = (ws + w_off) * 64;
                if m == u64::MAX && base + EXPR_BATCH <= num_rows {
                    fill_packed_keys_contig(c0, c1, base, &mut keys);
                    for i in 0..EXPR_BATCH {
                        slots[i] = table.get_or_insert_slot(keys[i]);
                    }
                    for (agg_idx, (_, eval)) in agg_evals.iter().enumerate() {
                        match eval {
                            CpuAggEval::Count => {
                                for &slot in &slots[..EXPR_BATCH] {
                                    if let PartialAggState::Count(cnt) =
                                        table.state_mut(slot, agg_idx)
                                    {
                                        *cnt += 1;
                                    }
                                }
                            }
                            CpuAggEval::SimpleCol(col) => {
                                read_col_batch_contig(col, base, &mut vals);
                                for i in 0..EXPR_BATCH {
                                    update_partial(table.state_mut(slots[i], agg_idx), vals[i]);
                                }
                            }
                            CpuAggEval::Bound(cols, consts, body) => {
                                eval_norm_batch_contig(body, cols, consts, base, &mut vals);
                                for i in 0..EXPR_BATCH {
                                    update_partial(table.state_mut(slots[i], agg_idx), vals[i]);
                                }
                            }
                        }
                    }
                    continue;
                }
                while m != 0 {
                    let tz = m.trailing_zeros() as usize;
                    sel[sel_len] = base + tz;
                    sel_len += 1;
                    if sel_len == EXPR_BATCH {
                        flush_sel(
                            &mut table,
                            &sel[..EXPR_BATCH],
                            &mut keys,
                            &mut slots,
                            &mut vals,
                        );
                        sel_len = 0;
                    }
                    m &= m - 1;
                }
            }
            if sel_len > 0 {
                flush_sel(&mut table, &sel[..sel_len], &mut keys, &mut slots, &mut vals);
            }
            table
        };

        let merged_table = match mode {
            ExecMode::Parallel => (0..m_words.len().div_ceil(chunk_w))
                .into_par_iter()
                .map(|c| {
                    let ws = c * chunk_w;
                    let we = (ws + chunk_w).min(m_words.len());
                    eval_fast_range(ws, we)
                })
                .reduce(
                    || FastGroupTable::new(&agg_kinds),
                    |mut a, b| {
                        a.merge_from(&b);
                        a
                    },
                ),
            ExecMode::Sequential => eval_fast_range(0, m_words.len()),
        };

        merged_table.into_hashmap(group_cols.len())
    } else {
        // General fallback for 3+ GROUP BY columns: reuse a single key buffer per thread
        // so we only allocate a Vec<i64> when inserting a brand-new group.
        let eval_general_range = |ws: usize, we: usize| -> HashMap<Vec<i64>, Vec<PartialAggState>> {
            let mut local: HashMap<Vec<i64>, Vec<PartialAggState>> = HashMap::new();
            let mut key_buf: Vec<i64> = vec![0; group_cols.len()];
            for (w_off, &word) in m_words[ws..we].iter().enumerate() {
                let mut m = word;
                if m == 0 {
                    continue;
                }
                let base = (ws + w_off) * 64;
                while m != 0 {
                    let tz = m.trailing_zeros() as usize;
                    let r = base + tz;
                    for (gi, col) in group_cols.iter().enumerate() {
                        key_buf[gi] = read_col_i64(col, r);
                    }
                    let entry = if let Some(existing) = local.get_mut(key_buf.as_slice()) {
                        existing
                    } else {
                        local.entry(key_buf.clone()).or_insert_with(|| {
                            agg_kinds
                                .iter()
                                .map(|&k| PartialAggState::empty(k))
                                .collect()
                        })
                    };
                    for (idx, (_, eval)) in agg_evals.iter().enumerate() {
                        match eval {
                            CpuAggEval::Count => {
                                if let PartialAggState::Count(cnt) = &mut entry[idx] {
                                    *cnt += 1;
                                }
                            }
                            CpuAggEval::SimpleCol(col) => {
                                let v = read_col_i64(col, r);
                                update_partial(&mut entry[idx], v);
                            }
                            CpuAggEval::Bound(cols, consts, body) => {
                                let v = eval_norm_inline(body, cols, consts, r);
                                update_partial(&mut entry[idx], v);
                            }
                        }
                    }
                    m &= m - 1;
                }
            }
            let _ = num_aggs;
            local
        };

        match mode {
            ExecMode::Parallel => (0..m_words.len().div_ceil(chunk_w))
                .into_par_iter()
                .map(|c| {
                    let ws = c * chunk_w;
                    let we = (ws + chunk_w).min(m_words.len());
                    eval_general_range(ws, we)
                })
                .reduce(HashMap::new, |mut a, b| {
                    for (k, states) in b {
                        match a.get_mut(&k) {
                            Some(existing) => {
                                for (dst, src) in existing.iter_mut().zip(states) {
                                    dst.merge(src);
                                }
                            }
                            None => {
                                a.insert(k, states);
                            }
                        }
                    }
                    a
                }),
            ExecMode::Sequential => eval_general_range(0, m_words.len()),
        }
    };

    Ok(SegmentAggOutput {
        groups,
        bytes_accessed,
        cache_hits: hits,
        cache_misses: misses,
        jit_compiled: 0,
    })
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new(CachePolicy::default())
    }
}

impl ExecutionBackend for CpuBackend {
    type Resident = CpuResidentSegment;

    fn name(&self) -> &'static str {
        "cpu"
    }

    fn load_segment(&self, segment: Arc<Segment>) -> Result<Self::Resident, String> {
        Ok(CpuResidentSegment { segment })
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
        resident: &Self::Resident,
        predicates: &[Predicate],
    ) -> Result<usize, String> {
        let mut warmed = 0usize;
        let mut bytes = 0usize;
        let mut hits = 0u64;
        let mut misses = 0u64;
        for pred in predicates {
            let filter = Filter::Pred(pred.clone());
            // Use BSI when available, falling back to raw if column has no BSI.
            let use_bsi = match resident.segment.column(pred.column()) {
                Some(ColumnData::U8 { bsi: Some(_), .. })
                | Some(ColumnData::U16 { bsi: Some(_), .. })
                | Some(ColumnData::U32 { bsi: Some(_), .. }) => true,
                _ => false,
            };
            self.eval_filter_bitmap(
                &resident.segment,
                &filter,
                use_bsi,
                &mut bytes,
                &mut hits,
                &mut misses,
            )?;
            warmed += 1;
        }
        Ok(warmed)
    }

    fn cache_stats(&self) -> CacheStats {
        self.cache.stats()
    }

    fn execute(
        &mut self,
        resident: &Self::Resident,
        query: &Query,
        strategy: Strategy,
    ) -> Result<ExecutionResult, String> {
        let seg = &resident.segment;
        match strategy {
            Strategy::RawFusedScan => execute_raw_fused(seg, query),
            Strategy::FusedScanPersistCache => self.execute_fused_persist(seg, query),
            Strategy::CachedBitmaps => self.execute_cached_bitmaps(seg, query),
            Strategy::Bsi => execute_bsi(seg, query),
            Strategy::BsiWithCache => self.execute_bsi_with_cache(seg, query),
        }
    }

    fn execute_tpch_q6(
        &mut self,
        resident: &Self::Resident,
        strategy: Strategy,
    ) -> Result<ExecutionResult, String> {
        let seg = &resident.segment;
        let shipdate = match seg.column("l_shipdate") {
            Some(ColumnData::U16 { raw, .. }) => raw.as_slice(),
            _ => return Err("missing u16 l_shipdate".into()),
        };
        let discount = match seg.column("l_discount") {
            Some(ColumnData::U8 { raw, .. }) => raw.as_slice(),
            _ => return Err("missing u8 l_discount".into()),
        };
        let quantity = match seg.column("l_quantity") {
            Some(ColumnData::U8 { raw, .. }) => raw.as_slice(),
            _ => return Err("missing u8 l_quantity".into()),
        };
        let price = match seg.column("l_extendedprice") {
            Some(ColumnData::U32 { raw, .. }) => raw.as_slice(),
            _ => return Err("missing u32 l_extendedprice".into()),
        };

        let raw_bytes =
            shipdate.len() * 2 + discount.len() + quantity.len() + price.len() * 4;

        if strategy == Strategy::RawFusedScan {
            let chunk = 65_536;
            let value: u64 = (0..seg.num_rows.div_ceil(chunk))
                .into_par_iter()
                .map(|c| {
                    let s = c * chunk;
                    let e = (s + chunk).min(seg.num_rows);
                    let mut acc = 0u64;
                    for r in s..e {
                        let d = shipdate[r];
                        let disc = discount[r];
                        let qty = quantity[r];
                        if d >= DATE_1994_01_01
                            && d < DATE_1995_01_01
                            && (5..=7).contains(&disc)
                            && qty < 24
                        {
                            acc += price[r] as u64 * disc as u64;
                        }
                    }
                    acc
                })
                .sum();
            return Ok(ExecutionResult {
                value,
                bytes_accessed: raw_bytes,
                cache_hits: 0,
                cache_misses: 0,
            });
        }

        let filter = Filter::and(vec![
            crate::query::col("l_shipdate")
                .between(DATE_1994_01_01 as u64, (DATE_1995_01_01 - 1) as u64),
            crate::query::col("l_discount").between(5, 7),
            crate::query::col("l_quantity").lt(24),
        ]);
        let mut bytes = 0usize;
        let mut hits = 0u64;
        let mut misses = 0u64;
        let mask = match strategy {
            Strategy::Bsi => Arc::new(eval_filter_bsi(seg, &filter, &mut bytes)?),
            Strategy::BsiWithCache => {
                self.eval_filter_bitmap(seg, &filter, true, &mut bytes, &mut hits, &mut misses)?
            }
            _ => {
                self.eval_filter_bitmap(seg, &filter, false, &mut bytes, &mut hits, &mut misses)?
            }
        };

        let m_words = mask.words();
        bytes += mask.byte_len() + price.len() * 4 + discount.len();
        let value: u64 = m_words
            .par_iter()
            .enumerate()
            .map(|(w, &word)| {
                let mut m = word;
                let base = w * 64;
                let mut acc = 0u64;
                while m != 0 {
                    let tz = m.trailing_zeros() as usize;
                    let r = base + tz;
                    acc += price[r] as u64 * discount[r] as u64;
                    m &= m - 1;
                }
                acc
            })
            .sum();

        Ok(ExecutionResult {
            value,
            bytes_accessed: bytes,
            cache_hits: hits,
            cache_misses: misses,
        })
    }

    fn execute_tpch_q1(
        &mut self,
        resident: &Self::Resident,
        strategy: Strategy,
    ) -> Result<TpchQ1Result, String> {
        let seg = &resident.segment;
        let shipdate = match seg.column("l_shipdate") {
            Some(ColumnData::U16 { raw, .. }) => raw.as_slice(),
            _ => return Err("missing u16 l_shipdate".into()),
        };
        let quantity = match seg.column("l_quantity") {
            Some(ColumnData::U8 { raw, .. }) => raw.as_slice(),
            _ => return Err("missing u8 l_quantity".into()),
        };
        let price = match seg.column("l_extendedprice") {
            Some(ColumnData::U32 { raw, .. }) => raw.as_slice(),
            _ => return Err("missing u32 l_extendedprice".into()),
        };
        let discount = match seg.column("l_discount") {
            Some(ColumnData::U8 { raw, .. }) => raw.as_slice(),
            _ => return Err("missing u8 l_discount".into()),
        };
        let tax = match seg.column("l_tax") {
            Some(ColumnData::U8 { raw, .. }) => raw.as_slice(),
            _ => return Err("missing u8 l_tax".into()),
        };
        let returnflag = match seg.column("l_returnflag") {
            Some(ColumnData::U8 { raw, .. }) => raw.as_slice(),
            _ => return Err("missing u8 l_returnflag".into()),
        };
        let linestatus = match seg.column("l_linestatus") {
            Some(ColumnData::U8 { raw, .. }) => raw.as_slice(),
            _ => return Err("missing u8 l_linestatus".into()),
        };

        let merge_acc = |mut a: [[u64; 6]; 6], b: [[u64; 6]; 6]| -> [[u64; 6]; 6] {
            for g in 0..6 {
                for j in 0..6 {
                    a[g][j] += b[g][j];
                }
            }
            a
        };

        let totals = if strategy == Strategy::RawFusedScan {
            let chunk = 65_536;
            (0..seg.num_rows.div_ceil(chunk))
                .into_par_iter()
                .map(|c| {
                    let mut local = [[0u64; 6]; 6];
                    let s = c * chunk;
                    let e = (s + chunk).min(seg.num_rows);
                    for r in s..e {
                        if shipdate[r] <= DATE_1998_09_02 {
                            let g = (returnflag[r] as usize) * 2 + (linestatus[r] as usize);
                            let qty = quantity[r] as u64;
                            let p = price[r] as u64;
                            let d = discount[r] as u64;
                            let t = tax[r] as u64;
                            let dp = p * (100 - d);
                            let ch = dp * (100 + t);
                            local[g][0] += 1;
                            local[g][1] += qty;
                            local[g][2] += p;
                            local[g][3] += dp;
                            local[g][4] += ch;
                            local[g][5] += d;
                        }
                    }
                    local
                })
                .reduce(|| [[0u64; 6]; 6], merge_acc)
        } else {
            let filter = crate::query::col("l_shipdate").lte(DATE_1998_09_02 as u64);
            let mut bytes = 0usize;
            let mut hits = 0u64;
            let mut misses = 0u64;
            let mask = match strategy {
                Strategy::Bsi => Arc::new(eval_filter_bsi(seg, &filter, &mut bytes)?),
                Strategy::BsiWithCache => self.eval_filter_bitmap(
                    seg,
                    &filter,
                    true,
                    &mut bytes,
                    &mut hits,
                    &mut misses,
                )?,
                _ => self.eval_filter_bitmap(
                    seg,
                    &filter,
                    false,
                    &mut bytes,
                    &mut hits,
                    &mut misses,
                )?,
            };
            let m_words = mask.words();
            let chunk_w = 1024;
            (0..m_words.len().div_ceil(chunk_w))
                .into_par_iter()
                .map(|c| {
                    let mut local = [[0u64; 6]; 6];
                    let ws = c * chunk_w;
                    let we = (ws + chunk_w).min(m_words.len());
                    for w in ws..we {
                        let mut m = m_words[w];
                        let base = w * 64;
                        while m != 0 {
                            let tz = m.trailing_zeros() as usize;
                            let r = base + tz;
                            let g = (returnflag[r] as usize) * 2 + (linestatus[r] as usize);
                            let qty = quantity[r] as u64;
                            let p = price[r] as u64;
                            let d = discount[r] as u64;
                            let t = tax[r] as u64;
                            let dp = p * (100 - d);
                            let ch = dp * (100 + t);
                            local[g][0] += 1;
                            local[g][1] += qty;
                            local[g][2] += p;
                            local[g][3] += dp;
                            local[g][4] += ch;
                            local[g][5] += d;
                            m &= m - 1;
                        }
                    }
                    local
                })
                .reduce(|| [[0u64; 6]; 6], merge_acc)
        };

        let mut groups = Vec::new();
        for rf in 0..3u8 {
            for ls in 0..2u8 {
                let g = (rf as usize) * 2 + (ls as usize);
                if totals[g][0] > 0 {
                    groups.push(TpchQ1Group {
                        returnflag: rf,
                        linestatus: ls,
                        count_order: totals[g][0],
                        sum_qty: totals[g][1],
                        sum_base_price_cents: totals[g][2],
                        sum_disc_price_e4: totals[g][3],
                        sum_charge_e6: totals[g][4],
                        sum_disc_pct: totals[g][5],
                    });
                }
            }
        }
        Ok(TpchQ1Result { groups })
    }
}

/// Pre-resolved raw predicate referencing column slice directly (avoids per-word HashMap lookup).
enum BoundRawPred<'a> {
    Bool { words: &'a [u64], value: bool, num_rows: usize },
    U8 { raw: &'a [u8], op: CompareOp, value: u64, high: Option<u64> },
    U16 { raw: &'a [u16], op: CompareOp, value: u64, high: Option<u64> },
    U32 { raw: &'a [u32], op: CompareOp, value: u64, high: Option<u64> },
}

impl<'a> BoundRawPred<'a> {
    fn bind(seg: &'a Segment, pred: &Predicate) -> Self {
        match pred {
            Predicate::Bool { column, value } => {
                let Some(ColumnData::Bool { bitmap }) = seg.column(column) else {
                    panic!("missing bool column: {column}");
                };
                BoundRawPred::Bool {
                    words: bitmap.words(),
                    value: *value,
                    num_rows: seg.num_rows,
                }
            }
            Predicate::Int {
                column,
                op,
                value,
                high,
            } => match seg.column(column) {
                Some(ColumnData::U8 { raw, .. }) => BoundRawPred::U8 {
                    raw: raw.as_slice(),
                    op: *op,
                    value: *value,
                    high: *high,
                },
                Some(ColumnData::U16 { raw, .. }) => BoundRawPred::U16 {
                    raw: raw.as_slice(),
                    op: *op,
                    value: *value,
                    high: *high,
                },
                Some(ColumnData::U32 { raw, .. }) => BoundRawPred::U32 {
                    raw: raw.as_slice(),
                    op: *op,
                    value: *value,
                    high: *high,
                },
                _ => panic!("missing int column: {column}"),
            },
        }
    }

    #[inline]
    fn eval_word(&self, w: usize) -> u64 {
        let row_start = w * 64;
        match self {
            BoundRawPred::Bool {
                words,
                value,
                num_rows,
            } => {
                let word = words[w];
                if *value {
                    word
                } else {
                    let mut inv = !word;
                    if row_start + 64 > *num_rows {
                        inv &= Bitmap::tail_mask(*num_rows);
                    }
                    inv
                }
            }
            BoundRawPred::U8 {
                raw,
                op,
                value,
                high,
            } => {
                let row_end = (row_start + 64).min(raw.len());
                crate::simd::eval_pred_u8_64(&raw[row_start..row_end], *op, *value, *high)
            }
            BoundRawPred::U16 {
                raw,
                op,
                value,
                high,
            } => {
                let row_end = (row_start + 64).min(raw.len());
                crate::simd::eval_pred_u16_64(&raw[row_start..row_end], *op, *value, *high)
            }
            BoundRawPred::U32 {
                raw,
                op,
                value,
                high,
            } => {
                let row_end = (row_start + 64).min(raw.len());
                crate::simd::eval_pred_u32_64(&raw[row_start..row_end], *op, *value, *high)
            }
        }
    }
}

enum BoundRawFilter<'a> {
    Pred(BoundRawPred<'a>),
    And(Vec<BoundRawFilter<'a>>, usize),
    Or(Vec<BoundRawFilter<'a>>),
    Not(Box<BoundRawFilter<'a>>, usize),
}

impl<'a> BoundRawFilter<'a> {
    fn bind(seg: &'a Segment, filter: &Filter) -> Self {
        match filter {
            Filter::Pred(p) => BoundRawFilter::Pred(BoundRawPred::bind(seg, p)),
            Filter::And(cs) => {
                BoundRawFilter::And(cs.iter().map(|c| Self::bind(seg, c)).collect(), seg.num_rows)
            }
            Filter::Or(cs) => BoundRawFilter::Or(cs.iter().map(|c| Self::bind(seg, c)).collect()),
            Filter::Not(inner) => {
                BoundRawFilter::Not(Box::new(Self::bind(seg, inner)), seg.num_rows)
            }
        }
    }

    #[inline]
    fn eval_word(&self, w: usize) -> u64 {
        match self {
            BoundRawFilter::Pred(p) => p.eval_word(w),
            BoundRawFilter::And(children, num_rows) => {
                let mut acc = u64::MAX;
                for c in children {
                    acc &= c.eval_word(w);
                    if acc == 0 {
                        return 0;
                    }
                }
                if (w + 1) * 64 > *num_rows {
                    acc &= Bitmap::tail_mask(*num_rows);
                }
                acc
            }
            BoundRawFilter::Or(children) => {
                let mut acc = 0u64;
                for c in children {
                    acc |= c.eval_word(w);
                }
                acc
            }
            BoundRawFilter::Not(inner, num_rows) => {
                let mut inv = !inner.eval_word(w);
                if (w + 1) * 64 > *num_rows {
                    inv &= Bitmap::tail_mask(*num_rows);
                }
                inv
            }
        }
    }
}

fn collect_filter_raw_bytes(seg: &Segment, filter: &Filter) -> usize {
    match filter {
        Filter::Pred(p) => seg.column(p.column()).map(|c| c.raw_byte_len()).unwrap_or(0),
        Filter::And(cs) | Filter::Or(cs) => {
            cs.iter().map(|c| collect_filter_raw_bytes(seg, c)).sum()
        }
        Filter::Not(inner) => collect_filter_raw_bytes(seg, inner),
    }
}

/// Strategy 1: Fused scan over raw columns — evaluates 64 rows at a time in SIMD registers
/// and accumulates COUNT or SUM without writing any intermediate bitmap to RAM.
fn execute_raw_fused(seg: &Segment, query: &Query) -> Result<ExecutionResult, String> {
    let num_words = Bitmap::word_count_for(seg.num_rows);
    let mut bytes_accessed = collect_filter_raw_bytes(seg, &query.filter);
    let bound_filter = BoundRawFilter::bind(seg, &query.filter);

    let value = match &query.agg {
        Aggregation::Count => {
            let eval_w = |w: usize| bound_filter.eval_word(w).count_ones() as u64;
            if num_words >= PARALLEL_WORD_THRESHOLD {
                (0..num_words).into_par_iter().map(eval_w).sum()
            } else {
                (0..num_words).map(eval_w).sum()
            }
        }
        Aggregation::Sum(col_name) => {
            let col = seg
                .column(col_name)
                .ok_or_else(|| format!("missing sum column: {col_name}"))?;
            bytes_accessed += col.raw_byte_len();
            match col {
                ColumnData::U32 { raw, .. } => {
                    let raw_slice = raw.as_slice();
                    let eval_w = |w: usize| -> u64 {
                        let m = bound_filter.eval_word(w);
                        if m == 0 {
                            return 0;
                        }
                        let base = w * 64;
                        let end = (base + 64).min(raw_slice.len());
                        crate::simd::masked_sum_u32_word(&raw_slice[base..end], m)
                    };
                    if num_words >= PARALLEL_WORD_THRESHOLD {
                        (0..num_words).into_par_iter().map(eval_w).sum()
                    } else {
                        (0..num_words).map(eval_w).sum()
                    }
                }
                ColumnData::U8 { raw, .. } => {
                    let raw_slice = raw.as_slice();
                    let eval_w = |w: usize| -> u64 {
                        let m = bound_filter.eval_word(w);
                        if m == 0 {
                            return 0;
                        }
                        let base = w * 64;
                        let end = (base + 64).min(raw_slice.len());
                        crate::simd::masked_sum_u8_word(&raw_slice[base..end], m)
                    };
                    if num_words >= PARALLEL_WORD_THRESHOLD {
                        (0..num_words).into_par_iter().map(eval_w).sum()
                    } else {
                        (0..num_words).map(eval_w).sum()
                    }
                }
                ColumnData::U16 { .. } => {
                    return Err(format!("u16 SUM not implemented in raw-fused: {col_name}"))
                }
                ColumnData::Bool { .. } => {
                    return Err(format!("cannot SUM bool column: {col_name}"))
                }
            }
        }
    };

    Ok(ExecutionResult {
        value,
        bytes_accessed,
        cache_hits: 0,
        cache_misses: 0,
    })
}

/// Evaluate a raw atomic predicate into a materialized `Bitmap` (parallelized across words).
fn eval_pred_to_bitmap_raw(seg: &Segment, pred: &Predicate) -> Bitmap {
    let num_words = Bitmap::word_count_for(seg.num_rows);
    let mut out = AlignedVec::<u64>::new_zeroed(num_words);
    let bound = BoundRawPred::bind(seg, pred);
    if num_words >= PARALLEL_WORD_THRESHOLD {
        out.as_mut_slice()
            .par_iter_mut()
            .enumerate()
            .for_each(|(w, dst)| *dst = bound.eval_word(w));
    } else {
        for (w, dst) in out.as_mut_slice().iter_mut().enumerate() {
            *dst = bound.eval_word(w);
        }
    }
    Bitmap::from_words(seg.num_rows, out)
}

fn masked_sum_raw(seg: &Segment, col_name: &str, mask: &Bitmap) -> Result<(u64, usize), String> {
    let col = seg
        .column(col_name)
        .ok_or_else(|| format!("missing sum column: {col_name}"))?;
    let m_words = mask.words();
    let bytes = mask.byte_len() + col.raw_byte_len();

    let sum = match col {
        ColumnData::U32 { raw, .. } => {
            let slice = raw.as_slice();
            let eval_w = |(w, &m): (usize, &u64)| -> u64 {
                if m == 0 {
                    return 0;
                }
                let base = w * 64;
                let end = (base + 64).min(slice.len());
                crate::simd::masked_sum_u32_word(&slice[base..end], m)
            };
            if m_words.len() >= PARALLEL_WORD_THRESHOLD {
                m_words.par_iter().enumerate().map(eval_w).sum()
            } else {
                m_words.iter().enumerate().map(eval_w).sum()
            }
        }
        ColumnData::U8 { raw, .. } => {
            let slice = raw.as_slice();
            let eval_w = |(w, &m): (usize, &u64)| -> u64 {
                if m == 0 {
                    return 0;
                }
                let base = w * 64;
                let end = (base + 64).min(slice.len());
                crate::simd::masked_sum_u8_word(&slice[base..end], m)
            };
            if m_words.len() >= PARALLEL_WORD_THRESHOLD {
                m_words.par_iter().enumerate().map(eval_w).sum()
            } else {
                m_words.iter().enumerate().map(eval_w).sum()
            }
        }
        ColumnData::U16 { .. } => {
            return Err(format!("u16 SUM not implemented in masked_sum_raw: {col_name}"))
        }
        ColumnData::Bool { .. } => return Err(format!("cannot SUM bool column: {col_name}")),
    };

    Ok((sum, bytes))
}

impl CpuBackend {
    /// Strategy 2: Fused column scan that checks the BitmapCache for each atomic predicate,
    /// scans uncached predicates from raw columns while simultaneously persisting their
    /// bitmaps into the cache (subject to CachePolicy admission/eviction), and computes
    /// the aggregation in one fused pass over words.
    fn execute_fused_persist(
        &mut self,
        seg: &Segment,
        query: &Query,
    ) -> Result<ExecutionResult, String> {
        let Some(preds) = query.filter.as_conjunction() else {
            // Fall back to general cached bitmap tree for arbitrary OR/NOT filters.
            return self.execute_cached_bitmaps(seg, query);
        };

        let num_words = Bitmap::word_count_for(seg.num_rows);
        let bitmap_bytes = num_words * std::mem::size_of::<u64>();
        let mut cached_bms: Vec<Arc<Bitmap>> = Vec::new();
        let mut uncached_preds: Vec<(&Predicate, bool, usize)> = Vec::new();
        let mut bytes_accessed = 0usize;
        let mut hits = 0u64;
        let mut misses = 0u64;

        for &p in &preds {
            if let Some(pre) = lookup_precomputed_bitmap(seg, p) {
                cached_bms.push(pre);
                bytes_accessed += bitmap_bytes;
                hits += 1;
                continue;
            }
            let key = CacheKey {
                segment_id: seg.id,
                predicate: p.clone(),
            };
            if let Some(bm) = self.cache.get(&key) {
                cached_bms.push(Arc::clone(bm));
                bytes_accessed += bitmap_bytes;
                hits += 1;
            } else {
                misses += 1;
                let admit = self.cache.record_miss_and_should_admit(&key);
                let raw_bytes = seg.column(p.column()).map(|c| c.raw_byte_len()).unwrap_or(0);
                bytes_accessed += raw_bytes;
                if admit {
                    bytes_accessed += bitmap_bytes; // write overhead
                }
                uncached_preds.push((p, admit, raw_bytes));
            }
        }

        // Allocate output buffers for uncached predicates that should be admitted.
        let mut persist_bufs: Vec<Option<AlignedVec<u64>>> = uncached_preds
            .iter()
            .map(|&(_, admit, _)| {
                if admit {
                    Some(AlignedVec::new_zeroed(num_words))
                } else {
                    None
                }
            })
            .collect();

        // Compute per-predicate persisted bitmaps in parallel for admitted misses.
        for (idx, &(pred, admit, _)) in uncached_preds.iter().enumerate() {
            if admit {
                let buf = persist_bufs[idx].as_mut().unwrap();
                let bound = BoundRawPred::bind(seg, pred);
                if num_words >= PARALLEL_WORD_THRESHOLD {
                    buf.as_mut_slice()
                        .par_iter_mut()
                        .enumerate()
                        .for_each(|(w, dst)| *dst = bound.eval_word(w));
                } else {
                    for (w, dst) in buf.as_mut_slice().iter_mut().enumerate() {
                        *dst = bound.eval_word(w);
                    }
                }
            }
        }

        // Insert newly persisted bitmaps into cache and collect them into `all_bms`.
        let mut non_admitted: Vec<BoundRawPred<'_>> = Vec::new();
        for ((pred, admit, raw_bytes), buf_opt) in
            uncached_preds.into_iter().zip(persist_bufs.into_iter())
        {
            if admit {
                let bm = Arc::new(Bitmap::from_words(seg.num_rows, buf_opt.unwrap()));
                let key = CacheKey {
                    segment_id: seg.id,
                    predicate: pred.clone(),
                };
                self.cache
                    .insert(key, Arc::clone(&bm), bm.byte_len(), raw_bytes);
                cached_bms.push(bm);
            } else {
                non_admitted.push(BoundRawPred::bind(seg, pred));
            }
        }
        let all_slices: Vec<&[u64]> = cached_bms.iter().map(|b| b.words()).collect();

        let eval_mask_word = |w: usize| -> u64 {
            let mut acc = u64::MAX;
            for s in &all_slices {
                acc &= s[w];
                if acc == 0 {
                    return 0;
                }
            }
            for p in &non_admitted {
                acc &= p.eval_word(w);
                if acc == 0 {
                    return 0;
                }
            }
            if (w + 1) * 64 > seg.num_rows {
                acc &= Bitmap::tail_mask(seg.num_rows);
            }
            acc
        };

        let value = match &query.agg {
            Aggregation::Count => {
                if non_admitted.is_empty() && !all_slices.is_empty() {
                    if num_words >= PARALLEL_WORD_THRESHOLD {
                        let chunk = 8192;
                        (0..num_words.div_ceil(chunk))
                            .into_par_iter()
                            .map(|c| {
                                let s = c * chunk;
                                let e = (s + chunk).min(num_words);
                                let sub: Vec<&[u64]> =
                                    all_slices.iter().map(|sl| &sl[s..e]).collect();
                                crate::simd::and_all_popcount_words(&sub)
                            })
                            .sum()
                    } else {
                        crate::simd::and_all_popcount_words(&all_slices)
                    }
                } else if num_words >= PARALLEL_WORD_THRESHOLD {
                    (0..num_words)
                        .into_par_iter()
                        .map(|w| eval_mask_word(w).count_ones() as u64)
                        .sum()
                } else {
                    (0..num_words)
                        .map(|w| eval_mask_word(w).count_ones() as u64)
                        .sum()
                }
            }
            Aggregation::Sum(col_name) => {
                let col = seg
                    .column(col_name)
                    .ok_or_else(|| format!("missing sum column: {col_name}"))?;
                bytes_accessed += col.raw_byte_len();
                match col {
                    ColumnData::U32 { raw, .. } => {
                        let slice = raw.as_slice();
                        let eval_w = |w: usize| -> u64 {
                            let m = eval_mask_word(w);
                            if m == 0 {
                                return 0;
                            }
                            let base = w * 64;
                            let end = (base + 64).min(slice.len());
                            crate::simd::masked_sum_u32_word(&slice[base..end], m)
                        };
                        if num_words >= PARALLEL_WORD_THRESHOLD {
                            (0..num_words).into_par_iter().map(eval_w).sum()
                        } else {
                            (0..num_words).map(eval_w).sum()
                        }
                    }
                    ColumnData::U8 { raw, .. } => {
                        let slice = raw.as_slice();
                        let eval_w = |w: usize| -> u64 {
                            let m = eval_mask_word(w);
                            if m == 0 {
                                return 0;
                            }
                            let base = w * 64;
                            let end = (base + 64).min(slice.len());
                            crate::simd::masked_sum_u8_word(&slice[base..end], m)
                        };
                        if num_words >= PARALLEL_WORD_THRESHOLD {
                            (0..num_words).into_par_iter().map(eval_w).sum()
                        } else {
                            (0..num_words).map(eval_w).sum()
                        }
                    }
                    ColumnData::U16 { .. } => {
                        return Err(format!("u16 SUM not implemented in fused-persist: {col_name}"))
                    }
                    ColumnData::Bool { .. } => {
                        return Err(format!("cannot SUM bool column: {col_name}"))
                    }
                }
            }
        };

        Ok(ExecutionResult {
            value,
            bytes_accessed,
            cache_hits: hits,
            cache_misses: misses,
        })
    }

    /// Strategy 3: Bitmap-first execution using bool columns, precomputed equality bitmaps,
    /// and the predicate BitmapCache. Uses fused multi-bitmap AND+popcount for COUNT.
    fn execute_cached_bitmaps(
        &mut self,
        seg: &Segment,
        query: &Query,
    ) -> Result<ExecutionResult, String> {
        let mut bytes_accessed = 0usize;
        let mut hits = 0u64;
        let mut misses = 0u64;

        // Fast path: flat conjunction + COUNT => fused multi-bitmap AND + popcount (zero intermediate writes).
        if let (Some(preds), Aggregation::Count) = (query.filter.as_conjunction(), &query.agg) {
            let mut bms = Vec::with_capacity(preds.len());
            for &p in &preds {
                let bm = self.resolve_pred_bitmap_raw(
                    seg,
                    p,
                    &mut bytes_accessed,
                    &mut hits,
                    &mut misses,
                )?;
                bms.push(bm);
            }
            let refs: Vec<&Bitmap> = bms.iter().map(|b| b.as_ref()).collect();
            let value = Bitmap::and_all_count(&refs);
            return Ok(ExecutionResult {
                value,
                bytes_accessed,
                cache_hits: hits,
                cache_misses: misses,
            });
        }

        let mask = self.eval_filter_bitmap(
            seg,
            &query.filter,
            false,
            &mut bytes_accessed,
            &mut hits,
            &mut misses,
        )?;

        let value = match &query.agg {
            Aggregation::Count => mask.count_ones(),
            Aggregation::Sum(col_name) => {
                let (sum, sum_bytes) = masked_sum_raw(seg, col_name, &mask)?;
                bytes_accessed += sum_bytes;
                sum
            }
        };

        Ok(ExecutionResult {
            value,
            bytes_accessed,
            cache_hits: hits,
            cache_misses: misses,
        })
    }

    /// Strategy 5: Hybrid BSI + BitmapCache (uses cache on hit, BSI on miss, BSI SUM).
    fn execute_bsi_with_cache(
        &mut self,
        seg: &Segment,
        query: &Query,
    ) -> Result<ExecutionResult, String> {
        let mut bytes_accessed = 0usize;
        let mut hits = 0u64;
        let mut misses = 0u64;

        let mask = self.eval_filter_bitmap(
            seg,
            &query.filter,
            true,
            &mut bytes_accessed,
            &mut hits,
            &mut misses,
        )?;

        let value = match &query.agg {
            Aggregation::Count => mask.count_ones(),
            Aggregation::Sum(col_name) => {
                let (sum, sum_bytes) = masked_sum_bsi(seg, col_name, &mask)?;
                bytes_accessed += sum_bytes;
                sum
            }
        };

        Ok(ExecutionResult {
            value,
            bytes_accessed,
            cache_hits: hits,
            cache_misses: misses,
        })
    }

    fn resolve_pred_bitmap_raw(
        &mut self,
        seg: &Segment,
        pred: &Predicate,
        bytes_accessed: &mut usize,
        hits: &mut u64,
        misses: &mut u64,
    ) -> Result<Arc<Bitmap>, String> {
        let bitmap_bytes = Bitmap::word_count_for(seg.num_rows) * 8;
        if let Some(pre) = lookup_precomputed_bitmap(seg, pred) {
            *bytes_accessed += bitmap_bytes;
            *hits += 1;
            return Ok(pre);
        }
        let key = CacheKey {
            segment_id: seg.id,
            predicate: pred.clone(),
        };
        if let Some(bm) = self.cache.get(&key) {
            *bytes_accessed += bitmap_bytes;
            *hits += 1;
            return Ok(Arc::clone(bm));
        }
        *misses += 1;
        let admit = self.cache.record_miss_and_should_admit(&key);
        let raw_bytes = seg
            .column(pred.column())
            .map(|c| c.raw_byte_len())
            .ok_or_else(|| format!("missing column: {}", pred.column()))?;
        *bytes_accessed += raw_bytes + bitmap_bytes;
        let bm = Arc::new(eval_pred_to_bitmap_raw(seg, pred));
        if admit {
            self.cache
                .insert(key, Arc::clone(&bm), bm.byte_len(), raw_bytes);
        }
        Ok(bm)
    }

    fn resolve_pred_bitmap_bsi(
        &mut self,
        seg: &Segment,
        pred: &Predicate,
        bytes_accessed: &mut usize,
        hits: &mut u64,
        misses: &mut u64,
    ) -> Result<Arc<Bitmap>, String> {
        let bitmap_bytes = Bitmap::word_count_for(seg.num_rows) * 8;
        if let Some(pre) = lookup_precomputed_bitmap(seg, pred) {
            *bytes_accessed += bitmap_bytes;
            *hits += 1;
            return Ok(pre);
        }
        let key = CacheKey {
            segment_id: seg.id,
            predicate: pred.clone(),
        };
        if let Some(bm) = self.cache.get(&key) {
            *bytes_accessed += bitmap_bytes;
            *hits += 1;
            return Ok(Arc::clone(bm));
        }
        *misses += 1;
        let admit = self.cache.record_miss_and_should_admit(&key);
        let (bm, bsi_bytes) = eval_pred_bsi(seg, pred)?;
        *bytes_accessed += bsi_bytes + bitmap_bytes;
        let bm = Arc::new(bm);
        if admit {
            self.cache
                .insert(key, Arc::clone(&bm), bm.byte_len(), bsi_bytes);
        }
        Ok(bm)
    }

    fn eval_filter_bitmap(
        &mut self,
        seg: &Segment,
        filter: &Filter,
        use_bsi: bool,
        bytes_accessed: &mut usize,
        hits: &mut u64,
        misses: &mut u64,
    ) -> Result<Arc<Bitmap>, String> {
        match filter {
            Filter::Pred(p) => {
                if use_bsi {
                    self.resolve_pred_bitmap_bsi(seg, p, bytes_accessed, hits, misses)
                } else {
                    self.resolve_pred_bitmap_raw(seg, p, bytes_accessed, hits, misses)
                }
            }
            Filter::And(children) => {
                let mut iter = children.iter();
                let first = iter
                    .next()
                    .ok_or_else(|| "empty AND filter".to_string())?;
                let mut acc =
                    self.eval_filter_bitmap(seg, first, use_bsi, bytes_accessed, hits, misses)?;
                for c in iter {
                    let rhs =
                        self.eval_filter_bitmap(seg, c, use_bsi, bytes_accessed, hits, misses)?;
                    acc = Arc::new(acc.and(&rhs));
                }
                Ok(acc)
            }
            Filter::Or(children) => {
                let mut iter = children.iter();
                let first = iter.next().ok_or_else(|| "empty OR filter".to_string())?;
                let mut acc =
                    self.eval_filter_bitmap(seg, first, use_bsi, bytes_accessed, hits, misses)?;
                for c in iter {
                    let rhs =
                        self.eval_filter_bitmap(seg, c, use_bsi, bytes_accessed, hits, misses)?;
                    acc = Arc::new(acc.or(&rhs));
                }
                Ok(acc)
            }
            Filter::Not(inner) => {
                let bm =
                    self.eval_filter_bitmap(seg, inner, use_bsi, bytes_accessed, hits, misses)?;
                Ok(Arc::new(bm.not()))
            }
        }
    }
}

/// Check if a predicate is directly satisfied by a bool column or precomputed equality bitmap.
fn lookup_precomputed_bitmap(seg: &Segment, pred: &Predicate) -> Option<Arc<Bitmap>> {
    match pred {
        Predicate::Bool { column, value } => match seg.column(column) {
            Some(ColumnData::Bool { bitmap }) => {
                if *value {
                    Some(Arc::new(bitmap.clone()))
                } else {
                    Some(Arc::new(bitmap.not()))
                }
            }
            _ => None,
        },
        Predicate::Int {
            column,
            op: CompareOp::Eq,
            value,
            ..
        } => match seg.column(column) {
            Some(ColumnData::U8 {
                eq_bitmaps: Some(bms),
                ..
            }) => {
                let idx = *value as usize;
                bms.get(idx).map(|b| Arc::new(b.clone()))
            }
            _ => None,
        },
        _ => None,
    }
}

fn eval_pred_bsi(seg: &Segment, pred: &Predicate) -> Result<(Bitmap, usize), String> {
    match pred {
        Predicate::Bool { column, value } => {
            let Some(ColumnData::Bool { bitmap }) = seg.column(column) else {
                return Err(format!("missing bool column: {column}"));
            };
            let bm = if *value {
                bitmap.clone()
            } else {
                bitmap.not()
            };
            Ok((bm, bitmap.byte_len()))
        }
        Predicate::Int {
            column,
            op,
            value,
            high,
        } => {
            let bsi = match seg.column(column) {
                Some(ColumnData::U8 { bsi: Some(b), .. })
                | Some(ColumnData::U16 { bsi: Some(b), .. })
                | Some(ColumnData::U32 { bsi: Some(b), .. }) => b,
                _ => return Err(format!("missing BSI for column: {column}")),
            };
            let bm = match op {
                CompareOp::Eq => bsi.eq(*value),
                CompareOp::Ne => bsi.ne(*value),
                CompareOp::Lt => bsi.lt(*value),
                CompareOp::LtEq => bsi.lte(*value),
                CompareOp::Gt => bsi.gt(*value),
                CompareOp::GtEq => bsi.gte(*value),
                CompareOp::Between => bsi.between(*value, high.unwrap_or(*value)),
            };
            Ok((bm, bsi.byte_len()))
        }
    }
}

fn eval_filter_bsi(
    seg: &Segment,
    filter: &Filter,
    bytes_accessed: &mut usize,
) -> Result<Bitmap, String> {
    match filter {
        Filter::Pred(p) => {
            let (bm, b) = eval_pred_bsi(seg, p)?;
            *bytes_accessed += b;
            Ok(bm)
        }
        Filter::And(children) => {
            let mut iter = children.iter();
            let first = iter.next().ok_or_else(|| "empty AND filter".to_string())?;
            let mut acc = eval_filter_bsi(seg, first, bytes_accessed)?;
            for c in iter {
                let rhs = eval_filter_bsi(seg, c, bytes_accessed)?;
                acc = acc.and(&rhs);
            }
            Ok(acc)
        }
        Filter::Or(children) => {
            let mut iter = children.iter();
            let first = iter.next().ok_or_else(|| "empty OR filter".to_string())?;
            let mut acc = eval_filter_bsi(seg, first, bytes_accessed)?;
            for c in iter {
                let rhs = eval_filter_bsi(seg, c, bytes_accessed)?;
                acc = acc.or(&rhs);
            }
            Ok(acc)
        }
        Filter::Not(inner) => Ok(eval_filter_bsi(seg, inner, bytes_accessed)?.not()),
    }
}

fn masked_sum_bsi(seg: &Segment, col_name: &str, mask: &Bitmap) -> Result<(u64, usize), String> {
    let bsi = match seg.column(col_name) {
        Some(ColumnData::U8 { bsi: Some(b), .. })
        | Some(ColumnData::U16 { bsi: Some(b), .. })
        | Some(ColumnData::U32 { bsi: Some(b), .. }) => b,
        _ => return Err(format!("missing BSI for sum column: {col_name}")),
    };
    let sum = bsi.sum_masked(mask);
    Ok((sum, mask.byte_len() + bsi.byte_len()))
}

/// Strategy 4: Pure Bit-Sliced Index execution (cold, no cache).
#[inline]
fn read_col_i64(col: &ColumnData, row: usize) -> i64 {
    match col {
        ColumnData::Bool { bitmap } => bitmap.get(row) as i64,
        ColumnData::U8 { raw, .. } => raw[row] as i64,
        ColumnData::U16 { raw, .. } => raw[row] as i64,
        ColumnData::U32 { raw, .. } => raw[row] as i64,
    }
}

#[inline]
fn read_col_u32_batch_contig(col: &ColumnData, base: usize, out: &mut [u32; EXPR_BATCH]) {
    match col {
        ColumnData::Bool { bitmap } => {
            let mut w = bitmap.words()[base >> 6];
            for dst in out.iter_mut() {
                *dst = (w & 1) as u32;
                w >>= 1;
            }
        }
        ColumnData::U8 { raw, .. } => {
            let src = &raw[base..base + EXPR_BATCH];
            for i in 0..EXPR_BATCH {
                out[i] = src[i] as u32;
            }
        }
        ColumnData::U16 { raw, .. } => {
            let src = &raw[base..base + EXPR_BATCH];
            for i in 0..EXPR_BATCH {
                out[i] = src[i] as u32;
            }
        }
        ColumnData::U32 { raw, .. } => {
            out.copy_from_slice(&raw[base..base + EXPR_BATCH]);
        }
    }
}

#[inline]
fn read_col_u32_batch_sel(col: &ColumnData, sel: &[usize], out: &mut [u32; EXPR_BATCH]) {
    let n = sel.len();
    match col {
        ColumnData::Bool { bitmap } => {
            for i in 0..n {
                out[i] = bitmap.get(sel[i]) as u32;
            }
        }
        ColumnData::U8 { raw, .. } => {
            let raw = raw.as_slice();
            for i in 0..n {
                out[i] = raw[sel[i]] as u32;
            }
        }
        ColumnData::U16 { raw, .. } => {
            let raw = raw.as_slice();
            for i in 0..n {
                out[i] = raw[sel[i]] as u32;
            }
        }
        ColumnData::U32 { raw, .. } => {
            let raw = raw.as_slice();
            for i in 0..n {
                out[i] = raw[sel[i]];
            }
        }
    }
}

#[inline]
fn fill_packed_keys_contig(
    c0: &ColumnData,
    c1: Option<&ColumnData>,
    base: usize,
    out: &mut [u64; EXPR_BATCH],
) {
    let mut k0 = [0u32; EXPR_BATCH];
    read_col_u32_batch_contig(c0, base, &mut k0);
    if let Some(col1) = c1 {
        let mut k1 = [0u32; EXPR_BATCH];
        read_col_u32_batch_contig(col1, base, &mut k1);
        for i in 0..EXPR_BATCH {
            out[i] = (k0[i] as u64) | ((k1[i] as u64) << 32);
        }
    } else {
        for i in 0..EXPR_BATCH {
            out[i] = k0[i] as u64;
        }
    }
}

#[inline]
fn fill_packed_keys_sel(
    c0: &ColumnData,
    c1: Option<&ColumnData>,
    sel: &[usize],
    out: &mut [u64; EXPR_BATCH],
) {
    let n = sel.len();
    let mut k0 = [0u32; EXPR_BATCH];
    read_col_u32_batch_sel(c0, sel, &mut k0);
    if let Some(col1) = c1 {
        let mut k1 = [0u32; EXPR_BATCH];
        read_col_u32_batch_sel(col1, sel, &mut k1);
        for i in 0..n {
            out[i] = (k0[i] as u64) | ((k1[i] as u64) << 32);
        }
    } else {
        for i in 0..n {
            out[i] = k0[i] as u64;
        }
    }
}

#[inline]
fn read_col_batch_contig(col: &ColumnData, base: usize, out: &mut [i64; EXPR_BATCH]) {
    match col {
        ColumnData::Bool { bitmap } => {
            let mut w = bitmap.words()[base >> 6];
            for dst in out.iter_mut() {
                *dst = (w & 1) as i64;
                w >>= 1;
            }
        }
        ColumnData::U8 { raw, .. } => {
            let src = &raw[base..base + EXPR_BATCH];
            for i in 0..EXPR_BATCH {
                out[i] = src[i] as i64;
            }
        }
        ColumnData::U16 { raw, .. } => {
            let src = &raw[base..base + EXPR_BATCH];
            for i in 0..EXPR_BATCH {
                out[i] = src[i] as i64;
            }
        }
        ColumnData::U32 { raw, .. } => {
            let src = &raw[base..base + EXPR_BATCH];
            for i in 0..EXPR_BATCH {
                out[i] = src[i] as i64;
            }
        }
    }
}

#[inline]
fn read_col_batch_sel(col: &ColumnData, sel: &[usize], out: &mut [i64; EXPR_BATCH]) {
    let n = sel.len();
    match col {
        ColumnData::Bool { bitmap } => {
            for i in 0..n {
                out[i] = bitmap.get(sel[i]) as i64;
            }
        }
        ColumnData::U8 { raw, .. } => {
            let raw = raw.as_slice();
            for i in 0..n {
                out[i] = raw[sel[i]] as i64;
            }
        }
        ColumnData::U16 { raw, .. } => {
            let raw = raw.as_slice();
            for i in 0..n {
                out[i] = raw[sel[i]] as i64;
            }
        }
        ColumnData::U32 { raw, .. } => {
            let raw = raw.as_slice();
            for i in 0..n {
                out[i] = raw[sel[i]] as i64;
            }
        }
    }
}

/// Flat open-addressed hash table for 1- or 2-column integer `GROUP BY` keys packed into `u64`.
/// Eliminates per-row heap allocations (`Vec<i64>`) and SipHash overhead.
struct FastGroupTable {
    keys: Vec<u64>,
    occupied: Vec<bool>,
    states: Vec<PartialAggState>,
    agg_kinds: Vec<AggKind>,
    len: usize,
    mask: usize,
}

impl FastGroupTable {
    fn new(agg_kinds: &[AggKind]) -> Self {
        let cap = 64usize;
        let num_aggs = agg_kinds.len();
        Self {
            keys: vec![0; cap],
            occupied: vec![false; cap],
            states: vec![PartialAggState::Count(0); cap * num_aggs],
            agg_kinds: agg_kinds.to_vec(),
            len: 0,
            mask: cap - 1,
        }
    }

    #[inline(always)]
    fn hash_key(k: u64) -> usize {
        // Fast multiplicative mix (Fibonacci hashing).
        let h = k.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        (h ^ (h >> 32)) as usize
    }

    #[inline]
    fn get_or_insert_slot(&mut self, key: u64) -> usize {
        if (self.len + 1) * 10 >= self.keys.len() * 7 {
            self.grow();
        }
        let mut idx = Self::hash_key(key) & self.mask;
        loop {
            if !self.occupied[idx] {
                self.occupied[idx] = true;
                self.keys[idx] = key;
                let base = idx * self.agg_kinds.len();
                for (a, &kind) in self.agg_kinds.iter().enumerate() {
                    self.states[base + a] = PartialAggState::empty(kind);
                }
                self.len += 1;
                return idx;
            }
            if self.keys[idx] == key {
                return idx;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[cold]
    fn grow(&mut self) {
        let old_cap = self.keys.len();
        let new_cap = old_cap * 2;
        let new_mask = new_cap - 1;
        let num_aggs = self.agg_kinds.len();
        let mut new_keys = vec![0u64; new_cap];
        let mut new_occ = vec![false; new_cap];
        let mut new_states = vec![PartialAggState::Count(0); new_cap * num_aggs];

        for old_idx in 0..old_cap {
            if !self.occupied[old_idx] {
                continue;
            }
            let k = self.keys[old_idx];
            let mut idx = Self::hash_key(k) & new_mask;
            while new_occ[idx] {
                idx = (idx + 1) & new_mask;
            }
            new_occ[idx] = true;
            new_keys[idx] = k;
            let src_base = old_idx * num_aggs;
            let dst_base = idx * num_aggs;
            new_states[dst_base..dst_base + num_aggs]
                .copy_from_slice(&self.states[src_base..src_base + num_aggs]);
        }

        self.keys = new_keys;
        self.occupied = new_occ;
        self.states = new_states;
        self.mask = new_mask;
    }

    #[inline(always)]
    fn state_mut(&mut self, slot: usize, agg_idx: usize) -> &mut PartialAggState {
        let idx = slot * self.agg_kinds.len() + agg_idx;
        &mut self.states[idx]
    }

    fn merge_from(&mut self, other: &Self) {
        let num_aggs = self.agg_kinds.len();
        for slot in 0..other.keys.len() {
            if !other.occupied[slot] {
                continue;
            }
            let dst_slot = self.get_or_insert_slot(other.keys[slot]);
            let src_base = slot * num_aggs;
            let dst_base = dst_slot * num_aggs;
            for a in 0..num_aggs {
                self.states[dst_base + a].merge(other.states[src_base + a]);
            }
        }
    }

    fn into_hashmap(self, num_group_cols: usize) -> HashMap<Vec<i64>, Vec<PartialAggState>> {
        let num_aggs = self.agg_kinds.len();
        let mut out = HashMap::with_capacity(self.len);
        for slot in 0..self.keys.len() {
            if !self.occupied[slot] {
                continue;
            }
            let k = self.keys[slot];
            let key_vec = if num_group_cols == 1 {
                vec![k as u32 as i64]
            } else {
                vec![(k as u32) as i64, ((k >> 32) as u32) as i64]
            };
            let base = slot * num_aggs;
            let vals = self.states[base..base + num_aggs].to_vec();
            out.insert(key_vec, vals);
        }
        out
    }
}

#[inline]
fn eval_norm_inline(expr: &NormalizedExpr, cols: &[&ColumnData], consts: &[i64], row: usize) -> i64 {
    match expr {
        NormalizedExpr::Col(idx) => read_col_i64(cols[*idx], row),
        NormalizedExpr::Const(idx) => consts[*idx],
        NormalizedExpr::Binary { left, op, right } => {
            let l = eval_norm_inline(left, cols, consts, row);
            let r = eval_norm_inline(right, cols, consts, row);
            match op {
                crate::expr::ArithOp::Add => l.wrapping_add(r),
                crate::expr::ArithOp::Sub => l.wrapping_sub(r),
                crate::expr::ArithOp::Mul => l.wrapping_mul(r),
                crate::expr::ArithOp::Div => {
                    if r == 0 {
                        0
                    } else {
                        l / r
                    }
                }
            }
        }
    }
}

#[inline]
fn update_partial(state: &mut PartialAggState, v: i64) {
    match state {
        PartialAggState::Count(c) => *c += 1,
        PartialAggState::Sum { sum, count } | PartialAggState::Avg { sum, count } => {
            *sum = sum.wrapping_add(v);
            *count += 1;
        }
        PartialAggState::Min(cur) => {
            *cur = Some(cur.map_or(v, |x| x.min(v)));
        }
        PartialAggState::Max(cur) => {
            *cur = Some(cur.map_or(v, |x| x.max(v)));
        }
    }
}

fn masked_sum_bsi_or_raw(seg: &Segment, col_name: &str, mask: &Bitmap) -> Result<(u64, usize), String> {
    match seg.column(col_name) {
        Some(ColumnData::U8 { bsi: Some(_), .. })
        | Some(ColumnData::U16 { bsi: Some(_), .. })
        | Some(ColumnData::U32 { bsi: Some(_), .. }) => masked_sum_bsi(seg, col_name, mask),
        _ => masked_sum_raw(seg, col_name, mask),
    }
}

fn masked_minmax_bsi_or_raw(
    seg: &Segment,
    col_name: &str,
    mask: &Bitmap,
    is_max: bool,
) -> Result<(Option<u64>, usize), String> {
    match seg.column(col_name) {
        Some(ColumnData::U8 { bsi: Some(b), .. })
        | Some(ColumnData::U16 { bsi: Some(b), .. })
        | Some(ColumnData::U32 { bsi: Some(b), .. }) => {
            let v = if is_max {
                b.max_masked(mask)
            } else {
                b.min_masked(mask)
            };
            Ok((v, mask.byte_len() + b.byte_len()))
        }
        Some(col) => {
            let m_words = mask.words();
            let mut best: Option<u64> = None;
            for (w, &word) in m_words.iter().enumerate() {
                let mut m = word;
                let base = w * 64;
                while m != 0 {
                    let r = base + m.trailing_zeros() as usize;
                    let v = read_col_i64(col, r) as u64;
                    best = Some(match best {
                        Some(cur) => if is_max { cur.max(v) } else { cur.min(v) },
                        None => v,
                    });
                    m &= m - 1;
                }
            }
            Ok((best, mask.byte_len() + col.raw_byte_len()))
        }
        None => Err(format!("missing column '{col_name}'")),
    }
}

fn execute_bsi(seg: &Segment, query: &Query) -> Result<ExecutionResult, String> {
    let mut bytes_accessed = 0usize;
    let mask = eval_filter_bsi(seg, &query.filter, &mut bytes_accessed)?;
    let value = match &query.agg {
        Aggregation::Count => mask.count_ones(),
        Aggregation::Sum(col_name) => {
            let (sum, sum_bytes) = masked_sum_bsi(seg, col_name, &mask)?;
            bytes_accessed += sum_bytes;
            sum
        }
    };
    Ok(ExecutionResult {
        value,
        bytes_accessed,
        cache_hits: 0,
        cache_misses: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::datagen::{generate_customers_segment, BuildOptions};
    use crate::query::col;

    #[test]
    fn all_cpu_strategies_match_exactly() {
        let seg = Arc::new(generate_customers_segment(
            25_003, // non-multiple of 64 to exercise tail masks
            BuildOptions::default(),
        ));
        let mut backend = CpuBackend::default();
        let res = backend.load_segment(seg).unwrap();

        let queries = vec![
            Query::new(
                "q1_bool_eq_count",
                Filter::and(vec![
                    col("married").is_true(),
                    col("owns_house").is_true(),
                    col("state").eq(5),
                ]),
                Aggregation::Count,
            ),
            Query::new(
                "q2_range_bool_count",
                Filter::and(vec![
                    col("age").gte(30),
                    col("married").is_true(),
                    col("owns_house").is_true(),
                ]),
                Aggregation::Count,
            ),
            Query::new(
                "q3_range_bool_sum",
                Filter::and(vec![
                    col("age").gte(30),
                    col("married").is_true(),
                    col("owns_house").is_true(),
                ]),
                Aggregation::Sum("income".into()),
            ),
            Query::new(
                "q4_between_income_sum",
                Filter::and(vec![
                    col("age").between(25, 55),
                    col("income").gte(500_000),
                    col("married").is_false(),
                ]),
                Aggregation::Sum("income".into()),
            ),
            Query::new(
                "q5_or_not",
                Filter::and(vec![
                    Filter::or(vec![col("state").eq(1), col("state").eq(2)]),
                    Filter::not(col("age").lt(40)),
                ]),
                Aggregation::Count,
            ),
        ];

        for q in &queries {
            backend.clear_cache();
            let baseline = backend.execute(&res, q, Strategy::RawFusedScan).unwrap().value;
            for &strat in &Strategy::ALL {
                // Run twice per strategy to test both cold (cache miss) and warm (cache hit) paths.
                let cold = backend.execute(&res, q, strat).unwrap().value;
                let warm = backend.execute(&res, q, strat).unwrap().value;
                assert_eq!(cold, baseline, "cold mismatch for {} on {}", strat, q.name);
                assert_eq!(warm, baseline, "warm mismatch for {} on {}", strat, q.name);
            }
        }
    }
}

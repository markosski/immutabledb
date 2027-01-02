use crate::backend::{AggPlanItem, ExecutionBackend, ExecutionResult, SegmentAggOutput, Strategy};
use crate::bitmap::{AlignedVec, Bitmap};
use crate::cache::{BitmapCache, CacheKey, CachePolicy, CacheStats};
use crate::expr::{
    eval_masked_expr_agg_cpu, eval_masked_expr_agg_cpu_range, eval_masked_expr_agg_cpu_seq,
    eval_norm_batch_contig, eval_norm_batch_sel, AggKind, BoundGroupKey, NormalizedExpr,
    PartialAggState, EXPR_BATCH,
};
use crate::query::{Aggregation, CompareOp, Filter, Predicate, Query};
use crate::segment::{ColumnData, DictCodeRange, DictCodes, Segment};
use crate::tpch::{TpchQ1Group, TpchQ1Result, DATE_1994_01_01, DATE_1995_01_01, DATE_1998_09_02};
use crate::zonemap::SegmentZoneMap;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

const PARALLEL_WORD_THRESHOLD: usize = 2_048;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExecMode {
    Parallel,
    #[expect(dead_code, reason = "kept for single-segment sequential fallback helpers")]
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
        group_by: &[BoundGroupKey],
        aggs: &[AggPlanItem],
        strategy: Strategy,
    ) -> Result<SegmentAggOutput, String> {
        let seg = &resident.segment;
        let mut bytes_accessed = 0usize;
        let mut hits = 0u64;
        let mut misses = 0u64;

        let mask = match filter {
            Some(f) => Some(match strategy {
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
            }),
            None => None,
        };

        execute_aggs_with_mask(
            seg,
            None,
            mask.as_deref(),
            group_by,
            aggs,
            bytes_accessed,
            hits,
            misses,
            ExecMode::Parallel,
        )
    }

    /// Try to resolve a segment's filter purely from the in-memory predicate cache
    /// (zero BSI/raw scans, zero allocations on warm hits). Returns `Ok(None)` if any
    /// leaf predicate is a cache miss and requires parallel evaluation.
    pub(crate) fn try_resolve_filter_cached(
        &mut self,
        seg: &Segment,
        zone_map: Option<&SegmentZoneMap>,
        filter: Option<&Filter>,
        strategy: Strategy,
    ) -> Result<Option<(ResolvedMask, usize, u64)>, String> {
        let Some(f) = filter else {
            return Ok(Some((ResolvedMask::All, 0, 0)));
        };
        if matches!(strategy, Strategy::Bsi) {
            return Ok(None);
        }
        if zone_map.is_some_and(|zm| zm.must_match_filter(f)) {
            return Ok(Some((ResolvedMask::All, 0, 0)));
        }
        let mut bytes_accessed = 0usize;
        let mut hits = 0u64;
        match try_resolve_filter_cached_inner(
            &mut self.cache,
            seg,
            zone_map,
            f,
            &mut bytes_accessed,
            &mut hits,
        )? {
            Some(mask) => Ok(Some((mask, bytes_accessed, hits))),
            None => Ok(None),
        }
    }

    /// Resolve a segment's filter into a `ResolvedMask` (keeping conjunctions of leaf
    /// bitmaps un-materialized so sub-segment morsels can AND them on the fly in registers).
    pub(crate) fn resolve_filter_morsel(
        cpu_lock: &Mutex<CpuBackend>,
        seg: &Segment,
        zone_map: Option<&SegmentZoneMap>,
        filter: Option<&Filter>,
        strategy: Strategy,
    ) -> Result<(ResolvedMask, usize, u64, u64), String> {
        let mut bytes_accessed = 0usize;
        let mut hits = 0u64;
        let mut misses = 0u64;
        let resolved = match filter {
            None => ResolvedMask::All,
            Some(f) => {
                if zone_map.is_some_and(|zm| zm.must_match_filter(f)) {
                    ResolvedMask::All
                } else {
                    resolve_filter_morsel_inner(
                        cpu_lock,
                        seg,
                        zone_map,
                        f,
                        strategy,
                        &mut bytes_accessed,
                        &mut hits,
                        &mut misses,
                    )?
                }
            }
        };
        Ok((resolved, bytes_accessed, hits, misses))
    }

    /// Execute a sub-segment word range `[ws..we)` using a pre-resolved `ResolvedMask`
    /// directly into a reusable thread-local `MorselAggAcc` (completely lock-free).
    #[expect(
        clippy::too_many_arguments,
        reason = "morsel range worker entry point passing segment, resolved mask, plan, and accumulator"
    )]
    pub(crate) fn execute_morsel_range_into(
        seg: &Segment,
        mask: &ResolvedMask,
        group_by: &[BoundGroupKey],
        aggs: &[AggPlanItem],
        dedup: &DedupAggPlan,
        ws: usize,
        we: usize,
        acc: &mut MorselAggAcc,
    ) -> Result<(), String> {
        if ws >= we {
            return Ok(());
        }
        if group_by.is_empty() {
            return execute_ungrouped_range_into_acc(seg, mask, aggs, ws, we, acc);
        }
        execute_grouped_range_into_acc(seg, mask, group_by, aggs, dedup, ws, we, acc)
    }

    /// Morsel-driven per-segment CPU aggregate executor that accumulates directly into
    /// a reusable thread-local `MorselAggAcc` (avoiding per-segment hash table rebuilds
    /// and conversions across segments handled by the same Rayon worker).
    #[expect(
        clippy::too_many_arguments,
        reason = "morsel worker entry point passing segment, plan, and reusable thread-local accumulator"
    )]
    pub(crate) fn execute_aggs_morsel_into(
        cpu_lock: &Mutex<CpuBackend>,
        seg: &Segment,
        zone_map: Option<&SegmentZoneMap>,
        filter: Option<&Filter>,
        group_by: &[BoundGroupKey],
        aggs: &[AggPlanItem],
        dedup: &DedupAggPlan,
        strategy: Strategy,
        acc: &mut MorselAggAcc,
    ) -> Result<(), String> {
        let (mask, bytes_accessed, hits, misses) =
            Self::resolve_filter_morsel(cpu_lock, seg, zone_map, filter, strategy)?;

        acc.bytes_accessed += bytes_accessed;
        acc.cache_hits += hits;
        acc.cache_misses += misses;

        let num_words = Bitmap::word_count_for(seg.num_rows);
        Self::execute_morsel_range_into(seg, &mask, group_by, aggs, dedup, 0, num_words, acc)
    }

    /// Morsel-driven per-segment CPU aggregate executor designed to be called
    /// concurrently across multiple segments from a single outer Rayon `par_iter`.
    /// Acquires `cpu_lock` only for nanosecond predicate-bitmap cache lookups/inserts
    /// and runs all bitmap operations and aggregations sequentially on the caller thread
    /// with zero nested Rayon barriers.
    pub fn execute_aggs_morsel(
        cpu_lock: &Mutex<CpuBackend>,
        seg: &Segment,
        zone_map: Option<&SegmentZoneMap>,
        filter: Option<&Filter>,
        group_by: &[BoundGroupKey],
        aggs: &[AggPlanItem],
        strategy: Strategy,
    ) -> Result<SegmentAggOutput, String> {
        let dedup = DedupAggPlan::from_aggs(aggs);
        let direct_spec = zone_map.and_then(|zm| DirectGroupSpec::from_zone_maps(group_by, &[zm]));
        let mut acc = MorselAggAcc::new(group_by.len(), direct_spec, &dedup);
        Self::execute_aggs_morsel_into(
            cpu_lock, seg, zone_map, filter, group_by, aggs, &dedup, strategy, &mut acc,
        )?;
        Ok(acc.into_output(&dedup))
    }
}

/// Pre-resolved per-segment filter mask for sub-segment CPU morsels.
/// Keeps conjunctions of cached/BSI bitmaps un-materialized so morsels AND them
/// word-by-word in registers without allocating a 125 KB intermediate bitmap.
pub(crate) enum ResolvedMask {
    All,
    Single(Arc<Bitmap>),
    AndAll(Vec<Arc<Bitmap>>),
}

impl ResolvedMask {
    #[inline(always)]
    fn word_at(&self, w: usize, num_rows: usize) -> u64 {
        match self {
            ResolvedMask::All => {
                if (w + 1) * 64 <= num_rows {
                    u64::MAX
                } else {
                    Bitmap::tail_mask(num_rows)
                }
            }
            ResolvedMask::Single(bm) => bm.words()[w],
            ResolvedMask::AndAll(bms) => match bms.as_slice() {
                [b0, b1] => b0.words()[w] & b1.words()[w],
                [b0, b1, b2] => b0.words()[w] & b1.words()[w] & b2.words()[w],
                [b0, b1, b2, b3] => b0.words()[w] & b1.words()[w] & b2.words()[w] & b3.words()[w],
                many => {
                    let mut acc = many[0].words()[w];
                    if acc != 0 {
                        for b in &many[1..] {
                            acc &= b.words()[w];
                            if acc == 0 {
                                break;
                            }
                        }
                    }
                    acc
                }
            },
        }
    }

    fn count_ones_range(&self, ws: usize, we: usize, num_rows: usize) -> u64 {
        if ws >= we {
            return 0;
        }
        match self {
            ResolvedMask::All => {
                let start_row = ws * 64;
                let end_row = (we * 64).min(num_rows);
                end_row.saturating_sub(start_row) as u64
            }
            ResolvedMask::Single(bm) => crate::simd::popcount_words(&bm.words()[ws..we]),
            ResolvedMask::AndAll(bms) => {
                let slices: Vec<&[u64]> = bms.iter().map(|b| &b.words()[ws..we]).collect();
                crate::simd::and_all_popcount_words(&slices)
            }
        }
    }

    fn fill_chunk_mask(&self, ws: usize, we: usize, num_rows: usize, out: &mut [u64]) {
        for (i, w) in (ws..we).enumerate() {
            out[i] = self.word_at(w, num_rows);
        }
    }
}

fn try_resolve_filter_cached_inner(
    cache: &mut BitmapCache<Arc<Bitmap>>,
    seg: &Segment,
    zone_map: Option<&SegmentZoneMap>,
    filter: &Filter,
    bytes_accessed: &mut usize,
    hits: &mut u64,
) -> Result<Option<ResolvedMask>, String> {
    if zone_map.is_some_and(|zm| zm.must_match_filter(filter)) {
        return Ok(Some(ResolvedMask::All));
    }
    match filter {
        Filter::Pred(pred) => {
            let bitmap_bytes = Bitmap::word_count_for(seg.num_rows) * 8;
            if let Some(pre) = lookup_precomputed_bitmap_seq(seg, pred) {
                *bytes_accessed += bitmap_bytes;
                *hits += 1;
                return Ok(Some(ResolvedMask::Single(pre)));
            }
            let key = CacheKey {
                segment_id: seg.id,
                predicate: pred.clone(),
            };
            if let Some(bm) = cache.get_if_present(&key) {
                *bytes_accessed += bitmap_bytes;
                *hits += 1;
                return Ok(Some(ResolvedMask::Single(Arc::clone(bm))));
            }
            Ok(None)
        }
        Filter::And(children) => {
            if children.is_empty() {
                return Err("empty AND filter".to_string());
            }
            let mut leaves: Vec<Arc<Bitmap>> = Vec::with_capacity(children.len());
            for c in children {
                let Some(part) =
                    try_resolve_filter_cached_inner(cache, seg, zone_map, c, bytes_accessed, hits)?
                else {
                    return Ok(None);
                };
                match part {
                    ResolvedMask::All => {}
                    ResolvedMask::Single(bm) => leaves.push(bm),
                    ResolvedMask::AndAll(mut more) => leaves.append(&mut more),
                }
            }
            Ok(Some(match leaves.len() {
                0 => ResolvedMask::All,
                1 => ResolvedMask::Single(leaves.pop().unwrap()),
                _ => ResolvedMask::AndAll(leaves),
            }))
        }
        Filter::Or(_) | Filter::Not(_) => Ok(None),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "recursive filter resolver carrying segment context, zone map, and cache counters"
)]
fn resolve_filter_morsel_inner(
    cpu_lock: &Mutex<CpuBackend>,
    seg: &Segment,
    zone_map: Option<&SegmentZoneMap>,
    filter: &Filter,
    strategy: Strategy,
    bytes_accessed: &mut usize,
    hits: &mut u64,
    misses: &mut u64,
) -> Result<ResolvedMask, String> {
    if zone_map.is_some_and(|zm| zm.must_match_filter(filter)) {
        return Ok(ResolvedMask::All);
    }
    if let Filter::And(children) = filter {
        if children.is_empty() {
            return Err("empty AND filter".to_string());
        }
        let mut leaves: Vec<Arc<Bitmap>> = Vec::with_capacity(children.len());
        for c in children {
            match resolve_filter_morsel_inner(
                cpu_lock,
                seg,
                zone_map,
                c,
                strategy,
                bytes_accessed,
                hits,
                misses,
            )? {
                ResolvedMask::All => {}
                ResolvedMask::Single(bm) => leaves.push(bm),
                ResolvedMask::AndAll(mut more) => leaves.append(&mut more),
            }
        }
        return Ok(match leaves.len() {
            0 => ResolvedMask::All,
            1 => ResolvedMask::Single(leaves.pop().unwrap()),
            _ => ResolvedMask::AndAll(leaves),
        });
    }
    match eval_filter_morsel(
        cpu_lock,
        seg,
        zone_map,
        filter,
        strategy,
        bytes_accessed,
        hits,
        misses,
    )? {
        None => Ok(ResolvedMask::All),
        Some(bm) => Ok(ResolvedMask::Single(bm)),
    }
}

/// Returns `Ok(None)` when the filter is guaranteed to match every row in `seg` via `zone_map`.
#[expect(
    clippy::too_many_arguments,
    reason = "recursive filter evaluator carrying segment context, zone map, and cache counters"
)]
fn eval_filter_morsel(
    cpu_lock: &Mutex<CpuBackend>,
    seg: &Segment,
    zone_map: Option<&SegmentZoneMap>,
    filter: &Filter,
    strategy: Strategy,
    bytes_accessed: &mut usize,
    hits: &mut u64,
    misses: &mut u64,
) -> Result<Option<Arc<Bitmap>>, String> {
    if zone_map.is_some_and(|zm| zm.must_match_filter(filter)) {
        return Ok(None);
    }
    match filter {
        Filter::Pred(pred) => {
            if matches!(strategy, Strategy::Bsi) {
                let (bm, b) = eval_pred_bsi_seq(seg, pred)?;
                *bytes_accessed += b;
                return Ok(Some(Arc::new(bm)));
            }
            let bitmap_bytes = Bitmap::word_count_for(seg.num_rows) * 8;
            if let Some(pre) = lookup_precomputed_bitmap_seq(seg, pred) {
                *bytes_accessed += bitmap_bytes;
                *hits += 1;
                return Ok(Some(pre));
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
                return Ok(Some(bm));
            }
            *misses += 1;
            let admit = {
                let mut cpu = cpu_lock.lock().expect("cpu backend lock poisoned");
                cpu.cache.record_miss_and_should_admit(&key)
            };
            let (bm, saved_bytes) = if matches!(strategy, Strategy::BsiWithCache) {
                eval_pred_bsi_seq(seg, pred)?
            } else {
                let raw_bytes = seg
                    .column(pred.column())
                    .map(|c| c.raw_byte_len())
                    .ok_or_else(|| format!("missing column: {}", pred.column()))?;
                (eval_pred_to_bitmap_raw_seq(seg, pred), raw_bytes)
            };
            *bytes_accessed += saved_bytes + bitmap_bytes;
            let bm = Arc::new(bm);
            if admit {
                let mut cpu = cpu_lock.lock().expect("cpu backend lock poisoned");
                cpu.cache
                    .insert(key, Arc::clone(&bm), bm.byte_len(), saved_bytes);
            }
            Ok(Some(bm))
        }
        Filter::And(children) => {
            if children.is_empty() {
                return Err("empty AND filter".to_string());
            }
            let mut first_bm: Option<Arc<Bitmap>> = None;
            let mut acc: Option<Bitmap> = None;
            for c in children {
                let Some(rhs) = eval_filter_morsel(
                    cpu_lock,
                    seg,
                    zone_map,
                    c,
                    strategy,
                    bytes_accessed,
                    hits,
                    misses,
                )?
                else {
                    // Child matches every row in this segment; skip it.
                    continue;
                };
                if let Some(ref mut owned) = acc {
                    owned.and_assign_seq(&rhs);
                } else if let Some(first) = first_bm.take() {
                    acc = Some(first.and_seq(&rhs));
                } else {
                    first_bm = Some(rhs);
                }
            }
            if let Some(owned) = acc {
                Ok(Some(Arc::new(owned)))
            } else {
                Ok(first_bm)
            }
        }
        Filter::Or(children) => {
            if children.is_empty() {
                return Err("empty OR filter".to_string());
            }
            let mut first_bm: Option<Arc<Bitmap>> = None;
            let mut acc: Option<Bitmap> = None;
            for c in children {
                let Some(rhs) = eval_filter_morsel(
                    cpu_lock,
                    seg,
                    zone_map,
                    c,
                    strategy,
                    bytes_accessed,
                    hits,
                    misses,
                )?
                else {
                    // One OR branch matches every row => entire OR matches every row.
                    return Ok(None);
                };
                if let Some(ref mut owned) = acc {
                    owned.or_assign_seq(&rhs);
                } else if let Some(first) = first_bm.take() {
                    acc = Some(first.or_seq(&rhs));
                } else {
                    first_bm = Some(rhs);
                }
            }
            if let Some(owned) = acc {
                Ok(Some(Arc::new(owned)))
            } else {
                Ok(first_bm)
            }
        }
        Filter::Not(inner) => {
            match eval_filter_morsel(
                cpu_lock,
                seg,
                zone_map,
                inner,
                strategy,
                bytes_accessed,
                hits,
                misses,
            )? {
                Some(bm) => Ok(Some(Arc::new(bm.not_seq()))),
                None => Ok(Some(Arc::new(Bitmap::new_zeroed(seg.num_rows)))),
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal aggregate helper passing segment context and cache counters"
)]
fn execute_aggs_with_mask(
    seg: &Segment,
    zone_map: Option<&SegmentZoneMap>,
    mask: Option<&Bitmap>,
    group_by: &[BoundGroupKey],
    aggs: &[AggPlanItem],
    mut bytes_accessed: usize,
    hits: u64,
    misses: u64,
    mode: ExecMode,
) -> Result<SegmentAggOutput, String> {
    if group_by.is_empty() {
        let owned_ones;
        let mask_ref = match mask {
            Some(m) => m,
            None => {
                // Only allocate all-ones bitmap if an ungrouped agg actually needs a mask.
                let needs_mask = aggs.iter().any(|a| a.kind != AggKind::Count);
                if !needs_mask {
                    let states = vec![PartialAggState::Count(seg.num_rows as u64); aggs.len()];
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
                owned_ones = Bitmap::new_ones(seg.num_rows);
                &owned_ones
            }
        };
        let row_count = match mask {
            None => seg.num_rows as u64,
            Some(m) => match mode {
                ExecMode::Parallel => m.count_ones(),
                ExecMode::Sequential => m.count_ones_seq(),
            },
        };
        let mut states = Vec::with_capacity(aggs.len());
        for agg in aggs {
            let st = match agg.kind {
                AggKind::Count => PartialAggState::Count(row_count),
                _ => {
                    if let Some(col_name) = agg.expr.as_ref().and_then(|e| e.as_simple_column()) {
                        match agg.kind {
                            AggKind::Sum => {
                                let (s, sb) =
                                    masked_sum_bsi_or_raw(seg, col_name, mask_ref, mode)?;
                                bytes_accessed += sb;
                                PartialAggState::Sum {
                                    sum: s as i64,
                                    count: row_count,
                                }
                            }
                            AggKind::Avg => {
                                let (s, sb) =
                                    masked_sum_i128_bsi_or_raw(seg, col_name, mask_ref, mode)?;
                                bytes_accessed += sb;
                                PartialAggState::Avg {
                                    sum: s,
                                    count: row_count,
                                }
                            }
                            AggKind::Min => {
                                let (v, mb) =
                                    masked_minmax_bsi_or_raw(seg, col_name, mask_ref, false)?;
                                bytes_accessed += mb;
                                PartialAggState::Min(v)
                            }
                            AggKind::Max => {
                                let (v, mb) =
                                    masked_minmax_bsi_or_raw(seg, col_name, mask_ref, true)?;
                                bytes_accessed += mb;
                                PartialAggState::Max(v)
                            }
                            AggKind::Count => unreachable!(),
                        }
                    } else if let Some(bound) = &agg.bound {
                        let (st, eb) = match mode {
                            ExecMode::Parallel => eval_masked_expr_agg_cpu(seg, bound, mask_ref)?,
                            ExecMode::Sequential => {
                                eval_masked_expr_agg_cpu_seq(seg, bound, mask_ref)?
                            }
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

    let dedup = DedupAggPlan::from_aggs(aggs);
    let direct_spec = zone_map.and_then(|zm| DirectGroupSpec::from_zone_maps(group_by, &[zm]));
    let chunk_w = 1024;
    let num_words = Bitmap::word_count_for(seg.num_rows);
    let resolved = match mask {
        None => ResolvedMask::All,
        Some(bm) => ResolvedMask::Single(Arc::new(bm.clone())),
    };

    let mut acc = match mode {
        ExecMode::Sequential => {
            let mut acc = MorselAggAcc::new(group_by.len(), direct_spec, &dedup);
            execute_grouped_range_into_acc(
                seg, &resolved, group_by, aggs, &dedup, 0, num_words, &mut acc,
            )?;
            acc
        }
        ExecMode::Parallel => {
            let results: Result<Vec<MorselAggAcc>, String> = (0..num_words.div_ceil(chunk_w))
                .into_par_iter()
                .map(|c| {
                    let ws = c * chunk_w;
                    let we = (ws + chunk_w).min(num_words);
                    let mut local = MorselAggAcc::new(group_by.len(), direct_spec, &dedup);
                    execute_grouped_range_into_acc(
                        seg, &resolved, group_by, aggs, &dedup, ws, we, &mut local,
                    )?;
                    Ok(local)
                })
                .collect();
            let mut merged = MorselAggAcc::new(group_by.len(), direct_spec, &dedup);
            for part in results? {
                merged.merge_from(part);
            }
            merged
        }
    };

    acc.bytes_accessed += bytes_accessed;
    acc.cache_hits += hits;
    acc.cache_misses += misses;
    Ok(acc.into_output(&dedup))
}

fn execute_ungrouped_range_into_acc(
    seg: &Segment,
    mask: &ResolvedMask,
    aggs: &[AggPlanItem],
    ws: usize,
    we: usize,
    acc: &mut MorselAggAcc,
) -> Result<(), String> {
    let needs_row_count = aggs.iter().any(|a| {
        a.kind == AggKind::Count
            || a.expr
                .as_ref()
                .and_then(|e| e.as_simple_column())
                .is_some()
    });
    let row_count = if needs_row_count {
        mask.count_ones_range(ws, we, seg.num_rows)
    } else {
        0
    };

    // Stack-allocated mask slice array for up to 8 ANDed bitmaps (zero heap allocation per morsel).
    let mut stack_slices: [&[u64]; 8] = [&[]; 8];
    let heap_slices: Vec<&[u64]>;
    let mask_slices: &[&[u64]] = match mask {
        ResolvedMask::All => &[],
        ResolvedMask::Single(bm) => {
            stack_slices[0] = bm.words();
            &stack_slices[..1]
        }
        ResolvedMask::AndAll(bms) if bms.len() <= 8 => {
            for (i, b) in bms.iter().enumerate() {
                stack_slices[i] = b.words();
            }
            &stack_slices[..bms.len()]
        }
        ResolvedMask::AndAll(bms) => {
            heap_slices = bms.iter().map(|b| b.words()).collect();
            &heap_slices
        }
    };

    // Merge directly into the thread-local ungrouped state Vec (zero per-morsel Vec allocation).
    let GroupAccInner::Ungrouped(dst_opt) = &mut acc.inner else {
        unreachable!("ungrouped range requires an ungrouped accumulator");
    };
    let dst = dst_opt.get_or_insert_with(|| {
        aggs.iter()
            .map(|a| PartialAggState::empty(a.kind))
            .collect()
    });

    for (idx, agg) in aggs.iter().enumerate() {
        let st = match agg.kind {
            AggKind::Count => PartialAggState::Count(row_count),
            _ => {
                if let Some(col_name) = agg.expr.as_ref().and_then(|e| e.as_simple_column()) {
                    match agg.kind {
                        AggKind::Sum => {
                            let s = masked_sum_range_resolved(
                                seg, col_name, mask, ws, we, row_count,
                            )?;
                            PartialAggState::Sum {
                                sum: s as i64,
                                count: row_count,
                            }
                        }
                        AggKind::Avg => {
                            let s = masked_sum_range_resolved(
                                seg, col_name, mask, ws, we, row_count,
                            )?;
                            PartialAggState::Avg {
                                sum: s,
                                count: row_count,
                            }
                        }
                        AggKind::Min => {
                            let v =
                                masked_minmax_range_resolved(seg, col_name, mask, ws, we, false)?;
                            PartialAggState::Min(v)
                        }
                        AggKind::Max => {
                            let v =
                                masked_minmax_range_resolved(seg, col_name, mask, ws, we, true)?;
                            PartialAggState::Max(v)
                        }
                        AggKind::Count => unreachable!(),
                    }
                } else if let Some(bound) = &agg.bound {
                    let (st, _) = eval_masked_expr_agg_cpu_range(seg, bound, mask_slices, ws, we)?;
                    st
                } else {
                    return Err(format!("missing expression for aggregate '{}'", agg.alias));
                }
            }
        };
        dst[idx].merge(st);
    }
    Ok(())
}

fn masked_sum_range_resolved(
    seg: &Segment,
    col_name: &str,
    mask: &ResolvedMask,
    ws: usize,
    we: usize,
    row_count: u64,
) -> Result<i128, String> {
    let col = seg
        .column(col_name)
        .ok_or_else(|| format!("missing sum column: {col_name}"))?;
    let num_rows = seg.num_rows;

    // Fast path: BSI sum_masked over [ws..we) using L1-resident stack chunk mask for AndAll/All.
    let bsi_info: Option<(&crate::bsi::BitSlicedIndex, Option<u32>)> = match col {
        ColumnData::U8 { bsi: Some(b), .. }
        | ColumnData::U16 { bsi: Some(b), .. }
        | ColumnData::U32 { bsi: Some(b), .. } => Some((b, None)),
        ColumnData::I8 { bsi: Some(b), .. } => Some((b, Some(8))),
        ColumnData::I16 { bsi: Some(b), .. } => Some((b, Some(16))),
        ColumnData::I32 { bsi: Some(b), .. } => Some((b, Some(32))),
        _ => None,
    };
    if let Some((bsi, signed_bits)) = bsi_info {
        let slice_refs: Vec<&[u64]> = bsi.slices().iter().map(|s| s.words()).collect();
        let raw_sum = match mask {
            ResolvedMask::Single(bm) => {
                crate::simd::bsi_sum_masked_range(&slice_refs, bm.words(), ws, we)
            }
            ResolvedMask::All | ResolvedMask::AndAll(_) => {
                // Evaluate 256 words (2 KB, L1-resident) at a time.
                let mut tmp = [0u64; 256];
                let mut total = 0u64;
                let mut cur = ws;
                while cur < we {
                    let end = (cur + 256).min(we);
                    let len = end - cur;
                    mask.fill_chunk_mask(cur, end, num_rows, &mut tmp[..len]);
                    for (k, s) in slice_refs.iter().enumerate() {
                        let cnt = crate::simd::and_popcount_words(&tmp[..len], &s[cur..end]);
                        total = total.wrapping_add(cnt.wrapping_shl(k as u32));
                    }
                    cur = end;
                }
                total
            }
        };
        return Ok(match signed_bits {
            Some(bits) => i128::from(crate::bsi::BitSlicedIndex::decode_signed_sum(
                raw_sum, row_count, bits,
            )),
            None => i128::from(raw_sum),
        });
    }

    let mut total = 0i128;
    match col {
        ColumnData::U32 { raw, .. } => {
            let slice = raw.as_slice();
            for w in ws..we {
                let m = mask.word_at(w, num_rows);
                if m == 0 {
                    continue;
                }
                let base = w * 64;
                let end = (base + 64).min(slice.len());
                total += i128::from(crate::simd::masked_sum_u32_word(&slice[base..end], m));
            }
        }
        ColumnData::U8 { raw, .. } => {
            let slice = raw.as_slice();
            for w in ws..we {
                let m = mask.word_at(w, num_rows);
                if m == 0 {
                    continue;
                }
                let base = w * 64;
                let end = (base + 64).min(slice.len());
                total += i128::from(crate::simd::masked_sum_u8_word(&slice[base..end], m));
            }
        }
        ColumnData::U16 { raw, .. } => {
            let slice = raw.as_slice();
            for w in ws..we {
                let mut m = mask.word_at(w, num_rows);
                let base = w * 64;
                while m != 0 {
                    let r = base + m.trailing_zeros() as usize;
                    total += i128::from(slice[r]);
                    m &= m - 1;
                }
            }
        }
        ColumnData::U64 { raw, .. } => {
            let slice = raw.as_slice();
            for w in ws..we {
                let mut m = mask.word_at(w, num_rows);
                let base = w * 64;
                while m != 0 {
                    let r = base + m.trailing_zeros() as usize;
                    total += i128::from(slice[r]);
                    m &= m - 1;
                }
            }
        }
        ColumnData::I8 { raw, .. } => {
            let slice = raw.as_slice();
            for w in ws..we {
                let mut m = mask.word_at(w, num_rows);
                let base = w * 64;
                while m != 0 {
                    let r = base + m.trailing_zeros() as usize;
                    total += i128::from(slice[r]);
                    m &= m - 1;
                }
            }
        }
        ColumnData::I16 { raw, .. } => {
            let slice = raw.as_slice();
            for w in ws..we {
                let mut m = mask.word_at(w, num_rows);
                let base = w * 64;
                while m != 0 {
                    let r = base + m.trailing_zeros() as usize;
                    total += i128::from(slice[r]);
                    m &= m - 1;
                }
            }
        }
        ColumnData::I32 { raw, .. } => {
            let slice = raw.as_slice();
            for w in ws..we {
                let mut m = mask.word_at(w, num_rows);
                let base = w * 64;
                while m != 0 {
                    let r = base + m.trailing_zeros() as usize;
                    total += i128::from(slice[r]);
                    m &= m - 1;
                }
            }
        }
        ColumnData::I64 { raw, .. } => {
            let slice = raw.as_slice();
            for w in ws..we {
                let mut m = mask.word_at(w, num_rows);
                let base = w * 64;
                while m != 0 {
                    let r = base + m.trailing_zeros() as usize;
                    total += i128::from(slice[r]);
                    m &= m - 1;
                }
            }
        }
        ColumnData::Bool { .. } => return Err(format!("cannot SUM bool column: {col_name}")),
        ColumnData::DictString { .. } => {
            return Err(format!("cannot SUM string column: {col_name}"));
        }
    }
    Ok(total)
}

fn masked_minmax_range_resolved(
    seg: &Segment,
    col_name: &str,
    mask: &ResolvedMask,
    ws: usize,
    we: usize,
    is_max: bool,
) -> Result<Option<i64>, String> {
    let col = seg
        .column(col_name)
        .ok_or_else(|| format!("missing column '{col_name}'"))?;
    let num_rows = seg.num_rows;
    let mut best: Option<i64> = None;
    for w in ws..we {
        let mut m = mask.word_at(w, num_rows);
        let base = w * 64;
        while m != 0 {
            let r = base + m.trailing_zeros() as usize;
            let v = read_col_i64(col, r);
            best = Some(match best {
                Some(cur) => {
                    if is_max {
                        cur.max(v)
                    } else {
                        cur.min(v)
                    }
                }
                None => v,
            });
            m &= m - 1;
        }
    }
    Ok(best)
}

enum BoundKeyEval<'a> {
    Col(&'a ColumnData),
    Expr(Vec<&'a ColumnData>, &'a [i64], &'a NormalizedExpr),
}

impl<'a> BoundKeyEval<'a> {
    fn bind(seg: &'a Segment, key: &'a BoundGroupKey) -> Result<Self, String> {
        if let Some(col_name) = key.as_simple_column() {
            let c = seg
                .column(col_name)
                .ok_or_else(|| format!("missing GROUP BY column '{col_name}'"))?;
            Ok(BoundKeyEval::Col(c))
        } else {
            let cols = key
                .col_names
                .iter()
                .map(|cn| {
                    seg.column(cn)
                        .ok_or_else(|| format!("missing GROUP BY expression column '{cn}'"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(BoundKeyEval::Expr(cols, &key.consts, &key.body))
        }
    }

    #[inline]
    fn as_col(&self) -> Option<&'a ColumnData> {
        match self {
            BoundKeyEval::Col(c) => Some(*c),
            BoundKeyEval::Expr(..) => None,
        }
    }

    #[inline]
    fn eval_contig(&self, base: usize, out: &mut [i64; EXPR_BATCH]) {
        match self {
            BoundKeyEval::Col(col) => {
                for i in 0..EXPR_BATCH {
                    out[i] = read_col_i64(col, base + i);
                }
            }
            BoundKeyEval::Expr(cols, consts, body) => {
                eval_norm_batch_contig(body, cols, consts, base, out);
            }
        }
    }

    #[inline]
    fn eval_sel(&self, sel: &[usize], out: &mut [i64; EXPR_BATCH]) {
        match self {
            BoundKeyEval::Col(col) => {
                for (i, &r) in sel.iter().enumerate() {
                    out[i] = read_col_i64(col, r);
                }
            }
            BoundKeyEval::Expr(cols, consts, body) => {
                eval_norm_batch_sel(body, cols, consts, sel, out);
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal word-range grouped accumulator helper"
)]
fn execute_grouped_range_into_acc(
    seg: &Segment,
    mask: &ResolvedMask,
    group_by: &[BoundGroupKey],
    aggs: &[AggPlanItem],
    dedup: &DedupAggPlan,
    ws: usize,
    we: usize,
    acc: &mut MorselAggAcc,
) -> Result<(), String> {
    let group_evals: Vec<BoundKeyEval<'_>> = group_by
        .iter()
        .map(|k| BoundKeyEval::bind(seg, k))
        .collect::<Result<Vec<_>, _>>()?;
    let simple_cols: Option<Vec<&ColumnData>> =
        group_evals.iter().map(|e| e.as_col()).collect();

    let unique_evals: Vec<BoundUniqueAgg<'_>> = dedup
        .unique_ops
        .iter()
        .map(|op| -> Result<_, String> {
            match &op.source {
                UniqueAggSource::Col(col_name) => {
                    let c = seg
                        .column(col_name)
                        .ok_or_else(|| format!("missing agg column '{col_name}'"))?;
                    Ok(BoundUniqueAgg::Col(c))
                }
                UniqueAggSource::Expr(agg_idx) => {
                    let b = aggs[*agg_idx]
                        .bound
                        .as_ref()
                        .ok_or_else(|| format!("missing expression for aggregate '{}'", aggs[*agg_idx].alias))?;
                    let cols = b
                        .col_names
                        .iter()
                        .map(|cn| {
                            seg.column(cn)
                                .ok_or_else(|| format!("missing expr column '{cn}'"))
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    Ok(BoundUniqueAgg::Expr(cols, &b.consts, &b.shape.body))
                }
            }
        })
        .collect::<Result<Vec<_>, _>>()?;

    let num_rows = seg.num_rows;
    let word_at = |w: usize| -> u64 { mask.word_at(w, num_rows) };

    match &mut acc.inner {
        GroupAccInner::Ungrouped(_) => {
            unreachable!("grouped range requires a grouped accumulator")
        }
        GroupAccInner::Direct(table) => {
            let spec = table.spec;
            if let Some(group_cols) = &simple_cols {
                let c0 = group_cols[0];
                let c1 = group_cols.get(1).copied();

                // Fused single-pass fast path for 2×U8 direct-indexed GROUP BY with 3 SUM columns
                // (e.g., TPC-H Q1: (u8, u8) -> COUNT + SUM(u8, u32, u8)). Eliminates the `slots[64]`
                // stack array and fuses 5 separate loops into 1 pass over each 64-row word.
                if let (
                    ColumnData::U8 { raw: g0, .. },
                    Some(ColumnData::U8 { raw: g1, .. }),
                    [UniqueOpKind::Sum, UniqueOpKind::Sum, UniqueOpKind::Sum],
                    [BoundUniqueAgg::Col(ColumnData::U8 { raw: a0, .. }), BoundUniqueAgg::Col(ColumnData::U32 { raw: a1, .. }), BoundUniqueAgg::Col(ColumnData::U8 { raw: a2, .. })],
                ) = (c0, c1, table.soa.op_kinds.as_slice(), unique_evals.as_slice())
                {
                    let g0 = g0.as_slice();
                    let g1 = g1.as_slice();
                    let a0 = a0.as_slice();
                    let a1 = a1.as_slice();
                    let a2 = a2.as_slice();
                    let min0 = spec.min0 as usize;
                    let min1 = spec.min1 as usize;
                    let stride = spec.range1;
                    let counts = table.soa.counts.as_mut_slice();
                    let (head, tail) = table.soa.values.split_at_mut(1);
                    let (mid, last) = tail.split_at_mut(1);
                    let v0 = head[0].as_mut_slice();
                    let v1 = mid[0].as_mut_slice();
                    let v2 = last[0].as_mut_slice();

                    for w in ws..we {
                        let mut m = word_at(w);
                        if m == 0 {
                            continue;
                        }
                        let base = w * 64;
                        if base + 64 <= num_rows {
                            let sg0 = &g0[base..base + 64];
                            let sg1 = &g1[base..base + 64];
                            let sa0 = &a0[base..base + 64];
                            let sa1 = &a1[base..base + 64];
                            let sa2 = &a2[base..base + 64];
                            if m == u64::MAX {
                                for i in 0..64 {
                                    let s =
                                        (sg0[i] as usize - min0) * stride + (sg1[i] as usize - min1);
                                    counts[s] += 1;
                                    v0[s] = v0[s].wrapping_add(sa0[i] as i64);
                                    v1[s] = v1[s].wrapping_add(sa1[i] as i64);
                                    v2[s] = v2[s].wrapping_add(sa2[i] as i64);
                                }
                                continue;
                            }
                            if m.count_ones() >= 24 {
                                let mut mb = m;
                                for i in 0..64 {
                                    let bit = mb & 1;
                                    let keep = -(bit as i64);
                                    let s =
                                        (sg0[i] as usize - min0) * stride + (sg1[i] as usize - min1);
                                    counts[s] += bit;
                                    v0[s] = v0[s].wrapping_add((sa0[i] as i64) & keep);
                                    v1[s] = v1[s].wrapping_add((sa1[i] as i64) & keep);
                                    v2[s] = v2[s].wrapping_add((sa2[i] as i64) & keep);
                                    mb >>= 1;
                                }
                                continue;
                            }
                        }
                        while m != 0 {
                            let r = base + m.trailing_zeros() as usize;
                            let s = (g0[r] as usize - min0) * stride + (g1[r] as usize - min1);
                            counts[s] += 1;
                            v0[s] = v0[s].wrapping_add(a0[r] as i64);
                            v1[s] = v1[s].wrapping_add(a1[r] as i64);
                            v2[s] = v2[s].wrapping_add(a2[r] as i64);
                            m &= m - 1;
                        }
                    }
                    return Ok(());
                }

                let mut sel = [0usize; EXPR_BATCH];
                let mut sel_len = 0usize;
                let mut slots = [0usize; EXPR_BATCH];
                let mut vals = [0i64; EXPR_BATCH];

                let flush_sel = |soa: &mut SoaAccumulators,
                                 sel: &[usize],
                                 slots: &mut [usize; EXPR_BATCH],
                                 vals: &mut [i64; EXPR_BATCH]| {
                    let n = sel.len();
                    if n == 0 {
                        return;
                    }
                    fill_direct_slots_sel(spec, c0, c1, sel, slots);
                    soa.add_counts_sel(&slots[..n]);
                    for (u_idx, eval) in unique_evals.iter().enumerate() {
                        match eval {
                            BoundUniqueAgg::Col(col) => {
                                soa.update_col_sel(u_idx, col, sel, &slots[..n]);
                            }
                            BoundUniqueAgg::Expr(cols, consts, body) => {
                                eval_norm_batch_sel(body, cols, consts, sel, vals);
                                soa.update_vals_sel(u_idx, &vals[..n], &slots[..n]);
                            }
                        }
                    }
                };

                for w in ws..we {
                    let mut m = word_at(w);
                    if m == 0 {
                        continue;
                    }
                    let base = w * 64;
                    if base + EXPR_BATCH <= num_rows {
                        if m == u64::MAX {
                            fill_direct_slots_contig(spec, c0, c1, base, &mut slots);
                            table.soa.add_counts_contig(&slots);
                            for (u_idx, eval) in unique_evals.iter().enumerate() {
                                match eval {
                                    BoundUniqueAgg::Col(col) => {
                                        table.soa.update_col_contig(u_idx, col, base, &slots);
                                    }
                                    BoundUniqueAgg::Expr(cols, consts, body) => {
                                        eval_norm_batch_contig(body, cols, consts, base, &mut vals);
                                        table.soa.update_vals_contig(u_idx, &vals, &slots);
                                    }
                                }
                            }
                            continue;
                        }
                        if m.count_ones() >= 24 {
                            fill_direct_slots_contig(spec, c0, c1, base, &mut slots);
                            table.soa.add_counts_dense_masked(&slots, m);
                            for (u_idx, eval) in unique_evals.iter().enumerate() {
                                match eval {
                                    BoundUniqueAgg::Col(col) => {
                                        table.soa.update_col_dense_masked(u_idx, col, base, &slots, m);
                                    }
                                    BoundUniqueAgg::Expr(cols, consts, body) => {
                                        eval_norm_batch_contig(body, cols, consts, base, &mut vals);
                                        table.soa.update_vals_dense_masked(u_idx, &vals, &slots, m);
                                    }
                                }
                            }
                            continue;
                        }
                    }
                    while m != 0 {
                        let tz = m.trailing_zeros() as usize;
                        sel[sel_len] = base + tz;
                        sel_len += 1;
                        if sel_len == EXPR_BATCH {
                            flush_sel(&mut table.soa, &sel[..EXPR_BATCH], &mut slots, &mut vals);
                            sel_len = 0;
                        }
                        m &= m - 1;
                    }
                }
                if sel_len > 0 {
                    flush_sel(&mut table.soa, &sel[..sel_len], &mut slots, &mut vals);
                }
            } else {
                // Computed direct-index GROUP BY keys (e.g. `YEAR(EventDate)`, `MONTH(EventDate)`, constants).
                let k0 = &group_evals[0];
                let k1 = group_evals.get(1);
                let mut sel = [0usize; EXPR_BATCH];
                let mut sel_len = 0usize;
                let mut kb0 = [0i64; EXPR_BATCH];
                let mut kb1 = [0i64; EXPR_BATCH];
                let mut slots = [0usize; EXPR_BATCH];
                let mut vals = [0i64; EXPR_BATCH];

                let compute_slots = |n: usize,
                                     kb0: &[i64; EXPR_BATCH],
                                     kb1: &[i64; EXPR_BATCH],
                                     slots: &mut [usize; EXPR_BATCH]| {
                    if spec.num_cols == 1 {
                        for i in 0..n {
                            slots[i] = kb0[i].wrapping_sub(spec.min0) as usize;
                        }
                    } else {
                        for i in 0..n {
                            let s0 = kb0[i].wrapping_sub(spec.min0) as usize;
                            let s1 = kb1[i].wrapping_sub(spec.min1) as usize;
                            slots[i] = s0 * spec.range1 + s1;
                        }
                    }
                };

                let flush_sel = |soa: &mut SoaAccumulators,
                                 sel: &[usize],
                                 kb0: &mut [i64; EXPR_BATCH],
                                 kb1: &mut [i64; EXPR_BATCH],
                                 slots: &mut [usize; EXPR_BATCH],
                                 vals: &mut [i64; EXPR_BATCH]| {
                    let n = sel.len();
                    if n == 0 {
                        return;
                    }
                    k0.eval_sel(sel, kb0);
                    if let Some(k1) = k1 {
                        k1.eval_sel(sel, kb1);
                    }
                    compute_slots(n, kb0, kb1, slots);
                    soa.add_counts_sel(&slots[..n]);
                    for (u_idx, eval) in unique_evals.iter().enumerate() {
                        match eval {
                            BoundUniqueAgg::Col(col) => {
                                soa.update_col_sel(u_idx, col, sel, &slots[..n]);
                            }
                            BoundUniqueAgg::Expr(cols, consts, body) => {
                                eval_norm_batch_sel(body, cols, consts, sel, vals);
                                soa.update_vals_sel(u_idx, &vals[..n], &slots[..n]);
                            }
                        }
                    }
                };

                for w in ws..we {
                    let mut m = word_at(w);
                    if m == 0 {
                        continue;
                    }
                    let base = w * 64;
                    if base + EXPR_BATCH <= num_rows && (m == u64::MAX || m.count_ones() >= 24) {
                        k0.eval_contig(base, &mut kb0);
                        if let Some(k1) = k1 {
                            k1.eval_contig(base, &mut kb1);
                        }
                        compute_slots(EXPR_BATCH, &kb0, &kb1, &mut slots);
                        if m == u64::MAX {
                            table.soa.add_counts_contig(&slots);
                            for (u_idx, eval) in unique_evals.iter().enumerate() {
                                match eval {
                                    BoundUniqueAgg::Col(col) => {
                                        table.soa.update_col_contig(u_idx, col, base, &slots);
                                    }
                                    BoundUniqueAgg::Expr(cols, consts, body) => {
                                        eval_norm_batch_contig(body, cols, consts, base, &mut vals);
                                        table.soa.update_vals_contig(u_idx, &vals, &slots);
                                    }
                                }
                            }
                        } else {
                            table.soa.add_counts_dense_masked(&slots, m);
                            for (u_idx, eval) in unique_evals.iter().enumerate() {
                                match eval {
                                    BoundUniqueAgg::Col(col) => {
                                        table.soa.update_col_dense_masked(u_idx, col, base, &slots, m);
                                    }
                                    BoundUniqueAgg::Expr(cols, consts, body) => {
                                        eval_norm_batch_contig(body, cols, consts, base, &mut vals);
                                        table.soa.update_vals_dense_masked(u_idx, &vals, &slots, m);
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
                                &mut table.soa,
                                &sel[..EXPR_BATCH],
                                &mut kb0,
                                &mut kb1,
                                &mut slots,
                                &mut vals,
                            );
                            sel_len = 0;
                        }
                        m &= m - 1;
                    }
                }
                if sel_len > 0 {
                    flush_sel(
                        &mut table.soa,
                        &sel[..sel_len],
                        &mut kb0,
                        &mut kb1,
                        &mut slots,
                        &mut vals,
                    );
                }
            }
        }
        GroupAccInner::Hash(table) => {
            let mut sel = [0usize; EXPR_BATCH];
            let mut sel_len = 0usize;
            let mut keys = [0u128; EXPR_BATCH];
            let mut slots = [0usize; EXPR_BATCH];
            let mut vals = [0i64; EXPR_BATCH];
            let mut kb0 = [0i64; EXPR_BATCH];
            let mut kb1 = [0i64; EXPR_BATCH];

            let fill_keys_sel = |sel: &[usize],
                                 keys: &mut [u128; EXPR_BATCH],
                                 kb0: &mut [i64; EXPR_BATCH],
                                 kb1: &mut [i64; EXPR_BATCH]| {
                if let Some(group_cols) = &simple_cols {
                    fill_packed_keys_sel(group_cols[0], group_cols.get(1).copied(), sel, keys);
                } else {
                    let n = sel.len();
                    group_evals[0].eval_sel(sel, kb0);
                    if let Some(k1) = group_evals.get(1) {
                        k1.eval_sel(sel, kb1);
                        for i in 0..n {
                            keys[i] = (kb0[i] as u64 as u128) | ((kb1[i] as u64 as u128) << 64);
                        }
                    } else {
                        for i in 0..n {
                            keys[i] = kb0[i] as u64 as u128;
                        }
                    }
                }
            };

            let fill_keys_contig = |base: usize,
                                    keys: &mut [u128; EXPR_BATCH],
                                    kb0: &mut [i64; EXPR_BATCH],
                                    kb1: &mut [i64; EXPR_BATCH]| {
                if let Some(group_cols) = &simple_cols {
                    fill_packed_keys_contig(group_cols[0], group_cols.get(1).copied(), base, keys);
                } else {
                    group_evals[0].eval_contig(base, kb0);
                    if let Some(k1) = group_evals.get(1) {
                        k1.eval_contig(base, kb1);
                        for i in 0..EXPR_BATCH {
                            keys[i] = (kb0[i] as u64 as u128) | ((kb1[i] as u64 as u128) << 64);
                        }
                    } else {
                        for i in 0..EXPR_BATCH {
                            keys[i] = kb0[i] as u64 as u128;
                        }
                    }
                }
            };

            let flush_sel = |table: &mut FastGroupTable,
                             sel: &[usize],
                             keys: &mut [u128; EXPR_BATCH],
                             kb0: &mut [i64; EXPR_BATCH],
                             kb1: &mut [i64; EXPR_BATCH],
                             slots: &mut [usize; EXPR_BATCH],
                             vals: &mut [i64; EXPR_BATCH]| {
                let n = sel.len();
                if n == 0 {
                    return;
                }
                fill_keys_sel(sel, keys, kb0, kb1);
                table.reserve(n);
                for i in 0..n {
                    slots[i] = table.get_or_insert_slot(keys[i]);
                }
                table.soa.add_counts_sel(&slots[..n]);
                for (u_idx, eval) in unique_evals.iter().enumerate() {
                    match eval {
                        BoundUniqueAgg::Col(col) => {
                            table.soa.update_col_sel(u_idx, col, sel, &slots[..n]);
                        }
                        BoundUniqueAgg::Expr(cols, consts, body) => {
                            eval_norm_batch_sel(body, cols, consts, sel, vals);
                            table.soa.update_vals_sel(u_idx, &vals[..n], &slots[..n]);
                        }
                    }
                }
            };

            for w in ws..we {
                let mut m = word_at(w);
                if m == 0 {
                    continue;
                }
                let base = w * 64;
                if m == u64::MAX && base + EXPR_BATCH <= num_rows {
                    fill_keys_contig(base, &mut keys, &mut kb0, &mut kb1);
                    table.reserve(EXPR_BATCH);
                    for i in 0..EXPR_BATCH {
                        slots[i] = table.get_or_insert_slot(keys[i]);
                    }
                    table.soa.add_counts_contig(&slots);
                    for (u_idx, eval) in unique_evals.iter().enumerate() {
                        match eval {
                            BoundUniqueAgg::Col(col) => {
                                table.soa.update_col_contig(u_idx, col, base, &slots);
                            }
                            BoundUniqueAgg::Expr(cols, consts, body) => {
                                eval_norm_batch_contig(body, cols, consts, base, &mut vals);
                                table.soa.update_vals_contig(u_idx, &vals, &slots);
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
                            table,
                            &sel[..EXPR_BATCH],
                            &mut keys,
                            &mut kb0,
                            &mut kb1,
                            &mut slots,
                            &mut vals,
                        );
                        sel_len = 0;
                    }
                    m &= m - 1;
                }
            }
            if sel_len > 0 {
                flush_sel(
                    table,
                    &sel[..sel_len],
                    &mut keys,
                    &mut kb0,
                    &mut kb1,
                    &mut slots,
                    &mut vals,
                );
            }
        }
        GroupAccInner::General(table) => {
            let num_k = group_evals.len();
            let mut sel = [0usize; EXPR_BATCH];
            let mut sel_len = 0usize;
            let mut kbufs: Vec<[i64; EXPR_BATCH]> = vec![[0i64; EXPR_BATCH]; num_k];
            let mut key_row: Vec<i64> = vec![0; num_k];
            let mut slots = [0usize; EXPR_BATCH];
            let mut vals = [0i64; EXPR_BATCH];

            let flush_sel = |table: &mut FlatKeyGroupTable,
                             sel: &[usize],
                             kbufs: &mut [[i64; EXPR_BATCH]],
                             key_row: &mut [i64],
                             slots: &mut [usize; EXPR_BATCH],
                             vals: &mut [i64; EXPR_BATCH]| {
                let n = sel.len();
                if n == 0 {
                    return;
                }
                for (ki, eval) in group_evals.iter().enumerate() {
                    eval.eval_sel(sel, &mut kbufs[ki]);
                }
                table.reserve(n);
                for i in 0..n {
                    for ki in 0..num_k {
                        key_row[ki] = kbufs[ki][i];
                    }
                    slots[i] = table.get_or_insert_slot(key_row);
                }
                table.soa.add_counts_sel(&slots[..n]);
                for (u_idx, eval) in unique_evals.iter().enumerate() {
                    match eval {
                        BoundUniqueAgg::Col(col) => {
                            table.soa.update_col_sel(u_idx, col, sel, &slots[..n]);
                        }
                        BoundUniqueAgg::Expr(cols, consts, body) => {
                            eval_norm_batch_sel(body, cols, consts, sel, vals);
                            table.soa.update_vals_sel(u_idx, &vals[..n], &slots[..n]);
                        }
                    }
                }
            };

            for w in ws..we {
                let mut m = word_at(w);
                if m == 0 {
                    continue;
                }
                let base = w * 64;
                if m == u64::MAX && base + EXPR_BATCH <= num_rows {
                    for (ki, eval) in group_evals.iter().enumerate() {
                        eval.eval_contig(base, &mut kbufs[ki]);
                    }
                    table.reserve(EXPR_BATCH);
                    for i in 0..EXPR_BATCH {
                        for ki in 0..num_k {
                            key_row[ki] = kbufs[ki][i];
                        }
                        slots[i] = table.get_or_insert_slot(&key_row);
                    }
                    table.soa.add_counts_contig(&slots);
                    for (u_idx, eval) in unique_evals.iter().enumerate() {
                        match eval {
                            BoundUniqueAgg::Col(col) => {
                                table.soa.update_col_contig(u_idx, col, base, &slots);
                            }
                            BoundUniqueAgg::Expr(cols, consts, body) => {
                                eval_norm_batch_contig(body, cols, consts, base, &mut vals);
                                table.soa.update_vals_contig(u_idx, &vals, &slots);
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
                            table,
                            &sel[..EXPR_BATCH],
                            &mut kbufs,
                            &mut key_row,
                            &mut slots,
                            &mut vals,
                        );
                        sel_len = 0;
                    }
                    m &= m - 1;
                }
            }
            if sel_len > 0 {
                flush_sel(
                    table,
                    &sel[..sel_len],
                    &mut kbufs,
                    &mut key_row,
                    &mut slots,
                    &mut vals,
                );
            }
        }
    }

    Ok(())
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
            let use_bsi = matches!(
                resident.segment.column(pred.column()),
                Some(ColumnData::U8 { bsi: Some(_), .. })
                    | Some(ColumnData::U16 { bsi: Some(_), .. })
                    | Some(ColumnData::U32 { bsi: Some(_), .. })
                    | Some(ColumnData::U64 { bsi: Some(_), .. })
                    | Some(ColumnData::I8 { bsi: Some(_), .. })
                    | Some(ColumnData::I16 { bsi: Some(_), .. })
                    | Some(ColumnData::I32 { bsi: Some(_), .. })
                    | Some(ColumnData::I64 { bsi: Some(_), .. })
            );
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
    Const { value: bool, num_rows: usize },
    Not { inner: Box<BoundRawPred<'a>>, num_rows: usize },
    Bool { words: &'a [u64], value: bool, num_rows: usize },
    U8 { raw: &'a [u8], op: CompareOp, value: u64, high: Option<u64> },
    U16 { raw: &'a [u16], op: CompareOp, value: u64, high: Option<u64> },
    U32 { raw: &'a [u32], op: CompareOp, value: u64, high: Option<u64> },
    U64 { raw: &'a [u64], op: CompareOp, value: u64, high: Option<u64> },
    I8 { raw: &'a [i8], op: CompareOp, value: i64, high: Option<i64> },
    I16 { raw: &'a [i16], op: CompareOp, value: i64, high: Option<i64> },
    I32 { raw: &'a [i32], op: CompareOp, value: i64, high: Option<i64> },
    I64 { raw: &'a [i64], op: CompareOp, value: i64, high: Option<i64> },
}

fn bind_dict_codes_range<'a>(
    codes: &'a DictCodes,
    range: DictCodeRange,
    negate_between: bool,
    num_rows: usize,
) -> BoundRawPred<'a> {
    match range {
        DictCodeRange::All => BoundRawPred::Const {
            value: true,
            num_rows,
        },
        DictCodeRange::None => BoundRawPred::Const {
            value: false,
            num_rows,
        },
        DictCodeRange::Pred { op, value, high } => {
            let inner = match codes {
                DictCodes::U8(raw) => BoundRawPred::U8 {
                    raw: raw.as_slice(),
                    op,
                    value,
                    high,
                },
                DictCodes::U16(raw) => BoundRawPred::U16 {
                    raw: raw.as_slice(),
                    op,
                    value,
                    high,
                },
                DictCodes::U32(raw) => BoundRawPred::U32 {
                    raw: raw.as_slice(),
                    op,
                    value,
                    high,
                },
            };
            if negate_between && op == CompareOp::Between {
                BoundRawPred::Not {
                    inner: Box::new(inner),
                    num_rows,
                }
            } else {
                inner
            }
        }
    }
}

#[inline]
fn cmp_u64_op(v: u64, op: CompareOp, value: u64, high: Option<u64>) -> bool {
    match op {
        CompareOp::Eq => v == value,
        CompareOp::Ne => v != value,
        CompareOp::Lt => v < value,
        CompareOp::LtEq => v <= value,
        CompareOp::Gt => v > value,
        CompareOp::GtEq => v >= value,
        CompareOp::Between => v >= value && v <= high.unwrap_or(value),
    }
}

#[inline]
fn cmp_i64_op(v: i64, op: CompareOp, value: i64, high: Option<i64>) -> bool {
    match op {
        CompareOp::Eq => v == value,
        CompareOp::Ne => v != value,
        CompareOp::Lt => v < value,
        CompareOp::LtEq => v <= value,
        CompareOp::Gt => v > value,
        CompareOp::GtEq => v >= value,
        CompareOp::Between => v >= value && v <= high.unwrap_or(value),
    }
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
                Some(ColumnData::U64 { raw, .. }) => BoundRawPred::U64 {
                    raw: raw.as_slice(),
                    op: *op,
                    value: *value,
                    high: *high,
                },
                Some(ColumnData::I8 { raw, .. }) => BoundRawPred::I8 {
                    raw: raw.as_slice(),
                    op: *op,
                    value: *value as i64,
                    high: high.map(|h| h as i64),
                },
                Some(ColumnData::I16 { raw, .. }) => BoundRawPred::I16 {
                    raw: raw.as_slice(),
                    op: *op,
                    value: *value as i64,
                    high: high.map(|h| h as i64),
                },
                Some(ColumnData::I32 { raw, .. }) => BoundRawPred::I32 {
                    raw: raw.as_slice(),
                    op: *op,
                    value: *value as i64,
                    high: high.map(|h| h as i64),
                },
                Some(ColumnData::I64 { raw, .. }) => BoundRawPred::I64 {
                    raw: raw.as_slice(),
                    op: *op,
                    value: *value as i64,
                    high: high.map(|h| h as i64),
                },
                _ => panic!("missing int column: {column}"),
            },
            Predicate::SignedInt {
                column,
                op,
                value,
                high,
            } => match seg.column(column) {
                Some(ColumnData::I8 { raw, .. }) => BoundRawPred::I8 {
                    raw: raw.as_slice(),
                    op: *op,
                    value: *value,
                    high: *high,
                },
                Some(ColumnData::I16 { raw, .. }) => BoundRawPred::I16 {
                    raw: raw.as_slice(),
                    op: *op,
                    value: *value,
                    high: *high,
                },
                Some(ColumnData::I32 { raw, .. }) => BoundRawPred::I32 {
                    raw: raw.as_slice(),
                    op: *op,
                    value: *value,
                    high: *high,
                },
                Some(ColumnData::I64 { raw, .. }) => BoundRawPred::I64 {
                    raw: raw.as_slice(),
                    op: *op,
                    value: *value,
                    high: *high,
                },
                _ => panic!("missing signed int column: {column}"),
            },
            Predicate::String {
                column,
                op,
                value,
                high,
            } => match seg.column(column) {
                Some(ColumnData::DictString { dict, codes, .. }) => {
                    let range = dict.resolve_op(*op, value, high.as_deref());
                    bind_dict_codes_range(codes, range, false, seg.num_rows)
                }
                _ => panic!("missing dictionary string column: {column}"),
            },
            Predicate::StringPrefix {
                column,
                prefix,
                negated,
            } => match seg.column(column) {
                Some(ColumnData::DictString { dict, codes, .. }) => {
                    let range = dict.resolve_prefix(prefix, *negated);
                    bind_dict_codes_range(codes, range, *negated, seg.num_rows)
                }
                _ => panic!("missing dictionary string column: {column}"),
            },
        }
    }

    #[inline]
    fn eval_word(&self, w: usize) -> u64 {
        let row_start = w * 64;
        match self {
            BoundRawPred::Const { value, num_rows } => {
                if !*value {
                    0
                } else if row_start + 64 <= *num_rows {
                    u64::MAX
                } else {
                    Bitmap::tail_mask(*num_rows)
                }
            }
            BoundRawPred::Not { inner, num_rows } => {
                let mut inv = !inner.eval_word(w);
                if row_start + 64 > *num_rows {
                    inv &= Bitmap::tail_mask(*num_rows);
                }
                inv
            }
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
            BoundRawPred::U64 {
                raw,
                op,
                value,
                high,
            } => {
                let row_end = (row_start + 64).min(raw.len());
                let mut mask = 0u64;
                for (i, &v) in raw[row_start..row_end].iter().enumerate() {
                    if cmp_u64_op(v, *op, *value, *high) {
                        mask |= 1u64 << i;
                    }
                }
                mask
            }
            BoundRawPred::I8 {
                raw,
                op,
                value,
                high,
            } => {
                let row_end = (row_start + 64).min(raw.len());
                let mut mask = 0u64;
                for (i, &v) in raw[row_start..row_end].iter().enumerate() {
                    if cmp_i64_op(i64::from(v), *op, *value, *high) {
                        mask |= 1u64 << i;
                    }
                }
                mask
            }
            BoundRawPred::I16 {
                raw,
                op,
                value,
                high,
            } => {
                let row_end = (row_start + 64).min(raw.len());
                let mut mask = 0u64;
                for (i, &v) in raw[row_start..row_end].iter().enumerate() {
                    if cmp_i64_op(i64::from(v), *op, *value, *high) {
                        mask |= 1u64 << i;
                    }
                }
                mask
            }
            BoundRawPred::I32 {
                raw,
                op,
                value,
                high,
            } => {
                let row_end = (row_start + 64).min(raw.len());
                let mut mask = 0u64;
                for (i, &v) in raw[row_start..row_end].iter().enumerate() {
                    if cmp_i64_op(i64::from(v), *op, *value, *high) {
                        mask |= 1u64 << i;
                    }
                }
                mask
            }
            BoundRawPred::I64 {
                raw,
                op,
                value,
                high,
            } => {
                let row_end = (row_start + 64).min(raw.len());
                let mut mask = 0u64;
                for (i, &v) in raw[row_start..row_end].iter().enumerate() {
                    if cmp_i64_op(v, *op, *value, *high) {
                        mask |= 1u64 << i;
                    }
                }
                mask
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
                ColumnData::U16 { .. }
                | ColumnData::U64 { .. }
                | ColumnData::I8 { .. }
                | ColumnData::I16 { .. }
                | ColumnData::I32 { .. }
                | ColumnData::I64 { .. } => {
                    let eval_w = |w: usize| -> u64 {
                        let mut m = bound_filter.eval_word(w);
                        if m == 0 {
                            return 0;
                        }
                        let base = w * 64;
                        let mut s = 0u64;
                        while m != 0 {
                            let r = base + m.trailing_zeros() as usize;
                            s = s.wrapping_add(read_col_i64(col, r) as u64);
                            m &= m - 1;
                        }
                        s
                    };
                    if num_words >= PARALLEL_WORD_THRESHOLD {
                        (0..num_words)
                            .into_par_iter()
                            .map(eval_w)
                            .reduce(|| 0u64, |a, b| a.wrapping_add(b))
                    } else {
                        (0..num_words)
                            .map(eval_w)
                            .fold(0u64, |a, b| a.wrapping_add(b))
                    }
                }
                ColumnData::Bool { .. } => {
                    return Err(format!("cannot SUM bool column: {col_name}"))
                }
                ColumnData::DictString { .. } => {
                    return Err(format!("cannot SUM string column: {col_name}"))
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

/// Evaluate a raw atomic predicate into a materialized `Bitmap` (single-threaded for morsels).
fn eval_pred_to_bitmap_raw_seq(seg: &Segment, pred: &Predicate) -> Bitmap {
    let num_words = Bitmap::word_count_for(seg.num_rows);
    let mut out = AlignedVec::<u64>::new_zeroed(num_words);
    let bound = BoundRawPred::bind(seg, pred);
    for (w, dst) in out.as_mut_slice().iter_mut().enumerate() {
        *dst = bound.eval_word(w);
    }
    Bitmap::from_words(seg.num_rows, out)
}

fn masked_sum_raw_with_mode(
    seg: &Segment,
    col_name: &str,
    mask: &Bitmap,
    mode: ExecMode,
) -> Result<(u64, usize), String> {
    let col = seg
        .column(col_name)
        .ok_or_else(|| format!("missing sum column: {col_name}"))?;
    let m_words = mask.words();
    let bytes = mask.byte_len() + col.raw_byte_len();
    let use_par = mode == ExecMode::Parallel && m_words.len() >= PARALLEL_WORD_THRESHOLD;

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
            if use_par {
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
            if use_par {
                m_words.par_iter().enumerate().map(eval_w).sum()
            } else {
                m_words.iter().enumerate().map(eval_w).sum()
            }
        }
        ColumnData::U16 { .. }
        | ColumnData::U64 { .. }
        | ColumnData::I8 { .. }
        | ColumnData::I16 { .. }
        | ColumnData::I32 { .. }
        | ColumnData::I64 { .. } => {
            let eval_w = |(w, &m_in): (usize, &u64)| -> u64 {
                let mut m = m_in;
                if m == 0 {
                    return 0;
                }
                let base = w * 64;
                let mut s = 0u64;
                while m != 0 {
                    let r = base + m.trailing_zeros() as usize;
                    s = s.wrapping_add(read_col_i64(col, r) as u64);
                    m &= m - 1;
                }
                s
            };
            if use_par {
                m_words
                    .par_iter()
                    .enumerate()
                    .map(eval_w)
                    .reduce(|| 0u64, |a, b| a.wrapping_add(b))
            } else {
                m_words
                    .iter()
                    .enumerate()
                    .map(eval_w)
                    .fold(0u64, |a, b| a.wrapping_add(b))
            }
        }
        ColumnData::Bool { .. } => return Err(format!("cannot SUM bool column: {col_name}")),
        ColumnData::DictString { .. } => {
            return Err(format!("cannot SUM string column: {col_name}"));
        }
    };

    Ok((sum, bytes))
}

fn masked_sum_raw(seg: &Segment, col_name: &str, mask: &Bitmap) -> Result<(u64, usize), String> {
    masked_sum_raw_with_mode(seg, col_name, mask, ExecMode::Parallel)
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
                    ColumnData::U16 { .. }
                    | ColumnData::U64 { .. }
                    | ColumnData::I8 { .. }
                    | ColumnData::I16 { .. }
                    | ColumnData::I32 { .. }
                    | ColumnData::I64 { .. } => {
                        let eval_w = |w: usize| -> u64 {
                            let mut m = eval_mask_word(w);
                            if m == 0 {
                                return 0;
                            }
                            let base = w * 64;
                            let mut s = 0u64;
                            while m != 0 {
                                let r = base + m.trailing_zeros() as usize;
                                s = s.wrapping_add(read_col_i64(col, r) as u64);
                                m &= m - 1;
                            }
                            s
                        };
                        if num_words >= PARALLEL_WORD_THRESHOLD {
                            (0..num_words)
                                .into_par_iter()
                                .map(eval_w)
                                .reduce(|| 0u64, |a, b| a.wrapping_add(b))
                        } else {
                            (0..num_words)
                                .map(eval_w)
                                .fold(0u64, |a, b| a.wrapping_add(b))
                        }
                    }
                    ColumnData::Bool { .. } => {
                        return Err(format!("cannot SUM bool column: {col_name}"))
                    }
                    ColumnData::DictString { .. } => {
                        return Err(format!("cannot SUM string column: {col_name}"))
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

/// Check if a predicate is directly satisfied by a bool column or precomputed equality bitmap
/// (single-threaded variant for morsel workers).
fn lookup_precomputed_bitmap_seq(seg: &Segment, pred: &Predicate) -> Option<Arc<Bitmap>> {
    match pred {
        Predicate::Bool { column, value } => match seg.column(column) {
            Some(ColumnData::Bool { bitmap }) => {
                if *value {
                    Some(Arc::new(bitmap.clone()))
                } else {
                    Some(Arc::new(bitmap.not_seq()))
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

fn eval_signed_bsi_op(
    bsi: &crate::bsi::BitSlicedIndex,
    bits: u32,
    op: CompareOp,
    value: i64,
    high: Option<i64>,
    seq: bool,
) -> Bitmap {
    let (min_v, max_v) = match bits {
        8 => (i64::from(i8::MIN), i64::from(i8::MAX)),
        16 => (i64::from(i16::MIN), i64::from(i16::MAX)),
        32 => (i64::from(i32::MIN), i64::from(i32::MAX)),
        64 => (i64::MIN, i64::MAX),
        _ => unreachable!("unsupported signed bit width {bits}"),
    };
    let n = bsi.num_rows();
    match op {
        CompareOp::Eq => {
            if value < min_v || value > max_v {
                return Bitmap::new_zeroed(n);
            }
            let enc = crate::bsi::BitSlicedIndex::encode_signed(value, bits);
            if seq { bsi.eq_seq(enc) } else { bsi.eq(enc) }
        }
        CompareOp::Ne => {
            if value < min_v || value > max_v {
                return Bitmap::new_ones(n);
            }
            let enc = crate::bsi::BitSlicedIndex::encode_signed(value, bits);
            if seq { bsi.ne_seq(enc) } else { bsi.ne(enc) }
        }
        CompareOp::Lt => {
            if value <= min_v {
                return Bitmap::new_zeroed(n);
            }
            if value > max_v {
                return Bitmap::new_ones(n);
            }
            let enc = crate::bsi::BitSlicedIndex::encode_signed(value, bits);
            if seq { bsi.lt_seq(enc) } else { bsi.lt(enc) }
        }
        CompareOp::LtEq => {
            if value < min_v {
                return Bitmap::new_zeroed(n);
            }
            if value >= max_v {
                return Bitmap::new_ones(n);
            }
            let enc = crate::bsi::BitSlicedIndex::encode_signed(value, bits);
            if seq { bsi.lte_seq(enc) } else { bsi.lte(enc) }
        }
        CompareOp::Gt => {
            if value < min_v {
                return Bitmap::new_ones(n);
            }
            if value >= max_v {
                return Bitmap::new_zeroed(n);
            }
            let enc = crate::bsi::BitSlicedIndex::encode_signed(value, bits);
            if seq { bsi.gt_seq(enc) } else { bsi.gt(enc) }
        }
        CompareOp::GtEq => {
            if value <= min_v {
                return Bitmap::new_ones(n);
            }
            if value > max_v {
                return Bitmap::new_zeroed(n);
            }
            let enc = crate::bsi::BitSlicedIndex::encode_signed(value, bits);
            if seq { bsi.gte_seq(enc) } else { bsi.gte(enc) }
        }
        CompareOp::Between => {
            let hi = high.unwrap_or(value);
            if value > hi || hi < min_v || value > max_v {
                return Bitmap::new_zeroed(n);
            }
            let lo_c = crate::bsi::BitSlicedIndex::encode_signed(value.max(min_v), bits);
            let hi_c = crate::bsi::BitSlicedIndex::encode_signed(hi.min(max_v), bits);
            if seq {
                bsi.between_seq(lo_c, hi_c)
            } else {
                bsi.between(lo_c, hi_c)
            }
        }
    }
}

fn eval_pred_bsi_seq(seg: &Segment, pred: &Predicate) -> Result<(Bitmap, usize), String> {
    match pred {
        Predicate::Bool { column, value } => {
            let Some(ColumnData::Bool { bitmap }) = seg.column(column) else {
                return Err(format!("missing bool column: {column}"));
            };
            let bm = if *value {
                bitmap.clone()
            } else {
                bitmap.not_seq()
            };
            Ok((bm, bitmap.byte_len()))
        }
        Predicate::Int {
            column,
            op,
            value,
            high,
        } => {
            let col = seg
                .column(column)
                .ok_or_else(|| format!("missing column: {column}"))?;
            match col {
                ColumnData::U8 { bsi: Some(b), .. }
                | ColumnData::U16 { bsi: Some(b), .. }
                | ColumnData::U32 { bsi: Some(b), .. }
                | ColumnData::U64 { bsi: Some(b), .. } => {
                    let bm = match op {
                        CompareOp::Eq => b.eq_seq(*value),
                        CompareOp::Ne => b.ne_seq(*value),
                        CompareOp::Lt => b.lt_seq(*value),
                        CompareOp::LtEq => b.lte_seq(*value),
                        CompareOp::Gt => b.gt_seq(*value),
                        CompareOp::GtEq => b.gte_seq(*value),
                        CompareOp::Between => b.between_seq(*value, high.unwrap_or(*value)),
                    };
                    Ok((bm, b.byte_len()))
                }
                ColumnData::I8 { bsi: Some(b), .. } => Ok((
                    eval_signed_bsi_op(b, 8, *op, *value as i64, high.map(|h| h as i64), true),
                    b.byte_len(),
                )),
                ColumnData::I16 { bsi: Some(b), .. } => Ok((
                    eval_signed_bsi_op(b, 16, *op, *value as i64, high.map(|h| h as i64), true),
                    b.byte_len(),
                )),
                ColumnData::I32 { bsi: Some(b), .. } => Ok((
                    eval_signed_bsi_op(b, 32, *op, *value as i64, high.map(|h| h as i64), true),
                    b.byte_len(),
                )),
                ColumnData::I64 { bsi: Some(b), .. } => Ok((
                    eval_signed_bsi_op(b, 64, *op, *value as i64, high.map(|h| h as i64), true),
                    b.byte_len(),
                )),
                _ => Ok((eval_pred_to_bitmap_raw_seq(seg, pred), col.raw_byte_len())),
            }
        }
        Predicate::SignedInt {
            column,
            op,
            value,
            high,
        } => {
            let col = seg
                .column(column)
                .ok_or_else(|| format!("missing column: {column}"))?;
            match col {
                ColumnData::I8 { bsi: Some(b), .. } => Ok((
                    eval_signed_bsi_op(b, 8, *op, *value, *high, true),
                    b.byte_len(),
                )),
                ColumnData::I16 { bsi: Some(b), .. } => Ok((
                    eval_signed_bsi_op(b, 16, *op, *value, *high, true),
                    b.byte_len(),
                )),
                ColumnData::I32 { bsi: Some(b), .. } => Ok((
                    eval_signed_bsi_op(b, 32, *op, *value, *high, true),
                    b.byte_len(),
                )),
                ColumnData::I64 { bsi: Some(b), .. } => Ok((
                    eval_signed_bsi_op(b, 64, *op, *value, *high, true),
                    b.byte_len(),
                )),
                _ => Ok((eval_pred_to_bitmap_raw_seq(seg, pred), col.raw_byte_len())),
            }
        }
        Predicate::String {
            column,
            op,
            value,
            high,
        } => {
            let col = seg
                .column(column)
                .ok_or_else(|| format!("missing column: {column}"))?;
            let ColumnData::DictString { dict, bsi, .. } = col else {
                return Err(format!("column '{column}' is not a dictionary string column"));
            };
            let range = dict.resolve_op(*op, value, high.as_deref());
            eval_dict_range_bsi_or_raw(seg, pred, bsi.as_ref(), range, false, true, col.raw_byte_len())
        }
        Predicate::StringPrefix {
            column,
            prefix,
            negated,
        } => {
            let col = seg
                .column(column)
                .ok_or_else(|| format!("missing column: {column}"))?;
            let ColumnData::DictString { dict, bsi, .. } = col else {
                return Err(format!("column '{column}' is not a dictionary string column"));
            };
            let range = dict.resolve_prefix(prefix, *negated);
            eval_dict_range_bsi_or_raw(
                seg,
                pred,
                bsi.as_ref(),
                range,
                *negated,
                true,
                col.raw_byte_len(),
            )
        }
    }
}

fn eval_dict_range_bsi_or_raw(
    seg: &Segment,
    pred: &Predicate,
    bsi: Option<&crate::bsi::BitSlicedIndex>,
    range: DictCodeRange,
    negate_between: bool,
    seq: bool,
    raw_bytes: usize,
) -> Result<(Bitmap, usize), String> {
    match range {
        DictCodeRange::All => Ok((Bitmap::new_ones(seg.num_rows), 0)),
        DictCodeRange::None => Ok((Bitmap::new_zeroed(seg.num_rows), 0)),
        DictCodeRange::Pred { op, value, high } => {
            if let Some(b) = bsi {
                let mut bm = if seq {
                    match op {
                        CompareOp::Eq => b.eq_seq(value),
                        CompareOp::Ne => b.ne_seq(value),
                        CompareOp::Lt => b.lt_seq(value),
                        CompareOp::LtEq => b.lte_seq(value),
                        CompareOp::Gt => b.gt_seq(value),
                        CompareOp::GtEq => b.gte_seq(value),
                        CompareOp::Between => b.between_seq(value, high.unwrap_or(value)),
                    }
                } else {
                    match op {
                        CompareOp::Eq => b.eq(value),
                        CompareOp::Ne => b.ne(value),
                        CompareOp::Lt => b.lt(value),
                        CompareOp::LtEq => b.lte(value),
                        CompareOp::Gt => b.gt(value),
                        CompareOp::GtEq => b.gte(value),
                        CompareOp::Between => b.between(value, high.unwrap_or(value)),
                    }
                };
                if negate_between && op == CompareOp::Between {
                    bm = bm.not();
                }
                Ok((bm, b.byte_len()))
            } else {
                let bm = if seq {
                    eval_pred_to_bitmap_raw_seq(seg, pred)
                } else {
                    eval_pred_to_bitmap_raw(seg, pred)
                };
                Ok((bm, raw_bytes))
            }
        }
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
            let col = seg
                .column(column)
                .ok_or_else(|| format!("missing column: {column}"))?;
            match col {
                ColumnData::U8 { bsi: Some(b), .. }
                | ColumnData::U16 { bsi: Some(b), .. }
                | ColumnData::U32 { bsi: Some(b), .. }
                | ColumnData::U64 { bsi: Some(b), .. } => {
                    let bm = match op {
                        CompareOp::Eq => b.eq(*value),
                        CompareOp::Ne => b.ne(*value),
                        CompareOp::Lt => b.lt(*value),
                        CompareOp::LtEq => b.lte(*value),
                        CompareOp::Gt => b.gt(*value),
                        CompareOp::GtEq => b.gte(*value),
                        CompareOp::Between => b.between(*value, high.unwrap_or(*value)),
                    };
                    Ok((bm, b.byte_len()))
                }
                ColumnData::I8 { bsi: Some(b), .. } => Ok((
                    eval_signed_bsi_op(b, 8, *op, *value as i64, high.map(|h| h as i64), false),
                    b.byte_len(),
                )),
                ColumnData::I16 { bsi: Some(b), .. } => Ok((
                    eval_signed_bsi_op(b, 16, *op, *value as i64, high.map(|h| h as i64), false),
                    b.byte_len(),
                )),
                ColumnData::I32 { bsi: Some(b), .. } => Ok((
                    eval_signed_bsi_op(b, 32, *op, *value as i64, high.map(|h| h as i64), false),
                    b.byte_len(),
                )),
                ColumnData::I64 { bsi: Some(b), .. } => Ok((
                    eval_signed_bsi_op(b, 64, *op, *value as i64, high.map(|h| h as i64), false),
                    b.byte_len(),
                )),
                _ => Ok((eval_pred_to_bitmap_raw(seg, pred), col.raw_byte_len())),
            }
        }
        Predicate::SignedInt {
            column,
            op,
            value,
            high,
        } => {
            let col = seg
                .column(column)
                .ok_or_else(|| format!("missing column: {column}"))?;
            match col {
                ColumnData::I8 { bsi: Some(b), .. } => Ok((
                    eval_signed_bsi_op(b, 8, *op, *value, *high, false),
                    b.byte_len(),
                )),
                ColumnData::I16 { bsi: Some(b), .. } => Ok((
                    eval_signed_bsi_op(b, 16, *op, *value, *high, false),
                    b.byte_len(),
                )),
                ColumnData::I32 { bsi: Some(b), .. } => Ok((
                    eval_signed_bsi_op(b, 32, *op, *value, *high, false),
                    b.byte_len(),
                )),
                ColumnData::I64 { bsi: Some(b), .. } => Ok((
                    eval_signed_bsi_op(b, 64, *op, *value, *high, false),
                    b.byte_len(),
                )),
                _ => Ok((eval_pred_to_bitmap_raw(seg, pred), col.raw_byte_len())),
            }
        }
        Predicate::String {
            column,
            op,
            value,
            high,
        } => {
            let col = seg
                .column(column)
                .ok_or_else(|| format!("missing column: {column}"))?;
            let ColumnData::DictString { dict, bsi, .. } = col else {
                return Err(format!("column '{column}' is not a dictionary string column"));
            };
            let range = dict.resolve_op(*op, value, high.as_deref());
            eval_dict_range_bsi_or_raw(seg, pred, bsi.as_ref(), range, false, false, col.raw_byte_len())
        }
        Predicate::StringPrefix {
            column,
            prefix,
            negated,
        } => {
            let col = seg
                .column(column)
                .ok_or_else(|| format!("missing column: {column}"))?;
            let ColumnData::DictString { dict, bsi, .. } = col else {
                return Err(format!("column '{column}' is not a dictionary string column"));
            };
            let range = dict.resolve_prefix(prefix, *negated);
            eval_dict_range_bsi_or_raw(
                seg,
                pred,
                bsi.as_ref(),
                range,
                *negated,
                false,
                col.raw_byte_len(),
            )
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

fn masked_sum_bsi_with_mode(
    seg: &Segment,
    col_name: &str,
    mask: &Bitmap,
    mode: ExecMode,
) -> Result<(u64, usize), String> {
    let (bsi, signed_bits) = match seg.column(col_name) {
        Some(ColumnData::U8 { bsi: Some(b), .. })
        | Some(ColumnData::U16 { bsi: Some(b), .. })
        | Some(ColumnData::U32 { bsi: Some(b), .. })
        | Some(ColumnData::U64 { bsi: Some(b), .. }) => (b, None),
        Some(ColumnData::I8 { bsi: Some(b), .. }) => (b, Some(8u32)),
        Some(ColumnData::I16 { bsi: Some(b), .. }) => (b, Some(16u32)),
        Some(ColumnData::I32 { bsi: Some(b), .. }) => (b, Some(32u32)),
        Some(ColumnData::I64 { bsi: Some(b), .. }) => (b, Some(64u32)),
        _ => return Err(format!("missing BSI for sum column: {col_name}")),
    };
    let raw_sum = match mode {
        ExecMode::Parallel => bsi.sum_masked(mask),
        ExecMode::Sequential => bsi.sum_masked_seq(mask),
    };
    let sum = match signed_bits {
        Some(bits) => {
            let cnt = mask.count_ones();
            crate::bsi::BitSlicedIndex::decode_signed_sum(raw_sum, cnt, bits) as u64
        }
        None => raw_sum,
    };
    Ok((sum, mask.byte_len() + bsi.byte_len()))
}

fn masked_sum_bsi(seg: &Segment, col_name: &str, mask: &Bitmap) -> Result<(u64, usize), String> {
    masked_sum_bsi_with_mode(seg, col_name, mask, ExecMode::Parallel)
}

/// Strategy 4: Pure Bit-Sliced Index execution (cold, no cache).
#[inline]
fn read_col_i64(col: &ColumnData, row: usize) -> i64 {
    match col {
        ColumnData::Bool { bitmap } => bitmap.get(row) as i64,
        ColumnData::U8 { raw, .. } => raw[row] as i64,
        ColumnData::U16 { raw, .. } => raw[row] as i64,
        ColumnData::U32 { raw, .. } => raw[row] as i64,
        ColumnData::U64 { raw, .. } => raw[row] as i64,
        ColumnData::I8 { raw, .. } => i64::from(raw[row]),
        ColumnData::I16 { raw, .. } => i64::from(raw[row]),
        ColumnData::I32 { raw, .. } => i64::from(raw[row]),
        ColumnData::I64 { raw, .. } => raw[row],
        ColumnData::DictString { codes, .. } => i64::from(codes.get_code(row)),
    }
}

#[inline]
fn fill_packed_keys_contig(
    c0: &ColumnData,
    c1: Option<&ColumnData>,
    base: usize,
    out: &mut [u128; EXPR_BATCH],
) {
    let mut k0 = [0i64; EXPR_BATCH];
    read_col_batch_contig(c0, base, &mut k0);
    if let Some(col1) = c1 {
        let mut k1 = [0i64; EXPR_BATCH];
        read_col_batch_contig(col1, base, &mut k1);
        for i in 0..EXPR_BATCH {
            out[i] = u128::from(k0[i] as u64) | (u128::from(k1[i] as u64) << 64);
        }
    } else {
        for i in 0..EXPR_BATCH {
            out[i] = u128::from(k0[i] as u64);
        }
    }
}

#[inline]
fn fill_packed_keys_sel(
    c0: &ColumnData,
    c1: Option<&ColumnData>,
    sel: &[usize],
    out: &mut [u128; EXPR_BATCH],
) {
    let n = sel.len();
    let mut k0 = [0i64; EXPR_BATCH];
    read_col_batch_sel(c0, sel, &mut k0);
    if let Some(col1) = c1 {
        let mut k1 = [0i64; EXPR_BATCH];
        read_col_batch_sel(col1, sel, &mut k1);
        for i in 0..n {
            out[i] = u128::from(k0[i] as u64) | (u128::from(k1[i] as u64) << 64);
        }
    } else {
        for i in 0..n {
            out[i] = u128::from(k0[i] as u64);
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
        ColumnData::U64 { raw, .. } => {
            let src = &raw[base..base + EXPR_BATCH];
            for i in 0..EXPR_BATCH {
                out[i] = src[i] as i64;
            }
        }
        ColumnData::I8 { raw, .. } => {
            let src = &raw[base..base + EXPR_BATCH];
            for i in 0..EXPR_BATCH {
                out[i] = i64::from(src[i]);
            }
        }
        ColumnData::I16 { raw, .. } => {
            let src = &raw[base..base + EXPR_BATCH];
            for i in 0..EXPR_BATCH {
                out[i] = i64::from(src[i]);
            }
        }
        ColumnData::I32 { raw, .. } => {
            let src = &raw[base..base + EXPR_BATCH];
            for i in 0..EXPR_BATCH {
                out[i] = i64::from(src[i]);
            }
        }
        ColumnData::I64 { raw, .. } => {
            out.copy_from_slice(&raw[base..base + EXPR_BATCH]);
        }
        ColumnData::DictString { codes, .. } => match codes {
            DictCodes::U8(raw) => {
                let src = &raw[base..base + EXPR_BATCH];
                for i in 0..EXPR_BATCH {
                    out[i] = src[i] as i64;
                }
            }
            DictCodes::U16(raw) => {
                let src = &raw[base..base + EXPR_BATCH];
                for i in 0..EXPR_BATCH {
                    out[i] = src[i] as i64;
                }
            }
            DictCodes::U32(raw) => {
                let src = &raw[base..base + EXPR_BATCH];
                for i in 0..EXPR_BATCH {
                    out[i] = src[i] as i64;
                }
            }
        },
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
        ColumnData::U64 { raw, .. } => {
            let raw = raw.as_slice();
            for i in 0..n {
                out[i] = raw[sel[i]] as i64;
            }
        }
        ColumnData::I8 { raw, .. } => {
            let raw = raw.as_slice();
            for i in 0..n {
                out[i] = i64::from(raw[sel[i]]);
            }
        }
        ColumnData::I16 { raw, .. } => {
            let raw = raw.as_slice();
            for i in 0..n {
                out[i] = i64::from(raw[sel[i]]);
            }
        }
        ColumnData::I32 { raw, .. } => {
            let raw = raw.as_slice();
            for i in 0..n {
                out[i] = i64::from(raw[sel[i]]);
            }
        }
        ColumnData::I64 { raw, .. } => {
            let raw = raw.as_slice();
            for i in 0..n {
                out[i] = raw[sel[i]];
            }
        }
        ColumnData::DictString { codes, .. } => match codes {
            DictCodes::U8(raw) => {
                let raw = raw.as_slice();
                for i in 0..n {
                    out[i] = raw[sel[i]] as i64;
                }
            }
            DictCodes::U16(raw) => {
                let raw = raw.as_slice();
                for i in 0..n {
                    out[i] = raw[sel[i]] as i64;
                }
            }
            DictCodes::U32(raw) => {
                let raw = raw.as_slice();
                for i in 0..n {
                    out[i] = raw[sel[i]] as i64;
                }
            }
        },
    }
}

/// Maximum Cartesian product of group key ranges eligible for direct-indexed
/// (perfect-hash) GROUP BY accumulation without hashing or linear probing.
const DIRECT_GROUP_MAX_SLOTS: usize = 4_096;

#[derive(Debug, Clone, Copy)]
pub(crate) struct DirectGroupSpec {
    min0: i64,
    min1: i64,
    range1: usize,
    num_cols: usize,
    total_slots: usize,
}

impl DirectGroupSpec {
    pub(crate) fn from_zone_maps(
        group_by: &[BoundGroupKey],
        zone_maps: &[&SegmentZoneMap],
    ) -> Option<Self> {
        if group_by.is_empty() || group_by.len() > 2 || zone_maps.is_empty() {
            return None;
        }
        let key_bounds = |key: &BoundGroupKey| -> Option<(i64, i64)> {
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
            if saw_any && max_v >= min_v {
                Some((min_v, max_v))
            } else {
                None
            }
        };

        let (min0, max0) = key_bounds(&group_by[0])?;
        let span0 = (i128::from(max0) - i128::from(min0)) + 1;
        let range0 = usize::try_from(span0).ok()?;
        if range0 == 0 || range0 > DIRECT_GROUP_MAX_SLOTS {
            return None;
        }

        if group_by.len() == 1 {
            return Some(Self {
                min0,
                min1: 0,
                range1: 1,
                num_cols: 1,
                total_slots: range0,
            });
        }

        let (min1, max1) = key_bounds(&group_by[1])?;
        let span1 = (i128::from(max1) - i128::from(min1)) + 1;
        let range1 = usize::try_from(span1).ok()?;
        let total_slots = range0.checked_mul(range1)?;
        if total_slots == 0 || total_slots > DIRECT_GROUP_MAX_SLOTS {
            return None;
        }
        Some(Self {
            min0,
            min1,
            range1,
            num_cols: 2,
            total_slots,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UniqueOpKind {
    Sum,
    Min,
    Max,
}

#[derive(Debug, Clone)]
enum UniqueAggSource {
    Col(String),
    Expr(usize),
}

#[derive(Debug, Clone)]
struct UniqueAggOp {
    kind: UniqueOpKind,
    source: UniqueAggSource,
}

#[derive(Debug, Clone, Copy)]
enum AggOutputMap {
    Count,
    Sum(usize),
    Avg(usize),
    Min(usize),
    Max(usize),
}

/// Deduplicated aggregate plan: shares a single `SUM(x)` accumulator between `SUM(x)` and `AVG(x)`
/// on the same column/expression and uses the group's row count for all `COUNT(*)`/`SUM`/`AVG`.
#[derive(Debug, Clone)]
pub(crate) struct DedupAggPlan {
    unique_ops: Vec<UniqueAggOp>,
    op_kinds: Vec<UniqueOpKind>,
    mappings: Vec<AggOutputMap>,
}

impl DedupAggPlan {
    pub(crate) fn from_aggs(aggs: &[AggPlanItem]) -> Self {
        let mut unique_ops: Vec<UniqueAggOp> = Vec::new();
        let mut op_kinds: Vec<UniqueOpKind> = Vec::new();
        let mut mappings = Vec::with_capacity(aggs.len());

        for (agg_idx, agg) in aggs.iter().enumerate() {
            if agg.kind == AggKind::Count {
                mappings.push(AggOutputMap::Count);
                continue;
            }
            let op_kind = match agg.kind {
                AggKind::Sum | AggKind::Avg => UniqueOpKind::Sum,
                AggKind::Min => UniqueOpKind::Min,
                AggKind::Max => UniqueOpKind::Max,
                AggKind::Count => unreachable!(),
            };
            let existing = if let Some(col_name) = agg.expr.as_ref().and_then(|e| e.as_simple_column()) {
                unique_ops.iter().position(|u| {
                    u.kind == op_kind
                        && matches!(&u.source, UniqueAggSource::Col(c) if c == col_name)
                })
            } else if let Some(expr) = &agg.expr {
                unique_ops.iter().position(|u| {
                    u.kind == op_kind
                        && matches!(&u.source, UniqueAggSource::Expr(i) if aggs[*i].expr.as_ref() == Some(expr))
                })
            } else {
                None
            };

            let u_idx = match existing {
                Some(idx) => idx,
                None => {
                    let source = if let Some(col_name) =
                        agg.expr.as_ref().and_then(|e| e.as_simple_column())
                    {
                        UniqueAggSource::Col(col_name.to_string())
                    } else {
                        UniqueAggSource::Expr(agg_idx)
                    };
                    let idx = unique_ops.len();
                    unique_ops.push(UniqueAggOp {
                        kind: op_kind,
                        source,
                    });
                    op_kinds.push(op_kind);
                    idx
                }
            };

            let map = match agg.kind {
                AggKind::Sum => AggOutputMap::Sum(u_idx),
                AggKind::Avg => AggOutputMap::Avg(u_idx),
                AggKind::Min => AggOutputMap::Min(u_idx),
                AggKind::Max => AggOutputMap::Max(u_idx),
                AggKind::Count => unreachable!(),
            };
            mappings.push(map);
        }

        Self {
            unique_ops,
            op_kinds,
            mappings,
        }
    }
}

enum BoundUniqueAgg<'a> {
    Col(&'a ColumnData),
    Expr(Vec<&'a ColumnData>, &'a [i64], &'a NormalizedExpr),
}

/// Structure-of-Arrays untagged aggregate accumulators (`Vec<i64>` per unique op + `Vec<u64>` counts).
/// Eliminates per-row `PartialAggState` enum dispatch and redundant count updates.
struct SoaAccumulators {
    counts: Vec<u64>,
    op_kinds: Vec<UniqueOpKind>,
    values: Vec<Vec<i64>>,
}

impl SoaAccumulators {
    fn new(cap: usize, op_kinds: &[UniqueOpKind]) -> Self {
        let values = op_kinds
            .iter()
            .map(|&k| vec![Self::identity_for(k); cap])
            .collect();
        Self {
            counts: vec![0u64; cap],
            op_kinds: op_kinds.to_vec(),
            values,
        }
    }

    #[inline(always)]
    fn identity_for(kind: UniqueOpKind) -> i64 {
        match kind {
            UniqueOpKind::Sum => 0,
            UniqueOpKind::Min => i64::MAX,
            UniqueOpKind::Max => i64::MIN,
        }
    }

    #[inline(always)]
    fn reset_slot(&mut self, slot: usize) {
        self.counts[slot] = 0;
        for (vals, &kind) in self.values.iter_mut().zip(self.op_kinds.iter()) {
            vals[slot] = Self::identity_for(kind);
        }
    }

    #[inline(always)]
    fn add_counts_contig(&mut self, slots: &[usize; EXPR_BATCH]) {
        let counts = self.counts.as_mut_slice();
        for &s in slots {
            counts[s] += 1;
        }
    }

    #[inline(always)]
    fn add_counts_dense_masked(&mut self, slots: &[usize; EXPR_BATCH], mut mask: u64) {
        let counts = self.counts.as_mut_slice();
        for &s in slots {
            counts[s] += mask & 1;
            mask >>= 1;
        }
    }

    #[inline(always)]
    fn add_counts_sel(&mut self, slots: &[usize]) {
        let counts = self.counts.as_mut_slice();
        for &s in slots {
            counts[s] += 1;
        }
    }

    #[inline]
    fn update_col_contig(
        &mut self,
        u_idx: usize,
        col: &ColumnData,
        base: usize,
        slots: &[usize; EXPR_BATCH],
    ) {
        let kind = self.op_kinds[u_idx];
        let acc = self.values[u_idx].as_mut_slice();
        match (kind, col) {
            (UniqueOpKind::Sum, ColumnData::U8 { raw, .. }) => {
                let src = &raw[base..base + EXPR_BATCH];
                for i in 0..EXPR_BATCH {
                    let s = slots[i];
                    acc[s] = acc[s].wrapping_add(src[i] as i64);
                }
            }
            (UniqueOpKind::Sum, ColumnData::U16 { raw, .. }) => {
                let src = &raw[base..base + EXPR_BATCH];
                for i in 0..EXPR_BATCH {
                    let s = slots[i];
                    acc[s] = acc[s].wrapping_add(src[i] as i64);
                }
            }
            (UniqueOpKind::Sum, ColumnData::U32 { raw, .. }) => {
                let src = &raw[base..base + EXPR_BATCH];
                for i in 0..EXPR_BATCH {
                    let s = slots[i];
                    acc[s] = acc[s].wrapping_add(src[i] as i64);
                }
            }
            (UniqueOpKind::Sum, ColumnData::Bool { bitmap }) => {
                let mut w = bitmap.words()[base >> 6];
                for &s in slots {
                    acc[s] = acc[s].wrapping_add((w & 1) as i64);
                    w >>= 1;
                }
            }
            (UniqueOpKind::Sum, _) => {
                let mut tmp = [0i64; EXPR_BATCH];
                read_col_batch_contig(col, base, &mut tmp);
                for i in 0..EXPR_BATCH {
                    let s = slots[i];
                    acc[s] = acc[s].wrapping_add(tmp[i]);
                }
            }
            (UniqueOpKind::Min, _) => {
                let mut tmp = [0i64; EXPR_BATCH];
                read_col_batch_contig(col, base, &mut tmp);
                for i in 0..EXPR_BATCH {
                    let s = slots[i];
                    if tmp[i] < acc[s] {
                        acc[s] = tmp[i];
                    }
                }
            }
            (UniqueOpKind::Max, _) => {
                let mut tmp = [0i64; EXPR_BATCH];
                read_col_batch_contig(col, base, &mut tmp);
                for i in 0..EXPR_BATCH {
                    let s = slots[i];
                    if tmp[i] > acc[s] {
                        acc[s] = tmp[i];
                    }
                }
            }
        }
    }

    #[inline]
    fn update_col_dense_masked(
        &mut self,
        u_idx: usize,
        col: &ColumnData,
        base: usize,
        slots: &[usize; EXPR_BATCH],
        mask: u64,
    ) {
        let kind = self.op_kinds[u_idx];
        let acc = self.values[u_idx].as_mut_slice();
        match (kind, col) {
            (UniqueOpKind::Sum, ColumnData::U8 { raw, .. }) => {
                let src = &raw[base..base + EXPR_BATCH];
                let mut m = mask;
                for i in 0..EXPR_BATCH {
                    let keep = -((m & 1) as i64);
                    let s = slots[i];
                    acc[s] = acc[s].wrapping_add((src[i] as i64) & keep);
                    m >>= 1;
                }
            }
            (UniqueOpKind::Sum, ColumnData::U16 { raw, .. }) => {
                let src = &raw[base..base + EXPR_BATCH];
                let mut m = mask;
                for i in 0..EXPR_BATCH {
                    let keep = -((m & 1) as i64);
                    let s = slots[i];
                    acc[s] = acc[s].wrapping_add((src[i] as i64) & keep);
                    m >>= 1;
                }
            }
            (UniqueOpKind::Sum, ColumnData::U32 { raw, .. }) => {
                let src = &raw[base..base + EXPR_BATCH];
                let mut m = mask;
                for i in 0..EXPR_BATCH {
                    let keep = -((m & 1) as i64);
                    let s = slots[i];
                    acc[s] = acc[s].wrapping_add((src[i] as i64) & keep);
                    m >>= 1;
                }
            }
            (UniqueOpKind::Sum, ColumnData::Bool { bitmap }) => {
                let mut w = bitmap.words()[base >> 6] & mask;
                for &s in slots {
                    acc[s] = acc[s].wrapping_add((w & 1) as i64);
                    w >>= 1;
                }
            }
            (UniqueOpKind::Sum, _) => {
                let mut tmp = [0i64; EXPR_BATCH];
                read_col_batch_contig(col, base, &mut tmp);
                let mut m = mask;
                for i in 0..EXPR_BATCH {
                    let keep = -((m & 1) as i64);
                    let s = slots[i];
                    acc[s] = acc[s].wrapping_add(tmp[i] & keep);
                    m >>= 1;
                }
            }
            (UniqueOpKind::Min, _) => {
                let mut tmp = [0i64; EXPR_BATCH];
                read_col_batch_contig(col, base, &mut tmp);
                let mut m = mask;
                for i in 0..EXPR_BATCH {
                    if (m & 1) != 0 {
                        let s = slots[i];
                        if tmp[i] < acc[s] {
                            acc[s] = tmp[i];
                        }
                    }
                    m >>= 1;
                }
            }
            (UniqueOpKind::Max, _) => {
                let mut tmp = [0i64; EXPR_BATCH];
                read_col_batch_contig(col, base, &mut tmp);
                let mut m = mask;
                for i in 0..EXPR_BATCH {
                    if (m & 1) != 0 {
                        let s = slots[i];
                        if tmp[i] > acc[s] {
                            acc[s] = tmp[i];
                        }
                    }
                    m >>= 1;
                }
            }
        }
    }

    #[inline]
    fn update_col_sel(&mut self, u_idx: usize, col: &ColumnData, sel: &[usize], slots: &[usize]) {
        let n = sel.len();
        let kind = self.op_kinds[u_idx];
        let acc = self.values[u_idx].as_mut_slice();
        match (kind, col) {
            (UniqueOpKind::Sum, ColumnData::U8 { raw, .. }) => {
                let raw = raw.as_slice();
                for i in 0..n {
                    let s = slots[i];
                    acc[s] = acc[s].wrapping_add(raw[sel[i]] as i64);
                }
            }
            (UniqueOpKind::Sum, ColumnData::U16 { raw, .. }) => {
                let raw = raw.as_slice();
                for i in 0..n {
                    let s = slots[i];
                    acc[s] = acc[s].wrapping_add(raw[sel[i]] as i64);
                }
            }
            (UniqueOpKind::Sum, ColumnData::U32 { raw, .. }) => {
                let raw = raw.as_slice();
                for i in 0..n {
                    let s = slots[i];
                    acc[s] = acc[s].wrapping_add(raw[sel[i]] as i64);
                }
            }
            (UniqueOpKind::Sum, ColumnData::Bool { bitmap }) => {
                for i in 0..n {
                    let s = slots[i];
                    acc[s] = acc[s].wrapping_add(bitmap.get(sel[i]) as i64);
                }
            }
            (UniqueOpKind::Sum, _) => {
                let mut tmp = [0i64; EXPR_BATCH];
                read_col_batch_sel(col, sel, &mut tmp);
                for i in 0..n {
                    let s = slots[i];
                    acc[s] = acc[s].wrapping_add(tmp[i]);
                }
            }
            (UniqueOpKind::Min, _) => {
                let mut tmp = [0i64; EXPR_BATCH];
                read_col_batch_sel(col, sel, &mut tmp);
                for i in 0..n {
                    let s = slots[i];
                    if tmp[i] < acc[s] {
                        acc[s] = tmp[i];
                    }
                }
            }
            (UniqueOpKind::Max, _) => {
                let mut tmp = [0i64; EXPR_BATCH];
                read_col_batch_sel(col, sel, &mut tmp);
                for i in 0..n {
                    let s = slots[i];
                    if tmp[i] > acc[s] {
                        acc[s] = tmp[i];
                    }
                }
            }
        }
    }

    #[inline]
    fn update_vals_contig(
        &mut self,
        u_idx: usize,
        vals: &[i64; EXPR_BATCH],
        slots: &[usize; EXPR_BATCH],
    ) {
        let acc = self.values[u_idx].as_mut_slice();
        match self.op_kinds[u_idx] {
            UniqueOpKind::Sum => {
                for i in 0..EXPR_BATCH {
                    let s = slots[i];
                    acc[s] = acc[s].wrapping_add(vals[i]);
                }
            }
            UniqueOpKind::Min => {
                for i in 0..EXPR_BATCH {
                    let s = slots[i];
                    if vals[i] < acc[s] {
                        acc[s] = vals[i];
                    }
                }
            }
            UniqueOpKind::Max => {
                for i in 0..EXPR_BATCH {
                    let s = slots[i];
                    if vals[i] > acc[s] {
                        acc[s] = vals[i];
                    }
                }
            }
        }
    }

    #[inline]
    fn update_vals_dense_masked(
        &mut self,
        u_idx: usize,
        vals: &[i64; EXPR_BATCH],
        slots: &[usize; EXPR_BATCH],
        mask: u64,
    ) {
        let acc = self.values[u_idx].as_mut_slice();
        let mut m = mask;
        match self.op_kinds[u_idx] {
            UniqueOpKind::Sum => {
                for i in 0..EXPR_BATCH {
                    let keep = -((m & 1) as i64);
                    let s = slots[i];
                    acc[s] = acc[s].wrapping_add(vals[i] & keep);
                    m >>= 1;
                }
            }
            UniqueOpKind::Min => {
                for i in 0..EXPR_BATCH {
                    if (m & 1) != 0 {
                        let s = slots[i];
                        if vals[i] < acc[s] {
                            acc[s] = vals[i];
                        }
                    }
                    m >>= 1;
                }
            }
            UniqueOpKind::Max => {
                for i in 0..EXPR_BATCH {
                    if (m & 1) != 0 {
                        let s = slots[i];
                        if vals[i] > acc[s] {
                            acc[s] = vals[i];
                        }
                    }
                    m >>= 1;
                }
            }
        }
    }

    #[inline]
    fn update_vals_sel(&mut self, u_idx: usize, vals: &[i64], slots: &[usize]) {
        let n = vals.len();
        let acc = self.values[u_idx].as_mut_slice();
        match self.op_kinds[u_idx] {
            UniqueOpKind::Sum => {
                for i in 0..n {
                    let s = slots[i];
                    acc[s] = acc[s].wrapping_add(vals[i]);
                }
            }
            UniqueOpKind::Min => {
                for i in 0..n {
                    let s = slots[i];
                    if vals[i] < acc[s] {
                        acc[s] = vals[i];
                    }
                }
            }
            UniqueOpKind::Max => {
                for i in 0..n {
                    let s = slots[i];
                    if vals[i] > acc[s] {
                        acc[s] = vals[i];
                    }
                }
            }
        }
    }

    #[inline]
    fn merge_slot_from(&mut self, dst_slot: usize, other: &Self, src_slot: usize) {
        let src_cnt = other.counts[src_slot];
        if src_cnt == 0 {
            return;
        }
        self.counts[dst_slot] = self.counts[dst_slot].saturating_add(src_cnt);
        for (u, &kind) in self.op_kinds.iter().enumerate() {
            let sv = other.values[u][src_slot];
            let dv = &mut self.values[u][dst_slot];
            match kind {
                UniqueOpKind::Sum => *dv = dv.wrapping_add(sv),
                UniqueOpKind::Min => {
                    if sv < *dv {
                        *dv = sv;
                    }
                }
                UniqueOpKind::Max => {
                    if sv > *dv {
                        *dv = sv;
                    }
                }
            }
        }
    }

    fn emit_partial_states(&self, slot: usize, plan: &DedupAggPlan) -> Vec<PartialAggState> {
        let cnt = self.counts[slot];
        plan.mappings
            .iter()
            .map(|&m| match m {
                AggOutputMap::Count => PartialAggState::Count(cnt),
                AggOutputMap::Sum(u) => PartialAggState::Sum {
                    sum: self.values[u][slot],
                    count: cnt,
                },
                AggOutputMap::Avg(u) => PartialAggState::Avg {
                    sum: i128::from(self.values[u][slot]),
                    count: cnt,
                },
                AggOutputMap::Min(u) => {
                    PartialAggState::Min((cnt > 0).then_some(self.values[u][slot]))
                }
                AggOutputMap::Max(u) => {
                    PartialAggState::Max((cnt > 0).then_some(self.values[u][slot]))
                }
            })
            .collect()
    }
}

#[inline]
fn fill_direct_slots_contig(
    spec: DirectGroupSpec,
    c0: &ColumnData,
    c1: Option<&ColumnData>,
    base: usize,
    out: &mut [usize; EXPR_BATCH],
) {
    let min0 = spec.min0;
    if let Some(col1) = c1 {
        let min1 = spec.min1;
        let stride = spec.range1;
        match (c0, col1) {
            (ColumnData::U8 { raw: r0, .. }, ColumnData::U8 { raw: r1, .. }) => {
                let s0 = &r0[base..base + EXPR_BATCH];
                let s1 = &r1[base..base + EXPR_BATCH];
                let m0 = min0 as usize;
                let m1 = min1 as usize;
                for i in 0..EXPR_BATCH {
                    out[i] = (s0[i] as usize - m0) * stride + (s1[i] as usize - m1);
                }
            }
            _ => {
                let mut k0 = [0i64; EXPR_BATCH];
                let mut k1 = [0i64; EXPR_BATCH];
                read_col_batch_contig(c0, base, &mut k0);
                read_col_batch_contig(col1, base, &mut k1);
                for i in 0..EXPR_BATCH {
                    out[i] =
                        (k0[i] - min0) as usize * stride + (k1[i] - min1) as usize;
                }
            }
        }
    } else {
        match c0 {
            ColumnData::U8 { raw: r0, .. } => {
                let s0 = &r0[base..base + EXPR_BATCH];
                let m0 = min0 as usize;
                for i in 0..EXPR_BATCH {
                    out[i] = s0[i] as usize - m0;
                }
            }
            ColumnData::U16 { raw: r0, .. } => {
                let s0 = &r0[base..base + EXPR_BATCH];
                let m0 = min0 as usize;
                for i in 0..EXPR_BATCH {
                    out[i] = s0[i] as usize - m0;
                }
            }
            _ => {
                let mut k0 = [0i64; EXPR_BATCH];
                read_col_batch_contig(c0, base, &mut k0);
                for i in 0..EXPR_BATCH {
                    out[i] = (k0[i] - min0) as usize;
                }
            }
        }
    }
}

#[inline]
fn fill_direct_slots_sel(
    spec: DirectGroupSpec,
    c0: &ColumnData,
    c1: Option<&ColumnData>,
    sel: &[usize],
    out: &mut [usize; EXPR_BATCH],
) {
    let n = sel.len();
    let min0 = spec.min0;
    if let Some(col1) = c1 {
        let min1 = spec.min1;
        let stride = spec.range1;
        match (c0, col1) {
            (ColumnData::U8 { raw: r0, .. }, ColumnData::U8 { raw: r1, .. }) => {
                let s0 = r0.as_slice();
                let s1 = r1.as_slice();
                let m0 = min0 as usize;
                let m1 = min1 as usize;
                for i in 0..n {
                    let r = sel[i];
                    out[i] = (s0[r] as usize - m0) * stride + (s1[r] as usize - m1);
                }
            }
            _ => {
                let mut k0 = [0i64; EXPR_BATCH];
                let mut k1 = [0i64; EXPR_BATCH];
                read_col_batch_sel(c0, sel, &mut k0);
                read_col_batch_sel(col1, sel, &mut k1);
                for i in 0..n {
                    out[i] =
                        (k0[i] - min0) as usize * stride + (k1[i] - min1) as usize;
                }
            }
        }
    } else {
        match c0 {
            ColumnData::U8 { raw: r0, .. } => {
                let s0 = r0.as_slice();
                let m0 = min0 as usize;
                for i in 0..n {
                    out[i] = s0[sel[i]] as usize - m0;
                }
            }
            ColumnData::U16 { raw: r0, .. } => {
                let s0 = r0.as_slice();
                let m0 = min0 as usize;
                for i in 0..n {
                    out[i] = s0[sel[i]] as usize - m0;
                }
            }
            _ => {
                let mut k0 = [0i64; EXPR_BATCH];
                read_col_batch_sel(c0, sel, &mut k0);
                for i in 0..n {
                    out[i] = (k0[i] - min0) as usize;
                }
            }
        }
    }
}

/// Direct-indexed (perfect-hash) GROUP BY table for small-domain 1- or 2-column keys.
struct DirectGroupTable {
    spec: DirectGroupSpec,
    soa: SoaAccumulators,
}

impl DirectGroupTable {
    fn new(spec: DirectGroupSpec, op_kinds: &[UniqueOpKind]) -> Self {
        Self {
            spec,
            soa: SoaAccumulators::new(spec.total_slots, op_kinds),
        }
    }

    fn merge_from(&mut self, other: &Self) {
        for slot in 0..self.spec.total_slots {
            self.soa.merge_slot_from(slot, &other.soa, slot);
        }
    }

    fn into_hashmap(self, plan: &DedupAggPlan) -> HashMap<Vec<i64>, Vec<PartialAggState>> {
        let mut out = HashMap::new();
        for slot in 0..self.spec.total_slots {
            if self.soa.counts[slot] == 0 {
                continue;
            }
            let key_vec = if self.spec.num_cols == 1 {
                vec![self.spec.min0 + slot as i64]
            } else {
                let k0 = self.spec.min0 + (slot / self.spec.range1) as i64;
                let k1 = self.spec.min1 + (slot % self.spec.range1) as i64;
                vec![k0, k1]
            };
            out.insert(key_vec, self.soa.emit_partial_states(slot, plan));
        }
        out
    }
}

/// Flat open-addressed hash table with SoA untagged accumulators for 1- or 2-column
/// integer `GROUP BY` keys packed into `u128`.
struct FastGroupTable {
    keys: Vec<u128>,
    occupied: Vec<bool>,
    soa: SoaAccumulators,
    len: usize,
    mask: usize,
    num_group_cols: usize,
}

impl FastGroupTable {
    fn new(num_group_cols: usize, op_kinds: &[UniqueOpKind]) -> Self {
        let cap = 64usize;
        Self {
            keys: vec![0; cap],
            occupied: vec![false; cap],
            soa: SoaAccumulators::new(cap, op_kinds),
            len: 0,
            mask: cap - 1,
            num_group_cols,
        }
    }

    #[inline(always)]
    fn hash_key(k: u128) -> usize {
        let lo = k as u64;
        let hi = (k >> 64) as u64;
        let h = (lo ^ hi.rotate_left(31)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        (h ^ (h >> 32)) as usize
    }

    #[inline]
    fn reserve(&mut self, additional: usize) {
        while (self.len + additional) * 10 >= self.keys.len() * 7 {
            self.grow();
        }
    }

    #[inline]
    fn get_or_insert_slot(&mut self, key: u128) -> usize {
        if (self.len + 1) * 10 >= self.keys.len() * 7 {
            self.grow();
        }
        let mut idx = Self::hash_key(key) & self.mask;
        loop {
            if !self.occupied[idx] {
                self.occupied[idx] = true;
                self.keys[idx] = key;
                self.soa.reset_slot(idx);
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
        let mut new_keys = vec![0u128; new_cap];
        let mut new_occ = vec![false; new_cap];
        let mut new_soa = SoaAccumulators::new(new_cap, &self.soa.op_kinds);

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
            new_soa.counts[idx] = self.soa.counts[old_idx];
            for u in 0..self.soa.values.len() {
                new_soa.values[u][idx] = self.soa.values[u][old_idx];
            }
        }

        self.keys = new_keys;
        self.occupied = new_occ;
        self.soa = new_soa;
        self.mask = new_mask;
    }

    fn merge_from(&mut self, other: &Self) {
        for slot in 0..other.keys.len() {
            if !other.occupied[slot] {
                continue;
            }
            let dst_slot = self.get_or_insert_slot(other.keys[slot]);
            self.soa.merge_slot_from(dst_slot, &other.soa, slot);
        }
    }

    fn into_hashmap(self, plan: &DedupAggPlan) -> HashMap<Vec<i64>, Vec<PartialAggState>> {
        let mut out = HashMap::with_capacity(self.len);
        for slot in 0..self.keys.len() {
            if !self.occupied[slot] || self.soa.counts[slot] == 0 {
                continue;
            }
            let k = self.keys[slot];
            let key_vec = if self.num_group_cols == 1 {
                vec![k as u64 as i64]
            } else {
                vec![k as u64 as i64, (k >> 64) as u64 as i64]
            };
            out.insert(key_vec, self.soa.emit_partial_states(slot, plan));
        }
        out
    }
}

/// Flat open-addressing hash table for multi-key (`>= 3` columns) high-cardinality `GROUP BY`
/// (e.g. ClickBench Q35 `(ClientIP, ClientIP-1, ClientIP-2, ClientIP-3)` and Q40).
/// Stores keys contiguously in a single `Vec<i64>` with zero per-row heap allocations.
struct FlatKeyGroupTable {
    keys: Vec<i64>,
    occupied: Vec<bool>,
    soa: SoaAccumulators,
    len: usize,
    mask: usize,
    num_group_cols: usize,
}

impl FlatKeyGroupTable {
    fn new(num_group_cols: usize, op_kinds: &[UniqueOpKind]) -> Self {
        let cap = 64usize;
        Self {
            keys: vec![0; cap * num_group_cols],
            occupied: vec![false; cap],
            soa: SoaAccumulators::new(cap, op_kinds),
            len: 0,
            mask: cap - 1,
            num_group_cols,
        }
    }

    #[inline(always)]
    fn hash_slice(key: &[i64]) -> usize {
        let mut h = 0x9E37_79B9_7F4A_7C15u64;
        for &v in key {
            h = (h ^ (v as u64)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            h ^= h >> 27;
        }
        (h ^ (h >> 31)) as usize
    }

    #[inline]
    fn reserve(&mut self, additional: usize) {
        while (self.len + additional) * 10 >= self.occupied.len() * 7 {
            self.grow();
        }
    }

    #[inline]
    fn get_or_insert_slot(&mut self, key: &[i64]) -> usize {
        let cap = self.occupied.len();
        if (self.len + 1) * 10 >= cap * 7 {
            self.grow();
        }
        let k = self.num_group_cols;
        let mut idx = Self::hash_slice(key) & self.mask;
        loop {
            let base = idx * k;
            if !self.occupied[idx] {
                self.occupied[idx] = true;
                self.keys[base..base + k].copy_from_slice(key);
                self.soa.reset_slot(idx);
                self.len += 1;
                return idx;
            }
            if &self.keys[base..base + k] == key {
                return idx;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[cold]
    fn grow(&mut self) {
        let old_cap = self.occupied.len();
        let new_cap = old_cap * 2;
        let new_mask = new_cap - 1;
        let k = self.num_group_cols;
        let mut new_keys = vec![0i64; new_cap * k];
        let mut new_occ = vec![false; new_cap];
        let mut new_soa = SoaAccumulators::new(new_cap, &self.soa.op_kinds);

        for old_idx in 0..old_cap {
            if !self.occupied[old_idx] {
                continue;
            }
            let old_slice = &self.keys[old_idx * k..(old_idx + 1) * k];
            let mut idx = Self::hash_slice(old_slice) & new_mask;
            while new_occ[idx] {
                idx = (idx + 1) & new_mask;
            }
            new_occ[idx] = true;
            new_keys[idx * k..(idx + 1) * k].copy_from_slice(old_slice);
            new_soa.counts[idx] = self.soa.counts[old_idx];
            for u in 0..self.soa.values.len() {
                new_soa.values[u][idx] = self.soa.values[u][old_idx];
            }
        }

        self.keys = new_keys;
        self.occupied = new_occ;
        self.soa = new_soa;
        self.mask = new_mask;
    }

    fn merge_from(&mut self, other: &Self) {
        let k = self.num_group_cols;
        for slot in 0..other.occupied.len() {
            if !other.occupied[slot] {
                continue;
            }
            let key = &other.keys[slot * k..(slot + 1) * k];
            let dst_slot = self.get_or_insert_slot(key);
            self.soa.merge_slot_from(dst_slot, &other.soa, slot);
        }
    }

    fn into_hashmap(self, plan: &DedupAggPlan) -> HashMap<Vec<i64>, Vec<PartialAggState>> {
        let k = self.num_group_cols;
        let mut out = HashMap::with_capacity(self.len);
        for slot in 0..self.occupied.len() {
            if !self.occupied[slot] || self.soa.counts[slot] == 0 {
                continue;
            }
            let key_vec = self.keys[slot * k..(slot + 1) * k].to_vec();
            out.insert(key_vec, self.soa.emit_partial_states(slot, plan));
        }
        out
    }
}

enum GroupAccInner {
    Ungrouped(Option<Vec<PartialAggState>>),
    Direct(DirectGroupTable),
    Hash(FastGroupTable),
    General(FlatKeyGroupTable),
}

/// Reusable thread-local morsel aggregate accumulator shared across all morsels
/// processed by a single Rayon worker thread.
pub(crate) struct MorselAggAcc {
    pub(crate) bytes_accessed: usize,
    pub(crate) cache_hits: u64,
    pub(crate) cache_misses: u64,
    pub(crate) jit_compiled: usize,
    inner: GroupAccInner,
}

impl MorselAggAcc {
    pub(crate) fn new(
        num_group_cols: usize,
        direct_spec: Option<DirectGroupSpec>,
        dedup: &DedupAggPlan,
    ) -> Self {
        let inner = if num_group_cols == 0 {
            GroupAccInner::Ungrouped(None)
        } else if let Some(spec) = direct_spec {
            GroupAccInner::Direct(DirectGroupTable::new(spec, &dedup.op_kinds))
        } else if num_group_cols <= 2 {
            GroupAccInner::Hash(FastGroupTable::new(num_group_cols, &dedup.op_kinds))
        } else {
            GroupAccInner::General(FlatKeyGroupTable::new(num_group_cols, &dedup.op_kinds))
        };
        Self {
            bytes_accessed: 0,
            cache_hits: 0,
            cache_misses: 0,
            jit_compiled: 0,
            inner,
        }
    }

    pub(crate) fn merge_from(&mut self, other: Self) {
        self.bytes_accessed += other.bytes_accessed;
        self.cache_hits += other.cache_hits;
        self.cache_misses += other.cache_misses;
        self.jit_compiled += other.jit_compiled;
        match (&mut self.inner, other.inner) {
            (GroupAccInner::Ungrouped(a), GroupAccInner::Ungrouped(b)) => {
                if let Some(b_states) = b {
                    match a {
                        Some(a_states) => {
                            for (dst, src) in a_states.iter_mut().zip(b_states) {
                                dst.merge(src);
                            }
                        }
                        None => *a = Some(b_states),
                    }
                }
            }
            (GroupAccInner::Direct(a), GroupAccInner::Direct(b)) => a.merge_from(&b),
            (GroupAccInner::Hash(a), GroupAccInner::Hash(b)) => a.merge_from(&b),
            (GroupAccInner::General(a), GroupAccInner::General(b)) => a.merge_from(&b),
            _ => unreachable!("mismatched MorselAggAcc variants during merge"),
        }
    }

    pub(crate) fn into_output(self, dedup: &DedupAggPlan) -> SegmentAggOutput {
        let groups = match self.inner {
            GroupAccInner::Ungrouped(opt) => {
                let mut m = HashMap::with_capacity(1);
                if let Some(states) = opt {
                    m.insert(Vec::new(), states);
                }
                m
            }
            GroupAccInner::Direct(t) => t.into_hashmap(dedup),
            GroupAccInner::Hash(t) => t.into_hashmap(dedup),
            GroupAccInner::General(t) => t.into_hashmap(dedup),
        };
        SegmentAggOutput {
            groups,
            bytes_accessed: self.bytes_accessed,
            cache_hits: self.cache_hits,
            cache_misses: self.cache_misses,
            jit_compiled: self.jit_compiled,
        }
    }
}

fn masked_sum_i128_bsi_or_raw(
    seg: &Segment,
    col_name: &str,
    mask: &Bitmap,
    mode: ExecMode,
) -> Result<(i128, usize), String> {
    match seg.column(col_name) {
        Some(ColumnData::I64 { raw, .. }) => {
            let slice = raw.as_slice();
            let m_words = mask.words();
            let use_par = mode == ExecMode::Parallel && m_words.len() >= PARALLEL_WORD_THRESHOLD;
            let eval_w = |(w, &m_in): (usize, &u64)| -> i128 {
                let mut m = m_in;
                if m == 0 {
                    return 0;
                }
                let base = w * 64;
                let mut s = 0i128;
                while m != 0 {
                    let r = base + m.trailing_zeros() as usize;
                    s += i128::from(slice[r]);
                    m &= m - 1;
                }
                s
            };
            let sum = if use_par {
                m_words.par_iter().enumerate().map(eval_w).sum()
            } else {
                m_words.iter().enumerate().map(eval_w).sum()
            };
            Ok((sum, mask.byte_len() + raw.byte_len()))
        }
        Some(ColumnData::U64 { raw, .. }) => {
            let slice = raw.as_slice();
            let m_words = mask.words();
            let use_par = mode == ExecMode::Parallel && m_words.len() >= PARALLEL_WORD_THRESHOLD;
            let eval_w = |(w, &m_in): (usize, &u64)| -> i128 {
                let mut m = m_in;
                if m == 0 {
                    return 0;
                }
                let base = w * 64;
                let mut s = 0i128;
                while m != 0 {
                    let r = base + m.trailing_zeros() as usize;
                    s += i128::from(slice[r]);
                    m &= m - 1;
                }
                s
            };
            let sum = if use_par {
                m_words.par_iter().enumerate().map(eval_w).sum()
            } else {
                m_words.iter().enumerate().map(eval_w).sum()
            };
            Ok((sum, mask.byte_len() + raw.byte_len()))
        }
        _ => {
            let (s, bytes) = masked_sum_bsi_or_raw(seg, col_name, mask, mode)?;
            Ok((i128::from(s as i64), bytes))
        }
    }
}

fn masked_sum_bsi_or_raw(
    seg: &Segment,
    col_name: &str,
    mask: &Bitmap,
    mode: ExecMode,
) -> Result<(u64, usize), String> {
    match seg.column(col_name) {
        Some(ColumnData::U8 { bsi: Some(_), .. })
        | Some(ColumnData::U16 { bsi: Some(_), .. })
        | Some(ColumnData::U32 { bsi: Some(_), .. })
        | Some(ColumnData::U64 { bsi: Some(_), .. })
        | Some(ColumnData::I8 { bsi: Some(_), .. })
        | Some(ColumnData::I16 { bsi: Some(_), .. })
        | Some(ColumnData::I32 { bsi: Some(_), .. })
        | Some(ColumnData::I64 { bsi: Some(_), .. }) => {
            masked_sum_bsi_with_mode(seg, col_name, mask, mode)
        }
        _ => masked_sum_raw_with_mode(seg, col_name, mask, mode),
    }
}

fn masked_minmax_bsi_or_raw(
    seg: &Segment,
    col_name: &str,
    mask: &Bitmap,
    is_max: bool,
) -> Result<(Option<i64>, usize), String> {
    match seg.column(col_name) {
        Some(ColumnData::U8 { bsi: Some(b), .. })
        | Some(ColumnData::U16 { bsi: Some(b), .. })
        | Some(ColumnData::U32 { bsi: Some(b), .. })
        | Some(ColumnData::U64 { bsi: Some(b), .. })
        | Some(ColumnData::DictString { bsi: Some(b), .. }) => {
            let v = if is_max {
                b.max_masked(mask)
            } else {
                b.min_masked(mask)
            };
            Ok((v.map(|x| x as i64), mask.byte_len() + b.byte_len()))
        }
        Some(ColumnData::I8 { bsi: Some(b), .. }) => {
            let v = if is_max {
                b.max_masked(mask)
            } else {
                b.min_masked(mask)
            };
            Ok((
                v.map(|x| crate::bsi::BitSlicedIndex::decode_signed(x, 8)),
                mask.byte_len() + b.byte_len(),
            ))
        }
        Some(ColumnData::I16 { bsi: Some(b), .. }) => {
            let v = if is_max {
                b.max_masked(mask)
            } else {
                b.min_masked(mask)
            };
            Ok((
                v.map(|x| crate::bsi::BitSlicedIndex::decode_signed(x, 16)),
                mask.byte_len() + b.byte_len(),
            ))
        }
        Some(ColumnData::I32 { bsi: Some(b), .. }) => {
            let v = if is_max {
                b.max_masked(mask)
            } else {
                b.min_masked(mask)
            };
            Ok((
                v.map(|x| crate::bsi::BitSlicedIndex::decode_signed(x, 32)),
                mask.byte_len() + b.byte_len(),
            ))
        }
        Some(ColumnData::I64 { bsi: Some(b), .. }) => {
            let v = if is_max {
                b.max_masked(mask)
            } else {
                b.min_masked(mask)
            };
            Ok((
                v.map(|x| crate::bsi::BitSlicedIndex::decode_signed(x, 64)),
                mask.byte_len() + b.byte_len(),
            ))
        }
        Some(col) => {
            let m_words = mask.words();
            let mut best: Option<i64> = None;
            for (w, &word) in m_words.iter().enumerate() {
                let mut m = word;
                let base = w * 64;
                while m != 0 {
                    let r = base + m.trailing_zeros() as usize;
                    let v = read_col_i64(col, r);
                    best = Some(match best {
                        Some(cur) => {
                            if is_max {
                                cur.max(v)
                            } else {
                                cur.min(v)
                            }
                        }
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

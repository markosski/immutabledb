pub mod cpu;
#[cfg(feature = "cuda")]
pub mod cuda;

use crate::cache::CacheStats;
use crate::expr::{AggKind, BoundExpr, Expr, PartialAggState};
use crate::query::{Predicate, Query};
use crate::segment::Segment;
use crate::tpch::TpchQ1Result;
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Strategy {
    /// Fused scan directly over raw columns (no intermediate bitmaps, no cache).
    RawFusedScan,
    /// Fused scan that also emits uncached predicate bitmaps into the BitmapCache.
    FusedScanPersistCache,
    /// Bitmap-first execution using bool columns, precomputed eq-bitmaps, and BitmapCache.
    CachedBitmaps,
    /// Pure Bit-Sliced Index execution for integer predicates and BSI SUM.
    Bsi,
    /// Hybrid: BitmapCache on hit, BSI on miss (persisting into cache), BSI SUM.
    BsiWithCache,
}

impl Strategy {
    pub const ALL: [Strategy; 5] = [
        Strategy::RawFusedScan,
        Strategy::FusedScanPersistCache,
        Strategy::CachedBitmaps,
        Strategy::Bsi,
        Strategy::BsiWithCache,
    ];
}

impl fmt::Display for Strategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Strategy::RawFusedScan => write!(f, "raw-fused"),
            Strategy::FusedScanPersistCache => write!(f, "fused+persist"),
            Strategy::CachedBitmaps => write!(f, "cached-bitmaps"),
            Strategy::Bsi => write!(f, "bsi"),
            Strategy::BsiWithCache => write!(f, "bsi+cache"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct AggPlanItem {
    pub alias: String,
    pub kind: AggKind,
    pub expr: Option<Expr>,
    /// Populated when this aggregate requires Tier 2 expression evaluation.
    pub bound: Option<BoundExpr>,
}

#[derive(Debug, Clone)]
pub struct SegmentAggOutput {
    /// Map from group-by tuple (`vec![]` for ungrouped) to per-aggregate partial states.
    pub groups: HashMap<Vec<i64>, Vec<PartialAggState>>,
    pub bytes_accessed: usize,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub jit_compiled: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct ExecutionResult {
    pub value: u64,
    /// Estimated logical bytes read + written from main memory / VRAM.
    pub bytes_accessed: usize,
    pub cache_hits: u64,
    pub cache_misses: u64,
}

pub trait ExecutionBackend {
    type Resident;

    fn name(&self) -> &'static str;

    fn load_segment(&self, segment: Arc<Segment>) -> Result<Self::Resident, String>;

    fn execute(
        &mut self,
        resident: &Self::Resident,
        query: &Query,
        strategy: Strategy,
    ) -> Result<ExecutionResult, String>;

    fn execute_tpch_q6(
        &mut self,
        resident: &Self::Resident,
        strategy: Strategy,
    ) -> Result<ExecutionResult, String>;

    fn execute_tpch_q1(
        &mut self,
        resident: &Self::Resident,
        strategy: Strategy,
    ) -> Result<TpchQ1Result, String>;

    fn clear_cache(&mut self);

    fn evict_segment_cache(&mut self, segment_id: u64);

    fn top_k_cached_predicates(&self, segment_id: u64, k: usize) -> Vec<Predicate>;

    fn prewarm_predicates(
        &mut self,
        resident: &Self::Resident,
        predicates: &[Predicate],
    ) -> Result<usize, String>;

    fn cache_stats(&self) -> CacheStats;
}

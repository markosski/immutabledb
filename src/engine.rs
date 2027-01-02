use crate::backend::cpu::{CpuBackend, CpuResidentSegment};
#[cfg(feature = "cuda")]
use crate::backend::cuda::{CudaBackend, CudaResidentSegment};
use crate::backend::{AggPlanItem, ExecutionBackend, SegmentAggOutput, Strategy};
use crate::cache::CachePolicy;
use crate::expr::{eval_norm_row, AggKind, AggValue, BoundExpr, PartialAggState};
use crate::persist::{
    PersistedManifest, TablePersistence, WalEntry, DEFAULT_WAL_BULK_CHUNK_ROWS,
};
use crate::query::{Aggregation, Filter, Predicate, Query};
use crate::segment::Segment;
use crate::sql::{
    parse_sql, ExecutionTier, ParsedSql, PreparedQuery, ProjectionItem, SelectPlan, SqlQueryResult,
};
use crate::storage::{
    ColumnType, ColumnarBatch, Row, ScalarValue, StagedMutation, StagingLog, TableSchema,
    compile_columnar_slice, reconcile_batches, unpack_char_be,
};
use crate::zonemap::{ColumnZoneMap, SegmentZoneMap};
use arc_swap::ArcSwap;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Table-level VRAM residency priority managed by the Catalog VRAM manager.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum VramPriority {
    /// Never upload to VRAM; always stays in Host RAM (CPU execution).
    Cold = 0,
    /// Default priority: claims VRAM after `Hot` tables and is evicted first under pressure.
    #[default]
    Normal = 1,
    /// High-priority ("hot") table: loaded into VRAM first and can evict `Normal` tables.
    Hot = 2,
}

impl VramPriority {
    fn from_u8(v: u8) -> Self {
        match v {
            0 => VramPriority::Cold,
            2 => VramPriority::Hot,
            _ => VramPriority::Normal,
        }
    }
}

impl fmt::Display for VramPriority {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            VramPriority::Cold => "cold",
            VramPriority::Normal => "normal",
            VramPriority::Hot => "hot",
        };
        f.pad(s)
    }
}

impl FromStr for VramPriority {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cold" => Ok(VramPriority::Cold),
            "normal" | "default" | "warm" => Ok(VramPriority::Normal),
            "hot" => Ok(VramPriority::Hot),
            other => Err(format!(
                "invalid VRAM priority '{other}' (expected HOT, NORMAL, or COLD)"
            )),
        }
    }
}

/// Shared VRAM budget pool tracked across all tables in a `Catalog` (or standalone `ImmutableDb`).
#[derive(Debug)]
pub struct VramBudget {
    limit_bytes: AtomicUsize,
    used_bytes: AtomicUsize,
}

impl VramBudget {
    pub fn new(limit_bytes: usize) -> Self {
        Self {
            limit_bytes: AtomicUsize::new(limit_bytes),
            used_bytes: AtomicUsize::new(0),
        }
    }

    pub fn limit(&self) -> usize {
        self.limit_bytes.load(Ordering::Acquire)
    }

    pub fn used(&self) -> usize {
        self.used_bytes.load(Ordering::Acquire)
    }

    pub fn available(&self) -> usize {
        self.limit().saturating_sub(self.used())
    }

    pub fn try_reserve(&self, bytes: usize) -> bool {
        self.try_reserve_with_credit(bytes, 0)
    }

    /// Reserve `bytes` allowing up to `pending_release_bytes` of planned evictions
    /// that will be released immediately after a manifest swap.
    pub fn try_reserve_with_credit(&self, bytes: usize, pending_release_bytes: usize) -> bool {
        let effective_limit = self.limit().saturating_add(pending_release_bytes);
        let mut cur = self.used_bytes.load(Ordering::Acquire);
        loop {
            let Some(next) = cur.checked_add(bytes) else {
                return false;
            };
            if next > effective_limit {
                return false;
            }
            match self.used_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }

    pub fn release(&self, bytes: usize) {
        let mut cur = self.used_bytes.load(Ordering::Acquire);
        loop {
            let next = cur.saturating_sub(bytes);
            match self.used_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }

    pub fn adjust_reservation(&self, reserved: usize, actual: usize) {
        if actual > reserved {
            self.used_bytes
                .fetch_add(actual - reserved, Ordering::AcqRel);
        } else if reserved > actual {
            self.release(reserved - actual);
        }
    }
}

/// Storage residency tier for an immutable segment (ADR-0008).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResidencyTier {
    /// Hot tier: resident in GPU VRAM (and backed by Host RAM copy for fast fallback/reconciliation).
    Vram,
    /// Warm tier: resident in Host RAM; executed on CPU in parallel with CUDA VRAM segments.
    HostRam,
    /// Cold tier: spilled to NVMe/disk with only lightweight zone maps resident in Host RAM.
    Disk,
}

#[derive(Debug)]
pub struct SegmentEntry {
    pub id: u64,
    pub num_rows: usize,
    pub zone_map: SegmentZoneMap,
    pub tier: ResidencyTier,
    pub segment: Option<Arc<Segment>>,
    pub disk_path: Option<PathBuf>,
    pub vram_bytes: usize,
    pub heat: Arc<AtomicU64>,
}

impl SegmentEntry {
    pub fn heat(&self) -> u64 {
        self.heat.load(Ordering::Relaxed)
    }

    pub fn load_host_segment(&self) -> Result<Arc<Segment>, String> {
        if let Some(seg) = &self.segment {
            return Ok(Arc::clone(seg));
        }
        if let Some(path) = &self.disk_path {
            let seg = Segment::load(path)
                .map_err(|e| format!("failed to load cold segment {} from {:?}: {e}", self.id, path))?;
            return Ok(Arc::new(seg));
        }
        Err(format!("segment {} has neither in-memory data nor disk_path", self.id))
    }
}

/// Immutable, versioned snapshot of all published segments.
/// Readers acquire a lock-free handle via `ArcSwap::load()`.
#[derive(Debug)]
pub struct Manifest {
    pub version: u64,
    pub segments: Vec<Arc<SegmentEntry>>,
}

impl Manifest {
    pub fn empty() -> Self {
        Self {
            version: 0,
            segments: Vec::new(),
        }
    }

    pub fn total_rows(&self) -> usize {
        self.segments.iter().map(|s| s.num_rows).sum()
    }
}

#[derive(Debug, Clone)]
pub struct EngineConfig {
    /// Target rows per compiled immutable segment during `OPTIMIZE`.
    pub target_segment_rows: usize,
    /// Maximum VRAM budget for resident segments (bytes). Segments exceeding this
    /// budget stay in `HostRam` and execute on CPU in parallel (ADR-0008).
    pub vram_budget_bytes: usize,
    /// Access count threshold before a warm `HostRam` segment is eligible for
    /// heat-based promotion to `Vram`.
    pub promotion_heat_threshold: u64,
    /// Number of hottest cached predicates per retiring segment to pre-warm on
    /// replacement segments before atomic `Manifest` swap (ADR-0009).
    pub top_k_prewarm: usize,
    /// Predicate `BitmapCache` policy for CPU and CUDA backends.
    pub cache_policy: CachePolicy,
    /// Attempt to initialize CUDA when compiled with `--features cuda`.
    pub enable_cuda: bool,
    /// CUDA device ordinal when `enable_cuda` is true.
    pub cuda_device: usize,
    /// Optional directory for spilling cold segments to disk.
    pub cold_dir: Option<PathBuf>,
    /// Table VRAM residency priority (`Hot`, `Normal`, or `Cold`).
    pub vram_priority: VramPriority,
    /// When `true`, `OPTIMIZE` keeps segments in Host RAM and uploads only the
    /// individual `(segment_id, column_name)` buffers touched by queries on demand,
    /// avoiding VRAM waste on wide tables.
    pub lazy_column_vram: bool,
    #[cfg(test)]
    pub simulate_vram_in_tests: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            target_segment_rows: 1_000_000,
            vram_budget_bytes: 4 * 1024 * 1024 * 1024, // 4 GB default
            promotion_heat_threshold: 3,
            top_k_prewarm: 16,
            cache_policy: CachePolicy::default(),
            enable_cuda: true,
            cuda_device: 0,
            cold_dir: None,
            vram_priority: VramPriority::Normal,
            lazy_column_vram: false,
            #[cfg(test)]
            simulate_vram_in_tests: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MultiSegmentResult {
    pub value: u64,
    pub manifest_version: u64,
    pub total_segments: usize,
    pub pruned_segments: usize,
    pub gpu_segments: usize,
    pub cpu_segments: usize,
    pub disk_segments: usize,
    pub bytes_accessed: usize,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone)]
pub struct OptimizeReport {
    pub manifest_version: u64,
    pub mutations_applied: usize,
    pub untouched_segments: usize,
    pub retired_segments: usize,
    pub created_segments: usize,
    pub prewarmed_predicates: usize,
    pub compile_ms: f64,
    pub upload_and_prewarm_ms: f64,
    pub total_ms: f64,
}

#[derive(Debug, Clone)]
pub struct StreamIngestReport {
    pub rows_loaded: usize,
    pub segments_created: usize,
    pub manifest_version: u64,
    pub load_ms: f64,
}

#[derive(Debug, Clone, Default)]
pub struct PromotionReport {
    pub promoted_segments: usize,
    pub evicted_to_ram: usize,
    pub manifest_version: u64,
}

#[derive(Debug, Clone)]
pub enum SqlResponse {
    Query(SqlQueryResult),
    Staged {
        kind: &'static str,
        count: usize,
        pending_total: usize,
    },
    Optimized(OptimizeReport),
    Prepared {
        name: String,
        tier: ExecutionTier,
        kernels_compiled: usize,
        compile_ms: f64,
    },
}

/// Phase 2 + Phase 3 `immutabledb` engine:
/// - Staged append-log mutations orthogonal to live queries (ADR-0009 Option A)
/// - Lock-free `ArcSwap<Manifest>` snapshots of immutable BSI segments
/// - Zone-map pruning + hybrid GPU/CPU execution across residency tiers (ADR-0008)
/// - Manual `OPTIMIZE` with untouched-segment isolation & top-K cache pre-warming
/// - Two-Tier SQL Query Engine + Prepared Statements (ADR-0010)
pub struct ImmutableDb {
    schema: TableSchema,
    config: EngineConfig,
    manifest: ArcSwap<Manifest>,
    staging: StagingLog,
    next_segment_id: AtomicU64,
    optimize_lock: Mutex<()>,
    prepared_store: Mutex<HashMap<String, PreparedQuery>>,
    persistence: Option<TablePersistence>,
    staged_max_lsn: Mutex<Option<u64>>,
    checkpoint_lsn: Mutex<Option<u64>>,
    vram_priority: AtomicU8,
    vram_budget: Arc<VramBudget>,
    /// Per-column VRAM residency tracker keyed by `(segment_id, column_name) -> vram_bytes`.
    column_vram_allocations: Mutex<HashMap<(u64, String), usize>>,
    /// Per-column access heat for column-level VRAM eviction decisions.
    column_heat: Mutex<HashMap<(u64, String), u64>>,
    cpu: Mutex<CpuBackend>,
    #[cfg(feature = "cuda")]
    cuda: Option<Mutex<CudaBackend>>,
    #[cfg(feature = "cuda")]
    cuda_residents: Mutex<HashMap<u64, Arc<CudaResidentSegment>>>,
}

impl Drop for ImmutableDb {
    fn drop(&mut self) {
        if let Ok(mut allocs) = self.column_vram_allocations.lock() {
            let total: usize = allocs.drain().map(|(_, b)| b).sum();
            if total > 0 {
                self.vram_budget.release(total);
            }
        }
    }
}

impl ImmutableDb {
    pub fn new(schema: TableSchema, config: EngineConfig) -> Result<Self, String> {
        let budget = Arc::new(VramBudget::new(config.vram_budget_bytes));
        Self::new_with_budget(schema, config, budget)
    }

    pub fn new_with_budget(
        schema: TableSchema,
        config: EngineConfig,
        vram_budget: Arc<VramBudget>,
    ) -> Result<Self, String> {
        let cpu = CpuBackend::new(config.cache_policy);
        #[cfg(feature = "cuda")]
        let cuda = if config.enable_cuda {
            match CudaBackend::new(config.cuda_device, config.cache_policy) {
                Ok(b) => Some(Mutex::new(b)),
                Err(e) => return Err(format!("CUDA init failed: {e}")),
            }
        } else {
            None
        };

        let priority = config.vram_priority as u8;
        Ok(Self {
            schema,
            config,
            manifest: ArcSwap::from_pointee(Manifest::empty()),
            staging: StagingLog::new(),
            next_segment_id: AtomicU64::new(1),
            optimize_lock: Mutex::new(()),
            prepared_store: Mutex::new(HashMap::new()),
            persistence: None,
            staged_max_lsn: Mutex::new(None),
            checkpoint_lsn: Mutex::new(None),
            vram_priority: AtomicU8::new(priority),
            vram_budget,
            column_vram_allocations: Mutex::new(HashMap::new()),
            column_heat: Mutex::new(HashMap::new()),
            cpu: Mutex::new(cpu),
            #[cfg(feature = "cuda")]
            cuda,
            #[cfg(feature = "cuda")]
            cuda_residents: Mutex::new(HashMap::new()),
        })
    }

    /// Initialize an `ImmutableDb` pre-populated with already-compiled immutable segments.
    /// Segments are placed in `Vram` while within `vram_budget_bytes` (if CUDA is active),
    /// and remaining segments stay in `HostRam` (ADR-0008).
    pub fn with_segments(
        schema: TableSchema,
        config: EngineConfig,
        segments: Vec<Arc<Segment>>,
    ) -> Result<Self, String> {
        let db = Self::new(schema, config)?;
        let mut max_id = 0u64;
        let mut entries = Vec::with_capacity(segments.len());

        for seg in segments {
            max_id = max_id.max(seg.id);
            let zm = SegmentZoneMap::from_segment(&seg);
            let seg_bytes = seg.memory_breakdown().total_bytes;

            let (tier, vram_bytes) = db.try_place_in_vram(&seg, seg_bytes, 0)?;
            entries.push(Arc::new(SegmentEntry {
                id: seg.id,
                num_rows: seg.num_rows,
                zone_map: zm,
                tier,
                segment: Some(seg),
                disk_path: None,
                vram_bytes,
                heat: Arc::new(AtomicU64::new(0)),
            }));
        }

        db.next_segment_id.store(max_id + 1, Ordering::Relaxed);
        db.manifest.store(Arc::new(Manifest {
            version: 1,
            segments: entries,
        }));
        Ok(db)
    }

    /// Open (or create) a durable `ImmutableDb` backed by `TablePersistence` (ADR-0011):
    /// 1. Reloads `manifest.json` + compiled `.seg` files directly (instant restart).
    /// 2. Cleans up any orphan `.seg` files from interrupted `OPTIMIZE` runs.
    /// 3. Replays un-optimized `pwal` records strictly after `checkpoint_lsn` into `StagingLog`.
    pub fn open_persistent(
        schema: TableSchema,
        config: EngineConfig,
        persist: TablePersistence,
    ) -> Result<Self, String> {
        let budget = Arc::new(VramBudget::new(config.vram_budget_bytes));
        Self::open_persistent_with_budget(schema, config, persist, budget)
    }

    pub fn open_persistent_with_budget(
        schema: TableSchema,
        config: EngineConfig,
        persist: TablePersistence,
        vram_budget: Arc<VramBudget>,
    ) -> Result<Self, String> {
        let mut db = Self::new_with_budget(schema, config, vram_budget)?;
        let mut checkpoint_lsn = None;

        if let Some(pm) = persist.read_manifest()? {
            let mut entries = Vec::with_capacity(pm.segment_ids.len());
            for seg_id in &pm.segment_ids {
                let seg = Arc::new(persist.load_segment(*seg_id)?);
                let zm = SegmentZoneMap::from_segment(&seg);
                let seg_bytes = seg.memory_breakdown().total_bytes;
                let (tier, vram_bytes) = db.try_place_in_vram(&seg, seg_bytes, 0)?;
                entries.push(Arc::new(SegmentEntry {
                    id: seg.id,
                    num_rows: seg.num_rows,
                    zone_map: zm,
                    tier,
                    segment: Some(seg),
                    disk_path: Some(persist.segment_path(*seg_id)),
                    vram_bytes,
                    heat: Arc::new(AtomicU64::new(0)),
                }));
            }
            db.next_segment_id
                .store(pm.next_segment_id, Ordering::Relaxed);
            db.manifest.store(Arc::new(Manifest {
                version: pm.version,
                segments: entries,
            }));
            checkpoint_lsn = pm.checkpoint_lsn;
            persist.cleanup_orphan_segments(&pm.segment_ids);
        } else {
            persist.cleanup_orphan_segments(&[]);
        }

        // Replay un-optimized staged records from pwal strictly after checkpoint_lsn.
        let (replayed, max_lsn) = persist.wal.replay_after(persist.partition_id, checkpoint_lsn)?;
        for entry in replayed {
            match entry {
                WalEntry::Mutation(m) => db.staging.append_raw_mutation(m),
                WalEntry::BulkChunk(b) => db.staging.append_bulk_batch(b),
            }
        }

        *db.checkpoint_lsn.lock().unwrap() = checkpoint_lsn;
        if max_lsn != checkpoint_lsn {
            *db.staged_max_lsn.lock().unwrap() = max_lsn;
        }
        db.persistence = Some(persist);
        Ok(db)
    }

    pub fn schema(&self) -> &TableSchema {
        &self.schema
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    pub fn cuda_active(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.cuda.is_some()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    fn vram_upload_enabled(&self) -> bool {
        if self.cuda_active() {
            return true;
        }
        #[cfg(test)]
        {
            if self.config.simulate_vram_in_tests {
                return true;
            }
        }
        false
    }

    pub fn vram_priority(&self) -> VramPriority {
        VramPriority::from_u8(self.vram_priority.load(Ordering::Acquire))
    }

    pub fn set_vram_priority(&self, priority: VramPriority) {
        self.vram_priority.store(priority as u8, Ordering::Release);
    }

    pub fn vram_budget(&self) -> &Arc<VramBudget> {
        &self.vram_budget
    }

    pub fn vram_used_bytes(&self) -> usize {
        self.column_vram_allocations
            .lock()
            .expect("column_vram_allocations lock poisoned")
            .values()
            .sum()
    }

    /// Names of columns currently resident in VRAM for `segment_id` (sorted).
    pub fn vram_resident_columns(&self, segment_id: u64) -> Vec<String> {
        let mut cols: Vec<String> = self
            .column_vram_allocations
            .lock()
            .expect("column_vram_allocations lock poisoned")
            .keys()
            .filter(|(sid, _)| *sid == segment_id)
            .map(|(_, name)| name.clone())
            .collect();
        cols.sort();
        cols
    }

    /// Evict a single `(segment_id, column)` from VRAM back to Host RAM, releasing its VRAM budget.
    pub fn evict_vram_column(&self, segment_id: u64, column: &str) -> usize {
        let freed = self
            .column_vram_allocations
            .lock()
            .expect("column_vram_allocations lock poisoned")
            .remove(&(segment_id, column.to_string()))
            .unwrap_or(0);
        if freed > 0 {
            self.vram_budget.release(freed);
        }
        #[cfg(feature = "cuda")]
        {
            let mut residents = self.cuda_residents.lock().unwrap();
            if let Some(res_arc) = residents.get_mut(&segment_id) {
                if let Some(res) = Arc::get_mut(res_arc) {
                    res.remove_column(column);
                    if res.columns.is_empty() {
                        residents.remove(&segment_id);
                    }
                }
            }
        }
        freed
    }

    /// Ensure the specified `columns` of `segment_id` are resident in VRAM, uploading only
    /// missing columns on demand and evicting coldest unused columns if needed to stay within
    /// `VramBudget`. Returns total bytes newly uploaded (or tracked in simulated test mode).
    pub fn ensure_columns_in_vram(
        &self,
        segment_id: u64,
        columns: &[String],
    ) -> Result<usize, String> {
        if self.vram_priority() == VramPriority::Cold || !self.vram_upload_enabled() {
            return Ok(0);
        }
        if columns.is_empty() {
            return Ok(0);
        }
        let manifest = self.manifest.load();
        let Some(entry) = manifest.segments.iter().find(|e| e.id == segment_id) else {
            return Err(format!("segment {segment_id} not found"));
        };

        // Bump per-column heat and determine which columns are missing from VRAM.
        let missing: Vec<String> = {
            let allocs = self
                .column_vram_allocations
                .lock()
                .expect("column_vram_allocations lock poisoned");
            let mut heat = self
                .column_heat
                .lock()
                .expect("column_heat lock poisoned");
            let mut m = Vec::new();
            for col in columns {
                let key = (segment_id, col.clone());
                *heat.entry(key.clone()).or_insert(0) += 1;
                if !allocs.contains_key(&key) {
                    m.push(col.clone());
                }
            }
            m
        };
        if missing.is_empty() {
            return Ok(0);
        }

        let seg = entry.load_host_segment()?;
        let protected: HashSet<(u64, String)> = columns
            .iter()
            .map(|c| (segment_id, c.clone()))
            .collect();
        #[allow(unused_mut)]
        let mut uploaded_bytes = 0usize;

        for col_name in &missing {
            let Some(col_data) = seg.column(col_name) else {
                continue;
            };
            let need = col_data.total_byte_len();
            if need > self.vram_budget.limit() {
                continue;
            }
            // Evict coldest unprotected columns until `need` fits in `vram_budget`.
            if !self.vram_budget.try_reserve(need) {
                self.evict_coldest_columns(need, &protected);
                if !self.vram_budget.try_reserve(need) {
                    continue;
                }
            }

            #[cfg(feature = "cuda")]
            if let Some(cuda_lock) = &self.cuda {
                let cuda = cuda_lock.lock().unwrap();
                match cuda.upload_column(&seg, col_name) {
                    Ok((gpu_col, actual_bytes)) => {
                        self.vram_budget.adjust_reservation(need, actual_bytes);
                        let mut residents = self.cuda_residents.lock().unwrap();
                        let res_arc = residents
                            .entry(segment_id)
                            .or_insert_with(|| Arc::new(CudaResidentSegment::empty(segment_id, seg.num_rows)));
                        if let Some(res) = Arc::get_mut(res_arc) {
                            res.insert_column(col_name.clone(), gpu_col);
                        }
                        self.column_vram_allocations
                            .lock()
                            .expect("column_vram_allocations lock poisoned")
                            .insert((segment_id, col_name.clone()), actual_bytes);
                        uploaded_bytes += actual_bytes;
                    }
                    Err(_) => {
                        self.vram_budget.release(need);
                    }
                }
                continue;
            }

            #[cfg(all(test, not(feature = "cuda")))]
            if self.config.simulate_vram_in_tests {
                self.column_vram_allocations
                    .lock()
                    .expect("column_vram_allocations lock poisoned")
                    .insert((segment_id, col_name.clone()), need);
                uploaded_bytes += need;
                continue;
            }

            self.vram_budget.release(need);
        }

        Ok(uploaded_bytes)
    }

    fn evict_coldest_columns(
        &self,
        target_bytes: usize,
        protected: &HashSet<(u64, String)>,
    ) -> usize {
        let candidates: Vec<((u64, String), u64, usize)> = {
            let allocs = self
                .column_vram_allocations
                .lock()
                .expect("column_vram_allocations lock poisoned");
            let heat = self
                .column_heat
                .lock()
                .expect("column_heat lock poisoned");
            let mut list: Vec<_> = allocs
                .iter()
                .filter(|(k, _)| !protected.contains(*k))
                .map(|(k, &bytes)| {
                    let h = heat.get(k).copied().unwrap_or(0);
                    (k.clone(), h, bytes)
                })
                .collect();
            list.sort_by_key(|((sid, col), h, _)| (*h, *sid, col.clone()));
            list
        };

        let mut freed = 0usize;
        for ((sid, col), _, _) in candidates {
            freed = freed.saturating_add(self.evict_vram_column(sid, &col));
            if freed >= target_bytes {
                break;
            }
        }
        freed
    }

    pub fn vram_segment_count(&self) -> usize {
        self.manifest
            .load()
            .segments
            .iter()
            .filter(|e| e.tier == ResidencyTier::Vram)
            .count()
    }

    pub fn host_ram_segment_count(&self) -> usize {
        self.manifest
            .load()
            .segments
            .iter()
            .filter(|e| e.tier == ResidencyTier::HostRam)
            .count()
    }

    pub fn host_ram_bytes_eligible_for_vram(&self) -> usize {
        self.manifest
            .load()
            .segments
            .iter()
            .filter(|e| e.tier == ResidencyTier::HostRam)
            .filter_map(|e| e.segment.as_ref().map(|s| s.memory_breakdown().total_bytes))
            .sum()
    }

    pub fn total_heat(&self) -> u64 {
        self.manifest.load().segments.iter().map(|e| e.heat()).sum()
    }

    /// Lock-free snapshot of the current published `Manifest`.
    pub fn manifest(&self) -> Arc<Manifest> {
        self.manifest.load_full()
    }

    /// Number of staged mutations waiting for the next `OPTIMIZE`.
    pub fn pending_mutations(&self) -> usize {
        self.staging.pending_count()
    }

    /// Stage an `INSERT` (orthogonal to live queries until `OPTIMIZE`).
    pub fn insert(&self, row: Row) -> Result<u64, String> {
        let key = self.schema.validate_row(&row)?;
        let mut staged_lsn = self.staged_max_lsn.lock().unwrap();
        if let Some(p) = &self.persistence {
            let lsn = p.wal.append_and_sync(
                p.partition_id,
                WalEntry::Mutation(StagedMutation::Insert {
                    key,
                    row: row.clone(),
                }),
            )?;
            *staged_lsn = Some(staged_lsn.map_or(lsn, |cur| cur.max(lsn)));
        }
        self.staging.append_raw_mutation(StagedMutation::Insert { key, row });
        Ok(key)
    }

    /// Stage an `UPDATE` (orthogonal to live queries until `OPTIMIZE`).
    pub fn update(&self, row: Row) -> Result<u64, String> {
        let key = self.schema.validate_row(&row)?;
        let mut staged_lsn = self.staged_max_lsn.lock().unwrap();
        if let Some(p) = &self.persistence {
            let lsn = p.wal.append_and_sync(
                p.partition_id,
                WalEntry::Mutation(StagedMutation::Update {
                    key,
                    row: row.clone(),
                }),
            )?;
            *staged_lsn = Some(staged_lsn.map_or(lsn, |cur| cur.max(lsn)));
        }
        self.staging.append_raw_mutation(StagedMutation::Update { key, row });
        Ok(key)
    }

    /// Stage a partial-column `UPDATE` (orthogonal to live queries until `OPTIMIZE`).
    pub fn patch(&self, primary_key: u64, updates: Vec<(usize, ScalarValue)>) -> Result<(), String> {
        // Validate types before persisting to WAL.
        for (col_idx, val) in &updates {
            let spec = self
                .schema
                .columns
                .get(*col_idx)
                .ok_or_else(|| format!("column index {col_idx} out of bounds"))?;
            if !val.matches_column_type(spec.col_type) {
                return Err(format!(
                    "type mismatch for column '{}': expected {:?}",
                    spec.name, spec.col_type
                ));
            }
        }
        let mut staged_lsn = self.staged_max_lsn.lock().unwrap();
        if let Some(p) = &self.persistence {
            let lsn = p.wal.append_and_sync(
                p.partition_id,
                WalEntry::Mutation(StagedMutation::Patch {
                    key: primary_key,
                    updates: updates.clone(),
                }),
            )?;
            *staged_lsn = Some(staged_lsn.map_or(lsn, |cur| cur.max(lsn)));
        }
        self.staging.append_raw_mutation(StagedMutation::Patch {
            key: primary_key,
            updates,
        });
        Ok(())
    }

    /// Stage a `DELETE` tombstone by primary key (orthogonal to live queries until `OPTIMIZE`).
    pub fn delete(&self, primary_key: u64) {
        let mut staged_lsn = self.staged_max_lsn.lock().unwrap();
        if let Some(p) = &self.persistence {
            if let Ok(lsn) = p.wal.append_and_sync(
                p.partition_id,
                WalEntry::Mutation(StagedMutation::Delete { key: primary_key }),
            ) {
                *staged_lsn = Some(staged_lsn.map_or(lsn, |cur| cur.max(lsn)));
            }
        }
        self.staging.append_delete(primary_key);
    }

    /// Stage a columnar bulk batch (from `COPY ... FROM`) without per-row allocations.
    /// Remains completely invisible to live queries until `OPTIMIZE` (ADR-0009 Option A).
    pub fn stage_bulk_batch(&self, batch: ColumnarBatch) -> Result<(), String> {
        if batch.num_rows == 0 {
            return Ok(());
        }
        let mut staged_lsn = self.staged_max_lsn.lock().unwrap();
        if let Some(p) = &self.persistence {
            if let Some(lsn) = p.wal.append_bulk_chunks(
                p.partition_id,
                &batch,
                self.schema.pk_index(),
                DEFAULT_WAL_BULK_CHUNK_ROWS,
            )? {
                *staged_lsn = Some(staged_lsn.map_or(lsn, |cur| cur.max(lsn)));
            }
        }
        self.staging.append_bulk_batch(batch);
        Ok(())
    }

    /// Execute an analytical query against the current published `Manifest`:
    /// 1. Lock-free `Manifest` snapshot (never reads staged append log).
    /// 2. Upfront min/max zone-map pruning.
    /// 3. Hybrid parallel execution: VRAM segments on CUDA + Host-RAM/Disk segments on CPU.
    /// 4. Associative partial-aggregate merge (`COUNT`, `SUM`).
    pub fn query(&self, query: &Query, strategy: Strategy) -> Result<MultiSegmentResult, String> {
        let t0 = Instant::now();
        let manifest = self.manifest.load();
        let total_segments = manifest.segments.len();

        let mut pruned_segments = 0usize;
        let mut gpu_entries: Vec<Arc<SegmentEntry>> = Vec::new();
        let mut cpu_entries: Vec<Arc<SegmentEntry>> = Vec::new();
        let mut disk_segments = 0usize;

        for entry in &manifest.segments {
            if !entry.zone_map.may_match_filter(&query.filter) {
                pruned_segments += 1;
                continue;
            }
            entry.heat.fetch_add(1, Ordering::Relaxed);
            match entry.tier {
                ResidencyTier::Vram if self.cuda_active() => gpu_entries.push(Arc::clone(entry)),
                ResidencyTier::Disk => {
                    disk_segments += 1;
                    cpu_entries.push(Arc::clone(entry));
                }
                _ => cpu_entries.push(Arc::clone(entry)),
            }
        }

        let gpu_count = gpu_entries.len();
        let cpu_count = cpu_entries.len();

        // Execute VRAM segments (CUDA) and Host-RAM/Disk segments (CPU) concurrently!
        let (gpu_res, cpu_res) = std::thread::scope(|s| {
            let gpu_handle = if !gpu_entries.is_empty() {
                Some(s.spawn(|| self.execute_gpu_batch(&gpu_entries, query, strategy)))
            } else {
                None
            };

            let cpu_out = if !cpu_entries.is_empty() {
                self.execute_cpu_batch(&cpu_entries, query, strategy)
            } else {
                Ok((0u64, 0usize, 0u64, 0u64))
            };

            let gpu_out = match gpu_handle {
                Some(h) => h.join().unwrap_or_else(|_| Err("GPU worker thread panicked".into())),
                None => Ok((0u64, 0usize, 0u64, 0u64)),
            };
            (gpu_out, cpu_out)
        });

        let (gpu_val, gpu_bytes, gpu_hits, gpu_misses) = gpu_res?;
        let (cpu_val, cpu_bytes, cpu_hits, cpu_misses) = cpu_res?;

        // Both Aggregation::Count and Aggregation::Sum are associative under addition.
        let value = match &query.agg {
            Aggregation::Count | Aggregation::Sum(_) => gpu_val.saturating_add(cpu_val),
        };

        Ok(MultiSegmentResult {
            value,
            manifest_version: manifest.version,
            total_segments,
            pruned_segments,
            gpu_segments: gpu_count,
            cpu_segments: cpu_count,
            disk_segments,
            bytes_accessed: gpu_bytes + cpu_bytes,
            cache_hits: gpu_hits + cpu_hits,
            cache_misses: gpu_misses + cpu_misses,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }

    /// Manual `OPTIMIZE` (ADR-0009):
    /// - Drains staged mutations without blocking live queries.
    /// - Isolates untouched segments using primary-key zone maps.
    /// - Reconciles affected segments + staged mutations into new PK-sorted BSI segments.
    /// - Pre-warms top-K hottest predicates from retiring segments onto new segments.
    /// - Atomically swaps `Manifest` via `ArcSwap` and reclaims retired segment caches/VRAM.
    pub fn optimize(&self) -> Result<OptimizeReport, String> {
        let _opt_guard = self.optimize_lock.lock().unwrap();
        let t_total = Instant::now();

        let (drained_lsn, mutations, bulk_batches) = {
            // A writer holds this lock from WAL append through staging in memory.
            let mut staged_lsn = self.staged_max_lsn.lock().unwrap();
            (
                staged_lsn.take(),
                self.staging.take_batch(),
                self.staging.take_bulk_batches(),
            )
        };
        let first_new_id = self.next_segment_id.load(Ordering::Relaxed);
        let result = self.optimize_batch(&mutations, &bulk_batches, drained_lsn, t_total);
        if result.is_err() {
            let mut staged_lsn = self.staged_max_lsn.lock().unwrap();
            self.staging.restore_batch(mutations, bulk_batches);
            *staged_lsn = (*staged_lsn).max(drained_lsn);
            drop(staged_lsn);

            let next_id = self.next_segment_id.load(Ordering::Relaxed);
            for id in first_new_id..next_id {
                self.reclaim_retired_segment(id);
                if let Some(p) = &self.persistence {
                    p.remove_segment(id);
                }
            }
        }
        result
    }

    fn optimize_batch(
        &self,
        mutations: &[StagedMutation],
        bulk_batches: &[ColumnarBatch],
        drained_lsn: Option<u64>,
        t_total: Instant,
    ) -> Result<OptimizeReport, String> {
        let bulk_rows: usize = bulk_batches.iter().map(|b| b.num_rows).sum();
        let mutations_applied = mutations.len() + bulk_rows;
        let current = self.manifest.load_full();

        if mutations_applied == 0 {
            return Ok(OptimizeReport {
                manifest_version: current.version,
                mutations_applied: 0,
                untouched_segments: current.segments.len(),
                retired_segments: 0,
                created_segments: 0,
                prewarmed_predicates: 0,
                compile_ms: 0.0,
                upload_and_prewarm_ms: 0.0,
                total_ms: t_total.elapsed().as_secs_f64() * 1e3,
            });
        }

        // Partition existing segments into untouched vs affected using PK zone maps.
        let pk_col = &self.schema.primary_key;
        let mut untouched: Vec<Arc<SegmentEntry>> = Vec::new();
        let mut affected_entries: Vec<Arc<SegmentEntry>> = Vec::new();

        for entry in &current.segments {
            let mut is_affected = mutations.iter().any(|m| {
                let key = m.key();
                match m {
                    StagedMutation::Update { .. }
                    | StagedMutation::Patch { .. }
                    | StagedMutation::Delete { .. }
                    | StagedMutation::Insert { .. } => entry.zone_map.contains_key(pk_col, key),
                }
            });
            if !is_affected && !bulk_batches.is_empty() {
                match entry.zone_map.columns.get(pk_col) {
                    Some(ColumnZoneMap::Int { min, max }) => {
                        is_affected = bulk_batches
                            .iter()
                            .any(|b| b.max_pk >= *min && b.min_pk <= *max);
                    }
                    Some(ColumnZoneMap::SignedInt { min, max }) => {
                        let lo = (*min as u64) ^ (1u64 << 63);
                        let hi = (*max as u64) ^ (1u64 << 63);
                        is_affected = bulk_batches
                            .iter()
                            .any(|b| b.max_pk >= lo && b.min_pk <= hi);
                    }
                    _ => {}
                }
            }
            if is_affected {
                affected_entries.push(Arc::clone(entry));
            } else {
                untouched.push(Arc::clone(entry));
            }
        }

        // Collect top-K hottest predicates from retiring segments BEFORE dropping them.
        let hot_predicates = self.collect_top_k_predicates(&affected_entries);

        // Compile replacement immutable BSI segments on CPU threads (live queries unaffected).
        let t_compile = Instant::now();
        let new_segments = if mutations.is_empty() && affected_entries.is_empty() {
            // Fast path: pure bulk append (e.g. COPY FROM CSV) with zero PK overlap ->
            // compile directly from columnar buffers in parallel without Row/BTreeMap overhead!
            let chunk_size = self.config.target_segment_rows.max(1);
            let mut jobs: Vec<(&ColumnarBatch, usize, usize, u64)> = Vec::new();
            for batch in bulk_batches {
                let mut start = 0;
                while start < batch.num_rows {
                    let end = (start + chunk_size).min(batch.num_rows);
                    let id = self.next_segment_id.fetch_add(1, Ordering::Relaxed);
                    jobs.push((batch, start, end, id));
                    start = end;
                }
            }
            jobs.into_par_iter()
                .map(|(batch, start, end, id)| {
                    compile_columnar_slice(id, &self.schema, batch, start, end).map(Arc::new)
                })
                .collect::<Result<Vec<_>, _>>()?
        } else {
            let affected_segments: Vec<Arc<Segment>> = affected_entries
                .iter()
                .map(|e| e.load_host_segment())
                .collect::<Result<Vec<_>, _>>()?;

            reconcile_batches(
                &self.schema,
                &affected_segments,
                mutations,
                bulk_batches,
                self.config.target_segment_rows,
                &self.next_segment_id,
            )?
        };
        let compile_ms = t_compile.elapsed().as_secs_f64() * 1e3;

        // Upload new segments to VRAM (within shared budget) and pre-warm hot predicates BEFORE swap.
        let t_up = Instant::now();
        let mut new_entries = Vec::with_capacity(new_segments.len());
        let mut prewarmed_predicates = 0usize;

        for seg in new_segments {
            let zm = SegmentZoneMap::from_segment(&seg);
            let seg_bytes = seg.memory_breakdown().total_bytes;
            let (tier, vram_bytes) = self.try_place_in_vram(&seg, seg_bytes, 0)?;

            // Pre-warm top-K predicates on the replacement segment before publishing!
            if !hot_predicates.is_empty() {
                prewarmed_predicates += self.prewarm_segment(&seg, tier, &hot_predicates)?;
            }

            let disk_path = if let Some(p) = &self.persistence {
                Some(p.save_segment(&seg)?)
            } else {
                None
            };

            new_entries.push(Arc::new(SegmentEntry {
                id: seg.id,
                num_rows: seg.num_rows,
                zone_map: zm,
                tier,
                segment: Some(seg),
                disk_path,
                vram_bytes,
                heat: Arc::new(AtomicU64::new(0)),
            }));
        }
        let upload_and_prewarm_ms = t_up.elapsed().as_secs_f64() * 1e3;

        let untouched_count = untouched.len();
        let retired_count = affected_entries.len();
        let created_count = new_entries.len();

        let mut next_segments = untouched;
        next_segments.extend(new_entries);
        // Keep segments ordered by segment ID for deterministic inspection.
        next_segments.sort_by_key(|e| e.id);

        let next_version = current.version + 1;
        let new_checkpoint_lsn = drained_lsn.or(*self.checkpoint_lsn.lock().unwrap());

        // Persist manifest.json atomically BEFORE swapping in-memory Manifest (ADR-0011).
        if let Some(p) = &self.persistence {
            let pm = PersistedManifest {
                version: next_version,
                next_segment_id: self.next_segment_id.load(Ordering::Relaxed),
                checkpoint_lsn: new_checkpoint_lsn,
                segment_ids: next_segments.iter().map(|s| s.id).collect(),
            };
            p.write_manifest_atomic(&pm)?;
        }

        self.manifest.store(Arc::new(Manifest {
            version: next_version,
            segments: next_segments,
        }));

        // Reclaim retired segments' caches, VRAM, on-disk .seg files, and purge old WAL segments.
        for retired in &affected_entries {
            self.reclaim_retired_segment(retired.id);
            if let Some(p) = &self.persistence {
                p.remove_segment(retired.id);
            }
        }
        if let Some(p) = &self.persistence {
            *self.checkpoint_lsn.lock().unwrap() = new_checkpoint_lsn;
            if let Some(ck) = new_checkpoint_lsn {
                let _ = p.wal.purge_before(p.partition_id, ck);
            }
        }

        Ok(OptimizeReport {
            manifest_version: next_version,
            mutations_applied,
            untouched_segments: untouched_count,
            retired_segments: retired_count,
            created_segments: created_count,
            prewarmed_predicates,
            compile_ms,
            upload_and_prewarm_ms,
            total_ms: t_total.elapsed().as_secs_f64() * 1e3,
        })
    }

    /// Configured target number of rows per immutable segment.
    #[must_use]
    pub fn target_segment_rows(&self) -> usize {
        self.config.target_segment_rows.max(1)
    }

    /// Stream columnar batches directly into immutable segments without staging in RAM or `pwal`.
    ///
    /// Each batch is compiled into immutable `.seg` segments, saved to disk when persistent,
    /// placed into VRAM if budget permits, and published atomically via `Manifest` swap once
    /// the entire stream succeeds. On any error, newly created segments are reclaimed and the
    /// manifest remains unchanged.
    ///
    /// # Errors
    /// Returns an error if any batch in the stream fails, segment compilation fails, or
    /// persisting segments/manifest to disk fails.
    pub fn ingest_stream<I>(&self, batches: I) -> Result<StreamIngestReport, String>
    where
        I: IntoIterator<Item = Result<ColumnarBatch, String>>,
    {
        let _opt_guard = self.optimize_lock.lock().expect("optimize lock poisoned");
        let t_total = Instant::now();
        let current = self.manifest.load_full();
        let first_new_id = self.next_segment_id.load(Ordering::Relaxed);

        let result = self.ingest_stream_inner(&current, batches, t_total);
        if result.is_err() {
            let next_id = self.next_segment_id.load(Ordering::Relaxed);
            for id in first_new_id..next_id {
                self.reclaim_retired_segment(id);
                if let Some(p) = &self.persistence {
                    p.remove_segment(id);
                }
            }
        }
        result
    }

    fn ingest_stream_inner<I>(
        &self,
        current: &Manifest,
        batches: I,
        t_total: Instant,
    ) -> Result<StreamIngestReport, String>
    where
        I: IntoIterator<Item = Result<ColumnarBatch, String>>,
    {
        let chunk_size = self.config.target_segment_rows.max(1);
        let mut new_entries: Vec<Arc<SegmentEntry>> = Vec::new();
        let mut rows_loaded = 0usize;

        for batch_res in batches {
            let batch = batch_res?;
            if batch.num_rows == 0 {
                continue;
            }
            let mut start = 0;
            while start < batch.num_rows {
                let end = (start + chunk_size).min(batch.num_rows);
                let id = self.next_segment_id.fetch_add(1, Ordering::Relaxed);
                let seg = Arc::new(compile_columnar_slice(
                    id,
                    &self.schema,
                    &batch,
                    start,
                    end,
                )?);
                let zm = SegmentZoneMap::from_segment(&seg);
                let seg_bytes = seg.memory_breakdown().total_bytes;
                let (tier, vram_bytes) = self.try_place_in_vram(&seg, seg_bytes, 0)?;
                let disk_path = if let Some(p) = &self.persistence {
                    Some(p.save_segment(&seg)?)
                } else {
                    None
                };

                new_entries.push(Arc::new(SegmentEntry {
                    id: seg.id,
                    num_rows: seg.num_rows,
                    zone_map: zm,
                    tier,
                    segment: Some(seg),
                    disk_path,
                    vram_bytes,
                    heat: Arc::new(AtomicU64::new(0)),
                }));
                rows_loaded += end - start;
                start = end;
            }
        }

        if rows_loaded == 0 {
            return Ok(StreamIngestReport {
                rows_loaded: 0,
                segments_created: 0,
                manifest_version: current.version,
                load_ms: t_total.elapsed().as_secs_f64() * 1e3,
            });
        }

        let segments_created = new_entries.len();
        let mut next_segments = current.segments.clone();
        next_segments.extend(new_entries);
        next_segments.sort_by_key(|e| e.id);

        let next_version = current.version + 1;
        let checkpoint_lsn = *self.checkpoint_lsn.lock().expect("checkpoint lock poisoned");

        if let Some(p) = &self.persistence {
            let pm = PersistedManifest {
                version: next_version,
                next_segment_id: self.next_segment_id.load(Ordering::Relaxed),
                checkpoint_lsn,
                segment_ids: next_segments.iter().map(|s| s.id).collect(),
            };
            p.write_manifest_atomic(&pm)?;
        }

        self.manifest.store(Arc::new(Manifest {
            version: next_version,
            segments: next_segments,
        }));

        Ok(StreamIngestReport {
            rows_loaded,
            segments_created,
            manifest_version: next_version,
            load_ms: t_total.elapsed().as_secs_f64() * 1e3,
        })
    }

    /// Spill a warm `HostRam` segment to the cold `Disk` tier (ADR-0008),
    /// keeping its lightweight `SegmentZoneMap` in Host RAM for upfront pruning.
    pub fn spill_segment_to_disk(&self, segment_id: u64) -> Result<PathBuf, String> {
        let _opt_guard = self.optimize_lock.lock().unwrap();
        let cold_dir = self
            .config
            .cold_dir
            .as_ref()
            .ok_or_else(|| "EngineConfig::cold_dir is not configured".to_string())?;
        std::fs::create_dir_all(cold_dir)
            .map_err(|e| format!("failed to create cold_dir {:?}: {e}", cold_dir))?;

        let current = self.manifest.load_full();
        let mut updated = Vec::with_capacity(current.segments.len());
        let mut spilled_path = None;

        for entry in &current.segments {
            if entry.id == segment_id {
                let seg = entry.load_host_segment()?;
                let path = cold_dir.join(format!("segment_{segment_id}.seg"));
                seg.save(&path)
                    .map_err(|e| format!("failed to spill segment {segment_id} to {:?}: {e}", path))?;
                self.reclaim_retired_segment(segment_id);
                updated.push(Arc::new(SegmentEntry {
                    id: entry.id,
                    num_rows: entry.num_rows,
                    zone_map: entry.zone_map.clone(),
                    tier: ResidencyTier::Disk,
                    segment: None,
                    disk_path: Some(path.clone()),
                    vram_bytes: 0,
                    heat: Arc::clone(&entry.heat),
                }));
                spilled_path = Some(path);
            } else {
                updated.push(Arc::clone(entry));
            }
        }

        let path = spilled_path
            .ok_or_else(|| format!("segment {segment_id} not found in current manifest"))?;
        self.manifest.store(Arc::new(Manifest {
            version: current.version + 1,
            segments: updated,
        }));
        Ok(path)
    }

    /// Evict this table's coldest `Vram` segments back to `HostRam` until at least
    /// `target_bytes` have been freed (pass `usize::MAX` to evict all VRAM segments).
    /// Returns `(evicted_segments, freed_bytes)`.
    pub fn evict_vram_bytes(&self, target_bytes: usize) -> (usize, usize) {
        if target_bytes == 0 {
            return (0, 0);
        }
        let _opt_guard = self.optimize_lock.lock().unwrap();
        let current = self.manifest.load_full();

        let mut vram_segs: Vec<&Arc<SegmentEntry>> = current
            .segments
            .iter()
            .filter(|e| e.tier == ResidencyTier::Vram)
            .collect();
        if vram_segs.is_empty() {
            return (0, 0);
        }

        // Evict coldest segments first (tie-break by segment ID descending).
        vram_segs.sort_by_key(|e| (e.heat(), std::cmp::Reverse(e.id)));

        let mut to_evict: HashSet<u64> = HashSet::new();
        let mut freed_bytes = 0usize;
        for entry in vram_segs {
            to_evict.insert(entry.id);
            freed_bytes = freed_bytes.saturating_add(entry.vram_bytes);
            if freed_bytes >= target_bytes {
                break;
            }
        }

        if to_evict.is_empty() {
            return (0, 0);
        }

        let next_segments: Vec<Arc<SegmentEntry>> = current
            .segments
            .iter()
            .map(|e| {
                if to_evict.contains(&e.id) {
                    Arc::new(SegmentEntry {
                        id: e.id,
                        num_rows: e.num_rows,
                        zone_map: e.zone_map.clone(),
                        tier: ResidencyTier::HostRam,
                        segment: e.segment.clone(),
                        disk_path: e.disk_path.clone(),
                        vram_bytes: 0,
                        heat: Arc::clone(&e.heat),
                    })
                } else {
                    Arc::clone(e)
                }
            })
            .collect();

        let next_version = current.version + 1;
        self.manifest.store(Arc::new(Manifest {
            version: next_version,
            segments: next_segments,
        }));

        for seg_id in &to_evict {
            self.reclaim_vram_only(*seg_id);
        }

        (to_evict.len(), freed_bytes)
    }

    /// Attempt to upload any `HostRam` segments of this table into `Vram` within
    /// the shared `VramBudget` (hottest segments first). No-op for `Cold` tables.
    /// Returns `(promoted_segments, uploaded_bytes)`.
    pub fn promote_to_vram(&self) -> Result<(usize, usize), String> {
        let _opt_guard = self.optimize_lock.lock().unwrap();
        if self.vram_priority() == VramPriority::Cold || !self.vram_upload_enabled() {
            return Ok((0, 0));
        }

        let current = self.manifest.load_full();
        let mut candidates: Vec<Arc<SegmentEntry>> = current
            .segments
            .iter()
            .filter(|e| e.tier == ResidencyTier::HostRam)
            .cloned()
            .collect();
        if candidates.is_empty() {
            return Ok((0, 0));
        }
        candidates.sort_by_key(|e| (std::cmp::Reverse(e.heat()), e.id));

        let mut promoted_map: HashMap<u64, usize> = HashMap::new();
        #[allow(unused_mut)]
        let mut uploaded_bytes = 0usize;

        for cand in candidates {
            let seg = cand.load_host_segment()?;
            let est_bytes = seg.memory_breakdown().total_bytes;
            let (tier, vbytes) = self.try_place_in_vram(&seg, est_bytes, 0)?;
            if tier == ResidencyTier::Vram {
                promoted_map.insert(cand.id, vbytes);
                uploaded_bytes = uploaded_bytes.saturating_add(vbytes);
            }
        }

        if promoted_map.is_empty() {
            return Ok((0, 0));
        }

        let next_segments: Vec<Arc<SegmentEntry>> = current
            .segments
            .iter()
            .map(|e| {
                if let Some(&vbytes) = promoted_map.get(&e.id) {
                    Arc::new(SegmentEntry {
                        id: e.id,
                        num_rows: e.num_rows,
                        zone_map: e.zone_map.clone(),
                        tier: ResidencyTier::Vram,
                        segment: e.segment.clone(),
                        disk_path: e.disk_path.clone(),
                        vram_bytes: vbytes,
                        heat: Arc::clone(&e.heat),
                    })
                } else {
                    Arc::clone(e)
                }
            })
            .collect();

        let next_version = current.version + 1;
        self.manifest.store(Arc::new(Manifest {
            version: next_version,
            segments: next_segments,
        }));

        Ok((promoted_map.len(), uploaded_bytes))
    }

    /// Heat-based promotion pass (ADR-0008):
    /// Promotes `HostRam` segments whose `heat >= promotion_heat_threshold` into `Vram`,
    /// evicting the coldest `Vram` segments back to `HostRam` if needed to stay within
    /// the shared `VramBudget`.
    pub fn promote_hot_segments(&self) -> Result<PromotionReport, String> {
        let _opt_guard = self.optimize_lock.lock().unwrap();
        let current = self.manifest.load_full();
        if self.vram_priority() == VramPriority::Cold || !self.vram_upload_enabled() {
            return Ok(PromotionReport {
                manifest_version: current.version,
                ..Default::default()
            });
        }

        let threshold = self.config.promotion_heat_threshold;
        let mut candidates: Vec<Arc<SegmentEntry>> = current
            .segments
            .iter()
            .filter(|e| e.tier == ResidencyTier::HostRam && e.heat() >= threshold)
            .cloned()
            .collect();
        if candidates.is_empty() {
            return Ok(PromotionReport {
                manifest_version: current.version,
                ..Default::default()
            });
        }
        // Promote hottest candidates first.
        candidates.sort_by_key(|e| std::cmp::Reverse(e.heat()));

        let mut tier_map: HashMap<u64, (ResidencyTier, usize)> = current
            .segments
            .iter()
            .map(|e| (e.id, (e.tier, e.vram_bytes)))
            .collect();

        let mut promoted = 0usize;
        let mut evicted: Vec<(u64, usize)> = Vec::new();
        let mut planned_release = 0usize;
        let budget_limit = self.vram_budget.limit();

        for cand in candidates {
            let seg = cand.load_host_segment()?;
            let needed = seg.memory_breakdown().total_bytes;
            if needed > budget_limit {
                continue;
            }

            // Plan evictions of colder segments for this candidate.
            let first_eviction = evicted.len();
            while self.vram_budget.used() + needed > budget_limit.saturating_add(planned_release) {
                let victim = current
                    .segments
                    .iter()
                    .filter(|e| {
                        tier_map
                            .get(&e.id)
                            .map(|(t, _)| *t == ResidencyTier::Vram)
                            .unwrap_or(false)
                            && e.heat() < cand.heat()
                    })
                    .min_by_key(|e| e.heat());

                let Some(v) = victim else {
                    break;
                };
                let vid = v.id;
                let vbytes = tier_map.get(&vid).map(|(_, b)| *b).unwrap_or(0);
                planned_release = planned_release.saturating_add(vbytes);
                tier_map.insert(vid, (ResidencyTier::HostRam, 0));
                evicted.push((vid, vbytes));
            }

            if self.vram_budget.used() + needed <= budget_limit.saturating_add(planned_release) {
                let (tier, vbytes) = self.try_place_in_vram(&seg, needed, planned_release)?;
                if tier == ResidencyTier::Vram {
                    tier_map.insert(cand.id, (ResidencyTier::Vram, vbytes));
                    promoted += 1;
                    continue;
                }
            }

            // Preserve current residents when this candidate could not be uploaded.
            for (id, bytes) in evicted.drain(first_eviction..) {
                tier_map.insert(id, (ResidencyTier::Vram, bytes));
                planned_release = planned_release.saturating_sub(bytes);
            }
        }

        if promoted == 0 {
            return Ok(PromotionReport {
                manifest_version: current.version,
                ..Default::default()
            });
        }

        let next_segments: Vec<Arc<SegmentEntry>> = current
            .segments
            .iter()
            .map(|e| {
                let (tier, vram_bytes) = tier_map[&e.id];
                if tier == e.tier && vram_bytes == e.vram_bytes {
                    Arc::clone(e)
                } else {
                    Arc::new(SegmentEntry {
                        id: e.id,
                        num_rows: e.num_rows,
                        zone_map: e.zone_map.clone(),
                        tier,
                        segment: e.segment.clone(),
                        disk_path: e.disk_path.clone(),
                        vram_bytes,
                        heat: Arc::clone(&e.heat),
                    })
                }
            })
            .collect();

        let next_version = current.version + 1;
        self.manifest.store(Arc::new(Manifest {
            version: next_version,
            segments: next_segments,
        }));

        for (vid, _) in &evicted {
            self.reclaim_vram_only(*vid);
        }

        Ok(PromotionReport {
            promoted_segments: promoted,
            evicted_to_ram: evicted.len(),
            manifest_version: next_version,
        })
    }

    fn execute_cpu_batch(
        &self,
        entries: &[Arc<SegmentEntry>],
        query: &Query,
        strategy: Strategy,
    ) -> Result<(u64, usize, u64, u64), String> {
        let mut cpu = self.cpu.lock().unwrap();
        let mut total_val = 0u64;
        let mut total_bytes = 0usize;
        let mut total_hits = 0u64;
        let mut total_misses = 0u64;

        for entry in entries {
            let seg = entry.load_host_segment()?;
            let res = CpuResidentSegment { segment: seg };
            let r = cpu.execute(&res, query, strategy)?;
            total_val = total_val.saturating_add(r.value);
            total_bytes += r.bytes_accessed;
            total_hits += r.cache_hits;
            total_misses += r.cache_misses;
        }
        Ok((total_val, total_bytes, total_hits, total_misses))
    }

    fn execute_gpu_batch(
        &self,
        entries: &[Arc<SegmentEntry>],
        query: &Query,
        strategy: Strategy,
    ) -> Result<(u64, usize, u64, u64), String> {
        #[cfg(feature = "cuda")]
        {
            let Some(cuda_lock) = &self.cuda else {
                return self.execute_cpu_batch(entries, query, strategy);
            };
            let mut cuda = cuda_lock.lock().unwrap();
            let residents = self.cuda_residents.lock().unwrap();
            let mut total_val = 0u64;
            let mut total_bytes = 0usize;
            let mut total_hits = 0u64;
            let mut total_misses = 0u64;

            for entry in entries {
                if let Some(res) = residents.get(&entry.id) {
                    let r = cuda.execute(res, query, strategy)?;
                    total_val = total_val.saturating_add(r.value);
                    total_bytes += r.bytes_accessed;
                    total_hits += r.cache_hits;
                    total_misses += r.cache_misses;
                } else {
                    // Fallback to CPU if VRAM handle was evicted concurrently.
                    drop(residents);
                    drop(cuda);
                    let (v, b, h, m) =
                        self.execute_cpu_batch(std::slice::from_ref(entry), query, strategy)?;
                    total_val = total_val.saturating_add(v);
                    total_bytes += b;
                    total_hits += h;
                    total_misses += m;
                    return Ok((total_val, total_bytes, total_hits, total_misses));
                }
            }
            Ok((total_val, total_bytes, total_hits, total_misses))
        }
        #[cfg(not(feature = "cuda"))]
        {
            self.execute_cpu_batch(entries, query, strategy)
        }
    }

    fn try_place_in_vram(
        &self,
        seg: &Arc<Segment>,
        est_bytes: usize,
        pending_release_bytes: usize,
    ) -> Result<(ResidencyTier, usize), String> {
        if self.vram_priority() == VramPriority::Cold || self.config.lazy_column_vram {
            return Ok((ResidencyTier::HostRam, 0));
        }

        #[cfg(feature = "cuda")]
        {
            if let Some(cuda_lock) = &self.cuda {
                if self
                    .vram_budget
                    .try_reserve_with_credit(est_bytes, pending_release_bytes)
                {
                    let cuda = cuda_lock.lock().unwrap();
                    match cuda.load_segment_if_fits(seg, est_bytes) {
                        Ok(Some(resident)) => {
                            let actual_vram = resident.vram_bytes;
                            self.vram_budget
                                .adjust_reservation(est_bytes, actual_vram);
                            {
                                let mut allocs = self
                                    .column_vram_allocations
                                    .lock()
                                    .expect("column_vram_allocations lock poisoned");
                                for (col_name, col) in &resident.columns {
                                    allocs.insert((seg.id, col_name.clone()), col.vram_bytes());
                                }
                            }
                            self.cuda_residents
                                .lock()
                                .unwrap()
                                .insert(seg.id, Arc::new(resident));
                            return Ok((ResidencyTier::Vram, actual_vram));
                        }
                        Ok(None) => {
                            self.vram_budget.release(est_bytes);
                        }
                        Err(e) => {
                            self.vram_budget.release(est_bytes);
                            return Err(e);
                        }
                    }
                }
            }
        }

        #[cfg(all(test, not(feature = "cuda")))]
        {
            if self.config.simulate_vram_in_tests
                && self
                    .vram_budget
                    .try_reserve_with_credit(est_bytes, pending_release_bytes)
            {
                let mut allocs = self
                    .column_vram_allocations
                    .lock()
                    .expect("column_vram_allocations lock poisoned");
                for (col_name, col) in &seg.columns {
                    allocs.insert((seg.id, col_name.clone()), col.total_byte_len());
                }
                return Ok((ResidencyTier::Vram, est_bytes));
            }
        }

        let _ = (seg, est_bytes, pending_release_bytes);
        Ok((ResidencyTier::HostRam, 0))
    }

    fn collect_top_k_predicates(&self, retired: &[Arc<SegmentEntry>]) -> Vec<Predicate> {
        let k = self.config.top_k_prewarm;
        if k == 0 || retired.is_empty() {
            return Vec::new();
        }
        let mut seen = HashSet::new();
        let mut out = Vec::new();

        {
            let cpu = self.cpu.lock().unwrap();
            for entry in retired {
                for p in cpu.top_k_cached_predicates(entry.id, k) {
                    if seen.insert(p.clone()) {
                        out.push(p);
                    }
                }
            }
        }

        #[cfg(feature = "cuda")]
        if let Some(cuda_lock) = &self.cuda {
            let cuda = cuda_lock.lock().unwrap();
            for entry in retired {
                for p in cuda.top_k_cached_predicates(entry.id, k) {
                    if seen.insert(p.clone()) {
                        out.push(p);
                    }
                }
            }
        }

        out.truncate(k);
        out
    }

    fn prewarm_segment(
        &self,
        seg: &Arc<Segment>,
        tier: ResidencyTier,
        predicates: &[Predicate],
    ) -> Result<usize, String> {
        #[cfg(feature = "cuda")]
        if tier == ResidencyTier::Vram {
            if let Some(cuda_lock) = &self.cuda {
                let mut cuda = cuda_lock.lock().unwrap();
                let residents = self.cuda_residents.lock().unwrap();
                if let Some(res) = residents.get(&seg.id) {
                    return cuda.prewarm_predicates(res, predicates);
                }
            }
        }
        let _ = tier;
        let mut cpu = self.cpu.lock().unwrap();
        let res = CpuResidentSegment {
            segment: Arc::clone(seg),
        };
        cpu.prewarm_predicates(&res, predicates)
    }

    fn reclaim_retired_segment(&self, segment_id: u64) {
        self.cpu.lock().unwrap().evict_segment_cache(segment_id);
        self.reclaim_vram_only(segment_id);
    }

    fn reclaim_vram_only(&self, segment_id: u64) {
        let mut freed = 0usize;
        {
            let mut allocs = self
                .column_vram_allocations
                .lock()
                .expect("column_vram_allocations lock poisoned");
            allocs.retain(|(sid, _), bytes| {
                if *sid == segment_id {
                    freed = freed.saturating_add(*bytes);
                    false
                } else {
                    true
                }
            });
        }
        {
            let mut heat = self
                .column_heat
                .lock()
                .expect("column_heat lock poisoned");
            heat.retain(|(sid, _), _| *sid != segment_id);
        }
        if freed > 0 {
            self.vram_budget.release(freed);
        }
        #[cfg(feature = "cuda")]
        {
            self.cuda_residents.lock().unwrap().remove(&segment_id);
            if let Some(cuda_lock) = &self.cuda {
                cuda_lock.lock().unwrap().evict_segment_cache(segment_id);
            }
        }
    }

    // ========================================================================
    // Phase 3: Two-Tier SQL Query Engine & Prepared Statements (ADR-0010)
    // ========================================================================

    /// Parse, validate, and eagerly compile any required Tier 2 NVRTC kernels
    /// ahead of time so live execution incurs 0 ms compile overhead.
    pub fn prepare_sql(&self, sql: &str) -> Result<PreparedQuery, String> {
        let ParsedSql::Select(plan) = parse_sql(sql, &self.schema)? else {
            return Err("PREPARE only supports SELECT queries".into());
        };
        let t0 = Instant::now();
        #[allow(unused_mut)]
        let mut kernels_compiled = 0usize;

        #[cfg(feature = "cuda")]
        if let Some(cuda_lock) = &self.cuda {
            if !plan.tier2_shapes.is_empty() {
                let num_masks = expected_gpu_mask_count(plan.filter.as_ref());
                let mut cuda = cuda_lock.lock().unwrap();
                for shape in &plan.tier2_shapes {
                    if cuda.prepare_tier2_shape(shape, num_masks)? {
                        kernels_compiled += 1;
                    }
                }
            }
        }

        Ok(PreparedQuery {
            sql: sql.to_string(),
            plan,
            compile_ms: t0.elapsed().as_secs_f64() * 1e3,
            kernels_compiled,
        })
    }

    /// Execute a previously prepared query with runtime `$1, $2, ...` parameters
    /// (0 ms SQL parse time, 0 ms Tier 2 compile time).
    pub fn execute_prepared(
        &self,
        prepared: &PreparedQuery,
        params: &[i64],
        strategy: Strategy,
    ) -> Result<SqlQueryResult, String> {
        self.execute_select_plan(&prepared.plan, params, strategy)
    }

    /// Execute any SQL statement (`SELECT`, `INSERT`, `UPDATE`, `DELETE`, `OPTIMIZE`,
    /// `PREPARE`, `EXECUTE`) against `ImmutableDb`.
    pub fn execute_sql(&self, sql: &str, strategy: Strategy) -> Result<SqlResponse, String> {
        match parse_sql(sql, &self.schema)? {
            ParsedSql::Select(plan) => {
                let res = self.execute_select_plan(&plan, &[], strategy)?;
                Ok(SqlResponse::Query(res))
            }
            ParsedSql::Insert(rows) => {
                let count = rows.len();
                for row in rows {
                    self.insert(row)?;
                }
                Ok(SqlResponse::Staged {
                    kind: "INSERT",
                    count,
                    pending_total: self.pending_mutations(),
                })
            }
            ParsedSql::Update { key, updates } => {
                self.patch(key, updates)?;
                Ok(SqlResponse::Staged {
                    kind: "UPDATE",
                    count: 1,
                    pending_total: self.pending_mutations(),
                })
            }
            ParsedSql::Delete { key } => {
                self.delete(key);
                Ok(SqlResponse::Staged {
                    kind: "DELETE",
                    count: 1,
                    pending_total: self.pending_mutations(),
                })
            }
            ParsedSql::Optimize => {
                let report = self.optimize()?;
                Ok(SqlResponse::Optimized(report))
            }
            ParsedSql::Prepare { name, inner_sql } => {
                let prepared = self.prepare_sql(&inner_sql)?;
                let tier = prepared.plan.tier;
                let kernels_compiled = prepared.kernels_compiled;
                let compile_ms = prepared.compile_ms;
                self.prepared_store
                    .lock()
                    .unwrap()
                    .insert(name.clone(), prepared);
                Ok(SqlResponse::Prepared {
                    name,
                    tier,
                    kernels_compiled,
                    compile_ms,
                })
            }
            ParsedSql::Execute { name, params } => {
                let prepared = self
                    .prepared_store
                    .lock()
                    .unwrap()
                    .get(&name)
                    .cloned()
                    .ok_or_else(|| format!("prepared statement '{name}' not found"))?;
                let res = self.execute_prepared(&prepared, &params, strategy)?;
                Ok(SqlResponse::Query(res))
            }
        }
    }

    fn execute_select_plan(
        &self,
        plan: &SelectPlan,
        params: &[i64],
        strategy: Strategy,
    ) -> Result<SqlQueryResult, String> {
        if plan.is_row_scan() {
            return self.execute_row_scan_plan(plan, params, strategy);
        }
        let t0 = Instant::now();
        let bound_filter: Option<Filter> = match &plan.filter {
            Some(pf) => Some(pf.bind(params)?),
            None => None,
        };
        let bound_group_by = plan.bind_group_by(&self.schema, params)?;
        let bound_aggs = plan.bind_aggs(&self.schema, params)?;

        // Determine per-group-key and per-agg string types for cross-segment dictionary remapping
        // and final CHAR(N) / VARCHAR formatting.
        let group_str_types: Vec<Option<ColumnType>> = bound_group_by
            .iter()
            .map(|g| {
                let col_name = g.as_simple_column()?;
                let ct = self
                    .schema
                    .columns
                    .iter()
                    .find(|c| c.name == col_name)?
                    .col_type;
                if ct.is_string() { Some(ct) } else { None }
            })
            .collect();
        let agg_str_types: Vec<Option<ColumnType>> = bound_aggs
            .iter()
            .map(|a| {
                if !matches!(a.kind, AggKind::Min | AggKind::Max) {
                    return None;
                }
                let col_name = a.expr.as_ref()?.as_simple_column()?;
                let ct = self
                    .schema
                    .columns
                    .iter()
                    .find(|c| c.name == col_name)?
                    .col_type;
                if ct.is_string() { Some(ct) } else { None }
            })
            .collect();
        let has_dict_strings = group_str_types
            .iter()
            .any(|t| matches!(t, Some(ColumnType::Varchar(_))))
            || agg_str_types
                .iter()
                .any(|t| matches!(t, Some(ColumnType::Varchar(_))));

        let required_cols =
            collect_query_columns(bound_filter.as_ref(), &bound_group_by, &bound_aggs);

        let manifest = self.manifest.load();
        let total_segments = manifest.segments.len();

        let mut pruned_segments = 0usize;
        let mut gpu_entries: Vec<Arc<SegmentEntry>> = Vec::new();
        let mut cpu_entries: Vec<Arc<SegmentEntry>> = Vec::new();
        let mut disk_segments = 0usize;

        for entry in &manifest.segments {
            if let Some(f) = &bound_filter {
                if !entry.zone_map.may_match_filter(f) {
                    pruned_segments += 1;
                    continue;
                }
            }
            entry.heat.fetch_add(1, Ordering::Relaxed);
            if self.config.lazy_column_vram
                && self.vram_upload_enabled()
                && self.vram_priority() != VramPriority::Cold
            {
                let _ = self.ensure_columns_in_vram(entry.id, &required_cols);
            }
            let use_gpu = if self.cuda_active() {
                if entry.tier == ResidencyTier::Vram {
                    true
                } else if self.config.lazy_column_vram {
                    let allocs = self
                        .column_vram_allocations
                        .lock()
                        .expect("column_vram_allocations lock poisoned");
                    !required_cols.is_empty()
                        && required_cols
                            .iter()
                            .all(|c| allocs.contains_key(&(entry.id, c.clone())))
                } else {
                    false
                }
            } else {
                false
            };

            if use_gpu {
                gpu_entries.push(Arc::clone(entry));
            } else if entry.tier == ResidencyTier::Disk {
                disk_segments += 1;
                cpu_entries.push(Arc::clone(entry));
            } else {
                cpu_entries.push(Arc::clone(entry));
            }
        }

        let gpu_count = gpu_entries.len();
        let cpu_count = cpu_entries.len();

        let mut string_interner = QueryStringInterner::default();
        let mut merged = if has_dict_strings {
            // Execute per-segment so each segment's independent StringDict codes are
            // remapped into `string_interner` (and MIN/MAX into MinStr/MaxStr) before merge.
            let mut acc = empty_agg_output();
            for entry in &gpu_entries {
                let seg = entry.load_host_segment()?;
                let seg_out = self.execute_gpu_aggs_batch(
                    std::slice::from_ref(entry),
                    bound_filter.as_ref(),
                    &bound_group_by,
                    &bound_aggs,
                    strategy,
                )?;
                let remapped = remap_segment_dict_strings(
                    seg_out,
                    &seg,
                    &bound_group_by,
                    &group_str_types,
                    &bound_aggs,
                    &agg_str_types,
                    &mut string_interner,
                );
                merge_agg_outputs(&mut acc, remapped);
            }
            // Run CPU segments in parallel, then remap & merge deterministically.
            let cpu_per_seg: Vec<(Arc<Segment>, SegmentAggOutput)> = cpu_entries
                .par_iter()
                .map(|entry| -> Result<_, String> {
                    let seg = entry.load_host_segment()?;
                    let mut cpu = CpuBackend::new(self.config.cache_policy);
                    let res = CpuResidentSegment {
                        segment: Arc::clone(&seg),
                    };
                    let out = cpu.execute_aggs(
                        &res,
                        bound_filter.as_ref(),
                        &bound_group_by,
                        &bound_aggs,
                        strategy,
                    )?;
                    Ok((seg, out))
                })
                .collect::<Result<Vec<_>, _>>()?;
            for (seg, seg_out) in cpu_per_seg {
                let remapped = remap_segment_dict_strings(
                    seg_out,
                    &seg,
                    &bound_group_by,
                    &group_str_types,
                    &bound_aggs,
                    &agg_str_types,
                    &mut string_interner,
                );
                merge_agg_outputs(&mut acc, remapped);
            }
            acc
        } else {
            let (gpu_out, cpu_out) = std::thread::scope(|s| {
                let gpu_handle = if !gpu_entries.is_empty() {
                    Some(s.spawn(|| {
                        self.execute_gpu_aggs_batch(
                            &gpu_entries,
                            bound_filter.as_ref(),
                            &bound_group_by,
                            &bound_aggs,
                            strategy,
                        )
                    }))
                } else {
                    None
                };

                let cpu_res = if !cpu_entries.is_empty() {
                    self.execute_cpu_aggs_batch(
                        &cpu_entries,
                        bound_filter.as_ref(),
                        &bound_group_by,
                        &bound_aggs,
                        strategy,
                    )
                } else {
                    Ok(empty_agg_output())
                };

                let gpu_res = match gpu_handle {
                    Some(h) => h.join().unwrap_or_else(|_| Err("GPU worker thread panicked".into())),
                    None => Ok(empty_agg_output()),
                };
                (gpu_res, cpu_res)
            });

            let mut acc = gpu_out?;
            merge_agg_outputs(&mut acc, cpu_out?);
            acc
        };

        // For ungrouped SQL aggregates, always emit 1 row even when 0 segments/rows matched.
        if plan.group_by.is_empty() && merged.groups.is_empty() {
            let empty_states = bound_aggs
                .iter()
                .enumerate()
                .map(|(i, a)| match (a.kind, agg_str_types[i]) {
                    (AggKind::Min, Some(ColumnType::Varchar(_))) => PartialAggState::MinStr(None),
                    (AggKind::Max, Some(ColumnType::Varchar(_))) => PartialAggState::MaxStr(None),
                    _ => PartialAggState::empty(a.kind),
                })
                .collect();
            merged.groups.insert(Vec::new(), empty_states);
        }

        let columns: Vec<String> = plan
            .projections
            .iter()
            .map(|p| match p {
                ProjectionItem::GroupCol { alias, .. }
                | ProjectionItem::Agg { alias, .. }
                | ProjectionItem::Column { alias, .. }
                | ProjectionItem::Expr { alias, .. } => alias.clone(),
            })
            .collect();

        let mut rows: Vec<Vec<AggValue>> = merged
            .groups
            .into_iter()
            .map(|(gkey, states)| {
                plan.projections
                    .iter()
                    .map(|p| match p {
                        ProjectionItem::GroupCol { group_idx, .. } => {
                            let raw_v = gkey[*group_idx];
                            match group_str_types[*group_idx] {
                                Some(ColumnType::Char(len)) => {
                                    AggValue::Str(unpack_char_be(raw_v as u64, len))
                                }
                                Some(ColumnType::Varchar(_)) => {
                                    AggValue::Str(string_interner.resolve(raw_v).to_string())
                                }
                                _ => AggValue::Int(raw_v),
                            }
                        }
                        ProjectionItem::Agg { agg_idx, .. } => {
                            let val = states[*agg_idx].finalize();
                            match (agg_str_types[*agg_idx], val) {
                                (Some(ColumnType::Char(len)), AggValue::Int(v)) => {
                                    AggValue::Str(unpack_char_be(v as u64, len))
                                }
                                (_, other) => other,
                            }
                        }
                        ProjectionItem::Column { .. } | ProjectionItem::Expr { .. } => {
                            unreachable!("row projections are handled by execute_row_scan_plan")
                        }
                    })
                    .collect()
            })
            .collect();

        if !plan.order_by.is_empty() {
            rows.sort_by(|a, b| {
                for ob in &plan.order_by {
                    let ord = cmp_agg_value(&a[ob.col_idx], &b[ob.col_idx]);
                    if ord != std::cmp::Ordering::Equal {
                        return if ob.asc { ord } else { ord.reverse() };
                    }
                }
                std::cmp::Ordering::Equal
            });
        } else if !plan.group_by.is_empty() {
            // Deterministic default ordering by group columns for clean output.
            rows.sort_by(|a, b| {
                for i in 0..plan.group_by.len().min(a.len()) {
                    let ord = cmp_agg_value(&a[i], &b[i]);
                    if ord != std::cmp::Ordering::Equal {
                        return ord;
                    }
                }
                std::cmp::Ordering::Equal
            });
        }

        if let Some(off) = plan.offset {
            if off >= rows.len() {
                rows.clear();
            } else {
                rows.drain(..off);
            }
        }
        if let Some(lim) = plan.limit {
            rows.truncate(lim);
        }

        Ok(SqlQueryResult {
            columns,
            rows,
            tier: plan.tier,
            manifest_version: manifest.version,
            total_segments,
            pruned_segments,
            gpu_segments: gpu_count,
            cpu_segments: cpu_count,
            disk_segments,
            cache_hits: merged.cache_hits,
            cache_misses: merged.cache_misses,
            jit_compiled: merged.jit_compiled,
            exec_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }

    fn execute_row_scan_plan(
        &self,
        plan: &SelectPlan,
        params: &[i64],
        strategy: Strategy,
    ) -> Result<SqlQueryResult, String> {
        const DEFAULT_ROW_SCAN_LIMIT: usize = 1_000;

        let t0 = Instant::now();
        let bound_filter: Option<Filter> = match &plan.filter {
            Some(pf) => Some(pf.bind(params)?),
            None => None,
        };

        let columns: Vec<String> = plan
            .projections
            .iter()
            .map(|p| match p {
                ProjectionItem::Column { alias, .. }
                | ProjectionItem::Expr { alias, .. }
                | ProjectionItem::GroupCol { alias, .. }
                | ProjectionItem::Agg { alias, .. } => alias.clone(),
            })
            .collect();

        // Pre-bind any arithmetic projection expressions once.
        let prepared_projs: Vec<PreparedProj> = plan
            .projections
            .iter()
            .map(|p| match p {
                ProjectionItem::Column { column, .. } => {
                    let ct = self
                        .schema
                        .columns
                        .iter()
                        .find(|c| c.name == *column)
                        .map(|c| c.col_type)
                        .ok_or_else(|| format!("unknown column '{column}'"))?;
                    Ok(PreparedProj::Col {
                        name: column.clone(),
                        col_type: ct,
                    })
                }
                ProjectionItem::Expr { expr, .. } => {
                    Ok(PreparedProj::Expr(expr.bind(AggKind::Sum, &self.schema, params)?))
                }
                _ => Err("internal error: unexpected aggregate projection in row scan".into()),
            })
            .collect::<Result<Vec<_>, String>>()?;

        let manifest = self.manifest.load();
        let total_segments = manifest.segments.len();

        let effective_limit = plan.limit.unwrap_or(DEFAULT_ROW_SCAN_LIMIT);
        let offset = plan.offset.unwrap_or(0);
        let fetch_limit = effective_limit.saturating_add(offset);

        if effective_limit == 0 {
            return Ok(SqlQueryResult {
                columns,
                rows: Vec::new(),
                tier: plan.tier,
                manifest_version: manifest.version,
                total_segments,
                pruned_segments: 0,
                gpu_segments: 0,
                cpu_segments: 0,
                disk_segments: 0,
                cache_hits: 0,
                cache_misses: 0,
                jit_compiled: 0,
                exec_ms: t0.elapsed().as_secs_f64() * 1e3,
            });
        }

        let has_order = !plan.order_by.is_empty();

        let mut pruned_segments = 0usize;
        let mut cpu_segments = 0usize;
        let mut disk_segments = 0usize;
        let mut cache_hits = 0u64;
        let mut cache_misses = 0u64;

        let eval_proj_val = |col_or_expr: &BoundSegProj<'_>, row_idx: usize| -> AggValue {
            match col_or_expr {
                BoundSegProj::Col { col, col_type } => match (col, *col_type) {
                    (crate::segment::ColumnData::Bool { bitmap }, _) => {
                        AggValue::Bool(bitmap.get(row_idx))
                    }
                    (crate::segment::ColumnData::U8 { raw, .. }, ColumnType::Char(len)) => {
                        AggValue::Str(unpack_char_be(u64::from(raw.as_slice()[row_idx]), len))
                    }
                    (crate::segment::ColumnData::U16 { raw, .. }, ColumnType::Char(len)) => {
                        AggValue::Str(unpack_char_be(u64::from(raw.as_slice()[row_idx]), len))
                    }
                    (crate::segment::ColumnData::U32 { raw, .. }, ColumnType::Char(len)) => {
                        AggValue::Str(unpack_char_be(u64::from(raw.as_slice()[row_idx]), len))
                    }
                    (crate::segment::ColumnData::U64 { raw, .. }, ColumnType::Char(len)) => {
                        AggValue::Str(unpack_char_be(raw.as_slice()[row_idx], len))
                    }
                    (crate::segment::ColumnData::U8 { raw, .. }, _) => {
                        AggValue::Int(raw.as_slice()[row_idx] as i64)
                    }
                    (crate::segment::ColumnData::U16 { raw, .. }, _) => {
                        AggValue::Int(raw.as_slice()[row_idx] as i64)
                    }
                    (crate::segment::ColumnData::U32 { raw, .. }, _) => {
                        AggValue::Int(raw.as_slice()[row_idx] as i64)
                    }
                    (crate::segment::ColumnData::U64 { raw, .. }, _) => {
                        AggValue::Int(raw.as_slice()[row_idx] as i64)
                    }
                    (crate::segment::ColumnData::I8 { raw, .. }, _) => {
                        AggValue::Int(i64::from(raw.as_slice()[row_idx]))
                    }
                    (crate::segment::ColumnData::I16 { raw, .. }, _) => {
                        AggValue::Int(i64::from(raw.as_slice()[row_idx]))
                    }
                    (crate::segment::ColumnData::I32 { raw, .. }, _) => {
                        AggValue::Int(i64::from(raw.as_slice()[row_idx]))
                    }
                    (crate::segment::ColumnData::I64 { raw, .. }, _) => {
                        AggValue::Int(raw.as_slice()[row_idx])
                    }
                    (crate::segment::ColumnData::DictString { dict, codes, .. }, _) => {
                        let code = codes.get_code(row_idx);
                        AggValue::Str(dict.get(code).unwrap_or("").to_string())
                    }
                },
                BoundSegProj::Expr { bound, cols } => AggValue::Int(eval_norm_row(
                    &bound.shape.body,
                    cols,
                    &bound.consts,
                    row_idx,
                )),
            }
        };

        let mut rows: Vec<Vec<AggValue>> = if has_order {
            // Bounded Top-K ORDER BY ... LIMIT N via parallel per-segment binary heaps:
            // each segment maintains an O(K) max-heap of its best K rows, evaluating only
            // ORDER BY keys before materializing the full row.
            let mut active_entries: Vec<Arc<SegmentEntry>> = Vec::new();
            for entry in &manifest.segments {
                if let Some(f) = &bound_filter {
                    if !entry.zone_map.may_match_filter(f) {
                        pruned_segments += 1;
                        continue;
                    }
                }
                entry.heat.fetch_add(1, Ordering::Relaxed);
                if entry.tier == ResidencyTier::Disk {
                    disk_segments += 1;
                }
                cpu_segments += 1;
                active_entries.push(Arc::clone(entry));
            }

            let order_asc: Vec<bool> = plan.order_by.iter().map(|ob| ob.asc).collect();
            let order_indices: Vec<usize> = plan.order_by.iter().map(|ob| ob.col_idx).collect();

            let seg_results: Vec<(Vec<Vec<AggValue>>, u64, u64)> = active_entries
                .par_iter()
                .map(|entry| -> Result<_, String> {
                    let seg = entry.load_host_segment()?;
                    let (mask, h, mi) = match &bound_filter {
                        Some(f) => {
                            let mut cpu = self.cpu.lock().unwrap();
                            let (m, h, mi) = cpu.eval_filter(&seg, f, strategy)?;
                            (Some(m), h, mi)
                        }
                        None => (None, 0, 0),
                    };
                    let seg_projs = bind_seg_projs(&prepared_projs, &seg)?;
                    let mut heap: BinaryHeap<TopKRow> =
                        BinaryHeap::with_capacity(fetch_limit.min(4096) + 1);

                    let mut consider = |row_idx: usize| {
                        let keys: Vec<AggValue> = order_indices
                            .iter()
                            .map(|&ci| eval_proj_val(&seg_projs[ci], row_idx))
                            .collect();
                        if heap.len() == fetch_limit {
                            if let Some(worst) = heap.peek() {
                                if cmp_topk_keys(&keys, &worst.keys, &order_asc)
                                    != std::cmp::Ordering::Less
                                {
                                    return;
                                }
                            }
                            heap.pop();
                        }
                        let full_row: Vec<AggValue> = seg_projs
                            .iter()
                            .map(|p| eval_proj_val(p, row_idx))
                            .collect();
                        heap.push(TopKRow {
                            keys,
                            asc: order_asc.clone(),
                            row: full_row,
                        });
                    };

                    match mask {
                        Some(bm) => {
                            for (w_idx, &word) in bm.words().iter().enumerate() {
                                let mut w = word;
                                let base = w_idx << 6;
                                while w != 0 {
                                    let tz = w.trailing_zeros() as usize;
                                    consider(base + tz);
                                    w &= w - 1;
                                }
                            }
                        }
                        None => {
                            for row_idx in 0..seg.num_rows {
                                consider(row_idx);
                            }
                        }
                    }

                    let mut out: Vec<TopKRow> = heap.into_vec();
                    out.sort_unstable();
                    Ok((out.into_iter().map(|t| t.row).collect(), h, mi))
                })
                .collect::<Result<Vec<_>, _>>()?;

            let mut merged_rows = Vec::with_capacity(fetch_limit.min(16_384));
            for (mut seg_rows, h, mi) in seg_results {
                cache_hits += h;
                cache_misses += mi;
                merged_rows.append(&mut seg_rows);
            }
            merged_rows.sort_by(|a, b| {
                for ob in &plan.order_by {
                    let ord = cmp_agg_value(&a[ob.col_idx], &b[ob.col_idx]);
                    if ord != std::cmp::Ordering::Equal {
                        return if ob.asc { ord } else { ord.reverse() };
                    }
                }
                std::cmp::Ordering::Equal
            });
            merged_rows
        } else {
            let mut out_rows: Vec<Vec<AggValue>> = Vec::with_capacity(fetch_limit.min(16_384));
            for entry in &manifest.segments {
                if out_rows.len() >= fetch_limit {
                    break;
                }
                if let Some(f) = &bound_filter {
                    if !entry.zone_map.may_match_filter(f) {
                        pruned_segments += 1;
                        continue;
                    }
                }

                entry.heat.fetch_add(1, Ordering::Relaxed);
                if entry.tier == ResidencyTier::Disk {
                    disk_segments += 1;
                }
                cpu_segments += 1;

                let seg = entry.load_host_segment()?;
                let mask = match &bound_filter {
                    Some(f) => {
                        let mut cpu = self.cpu.lock().unwrap();
                        let (m, h, mi) = cpu.eval_filter(&seg, f, strategy)?;
                        cache_hits += h;
                        cache_misses += mi;
                        Some(m)
                    }
                    None => None,
                };

                let seg_projs = bind_seg_projs(&prepared_projs, &seg)?;
                let mut push_row = |row_idx: usize| -> bool {
                    out_rows.push(seg_projs.iter().map(|p| eval_proj_val(p, row_idx)).collect());
                    out_rows.len() >= fetch_limit
                };

                match mask {
                    Some(bm) => {
                        'words: for (w_idx, &word) in bm.words().iter().enumerate() {
                            let mut w = word;
                            let base = w_idx << 6;
                            while w != 0 {
                                let tz = w.trailing_zeros() as usize;
                                if push_row(base + tz) {
                                    break 'words;
                                }
                                w &= w - 1;
                            }
                        }
                    }
                    None => {
                        for row_idx in 0..seg.num_rows {
                            if push_row(row_idx) {
                                break;
                            }
                        }
                    }
                }
            }
            out_rows
        };

        if offset > 0 {
            if offset >= rows.len() {
                rows.clear();
            } else {
                rows.drain(..offset);
            }
        }
        rows.truncate(effective_limit);

        Ok(SqlQueryResult {
            columns,
            rows,
            tier: plan.tier,
            manifest_version: manifest.version,
            total_segments,
            pruned_segments,
            gpu_segments: 0,
            cpu_segments,
            disk_segments,
            cache_hits,
            cache_misses,
            jit_compiled: 0,
            exec_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }

    fn execute_cpu_aggs_batch(
        &self,
        entries: &[Arc<SegmentEntry>],
        filter: Option<&Filter>,
        group_by: &[crate::expr::BoundGroupKey],
        aggs: &[AggPlanItem],
        strategy: Strategy,
    ) -> Result<SegmentAggOutput, String> {
        if entries.len() <= 1 {
            let mut cpu = self.cpu.lock().expect("cpu backend lock poisoned");
            let mut acc = empty_agg_output();
            for entry in entries {
                let seg = entry.load_host_segment()?;
                let res = CpuResidentSegment { segment: seg };
                let out = cpu.execute_aggs(&res, filter, group_by, aggs, strategy)?;
                merge_agg_outputs(&mut acc, out);
            }
            return Ok(acc);
        }

        // Sub-segment morsel-driven parallelism (128K-row / 2048-word morsels):
        // Phase 1 resolves each segment's filter mask (keeping AND conjunctions un-materialized
        // so morsels fuse them in registers with zero 125 KB intermediate bitmap writes).
        // Phase 2 fans out 128K-row morsels across all cores into reusable thread-local
        // accumulators, eliminating P/E-core tail stragglers on heterogeneous CPUs.
        const CPU_MORSEL_WORDS: usize = 2_048;

        let dedup = crate::backend::cpu::DedupAggPlan::from_aggs(aggs);
        let zms: Vec<&SegmentZoneMap> = entries.iter().map(|e| &e.zone_map).collect();
        let direct_spec = crate::backend::cpu::DirectGroupSpec::from_zone_maps(group_by, &zms);
        let num_group_cols = group_by.len();

        // Fast path: resolve all already-cached segment masks under ONE lock acquisition
        // (~5 µs total on warm queries, eliminating both 240× mutex contention and the
        // Phase-1 Rayon barrier). Only segments with cache misses fall back to parallel BSI.
        let mut prepared: Vec<Option<(Arc<Segment>, crate::backend::cpu::ResolvedMask, usize, u64, u64)>> =
            (0..entries.len()).map(|_| None).collect();
        let mut missed_indices: Vec<usize> = Vec::new();
        {
            let mut cpu = self.cpu.lock().expect("cpu backend lock poisoned");
            for (idx, entry) in entries.iter().enumerate() {
                let seg = entry.load_host_segment()?;
                if let Some((mask, bytes, hits)) =
                    cpu.try_resolve_filter_cached(&seg, Some(&entry.zone_map), filter, strategy)?
                {
                    prepared[idx] = Some((seg, mask, bytes, hits, 0));
                } else {
                    missed_indices.push(idx);
                }
            }
        }

        if !missed_indices.is_empty() {
            let resolved_misses: Vec<(
                usize,
                (Arc<Segment>, crate::backend::cpu::ResolvedMask, usize, u64, u64),
            )> = missed_indices
                .par_iter()
                .map(|&idx| -> Result<_, String> {
                    let entry = &entries[idx];
                    let seg = entry.load_host_segment()?;
                    let (mask, bytes, hits, misses) = CpuBackend::resolve_filter_morsel(
                        &self.cpu,
                        &seg,
                        Some(&entry.zone_map),
                        filter,
                        strategy,
                    )?;
                    Ok((idx, (seg, mask, bytes, hits, misses)))
                })
                .collect::<Result<Vec<_>, _>>()?;
            for (idx, item) in resolved_misses {
                prepared[idx] = Some(item);
            }
        }

        let prepared: Vec<(Arc<Segment>, crate::backend::cpu::ResolvedMask, usize, u64, u64)> =
            prepared
                .into_iter()
                .map(|o| o.expect("every segment entry was resolved"))
                .collect();

        let mut total_filter_bytes = 0usize;
        let mut total_hits = 0u64;
        let mut total_misses = 0u64;
        let mut morsels: Vec<(usize, usize, usize)> = Vec::new();
        for (seg_idx, (seg, _, bytes, hits, misses)) in prepared.iter().enumerate() {
            total_filter_bytes += *bytes;
            total_hits += *hits;
            total_misses += *misses;
            let num_words = crate::bitmap::Bitmap::word_count_for(seg.num_rows);
            let mut ws = 0usize;
            while ws < num_words {
                let we = (ws + CPU_MORSEL_WORDS).min(num_words);
                morsels.push((seg_idx, ws, we));
                ws = we;
            }
        }

        let mut merged = morsels
            .par_iter()
            .try_fold(
                || crate::backend::cpu::MorselAggAcc::new(num_group_cols, direct_spec, &dedup),
                |mut acc, &(seg_idx, ws, we)| -> Result<_, String> {
                    let (seg, mask, _, _, _) = &prepared[seg_idx];
                    CpuBackend::execute_morsel_range_into(
                        seg, mask, group_by, aggs, &dedup, ws, we, &mut acc,
                    )?;
                    Ok(acc)
                },
            )
            .try_reduce(
                || crate::backend::cpu::MorselAggAcc::new(num_group_cols, direct_spec, &dedup),
                |mut a, b| {
                    a.merge_from(b);
                    Ok(a)
                },
            )?;
        merged.bytes_accessed += total_filter_bytes;
        merged.cache_hits += total_hits;
        merged.cache_misses += total_misses;
        Ok(merged.into_output(&dedup))
    }

    fn execute_gpu_aggs_batch(
        &self,
        entries: &[Arc<SegmentEntry>],
        filter: Option<&Filter>,
        group_by: &[crate::expr::BoundGroupKey],
        aggs: &[AggPlanItem],
        strategy: Strategy,
    ) -> Result<SegmentAggOutput, String> {
        #[cfg(feature = "cuda")]
        {
            let Some(cuda_lock) = &self.cuda else {
                return self.execute_cpu_aggs_batch(entries, filter, group_by, aggs, strategy);
            };
            let mut acc = empty_agg_output();
            let mut fallback_entries = Vec::new();
            {
                let mut cuda = cuda_lock.lock().unwrap();
                let residents = self.cuda_residents.lock().unwrap();
                let mut resident_pairs = Vec::with_capacity(entries.len());
                let mut resident_entries = Vec::with_capacity(entries.len());
                for entry in entries {
                    if let Some(res) = residents.get(&entry.id) {
                        resident_pairs.push((res.as_ref(), &entry.zone_map));
                        resident_entries.push(Arc::clone(entry));
                    } else {
                        fallback_entries.push(Arc::clone(entry));
                    }
                }
                if !resident_pairs.is_empty() {
                    match cuda.execute_aggs_batch(
                        &resident_pairs,
                        filter,
                        group_by,
                        aggs,
                        strategy,
                    )? {
                        Some(out) => merge_agg_outputs(&mut acc, out),
                        None => fallback_entries.extend(resident_entries),
                    }
                }
            }
            if !fallback_entries.is_empty() {
                let cpu_out = self.execute_cpu_aggs_batch(
                    &fallback_entries,
                    filter,
                    group_by,
                    aggs,
                    strategy,
                )?;
                merge_agg_outputs(&mut acc, cpu_out);
            }
            Ok(acc)
        }
        #[cfg(not(feature = "cuda"))]
        {
            self.execute_cpu_aggs_batch(entries, filter, group_by, aggs, strategy)
        }
    }
}

#[cfg(feature = "cuda")]
fn count_param_and_leaves(filter: &crate::sql::ParamFilter) -> usize {
    match filter {
        crate::sql::ParamFilter::And(children) => {
            children.iter().map(count_param_and_leaves).sum()
        }
        _ => 1,
    }
}

#[cfg(feature = "cuda")]
fn expected_gpu_mask_count(filter: Option<&crate::sql::ParamFilter>) -> usize {
    match filter {
        None => 0,
        Some(f @ crate::sql::ParamFilter::And(_)) => {
            count_param_and_leaves(f).min(crate::backend::cuda::jit::MAX_FUSED_MASKS)
        }
        Some(_) => 1,
    }
}

fn empty_agg_output() -> SegmentAggOutput {
    SegmentAggOutput {
        groups: HashMap::new(),
        bytes_accessed: 0,
        cache_hits: 0,
        cache_misses: 0,
        jit_compiled: 0,
    }
}

fn merge_agg_outputs(dst: &mut SegmentAggOutput, src: SegmentAggOutput) {
    dst.bytes_accessed += src.bytes_accessed;
    dst.cache_hits += src.cache_hits;
    dst.cache_misses += src.cache_misses;
    dst.jit_compiled += src.jit_compiled;
    for (k, states) in src.groups {
        match dst.groups.get_mut(&k) {
            Some(existing) => {
                for (a, b) in existing.iter_mut().zip(states) {
                    a.merge(b);
                }
            }
            None => {
                dst.groups.insert(k, states);
            }
        }
    }
}

fn cmp_agg_value(a: &AggValue, b: &AggValue) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    match (a, b) {
        (AggValue::Int(x), AggValue::Int(y)) => x.cmp(y),
        (AggValue::Bool(x), AggValue::Bool(y)) => x.cmp(y),
        (AggValue::Str(x), AggValue::Str(y)) => x.cmp(y),
        (AggValue::Float(x), AggValue::Float(y)) => {
            x.partial_cmp(y).unwrap_or(Ordering::Equal)
        }
        (AggValue::Int(x), AggValue::Float(y)) => {
            (*x as f64).partial_cmp(y).unwrap_or(Ordering::Equal)
        }
        (AggValue::Float(x), AggValue::Int(y)) => {
            x.partial_cmp(&(*y as f64)).unwrap_or(Ordering::Equal)
        }
        (AggValue::Bool(x), AggValue::Int(y)) => (*x as i64).cmp(y),
        (AggValue::Int(x), AggValue::Bool(y)) => x.cmp(&(*y as i64)),
        (AggValue::Bool(x), AggValue::Float(y)) => {
            (*x as i64 as f64).partial_cmp(y).unwrap_or(Ordering::Equal)
        }
        (AggValue::Float(x), AggValue::Bool(y)) => {
            x.partial_cmp(&(*y as i64 as f64)).unwrap_or(Ordering::Equal)
        }
        (AggValue::Null, AggValue::Null) => Ordering::Equal,
        (AggValue::Null, _) => Ordering::Greater,
        (_, AggValue::Null) => Ordering::Less,
        (AggValue::Str(x), other) => x.cmp(&other.to_string()),
        (other, AggValue::Str(y)) => other.to_string().cmp(y),
    }
}

enum PreparedProj {
    Col { name: String, col_type: ColumnType },
    Expr(BoundExpr),
}

enum BoundSegProj<'a> {
    Col {
        col: &'a crate::segment::ColumnData,
        col_type: ColumnType,
    },
    Expr {
        bound: &'a BoundExpr,
        cols: Vec<&'a crate::segment::ColumnData>,
    },
}

fn bind_seg_projs<'a>(
    prepared_projs: &'a [PreparedProj],
    seg: &'a Segment,
) -> Result<Vec<BoundSegProj<'a>>, String> {
    prepared_projs
        .iter()
        .map(|p| match p {
            PreparedProj::Col { name, col_type } => {
                let col = seg
                    .column(name)
                    .ok_or_else(|| format!("column '{name}' not found in segment"))?;
                Ok(BoundSegProj::Col {
                    col,
                    col_type: *col_type,
                })
            }
            PreparedProj::Expr(bound) => {
                let cols = bound
                    .col_names
                    .iter()
                    .map(|name| {
                        seg.column(name)
                            .ok_or_else(|| format!("column '{name}' not found in segment"))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                Ok(BoundSegProj::Expr { bound, cols })
            }
        })
        .collect()
}

fn cmp_topk_keys(a: &[AggValue], b: &[AggValue], asc: &[bool]) -> std::cmp::Ordering {
    for ((ka, kb), &is_asc) in a.iter().zip(b.iter()).zip(asc.iter()) {
        let ord = cmp_agg_value(ka, kb);
        if ord != std::cmp::Ordering::Equal {
            return if is_asc { ord } else { ord.reverse() };
        }
    }
    std::cmp::Ordering::Equal
}

struct TopKRow {
    keys: Vec<AggValue>,
    asc: Vec<bool>,
    row: Vec<AggValue>,
}

impl PartialEq for TopKRow {
    fn eq(&self, other: &Self) -> bool {
        cmp_topk_keys(&self.keys, &other.keys, &self.asc) == std::cmp::Ordering::Equal
    }
}

impl Eq for TopKRow {}

impl PartialOrd for TopKRow {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TopKRow {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Max-heap keeps the WORST (largest in sort order) item at the top so we can pop it.
        cmp_topk_keys(&self.keys, &other.keys, &self.asc)
    }
}

#[derive(Default)]
struct QueryStringInterner {
    to_id: HashMap<String, i64>,
    strings: Vec<String>,
}

impl QueryStringInterner {
    fn intern(&mut self, s: &str) -> i64 {
        if let Some(&id) = self.to_id.get(s) {
            return id;
        }
        let id = self.strings.len() as i64;
        self.strings.push(s.to_string());
        self.to_id.insert(s.to_string(), id);
        id
    }

    fn resolve(&self, id: i64) -> &str {
        self.strings
            .get(id as usize)
            .map(String::as_str)
            .unwrap_or("")
    }
}

fn remap_segment_dict_strings(
    mut out: SegmentAggOutput,
    seg: &Segment,
    group_by: &[crate::expr::BoundGroupKey],
    group_str_types: &[Option<ColumnType>],
    aggs: &[AggPlanItem],
    agg_str_types: &[Option<ColumnType>],
    interner: &mut QueryStringInterner,
) -> SegmentAggOutput {
    let group_dicts: Vec<Option<&crate::segment::StringDict>> = group_by
        .iter()
        .zip(group_str_types.iter())
        .map(|(g, ct)| {
            if !matches!(ct, Some(ColumnType::Varchar(_))) {
                return None;
            }
            let col_name = g.as_simple_column()?;
            match seg.column(col_name)? {
                crate::segment::ColumnData::DictString { dict, .. } => Some(dict.as_ref()),
                _ => None,
            }
        })
        .collect();

    let agg_dicts: Vec<Option<&crate::segment::StringDict>> = aggs
        .iter()
        .zip(agg_str_types.iter())
        .map(|(a, ct)| {
            if !matches!(ct, Some(ColumnType::Varchar(_))) {
                return None;
            }
            let col_name = a.expr.as_ref()?.as_simple_column()?;
            match seg.column(col_name)? {
                crate::segment::ColumnData::DictString { dict, .. } => Some(dict.as_ref()),
                _ => None,
            }
        })
        .collect();

    let old_groups = std::mem::take(&mut out.groups);
    let mut new_groups = HashMap::with_capacity(old_groups.len());
    for (mut gkey, mut states) in old_groups {
        for (i, d_opt) in group_dicts.iter().enumerate() {
            if let Some(dict) = d_opt {
                let s = dict.get(gkey[i] as u32).unwrap_or("");
                gkey[i] = interner.intern(s);
            }
        }
        for (i, d_opt) in agg_dicts.iter().enumerate() {
            if let Some(dict) = d_opt {
                states[i] = match states[i] {
                    PartialAggState::Min(Some(code)) => {
                        PartialAggState::MinStr(dict.get(code as u32).map(ToOwned::to_owned))
                    }
                    PartialAggState::Min(None) => PartialAggState::MinStr(None),
                    PartialAggState::Max(Some(code)) => {
                        PartialAggState::MaxStr(dict.get(code as u32).map(ToOwned::to_owned))
                    }
                    PartialAggState::Max(None) => PartialAggState::MaxStr(None),
                    ref other => other.clone(),
                };
            }
        }
        new_groups.insert(gkey, states);
    }
    out.groups = new_groups;
    out
}

fn collect_filter_columns(filter: &Filter, out: &mut Vec<String>) {
    match filter {
        Filter::Pred(p) => {
            let name = p.column();
            if !out.iter().any(|c| c == name) {
                out.push(name.to_string());
            }
        }
        Filter::And(cs) | Filter::Or(cs) => {
            for c in cs {
                collect_filter_columns(c, out);
            }
        }
        Filter::Not(inner) => collect_filter_columns(inner, out),
    }
}

fn collect_query_columns(
    filter: Option<&Filter>,
    group_by: &[crate::expr::BoundGroupKey],
    aggs: &[AggPlanItem],
) -> Vec<String> {
    let mut cols = Vec::new();
    if let Some(f) = filter {
        collect_filter_columns(f, &mut cols);
    }
    for g in group_by {
        for c in &g.col_names {
            if !cols.contains(c) {
                cols.push(c.clone());
            }
        }
    }
    for a in aggs {
        if let Some(e) = &a.expr {
            e.referenced_columns(&mut cols);
        }
    }
    cols
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::query::{col, Filter};
    use crate::storage::{ColumnSpec, ScalarValue};

    fn customers_schema() -> TableSchema {
        TableSchema::new(
            "id",
            vec![
                ColumnSpec::u32("id", true),
                ColumnSpec::u8("age", true, false),
                ColumnSpec::u32("income", true),
                ColumnSpec::bool("married"),
            ],
        )
        .unwrap()
    }

    fn cust_row(id: u32, age: u8, income: u32, married: bool) -> Row {
        Row::new(vec![
            ScalarValue::U32(id),
            ScalarValue::U8(age),
            ScalarValue::U32(income),
            ScalarValue::Bool(married),
        ])
    }

    #[test]
    fn staged_mutations_are_invisible_until_manual_optimize_and_preserve_untouched_segments() {
        let schema = customers_schema();
        let config = EngineConfig {
            target_segment_rows: 100,
            enable_cuda: false,
            top_k_prewarm: 8,
            ..Default::default()
        };
        let db = ImmutableDb::new(schema, config).unwrap();

        // Batch 1: 200 rows -> 2 segments: seg1 (ids 0..100, age 20..29), seg2 (ids 100..200, age 50..59)
        for i in 0..100u32 {
            db.insert(cust_row(i, 20 + (i % 10) as u8, 50_000, i % 2 == 0))
                .unwrap();
        }
        for i in 100..200u32 {
            db.insert(cust_row(i, 50 + (i % 10) as u8, 100_000, i % 2 == 0))
                .unwrap();
        }

        // Before OPTIMIZE: live manifest is empty (ADR-0009 Option A).
        let q_old = Query::new(
            "old_married_sum",
            Filter::and(vec![col("age").gte(50), col("married").is_true()]),
            Aggregation::Sum("income".into()),
        );
        let r0 = db.query(&q_old, Strategy::BsiWithCache).unwrap();
        assert_eq!(r0.value, 0);
        assert_eq!(r0.total_segments, 0);

        // First OPTIMIZE publishes 2 segments.
        let opt1 = db.optimize().unwrap();
        assert_eq!(opt1.mutations_applied, 200);
        assert_eq!(opt1.created_segments, 2);
        assert_eq!(db.pending_mutations(), 0);

        // Query age >= 50 AND married = true -> zone map should prune segment 1 (age 20..29)!
        let r1 = db.query(&q_old, Strategy::BsiWithCache).unwrap();
        assert_eq!(r1.total_segments, 2);
        assert_eq!(r1.pruned_segments, 1);
        assert_eq!(r1.value, 50 * 100_000);
        // Second query hits warm BitmapCache on segment 2
        let r1_warm = db.query(&q_old, Strategy::BsiWithCache).unwrap();
        assert!(r1_warm.cache_hits >= 2);

        // Stage UPDATE on id=100 (in seg2: change income 100_000 -> 200_000)
        // and DELETE on id=102 (in seg2: removes one married row with income 100_000)
        // and INSERT id=200 (married, age 55, income 300_000).
        db.update(cust_row(100, 50, 200_000, true)).unwrap();
        db.delete(102);
        db.insert(cust_row(200, 55, 300_000, true)).unwrap();
        assert_eq!(db.pending_mutations(), 3);

        // Live queries BEFORE OPTIMIZE still see exact previous snapshot!
        let r_before_opt2 = db.query(&q_old, Strategy::BsiWithCache).unwrap();
        assert_eq!(r_before_opt2.value, 50 * 100_000);

        // Second OPTIMIZE: seg1 (ids 0..99) is UNTOUCHED, seg2 (ids 100..199) is rebuilt,
        // and hot predicates from seg2 are pre-warmed on replacement segment(s) before swap!
        let opt2 = db.optimize().unwrap();
        assert_eq!(opt2.mutations_applied, 3);
        assert_eq!(opt2.untouched_segments, 1);
        assert_eq!(opt2.retired_segments, 1);
        assert!(opt2.prewarmed_predicates >= 1);

        // Expected sum: 50*100_000 + 100_000 (update id=100) - 100_000 (delete id=102) + 300_000 (insert id=200)
        let r_after_opt2 = db.query(&q_old, Strategy::BsiWithCache).unwrap();
        assert_eq!(r_after_opt2.value, 50 * 100_000 + 300_000);
        // Because of pre-warming, the very first post-OPTIMIZE query already gets cache hits!
        assert!(r_after_opt2.cache_hits >= 1);
    }

    #[test]
    fn cold_disk_spill_preserves_zonemap_pruning_and_exact_results() {
        let schema = customers_schema();
        let tmp_dir = std::env::temp_dir().join("immutabledb_phase2_cold_test");
        let _ = std::fs::remove_dir_all(&tmp_dir);

        let config = EngineConfig {
            target_segment_rows: 50,
            enable_cuda: false,
            cold_dir: Some(tmp_dir.clone()),
            ..Default::default()
        };
        let db = ImmutableDb::new(schema, config).unwrap();
        for i in 0..50u32 {
            db.insert(cust_row(i, 20, 100, true)).unwrap();
        }
        for i in 50..100u32 {
            db.insert(cust_row(i, 60, 200, true)).unwrap();
        }
        db.optimize().unwrap();

        let seg1_id = db.manifest().segments[0].id;
        db.spill_segment_to_disk(seg1_id).unwrap();

        // Query hitting only segment 2 (age >= 50) prunes the cold disk segment without disk I/O.
        let q_hot = Query::new("hot", col("age").gte(50), Aggregation::Sum("income".into()));
        let r_hot = db.query(&q_hot, Strategy::BsiWithCache).unwrap();
        assert_eq!(r_hot.pruned_segments, 1);
        assert_eq!(r_hot.disk_segments, 0);
        assert_eq!(r_hot.value, 50 * 200);

        // Query hitting both segments reads the spilled cold segment seamlessly.
        let q_all = Query::new("all", col("age").gte(10), Aggregation::Sum("income".into()));
        let r_all = db.query(&q_all, Strategy::BsiWithCache).unwrap();
        assert_eq!(r_all.disk_segments, 1);
        assert_eq!(r_all.value, 50 * 100 + 50 * 200);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn phase3_sql_tier1_tier2_prepare_execute_and_dml() {
        let schema = customers_schema();
        let config = EngineConfig {
            target_segment_rows: 100,
            enable_cuda: false,
            ..Default::default()
        };
        let db = ImmutableDb::new(schema, config).unwrap();

        // Insert via SQL, then OPTIMIZE
        db.execute_sql(
            "INSERT INTO customers VALUES \
             (1, 20, 100, true), \
             (2, 30, 200, true), \
             (3, 30, 400, false), \
             (4, 50, 500, true)",
            Strategy::BsiWithCache,
        )
        .unwrap();
        db.execute_sql("OPTIMIZE customers", Strategy::BsiWithCache)
            .unwrap();

        // Tier 1: COUNT, SUM, MIN, MAX, AVG
        let SqlResponse::Query(r1) = db
            .execute_sql(
                "SELECT COUNT(*), SUM(income), MIN(age), MAX(age), AVG(income) \
                 FROM customers WHERE married = true",
                Strategy::BsiWithCache,
            )
            .unwrap()
        else {
            panic!("expected query response");
        };
        assert_eq!(r1.tier, ExecutionTier::Tier1PreCompiled);
        assert_eq!(r1.rows.len(), 1);
        assert_eq!(r1.rows[0][0], AggValue::Int(3));
        assert_eq!(r1.rows[0][1], AggValue::Int(800));
        assert_eq!(r1.rows[0][2], AggValue::Int(20));
        assert_eq!(r1.rows[0][3], AggValue::Int(50));

        // Tier 1 GROUP BY + ORDER BY + LIMIT
        let SqlResponse::Query(rg) = db
            .execute_sql(
                "SELECT age, COUNT(*) AS cnt, SUM(income) AS total \
                 FROM customers GROUP BY age ORDER BY total DESC LIMIT 2",
                Strategy::BsiWithCache,
            )
            .unwrap()
        else {
            panic!("expected query response");
        };
        assert_eq!(rg.rows.len(), 2);
        // age=30 has total=600, age=50 has total=500
        assert_eq!(rg.rows[0][0], AggValue::Int(30));
        assert_eq!(rg.rows[0][1], AggValue::Int(2));
        assert_eq!(rg.rows[0][2], AggValue::Int(600));
        assert_eq!(rg.rows[1][0], AggValue::Int(50));
        assert_eq!(rg.rows[1][2], AggValue::Int(500));

        // Tier 2 + PREPARE / EXECUTE with $1, $2
        db.execute_sql(
            "PREPARE weighted AS SELECT SUM(income * ($1 - age)) AS score FROM customers WHERE age >= $2",
            Strategy::BsiWithCache,
        )
        .unwrap();
        let SqlResponse::Query(rt2) = db
            .execute_sql("EXECUTE weighted(100, 30)", Strategy::BsiWithCache)
            .unwrap()
        else {
            panic!("expected query response");
        };
        assert_eq!(rt2.tier, ExecutionTier::Tier2Jit);
        // age>=30: (200*70) + (400*70) + (500*50) = 14000 + 28000 + 25000 = 67000
        assert_eq!(rt2.rows[0][0], AggValue::Int(67_000));

        // SQL UPDATE + DELETE -> invisible before OPTIMIZE, visible after OPTIMIZE
        db.execute_sql(
            "UPDATE customers SET income = 1000 WHERE id = 4",
            Strategy::BsiWithCache,
        )
        .unwrap();
        db.execute_sql("DELETE FROM customers WHERE id = 1", Strategy::BsiWithCache)
            .unwrap();

        let SqlResponse::Query(r_pre) = db
            .execute_sql("SELECT SUM(income) FROM customers", Strategy::BsiWithCache)
            .unwrap()
        else {
            panic!("expected query");
        };
        assert_eq!(r_pre.rows[0][0], AggValue::Int(1200));

        db.execute_sql("OPTIMIZE", Strategy::BsiWithCache).unwrap();

        let SqlResponse::Query(r_post) = db
            .execute_sql("SELECT SUM(income) FROM customers", Strategy::BsiWithCache)
            .unwrap()
        else {
            panic!("expected query");
        };
        // Surviving: id=2 (200), id=3 (400), id=4 (1000) -> 1600
        assert_eq!(r_post.rows[0][0], AggValue::Int(1600));
    }

    #[test]
    fn test_sql_row_projections() {
        let mut cfg = EngineConfig::default();
        cfg.target_segment_rows = 2; // multiple segments to test early-stop & cross-segment ORDER BY
        let db = ImmutableDb::new(customers_schema(), cfg).unwrap();

        db.execute_sql(
            "INSERT INTO customers VALUES \
             (1, 20, 100, true), \
             (2, 30, 200, false), \
             (3, 40, 400, true), \
             (4, 50, 500, true)",
            Strategy::BsiWithCache,
        )
        .unwrap();
        db.execute_sql("OPTIMIZE customers", Strategy::BsiWithCache)
            .unwrap();

        // Basic column projection + LIMIT (early stops before scanning all segments)
        let SqlResponse::Query(r1) = db
            .execute_sql("SELECT id FROM customers LIMIT 2", Strategy::BsiWithCache)
            .unwrap()
        else {
            panic!("expected query response");
        };
        assert_eq!(r1.columns, vec!["id"]);
        assert_eq!(r1.rows.len(), 2);
        assert_eq!(r1.cpu_segments, 1);

        // SELECT * with WHERE (no LIMIT required for selective/small queries) + Bool display
        let SqlResponse::Query(r2) = db
            .execute_sql(
                "SELECT * FROM customers WHERE id = 2",
                Strategy::BsiWithCache,
            )
            .unwrap()
        else {
            panic!("expected query response");
        };
        assert_eq!(r2.columns, vec!["id", "age", "income", "married"]);
        assert_eq!(r2.rows.len(), 1);
        assert_eq!(
            r2.rows[0],
            vec![
                AggValue::Int(2),
                AggValue::Int(30),
                AggValue::Int(200),
                AggValue::Bool(false),
            ]
        );

        // Expressions + alias + WHERE + ORDER BY DESC + LIMIT across segments
        let SqlResponse::Query(r3) = db
            .execute_sql(
                "SELECT id, income * 2 AS doubled, married \
                 FROM customers \
                 WHERE married = true \
                 ORDER BY doubled DESC \
                 LIMIT 2",
                Strategy::BsiWithCache,
            )
            .unwrap()
        else {
            panic!("expected query response");
        };
        assert_eq!(r3.columns, vec!["id", "doubled", "married"]);
        assert_eq!(r3.rows.len(), 2);
        assert_eq!(
            r3.rows[0],
            vec![AggValue::Int(4), AggValue::Int(1000), AggValue::Bool(true)]
        );
        assert_eq!(
            r3.rows[1],
            vec![AggValue::Int(3), AggValue::Int(800), AggValue::Bool(true)]
        );

        // PREPARE / EXECUTE with row projection and $1
        db.execute_sql(
            "PREPARE lookup AS SELECT id, income FROM customers WHERE id = $1",
            Strategy::BsiWithCache,
        )
        .unwrap();
        let SqlResponse::Query(r4) = db
            .execute_sql("EXECUTE lookup(3)", Strategy::BsiWithCache)
            .unwrap()
        else {
            panic!("expected query response");
        };
        assert_eq!(r4.rows, vec![vec![AggValue::Int(3), AggValue::Int(400)]]);

        // Mixing bare column with aggregate without GROUP BY still errors
        let err = db
            .execute_sql(
                "SELECT id, COUNT(*) FROM customers",
                Strategy::BsiWithCache,
            )
            .unwrap_err();
        assert!(err.contains("must appear in GROUP BY or an aggregate function"));
    }

    #[test]
    fn test_sql_row_projection_default_limit_1000() {
        let mut cfg = EngineConfig::default();
        cfg.target_segment_rows = 600;
        let db = ImmutableDb::new(customers_schema(), cfg).unwrap();

        for i in 1..=1_500u32 {
            db.insert(Row::new(vec![
                ScalarValue::U32(i),
                ScalarValue::U8((i % 80) as u8),
                ScalarValue::U32(i * 10),
                ScalarValue::Bool(i % 2 == 0),
            ]))
            .unwrap();
        }
        db.optimize().unwrap();

        // Omitting LIMIT defaults to 1,000 rows
        let SqlResponse::Query(r_default) = db
            .execute_sql("SELECT id FROM customers", Strategy::BsiWithCache)
            .unwrap()
        else {
            panic!("expected query response");
        };
        assert_eq!(r_default.rows.len(), 1_000);

        // Explicit LIMIT overrides the default 1,000
        let SqlResponse::Query(r_explicit) = db
            .execute_sql(
                "SELECT id FROM customers LIMIT 1200",
                Strategy::BsiWithCache,
            )
            .unwrap()
        else {
            panic!("expected query response");
        };
        assert_eq!(r_explicit.rows.len(), 1_200);
    }

    #[test]
    fn per_column_vram_residency_uploads_on_demand_and_evicts_coldest_columns() {
        let schema = TableSchema::new(
            "id",
            vec![
                ColumnSpec::u32("id", false),
                ColumnSpec::u32("col_a", false),
                ColumnSpec::u32("col_b", false),
                ColumnSpec::u32("col_c", false),
            ],
        )
        .unwrap();

        // 1024 rows * 4 bytes/col = 4096 bytes per column (16384 bytes for full segment).
        // Set VRAM budget to 9000 bytes: fits 2 columns (8192 B), CANNOT fit 3 columns (12288 B).
        let config = EngineConfig {
            target_segment_rows: 1_024,
            vram_budget_bytes: 9_000,
            enable_cuda: false,
            lazy_column_vram: true,
            simulate_vram_in_tests: true,
            ..Default::default()
        };
        let budget = Arc::new(VramBudget::new(config.vram_budget_bytes));
        let db = ImmutableDb::new_with_budget(schema, config, Arc::clone(&budget)).unwrap();
        for i in 0..1_024u32 {
            db.insert(Row::new(vec![
                ScalarValue::U32(i),
                ScalarValue::U32(i % 10),
                ScalarValue::U32(i * 2),
                ScalarValue::U32(i * 3),
            ]))
            .unwrap();
        }
        db.optimize().unwrap();

        let seg_id = db.manifest().segments[0].id;
        // With lazy_column_vram, OPTIMIZE uploads 0 columns upfront.
        assert_eq!(db.vram_used_bytes(), 0);
        assert!(db.vram_resident_columns(seg_id).is_empty());

        // Query touching only col_a and col_b -> uploads ONLY those 2 columns (8192 B).
        db.execute_sql(
            "SELECT SUM(col_b) FROM t WHERE col_a >= 5",
            Strategy::BsiWithCache,
        )
        .unwrap();
        assert_eq!(
            db.vram_resident_columns(seg_id),
            vec!["col_a".to_string(), "col_b".to_string()]
        );
        assert_eq!(db.vram_used_bytes(), 8_192);

        // Heat col_a so col_b becomes the colder column.
        db.execute_sql(
            "SELECT COUNT(*) FROM t WHERE col_a >= 5",
            Strategy::BsiWithCache,
        )
        .unwrap();

        // Query touching col_a and col_c -> must evict col_b (colder) and upload col_c!
        db.execute_sql(
            "SELECT SUM(col_c) FROM t WHERE col_a >= 5",
            Strategy::BsiWithCache,
        )
        .unwrap();
        assert_eq!(
            db.vram_resident_columns(seg_id),
            vec!["col_a".to_string(), "col_c".to_string()]
        );
        assert_eq!(db.vram_used_bytes(), 8_192);

        // Dropping the table releases all per-column VRAM budget.
        drop(db);
        assert_eq!(budget.used(), 0);
    }
}

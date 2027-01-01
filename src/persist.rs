use crate::engine::VramPriority;
use crate::segment::Segment;
use crate::storage::{ColumnarBatch, StagedMutation, TableSchema};
use pwal::wal::WalLocalFile;
use pwal::{Lsn, WalCommon, WalPartitionId, WalPurgeTarget, WalReader, WalWriter};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Default `pwal` segment rotation threshold (16 MB).
pub const DEFAULT_WAL_SEGMENT_BYTES: u64 = 16 * 1024 * 1024;
/// Default chunk size when writing a bulk `COPY` batch into `pwal`.
pub const DEFAULT_WAL_BULK_CHUNK_ROWS: usize = 100_000;

/// Record stored in `pwal` for durable pre-`OPTIMIZE` staging (ADR-0011).
#[derive(Debug, Clone, Serialize, Deserialize, bincode::Encode, bincode::Decode)]
pub enum WalEntry {
    Mutation(StagedMutation),
    BulkChunk(ColumnarBatch),
}

/// Synchronous facade over `pwal::WalLocalFile` backed by an embedded Tokio runtime.
pub struct StagingWal {
    rt: tokio::runtime::Runtime,
    wal: WalLocalFile,
}

impl StagingWal {
    pub fn open(wal_dir: PathBuf, max_segment_bytes: u64) -> Result<Self, String> {
        fs::create_dir_all(&wal_dir)
            .map_err(|e| format!("failed to create WAL dir {:?}: {e}", wal_dir))?;
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .map_err(|e| format!("failed to create tokio runtime for pwal: {e}"))?;
        let wal = rt
            .block_on(WalLocalFile::new(wal_dir, false, max_segment_bytes))
            .map_err(|e| format!("failed to open pwal: {e}"))?;
        Ok(Self { rt, wal })
    }

    pub fn append_and_sync(
        &self,
        partition: WalPartitionId,
        entry: WalEntry,
    ) -> Result<Lsn, String> {
        self.rt.block_on(async {
            let (lsn, _) = self
                .wal
                .append(partition, entry)
                .await
                .map_err(|e| format!("pwal append failed: {e}"))?;
            self.wal
                .io_sync()
                .await
                .map_err(|e| format!("pwal io_sync failed: {e}"))?;
            Ok(lsn)
        })
    }

    pub fn append_bulk_chunks(
        &self,
        partition: WalPartitionId,
        batch: &ColumnarBatch,
        pk_idx: usize,
        chunk_rows: usize,
    ) -> Result<Option<Lsn>, String> {
        if batch.num_rows == 0 {
            return Ok(None);
        }
        let step = chunk_rows.max(1);
        self.rt.block_on(async {
            let mut last_lsn = None;
            let mut start = 0;
            while start < batch.num_rows {
                let end = (start + step).min(batch.num_rows);
                let cols: Vec<_> = batch.columns.iter().map(|c| c.slice(start, end)).collect();
                let mut min_pk = u64::MAX;
                let mut max_pk = 0u64;
                for r in 0..(end - start) {
                    if let Some(pk) = cols[pk_idx].get_scalar(r).as_u64() {
                        min_pk = min_pk.min(pk);
                        max_pk = max_pk.max(pk);
                    }
                }
                let sub = ColumnarBatch {
                    num_rows: end - start,
                    columns: cols,
                    min_pk,
                    max_pk,
                };
                let (lsn, _) = self
                    .wal
                    .append(partition, WalEntry::BulkChunk(sub))
                    .await
                    .map_err(|e| format!("pwal bulk append failed: {e}"))?;
                last_lsn = Some(lsn);
                start = end;
            }
            self.wal
                .io_sync()
                .await
                .map_err(|e| format!("pwal io_sync failed: {e}"))?;
            Ok(last_lsn)
        })
    }

    /// Stream all WAL entries for `partition` strictly after `checkpoint_lsn`
    /// (or from LSN 0 inclusive if `checkpoint_lsn` is `None`).
    pub fn replay_after(
        &self,
        partition: WalPartitionId,
        checkpoint_lsn: Option<Lsn>,
    ) -> Result<(Vec<WalEntry>, Option<Lsn>), String> {
        let (from_lsn, is_exclusive) = match checkpoint_lsn {
            Some(lsn) => (lsn, true),
            None => (0, false),
        };
        self.rt.block_on(async {
            let iter = WalReader::<WalEntry>::stream_from_lsn(
                &self.wal,
                from_lsn,
                partition,
                is_exclusive,
            )
            .await;
            let mut entries = Vec::new();
            let mut max_lsn = checkpoint_lsn;
            for item in iter {
                let (framed, _pos) =
                    item.map_err(|e| format!("pwal replay error on partition {partition}: {e}"))?;
                max_lsn = Some(max_lsn.map_or(framed.lsn, |cur| cur.max(framed.lsn)));
                entries.push(framed.record);
            }
            Ok((entries, max_lsn))
        })
    }

    pub fn purge_before(
        &self,
        partition: WalPartitionId,
        checkpoint_lsn: Lsn,
    ) -> Result<u32, String> {
        self.rt.block_on(async {
            self.wal
                .purge_segments(partition, WalPurgeTarget::BeforeLsn(checkpoint_lsn))
                .await
                .map_err(|e| format!("pwal purge_segments failed: {e}"))
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersistedTableMeta {
    pub name: String,
    pub partition_id: u16,
    #[serde(default)]
    pub vram_priority: VramPriority,
    pub schema: TableSchema,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersistedCatalog {
    pub next_partition_id: u16,
    pub tables: Vec<PersistedTableMeta>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersistedManifest {
    pub version: u64,
    pub next_segment_id: u64,
    pub checkpoint_lsn: Option<u64>,
    pub segment_ids: Vec<u64>,
}

/// Per-table durable storage handle (`tables/<name>/manifest.json` + `segments/*.seg` + `pwal`).
pub struct TablePersistence {
    pub table_dir: PathBuf,
    pub segments_dir: PathBuf,
    pub manifest_path: PathBuf,
    pub partition_id: WalPartitionId,
    pub wal: Arc<StagingWal>,
}

impl TablePersistence {
    pub fn new(
        data_dir: &Path,
        table_name: &str,
        partition_id: WalPartitionId,
        wal: Arc<StagingWal>,
    ) -> Result<Self, String> {
        let table_dir = data_dir.join("tables").join(table_name.to_ascii_lowercase());
        let segments_dir = table_dir.join("segments");
        fs::create_dir_all(&segments_dir)
            .map_err(|e| format!("failed to create table dir {:?}: {e}", segments_dir))?;
        let manifest_path = table_dir.join("manifest.json");
        Ok(Self {
            table_dir,
            segments_dir,
            manifest_path,
            partition_id,
            wal,
        })
    }

    pub fn segment_path(&self, id: u64) -> PathBuf {
        self.segments_dir.join(format!("seg_{id:08}.seg"))
    }

    pub fn save_segment(&self, seg: &Segment) -> Result<PathBuf, String> {
        let path = self.segment_path(seg.id);
        seg.save(&path)
            .map_err(|e| format!("failed to save segment {} to {:?}: {e}", seg.id, path))?;
        Ok(path)
    }

    pub fn load_segment(&self, id: u64) -> Result<Segment, String> {
        let path = self.segment_path(id);
        Segment::load(&path)
            .map_err(|e| format!("failed to load segment {} from {:?}: {e}", id, path))
    }

    pub fn remove_segment(&self, id: u64) {
        let _ = fs::remove_file(self.segment_path(id));
    }

    pub fn write_manifest_atomic(&self, manifest: &PersistedManifest) -> Result<(), String> {
        write_json_atomic(&self.manifest_path, manifest)
    }

    pub fn read_manifest(&self) -> Result<Option<PersistedManifest>, String> {
        if !self.manifest_path.exists() {
            return Ok(None);
        }
        let data = fs::read(&self.manifest_path)
            .map_err(|e| format!("failed to read {:?}: {e}", self.manifest_path))?;
        let m: PersistedManifest = serde_json::from_slice(&data)
            .map_err(|e| format!("invalid manifest JSON in {:?}: {e}", self.manifest_path))?;
        Ok(Some(m))
    }

    /// Remove any half-written or unreferenced `.seg` files left behind by a crash.
    pub fn cleanup_orphan_segments(&self, active_ids: &[u64]) {
        let active: HashSet<String> = active_ids
            .iter()
            .map(|id| format!("seg_{id:08}.seg"))
            .collect();
        if let Ok(entries) = fs::read_dir(&self.segments_dir) {
            for entry in entries.flatten() {
                if let Some(name) = entry.file_name().to_str() {
                    if name.ends_with(".seg") && !active.contains(name) {
                        let _ = fs::remove_file(entry.path());
                    }
                }
            }
        }
    }
}

/// Atomically persist JSON to disk (`write .tmp` -> `sync_all` -> `rename`).
pub fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create dir {:?}: {e}", parent))?;
    }
    let tmp = path.with_extension("json.tmp");
    let bytes = serde_json::to_vec_pretty(value)
        .map_err(|e| format!("JSON serialize failed for {:?}: {e}", path))?;
    {
        let mut f = File::create(&tmp)
            .map_err(|e| format!("failed to create temp file {:?}: {e}", tmp))?;
        f.write_all(&bytes)
            .map_err(|e| format!("failed to write temp file {:?}: {e}", tmp))?;
        f.sync_all()
            .map_err(|e| format!("failed to fsync temp file {:?}: {e}", tmp))?;
    }
    fs::rename(&tmp, path)
        .map_err(|e| format!("atomic rename {:?} -> {:?} failed: {e}", tmp, path))?;
    Ok(())
}

pub fn read_json_optional<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<Option<T>, String> {
    if !path.exists() {
        return Ok(None);
    }
    let bytes = fs::read(path).map_err(|e| format!("failed to read {:?}: {e}", path))?;
    let val = serde_json::from_slice(&bytes)
        .map_err(|e| format!("invalid JSON in {:?}: {e}", path))?;
    Ok(Some(val))
}

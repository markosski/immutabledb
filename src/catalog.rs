use crate::backend::Strategy;
use crate::engine::{EngineConfig, ImmutableDb, OptimizeReport, SqlResponse, VramBudget, VramPriority};
use crate::parquet_io::{ParquetBatchStream, ParquetFileSchema, describe_parquet};
use crate::persist::{
    read_json_optional, write_json_atomic, PersistedCatalog, PersistedTableMeta, StagingWal,
    TablePersistence, DEFAULT_WAL_SEGMENT_BYTES,
};
use crate::sql::{
    parse_catalog_sql, CatalogStatement, CopyFormat, CopyFromSpec, ExecutionTier, PreparedQuery,
    SqlQueryResult,
};
use crate::storage::{ColumnBuffer, ColumnType, ColumnarBatch, TableSchema};
use pwal::WalPartitionId;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Debug, Clone)]
pub enum CatalogResponse {
    CreatedTable {
        name: String,
        columns: usize,
        primary_key: String,
    },
    DroppedTable {
        name: String,
    },
    Tables(Vec<TableSummary>),
    Schema {
        table: String,
        schema: TableSchema,
    },
    ParquetSchema(ParquetFileSchema),
    CopiedCsv {
        table: String,
        path: String,
        rows_staged: usize,
        pending_total: usize,
        load_ms: f64,
    },
    CopiedParquet {
        table: String,
        path: String,
        rows_loaded: usize,
        segments_created: usize,
        manifest_version: u64,
        load_ms: f64,
    },
    Query(SqlQueryResult),
    Staged {
        table: String,
        kind: &'static str,
        count: usize,
        pending_total: usize,
    },
    Optimized {
        table: String,
        report: OptimizeReport,
    },
    Prepared {
        name: String,
        table: String,
        tier: ExecutionTier,
        kernels_compiled: usize,
        compile_ms: f64,
    },
    SetVramPriority {
        table: String,
        priority: VramPriority,
        rebalance: VramRebalanceReport,
    },
    VramStatus(VramStatus),
    RebalancedVram(VramRebalanceReport),
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VramRebalanceReport {
    pub demoted_segments: usize,
    pub demoted_bytes: usize,
    pub promoted_segments: usize,
    pub promoted_bytes: usize,
}

#[derive(Debug, Clone)]
pub struct VramStatus {
    pub budget_bytes: usize,
    pub used_bytes: usize,
    pub available_bytes: usize,
    pub tables: Vec<TableSummary>,
}

#[derive(Debug, Clone)]
pub struct TableSummary {
    pub name: String,
    pub rows: usize,
    pub segments: usize,
    pub vram_segments: usize,
    pub vram_bytes: usize,
    pub vram_priority: VramPriority,
    pub pending_mutations: usize,
    pub manifest_version: u64,
}

/// Multi-table SQL catalog owning named `ImmutableDb` instances with zero
/// hardcoded schemas or datasets. Supports both pure in-memory mode (`Catalog::new`)
/// and durable `--data-dir` mode (`Catalog::open`, ADR-0011), with a shared
/// catalog-wide VRAM budget and table priority manager.
pub struct Catalog {
    default_config: EngineConfig,
    vram_budget: Arc<VramBudget>,
    data_dir: Option<PathBuf>,
    wal: Option<Arc<StagingWal>>,
    next_partition_id: u16,
    partition_ids: BTreeMap<String, u16>,
    tables: BTreeMap<String, ImmutableDb>,
    prepared: Mutex<BTreeMap<String, (String, PreparedQuery)>>,
}

impl Catalog {
    pub fn new(default_config: EngineConfig) -> Self {
        let vram_budget = Arc::new(VramBudget::new(default_config.vram_budget_bytes));
        Self {
            default_config,
            vram_budget,
            data_dir: None,
            wal: None,
            next_partition_id: 1,
            partition_ids: BTreeMap::new(),
            tables: BTreeMap::new(),
            prepared: Mutex::new(BTreeMap::new()),
        }
    }

    /// Open (or initialize) a durable `Catalog` in `data_dir` (ADR-0011):
    /// reloads `catalog.json`, compiled `.seg` files (ordered `Hot` -> `Normal` -> `Cold`),
    /// and replays un-optimized `pwal` records.
    pub fn open(data_dir: PathBuf, default_config: EngineConfig) -> Result<Self, String> {
        fs::create_dir_all(&data_dir)
            .map_err(|e| format!("failed to create data_dir {:?}: {e}", data_dir))?;
        let wal = Arc::new(StagingWal::open(
            data_dir.join("wal"),
            DEFAULT_WAL_SEGMENT_BYTES,
        )?);
        let catalog_path = data_dir.join("catalog.json");
        let vram_budget = Arc::new(VramBudget::new(default_config.vram_budget_bytes));

        let mut cat = Self {
            default_config: default_config.clone(),
            vram_budget: Arc::clone(&vram_budget),
            data_dir: Some(data_dir.clone()),
            wal: Some(Arc::clone(&wal)),
            next_partition_id: 1,
            partition_ids: BTreeMap::new(),
            tables: BTreeMap::new(),
            prepared: Mutex::new(BTreeMap::new()),
        };

        if let Some(mut pc) = read_json_optional::<PersistedCatalog>(&catalog_path)? {
            cat.next_partition_id = pc.next_partition_id.max(1);
            // Load Hot tables first so they claim shared VRAM ahead of Normal tables;
            // Cold tables skip VRAM entirely.
            pc.tables.sort_by(|a, b| {
                b.vram_priority
                    .cmp(&a.vram_priority)
                    .then_with(|| a.name.cmp(&b.name))
            });
            for meta in pc.tables {
                let key = meta.name.to_ascii_lowercase();
                let persist = TablePersistence::new(
                    &data_dir,
                    &key,
                    WalPartitionId(meta.partition_id),
                    Arc::clone(&wal),
                )?;
                let mut table_cfg = default_config.clone();
                table_cfg.vram_priority = meta.vram_priority;
                let db = ImmutableDb::open_persistent_with_budget(
                    meta.schema,
                    table_cfg,
                    persist,
                    Arc::clone(&vram_budget),
                )?;
                cat.partition_ids.insert(key.clone(), meta.partition_id);
                cat.tables.insert(key, db);
            }
        }

        Ok(cat)
    }

    pub fn data_dir(&self) -> Option<&Path> {
        self.data_dir.as_deref()
    }

    pub fn vram_budget(&self) -> &Arc<VramBudget> {
        &self.vram_budget
    }

    pub fn vram_status(&self) -> VramStatus {
        VramStatus {
            budget_bytes: self.vram_budget.limit(),
            used_bytes: self.vram_budget.used(),
            available_bytes: self.vram_budget.available(),
            tables: self.table_summaries(),
        }
    }

    pub fn table_summaries(&self) -> Vec<TableSummary> {
        self.tables
            .iter()
            .map(|(name, db)| {
                let m = db.manifest();
                TableSummary {
                    name: name.clone(),
                    rows: m.total_rows(),
                    segments: m.segments.len(),
                    vram_segments: db.vram_segment_count(),
                    vram_bytes: db.vram_used_bytes(),
                    vram_priority: db.vram_priority(),
                    pending_mutations: db.pending_mutations(),
                    manifest_version: m.version,
                }
            })
            .collect()
    }

    pub fn table(&self, name: &str) -> Option<&ImmutableDb> {
        self.tables.get(&name.to_ascii_lowercase())
    }

    pub fn create_table(
        &mut self,
        name: &str,
        schema: TableSchema,
        if_not_exists: bool,
    ) -> Result<(), String> {
        let key = name.to_ascii_lowercase();
        if self.tables.contains_key(&key) {
            if if_not_exists {
                return Ok(());
            }
            return Err(format!("table '{name}' already exists"));
        }

        let db = if let (Some(dir), Some(wal)) = (&self.data_dir, &self.wal) {
            let pid = self.next_partition_id;
            self.next_partition_id = self.next_partition_id.saturating_add(1);
            let persist =
                TablePersistence::new(dir, &key, WalPartitionId(pid), Arc::clone(wal))?;
            let db = ImmutableDb::open_persistent_with_budget(
                schema,
                self.default_config.clone(),
                persist,
                Arc::clone(&self.vram_budget),
            )?;
            self.partition_ids.insert(key.clone(), pid);
            db
        } else {
            ImmutableDb::new_with_budget(
                schema,
                self.default_config.clone(),
                Arc::clone(&self.vram_budget),
            )?
        };

        self.tables.insert(key, db);
        self.persist_catalog_json()?;
        Ok(())
    }

    /// Update a table's VRAM priority, persist `catalog.json`, and rebalance VRAM
    /// across tables immediately.
    pub fn set_table_vram_priority(
        &mut self,
        name: &str,
        priority: VramPriority,
    ) -> Result<VramRebalanceReport, String> {
        {
            let db = self.get_table(name)?;
            db.set_vram_priority(priority);
        }
        self.persist_catalog_json()?;
        self.rebalance_vram()
    }

    /// Rebalance VRAM residency across all tables according to `VramPriority`:
    /// 1. Demote all `Cold` tables out of VRAM.
    /// 2. Promote `Hot` tables into VRAM, evicting `Normal` tables (coldest first) if needed.
    /// 3. Promote `Normal` tables into any remaining spare VRAM budget.
    pub fn rebalance_vram(&self) -> Result<VramRebalanceReport, String> {
        let mut report = VramRebalanceReport::default();

        // 1. Demote all Cold tables immediately.
        for db in self.tables.values() {
            if db.vram_priority() == VramPriority::Cold && db.vram_used_bytes() > 0 {
                let (segs, bytes) = db.evict_vram_bytes(usize::MAX);
                report.demoted_segments += segs;
                report.demoted_bytes += bytes;
            }
        }

        // 2. Promote Hot tables, evicting Normal tables if VRAM is tight.
        let hot_tables: Vec<&String> = self
            .tables
            .iter()
            .filter(|(_, db)| db.vram_priority() == VramPriority::Hot)
            .map(|(name, _)| name)
            .collect();

        for hot_name in hot_tables {
            let hot_db = &self.tables[hot_name];
            let (p_segs, p_bytes) = hot_db.promote_to_vram()?;
            report.promoted_segments += p_segs;
            report.promoted_bytes += p_bytes;

            while hot_db.host_ram_bytes_eligible_for_vram() > 0 {
                let eligible = hot_db.host_ram_bytes_eligible_for_vram();
                let needed = eligible.saturating_sub(self.vram_budget.available());
                if needed == 0 {
                    let (p2, b2) = hot_db.promote_to_vram()?;
                    report.promoted_segments += p2;
                    report.promoted_bytes += b2;
                    if p2 == 0 {
                        break;
                    }
                    continue;
                }

                // Collect Normal tables holding VRAM, ordered coldest first.
                let mut normal_victims: Vec<(&String, u64)> = self
                    .tables
                    .iter()
                    .filter(|(_, db)| {
                        db.vram_priority() == VramPriority::Normal && db.vram_used_bytes() > 0
                    })
                    .map(|(name, db)| (name, db.total_heat()))
                    .collect();
                normal_victims.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(b.0)));

                if normal_victims.is_empty() {
                    break;
                }

                let mut freed_this_round = 0usize;
                for (victim_name, _) in normal_victims {
                    let remaining = needed.saturating_sub(freed_this_round);
                    if remaining == 0 {
                        break;
                    }
                    let (ev_segs, ev_bytes) = self.tables[victim_name].evict_vram_bytes(remaining);
                    report.demoted_segments += ev_segs;
                    report.demoted_bytes += ev_bytes;
                    freed_this_round += ev_bytes;
                }

                if freed_this_round == 0 {
                    break;
                }

                let (p2, b2) = hot_db.promote_to_vram()?;
                report.promoted_segments += p2;
                report.promoted_bytes += b2;
                if p2 == 0 {
                    break;
                }
            }
        }

        // 3. Fill any remaining spare VRAM budget with Normal tables (hottest first).
        if self.vram_budget.available() > 0 {
            let mut normal_tables: Vec<(&String, u64)> = self
                .tables
                .iter()
                .filter(|(_, db)| {
                    db.vram_priority() == VramPriority::Normal
                        && db.host_ram_segment_count() > 0
                })
                .map(|(name, db)| (name, db.total_heat()))
                .collect();
            normal_tables.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));

            for (name, _) in normal_tables {
                if self.vram_budget.available() == 0 {
                    break;
                }
                let (p_segs, p_bytes) = self.tables[name].promote_to_vram()?;
                report.promoted_segments += p_segs;
                report.promoted_bytes += p_bytes;
            }
        }

        Ok(report)
    }

    fn persist_catalog_json(&self) -> Result<(), String> {
        let Some(dir) = &self.data_dir else {
            return Ok(());
        };
        let tables: Vec<PersistedTableMeta> = self
            .tables
            .iter()
            .map(|(name, db)| PersistedTableMeta {
                name: name.clone(),
                partition_id: *self.partition_ids.get(name).unwrap_or(&0),
                vram_priority: db.vram_priority(),
                schema: db.schema().clone(),
            })
            .collect();
        let pc = PersistedCatalog {
            next_partition_id: self.next_partition_id,
            tables,
        };
        write_json_atomic(&dir.join("catalog.json"), &pc)
    }

    /// Execute any compliant SQL DDL, `COPY`, DML, `OPTIMIZE`, `PREPARE`, `EXECUTE`,
    /// or `SELECT` statement against the catalog.
    pub fn execute_sql(
        &mut self,
        sql: &str,
        strategy: Strategy,
    ) -> Result<CatalogResponse, String> {
        match parse_catalog_sql(sql)? {
            CatalogStatement::CreateTable {
                name,
                schema,
                if_not_exists,
            } => {
                let columns = schema.columns.len();
                let primary_key = schema.primary_key.clone();
                self.create_table(&name, schema, if_not_exists)?;
                Ok(CatalogResponse::CreatedTable {
                    name,
                    columns,
                    primary_key,
                })
            }
            CatalogStatement::DropTable { name, if_exists } => {
                let key = name.to_ascii_lowercase();
                if self.tables.remove(&key).is_none() && !if_exists {
                    return Err(format!("table '{name}' does not exist"));
                }
                self.partition_ids.remove(&key);
                self.prepared.lock().unwrap().retain(|_, (t, _)| t != &key);
                if let Some(dir) = &self.data_dir {
                    let _ = fs::remove_dir_all(dir.join("tables").join(&key));
                    self.persist_catalog_json()?;
                }
                let _ = self.rebalance_vram();
                Ok(CatalogResponse::DroppedTable { name })
            }
            CatalogStatement::ShowTables => Ok(CatalogResponse::Tables(self.table_summaries())),
            CatalogStatement::ShowVram => Ok(CatalogResponse::VramStatus(self.vram_status())),
            CatalogStatement::RebalanceVram => {
                let report = self.rebalance_vram()?;
                Ok(CatalogResponse::RebalancedVram(report))
            }
            CatalogStatement::SetTableVramPriority { table, priority } => {
                let rebalance = self.set_table_vram_priority(&table, priority)?;
                Ok(CatalogResponse::SetVramPriority {
                    table,
                    priority,
                    rebalance,
                })
            }
            CatalogStatement::DescribeTable { name } => {
                let db = self.get_table(&name)?;
                Ok(CatalogResponse::Schema {
                    table: name,
                    schema: db.schema().clone(),
                })
            }
            CatalogStatement::DescribeParquet { path } => {
                let info = describe_parquet(Path::new(&path))?;
                Ok(CatalogResponse::ParquetSchema(info))
            }
            CatalogStatement::CopyFrom(spec) => match spec.format {
                CopyFormat::Csv => {
                    let t0 = Instant::now();
                    let db = self.get_table(&spec.table)?;
                    let batch = load_csv_columnar_batch(&spec, db.schema())?;
                    let rows_staged = batch.num_rows;
                    db.stage_bulk_batch(batch)?;
                    let pending_total = db.pending_mutations();
                    Ok(CatalogResponse::CopiedCsv {
                        table: spec.table,
                        path: spec.path,
                        rows_staged,
                        pending_total,
                        load_ms: t0.elapsed().as_secs_f64() * 1e3,
                    })
                }
                CopyFormat::Parquet => {
                    let report = {
                        let db = self.get_table(&spec.table)?;
                        let stream = ParquetBatchStream::open(
                            Path::new(&spec.path),
                            db.schema(),
                            &spec.columns,
                            db.target_segment_rows(),
                        )?;
                        db.ingest_stream(stream)?
                    };
                    let _ = self.rebalance_vram();
                    Ok(CatalogResponse::CopiedParquet {
                        table: spec.table,
                        path: spec.path,
                        rows_loaded: report.rows_loaded,
                        segments_created: report.segments_created,
                        manifest_version: report.manifest_version,
                        load_ms: report.load_ms,
                    })
                }
            },
            CatalogStatement::Optimize { table } => {
                let table_name = self.resolve_table_name(table.as_deref())?;
                let report = {
                    let db = self.get_table(&table_name)?;
                    db.optimize()?
                };
                // Rebalance so Hot tables can evict Normal tables if newly compiled segments
                // couldn't fit during optimize, and Normal tables can claim freed budget.
                let _ = self.rebalance_vram();
                Ok(CatalogResponse::Optimized {
                    table: table_name,
                    report,
                })
            }
            CatalogStatement::Prepare {
                name,
                table,
                inner_sql,
            } => {
                let db = self.get_table(&table)?;
                let prepared = db.prepare_sql(&inner_sql)?;
                let tier = prepared.plan.tier;
                let kernels_compiled = prepared.kernels_compiled;
                let compile_ms = prepared.compile_ms;
                self.prepared
                    .lock()
                    .unwrap()
                    .insert(name.clone(), (table.to_ascii_lowercase(), prepared));
                Ok(CatalogResponse::Prepared {
                    name,
                    table,
                    tier,
                    kernels_compiled,
                    compile_ms,
                })
            }
            CatalogStatement::Execute { name, params } => {
                let (table, prepared) = self
                    .prepared
                    .lock()
                    .unwrap()
                    .get(&name)
                    .cloned()
                    .ok_or_else(|| format!("prepared statement '{name}' not found"))?;
                let db = self.get_table(&table)?;
                let res = db.execute_prepared(&prepared, &params, strategy)?;
                Ok(CatalogResponse::Query(res))
            }
            CatalogStatement::TableSql { table, raw_sql } => {
                let db = self.get_table(&table)?;
                match db.execute_sql(&raw_sql, strategy)? {
                    SqlResponse::Query(res) => Ok(CatalogResponse::Query(res)),
                    SqlResponse::Staged {
                        kind,
                        count,
                        pending_total,
                    } => Ok(CatalogResponse::Staged {
                        table,
                        kind,
                        count,
                        pending_total,
                    }),
                    SqlResponse::Optimized(report) => Ok(CatalogResponse::Optimized {
                        table,
                        report,
                    }),
                    SqlResponse::Prepared {
                        name,
                        tier,
                        kernels_compiled,
                        compile_ms,
                    } => Ok(CatalogResponse::Prepared {
                        name,
                        table,
                        tier,
                        kernels_compiled,
                        compile_ms,
                    }),
                }
            }
        }
    }

    fn get_table(&self, name: &str) -> Result<&ImmutableDb, String> {
        self.tables
            .get(&name.to_ascii_lowercase())
            .ok_or_else(|| format!("table '{name}' does not exist"))
    }

    fn resolve_table_name(&self, explicit: Option<&str>) -> Result<String, String> {
        if let Some(name) = explicit {
            return Ok(name.to_string());
        }
        if self.tables.len() == 1 {
            return Ok(self.tables.keys().next().unwrap().clone());
        }
        Err("specify a table name (e.g. OPTIMIZE my_table)".into())
    }
}

/// Stream an RFC-4180 CSV file directly into typed columnar buffers (`ColumnarBatch`)
/// without per-row heap allocations.
pub fn load_csv_columnar_batch(
    spec: &CopyFromSpec,
    schema: &TableSchema,
) -> Result<ColumnarBatch, String> {
    let path = Path::new(&spec.path);
    let file =
        File::open(path).map_err(|e| format!("failed to open CSV '{}': {e}", spec.path))?;
    let mut rdr = csv::ReaderBuilder::new()
        .delimiter(spec.delimiter)
        .has_headers(spec.has_header)
        .from_reader(BufReader::with_capacity(4 * 1024 * 1024, file));

    // Determine mapping from CSV column position -> schema column index.
    let col_map: Vec<usize> = if !spec.columns.is_empty() {
        if spec.columns.len() != schema.columns.len() {
            return Err(format!(
                "COPY specifies {} columns, but table has {} columns",
                spec.columns.len(),
                schema.columns.len()
            ));
        }
        spec.columns
            .iter()
            .map(|c| {
                schema
                    .columns
                    .iter()
                    .position(|s| s.name.eq_ignore_ascii_case(c))
                    .ok_or_else(|| format!("unknown column '{c}' in COPY"))
            })
            .collect::<Result<Vec<_>, _>>()?
    } else if spec.has_header {
        let headers = rdr
            .headers()
            .map_err(|e| format!("failed to read CSV headers: {e}"))?;
        if headers.len() != schema.columns.len() {
            return Err(format!(
                "CSV header has {} columns, expected {}",
                headers.len(),
                schema.columns.len()
            ));
        }
        // Match by header name if all names match schema; otherwise fall back to positional order.
        let by_name: Option<Vec<usize>> = headers
            .iter()
            .map(|h| {
                let h = h.trim();
                schema
                    .columns
                    .iter()
                    .position(|s| s.name.eq_ignore_ascii_case(h))
            })
            .collect();
        by_name.unwrap_or_else(|| (0..schema.columns.len()).collect())
    } else {
        (0..schema.columns.len()).collect()
    };

    let mut buffers: Vec<ColumnBuffer> = schema
        .columns
        .iter()
        .map(|c| match c.col_type {
            ColumnType::Bool => ColumnBuffer::Bool(Vec::new()),
            ColumnType::U8 | ColumnType::Char(1) => ColumnBuffer::U8(Vec::new()),
            ColumnType::U16 | ColumnType::Char(2) => ColumnBuffer::U16(Vec::new()),
            ColumnType::U32 | ColumnType::Char(3..=4) => ColumnBuffer::U32(Vec::new()),
            ColumnType::U64 | ColumnType::Char(5..=8) => ColumnBuffer::U64(Vec::new()),
            ColumnType::I8 => ColumnBuffer::I8(Vec::new()),
            ColumnType::I16 => ColumnBuffer::I16(Vec::new()),
            ColumnType::I32 | ColumnType::Date => ColumnBuffer::I32(Vec::new()),
            ColumnType::I64 | ColumnType::Timestamp => ColumnBuffer::I64(Vec::new()),
            ColumnType::Varchar(_) => ColumnBuffer::Str(Vec::new()),
            ColumnType::Char(_) => ColumnBuffer::U64(Vec::new()),
        })
        .collect();

    let pk_idx = schema.pk_index();
    let mut min_pk = u64::MAX;
    let mut max_pk = 0u64;
    let mut num_rows = 0usize;
    let mut record = csv::StringRecord::new();

    while rdr
        .read_record(&mut record)
        .map_err(|e| format!("CSV parse error at row {}: {e}", num_rows + 1))?
    {
        if record.len() != schema.columns.len() {
            return Err(format!(
                "CSV row {} has {} fields, expected {}",
                num_rows + 1,
                record.len(),
                schema.columns.len()
            ));
        }
        for (csv_i, &schema_i) in col_map.iter().enumerate() {
            let field = record[csv_i].trim();
            match &mut buffers[schema_i] {
                ColumnBuffer::Bool(v) => {
                    let b = parse_csv_bool(field).ok_or_else(|| {
                        format!(
                            "invalid boolean '{}' at row {}, col '{}'",
                            field,
                            num_rows + 1,
                            schema.columns[schema_i].name
                        )
                    })?;
                    v.push(b);
                }
                ColumnBuffer::U8(v) => {
                    let x: u8 = if let ColumnType::Char(len) = schema.columns[schema_i].col_type {
                        crate::storage::pack_char_be(field, len).map_err(|e| {
                            format!(
                                "invalid CHAR({len}) '{}' at row {}, col '{}': {e}",
                                field,
                                num_rows + 1,
                                schema.columns[schema_i].name
                            )
                        })? as u8
                    } else {
                        field.parse().map_err(|_| {
                            format!(
                                "invalid u8 '{}' at row {}, col '{}'",
                                field,
                                num_rows + 1,
                                schema.columns[schema_i].name
                            )
                        })?
                    };
                    if schema_i == pk_idx {
                        min_pk = min_pk.min(x as u64);
                        max_pk = max_pk.max(x as u64);
                    }
                    v.push(x);
                }
                ColumnBuffer::U16(v) => {
                    let x: u16 = if let ColumnType::Char(len) = schema.columns[schema_i].col_type {
                        crate::storage::pack_char_be(field, len).map_err(|e| {
                            format!(
                                "invalid CHAR({len}) '{}' at row {}, col '{}': {e}",
                                field,
                                num_rows + 1,
                                schema.columns[schema_i].name
                            )
                        })? as u16
                    } else {
                        field.parse().map_err(|_| {
                            format!(
                                "invalid u16 '{}' at row {}, col '{}'",
                                field,
                                num_rows + 1,
                                schema.columns[schema_i].name
                            )
                        })?
                    };
                    if schema_i == pk_idx {
                        min_pk = min_pk.min(x as u64);
                        max_pk = max_pk.max(x as u64);
                    }
                    v.push(x);
                }
                ColumnBuffer::U32(v) => {
                    let x: u32 = if let ColumnType::Char(len) = schema.columns[schema_i].col_type {
                        crate::storage::pack_char_be(field, len).map_err(|e| {
                            format!(
                                "invalid CHAR({len}) '{}' at row {}, col '{}': {e}",
                                field,
                                num_rows + 1,
                                schema.columns[schema_i].name
                            )
                        })? as u32
                    } else {
                        field.parse().map_err(|_| {
                            format!(
                                "invalid u32 '{}' at row {}, col '{}'",
                                field,
                                num_rows + 1,
                                schema.columns[schema_i].name
                            )
                        })?
                    };
                    if schema_i == pk_idx {
                        min_pk = min_pk.min(x as u64);
                        max_pk = max_pk.max(x as u64);
                    }
                    v.push(x);
                }
                ColumnBuffer::U64(v) => {
                    let x: u64 = if let ColumnType::Char(len) = schema.columns[schema_i].col_type {
                        crate::storage::pack_char_be(field, len).map_err(|e| {
                            format!(
                                "invalid CHAR({len}) '{}' at row {}, col '{}': {e}",
                                field,
                                num_rows + 1,
                                schema.columns[schema_i].name
                            )
                        })?
                    } else {
                        field.parse().map_err(|_| {
                            format!(
                                "invalid u64 '{}' at row {}, col '{}'",
                                field,
                                num_rows + 1,
                                schema.columns[schema_i].name
                            )
                        })?
                    };
                    if schema_i == pk_idx {
                        min_pk = min_pk.min(x);
                        max_pk = max_pk.max(x);
                    }
                    v.push(x);
                }
                ColumnBuffer::I8(v) => {
                    let x: i8 = field.parse().map_err(|_| {
                        format!(
                            "invalid i8 '{}' at row {}, col '{}'",
                            field,
                            num_rows + 1,
                            schema.columns[schema_i].name
                        )
                    })?;
                    if schema_i == pk_idx {
                        let k = (i64::from(x) as u64) ^ (1u64 << 63);
                        min_pk = min_pk.min(k);
                        max_pk = max_pk.max(k);
                    }
                    v.push(x);
                }
                ColumnBuffer::I16(v) => {
                    let x: i16 = field.parse().map_err(|_| {
                        format!(
                            "invalid i16 '{}' at row {}, col '{}'",
                            field,
                            num_rows + 1,
                            schema.columns[schema_i].name
                        )
                    })?;
                    if schema_i == pk_idx {
                        let k = (i64::from(x) as u64) ^ (1u64 << 63);
                        min_pk = min_pk.min(k);
                        max_pk = max_pk.max(k);
                    }
                    v.push(x);
                }
                ColumnBuffer::I32(v) => {
                    let x: i32 = if schema.columns[schema_i].col_type == ColumnType::Date {
                        crate::storage::parse_date_days(field).map_err(|e| {
                            format!(
                                "invalid date '{}' at row {}, col '{}': {e}",
                                field,
                                num_rows + 1,
                                schema.columns[schema_i].name
                            )
                        })?
                    } else {
                        field.parse().map_err(|_| {
                            format!(
                                "invalid i32 '{}' at row {}, col '{}'",
                                field,
                                num_rows + 1,
                                schema.columns[schema_i].name
                            )
                        })?
                    };
                    if schema_i == pk_idx {
                        let k = (i64::from(x) as u64) ^ (1u64 << 63);
                        min_pk = min_pk.min(k);
                        max_pk = max_pk.max(k);
                    }
                    v.push(x);
                }
                ColumnBuffer::I64(v) => {
                    let x: i64 = if schema.columns[schema_i].col_type == ColumnType::Timestamp {
                        crate::storage::parse_timestamp_secs(field).map_err(|e| {
                            format!(
                                "invalid timestamp '{}' at row {}, col '{}': {e}",
                                field,
                                num_rows + 1,
                                schema.columns[schema_i].name
                            )
                        })?
                    } else {
                        field.parse().map_err(|_| {
                            format!(
                                "invalid i64 '{}' at row {}, col '{}'",
                                field,
                                num_rows + 1,
                                schema.columns[schema_i].name
                            )
                        })?
                    };
                    if schema_i == pk_idx {
                        let k = (x as u64) ^ (1u64 << 63);
                        min_pk = min_pk.min(k);
                        max_pk = max_pk.max(k);
                    }
                    v.push(x);
                }
                ColumnBuffer::Str(v) => {
                    if let ColumnType::Varchar(max_len) = schema.columns[schema_i].col_type {
                        if field.len() > max_len as usize {
                            return Err(format!(
                                "string '{}' ({} bytes) exceeds VARCHAR({max_len}) at row {}, col '{}'",
                                field,
                                field.len(),
                                num_rows + 1,
                                schema.columns[schema_i].name
                            ));
                        }
                    }
                    v.push(field.to_string());
                }
            }
        }
        num_rows += 1;
    }

    if num_rows == 0 {
        min_pk = 0;
        max_pk = 0;
    }

    Ok(ColumnarBatch {
        num_rows,
        columns: buffers,
        min_pk,
        max_pk,
    })
}

fn parse_csv_bool(s: &str) -> Option<bool> {
    if s.eq_ignore_ascii_case("true") || s == "1" || s.eq_ignore_ascii_case("t") {
        Some(true)
    } else if s.eq_ignore_ascii_case("false") || s == "0" || s.eq_ignore_ascii_case("f") {
        Some(false)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::AggValue;
    use std::io::Write;

    #[test]
    fn create_table_copy_csv_optimize_and_query_end_to_end() {
        let csv_path = std::env::temp_dir().join("immutabledb_catalog_test.csv");
        {
            let mut f = File::create(&csv_path).unwrap();
            writeln!(f, "id,age,state,income,married").unwrap();
            writeln!(f, "1,25,5,50000,true").unwrap();
            writeln!(f, "2,40,5,100000,true").unwrap();
            writeln!(f, "3,55,10,150000,false").unwrap();
            writeln!(f, "4,60,10,200000,true").unwrap();
        }

        let mut cat = Catalog::new(EngineConfig {
            target_segment_rows: 2,
            enable_cuda: false,
            ..Default::default()
        });

        // 1. Standard SQL CREATE TABLE DDL
        cat.execute_sql(
            "CREATE TABLE customers ( \
                id INT PRIMARY KEY, \
                age TINYINT, \
                state UTINYINT, \
                income INT, \
                married BOOLEAN \
            )",
            Strategy::BsiWithCache,
        )
        .unwrap();

        // 2. Standard SQL COPY FROM CSV
        let copy_sql = format!(
            "COPY customers FROM '{}' (FORMAT CSV, HEADER true)",
            csv_path.display()
        );
        let CatalogResponse::CopiedCsv { rows_staged, .. } =
            cat.execute_sql(&copy_sql, Strategy::BsiWithCache).unwrap()
        else {
            panic!("expected CopiedCsv");
        };
        assert_eq!(rows_staged, 4);

        // Before OPTIMIZE: 0 rows visible (ADR-0009)
        let CatalogResponse::Query(pre) = cat
            .execute_sql("SELECT COUNT(*) FROM customers", Strategy::BsiWithCache)
            .unwrap()
        else {
            panic!("expected query");
        };
        assert_eq!(pre.rows[0][0], AggValue::Int(0));

        // 3. OPTIMIZE customers -> compiles 4 rows into 2 segments
        let CatalogResponse::Optimized { report, .. } = cat
            .execute_sql("OPTIMIZE customers", Strategy::BsiWithCache)
            .unwrap()
        else {
            panic!("expected optimized");
        };
        assert_eq!(report.created_segments, 2);

        // 4. Query Tier 1 + Tier 2 PREPARE/EXECUTE
        let CatalogResponse::Query(q1) = cat
            .execute_sql(
                "SELECT state, COUNT(*), SUM(income), MIN(age), MAX(age) \
                 FROM customers WHERE married = true GROUP BY state ORDER BY state",
                Strategy::BsiWithCache,
            )
            .unwrap()
        else {
            panic!("expected query");
        };
        assert_eq!(q1.rows.len(), 2);
        assert_eq!(q1.rows[0], vec![AggValue::Int(5), AggValue::Int(2), AggValue::Int(150000), AggValue::Int(25), AggValue::Int(40)]);
        assert_eq!(q1.rows[1], vec![AggValue::Int(10), AggValue::Int(1), AggValue::Int(200000), AggValue::Int(60), AggValue::Int(60)]);

        cat.execute_sql(
            "PREPARE score_q AS SELECT SUM(income * ($1 - age)) FROM customers WHERE age >= $2",
            Strategy::BsiWithCache,
        )
        .unwrap();
        let CatalogResponse::Query(q2) = cat
            .execute_sql("EXECUTE score_q(100, 50)", Strategy::BsiWithCache)
            .unwrap()
        else {
            panic!("expected query");
        };
        // age>=50: id=3 (150000 * 45 = 6750000) + id=4 (200000 * 40 = 8000000) = 14750000
        assert_eq!(q2.rows[0][0], AggValue::Int(14_750_000));

        let _ = std::fs::remove_file(&csv_path);
    }

    #[test]
    fn failed_optimize_restores_staging_and_removes_unpublished_segments() {
        let data_dir =
            std::env::temp_dir().join(format!("immutabledb_optimize_retry_{}", std::process::id()));
        let _ = fs::remove_dir_all(&data_dir);
        let config = EngineConfig {
            enable_cuda: false,
            ..EngineConfig::default()
        };
        let strategy = Strategy::BsiWithCache;
        let mut cat = Catalog::open(data_dir.clone(), config.clone()).unwrap();
        cat.execute_sql(
            "CREATE TABLE users (id INT PRIMARY KEY, age TINYINT)",
            strategy,
        )
        .unwrap();

        let csv_path = data_dir.join("users.csv");
        fs::write(&csv_path, "id,age\n2,30\n").unwrap();
        cat.execute_sql(
            &format!(
                "COPY users FROM '{}' (FORMAT CSV, HEADER true)",
                csv_path.display()
            ),
            strategy,
        )
        .unwrap();
        cat.execute_sql("INSERT INTO users VALUES (1, 20)", strategy)
            .unwrap();

        // Fail after writing segment files, before the manifest can commit.
        let table_dir = data_dir.join("tables").join("users");
        let blocker = table_dir.join("manifest.json.tmp");
        fs::create_dir(&blocker).unwrap();
        assert!(cat.execute_sql("OPTIMIZE users", strategy).is_err());
        let summary = &cat.table_summaries()[0];
        assert_eq!((summary.rows, summary.pending_mutations), (0, 2));
        assert_eq!(fs::read_dir(table_dir.join("segments")).unwrap().count(), 0);

        fs::remove_dir(&blocker).unwrap();
        cat.execute_sql("OPTIMIZE users", strategy).unwrap();
        drop(cat);

        let cat = Catalog::open(data_dir.clone(), config).unwrap();
        let summary = &cat.table_summaries()[0];
        assert_eq!((summary.rows, summary.pending_mutations), (2, 0));
        drop(cat);
        fs::remove_dir_all(data_dir).unwrap();
    }

    #[test]
    fn durable_data_dir_persists_segments_and_recovers_unoptimized_pwal_mutations() {
        let data_dir = std::env::temp_dir().join("immutabledb_persist_wal_test");
        let csv_path = std::env::temp_dir().join("immutabledb_persist_wal_test.csv");
        let _ = fs::remove_dir_all(&data_dir);
        {
            let mut f = File::create(&csv_path).unwrap();
            writeln!(f, "id,age,income,active").unwrap();
            writeln!(f, "1,20,100,true").unwrap();
            writeln!(f, "2,30,200,true").unwrap();
            writeln!(f, "3,40,300,false").unwrap();
        }

        let cfg = EngineConfig {
            target_segment_rows: 100,
            enable_cuda: false,
            ..Default::default()
        };

        // Session 1: CREATE TABLE + COPY + OPTIMIZE, then stage 3 DML mutations WITHOUT OPTIMIZE.
        {
            let mut cat = Catalog::open(data_dir.clone(), cfg.clone()).unwrap();
            cat.execute_sql(
                "CREATE TABLE users (id INT PRIMARY KEY, age TINYINT, income INT, active BOOLEAN)",
                Strategy::BsiWithCache,
            )
            .unwrap();
            cat.execute_sql(
                &format!("COPY users FROM '{}' (FORMAT CSV, HEADER true)", csv_path.display()),
                Strategy::BsiWithCache,
            )
            .unwrap();
            cat.execute_sql("OPTIMIZE users", Strategy::BsiWithCache)
                .unwrap();

            // Stage UPDATE, DELETE, INSERT without OPTIMIZE -> durable in pwal!
            cat.execute_sql(
                "UPDATE users SET income = 500 WHERE id = 2",
                Strategy::BsiWithCache,
            )
            .unwrap();
            cat.execute_sql("DELETE FROM users WHERE id = 1", Strategy::BsiWithCache)
                .unwrap();
            cat.execute_sql(
                "INSERT INTO users VALUES (4, 50, 400, true)",
                Strategy::BsiWithCache,
            )
            .unwrap();
        }

        // Session 2: Restart from data_dir (CSV file deleted to prove zero re-ingestion!)
        let _ = fs::remove_file(&csv_path);
        {
            let mut cat = Catalog::open(data_dir.clone(), cfg.clone()).unwrap();
            let summary = cat.table_summaries();
            assert_eq!(summary.len(), 1);
            assert_eq!(summary[0].rows, 3);
            assert_eq!(summary[0].pending_mutations, 3);

            // Published snapshot before OPTIMIZE still shows original 100+200+300 = 600.
            let CatalogResponse::Query(pre) = cat
                .execute_sql("SELECT SUM(income) FROM users", Strategy::BsiWithCache)
                .unwrap()
            else {
                panic!("expected query");
            };
            assert_eq!(pre.rows[0][0], AggValue::Int(600));

            // OPTIMIZE publishes the pwal-recovered mutations!
            cat.execute_sql("OPTIMIZE users", Strategy::BsiWithCache)
                .unwrap();
            let CatalogResponse::Query(post) = cat
                .execute_sql("SELECT SUM(income) FROM users", Strategy::BsiWithCache)
                .unwrap()
            else {
                panic!("expected query");
            };
            // Surviving: id=2 (500), id=3 (300), id=4 (400) -> 1200
            assert_eq!(post.rows[0][0], AggValue::Int(1200));
        }

        // Session 3: Second restart confirms no duplicate WAL replay (pending == 0) & exact state.
        {
            let mut cat = Catalog::open(data_dir.clone(), cfg).unwrap();
            assert_eq!(cat.table_summaries()[0].pending_mutations, 0);
            let CatalogResponse::Query(final_q) = cat
                .execute_sql("SELECT COUNT(*), SUM(income) FROM users", Strategy::BsiWithCache)
                .unwrap()
            else {
                panic!("expected query");
            };
            assert_eq!(final_q.rows[0], vec![AggValue::Int(3), AggValue::Int(1200)]);
        }

        let _ = fs::remove_dir_all(&data_dir);
    }

    #[test]
    fn vram_priority_manager_enforces_shared_budget_eviction_cold_and_drop() {
        // First measure the exact size of a single 10-row segment so we can set a tight budget
        // that fits 1 table's segment but not 2.
        let probe_cfg = EngineConfig {
            target_segment_rows: 100,
            vram_budget_bytes: 10 * 1024 * 1024,
            enable_cuda: false,
            simulate_vram_in_tests: true,
            ..Default::default()
        };
        let mut probe = Catalog::new(probe_cfg);
        probe
            .execute_sql(
                "CREATE TABLE t (id INT PRIMARY KEY, v INT)",
                Strategy::BsiWithCache,
            )
            .unwrap();
        for i in 1..=10 {
            probe
                .execute_sql(
                    &format!("INSERT INTO t VALUES ({i}, {})", i * 10),
                    Strategy::BsiWithCache,
                )
                .unwrap();
        }
        probe
            .execute_sql("OPTIMIZE t", Strategy::BsiWithCache)
            .unwrap();
        let one_seg_bytes = probe.table("t").unwrap().vram_used_bytes();
        assert!(one_seg_bytes > 0);

        // Budget fits 1 segment + small slack, but strictly less than 2 segments.
        let budget = one_seg_bytes + (one_seg_bytes / 2);
        let cfg = EngineConfig {
            target_segment_rows: 100,
            vram_budget_bytes: budget,
            enable_cuda: false,
            simulate_vram_in_tests: true,
            ..Default::default()
        };
        let mut cat = Catalog::new(cfg);
        for tbl in ["alpha", "beta"] {
            cat.execute_sql(
                &format!("CREATE TABLE {tbl} (id INT PRIMARY KEY, v INT)"),
                Strategy::BsiWithCache,
            )
            .unwrap();
            for i in 1..=10 {
                cat.execute_sql(
                    &format!("INSERT INTO {tbl} VALUES ({i}, {})", i * 10),
                    Strategy::BsiWithCache,
                )
                .unwrap();
            }
            cat.execute_sql(&format!("OPTIMIZE {tbl}"), Strategy::BsiWithCache)
                .unwrap();
        }

        // alpha claimed the shared budget; beta stayed in HostRam.
        assert_eq!(cat.table("alpha").unwrap().vram_segment_count(), 1);
        assert_eq!(cat.table("beta").unwrap().vram_segment_count(), 0);
        assert_eq!(cat.vram_budget().used(), one_seg_bytes);

        // Promoting beta to HOT evicts Normal table alpha and moves beta into VRAM.
        let CatalogResponse::SetVramPriority {
            table,
            priority,
            rebalance,
        } = cat
            .execute_sql(
                "ALTER TABLE beta SET VRAM PRIORITY HOT",
                Strategy::BsiWithCache,
            )
            .unwrap()
        else {
            panic!("expected SetVramPriority");
        };
        assert_eq!(table, "beta");
        assert_eq!(priority, VramPriority::Hot);
        assert_eq!(rebalance.demoted_segments, 1);
        assert_eq!(rebalance.promoted_segments, 1);
        assert_eq!(cat.table("alpha").unwrap().vram_segment_count(), 0);
        assert_eq!(cat.table("beta").unwrap().vram_segment_count(), 1);
        assert_eq!(cat.vram_budget().used(), one_seg_bytes);

        // SHOW VRAM reflects the shared budget and table priorities.
        let CatalogResponse::VramStatus(status) = cat
            .execute_sql("SHOW VRAM", Strategy::BsiWithCache)
            .unwrap()
        else {
            panic!("expected VramStatus");
        };
        assert_eq!(status.budget_bytes, budget);
        assert_eq!(status.used_bytes, one_seg_bytes);
        assert_eq!(status.available_bytes, budget - one_seg_bytes);

        // Demoting beta to COLD immediately evicts beta and lets Normal table alpha reclaim VRAM.
        cat.execute_sql(
            "ALTER TABLE beta SET VRAM PRIORITY = COLD",
            Strategy::BsiWithCache,
        )
        .unwrap();
        assert_eq!(cat.table("beta").unwrap().vram_segment_count(), 0);
        assert_eq!(cat.table("alpha").unwrap().vram_segment_count(), 1);

        // COLD table stays out of VRAM even after new writes + OPTIMIZE + REBALANCE VRAM.
        cat.execute_sql("INSERT INTO beta VALUES (11, 110)", Strategy::BsiWithCache)
            .unwrap();
        cat.execute_sql("OPTIMIZE beta", Strategy::BsiWithCache)
            .unwrap();
        cat.execute_sql("REBALANCE VRAM", Strategy::BsiWithCache)
            .unwrap();
        assert_eq!(cat.table("beta").unwrap().vram_segment_count(), 0);

        // DROP TABLE releases alpha's VRAM back to the shared budget.
        cat.execute_sql("DROP TABLE alpha", Strategy::BsiWithCache)
            .unwrap();
        assert_eq!(cat.vram_budget().used(), 0);
    }

    #[test]
    fn durable_catalog_open_loads_hot_tables_into_vram_before_normal_tables() {
        let data_dir =
            std::env::temp_dir().join(format!("immutabledb_vram_prio_{}", std::process::id()));
        let _ = fs::remove_dir_all(&data_dir);

        // Measure 1-segment size first.
        let one_seg_bytes = {
            let mut probe = Catalog::new(EngineConfig {
                target_segment_rows: 100,
                vram_budget_bytes: 10 * 1024 * 1024,
                enable_cuda: false,
                simulate_vram_in_tests: true,
                ..Default::default()
            });
            probe
                .execute_sql(
                    "CREATE TABLE t (id INT PRIMARY KEY, v INT)",
                    Strategy::BsiWithCache,
                )
                .unwrap();
            for i in 1..=10 {
                probe
                    .execute_sql(
                        &format!("INSERT INTO t VALUES ({i}, {i})"),
                        Strategy::BsiWithCache,
                    )
                    .unwrap();
            }
            probe
                .execute_sql("OPTIMIZE t", Strategy::BsiWithCache)
                .unwrap();
            probe.table("t").unwrap().vram_used_bytes()
        };

        let budget = one_seg_bytes + (one_seg_bytes / 2);
        let cfg = EngineConfig {
            target_segment_rows: 100,
            vram_budget_bytes: budget,
            enable_cuda: false,
            simulate_vram_in_tests: true,
            ..Default::default()
        };

        // Session 1: Create alpha (Normal, alphabetically first) and zeta (Hot, alphabetically last).
        {
            let mut cat = Catalog::open(data_dir.clone(), cfg.clone()).unwrap();
            for tbl in ["alpha", "zeta"] {
                cat.execute_sql(
                    &format!("CREATE TABLE {tbl} (id INT PRIMARY KEY, v INT)"),
                    Strategy::BsiWithCache,
                )
                .unwrap();
                for i in 1..=10 {
                    cat.execute_sql(
                        &format!("INSERT INTO {tbl} VALUES ({i}, {i})"),
                        Strategy::BsiWithCache,
                    )
                    .unwrap();
                }
                cat.execute_sql(&format!("OPTIMIZE {tbl}"), Strategy::BsiWithCache)
                    .unwrap();
            }
            cat.execute_sql(
                "ALTER TABLE zeta SET VRAM PRIORITY HOT",
                Strategy::BsiWithCache,
            )
            .unwrap();
        }

        // Session 2: Restart — zeta (Hot) must claim VRAM ahead of alpha (Normal).
        {
            let mut cat = Catalog::open(data_dir.clone(), cfg).unwrap();
            assert_eq!(
                cat.table("zeta").unwrap().vram_priority(),
                VramPriority::Hot
            );
            assert_eq!(
                cat.table("alpha").unwrap().vram_priority(),
                VramPriority::Normal
            );
            assert_eq!(cat.table("zeta").unwrap().vram_segment_count(), 1);
            assert_eq!(cat.table("alpha").unwrap().vram_segment_count(), 0);
            assert_eq!(cat.vram_budget().used(), one_seg_bytes);

            // Queries on both tables still return exact results.
            let CatalogResponse::Query(q1) = cat
                .execute_sql("SELECT SUM(v) FROM zeta", Strategy::BsiWithCache)
                .unwrap()
            else {
                panic!("expected query");
            };
            let CatalogResponse::Query(q2) = cat
                .execute_sql("SELECT SUM(v) FROM alpha", Strategy::BsiWithCache)
                .unwrap()
            else {
                panic!("expected query");
            };
            assert_eq!(q1.rows[0][0], AggValue::Int(55));
            assert_eq!(q2.rows[0][0], AggValue::Int(55));
        }

        let _ = fs::remove_dir_all(&data_dir);
    }

    #[test]
    fn clickbench_phase1_signed_64bit_temporal_in_offset_end_to_end() {
        let csv_path = std::env::temp_dir().join("immutabledb_clickbench_phase1_test.csv");
        {
            let mut f = File::create(&csv_path).unwrap();
            writeln!(
                f,
                "WatchID,AdvEngineID,ResolutionWidth,UserID,EventDate,EventTime,TraficSourceID"
            )
            .unwrap();
            writeln!(
                f,
                "1000000000001,0,1920,100000000000000000,2013-07-01,2013-07-01 08:00:00,-1"
            )
            .unwrap();
            writeln!(
                f,
                "1000000000002,2,1280,435090932899640449,2013-07-10,2013-07-10 12:30:00,6"
            )
            .unwrap();
            writeln!(
                f,
                "1000000000003,2,1024,200000000000000000,2013-07-15,2013-07-15 18:45:00,-1"
            )
            .unwrap();
            writeln!(
                f,
                "1000000000004,5,1600,300000000000000000,2013-07-20,2013-07-20 23:59:59,3"
            )
            .unwrap();
            writeln!(
                f,
                "1000000000005,2,1440,500000000000000000,2013-07-25,2013-07-25 00:00:01,6"
            )
            .unwrap();
        }

        let data_dir = std::env::temp_dir().join(format!(
            "immutabledb_cb_p1_db_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&data_dir);

        let cfg = EngineConfig {
            target_segment_rows: 2,
            enable_cuda: false,
            ..Default::default()
        };

        {
            let mut cat = Catalog::open(data_dir.clone(), cfg.clone()).unwrap();
            cat.execute_sql(
                "CREATE TABLE hits ( \
                    WatchID BIGINT PRIMARY KEY, \
                    AdvEngineID SMALLINT, \
                    ResolutionWidth SMALLINT, \
                    UserID BIGINT, \
                    EventDate DATE, \
                    EventTime TIMESTAMP, \
                    TraficSourceID TINYINT \
                )",
                Strategy::BsiWithCache,
            )
            .unwrap();

            let copy_sql = format!(
                "COPY hits FROM '{}' (FORMAT CSV, HEADER true)",
                csv_path.display()
            );
            cat.execute_sql(&copy_sql, Strategy::BsiWithCache).unwrap();
            cat.execute_sql("OPTIMIZE hits", Strategy::BsiWithCache)
                .unwrap();
        }

        // Reopen from disk to exercise Segment::save / Segment::load for all new column types!
        let mut cat = Catalog::open(data_dir.clone(), cfg).unwrap();

        for strat in Strategy::ALL {
            // Q0
            let CatalogResponse::Query(q0) = cat
                .execute_sql("SELECT COUNT(*) FROM hits", strat)
                .unwrap()
            else {
                panic!("expected query");
            };
            assert_eq!(q0.rows, vec![vec![AggValue::Int(5)]], "Q0 failed for {strat}");

            // Q1
            let CatalogResponse::Query(q1) = cat
                .execute_sql("SELECT COUNT(*) FROM hits WHERE AdvEngineID <> 0", strat)
                .unwrap()
            else {
                panic!("expected query");
            };
            assert_eq!(q1.rows, vec![vec![AggValue::Int(4)]], "Q1 failed for {strat}");

            // Q2
            let CatalogResponse::Query(q2) = cat
                .execute_sql(
                    "SELECT SUM(AdvEngineID), COUNT(*), AVG(ResolutionWidth) FROM hits",
                    strat,
                )
                .unwrap()
            else {
                panic!("expected query");
            };
            assert_eq!(q2.rows[0][0], AggValue::Int(11), "Q2 sum for {strat}");
            assert_eq!(q2.rows[0][1], AggValue::Int(5), "Q2 count for {strat}");
            assert_eq!(
                q2.rows[0][2],
                AggValue::Float((1920 + 1280 + 1024 + 1600 + 1440) as f64 / 5.0),
                "Q2 avg for {strat}"
            );

            // Q3: 64-bit UserID AVG
            let CatalogResponse::Query(q3) = cat
                .execute_sql("SELECT AVG(UserID) FROM hits", strat)
                .unwrap()
            else {
                panic!("expected query");
            };
            let expected_avg = (100_000_000_000_000_000i64
                + 435_090_932_899_640_449i64
                + 200_000_000_000_000_000i64
                + 300_000_000_000_000_000i64
                + 500_000_000_000_000_000i64) as f64
                / 5.0;
            assert_eq!(q3.rows[0][0], AggValue::Float(expected_avg), "Q3 for {strat}");

            // Q6: MIN/MAX on DATE
            let CatalogResponse::Query(q6) = cat
                .execute_sql("SELECT MIN(EventDate), MAX(EventDate) FROM hits", strat)
                .unwrap()
            else {
                panic!("expected query");
            };
            assert_eq!(
                q6.rows[0][0],
                AggValue::Int(i64::from(crate::storage::parse_date_days("2013-07-01").unwrap())),
                "Q6 min for {strat}"
            );
            assert_eq!(
                q6.rows[0][1],
                AggValue::Int(i64::from(crate::storage::parse_date_days("2013-07-25").unwrap())),
                "Q6 max for {strat}"
            );

            // Q7: GROUP BY with ORDER BY COUNT(*) DESC
            let CatalogResponse::Query(q7) = cat
                .execute_sql(
                    "SELECT AdvEngineID, COUNT(*) FROM hits WHERE AdvEngineID <> 0 GROUP BY AdvEngineID ORDER BY COUNT(*) DESC",
                    strat,
                )
                .unwrap()
            else {
                panic!("expected query");
            };
            assert_eq!(
                q7.rows,
                vec![
                    vec![AggValue::Int(2), AggValue::Int(3)],
                    vec![AggValue::Int(5), AggValue::Int(1)],
                ],
                "Q7 for {strat}"
            );

            // Q19: 64-bit UserID point lookup
            let CatalogResponse::Query(q19) = cat
                .execute_sql(
                    "SELECT UserID FROM hits WHERE UserID = 435090932899640449",
                    strat,
                )
                .unwrap()
            else {
                panic!("expected query");
            };
            assert_eq!(
                q19.rows,
                vec![vec![AggValue::Int(435_090_932_899_640_449)]],
                "Q19 for {strat}"
            );

            // Negative signed literal + IN / NOT IN (Q40 style)
            let CatalogResponse::Query(q_in) = cat
                .execute_sql(
                    "SELECT COUNT(*) FROM hits WHERE TraficSourceID IN (-1, 6)",
                    strat,
                )
                .unwrap()
            else {
                panic!("expected query");
            };
            assert_eq!(q_in.rows, vec![vec![AggValue::Int(4)]], "IN for {strat}");

            let CatalogResponse::Query(q_not_in) = cat
                .execute_sql(
                    "SELECT COUNT(*) FROM hits WHERE TraficSourceID NOT IN (-1, 6)",
                    strat,
                )
                .unwrap()
            else {
                panic!("expected query");
            };
            assert_eq!(
                q_not_in.rows,
                vec![vec![AggValue::Int(1)]],
                "NOT IN for {strat}"
            );

            // DATE & TIMESTAMP literal predicates
            let CatalogResponse::Query(q_date) = cat
                .execute_sql(
                    "SELECT COUNT(*) FROM hits WHERE EventDate BETWEEN '2013-07-01' AND '2013-07-15'",
                    strat,
                )
                .unwrap()
            else {
                panic!("expected query");
            };
            assert_eq!(q_date.rows, vec![vec![AggValue::Int(3)]], "DATE BETWEEN for {strat}");

            let CatalogResponse::Query(q_ts) = cat
                .execute_sql(
                    "SELECT COUNT(*) FROM hits WHERE EventTime >= '2013-07-15 18:45:00'",
                    strat,
                )
                .unwrap()
            else {
                panic!("expected query");
            };
            assert_eq!(q_ts.rows, vec![vec![AggValue::Int(3)]], "TIMESTAMP >= for {strat}");

            // OFFSET + LIMIT on row-level projection
            let CatalogResponse::Query(q_off_row) = cat
                .execute_sql(
                    "SELECT ResolutionWidth FROM hits ORDER BY ResolutionWidth DESC LIMIT 2 OFFSET 1",
                    strat,
                )
                .unwrap()
            else {
                panic!("expected query");
            };
            assert_eq!(
                q_off_row.rows,
                vec![vec![AggValue::Int(1600)], vec![AggValue::Int(1440)]],
                "row OFFSET for {strat}"
            );

            // OFFSET + LIMIT on grouped query
            let CatalogResponse::Query(q_off_grp) = cat
                .execute_sql(
                    "SELECT TraficSourceID, COUNT(*) FROM hits GROUP BY TraficSourceID ORDER BY TraficSourceID ASC LIMIT 1 OFFSET 1",
                    strat,
                )
                .unwrap()
            else {
                panic!("expected query");
            };
            assert_eq!(
                q_off_grp.rows,
                vec![vec![AggValue::Int(3), AggValue::Int(1)]],
                "group OFFSET for {strat}"
            );
        }

        let _ = fs::remove_file(&csv_path);
        let _ = fs::remove_dir_all(&data_dir);
    }

    #[test]
    fn clickbench_phase2_hash_group_by_key_exprs_and_extract_end_to_end() {
        let data_dir =
            std::env::temp_dir().join(format!("immutabledb_cb_phase2_{}", std::process::id()));
        let _ = fs::remove_dir_all(&data_dir);
        fs::create_dir_all(&data_dir).unwrap();

        let csv_path = data_dir.join("hits_p2.csv");
        {
            let mut f = fs::File::create(&csv_path).unwrap();
            writeln!(
                f,
                "WatchID,UserID,ClientIP,AdvEngineID,ResolutionWidth,IsRefresh,EventDate,EventTime"
            )
            .unwrap();
            // 6 rows split across 3 segments (2 rows/seg), spanning 2013 & 2014 and high-cardinality IDs.
            writeln!(f, "10000000001,9000000000001,1000000,0,1920,0,2013-07-01,2013-07-01 08:15:30").unwrap();
            writeln!(f, "10000000002,9000000000001,1000000,2,1280,1,2013-07-15,2013-07-15 08:45:10").unwrap();
            writeln!(f, "10000000003,9000000000002,2000000,0,1440,0,2013-08-05,2013-08-05 14:30:05").unwrap();
            writeln!(f, "10000000004,9000000000003,1000000,2,1600,0,2014-01-10,2014-01-10 23:59:59").unwrap();
            writeln!(f, "10000000005,9000000000001,3000000,5,1920,1,2014-01-20,2014-01-20 00:00:00").unwrap();
            writeln!(f, "10000000006,9000000000002,2000000,0,1280,0,2014-06-30,2014-06-30 14:10:00").unwrap();
        }

        let cfg = EngineConfig {
            target_segment_rows: 2,
            enable_cuda: false,
            ..EngineConfig::default()
        };
        let mut cat = Catalog::open(data_dir.clone(), cfg).unwrap();
        cat.execute_sql(
            "CREATE TABLE hits ( \
                WatchID BIGINT PRIMARY KEY, \
                UserID BIGINT, \
                ClientIP INT, \
                AdvEngineID SMALLINT, \
                ResolutionWidth SMALLINT, \
                IsRefresh SMALLINT, \
                EventDate DATE, \
                EventTime TIMESTAMP \
            )",
            Strategy::BsiWithCache,
        )
        .unwrap();
        cat.execute_sql(
            &format!(
                "COPY hits FROM '{}' (FORMAT CSV, HEADER true)",
                csv_path.display()
            ),
            Strategy::BsiWithCache,
        )
        .unwrap();
        cat.execute_sql("OPTIMIZE hits", Strategy::BsiWithCache)
            .unwrap();

        for strat in Strategy::ALL {
            // 1. Q15-style high-cardinality 1-key hash GROUP BY (UserID BIGINT)
            let CatalogResponse::Query(q15) = cat
                .execute_sql(
                    "SELECT UserID, COUNT(*) FROM hits GROUP BY UserID ORDER BY COUNT(*) DESC, UserID ASC",
                    strat,
                )
                .unwrap()
            else {
                panic!("expected query");
            };
            assert_eq!(
                q15.rows,
                vec![
                    vec![AggValue::Int(9_000_000_000_001), AggValue::Int(3)],
                    vec![AggValue::Int(9_000_000_000_002), AggValue::Int(2)],
                    vec![AggValue::Int(9_000_000_000_003), AggValue::Int(1)],
                ],
                "Q15 failed for {strat}"
            );

            // 2. Q35-style 4-key computed arithmetic GROUP BY (FlatKeyGroupTable)
            let CatalogResponse::Query(q35) = cat
                .execute_sql(
                    "SELECT ClientIP, ClientIP - 1, ClientIP - 2, ClientIP - 3, COUNT(*) AS c \
                     FROM hits \
                     GROUP BY ClientIP, ClientIP - 1, ClientIP - 2, ClientIP - 3 \
                     ORDER BY c DESC, ClientIP - 1 ASC",
                    strat,
                )
                .unwrap()
            else {
                panic!("expected query");
            };
            assert_eq!(
                q35.rows,
                vec![
                    vec![
                        AggValue::Int(1_000_000),
                        AggValue::Int(999_999),
                        AggValue::Int(999_998),
                        AggValue::Int(999_997),
                        AggValue::Int(3),
                    ],
                    vec![
                        AggValue::Int(2_000_000),
                        AggValue::Int(1_999_999),
                        AggValue::Int(1_999_998),
                        AggValue::Int(1_999_997),
                        AggValue::Int(2),
                    ],
                    vec![
                        AggValue::Int(3_000_000),
                        AggValue::Int(2_999_999),
                        AggValue::Int(2_999_998),
                        AggValue::Int(2_999_997),
                        AggValue::Int(1),
                    ],
                ],
                "Q35 failed for {strat}"
            );

            // 3. Constant literal in GROUP BY (`SELECT 1, AdvEngineID, COUNT(*) ... GROUP BY 1, AdvEngineID`)
            let CatalogResponse::Query(q_const) = cat
                .execute_sql(
                    "SELECT 1, AdvEngineID, COUNT(*) FROM hits GROUP BY 1, AdvEngineID ORDER BY AdvEngineID ASC",
                    strat,
                )
                .unwrap()
            else {
                panic!("expected query");
            };
            assert_eq!(
                q_const.rows,
                vec![
                    vec![AggValue::Int(1), AggValue::Int(0), AggValue::Int(3)],
                    vec![AggValue::Int(1), AggValue::Int(2), AggValue::Int(2)],
                    vec![AggValue::Int(1), AggValue::Int(5), AggValue::Int(1)],
                ],
                "const GROUP BY failed for {strat}"
            );

            // 4. EXTRACT(YEAR/MONTH FROM EventDate) + WHERE YEAR(EventDate) = 2013 pushdown + GROUP BY alias
            let CatalogResponse::Query(q_ext_date) = cat
                .execute_sql(
                    "SELECT EXTRACT(YEAR FROM EventDate) AS y, MONTH(EventDate) AS m, COUNT(*) AS c \
                     FROM hits \
                     WHERE YEAR(EventDate) = 2013 \
                     GROUP BY y, m \
                     ORDER BY y ASC, m ASC",
                    strat,
                )
                .unwrap()
            else {
                panic!("expected query");
            };
            assert_eq!(
                q_ext_date.rows,
                vec![
                    vec![AggValue::Int(2013), AggValue::Int(7), AggValue::Int(2)],
                    vec![AggValue::Int(2013), AggValue::Int(8), AggValue::Int(1)],
                ],
                "EXTRACT DATE + YEAR pushdown failed for {strat}"
            );

            // 5. EXTRACT(HOUR FROM EventTime) + WHERE EXTRACT(YEAR FROM EventTime) >= 2014 pushdown
            let CatalogResponse::Query(q_ext_ts) = cat
                .execute_sql(
                    "SELECT HOUR(EventTime) AS h, COUNT(*) AS c \
                     FROM hits \
                     WHERE EXTRACT(YEAR FROM EventTime) >= 2014 \
                     GROUP BY HOUR(EventTime) \
                     ORDER BY h ASC",
                    strat,
                )
                .unwrap()
            else {
                panic!("expected query");
            };
            assert_eq!(
                q_ext_ts.rows,
                vec![
                    vec![AggValue::Int(0), AggValue::Int(1)],
                    vec![AggValue::Int(14), AggValue::Int(1)],
                    vec![AggValue::Int(23), AggValue::Int(1)],
                ],
                "EXTRACT TIMESTAMP failed for {strat}"
            );
        }

        let _ = fs::remove_file(&csv_path);
        let _ = fs::remove_dir_all(&data_dir);
    }

    #[test]
    fn high_cardinality_hash_group_by_survives_mid_batch_rehash() {
        let data_dir =
            std::env::temp_dir().join(format!("immutabledb_hash_rehash_{}", std::process::id()));
        let _ = fs::remove_dir_all(&data_dir);
        fs::create_dir_all(&data_dir).unwrap();

        let n = 2_000i64;
        let csv_path = data_dir.join("unique_rows.csv");
        {
            let mut f = fs::File::create(&csv_path).unwrap();
            writeln!(f, "id,k1,k2").unwrap();
            for i in 0..n {
                writeln!(f, "{},{},{}", i + 1, 100_000 + i, 200_000 + i).unwrap();
            }
        }

        let cfg = EngineConfig {
            target_segment_rows: 1_000,
            enable_cuda: false,
            ..EngineConfig::default()
        };
        let mut cat = Catalog::open(data_dir.clone(), cfg).unwrap();
        cat.execute_sql(
            "CREATE TABLE t (id BIGINT PRIMARY KEY, k1 BIGINT, k2 INT)",
            Strategy::BsiWithCache,
        )
        .unwrap();
        cat.execute_sql(
            &format!(
                "COPY t FROM '{}' (FORMAT CSV, HEADER true)",
                csv_path.display()
            ),
            Strategy::BsiWithCache,
        )
        .unwrap();
        cat.execute_sql("OPTIMIZE t", Strategy::BsiWithCache)
            .unwrap();

        // 1-key FastGroupTable (crosses multiple grow() thresholds mid-batch)
        let CatalogResponse::Query(q1) = cat
            .execute_sql(
                "SELECT k1, COUNT(*) AS c FROM t GROUP BY k1 ORDER BY c DESC LIMIT 5",
                Strategy::BsiWithCache,
            )
            .unwrap()
        else {
            panic!("expected query");
        };
        assert_eq!(q1.rows.len(), 5);
        for row in &q1.rows {
            assert_eq!(row[1], AggValue::Int(1), "unique k1 must have count 1");
        }

        // 4-key FlatKeyGroupTable (crosses multiple grow() thresholds mid-batch)
        let CatalogResponse::Query(q4) = cat
            .execute_sql(
                "SELECT k2, k2 - 1, k2 - 2, k2 - 3, COUNT(*) AS c \
                 FROM t GROUP BY k2, k2 - 1, k2 - 2, k2 - 3 ORDER BY c DESC LIMIT 5",
                Strategy::BsiWithCache,
            )
            .unwrap()
        else {
            panic!("expected query");
        };
        assert_eq!(q4.rows.len(), 5);
        for row in &q4.rows {
            assert_eq!(row[4], AggValue::Int(1), "unique 4-key tuple must have count 1");
        }

        let _ = fs::remove_file(&csv_path);
        let _ = fs::remove_dir_all(&data_dir);
    }

    #[test]
    fn phase4_char_dict_varchar_case_and_topk_end_to_end() {
        use crate::expr::AggValue;

        let tmp = std::env::temp_dir().join("immutabledb_phase4_e2e");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let data_dir = tmp.join("db");
        let csv_path = tmp.join("hits_strings.csv");

        // 12 rows split across 3 segments (target_segment_rows = 4) with DIFFERENT
        // per-segment dictionaries so cross-segment dictionary remapping is exercised!
        let csv = "\
id,flag,color,lang,model,score
1,A,bk,en,iPhone 14,100
2,N,wh,en,Pixel 8,250
3,A,bk,fr,Galaxy S24,180
4,R,rd,de,iPhone 15,310
5,A,gr,es,Galaxy S24,90
6,N,bk,en,iPhone 14,420
7,R,wh,en,Xiaomi 14,150
8,A,bk,fr,Pixel 8,380
9,N,rd,de,iPhone 15,220
10,A,wh,en,Galaxy A55,500
11,R,bk,es,iPhone 14,275
12,A,gr,en,Pixel 7,195
";
        fs::write(&csv_path, csv).unwrap();

        let cfg = EngineConfig {
            target_segment_rows: 4,
            enable_cuda: false,
            ..EngineConfig::default()
        };
        let mut cat = Catalog::open(data_dir.clone(), cfg.clone()).unwrap();

        // Unbounded TEXT must be rejected explicitly.
        let text_err = cat
            .execute_sql(
                "CREATE TABLE bad (id INT PRIMARY KEY, body TEXT)",
                Strategy::BsiWithCache,
            )
            .unwrap_err();
        assert!(text_err.contains("TEXT"));

        cat.execute_sql(
            "CREATE TABLE hits_str (\
                id INT PRIMARY KEY, \
                flag CHAR(1), \
                color CHAR(2), \
                lang CHAR(4), \
                model VARCHAR(64), \
                score INT\
            )",
            Strategy::BsiWithCache,
        )
        .unwrap();
        cat.execute_sql(
            &format!(
                "COPY hits_str FROM '{}' (FORMAT CSV, HEADER true)",
                csv_path.display()
            ),
            Strategy::BsiWithCache,
        )
        .unwrap();
        cat.execute_sql("OPTIMIZE hits_str", Strategy::BsiWithCache)
            .unwrap();

        // Verify durable reload of .seg files containing DictString & CHAR(N) columns!
        drop(cat);
        let mut cat = Catalog::open(data_dir.clone(), cfg).unwrap();

        // 1. CHAR(N) equality, IN, prefix LIKE, and MIN/MAX
        let CatalogResponse::Query(r_char) = cat
            .execute_sql(
                "SELECT flag, COUNT(*), SUM(score), MIN(color), MAX(color) \
                 FROM hits_str WHERE flag IN ('A', 'R') GROUP BY flag ORDER BY flag ASC",
                Strategy::BsiWithCache,
            )
            .unwrap()
        else {
            panic!("expected query");
        };
        // A: rows 1(100,bk), 3(180,bk), 5(90,gr), 8(380,bk), 10(500,wh), 12(195,gr) -> cnt=6, sum=1445, min=bk, max=wh
        // R: rows 4(310,rd), 7(150,wh), 11(275,bk) -> cnt=3, sum=735, min=bk, max=wh
        assert_eq!(r_char.rows.len(), 2);
        assert_eq!(
            r_char.rows[0],
            vec![
                AggValue::Str("A".into()),
                AggValue::Int(6),
                AggValue::Int(1445),
                AggValue::Str("bk".into()),
                AggValue::Str("wh".into()),
            ]
        );
        assert_eq!(
            r_char.rows[1],
            vec![
                AggValue::Str("R".into()),
                AggValue::Int(3),
                AggValue::Int(735),
                AggValue::Str("bk".into()),
                AggValue::Str("wh".into()),
            ]
        );

        // 2. Dictionary-encoded VARCHAR: GROUP BY across 3 segments with distinct dictionaries
        let CatalogResponse::Query(r_dict_gb) = cat
            .execute_sql(
                "SELECT model, COUNT(*) AS cnt, SUM(score) AS total \
                 FROM hits_str GROUP BY model ORDER BY cnt DESC, model ASC LIMIT 4",
                Strategy::BsiWithCache,
            )
            .unwrap()
        else {
            panic!("expected query");
        };
        // iPhone 14: 3 (100+420+275=795)
        // Galaxy S24: 2 (180+90=270), Pixel 8: 2 (250+380=630), iPhone 15: 2 (310+220=530)
        assert_eq!(r_dict_gb.rows[0], vec![AggValue::Str("iPhone 14".into()), AggValue::Int(3), AggValue::Int(795)]);
        assert_eq!(r_dict_gb.rows[1], vec![AggValue::Str("Galaxy S24".into()), AggValue::Int(2), AggValue::Int(270)]);
        assert_eq!(r_dict_gb.rows[2], vec![AggValue::Str("Pixel 8".into()), AggValue::Int(2), AggValue::Int(630)]);
        assert_eq!(r_dict_gb.rows[3], vec![AggValue::Str("iPhone 15".into()), AggValue::Int(2), AggValue::Int(530)]);

        // 3. VARCHAR prefix LIKE 'iPhone%', NOT LIKE 'iPhone%', and MIN/MAX(model)
        let CatalogResponse::Query(r_like) = cat
            .execute_sql(
                "SELECT COUNT(*), MIN(model), MAX(model) FROM hits_str WHERE model LIKE 'iPhone%'",
                Strategy::BsiWithCache,
            )
            .unwrap()
        else {
            panic!("expected query");
        };
        assert_eq!(
            r_like.rows[0],
            vec![
                AggValue::Int(5),
                AggValue::Str("iPhone 14".into()),
                AggValue::Str("iPhone 15".into()),
            ]
        );

        let CatalogResponse::Query(r_not_like) = cat
            .execute_sql(
                "SELECT COUNT(*) FROM hits_str WHERE model NOT LIKE 'iPhone%'",
                Strategy::BsiWithCache,
            )
            .unwrap()
        else {
            panic!("expected query");
        };
        assert_eq!(r_not_like.rows[0], vec![AggValue::Int(7)]);

        // Arbitrary substring LIKE '%Phone%' must be rejected
        let sub_err = cat
            .execute_sql(
                "SELECT COUNT(*) FROM hits_str WHERE model LIKE '%Phone%'",
                Strategy::BsiWithCache,
            )
            .unwrap_err();
        assert!(sub_err.contains("prefix LIKE"));

        // 4. CASE WHEN (searched + simple on CHAR(1)) in SUM and GROUP BY
        let CatalogResponse::Query(r_case) = cat
            .execute_sql(
                "SELECT \
                    CASE WHEN score >= 300 THEN 1 ELSE 0 END AS high_tier, \
                    COUNT(*), \
                    SUM(CASE flag WHEN 'A' THEN score ELSE 0 END) AS a_score \
                 FROM hits_str \
                 GROUP BY CASE WHEN score >= 300 THEN 1 ELSE 0 END \
                 ORDER BY high_tier ASC",
                Strategy::BsiWithCache,
            )
            .unwrap()
        else {
            panic!("expected query");
        };
        // score < 300 (tier 0): ids 1(A,100), 2(N,250), 3(A,180), 5(A,90), 7(R,150), 9(N,220), 11(R,275), 12(A,195) -> cnt=8, a_score=565
        // score >= 300 (tier 1): ids 4(R,310), 6(N,420), 8(A,380), 10(A,500) -> cnt=4, a_score=880
        assert_eq!(
            r_case.rows,
            vec![
                vec![AggValue::Int(0), AggValue::Int(8), AggValue::Int(565)],
                vec![AggValue::Int(1), AggValue::Int(4), AggValue::Int(880)],
            ]
        );

        // 5. Bounded Top-K ORDER BY ... LIMIT N OFFSET M across 3 segments
        let CatalogResponse::Query(r_topk) = cat
            .execute_sql(
                "SELECT id, flag, model, score \
                 FROM hits_str \
                 ORDER BY score DESC, id ASC \
                 LIMIT 3 OFFSET 1",
                Strategy::BsiWithCache,
            )
            .unwrap()
        else {
            panic!("expected query");
        };
        // Sorted by score DESC: 10(500), 6(420), 8(380), 4(310), 11(275)...
        // OFFSET 1 LIMIT 3 -> 6(420), 8(380), 4(310)
        assert_eq!(
            r_topk.rows,
            vec![
                vec![AggValue::Int(6), AggValue::Str("N".into()), AggValue::Str("iPhone 14".into()), AggValue::Int(420)],
                vec![AggValue::Int(8), AggValue::Str("A".into()), AggValue::Str("Pixel 8".into()), AggValue::Int(380)],
                vec![AggValue::Int(4), AggValue::Str("R".into()), AggValue::Str("iPhone 15".into()), AggValue::Int(310)],
            ]
        );

        let _ = fs::remove_dir_all(&tmp);
    }
}

use crate::backend::Strategy;
use crate::engine::{EngineConfig, ImmutableDb, OptimizeReport, SqlResponse};
use crate::persist::{
    read_json_optional, write_json_atomic, PersistedCatalog, PersistedTableMeta, StagingWal,
    TablePersistence, DEFAULT_WAL_SEGMENT_BYTES,
};
use crate::sql::{
    parse_catalog_sql, CatalogStatement, CopyFromSpec, ExecutionTier, PreparedQuery, SqlQueryResult,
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
    CopiedCsv {
        table: String,
        path: String,
        rows_staged: usize,
        pending_total: usize,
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
}

#[derive(Debug, Clone)]
pub struct TableSummary {
    pub name: String,
    pub rows: usize,
    pub segments: usize,
    pub pending_mutations: usize,
    pub manifest_version: u64,
}

/// Multi-table SQL catalog owning named `ImmutableDb` instances with zero
/// hardcoded schemas or datasets. Supports both pure in-memory mode (`Catalog::new`)
/// and durable `--data-dir` mode (`Catalog::open`, ADR-0011).
pub struct Catalog {
    default_config: EngineConfig,
    data_dir: Option<PathBuf>,
    wal: Option<Arc<StagingWal>>,
    next_partition_id: u16,
    partition_ids: BTreeMap<String, u16>,
    tables: BTreeMap<String, ImmutableDb>,
    prepared: Mutex<BTreeMap<String, (String, PreparedQuery)>>,
}

impl Catalog {
    pub fn new(default_config: EngineConfig) -> Self {
        Self {
            default_config,
            data_dir: None,
            wal: None,
            next_partition_id: 1,
            partition_ids: BTreeMap::new(),
            tables: BTreeMap::new(),
            prepared: Mutex::new(BTreeMap::new()),
        }
    }

    /// Open (or initialize) a durable `Catalog` in `data_dir` (ADR-0011):
    /// reloads `catalog.json`, compiled `.seg` files, and replays un-optimized `pwal` records.
    pub fn open(data_dir: PathBuf, default_config: EngineConfig) -> Result<Self, String> {
        fs::create_dir_all(&data_dir)
            .map_err(|e| format!("failed to create data_dir {:?}: {e}", data_dir))?;
        let wal = Arc::new(StagingWal::open(
            data_dir.join("wal"),
            DEFAULT_WAL_SEGMENT_BYTES,
        )?);
        let catalog_path = data_dir.join("catalog.json");

        let mut cat = Self {
            default_config: default_config.clone(),
            data_dir: Some(data_dir.clone()),
            wal: Some(Arc::clone(&wal)),
            next_partition_id: 1,
            partition_ids: BTreeMap::new(),
            tables: BTreeMap::new(),
            prepared: Mutex::new(BTreeMap::new()),
        };

        if let Some(pc) = read_json_optional::<PersistedCatalog>(&catalog_path)? {
            cat.next_partition_id = pc.next_partition_id.max(1);
            for meta in pc.tables {
                let key = meta.name.to_ascii_lowercase();
                let persist = TablePersistence::new(
                    &data_dir,
                    &key,
                    WalPartitionId(meta.partition_id),
                    Arc::clone(&wal),
                )?;
                let db = ImmutableDb::open_persistent(
                    meta.schema,
                    default_config.clone(),
                    persist,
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

    pub fn table_summaries(&self) -> Vec<TableSummary> {
        self.tables
            .iter()
            .map(|(name, db)| {
                let m = db.manifest();
                TableSummary {
                    name: name.clone(),
                    rows: m.total_rows(),
                    segments: m.segments.len(),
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
            let db = ImmutableDb::open_persistent(schema, self.default_config.clone(), persist)?;
            self.partition_ids.insert(key.clone(), pid);
            db
        } else {
            ImmutableDb::new(schema, self.default_config.clone())?
        };

        self.tables.insert(key, db);
        self.persist_catalog_json()?;
        Ok(())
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
                Ok(CatalogResponse::DroppedTable { name })
            }
            CatalogStatement::ShowTables => Ok(CatalogResponse::Tables(self.table_summaries())),
            CatalogStatement::DescribeTable { name } => {
                let db = self.get_table(&name)?;
                Ok(CatalogResponse::Schema {
                    table: name,
                    schema: db.schema().clone(),
                })
            }
            CatalogStatement::CopyFrom(spec) => {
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
            CatalogStatement::Optimize { table } => {
                let table_name = self.resolve_table_name(table.as_deref())?;
                let db = self.get_table(&table_name)?;
                let report = db.optimize()?;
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
            ColumnType::U8 => ColumnBuffer::U8(Vec::new()),
            ColumnType::U16 => ColumnBuffer::U16(Vec::new()),
            ColumnType::U32 => ColumnBuffer::U32(Vec::new()),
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
                    let x: u8 = field.parse().map_err(|_| {
                        format!(
                            "invalid u8 '{}' at row {}, col '{}'",
                            field,
                            num_rows + 1,
                            schema.columns[schema_i].name
                        )
                    })?;
                    if schema_i == pk_idx {
                        min_pk = min_pk.min(x as u64);
                        max_pk = max_pk.max(x as u64);
                    }
                    v.push(x);
                }
                ColumnBuffer::U16(v) => {
                    let x: u16 = field.parse().map_err(|_| {
                        format!(
                            "invalid u16 '{}' at row {}, col '{}'",
                            field,
                            num_rows + 1,
                            schema.columns[schema_i].name
                        )
                    })?;
                    if schema_i == pk_idx {
                        min_pk = min_pk.min(x as u64);
                        max_pk = max_pk.max(x as u64);
                    }
                    v.push(x);
                }
                ColumnBuffer::U32(v) => {
                    let x: u32 = field.parse().map_err(|_| {
                        format!(
                            "invalid u32 '{}' at row {}, col '{}'",
                            field,
                            num_rows + 1,
                            schema.columns[schema_i].name
                        )
                    })?;
                    if schema_i == pk_idx {
                        min_pk = min_pk.min(x as u64);
                        max_pk = max_pk.max(x as u64);
                    }
                    v.push(x);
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
}

use clap::Parser;
use immutabledb::backend::Strategy;
use immutabledb::cache::CachePolicy;
use immutabledb::catalog::{Catalog, CatalogResponse};
use immutabledb::engine::EngineConfig;
use rustyline::{DefaultEditor, error::ReadlineError};
use std::fs;
use std::io::{self, IsTerminal, Write};
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(
    name = "immutabledb-sql",
    about = "immutabledb SQL REPL & script runner — CREATE TABLE, COPY FROM CSV, OPTIMIZE, Two-Tier SQL"
)]
struct Args {
    /// Optional durable database directory (persists catalog, segments, manifests, and pwal).
    #[arg(long)]
    data_dir: Option<PathBuf>,

    /// Target rows per compiled immutable segment during OPTIMIZE.
    #[arg(long, default_value_t = 1_000_000)]
    segment_rows: usize,

    /// VRAM budget in MB for GPU-resident segments.
    #[arg(long, default_value_t = 4096)]
    vram_budget_mb: usize,

    /// Disable CUDA even when compiled with `--features cuda`.
    #[arg(long, default_value_t = false)]
    cpu_only: bool,

    /// Optional SQL script file to execute on startup (before entering REPL, or alone with --batch).
    #[arg(short = 'f', long)]
    file: Option<PathBuf>,

    /// Optional semicolon-separated SQL statements to execute non-interactively and exit.
    #[arg(short = 'e', long)]
    exec: Option<String>,

    /// Number of warm benchmark iterations to run for each SELECT / EXECUTE query (1 = single run).
    #[arg(long, default_value_t = 1)]
    iters: usize,

    /// Optional sleep duration in milliseconds before each warm benchmark iteration
    /// (e.g., 250-500 ms to measure interactive wake-up latency instead of tight-loop throughput).
    #[arg(long, default_value_t = 0)]
    pause_ms: u64,
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn format_bytes(bytes: usize) -> String {
    const MIB: f64 = 1024.0 * 1024.0;
    const KIB: f64 = 1024.0;
    if bytes as f64 >= MIB {
        format!("{:.2} MiB", bytes as f64 / MIB)
    } else if bytes as f64 >= KIB {
        format!("{:.1} KiB", bytes as f64 / KIB)
    } else {
        format!("{bytes} B")
    }
}

fn run_statement(catalog: &mut Catalog, sql: &str, iters: usize, pause_ms: u64) {
    let t_cold = std::time::Instant::now();
    match catalog.execute_sql(sql, Strategy::BsiWithCache) {
        Ok(CatalogResponse::CreatedTable {
            name,
            columns,
            primary_key,
        }) => {
            println!("Created table '{name}' ({columns} columns, primary_key='{primary_key}')\n");
        }
        Ok(CatalogResponse::DroppedTable { name }) => {
            println!("Dropped table '{name}'\n");
        }
        Ok(CatalogResponse::Tables(list)) => {
            if list.is_empty() {
                println!("(no tables — use CREATE TABLE ...)\n");
            } else {
                println!(
                    " {:<20} | {:>12} | {:>10} | {:<8} | {:>11} | {:>10} | {:>8}",
                    "table", "rows", "vram/segs", "priority", "vram", "pending", "manifest"
                );
                println!("----------------------+--------------+------------+----------+-------------+------------+----------");
                for t in list {
                    println!(
                        " {:<20} | {:>12} | {:>10} | {:<8} | {:>11} | {:>10} | {:>8}",
                        t.name,
                        t.rows,
                        format!("{}/{}", t.vram_segments, t.segments),
                        t.vram_priority,
                        format_bytes(t.vram_bytes),
                        t.pending_mutations,
                        format!("v{}", t.manifest_version)
                    );
                }
                println!();
            }
        }
        Ok(CatalogResponse::Schema { table, schema }) => {
            println!("Table '{table}' (PRIMARY KEY: {}):", schema.primary_key);
            println!(" {:<20} | {:<10} | {:<5}", "column", "type", "bsi");
            println!("----------------------+------------+------");
            for c in &schema.columns {
                println!(" {:<20} | {:<10?} | {:<5}", c.name, c.col_type, c.build_bsi);
            }
            println!();
        }
        Ok(CatalogResponse::ParquetSchema(info)) => {
            println!(
                "Parquet '{}' ({} rows, {} row groups, {}/{} columns supported):",
                info.path,
                info.num_rows,
                info.num_row_groups,
                info.supported_column_count(),
                info.columns.len()
            );
            println!(
                " {:<28} | {:<24} | {:<16} | status",
                "column", "parquet_type", "immutabledb_type"
            );
            println!(
                "------------------------------+--------------------------+------------------+----------------------------------"
            );
            for c in &info.columns {
                let (imm_type, status) = if c.supported {
                    (c.sql_type_label.as_str(), "supported")
                } else {
                    ("-", c.sql_type_label.as_str())
                };
                println!(
                    " {:<28} | {:<24} | {:<16} | {}",
                    c.name, c.parquet_type, imm_type, status
                );
            }
            println!();
        }
        Ok(CatalogResponse::CopiedCsv {
            table,
            path,
            rows_staged,
            pending_total,
            load_ms,
        }) => {
            println!(
                "Staged {rows_staged} rows from '{path}' into '{table}' in {load_ms:.2} ms (pending={pending_total}; run OPTIMIZE {table}; to publish)\n"
            );
        }
        Ok(CatalogResponse::CopiedParquet {
            table,
            path,
            rows_loaded,
            segments_created,
            manifest_version,
            load_ms,
        }) => {
            println!(
                "Loaded {rows_loaded} rows from '{path}' into '{table}' ({segments_created} segment(s), manifest=v{manifest_version}) in {load_ms:.2} ms\n"
            );
        }
        Ok(CatalogResponse::Query(res)) => {
            let cold_wall_ms = t_cold.elapsed().as_secs_f64() * 1e3;
            print!("{}", res.format_table());
            println!(
                "({} rows | {} | manifest=v{} | pruned={}/{} | gpu={} cpu={} | hits={} misses={} | jit_compiled={} | {:.3} ms)",
                res.rows.len(),
                res.tier,
                res.manifest_version,
                res.pruned_segments,
                res.total_segments,
                res.gpu_segments,
                res.cpu_segments,
                res.cache_hits,
                res.cache_misses,
                res.jit_compiled,
                res.exec_ms
            );
            if iters > 1 {
                let mut warm_wall = Vec::with_capacity(iters);
                let mut last_hits = res.cache_hits;
                let mut last_misses = res.cache_misses;
                let mut last_gpu = res.gpu_segments;
                let mut last_cpu = res.cpu_segments;
                let pause = (pause_ms > 0).then(|| std::time::Duration::from_millis(pause_ms));
                for _ in 0..iters {
                    if let Some(d) = pause {
                        std::thread::sleep(d);
                    }
                    let t0 = std::time::Instant::now();
                    match catalog.execute_sql(sql, Strategy::BsiWithCache) {
                        Ok(CatalogResponse::Query(r)) => {
                            let dt = t0.elapsed().as_secs_f64() * 1e3;
                            debug_assert_eq!(r.rows, res.rows, "warm query result mismatch");
                            warm_wall.push(dt);
                            last_hits = r.cache_hits;
                            last_misses = r.cache_misses;
                            last_gpu = r.gpu_segments;
                            last_cpu = r.cpu_segments;
                        }
                        Ok(_) => {}
                        Err(e) => {
                            eprintln!("Error during warm iteration: {e}\n");
                            return;
                        }
                    }
                }
                warm_wall.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let min_ms = warm_wall.first().copied().unwrap_or(0.0);
                let p50 = percentile(&warm_wall, 0.50);
                let p95 = percentile(&warm_wall, 0.95);
                let p99 = percentile(&warm_wall, 0.99);
                if pause_ms > 0 {
                    println!(
                        "  [bench {} warm iters, pause={}ms] cold={:.3} ms | min={:.3} ms | p50={:.3} ms | p95={:.3} ms | p99={:.3} ms | gpu={} cpu={} | warm_hits={} warm_misses={}\n",
                        iters, pause_ms, cold_wall_ms, min_ms, p50, p95, p99, last_gpu, last_cpu, last_hits, last_misses
                    );
                } else {
                    println!(
                        "  [bench {} warm iters] cold={:.3} ms | min={:.3} ms | p50={:.3} ms | p95={:.3} ms | p99={:.3} ms | gpu={} cpu={} | warm_hits={} warm_misses={}\n",
                        iters, cold_wall_ms, min_ms, p50, p95, p99, last_gpu, last_cpu, last_hits, last_misses
                    );
                }
            } else {
                println!();
            }
        }
        Ok(CatalogResponse::Staged {
            table,
            kind,
            count,
            pending_total,
        }) => {
            println!(
                "Staged {count} {kind}(s) into '{table}' (pending={pending_total}; run OPTIMIZE {table}; to publish)\n"
            );
        }
        Ok(CatalogResponse::Optimized { table, report }) => {
            println!(
                "OPTIMIZE '{table}' complete -> manifest v{} (applied={}, untouched={}, retired={}, created={}, prewarmed_preds={}, compile={:.2} ms, total={:.2} ms)\n",
                report.manifest_version,
                report.mutations_applied,
                report.untouched_segments,
                report.retired_segments,
                report.created_segments,
                report.prewarmed_predicates,
                report.compile_ms,
                report.total_ms
            );
        }
        Ok(CatalogResponse::Prepared {
            name,
            table,
            tier,
            kernels_compiled,
            compile_ms,
        }) => {
            println!(
                "Prepared '{name}' on '{table}' | {tier} | kernels_compiled={kernels_compiled} | prepare={compile_ms:.3} ms\n"
            );
        }
        Ok(CatalogResponse::SetVramPriority {
            table,
            priority,
            rebalance,
        }) => {
            println!(
                "Set VRAM priority of '{table}' -> {priority} (promoted={} segs / {}, demoted={} segs / {})\n",
                rebalance.promoted_segments,
                format_bytes(rebalance.promoted_bytes),
                rebalance.demoted_segments,
                format_bytes(rebalance.demoted_bytes)
            );
        }
        Ok(CatalogResponse::VramStatus(status)) => {
            println!(
                "Catalog VRAM: used={} / budget={} (available={})",
                format_bytes(status.used_bytes),
                format_bytes(status.budget_bytes),
                format_bytes(status.available_bytes)
            );
            if status.tables.is_empty() {
                println!("(no tables)\n");
            } else {
                println!(
                    " {:<20} | {:<8} | {:>10} | {:>11}",
                    "table", "priority", "vram/segs", "vram"
                );
                println!("----------------------+----------+------------+-------------");
                for t in status.tables {
                    println!(
                        " {:<20} | {:<8} | {:>10} | {:>11}",
                        t.name,
                        t.vram_priority,
                        format!("{}/{}", t.vram_segments, t.segments),
                        format_bytes(t.vram_bytes)
                    );
                }
                println!();
            }
        }
        Ok(CatalogResponse::RebalancedVram(rebalance)) => {
            println!(
                "VRAM rebalance complete (promoted={} segs / {}, demoted={} segs / {})\n",
                rebalance.promoted_segments,
                format_bytes(rebalance.promoted_bytes),
                rebalance.demoted_segments,
                format_bytes(rebalance.demoted_bytes)
            );
        }
        Err(e) => {
            eprintln!("Error: {e}\n");
        }
    }
}

fn strip_sql_line_comments(stmt: &str) -> String {
    stmt.lines()
        .filter(|line| !line.trim_start().starts_with("--"))
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .to_string()
}

fn run_script(catalog: &mut Catalog, script: &str, echo: bool, iters: usize, pause_ms: u64) {
    for stmt in script.split(';') {
        let s = strip_sql_line_comments(stmt);
        if s.is_empty() {
            continue;
        }
        if echo {
            println!("> {s};");
        }
        run_statement(catalog, &s, iters, pause_ms);
    }
}

fn main() -> Result<(), String> {
    let args = Args::parse();
    let config = EngineConfig {
        target_segment_rows: args.segment_rows.max(1),
        vram_budget_bytes: args.vram_budget_mb * 1024 * 1024,
        promotion_heat_threshold: 2,
        top_k_prewarm: 8,
        cache_policy: CachePolicy::default(),
        enable_cuda: !args.cpu_only,
        cuda_device: 0,
        cold_dir: None,
        ..EngineConfig::default()
    };

    let mut catalog = match &args.data_dir {
        Some(dir) => {
            let cat = Catalog::open(dir.clone(), config)?;
            let tables = cat.table_summaries();
            println!(
                "Opened durable database at '{}' ({} table(s) loaded)",
                dir.display(),
                tables.len()
            );
            for t in &tables {
                println!(
                    "  - {}: {} rows, {}/{} vram segs ({}, priority={}), manifest v{}, {} pending WAL mutation(s)",
                    t.name,
                    t.rows,
                    t.vram_segments,
                    t.segments,
                    format_bytes(t.vram_bytes),
                    t.vram_priority,
                    t.manifest_version,
                    t.pending_mutations
                );
            }
            cat
        }
        None => Catalog::new(config),
    };

    let iters = args.iters.max(1);
    let pause_ms = args.pause_ms;

    if let Some(path) = &args.file {
        let contents =
            fs::read_to_string(path).map_err(|e| format!("failed to read {:?}: {e}", path))?;
        run_script(&mut catalog, &contents, true, iters, pause_ms);
        if args.exec.is_none() {
            return Ok(());
        }
    }

    if let Some(script) = &args.exec {
        run_script(&mut catalog, script, true, iters, pause_ms);
        return Ok(());
    }

    println!("immutabledb SQL engine (segment_rows={}, vram_budget={} MB)", args.segment_rows, args.vram_budget_mb);
    println!("Type SQL statements ending with ';' (or 'quit' to exit).");
    println!("Quick start:");
    println!("  CREATE TABLE customers (id INT PRIMARY KEY, age TINYINT, state UTINYINT, income INT, married BOOLEAN, owns_house BOOLEAN);");
    println!("  COPY customers FROM 'customers.csv' (FORMAT CSV, HEADER true);");
    println!("  OPTIMIZE customers;");
    println!("  SELECT state, COUNT(*), SUM(income) FROM customers WHERE age >= 30 GROUP BY state ORDER BY state;\n");

    let stdin = io::stdin();
    let mut editor = if stdin.is_terminal() && io::stdout().is_terminal() {
        Some(DefaultEditor::new().map_err(|e| e.to_string())?)
    } else {
        None
    };
    let mut buf = String::new();
    loop {
        let prompt = if buf.is_empty() {
            "immutabledb> "
        } else {
            "          -> "
        };

        let line = if let Some(editor) = &mut editor {
            match editor.readline(prompt) {
                Ok(line) => line,
                Err(ReadlineError::Eof) => break,
                Err(ReadlineError::Interrupted) => {
                    buf.clear();
                    continue;
                }
                Err(e) => return Err(e.to_string()),
            }
        } else {
            print!("{prompt}");
            io::stdout().flush().ok();
            let mut line = String::new();
            if stdin.read_line(&mut line).map_err(|e| e.to_string())? == 0 {
                break;
            }
            line
        };
        let trimmed = line.trim();
        if buf.is_empty()
            && (trimmed.eq_ignore_ascii_case("quit")
                || trimmed.eq_ignore_ascii_case("exit")
                || trimmed == "\\q")
        {
            break;
        }
        if let Some(editor) = &mut editor {
            editor
                .add_history_entry(trimmed)
                .map_err(|e| e.to_string())?;
        }
        buf.push_str(trimmed);
        buf.push(' ');
        if trimmed.ends_with(';') {
            run_script(&mut catalog, &buf, false, iters, pause_ms);
            buf.clear();
        }
    }
    Ok(())
}

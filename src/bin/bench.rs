use clap::{Parser, ValueEnum};
use immutabledb::backend::cpu::CpuBackend;
#[cfg(feature = "cuda")]
use immutabledb::backend::cuda::CudaBackend;
use immutabledb::backend::{ExecutionBackend, Strategy};
use immutabledb::cache::CachePolicy;
use immutabledb::datagen::{export_customers_csv, generate_customers_segment, BuildOptions};
use immutabledb::query::{col, Aggregation, Filter, Query};
use immutabledb::segment::Segment;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum BackendArg {
    Cpu,
    Cuda,
    Both,
}

#[derive(Parser, Debug)]
#[command(name = "immutabledb-bench", about = "Benchmark immutabledb execution strategies")]
struct Args {
    /// Number of synthetic customer rows to generate (ignored if --load-segment is set).
    #[arg(long, default_value_t = 1_000_000)]
    rows: usize,

    /// Number of timed warm iterations per (query, strategy).
    #[arg(long, default_value_t = 10)]
    iters: usize,

    /// Execution backend to benchmark.
    #[arg(long, value_enum, default_value_t = BackendArg::Cpu)]
    backend: BackendArg,

    /// Predicate bitmap cache budget in MB.
    #[arg(long, default_value_t = 1024)]
    cache_mb: usize,

    /// Save the compiled binary segment to this path.
    #[arg(long)]
    save_segment: Option<PathBuf>,

    /// Load a previously saved binary segment instead of generating one.
    #[arg(long)]
    load_segment: Option<PathBuf>,

    /// Export dataset to CSV for DuckDB comparison (`scripts/bench_duckdb.py`).
    #[arg(long)]
    export_csv: Option<PathBuf>,

    /// Skip building Bit-Sliced Indexes.
    #[arg(long, default_value_t = false)]
    no_bsi: bool,

    /// Skip building precomputed per-value state equality bitmaps.
    #[arg(long, default_value_t = false)]
    no_state_eq: bool,
}

fn benchmark_queries() -> Vec<Query> {
    vec![
        Query::new(
            "q1_bool_eq_cnt",
            Filter::and(vec![
                col("married").is_true(),
                col("owns_house").is_true(),
                col("state").eq(5),
            ]),
            Aggregation::Count,
        ),
        Query::new(
            "q2_age_bool_cnt",
            Filter::and(vec![
                col("age").gte(30),
                col("married").is_true(),
                col("owns_house").is_true(),
            ]),
            Aggregation::Count,
        ),
        Query::new(
            "q3_age_bool_sum",
            Filter::and(vec![
                col("age").gte(30),
                col("married").is_true(),
                col("owns_house").is_true(),
            ]),
            Aggregation::Sum("income".into()),
        ),
        Query::new(
            "q4_inc_50pct_sum",
            col("income").gte(500_000),
            Aggregation::Sum("income".into()),
        ),
        Query::new(
            "q5_sparse_01pct_sum",
            Filter::and(vec![
                col("income").gte(990_000),
                col("age").gte(60),
                col("married").is_true(),
                col("owns_house").is_true(),
            ]),
            Aggregation::Sum("income".into()),
        ),
        Query::new(
            "q6_between_sum",
            Filter::and(vec![
                col("age").between(30, 59),
                col("married").is_true(),
                col("owns_house").is_true(),
            ]),
            Aggregation::Sum("income".into()),
        ),
    ]
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn run_suite<B: ExecutionBackend>(
    backend: &mut B,
    segment: Arc<Segment>,
    queries: &[Query],
    iters: usize,
    strategies: &[Strategy],
    expected: Option<&[u64]>,
) -> Vec<u64> {
    let t_load = Instant::now();
    let resident = backend
        .load_segment(segment)
        .expect("failed to load segment into backend");
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    println!(
        "\n=== Backend: {} (load_segment: {:.2} ms) ===",
        backend.name(),
        load_ms
    );
    println!(
        "{:<20} {:<15} {:>10} {:>10} {:>10} {:>10} {:>16}",
        "Query", "Strategy", "Cold (ms)", "p50 (ms)", "p99 (ms)", "Eff GB/s", "Result"
    );
    println!("{}", "-".repeat(97));

    let mut baselines = Vec::with_capacity(queries.len());

    for (qi, q) in queries.iter().enumerate() {
        let mut query_baseline: Option<u64> = expected.map(|e| e[qi]);

        for &strat in strategies {
            backend.clear_cache();

            let t_cold = Instant::now();
            let cold_res = match backend.execute(&resident, q, strat) {
                Ok(r) => r,
                Err(e) => {
                    println!("{:<20} {:<15} SKIPPED ({})", q.name, strat, e);
                    continue;
                }
            };
            let cold_ms = t_cold.elapsed().as_secs_f64() * 1e3;

            if let Some(exp) = query_baseline {
                assert_eq!(
                    cold_res.value, exp,
                    "result mismatch on backend={} query={} strategy={}",
                    backend.name(),
                    q.name,
                    strat
                );
            } else {
                query_baseline = Some(cold_res.value);
            }

            let mut warm_times_ms = Vec::with_capacity(iters);
            let mut last_bytes = cold_res.bytes_accessed;
            for _ in 0..iters {
                let t0 = Instant::now();
                let r = backend
                    .execute(&resident, q, strat)
                    .expect("warm execute failed");
                let dt_ms = t0.elapsed().as_secs_f64() * 1e3;
                assert_eq!(r.value, query_baseline.unwrap());
                warm_times_ms.push(dt_ms);
                last_bytes = r.bytes_accessed;
            }
            warm_times_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let p50 = percentile(&warm_times_ms, 0.50);
            let p99 = percentile(&warm_times_ms, 0.99);
            let gb_per_s = if p50 > 0.0 {
                (last_bytes as f64 / 1e9) / (p50 / 1e3)
            } else {
                0.0
            };

            println!(
                "{:<20} {:<15} {:>10.3} {:>10.3} {:>10.3} {:>10.1} {:>16}",
                q.name,
                strat.to_string(),
                cold_ms,
                p50,
                p99,
                gb_per_s,
                cold_res.value
            );
        }
        baselines.push(query_baseline.unwrap_or(0));
    }

    baselines
}

fn main() {
    let args = Args::parse();

    let seg = if let Some(path) = &args.load_segment {
        let t0 = Instant::now();
        let s = Segment::load(path).expect("failed to load segment");
        println!(
            "Loaded segment ({} rows) from {} in {:.2} ms",
            s.num_rows,
            path.display(),
            t0.elapsed().as_secs_f64() * 1e3
        );
        Arc::new(s)
    } else {
        let t0 = Instant::now();
        let opts = BuildOptions {
            build_bsi: !args.no_bsi,
            build_state_eq_bitmaps: !args.no_state_eq,
            ..Default::default()
        };
        let s = generate_customers_segment(args.rows, opts);
        println!(
            "Built synthetic segment ({} rows) in {:.2} ms",
            s.num_rows,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Arc::new(s)
    };

    let mb = seg.memory_breakdown();
    println!(
        "Segment memory: raw={:.1} MB, bsi={:.1} MB, state_eq={:.1} MB, total={:.1} MB",
        mb.raw_bytes as f64 / (1024.0 * 1024.0),
        mb.bsi_bytes as f64 / (1024.0 * 1024.0),
        mb.eq_bitmap_bytes as f64 / (1024.0 * 1024.0),
        mb.total_bytes as f64 / (1024.0 * 1024.0),
    );

    if let Some(path) = &args.save_segment {
        let t0 = Instant::now();
        seg.save(path).expect("failed to save segment");
        println!(
            "Saved segment to {} in {:.2} ms",
            path.display(),
            t0.elapsed().as_secs_f64() * 1e3
        );
    }

    if let Some(path) = &args.export_csv {
        let t0 = Instant::now();
        export_customers_csv(&seg, path).expect("failed to export CSV");
        println!(
            "Exported CSV to {} in {:.2} ms",
            path.display(),
            t0.elapsed().as_secs_f64() * 1e3
        );
    }

    let queries = benchmark_queries();
    let strategies: Vec<Strategy> = if args.no_bsi {
        vec![
            Strategy::RawFusedScan,
            Strategy::FusedScanPersistCache,
            Strategy::CachedBitmaps,
        ]
    } else {
        Strategy::ALL.to_vec()
    };

    let policy = CachePolicy {
        max_bytes: args.cache_mb * 1024 * 1024,
        min_hits_to_admit: 1,
    };

    match args.backend {
        BackendArg::Cpu => {
            let mut cpu = CpuBackend::new(policy);
            run_suite(&mut cpu, seg, &queries, args.iters, &strategies, None);
        }
        BackendArg::Cuda => {
            #[cfg(feature = "cuda")]
            {
                let mut cuda = CudaBackend::new(0, policy).expect("CUDA init failed");
                run_suite(&mut cuda, seg, &queries, args.iters, &strategies, None);
            }
            #[cfg(not(feature = "cuda"))]
            {
                eprintln!("Error: built without `--features cuda`. Rebuild with `cargo run --release --features cuda --bin immutabledb-bench -- --backend cuda`");
                std::process::exit(1);
            }
        }
        BackendArg::Both => {
            let mut cpu = CpuBackend::new(policy);
            let cpu_expected =
                run_suite(&mut cpu, Arc::clone(&seg), &queries, args.iters, &strategies, None);
            #[cfg(feature = "cuda")]
            {
                let mut cuda = CudaBackend::new(0, policy).expect("CUDA init failed");
                run_suite(
                    &mut cuda,
                    seg,
                    &queries,
                    args.iters,
                    &strategies,
                    Some(&cpu_expected),
                );
                println!("\nBit-exact verification: CUDA matched CPU across all queries & strategies.");
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = cpu_expected;
                eprintln!("\nNote: CUDA backend not compiled in (rebuild with `--features cuda`).");
            }
        }
    }
}

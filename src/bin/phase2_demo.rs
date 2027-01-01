use clap::Parser;
use immutabledb::backend::Strategy;
use immutabledb::cache::CachePolicy;
use immutabledb::engine::{EngineConfig, ImmutableDb, ResidencyTier};
use immutabledb::query::{col, Aggregation, Filter, Query};
use immutabledb::storage::{ColumnSpec, Row, ScalarValue, TableSchema};

#[derive(Parser, Debug)]
#[command(
    name = "immutabledb-phase2",
    about = "Phase 2 demo: staged mutations, manual OPTIMIZE, zone-map pruning, and hybrid GPU/CPU execution"
)]
struct Args {
    /// Total rows across initial segments.
    #[arg(long, default_value_t = 400_000)]
    rows: usize,

    /// Number of initial immutable segments.
    #[arg(long, default_value_t = 4)]
    segments: usize,

    /// VRAM budget in MB (set smaller than total dataset to test hybrid GPU+CPU spilling).
    #[arg(long, default_value_t = 2048)]
    vram_budget_mb: usize,

    /// Disable CUDA even when compiled with `--features cuda`.
    #[arg(long, default_value_t = false)]
    cpu_only: bool,
}

fn customers_schema() -> TableSchema {
    TableSchema::new(
        "id",
        vec![
            ColumnSpec::u32("id", true),
            ColumnSpec::u8("age", true, false),
            ColumnSpec::u32("income", true),
            ColumnSpec::bool("married"),
            ColumnSpec::bool("owns_house"),
        ],
    )
    .expect("valid schema")
}

fn make_row(id: u32, age: u8, income: u32, married: bool, owns_house: bool) -> Row {
    Row::new(vec![
        ScalarValue::U32(id),
        ScalarValue::U8(age),
        ScalarValue::U32(income),
        ScalarValue::Bool(married),
        ScalarValue::Bool(owns_house),
    ])
}

fn main() -> Result<(), String> {
    let args = Args::parse();
    let rows_per_seg = (args.rows / args.segments.max(1)).max(1);

    let config = EngineConfig {
        target_segment_rows: rows_per_seg,
        vram_budget_bytes: args.vram_budget_mb * 1024 * 1024,
        promotion_heat_threshold: 2,
        top_k_prewarm: 8,
        cache_policy: CachePolicy::default(),
        enable_cuda: !args.cpu_only,
        cuda_device: 0,
        cold_dir: None,
        ..EngineConfig::default()
    };

    let db = ImmutableDb::new(customers_schema(), config)?;
    println!(
        "Initialized ImmutableDb Phase 2 (cuda_active={}, target_segment_rows={}, vram_budget={} MB)",
        db.cuda_active(),
        rows_per_seg,
        args.vram_budget_mb
    );

    // 1. Stage initial rows partitioned into disjoint age bands per segment so zone maps prune cleanly.
    //    Segment s gets age in [20 + s*15 .. 34 + s*15].
    for s in 0..args.segments {
        let age_base = (20 + s * 15).min(80) as u8;
        for j in 0..rows_per_seg {
            let id = (s * rows_per_seg + j) as u32;
            let age = age_base + (j % 15) as u8;
            let income = 30_000 + ((id % 100) * 1_000);
            let married = (id % 3) != 0;
            let owns_house = (id % 2) == 0;
            db.insert(make_row(id, age, income, married, owns_house))?;
        }
    }
    println!(
        "\n[1] Staged {} initial INSERTs (pending_mutations={})",
        args.segments * rows_per_seg,
        db.pending_mutations()
    );

    // Verify queries before OPTIMIZE read only published manifest (empty).
    let q_all = Query::new(
        "all_married_sum",
        Filter::and(vec![col("age").gte(20), col("married").is_true()]),
        Aggregation::Sum("income".into()),
    );
    let pre = db.query(&q_all, Strategy::BsiWithCache)?;
    println!(
        "    Query before OPTIMIZE: value={} (manifest v{}, segments={}) -> staged writes invisible as required by ADR-0009",
        pre.value, pre.manifest_version, pre.total_segments
    );

    // 2. First manual OPTIMIZE compiles and publishes immutable BSI segments.
    let opt1 = db.optimize()?;
    println!(
        "\n[2] First OPTIMIZE -> manifest v{}: applied={}, created={} segments, compile={:.2} ms, upload+prewarm={:.2} ms, total={:.2} ms",
        opt1.manifest_version,
        opt1.mutations_applied,
        opt1.created_segments,
        opt1.compile_ms,
        opt1.upload_and_prewarm_ms,
        opt1.total_ms
    );

    let m1 = db.manifest();
    let vram_segs = m1
        .segments
        .iter()
        .filter(|s| s.tier == ResidencyTier::Vram)
        .count();
    let ram_segs = m1
        .segments
        .iter()
        .filter(|s| s.tier == ResidencyTier::HostRam)
        .count();
    println!("    Residency: {} VRAM segments, {} Host-RAM segments", vram_segs, ram_segs);

    // 3. Run full-span hybrid query (cold then warm) and zone-map-pruned query.
    let r_cold = db.query(&q_all, Strategy::BsiWithCache)?;
    let r_warm = db.query(&q_all, Strategy::BsiWithCache)?;
    println!(
        "\n[3] Full-span query (all_married_sum):\n    cold: value={} | {:.3} ms | gpu={} cpu={} pruned={} | hits={} misses={}\n    warm: value={} | {:.3} ms | gpu={} cpu={} pruned={} | hits={} misses={}",
        r_cold.value,
        r_cold.elapsed_ms,
        r_cold.gpu_segments,
        r_cold.cpu_segments,
        r_cold.pruned_segments,
        r_cold.cache_hits,
        r_cold.cache_misses,
        r_warm.value,
        r_warm.elapsed_ms,
        r_warm.gpu_segments,
        r_warm.cpu_segments,
        r_warm.pruned_segments,
        r_warm.cache_hits,
        r_warm.cache_misses
    );

    let q_pruned = Query::new(
        "top_age_band_sum",
        Filter::and(vec![col("age").gte(65), col("owns_house").is_true()]),
        Aggregation::Sum("income".into()),
    );
    let r_pruned = db.query(&q_pruned, Strategy::BsiWithCache)?;
    println!(
        "    Zone-map pruned query (age >= 65 AND owns_house): value={} | {:.3} ms | total={} pruned={} scanned={}",
        r_pruned.value,
        r_pruned.elapsed_ms,
        r_pruned.total_segments,
        r_pruned.pruned_segments,
        r_pruned.gpu_segments + r_pruned.cpu_segments
    );

    // 4. Stage UPDATE + DELETE targeting ONLY the last segment, plus new INSERTs.
    let last_seg_start = ((args.segments - 1) * rows_per_seg) as u32;
    db.update(make_row(last_seg_start, 70, 999_999, true, true))?;
    db.delete((last_seg_start + 1) as u64);
    db.insert(make_row(
        (args.segments * rows_per_seg) as u32,
        75,
        500_000,
        true,
        true,
    ))?;

    let r_still_old = db.query(&q_all, Strategy::BsiWithCache)?;
    println!(
        "\n[4] Staged 1 UPDATE + 1 DELETE (in last segment) + 1 INSERT (pending={})",
        db.pending_mutations()
    );
    println!(
        "    Live query BEFORE OPTIMIZE: value={} (unchanged: {})",
        r_still_old.value,
        r_still_old.value == r_warm.value
    );

    // 5. Second OPTIMIZE: untouched segments stay intact; affected segment rebuilt + pre-warmed!
    let opt2 = db.optimize()?;
    println!(
        "\n[5] Second OPTIMIZE -> manifest v{}: untouched={}, retired={}, created={}, prewarmed_preds={}, total={:.2} ms",
        opt2.manifest_version,
        opt2.untouched_segments,
        opt2.retired_segments,
        opt2.created_segments,
        opt2.prewarmed_predicates,
        opt2.total_ms
    );

    let r_post_opt = db.query(&q_all, Strategy::BsiWithCache)?;
    println!(
        "    First query AFTER OPTIMIZE: value={} (delta={:+}) | {:.3} ms | cache_hits={} cache_misses={}",
        r_post_opt.value,
        r_post_opt.value as i64 - r_warm.value as i64,
        r_post_opt.elapsed_ms,
        r_post_opt.cache_hits,
        r_post_opt.cache_misses
    );

    // 6. Heat-based promotion check (moves hot Host-RAM segments into VRAM when CUDA is active).
    let promo = db.promote_hot_segments()?;
    println!(
        "\n[6] Heat-based promotion check: promoted={}, evicted_to_ram={}, manifest v{}",
        promo.promoted_segments, promo.evicted_to_ram, promo.manifest_version
    );

    Ok(())
}

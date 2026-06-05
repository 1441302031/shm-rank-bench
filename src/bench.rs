//! 排行榜分段锁 vs 全局锁 — 可配置压测
//!
//! 用法:
//!   cargo run --release -- --players 1000000 --writers 8 --readers 8 --duration 15 --topk 100
//!
//! 预期在 Intel 265K (20C/48GB) 上可跑到 1000万+ 玩家, 32线程并发

use shm_rank_bench::{SegmentedRanking, GlobalLockRanking};
use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

// ─── 可配置参数（命令行覆盖）────────────────────
struct Config {
    total_players: u64,    // 模拟玩家总数
    writers: usize,        // 写线程数
    readers: usize,        // 读线程数
    duration_secs: u64,    // 每轮压测时长
    warmup_secs: u64,      // 预热时长
    top_k: usize,          // Top-K 查询数
    score_range: u64,      // 分数范围
}

impl Default for Config {
    fn default() -> Self {
        Self {
            total_players: 1_000_000,
            writers: 8,
            readers: 8,
            duration_secs: 15,
            warmup_secs: 3,
            top_k: 100,
            score_range: 100_000,
        }
    }
}

// ─── 指标 ────────────────────────────────────────
#[derive(Default)]
struct Metrics {
    writes: AtomicU64,
    reads: AtomicU64,
    write_latency_ns: AtomicU64,
    read_latency_ns: AtomicU64,
    write_latency_max: AtomicU64,
    read_latency_max: AtomicU64,
}

impl Metrics {
    fn record_write(&self, ns: u64) {
        self.writes.fetch_add(1, Ordering::Relaxed);
        self.write_latency_ns.fetch_add(ns, Ordering::Relaxed);
        let mut cur = self.write_latency_max.load(Ordering::Relaxed);
        while ns > cur {
            match self.write_latency_max.compare_exchange_weak(cur, ns, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => break,
                Err(v) => cur = v,
            }
        }
    }

    fn record_read(&self, ns: u64) {
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.read_latency_ns.fetch_add(ns, Ordering::Relaxed);
        let mut cur = self.read_latency_max.load(Ordering::Relaxed);
        while ns > cur {
            match self.read_latency_max.compare_exchange_weak(cur, ns, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => break,
                Err(v) => cur = v,
            }
        }
    }

    fn report(&self, elapsed: Duration, label: &str) -> BenchReport {
        let w = self.writes.load(Ordering::Relaxed);
        let r = self.reads.load(Ordering::Relaxed);
        let wl = self.write_latency_ns.load(Ordering::Relaxed);
        let rl = self.read_latency_ns.load(Ordering::Relaxed);
        let wmax = self.write_latency_max.load(Ordering::Relaxed) as f64 / 1000.0;
        let rmax = self.read_latency_max.load(Ordering::Relaxed) as f64 / 1000.0;

        let secs = elapsed.as_secs_f64();
        BenchReport {
            label: label.to_string(),
            write_qps: w as f64 / secs,
            read_qps: r as f64 / secs,
            total_qps: (w + r) as f64 / secs,
            avg_write_us: if w > 0 { wl as f64 / w as f64 / 1000.0 } else { 0.0 },
            avg_read_us: if r > 0 { rl as f64 / r as f64 / 1000.0 } else { 0.0 },
            max_write_us: wmax,
            max_read_us: rmax,
            total_writes: w,
            total_reads: r,
        }
    }
}

struct BenchReport {
    label: String,
    write_qps: f64,
    read_qps: f64,
    total_qps: f64,
    avg_write_us: f64,
    avg_read_us: f64,
    max_write_us: f64,
    max_read_us: f64,
    total_writes: u64,
    total_reads: u64,
}

impl BenchReport {
    fn print(&self, prev: Option<&BenchReport>) {
        println!();
        println!("  ┌─────────────────────────────────────────────────────┐");
        println!("  │ {:51} │", self.label);
        println!("  ├──────────────┬──────────────┬──────────────┬─────────┤");
        println!("  │   写入 QPS   │   读取 QPS   │   总 QPS     │ 总操作数 │");
        println!("  ├──────────────┼──────────────┼──────────────┼─────────┤");
        println!("  │ {:>12.0} │ {:>12.0} │ {:>12.0} │ {:>7} │",
                 self.write_qps, self.read_qps, self.total_qps,
                 self.total_writes + self.total_reads);
        println!("  └──────────────┴──────────────┴──────────────┴─────────┘");
        println!("  ⏱️  写延迟 — avg: {:>8.2} μs | max: {:>8.2} μs", self.avg_write_us, self.max_write_us);
        println!("  ⏱️  读延迟 — avg: {:>8.2} μs | max: {:>8.2} μs", self.avg_read_us, self.max_read_us);

        if let Some(p) = prev {
            let speedup = p.total_qps as f64 / self.total_qps.max(1.0);
            let w_speedup = p.write_qps as f64 / self.write_qps.max(1.0);
            println!("  📈 对比上一轮: 总 QPS {:.1}x | 写 QPS {:.1}x",
                     if speedup > 1.0 { speedup } else { 1.0 / speedup.max(0.001) },
                     if w_speedup > 1.0 { w_speedup } else { 1.0 / w_speedup.max(0.001) });
        }
    }

    fn to_json(&self) -> String {
        format!(r#"{{"label":"{}","write_qps":{:.0},"read_qps":{:.0},"total_qps":{:.0},"avg_write_us":{:.2},"avg_read_us":{:.2},"max_write_us":{:.2},"max_read_us":{:.2},"total_writes":{},"total_reads":{}}}"#,
                self.label, self.write_qps, self.read_qps, self.total_qps,
                self.avg_write_us, self.avg_read_us, self.max_write_us, self.max_read_us,
                self.total_writes, self.total_reads)
    }
}

// ─── 工作线程 ────────────────────────────────────
fn spawn_workers<F: FnOnce() + Send + 'static>(
    count: usize, label: &str, factory: impl Fn(usize) -> F,
) -> Vec<std::thread::JoinHandle<()>> {
    (0..count).map(|i| {
        let f = factory(i);
        std::thread::Builder::new()
            .name(format!("{label}-{i}"))
            .spawn(f)
            .unwrap()
    }).collect()
}

// ─── 压测编排 ────────────────────────────────────
fn run_bench<F>(
    label: &str, cfg: &Config,
    build: impl Fn() -> F,
    run_fn: impl Fn(Arc<F>, Arc<Metrics>, Duration, u64, bool) + Send + Sync + 'static,
) -> BenchReport
where F: Send + Sync + 'static
{
    println!("\n  ═══ {label} ═══");

    let ranking = Arc::new(build());
    let run_fn = Arc::new(run_fn);

    // 预热
    let warmup = Duration::from_secs(cfg.warmup_secs);
    {
        let r = ranking.clone();
        let m = Arc::new(Metrics::default());
        let run = run_fn.clone();
        let mut handles = vec![];
        for i in 0..cfg.writers {
            let rr = r.clone(); let mm = m.clone(); let rf = run.clone();
            handles.push(std::thread::spawn(move || rf(rr, mm, warmup, i as u64 * 1000, true)));
        }
        for i in 0..cfg.readers {
            let rr = r.clone(); let mm = m.clone(); let rf = run.clone();
            handles.push(std::thread::spawn(move || rf(rr, mm, warmup, i as u64 * 1000 + 500, false)));
        }
        for h in handles { h.join().unwrap(); }
    }

    // 正式
    let metrics = Arc::new(Metrics::default());
    let bench_dur = Duration::from_secs(cfg.duration_secs);
    let t0 = Instant::now();

    let r = ranking.clone();
    let m = metrics.clone();
    let run = run_fn.clone();
    let mut handles = vec![];
    for i in 0..cfg.writers {
        let rr = r.clone(); let mm = m.clone(); let rf = run.clone();
        handles.push(std::thread::spawn(move || rf(rr, mm, bench_dur, i as u64 * 1000, true)));
    }
    for i in 0..cfg.readers {
        let rr = r.clone(); let mm = m.clone(); let rf = run.clone();
        handles.push(std::thread::spawn(move || rf(rr, mm, bench_dur, i as u64 * 1000 + 500, false)));
    }
    for h in handles { h.join().unwrap(); }

    metrics.report(t0.elapsed(), label)
}

fn writer_job(ranking: &SegmentedRanking, metrics: &Metrics, duration: Duration, seed: u64, total_players: u64, score_range: u64) {
    let mut rng = StdRng::seed_from_u64(seed);
    let deadline = Instant::now() + duration;
    while Instant::now() < deadline {
        let pid = rng.gen_range(1..=total_players);
        let score = rng.gen_range(0..score_range);
        let t0 = Instant::now();
        ranking.update_score(pid, score);
        metrics.record_write(t0.elapsed().as_nanos() as u64);
    }
}

fn reader_job(ranking: &SegmentedRanking, metrics: &Metrics, duration: Duration, seed: u64, total_players: u64, top_k: usize) {
    let mut rng = StdRng::seed_from_u64(seed);
    let deadline = Instant::now() + duration;
    while Instant::now() < deadline {
        let t0 = Instant::now();
        if rng.gen_ratio(7, 10) {
            let pid = rng.gen_range(1..=total_players);
            let _ = ranking.get_rank(pid);
        } else {
            let _ = ranking.get_top_k(top_k);
        }
        metrics.record_read(t0.elapsed().as_nanos() as u64);
    }
}

fn writer_global(ranking: &GlobalLockRanking, metrics: &Metrics, duration: Duration, seed: u64, total_players: u64, score_range: u64) {
    let mut rng = StdRng::seed_from_u64(seed);
    let deadline = Instant::now() + duration;
    while Instant::now() < deadline {
        let pid = rng.gen_range(1..=total_players);
        let score = rng.gen_range(0..score_range);
        let t0 = Instant::now();
        ranking.update_score(pid, score);
        metrics.record_write(t0.elapsed().as_nanos() as u64);
    }
}

fn reader_global(ranking: &GlobalLockRanking, metrics: &Metrics, duration: Duration, seed: u64, total_players: u64, top_k: usize) {
    let mut rng = StdRng::seed_from_u64(seed);
    let deadline = Instant::now() + duration;
    while Instant::now() < deadline {
        let t0 = Instant::now();
        if rng.gen_ratio(7, 10) {
            let pid = rng.gen_range(1..=total_players);
            let _ = ranking.get_rank(pid);
        } else {
            let _ = ranking.get_top_k(top_k);
        }
        metrics.record_read(t0.elapsed().as_nanos() as u64);
    }
}

// ─── main ────────────────────────────────────────
fn main() {
    let mut cfg = Config::default();

    // 命令行解析
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--players"  => { cfg.total_players = args[i+1].parse().unwrap(); i += 2; }
            "--writers"  => { cfg.writers = args[i+1].parse().unwrap(); i += 2; }
            "--readers"  => { cfg.readers = args[i+1].parse().unwrap(); i += 2; }
            "--duration" => { cfg.duration_secs = args[i+1].parse().unwrap(); i += 2; }
            "--warmup"   => { cfg.warmup_secs = args[i+1].parse().unwrap(); i += 2; }
            "--topk"     => { cfg.top_k = args[i+1].parse().unwrap(); i += 2; }
            "--range"    => { cfg.score_range = args[i+1].parse().unwrap(); i += 2; }
            _ => { eprintln!("Unknown arg: {}", args[i]); i += 1; }
        }
    }

    let cpu_count = std::thread::available_parallelism()
        .map(|n| n.get()).unwrap_or(1);

    println!("╔══════════════════════════════════════════════════════════╗");
    println!("║  排行榜 分段锁 vs 全局锁 压测                            ║");
    println!("╠══════════════════════════════════════════════════════════╣");
    println!("║  CPU 核心: {:>4}    内存: 宿主机器                       ║", cpu_count);
    println!("║  玩家总数: {:>10}     分数范围: 0-{:>10}              ║",
             cfg.total_players, cfg.score_range);
    println!("║  写线程: {:>4}   读线程: {:>4}   Top-K: {:>4}            ║",
             cfg.writers, cfg.readers, cfg.top_k);
    println!("║  预热: {:>4}s      压测: {:>4}s                          ║",
             cfg.warmup_secs, cfg.duration_secs);
    println!("╚══════════════════════════════════════════════════════════╝");

    let mut reports: Vec<BenchReport> = vec![];

    // 测试矩阵
    let test_cases = vec![
        ("分段锁·轻载", cfg.writers.min(4), cfg.readers.min(4)),
        ("分段锁·中载", cfg.writers, cfg.readers),
        ("分段锁·重载", (cfg.writers * 2).min(cpu_count), (cfg.readers * 2).min(cpu_count)),
    ];

    for (label, writers, readers) in &test_cases {
        let w = *writers;
        let r = *readers;
        let report = run_bench(
            &format!("{label} · {w}W+{r}R"), &cfg,
            || SegmentedRanking::new(),
            move |rank, metrics, dur, seed, is_writer| {
                if is_writer {
                    writer_job(&rank, &metrics, dur, seed, cfg.total_players, cfg.score_range);
                } else {
                    reader_job(&rank, &metrics, dur, seed, cfg.total_players, cfg.top_k);
                }
            },
        );
        report.print(reports.last());
        reports.push(report);
    }

    // 全局锁对比
    let report_global = run_bench(
        &format!("全局锁 · {}W+{}R", cfg.writers, cfg.readers), &cfg,
        || GlobalLockRanking::new(),
        move |rank, metrics, dur, seed, is_writer| {
            if is_writer {
                writer_global(&rank, &metrics, dur, seed, cfg.total_players, cfg.score_range);
            } else {
                reader_global(&rank, &metrics, dur, seed, cfg.total_players, cfg.top_k);
            }
        },
    );
    report_global.print(reports.last());
    reports.push(report_global);

    // JSON 输出（方便解析）
    println!("\n  📋 JSON 结果:");
    println!("  [{}]", reports.iter().map(|r| r.to_json()).collect::<Vec<_>>().join(",\n   "));

    println!("\n═══════════════════════════════════════════════════");
    println!("  ✅ 完成。在你的 265K 上试试:");
    println!("     cargo run --release -- --players 10000000 --writers 16 --readers 16 --duration 30");
    println!("═══════════════════════════════════════════════════");
}

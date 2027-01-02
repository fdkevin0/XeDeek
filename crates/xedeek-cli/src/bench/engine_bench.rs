//! Direct-engine `xedeek bench` runner: salted cold/warm prompts, `--depth` KV sweeps,
//! warmup/repetitions stats, speculative + ITL metrics, peak DRM/RSS memory, and provenance.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use xedeek_engine::OpProfileReport;
use xedeek_gpu::D2dBandwidthReport;
use xedeek_runtime::sampler::SamplingParams;
use xedeek_runtime::telemetry::{round_metric, HardwareCostMetrics};
use xedeek_server::{GenMetrics, GenerateRequest, PromptCachePlan};

use crate::bench::provenance::BenchProvenance;
use crate::bench::stats::{
    salted_prompt_ids, CacheMode, MetricSummary, PeakMemoryMetrics, ProcMemoryMonitor,
};
use crate::cli::BenchArgs;
#[cfg(test)]
use crate::qualify::memory::MemoryProbeFn;
use crate::traits::ManagedEngine;

/// Canonical JSON schema version emitted by `xedeek bench`.
pub const BENCH_SCHEMA_VERSION: u32 = 2;

#[derive(Debug, Clone, Default)]
pub struct BenchConfig {
    pub prefill_lengths: Vec<usize>,
    pub decode_steps: Vec<usize>,
    pub depth_lengths: Vec<usize>,
    pub decode_prompt_len: usize,
    pub warmup: usize,
    pub repetitions: usize,
    pub cache_mode: CacheMode,
    pub seed: u64,
    pub eos_id: i32,
    pub verify_golden: bool,
    pub profile_ops: bool,
    pub profile_verify_ms: Vec<usize>,
    pub d2d_bandwidth: Option<D2dBandwidthReport>,
    pub model_name: String,
    pub provenance: BenchProvenance,
    pub track_process_memory: bool,
}

/// Parses comma-separated speculative verify batch sizes (`2..=8`) from `XEDEEK_PROFILE_VERIFY_M`.
#[must_use]
pub fn parse_profile_verify_ms(raw: Option<&str>) -> Vec<usize> {
    let mut out = Vec::new();
    let Some(s) = raw else {
        return out;
    };
    for part in s.split(',') {
        if let Ok(m) = part.trim().parse::<usize>() {
            if (2..=xedeek_engine::MAX_VERIFY_M).contains(&m) && !out.contains(&m) {
                out.push(m);
            }
        }
    }
    out
}

impl BenchConfig {
    #[must_use]
    pub fn from_args(args: &BenchArgs, max_ctx: usize, eos_id: i32) -> Self {
        let effective_ctx = if max_ctx > 0 { max_ctx } else { 32_768 };
        let model_name = args.model.clone().unwrap_or_default();
        let profile_verify_ms =
            parse_profile_verify_ms(std::env::var("XEDEEK_PROFILE_VERIFY_M").ok().as_deref());
        Self {
            prefill_lengths: args.effective_prefill(),
            decode_steps: args.effective_gen(),
            depth_lengths: args.effective_depth().to_vec(),
            decode_prompt_len: 512.min(effective_ctx.saturating_sub(256).max(32)),
            warmup: args.warmup,
            repetitions: args.repetitions.max(1),
            cache_mode: args.cache_mode,
            seed: args.seed,
            eos_id,
            verify_golden: args.verify_golden,
            profile_ops: args.profile_ops,
            profile_verify_ms,
            d2d_bandwidth: None,
            provenance: BenchProvenance {
                xedeek_version: crate::XEDEEK_VERSION.to_owned(),
                model_id: model_name.clone(),
                max_ctx: effective_ctx,
                cache_mode: args.cache_mode,
                ..BenchProvenance::default()
            },
            model_name,
            track_process_memory: !args.mock_engine,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct WaterfallMs {
    pub route_wait_ms: f64,
    pub cpu_cold_ms: f64,
    pub host_ram_gb_s: f64,
    pub draft_ms: f64,
    pub lm_head_ms: f64,
    pub commit_ms: f64,
    /// Residual decode telemetry bucket (`decode_ms - accounted_buckets`), not pure CPU submit overhead.
    pub submit_gap_ms: f64,
}

impl WaterfallMs {
    pub(crate) fn from_metrics(m: &GenMetrics) -> Self {
        Self {
            route_wait_ms: m.route_wait_ms,
            cpu_cold_ms: m.cpu_cold_ms,
            host_ram_gb_s: m.host_ram_gb_s,
            draft_ms: m.draft_ms,
            lm_head_ms: m.lm_head_ms,
            commit_ms: m.commit_ms,
            submit_gap_ms: m.submit_gap_ms,
        }
    }

    fn mean_of(items: &[Self]) -> Self {
        if items.is_empty() {
            return Self::default();
        }
        let inv = 1.0 / (items.len() as f64);
        let avg = |f: fn(&Self) -> f64| round_metric(items.iter().map(f).sum::<f64>() * inv, 4);
        Self {
            route_wait_ms: avg(|w| w.route_wait_ms),
            cpu_cold_ms: avg(|w| w.cpu_cold_ms),
            host_ram_gb_s: avg(|w| w.host_ram_gb_s),
            draft_ms: avg(|w| w.draft_ms),
            lm_head_ms: avg(|w| w.lm_head_ms),
            commit_ms: avg(|w| w.commit_ms),
            submit_gap_ms: avg(|w| w.submit_gap_ms),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct PerTokenBytes {
    pub nvme_read_bytes: f64,
    pub nvme_write_bytes: f64,
    pub ddr5_read_bytes: f64,
    pub pcie_h2d_bytes: f64,
    pub pcie_d2h_bytes: f64,
    pub vram_read_bytes: f64,
    pub gpu_joules: f64,
}

impl PerTokenBytes {
    pub(crate) fn from_hw(hw: &HardwareCostMetrics, tokens: usize) -> Self {
        let d = tokens.max(1) as f64;
        Self {
            nvme_read_bytes: hw.nvme_read_bytes as f64 / d,
            nvme_write_bytes: hw.nvme_write_bytes as f64 / d,
            ddr5_read_bytes: hw.ddr5_read_bytes as f64 / d,
            pcie_h2d_bytes: hw.pcie_h2d_bytes as f64 / d,
            pcie_d2h_bytes: hw.pcie_d2h_bytes as f64 / d,
            vram_read_bytes: hw.vram_read_bytes as f64 / d,
            gpu_joules: hw.gpu_joules / d,
        }
    }

    fn mean_of(items: &[Self]) -> Self {
        if items.is_empty() {
            return Self::default();
        }
        let inv = 1.0 / (items.len() as f64);
        let avg = |f: fn(&Self) -> f64| items.iter().map(f).sum::<f64>() * inv;
        Self {
            nvme_read_bytes: avg(|x| x.nvme_read_bytes),
            nvme_write_bytes: avg(|x| x.nvme_write_bytes),
            ddr5_read_bytes: avg(|x| x.ddr5_read_bytes),
            pcie_h2d_bytes: avg(|x| x.pcie_h2d_bytes),
            pcie_d2h_bytes: avg(|x| x.pcie_d2h_bytes),
            vram_read_bytes: avg(|x| x.vram_read_bytes),
            gpu_joules: avg(|x| x.gpu_joules),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PrefillBenchPoint {
    pub label: String,
    pub prompt_tokens: usize,
    pub cached_tokens: u64,
    pub repetitions: usize,
    pub prefill_ms: f64,
    pub prefill_ms_stats: MetricSummary,
    pub prefill_tok_s: f64,
    pub prefill_tok_s_stats: MetricSummary,
    pub wall_ms: f64,
    #[serde(default)]
    pub waterfall_ms: WaterfallMs,
    #[serde(default)]
    pub hw: HardwareCostMetrics,
    #[serde(default)]
    pub per_token_bytes: PerTokenBytes,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DecodeBenchPoint {
    pub label: String,
    pub depth: usize,
    pub prompt_tokens: usize,
    pub cached_tokens: u64,
    pub requested_tokens: usize,
    pub generated_tokens: usize,
    pub repetitions: usize,
    pub ttft_ms: f64,
    pub ttft_ms_stats: MetricSummary,
    pub decode_ms: f64,
    pub decode_tok_s: f64,
    pub decode_tok_s_stats: MetricSummary,
    pub tpot_ms: f64,
    pub tpot_ms_stats: MetricSummary,
    pub itl_p50_ms: f64,
    pub itl_p95_ms: f64,
    pub itl_ms_stats: MetricSummary,
    pub accept_rate: f64,
    pub avg_k: f64,
    pub tokens_per_step: f64,
    pub spec_proposed_tokens: u64,
    pub spec_accepted_tokens: u64,
    pub verify_rounds: usize,
    pub wall_ms: f64,
    #[serde(default)]
    pub waterfall_ms: WaterfallMs,
    #[serde(default)]
    pub hw: HardwareCostMetrics,
    #[serde(default)]
    pub per_token_bytes: PerTokenBytes,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BenchReport {
    pub schema_version: u32,
    pub model: String,
    pub mock_engine: bool,
    pub load_ms: f64,
    pub cpu_threads: u32,
    pub cache_mode: CacheMode,
    pub warmup: usize,
    pub repetitions: usize,
    pub provenance: BenchProvenance,
    pub prefill: Vec<PrefillBenchPoint>,
    pub decode: Vec<DecodeBenchPoint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_memory: Option<PeakMemoryMetrics>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub golden_tokens: Option<Vec<i32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub d2d_bandwidth: Option<D2dBandwidthReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub op_profile: Option<OpProfileReport>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub verify_op_profiles: Vec<OpProfileReport>,
}

impl BenchReport {
    pub fn write_json(&self, path: &Path) -> Result<()> {
        crate::write_pretty_json(self, path, "benchmark report")
    }
}

struct SingleRunOutcome {
    metrics: GenMetrics,
    ttft_ms: f64,
    wall_ms: f64,
    itl_ms: Vec<f64>,
}

async fn run_single_generate(
    engine: Arc<dyn ManagedEngine>,
    prompt_ids: Vec<i32>,
    max_tokens: usize,
    eos_id: i32,
) -> Result<SingleRunOutcome> {
    let req = GenerateRequest {
        prompt_ids,
        cache_plan: PromptCachePlan::default(),
        max_tokens,
        eos_id,
        stop_token_ids: Vec::new(),
        sampling: SamplingParams::greedy(),
        multimodal_inputs: Vec::new(),
    };
    let (tx, mut rx) = mpsc::channel(128);
    let start = Instant::now();
    let task =
        tokio::spawn(async move { engine.generate(req, tx, CancellationToken::new()).await });

    let (mut ttft_ms, mut last_tok_at, mut itl_ms) = (None, None, Vec::new());
    while let Some(batch) = rx.recv().await {
        if batch.tokens.is_empty() {
            continue;
        }
        let now = Instant::now();
        if let Some(prev) = last_tok_at {
            itl_ms.push(now.saturating_duration_since(prev).as_secs_f64() * 1000.0);
        } else {
            ttft_ms = Some(now.saturating_duration_since(start).as_secs_f64() * 1000.0);
        }
        last_tok_at = Some(now);
    }
    let metrics = task
        .await
        .context("benchmark generation task panicked")?
        .context("benchmark generation failed")?;
    let wall_ms = start.elapsed().as_secs_f64() * 1000.0;
    Ok(SingleRunOutcome {
        metrics,
        ttft_ms: ttft_ms.unwrap_or(wall_ms),
        wall_ms,
        itl_ms,
    })
}

/// Computes canonical decode throughput `(gen - 1) / decode_s` and TPOT `decode_ms / (gen - 1)`.
#[must_use]
pub fn compute_decode_rate_and_tpot(
    generated_tokens: usize,
    decode_ms: f64,
    fallback_tok_s: f64,
) -> (f64, f64) {
    let decode_tokens = generated_tokens.saturating_sub(1);
    if decode_tokens > 0 && decode_ms > 0.0 {
        let n = decode_tokens as f64;
        (n * 1000.0 / decode_ms, decode_ms / n)
    } else if fallback_tok_s > 0.0 {
        (fallback_tok_s, 1000.0 / fallback_tok_s)
    } else {
        (0.0, 0.0)
    }
}

pub async fn run_bench(
    engine: Arc<dyn ManagedEngine>,
    bench_cfg: &BenchConfig,
    cpu_threads: u32,
    mock_engine: bool,
) -> Result<BenchReport> {
    let monitor = bench_cfg.track_process_memory.then(|| {
        ProcMemoryMonitor::spawn_proc(
            std::process::id(),
            None,
            Duration::from_millis(250),
            PathBuf::from("/proc"),
        )
    });
    run_bench_inner(engine, bench_cfg, cpu_threads, mock_engine, monitor).await
}

#[cfg(test)]
pub async fn run_bench_with_memory_probe(
    engine: Arc<dyn ManagedEngine>,
    bench_cfg: &BenchConfig,
    cpu_threads: u32,
    mock_engine: bool,
    probe: MemoryProbeFn,
) -> Result<BenchReport> {
    let monitor = Some(ProcMemoryMonitor::spawn_with_probe(
        None,
        Duration::from_secs(60),
        probe,
    ));
    run_bench_inner(engine, bench_cfg, cpu_threads, mock_engine, monitor).await
}

async fn run_warmup(
    engine: &Arc<dyn ManagedEngine>,
    cfg: &BenchConfig,
    prompt_len: usize,
    point_salt: u64,
    max_tokens: usize,
) -> Result<()> {
    for w in 0..cfg.warmup {
        let ids = salted_prompt_ids(
            prompt_len,
            cfg.seed,
            point_salt,
            usize::MAX - w,
            cfg.cache_mode,
        );
        let _ = run_single_generate(Arc::clone(engine), ids, max_tokens, -1).await?;
    }
    Ok(())
}

async fn run_prefill_sweep(
    engine: &Arc<dyn ManagedEngine>,
    cfg: &BenchConfig,
    reps: usize,
    sweep_salt: &mut u64,
) -> Result<Vec<PrefillBenchPoint>> {
    let inv_reps = 1.0 / (reps as f64);
    let mut prefill = Vec::with_capacity(cfg.prefill_lengths.len());
    for &prompt_len in &cfg.prefill_lengths {
        let point_salt = *sweep_salt;
        *sweep_salt += 1;
        run_warmup(engine, cfg, prompt_len, point_salt, 1).await?;

        let (mut ms_s, mut tps_s, mut wall_s, mut wfs, mut ptbs) = (
            Vec::with_capacity(reps),
            Vec::with_capacity(reps),
            Vec::with_capacity(reps),
            Vec::with_capacity(reps),
            Vec::with_capacity(reps),
        );
        let (mut cached_sum, mut last_hw) = (0u64, HardwareCostMetrics::default());

        for rep in 0..reps {
            let ids = salted_prompt_ids(prompt_len, cfg.seed, point_salt, rep, cfg.cache_mode);
            let run = run_single_generate(Arc::clone(engine), ids, 1, -1).await?;
            let p_ms = if run.metrics.prefill_ms > 0.0 {
                run.metrics.prefill_ms
            } else {
                run.ttft_ms
            };
            ms_s.push(p_ms);
            tps_s.push(if p_ms > 0.0 {
                (prompt_len as f64) * 1000.0 / p_ms
            } else {
                0.0
            });
            wall_s.push(run.wall_ms);
            cached_sum = cached_sum.saturating_add(run.metrics.cached_tokens.max(0) as u64);
            wfs.push(WaterfallMs::from_metrics(&run.metrics));
            ptbs.push(PerTokenBytes::from_hw(&run.metrics.hw, prompt_len));
            last_hw = run.metrics.hw;
        }
        let prefill_ms_stats = MetricSummary::from_samples(&ms_s);
        let prefill_tok_s_stats = MetricSummary::from_samples(&tps_s);
        let wall_stats = MetricSummary::from_samples(&wall_s);
        prefill.push(PrefillBenchPoint {
            label: format!("pp{prompt_len}"),
            prompt_tokens: prompt_len,
            cached_tokens: (cached_sum as f64 * inv_reps).round() as u64,
            repetitions: reps,
            prefill_ms: prefill_ms_stats.mean,
            prefill_ms_stats,
            prefill_tok_s: prefill_tok_s_stats.mean,
            prefill_tok_s_stats,
            wall_ms: wall_stats.mean,
            waterfall_ms: WaterfallMs::mean_of(&wfs),
            hw: last_hw,
            per_token_bytes: PerTokenBytes::mean_of(&ptbs),
        });
    }
    Ok(prefill)
}

async fn run_decode_point(
    engine: &Arc<dyn ManagedEngine>,
    cfg: &BenchConfig,
    point_salt: u64,
    explicit_depth: Option<usize>,
    prompt_len: usize,
    steps: usize,
) -> Result<DecodeBenchPoint> {
    let reps = cfg.repetitions.max(1);
    let inv_reps = 1.0 / (reps as f64);
    run_warmup(engine, cfg, prompt_len, point_salt, steps).await?;

    let (mut ttfts, mut d_ms_s, mut d_tps_s, mut tpots, mut walls, mut itls) = (
        Vec::with_capacity(reps),
        Vec::with_capacity(reps),
        Vec::with_capacity(reps),
        Vec::with_capacity(reps),
        Vec::with_capacity(reps),
        Vec::new(),
    );
    let (mut wfs, mut ptbs) = (Vec::with_capacity(reps), Vec::with_capacity(reps));
    let (mut gen_sum, mut cached_sum, mut prop_tot, mut acc_tot, mut rounds_tot) =
        (0usize, 0u64, 0u64, 0u64, 0usize);
    let (mut ar_sum, mut k_sum, mut tps_sum, mut last_hw) =
        (0.0, 0.0, 0.0, HardwareCostMetrics::default());

    for rep in 0..reps {
        let ids = salted_prompt_ids(prompt_len, cfg.seed, point_salt, rep, cfg.cache_mode);
        let run = run_single_generate(Arc::clone(engine), ids, steps, -1).await?;
        let gen = run.metrics.generated.len();
        let d_ms = if run.metrics.decode_ms > 0.0 {
            run.metrics.decode_ms
        } else if run.metrics.prefill_ms > 0.0 {
            (run.wall_ms - run.metrics.prefill_ms).max(0.0)
        } else {
            (run.wall_ms - run.ttft_ms).max(0.0)
        };
        let (d_tps, tpot) = compute_decode_rate_and_tpot(gen, d_ms, run.metrics.tok_s);
        ttfts.push(run.ttft_ms);
        d_ms_s.push(d_ms);
        d_tps_s.push(d_tps);
        tpots.push(tpot);
        walls.push(run.wall_ms);
        itls.extend_from_slice(&run.itl_ms);
        gen_sum += gen;
        cached_sum += run.metrics.cached_tokens.max(0) as u64;
        ar_sum += run.metrics.accept_rate;
        k_sum += run.metrics.avg_k;
        tps_sum += run.metrics.tokens_per_step;
        prop_tot += run.metrics.spec_proposed_tokens;
        acc_tot += run.metrics.spec_accepted_tokens;
        rounds_tot += run.metrics.verify_rounds;
        wfs.push(WaterfallMs::from_metrics(&run.metrics));
        ptbs.push(PerTokenBytes::from_hw(&run.metrics.hw, gen));
        last_hw = run.metrics.hw;
    }

    let ttft_ms_stats = MetricSummary::from_samples(&ttfts);
    let decode_ms_stats = MetricSummary::from_samples(&d_ms_s);
    let decode_tok_s_stats = MetricSummary::from_samples(&d_tps_s);
    let tpot_ms_stats = MetricSummary::from_samples(&tpots);
    let itl_ms_stats = MetricSummary::from_samples(&itls);
    let wall_stats = MetricSummary::from_samples(&walls);
    let accept_rate = if prop_tot > 0 {
        round_metric(acc_tot as f64 / prop_tot as f64, 4)
    } else {
        round_metric(ar_sum * inv_reps, 4)
    };
    Ok(DecodeBenchPoint {
        label: match explicit_depth {
            Some(d) => format!("tg{steps}@d{d}"),
            None => format!("tg{steps}"),
        },
        depth: explicit_depth.unwrap_or(prompt_len),
        prompt_tokens: prompt_len,
        cached_tokens: (cached_sum as f64 * inv_reps).round() as u64,
        requested_tokens: steps,
        generated_tokens: (gen_sum as f64 * inv_reps).round() as usize,
        repetitions: reps,
        ttft_ms: ttft_ms_stats.mean,
        ttft_ms_stats,
        decode_ms: decode_ms_stats.mean,
        decode_tok_s: decode_tok_s_stats.mean,
        decode_tok_s_stats,
        tpot_ms: tpot_ms_stats.mean,
        tpot_ms_stats,
        itl_p50_ms: itl_ms_stats.p50,
        itl_p95_ms: itl_ms_stats.p95,
        itl_ms_stats,
        accept_rate,
        avg_k: round_metric(k_sum * inv_reps, 3),
        tokens_per_step: round_metric(tps_sum * inv_reps, 3),
        spec_proposed_tokens: prop_tot,
        spec_accepted_tokens: acc_tot,
        verify_rounds: rounds_tot,
        wall_ms: wall_stats.mean,
        waterfall_ms: WaterfallMs::mean_of(&wfs),
        hw: last_hw,
        per_token_bytes: PerTokenBytes::mean_of(&ptbs),
    })
}

async fn run_decode_sweep(
    engine: &Arc<dyn ManagedEngine>,
    cfg: &BenchConfig,
    sweep_salt: &mut u64,
) -> Result<Vec<DecodeBenchPoint>> {
    let depth_schedule: Vec<(Option<usize>, usize)> = if cfg.depth_lengths.is_empty() {
        vec![(None, cfg.decode_prompt_len.max(1))]
    } else {
        cfg.depth_lengths
            .iter()
            .map(|&d| (Some(d), d.max(1)))
            .collect()
    };

    let mut decode = Vec::with_capacity(depth_schedule.len() * cfg.decode_steps.len());
    for &(explicit_depth, prompt_len) in &depth_schedule {
        for &steps in &cfg.decode_steps {
            let point_salt = *sweep_salt;
            *sweep_salt += 1;
            decode.push(
                run_decode_point(engine, cfg, point_salt, explicit_depth, prompt_len, steps)
                    .await?,
            );
        }
    }
    Ok(decode)
}

async fn run_bench_inner(
    engine: Arc<dyn ManagedEngine>,
    cfg: &BenchConfig,
    cpu_threads: u32,
    mock_engine: bool,
    memory_monitor: Option<ProcMemoryMonitor>,
) -> Result<BenchReport> {
    let reps = cfg.repetitions.max(1);
    let mut sweep_salt = 1u64;
    let prefill = run_prefill_sweep(&engine, cfg, reps, &mut sweep_salt).await?;
    let decode = run_decode_sweep(&engine, cfg, &mut sweep_salt).await?;

    let golden_tokens = if cfg.verify_golden {
        let ids = salted_prompt_ids(8, cfg.seed, 0, 0, CacheMode::Warm);
        Some(
            run_single_generate(Arc::clone(&engine), ids, 16, cfg.eos_id)
                .await?
                .metrics
                .generated,
        )
    } else {
        None
    };

    let (op_profile, verify_op_profiles) = if cfg.profile_ops {
        let ids = salted_prompt_ids(cfg.decode_prompt_len, cfg.seed, 0, 0, CacheMode::Warm);
        let d2d_bw = cfg.d2d_bandwidth.map_or(0.0, |b| b.total_rw_gb_s);
        let verify_ms = cfg.profile_verify_ms.clone();
        let eng = Arc::clone(&engine);
        tokio::task::spawn_blocking(move || -> Result<_> {
            let m1 = eng
                .profile_decode_ops(&ids, 1, 2, 16, d2d_bw)
                .context("profile_decode_ops(M=1) failed")?;
            let mut verify = Vec::with_capacity(verify_ms.len());
            for m in verify_ms {
                if let Some(rep) = eng
                    .profile_decode_ops(&ids, m, 2, 16, d2d_bw)
                    .with_context(|| format!("profile_decode_ops(M={m}) failed"))?
                {
                    verify.push(rep);
                }
            }
            Ok((m1, verify))
        })
        .await
        .context("profile_decode_ops task panicked")??
    } else {
        (None, Vec::new())
    };

    let peak_memory = match memory_monitor {
        Some(m) => Some(m.stop().await.bench_metrics("proc_self")),
        None => None,
    };

    Ok(BenchReport {
        schema_version: BENCH_SCHEMA_VERSION,
        model: cfg.model_name.clone(),
        mock_engine,
        load_ms: engine.load_ms(),
        cpu_threads,
        cache_mode: cfg.cache_mode,
        warmup: cfg.warmup,
        repetitions: reps,
        provenance: cfg.provenance.clone(),
        prefill,
        decode,
        peak_memory,
        golden_tokens,
        d2d_bandwidth: cfg.d2d_bandwidth,
        op_profile,
        verify_op_profiles,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use async_trait::async_trait;
    use xedeek_runtime::telemetry::ModelRuntimeInfo;
    use xedeek_server::{InferenceEngine, InferenceError, TokenBatch};

    use super::*;
    use crate::mock::{MockEngine, MockEngineConfig};
    use crate::qualify::memory::ProcMemorySample;

    struct RecordingPromptEngine(Mutex<Vec<Vec<i32>>>);

    impl ManagedEngine for RecordingPromptEngine {
        fn as_inference_engine(self: Arc<Self>) -> Arc<dyn InferenceEngine> {
            self
        }
        fn enter_idle(&self) -> std::result::Result<(), InferenceError> {
            Ok(())
        }
        fn profile_decode_ops(
            &self,
            prompt_ids: &[i32],
            batch_m: usize,
            warmup_steps: usize,
            measure_steps: usize,
            measured_d2d_bw_gb_s: f64,
        ) -> std::result::Result<Option<OpProfileReport>, InferenceError> {
            Ok(Some(OpProfileReport {
                batch_m,
                warmup_steps,
                measured_steps: measure_steps,
                prompt_tokens: prompt_ids.len(),
                mean_step_wall_ms: 2.5 * batch_m as f64,
                mean_gpu_span_ms: 2.2 * batch_m as f64,
                mean_kernel_sum_ms: 2.0 * batch_m as f64,
                gpu_inter_kernel_bubbles_ms: 0.2,
                gpu_inter_kernel_bubbles_pct: 8.0,
                host_and_sync_overhead_ms: 0.3,
                host_and_sync_overhead_pct: 12.0,
                total_launches_per_tok: 48.0,
                dropped_launches: 0,
                total_bytes_per_tok: 500_000_000,
                effective_step_gb_s: 200.0,
                measured_d2d_bw_gb_s,
                timer_resolution: 19_200_000,
                kernel_timestamp_valid_bits: 32,
                ops: Vec::new(),
            }))
        }
    }

    #[async_trait]
    impl InferenceEngine for RecordingPromptEngine {
        fn runtime_info(&self) -> ModelRuntimeInfo {
            ModelRuntimeInfo {
                model_name: "recording-mock".into(),
                max_ctx: 8192,
                dflash2_enabled: true,
                ..ModelRuntimeInfo::default()
            }
        }

        async fn generate(
            &self,
            req: GenerateRequest,
            tx: mpsc::Sender<TokenBatch>,
            _cancel: CancellationToken,
        ) -> std::result::Result<GenMetrics, InferenceError> {
            let cached_tokens = {
                let mut g = self.0.lock().expect("lock prompts");
                let hit = g.iter().any(|p| {
                    p.len() >= 4 && req.prompt_ids.len() >= 4 && p[..4] == req.prompt_ids[..4]
                });
                g.push(req.prompt_ids.clone());
                if hit {
                    req.prompt_ids.len() as i32
                } else {
                    0
                }
            };
            let mut generated = Vec::with_capacity(req.max_tokens);
            for i in 0..req.max_tokens {
                let tok = 200 + i as i32;
                generated.push(tok);
                let _ = tx.send(TokenBatch::from_tokens(vec![tok])).await;
            }
            Ok(GenMetrics {
                decode_ms: (generated.len().saturating_sub(1) as f64) * 10.0,
                generated,
                cached_tokens,
                prefill_ms: (req.prompt_ids.len() as f64) * 0.25,
                tok_s: 999.0,
                verify_rounds: 2,
                spec_proposed_tokens: 8,
                spec_accepted_tokens: 6,
                accept_rate: 0.75,
                avg_k: 4.0,
                tokens_per_step: 4.0,
                ..GenMetrics::default()
            })
        }
    }

    #[test]
    fn bench_waterfall_and_per_token_bytes_convert_accurately() {
        let m = GenMetrics {
            route_wait_ms: 1.5,
            cpu_cold_ms: 2.5,
            host_ram_gb_s: 32.0,
            draft_ms: 3.0,
            lm_head_ms: 1.0,
            commit_ms: 0.5,
            submit_gap_ms: 1.5,
            hw: HardwareCostMetrics {
                nvme_read_bytes: 1000,
                ddr5_read_bytes: 20_000,
                pcie_h2d_bytes: 4000,
                pcie_d2h_bytes: 800,
                vram_read_bytes: 100_000,
                gpu_joules: 12.5,
                ..Default::default()
            },
            ..Default::default()
        };
        let wf = WaterfallMs::from_metrics(&m);
        assert!((wf.host_ram_gb_s - 32.0).abs() < 1e-9 && (wf.submit_gap_ms - 1.5).abs() < 1e-9);
        let ptb = PerTokenBytes::from_hw(&m.hw, 10);
        assert!(
            (ptb.ddr5_read_bytes - 2000.0).abs() < 1e-9
                && (ptb.vram_read_bytes - 10_000.0).abs() < 1e-9
                && (ptb.gpu_joules - 1.25).abs() < 1e-9
        );
    }

    #[test]
    fn decode_rate_and_tpot_use_consistent_gen_minus_one_denominator() {
        let (tok_s, tpot_ms) = compute_decode_rate_and_tpot(9, 80.0, 112.5);
        assert!((tok_s - 100.0).abs() < 1e-9 && (tpot_ms - 10.0).abs() < 1e-9);
    }

    fn sample_cold_bench_config() -> BenchConfig {
        BenchConfig {
            prefill_lengths: vec![32, 64],
            decode_steps: vec![9],
            depth_lengths: vec![0, 64],
            decode_prompt_len: 32,
            warmup: 1,
            repetitions: 3,
            cache_mode: CacheMode::Cold,
            seed: 99,
            eos_id: -1,
            model_name: "recording-mock".into(),
            provenance: BenchProvenance {
                xedeek_version: crate::XEDEEK_VERSION.to_owned(),
                model_id: "recording-mock".into(),
                max_ctx: 8192,
                cache_mode: CacheMode::Cold,
                ..BenchProvenance::default()
            },
            ..BenchConfig::default()
        }
    }

    fn sample_memory_probe() -> MemoryProbeFn {
        let gib = 1024 * 1024 * 1024u64;
        Arc::new(move || ProcMemorySample {
            drm_resident_bytes: 12 * gib,
            drm_vram_resident_bytes: 11 * gib,
            drm_gtt_resident_bytes: gib,
            drm_system_resident_bytes: 0,
            rss_bytes: 3 * gib,
            total_bytes: 15 * gib,
        })
    }

    #[tokio::test]
    async fn run_bench_cold_vs_warm_depth_sweep_and_schema_v2() {
        let cfg = sample_cold_bench_config();
        let cold_eng: Arc<dyn ManagedEngine> =
            Arc::new(RecordingPromptEngine(Mutex::new(Vec::new())));
        let r = run_bench_with_memory_probe(cold_eng, &cfg, 8, true, sample_memory_probe())
            .await
            .expect("cold bench");
        assert_eq!(
            (
                r.schema_version,
                r.cache_mode,
                r.warmup,
                r.repetitions,
                r.prefill.len(),
                r.decode.len()
            ),
            (BENCH_SCHEMA_VERSION, CacheMode::Cold, 1, 3, 2, 2)
        );
        assert_eq!(
            (r.prefill[0].cached_tokens, r.prefill[1].cached_tokens),
            (0, 0)
        );
        assert_eq!(
            (
                r.decode[0].label.as_str(),
                r.decode[0].depth,
                r.decode[0].prompt_tokens
            ),
            ("tg9@d0", 0, 1)
        );
        assert_eq!(
            (
                r.decode[1].label.as_str(),
                r.decode[1].depth,
                r.decode[1].prompt_tokens,
                r.decode[1].cached_tokens
            ),
            ("tg9@d64", 64, 64, 0)
        );
        assert!(
            (r.decode[1].decode_tok_s - 100.0).abs() < 1e-3
                && (r.decode[1].tpot_ms - 10.0).abs() < 1e-3
        );
        assert!(
            (r.decode[1].accept_rate - 0.75).abs() < 1e-4
                && (r.decode[1].avg_k - 4.0).abs() < 1e-3
                && (r.decode[1].tokens_per_step - 4.0).abs() < 1e-3
        );
        assert_eq!(
            (
                r.decode[1].spec_proposed_tokens,
                r.decode[1].spec_accepted_tokens,
                r.decode[1].verify_rounds
            ),
            (24, 18, 6)
        );
        let mem = r.peak_memory.expect("peak memory");
        assert!(
            (mem.peak_drm_vram_gib - 11.0).abs() < 1e-6
                && (mem.peak_drm_gtt_gib - 1.0).abs() < 1e-6
                && (mem.peak_rss_gib - 3.0).abs() < 1e-6
        );

        let mut warm_cfg = cfg;
        warm_cfg.cache_mode = CacheMode::Warm;
        warm_cfg.depth_lengths = vec![64];
        let warm = run_bench(
            Arc::new(RecordingPromptEngine(Mutex::new(Vec::new()))),
            &warm_cfg,
            8,
            true,
        )
        .await
        .expect("warm bench");
        assert_eq!(
            (warm.prefill[0].cached_tokens, warm.decode[0].cached_tokens),
            (32, 64)
        );
        let json = serde_json::to_value(&warm).expect("serialize");
        assert_eq!(
            (json["schema_version"].as_u64(), json["cache_mode"].as_str()),
            (Some(2), Some("warm"))
        );

        let mut single_cfg = warm_cfg;
        single_cfg.depth_lengths.clear();
        single_cfg.decode_steps = vec![8];
        let single = run_bench(
            Arc::new(MockEngine::new(MockEngineConfig::default())),
            &single_cfg,
            4,
            true,
        )
        .await
        .expect("mock single");
        assert_eq!(single.decode[0].label, "tg8");
    }

    #[tokio::test]
    async fn run_bench_profile_ops_populates_report_across_causal_engines() {
        let mut cfg = sample_cold_bench_config();
        cfg.prefill_lengths.clear();
        cfg.depth_lengths.clear();
        cfg.decode_steps = vec![2];
        cfg.warmup = 0;
        cfg.repetitions = 1;
        cfg.profile_ops = true;
        cfg.profile_verify_ms = parse_profile_verify_ms(Some("1, 2, 4, 2, 9, bad"));
        assert_eq!(cfg.profile_verify_ms, vec![2, 4]);
        let report = run_bench(
            Arc::new(RecordingPromptEngine(Mutex::new(Vec::new()))),
            &cfg,
            4,
            true,
        )
        .await
        .expect("bench with profile_ops");
        let prof = report.op_profile.expect("op_profile populated");
        assert_eq!(
            (
                prof.batch_m,
                prof.warmup_steps,
                prof.measured_steps,
                prof.prompt_tokens
            ),
            (1, 2, 16, 32)
        );
        assert!((prof.effective_step_gb_s - 200.0).abs() < 1e-6);
        assert_eq!(report.verify_op_profiles.len(), 2);
        assert_eq!(
            (
                report.verify_op_profiles[0].batch_m,
                report.verify_op_profiles[1].batch_m
            ),
            (2, 4)
        );
        assert!((report.verify_op_profiles[1].mean_step_wall_ms - 10.0).abs() < 1e-6);
    }
}

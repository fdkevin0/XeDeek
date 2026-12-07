//! Direct-engine `xedeek bench` runner upgraded to `llama-bench` rigor:
//! uniquely salted cold/warm prompts, `--depth` KV context sweeps, `--warmup`,
//! `--repetitions` (mean/stddev/p50/p95), speculative + ITL metrics, peak DRM/RSS memory,
//! and schema-v2 provenance.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use xedeek_engine::OpProfileReport;
use xedeek_l0::D2dBandwidthReport;
use xedeek_runtime::sampler::SamplingParams;
use xedeek_runtime::telemetry::{round_metric, HardwareCostMetrics};
use xedeek_server::{GenMetrics, GenerateRequest, PromptCachePlan};

use crate::bench::provenance::BenchProvenance;
use crate::bench::stats::{
    salted_prompt_ids, CacheMode, MetricSummary, PeakMemoryMetrics, PeakMemoryMonitor,
};
use crate::cli::BenchArgs;
use crate::qualify::memory::MemoryProbeFn;
use crate::traits::ManagedEngine;

/// Canonical JSON schema version emitted by `xedeek bench`.
pub const BENCH_SCHEMA_VERSION: u32 = 2;

/// Parameters controlling direct-engine `xedeek bench` sweeps.
#[derive(Debug, Clone)]
pub struct BenchConfig {
    /// Prompt token lengths for prefill sweep (`pp<N>`).
    pub prefill_lengths: Vec<usize>,
    /// Decode step counts for decode sweep (`tg<N>`).
    pub decode_steps: Vec<usize>,
    /// Optional explicit KV context-depth sweep (`--depth D1,D2,...`).
    ///
    /// When empty, decode runs at `decode_prompt_len` with labels `tg<N>`.
    /// When non-empty, each `(depth, steps)` pair is measured with labels `tg<N>@d<D>`.
    pub depth_lengths: Vec<usize>,
    /// Default prompt length used as context for `tg<N>` when `depth_lengths` is empty.
    pub decode_prompt_len: usize,
    /// Number of unmeasured warmup runs executed before each sweep point (default `1`).
    pub warmup: usize,
    /// Number of measured repetitions aggregated per sweep point (default `3`).
    pub repetitions: usize,
    /// Prefix-cache mode (`cold` uniquely salts every prompt; `warm` reuses per-point prompts).
    pub cache_mode: CacheMode,
    /// Deterministic PRNG seed for prompt synthesis.
    pub seed: u64,
    /// EOS token ID (used only for `--verify-golden`; `pp`/`tg` sweeps disable early EOS).
    pub eos_id: i32,
    /// Whether to run an additional short greedy golden determinism check.
    pub verify_golden: bool,
    /// Whether to capture per-op GPU hardware timestamp waterfall (`--profile-ops`).
    pub profile_ops: bool,
    /// Optional pre-measured D2D bandwidth report used as Achievable SOL reference.
    pub d2d_bandwidth: Option<D2dBandwidthReport>,
    /// Model identifier recorded in the benchmark JSON report.
    pub model_name: String,
    /// Full hardware/software/model provenance attached to [`BenchReport`].
    pub provenance: BenchProvenance,
    /// Whether to sample current process Linux DRM VRAM/GTT + `VmRSS` during the sweep.
    pub track_process_memory: bool,
}

impl BenchConfig {
    /// Constructs a [`BenchConfig`] from [`BenchArgs`] and model context settings.
    #[must_use]
    pub fn from_args(args: &BenchArgs, max_ctx: usize, eos_id: i32) -> Self {
        let effective_ctx = if max_ctx > 0 { max_ctx } else { 32_768 };
        let decode_prompt_len = 512.min(effective_ctx.saturating_sub(256).max(32));
        let model_name = args.model.clone().unwrap_or_default();
        let provenance = BenchProvenance {
            xedeek_version: env!("CARGO_PKG_VERSION").to_owned(),
            model_id: model_name.clone(),
            max_ctx: effective_ctx,
            cache_mode: args.cache_mode,
            ..BenchProvenance::default()
        };
        Self {
            prefill_lengths: args.effective_prefill(),
            decode_steps: args.effective_gen(),
            depth_lengths: args.effective_depth().to_vec(),
            decode_prompt_len,
            warmup: args.warmup,
            repetitions: args.repetitions.max(1),
            cache_mode: args.cache_mode,
            seed: args.seed,
            eos_id,
            verify_golden: args.verify_golden,
            profile_ops: args.profile_ops,
            d2d_bandwidth: None,
            model_name,
            provenance,
            track_process_memory: !args.mock_engine,
        }
    }
}

/// Disjoint decode latency waterfall breakdown in milliseconds.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct WaterfallMs {
    /// Time waiting for GPU router D2H copy (`route_wait_ms`).
    pub route_wait_ms: f64,
    /// Time spent evaluating cold experts on CPU (`cpu_cold_ms`).
    pub cpu_cold_ms: f64,
    /// Effective DDR5 cold-expert bandwidth in GB/s (`host_ram_gb_s`).
    pub host_ram_gb_s: f64,
    /// Speculative draft execution latency in milliseconds (`draft_ms`).
    pub draft_ms: f64,
    /// Target LM-head projection and sampling latency in milliseconds (`lm_head_ms`).
    pub lm_head_ms: f64,
    /// Token commit and state rollback latency in milliseconds (`commit_ms`).
    pub commit_ms: f64,
    /// Residual decode submit-gap latency in milliseconds (`submit_gap_ms`).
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
        Self {
            route_wait_ms: round_metric(
                items.iter().map(|w| w.route_wait_ms).sum::<f64>() * inv,
                4,
            ),
            cpu_cold_ms: round_metric(items.iter().map(|w| w.cpu_cold_ms).sum::<f64>() * inv, 4),
            host_ram_gb_s: round_metric(
                items.iter().map(|w| w.host_ram_gb_s).sum::<f64>() * inv,
                4,
            ),
            draft_ms: round_metric(items.iter().map(|w| w.draft_ms).sum::<f64>() * inv, 4),
            lm_head_ms: round_metric(items.iter().map(|w| w.lm_head_ms).sum::<f64>() * inv, 4),
            commit_ms: round_metric(items.iter().map(|w| w.commit_ms).sum::<f64>() * inv, 4),
            submit_gap_ms: round_metric(
                items.iter().map(|w| w.submit_gap_ms).sum::<f64>() * inv,
                4,
            ),
        }
    }
}

/// Per-token hardware transfer cost derived from request totals.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct PerTokenBytes {
    /// NVMe bytes read per token.
    pub nvme_read_bytes: f64,
    /// NVMe bytes written per token.
    pub nvme_write_bytes: f64,
    /// DDR5 DRAM bytes read per token.
    pub ddr5_read_bytes: f64,
    /// PCIe H2D DMA bytes per token.
    pub pcie_h2d_bytes: f64,
    /// PCIe D2H DMA bytes per token.
    pub pcie_d2h_bytes: f64,
    /// GDDR6 VRAM bytes read per token.
    pub vram_read_bytes: f64,
    /// GPU package energy consumed per token in Joules.
    pub gpu_joules: f64,
}

impl PerTokenBytes {
    pub(crate) fn from_hw(hw: &HardwareCostMetrics, tokens: usize) -> Self {
        let d = (tokens.max(1)) as f64;
        Self {
            nvme_read_bytes: (hw.nvme_read_bytes as f64) / d,
            nvme_write_bytes: (hw.nvme_write_bytes as f64) / d,
            ddr5_read_bytes: (hw.ddr5_read_bytes as f64) / d,
            pcie_h2d_bytes: (hw.pcie_h2d_bytes as f64) / d,
            pcie_d2h_bytes: (hw.pcie_d2h_bytes as f64) / d,
            vram_read_bytes: (hw.vram_read_bytes as f64) / d,
            gpu_joules: hw.gpu_joules / d,
        }
    }

    fn mean_of(items: &[Self]) -> Self {
        if items.is_empty() {
            return Self::default();
        }
        let inv = 1.0 / (items.len() as f64);
        Self {
            nvme_read_bytes: items.iter().map(|x| x.nvme_read_bytes).sum::<f64>() * inv,
            nvme_write_bytes: items.iter().map(|x| x.nvme_write_bytes).sum::<f64>() * inv,
            ddr5_read_bytes: items.iter().map(|x| x.ddr5_read_bytes).sum::<f64>() * inv,
            pcie_h2d_bytes: items.iter().map(|x| x.pcie_h2d_bytes).sum::<f64>() * inv,
            pcie_d2h_bytes: items.iter().map(|x| x.pcie_d2h_bytes).sum::<f64>() * inv,
            vram_read_bytes: items.iter().map(|x| x.vram_read_bytes).sum::<f64>() * inv,
            gpu_joules: items.iter().map(|x| x.gpu_joules).sum::<f64>() * inv,
        }
    }
}

/// Single prefill benchmark data point (`pp<N>`), aggregated across repetitions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrefillBenchPoint {
    /// Label such as `"pp512"` or `"pp4096"`.
    pub label: String,
    /// Input prompt token count.
    pub prompt_tokens: usize,
    /// Mean prompt tokens served from prefix cache across measured repetitions.
    pub cached_tokens: u64,
    /// Number of measured repetitions aggregated in this point.
    pub repetitions: usize,
    /// Mean engine-reported prefill compute latency in milliseconds.
    pub prefill_ms: f64,
    /// Distribution statistics for `prefill_ms` (`mean`, `stddev`, `p50`, `p95`, `p99`).
    pub prefill_ms_stats: MetricSummary,
    /// Mean effective prefill throughput in tokens/second.
    pub prefill_tok_s: f64,
    /// Distribution statistics for `prefill_tok_s`.
    pub prefill_tok_s_stats: MetricSummary,
    /// Mean wall-clock duration of the prefill + 1-token step in milliseconds.
    pub wall_ms: f64,
    /// Decode waterfall breakdown in milliseconds (mean across repetitions).
    #[serde(default)]
    pub waterfall_ms: WaterfallMs,
    /// 5-medium hardware cost and physics metrics (last repetition snapshot).
    #[serde(default)]
    pub hw: HardwareCostMetrics,
    /// Per-token hardware transfer cost (mean across repetitions).
    #[serde(default)]
    pub per_token_bytes: PerTokenBytes,
}

/// Single decode benchmark data point (`tg<N>` or `tg<N>@d<D>`), aggregated across repetitions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecodeBenchPoint {
    /// Label such as `"tg32"`, `"tg128"`, or `"tg128@d4096"`.
    pub label: String,
    /// KV context depth before generation begins (`0` indicates minimal 1-token seed).
    pub depth: usize,
    /// Prompt token count used to seed the KV cache (`depth.max(1)`).
    pub prompt_tokens: usize,
    /// Mean prompt tokens served from prefix cache across measured repetitions.
    pub cached_tokens: u64,
    /// Requested decode token count.
    pub requested_tokens: usize,
    /// Mean actual generated token count.
    pub generated_tokens: usize,
    /// Number of measured repetitions aggregated in this point.
    pub repetitions: usize,
    /// Mean measured time to first token in milliseconds.
    pub ttft_ms: f64,
    /// Distribution statistics for `ttft_ms`.
    pub ttft_ms_stats: MetricSummary,
    /// Mean engine-reported decode compute duration in milliseconds.
    pub decode_ms: f64,
    /// Mean effective decode throughput in tokens/second (`(gen - 1) / decode_s`).
    pub decode_tok_s: f64,
    /// Distribution statistics for `decode_tok_s`.
    pub decode_tok_s_stats: MetricSummary,
    /// Mean time per output token in milliseconds (`decode_ms / (gen - 1)`).
    pub tpot_ms: f64,
    /// Distribution statistics for `tpot_ms`.
    pub tpot_ms_stats: MetricSummary,
    /// Median inter-token/step latency in milliseconds across all decode steps.
    pub itl_p50_ms: f64,
    /// 95th percentile inter-token/step latency in milliseconds across all decode steps.
    pub itl_p95_ms: f64,
    /// Full distribution statistics for inter-token/step latency in milliseconds.
    pub itl_ms_stats: MetricSummary,
    /// Mean speculative draft acceptance rate (`0.0..=1.0`).
    pub accept_rate: f64,
    /// Mean speculative draft burst length `K`.
    pub avg_k: f64,
    /// Mean emitted tokens per verification step.
    pub tokens_per_step: f64,
    /// Total speculative draft tokens proposed across repetitions.
    pub spec_proposed_tokens: u64,
    /// Total speculative draft tokens accepted across repetitions.
    pub spec_accepted_tokens: u64,
    /// Total speculative verification rounds across repetitions.
    pub verify_rounds: usize,
    /// Mean end-to-end wall-clock duration in milliseconds.
    pub wall_ms: f64,
    /// Decode waterfall breakdown in milliseconds (mean across repetitions).
    #[serde(default)]
    pub waterfall_ms: WaterfallMs,
    /// 5-medium hardware cost and physics metrics (last repetition snapshot).
    #[serde(default)]
    pub hw: HardwareCostMetrics,
    /// Per-token hardware transfer cost (mean across repetitions).
    #[serde(default)]
    pub per_token_bytes: PerTokenBytes,
}

/// Structured schema-v2 JSON report produced by direct-engine `xedeek bench`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchReport {
    /// Report schema version (`2`).
    pub schema_version: u32,
    /// Model name reported by the runtime.
    pub model: String,
    /// Whether the deterministic in-process `MockEngine` was used.
    pub mock_engine: bool,
    /// Cold model load duration in milliseconds (`0.0` for `MockEngine`).
    pub load_ms: f64,
    /// Configured CPU thread count (`0` = auto physical cores).
    pub cpu_threads: u32,
    /// Prefix-cache mode used during the benchmark (`cold` or `warm`).
    pub cache_mode: CacheMode,
    /// Number of warmup runs per sweep point.
    pub warmup: usize,
    /// Number of measured repetitions per sweep point.
    pub repetitions: usize,
    /// Full hardware, software, and model provenance block.
    pub provenance: BenchProvenance,
    /// Prefill sweep measurements (`pp512`, `pp4096`, ...).
    pub prefill: Vec<PrefillBenchPoint>,
    /// Decode sweep measurements (`tg32`, `tg128`, or `tg128@d4096`, ...).
    pub decode: Vec<DecodeBenchPoint>,
    /// Optional peak Linux DRM VRAM/GTT + host `VmRSS` metrics observed during the run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_memory: Option<PeakMemoryMetrics>,
    /// Optional greedy golden check token IDs (`--verify-golden`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub golden_tokens: Option<Vec<i32>>,
    /// Optional measured GPU D2D GDDR6 copy bandwidth microbenchmark (`--profile-ops`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub d2d_bandwidth: Option<D2dBandwidthReport>,
    /// Optional per-op GPU hardware timestamp decode waterfall (`--profile-ops`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub op_profile: Option<OpProfileReport>,
}

impl BenchReport {
    /// Writes this report atomically as pretty-printed JSON to `path`, creating parent directories if needed.
    pub fn write_json(&self, path: &Path) -> Result<()> {
        let rendered = serde_json::to_string_pretty(self)
            .context("failed to serialize BenchReport to JSON")?;
        xedeek_core::write_atomic(path, format!("{rendered}\n").as_bytes())
            .with_context(|| format!("failed to write benchmark report to {}", path.display()))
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
    let cancel = CancellationToken::new();
    let start = Instant::now();
    let task = tokio::spawn(async move { engine.generate(req, tx, cancel).await });

    let mut ttft_ms: Option<f64> = None;
    let mut last_tok_at: Option<Instant> = None;
    let mut itl_ms = Vec::new();
    while let Some(batch) = rx.recv().await {
        if batch.tokens.is_empty() {
            continue;
        }
        let now = Instant::now();
        if ttft_ms.is_none() {
            ttft_ms = Some(now.saturating_duration_since(start).as_secs_f64() * 1000.0);
            last_tok_at = Some(now);
        } else if let Some(prev) = last_tok_at {
            itl_ms.push(now.saturating_duration_since(prev).as_secs_f64() * 1000.0);
            last_tok_at = Some(now);
        }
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
///
/// Aligns direct-engine bench throughput with `1000.0 / tpot_ms` and vLLM/SGLang/llama.cpp
/// conventions (excluding the prefill-emitted first token from the decode denominator).
#[must_use]
pub fn compute_decode_rate_and_tpot(
    generated_tokens: usize,
    decode_ms: f64,
    fallback_tok_s: f64,
) -> (f64, f64) {
    let decode_tokens = generated_tokens.saturating_sub(1);
    if decode_tokens > 0 && decode_ms > 0.0 {
        let decode_tok_s = (decode_tokens as f64) * 1000.0 / decode_ms;
        let tpot_ms = decode_ms / (decode_tokens as f64);
        (decode_tok_s, tpot_ms)
    } else if fallback_tok_s > 0.0 {
        (fallback_tok_s, 1000.0 / fallback_tok_s)
    } else {
        (0.0, 0.0)
    }
}

/// Runs prefill (`pp*`) and decode (`tg*` / `tg*@d*`) benchmark sweeps against `engine`.
pub async fn run_bench(
    engine: Arc<dyn ManagedEngine>,
    bench_cfg: &BenchConfig,
    cpu_threads: u32,
    mock_engine: bool,
) -> Result<BenchReport> {
    let monitor = if bench_cfg.track_process_memory {
        Some(PeakMemoryMonitor::spawn_proc(
            std::process::id(),
            Duration::from_millis(250),
            PathBuf::from("/proc"),
            "proc_self",
        ))
    } else {
        None
    };
    run_bench_inner(engine, bench_cfg, cpu_threads, mock_engine, monitor).await
}

/// Runs benchmark sweeps with an injected [`MemoryProbeFn`] seam for deterministic testing.
pub async fn run_bench_with_memory_probe(
    engine: Arc<dyn ManagedEngine>,
    bench_cfg: &BenchConfig,
    cpu_threads: u32,
    mock_engine: bool,
    probe: MemoryProbeFn,
) -> Result<BenchReport> {
    let monitor = Some(PeakMemoryMonitor::spawn_with_probe(
        Duration::from_secs(60),
        "proc_self",
        probe,
    ));
    run_bench_inner(engine, bench_cfg, cpu_threads, mock_engine, monitor).await
}

async fn run_bench_inner(
    engine: Arc<dyn ManagedEngine>,
    bench_cfg: &BenchConfig,
    cpu_threads: u32,
    mock_engine: bool,
    memory_monitor: Option<PeakMemoryMonitor>,
) -> Result<BenchReport> {
    let reps = bench_cfg.repetitions.max(1);
    let mut sweep_salt: u64 = 1;

    let mut prefill = Vec::with_capacity(bench_cfg.prefill_lengths.len());
    for &prompt_len in &bench_cfg.prefill_lengths {
        let point_salt = sweep_salt;
        sweep_salt += 1;

        for w in 0..bench_cfg.warmup {
            let prompt_ids = salted_prompt_ids(
                prompt_len,
                bench_cfg.seed,
                point_salt,
                usize::MAX - w,
                bench_cfg.cache_mode,
            );
            let _ = run_single_generate(Arc::clone(&engine), prompt_ids, 1, -1).await?;
        }

        let mut prefill_ms_samples = Vec::with_capacity(reps);
        let mut prefill_tok_s_samples = Vec::with_capacity(reps);
        let mut wall_ms_samples = Vec::with_capacity(reps);
        let mut cached_sum: u64 = 0;
        let mut waterfalls = Vec::with_capacity(reps);
        let mut ptbs = Vec::with_capacity(reps);
        let mut last_hw = HardwareCostMetrics::default();

        for rep in 0..reps {
            let prompt_ids = salted_prompt_ids(
                prompt_len,
                bench_cfg.seed,
                point_salt,
                rep,
                bench_cfg.cache_mode,
            );
            let run = run_single_generate(Arc::clone(&engine), prompt_ids, 1, -1).await?;
            let prefill_ms = if run.metrics.prefill_ms > 0.0 {
                run.metrics.prefill_ms
            } else {
                run.wall_ms
            };
            let prefill_tok_s = if prefill_ms > 0.0 {
                (prompt_len as f64) * 1000.0 / prefill_ms
            } else {
                0.0
            };
            prefill_ms_samples.push(prefill_ms);
            prefill_tok_s_samples.push(prefill_tok_s);
            wall_ms_samples.push(run.wall_ms);
            cached_sum = cached_sum.saturating_add(run.metrics.cached_tokens.max(0) as u64);
            waterfalls.push(WaterfallMs::from_metrics(&run.metrics));
            ptbs.push(PerTokenBytes::from_hw(&run.metrics.hw, prompt_len));
            last_hw = run.metrics.hw;
        }

        let prefill_ms_stats = MetricSummary::from_samples(&prefill_ms_samples);
        let prefill_tok_s_stats = MetricSummary::from_samples(&prefill_tok_s_samples);
        let wall_stats = MetricSummary::from_samples(&wall_ms_samples);

        prefill.push(PrefillBenchPoint {
            label: format!("pp{prompt_len}"),
            prompt_tokens: prompt_len,
            cached_tokens: (cached_sum as f64 / reps as f64).round() as u64,
            repetitions: reps,
            prefill_ms: prefill_ms_stats.mean,
            prefill_ms_stats,
            prefill_tok_s: prefill_tok_s_stats.mean,
            prefill_tok_s_stats,
            wall_ms: wall_stats.mean,
            waterfall_ms: WaterfallMs::mean_of(&waterfalls),
            hw: last_hw,
            per_token_bytes: PerTokenBytes::mean_of(&ptbs),
        });
    }

    let depth_sweep: Vec<(usize, bool)> = if bench_cfg.depth_lengths.is_empty() {
        vec![(bench_cfg.decode_prompt_len, false)]
    } else {
        bench_cfg.depth_lengths.iter().map(|&d| (d, true)).collect()
    };

    let mut decode = Vec::with_capacity(depth_sweep.len() * bench_cfg.decode_steps.len());
    for (depth, explicit_depth) in depth_sweep {
        let prompt_len = depth.max(1);
        for &steps in &bench_cfg.decode_steps {
            let point_salt = sweep_salt;
            sweep_salt += 1;

            for w in 0..bench_cfg.warmup {
                let prompt_ids = salted_prompt_ids(
                    prompt_len,
                    bench_cfg.seed,
                    point_salt,
                    usize::MAX - w,
                    bench_cfg.cache_mode,
                );
                let _ = run_single_generate(Arc::clone(&engine), prompt_ids, steps, -1).await?;
            }

            let mut ttft_samples = Vec::with_capacity(reps);
            let mut decode_ms_samples = Vec::with_capacity(reps);
            let mut decode_tok_s_samples = Vec::with_capacity(reps);
            let mut tpot_samples = Vec::with_capacity(reps);
            let mut wall_samples = Vec::with_capacity(reps);
            let mut all_itl_ms = Vec::new();
            let mut gen_sum: usize = 0;
            let mut cached_sum: u64 = 0;
            let mut accept_rate_sum = 0.0;
            let mut avg_k_sum = 0.0;
            let mut tps_sum = 0.0;
            let mut spec_proposed_total: u64 = 0;
            let mut spec_accepted_total: u64 = 0;
            let mut verify_rounds_total: usize = 0;
            let mut waterfalls = Vec::with_capacity(reps);
            let mut ptbs = Vec::with_capacity(reps);
            let mut last_hw = HardwareCostMetrics::default();

            for rep in 0..reps {
                let prompt_ids = salted_prompt_ids(
                    prompt_len,
                    bench_cfg.seed,
                    point_salt,
                    rep,
                    bench_cfg.cache_mode,
                );
                let run = run_single_generate(Arc::clone(&engine), prompt_ids, steps, -1).await?;
                let generated_tokens = run.metrics.generated.len();
                let decode_ms = if run.metrics.decode_ms > 0.0 {
                    run.metrics.decode_ms
                } else if run.metrics.prefill_ms > 0.0 {
                    (run.wall_ms - run.metrics.prefill_ms).max(0.0)
                } else {
                    (run.wall_ms - run.ttft_ms).max(0.0)
                };
                let (decode_tok_s, tpot_ms) =
                    compute_decode_rate_and_tpot(generated_tokens, decode_ms, run.metrics.tok_s);

                ttft_samples.push(run.ttft_ms);
                decode_ms_samples.push(decode_ms);
                decode_tok_s_samples.push(decode_tok_s);
                tpot_samples.push(tpot_ms);
                wall_samples.push(run.wall_ms);
                all_itl_ms.extend_from_slice(&run.itl_ms);

                gen_sum = gen_sum.saturating_add(generated_tokens);
                cached_sum = cached_sum.saturating_add(run.metrics.cached_tokens.max(0) as u64);
                accept_rate_sum += run.metrics.accept_rate;
                avg_k_sum += run.metrics.avg_k;
                tps_sum += run.metrics.tokens_per_step;
                spec_proposed_total =
                    spec_proposed_total.saturating_add(run.metrics.spec_proposed_tokens);
                spec_accepted_total =
                    spec_accepted_total.saturating_add(run.metrics.spec_accepted_tokens);
                verify_rounds_total = verify_rounds_total.saturating_add(run.metrics.verify_rounds);
                waterfalls.push(WaterfallMs::from_metrics(&run.metrics));
                ptbs.push(PerTokenBytes::from_hw(&run.metrics.hw, generated_tokens));
                last_hw = run.metrics.hw;
            }

            let ttft_ms_stats = MetricSummary::from_samples(&ttft_samples);
            let decode_ms_stats = MetricSummary::from_samples(&decode_ms_samples);
            let decode_tok_s_stats = MetricSummary::from_samples(&decode_tok_s_samples);
            let tpot_ms_stats = MetricSummary::from_samples(&tpot_samples);
            let wall_stats = MetricSummary::from_samples(&wall_samples);
            let itl_ms_stats = MetricSummary::from_samples(&all_itl_ms);

            let label = if explicit_depth {
                format!("tg{steps}@d{depth}")
            } else {
                format!("tg{steps}")
            };

            let inv_reps = 1.0 / (reps as f64);
            let accept_rate = if spec_proposed_total > 0 {
                round_metric(
                    (spec_accepted_total as f64) / (spec_proposed_total as f64),
                    4,
                )
            } else {
                round_metric(accept_rate_sum * inv_reps, 4)
            };

            decode.push(DecodeBenchPoint {
                label,
                depth,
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
                avg_k: round_metric(avg_k_sum * inv_reps, 3),
                tokens_per_step: round_metric(tps_sum * inv_reps, 3),
                spec_proposed_tokens: spec_proposed_total,
                spec_accepted_tokens: spec_accepted_total,
                verify_rounds: verify_rounds_total,
                wall_ms: wall_stats.mean,
                waterfall_ms: WaterfallMs::mean_of(&waterfalls),
                hw: last_hw,
                per_token_bytes: PerTokenBytes::mean_of(&ptbs),
            });
        }
    }

    let golden_tokens = if bench_cfg.verify_golden {
        let prompt_ids = salted_prompt_ids(8, bench_cfg.seed, 0, 0, CacheMode::Warm);
        let run =
            run_single_generate(Arc::clone(&engine), prompt_ids, 16, bench_cfg.eos_id).await?;
        Some(run.metrics.generated)
    } else {
        None
    };

    let op_profile = if bench_cfg.profile_ops {
        let prompt_ids = salted_prompt_ids(
            bench_cfg.decode_prompt_len,
            bench_cfg.seed,
            0,
            0,
            CacheMode::Warm,
        );
        let d2d_bw = bench_cfg.d2d_bandwidth.map_or(0.0, |b| b.total_rw_gb_s);
        let eng = Arc::clone(&engine);
        tokio::task::spawn_blocking(move || eng.profile_decode_ops(&prompt_ids, 8, 24, d2d_bw))
            .await
            .context("op profiler task panicked")?
            .context("op profiler execution failed")?
    } else {
        None
    };

    let peak_memory = match memory_monitor {
        Some(m) => Some(m.stop_and_summary().await),
        None => None,
    };

    Ok(BenchReport {
        schema_version: BENCH_SCHEMA_VERSION,
        model: bench_cfg.model_name.clone(),
        mock_engine,
        load_ms: engine.load_ms(),
        cpu_threads,
        cache_mode: bench_cfg.cache_mode,
        warmup: bench_cfg.warmup,
        repetitions: reps,
        provenance: bench_cfg.provenance.clone(),
        prefill,
        decode,
        peak_memory,
        golden_tokens,
        d2d_bandwidth: bench_cfg.d2d_bandwidth,
        op_profile,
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

    struct RecordingPromptEngine {
        seen_prompts: Mutex<Vec<Vec<i32>>>,
    }

    impl RecordingPromptEngine {
        fn new() -> Self {
            Self {
                seen_prompts: Mutex::new(Vec::new()),
            }
        }
    }

    impl ManagedEngine for RecordingPromptEngine {
        fn as_inference_engine(self: Arc<Self>) -> Arc<dyn InferenceEngine> {
            self
        }

        fn enter_idle(&self) -> std::result::Result<(), InferenceError> {
            Ok(())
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
                let mut guard = self.seen_prompts.lock().expect("lock prompts");
                // Simulate exact prefix-cache hit if any prior prompt had identical first 4 tokens.
                let cached = if guard.iter().any(|prev| {
                    prev.len() >= 4 && req.prompt_ids.len() >= 4 && prev[..4] == req.prompt_ids[..4]
                }) {
                    req.prompt_ids.len() as i32
                } else {
                    0
                };
                guard.push(req.prompt_ids.clone());
                cached
            };

            let mut generated = Vec::with_capacity(req.max_tokens);
            for i in 0..req.max_tokens {
                let tok = 200 + (i as i32);
                generated.push(tok);
                let _ = tx.send(TokenBatch::from_tokens(vec![tok])).await;
            }
            let decode_ms = (generated.len().saturating_sub(1) as f64) * 10.0;
            Ok(GenMetrics {
                generated,
                cached_tokens,
                prefill_ms: (req.prompt_ids.len() as f64) * 0.25,
                decode_ms,
                tok_s: 999.0, // Intentionally distinct so we verify (gen-1)/decode_s overrides it.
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
        assert!((wf.host_ram_gb_s - 32.0).abs() < 1e-9);
        assert!((wf.submit_gap_ms - 1.5).abs() < 1e-9);
        let ptb = PerTokenBytes::from_hw(&m.hw, 10);
        assert!((ptb.ddr5_read_bytes - 2000.0).abs() < 1e-9);
        assert!((ptb.vram_read_bytes - 10_000.0).abs() < 1e-9);
        assert!((ptb.gpu_joules - 1.25).abs() < 1e-9);
    }

    #[test]
    fn decode_rate_and_tpot_use_consistent_gen_minus_one_denominator() {
        // 9 generated tokens -> 8 decode steps over 80 ms => 100 tok/s, 10 ms/tok.
        let (tok_s, tpot_ms) = compute_decode_rate_and_tpot(9, 80.0, 112.5);
        assert!((tok_s - 100.0).abs() < 1e-9);
        assert!((tpot_ms - 10.0).abs() < 1e-9);
        assert!((tok_s * tpot_ms - 1000.0).abs() < 1e-9);
    }

    #[tokio::test]
    async fn run_bench_cold_vs_warm_depth_sweep_and_schema_v2() {
        let cold_engine: Arc<dyn ManagedEngine> = Arc::new(RecordingPromptEngine::new());
        let gib = 1024 * 1024 * 1024u64;
        let probe: MemoryProbeFn = Arc::new(move || ProcMemorySample {
            drm_resident_bytes: 12 * gib,
            drm_vram_resident_bytes: 11 * gib,
            drm_gtt_resident_bytes: gib,
            drm_system_resident_bytes: 0,
            rss_bytes: 3 * gib,
            total_bytes: 15 * gib,
        });

        let cfg = BenchConfig {
            prefill_lengths: vec![32, 64],
            decode_steps: vec![9],
            depth_lengths: vec![0, 64],
            decode_prompt_len: 32,
            warmup: 1,
            repetitions: 3,
            cache_mode: CacheMode::Cold,
            seed: 99,
            eos_id: -1,
            verify_golden: false,
            profile_ops: false,
            d2d_bandwidth: None,
            model_name: "recording-mock".into(),
            provenance: BenchProvenance {
                xedeek_version: env!("CARGO_PKG_VERSION").to_owned(),
                model_id: "recording-mock".into(),
                max_ctx: 8192,
                cache_mode: CacheMode::Cold,
                ..BenchProvenance::default()
            },
            track_process_memory: false,
        };

        let report = run_bench_with_memory_probe(Arc::clone(&cold_engine), &cfg, 8, true, probe)
            .await
            .expect("cold bench");

        assert_eq!(report.schema_version, BENCH_SCHEMA_VERSION);
        assert_eq!(report.cache_mode, CacheMode::Cold);
        assert_eq!(report.warmup, 1);
        assert_eq!(report.repetitions, 3);
        assert_eq!(report.prefill.len(), 2);
        assert_eq!(report.prefill[0].cached_tokens, 0);
        assert_eq!(report.prefill[1].cached_tokens, 0);
        assert_eq!(report.decode.len(), 2);
        assert_eq!(report.decode[0].label, "tg9@d0");
        assert_eq!(report.decode[0].depth, 0);
        assert_eq!(report.decode[0].prompt_tokens, 1);
        assert_eq!(report.decode[1].label, "tg9@d64");
        assert_eq!(report.decode[1].depth, 64);
        assert_eq!(report.decode[1].prompt_tokens, 64);
        assert_eq!(report.decode[1].cached_tokens, 0);
        // (9 - 1) tokens / 80ms = 100.0 tok/s, tpot = 10.0 ms
        assert!((report.decode[1].decode_tok_s - 100.0).abs() < 1e-3);
        assert!((report.decode[1].tpot_ms - 10.0).abs() < 1e-3);
        assert!((report.decode[1].accept_rate - 0.75).abs() < 1e-4);
        assert!((report.decode[1].avg_k - 4.0).abs() < 1e-3);
        assert!((report.decode[1].tokens_per_step - 4.0).abs() < 1e-3);
        assert_eq!(report.decode[1].spec_proposed_tokens, 24);
        assert_eq!(report.decode[1].spec_accepted_tokens, 18);
        assert_eq!(report.decode[1].verify_rounds, 6);
        let mem = report.peak_memory.expect("peak memory recorded");
        assert!((mem.peak_drm_vram_gib - 11.0).abs() < 1e-6);
        assert!((mem.peak_drm_gtt_gib - 1.0).abs() < 1e-6);
        assert!((mem.peak_rss_gib - 3.0).abs() < 1e-6);

        // Warm mode must produce cache hits across measured reps after warmup.
        let warm_engine = Arc::new(RecordingPromptEngine::new());
        let mut warm_cfg = cfg;
        warm_cfg.cache_mode = CacheMode::Warm;
        warm_cfg.depth_lengths = vec![64];
        let warm_report = run_bench(warm_engine, &warm_cfg, 8, true)
            .await
            .expect("warm bench");
        assert_eq!(warm_report.prefill[0].cached_tokens, 32);
        assert_eq!(warm_report.decode[0].cached_tokens, 64);

        // Round-trip JSON schema_version = 2 check.
        let json = serde_json::to_value(&warm_report).expect("serialize BenchReport");
        assert_eq!(json["schema_version"], 2);
        assert_eq!(json["cache_mode"], "warm");

        // Ensure MockEngine works cleanly with default single-depth labels ("tg8").
        let mock = Arc::new(MockEngine::new(MockEngineConfig::default()));
        let mut single_cfg = warm_cfg;
        single_cfg.depth_lengths.clear();
        single_cfg.decode_steps = vec![8];
        let single_report = run_bench(mock, &single_cfg, 4, true)
            .await
            .expect("mock single depth");
        assert_eq!(single_report.decode[0].label, "tg8");
    }
}

//! Native zero-Python online concurrency benchmark (`xedeek bench serve`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use xedeek_runtime::telemetry::{round_metric, timestamp_iso8601_utc};

use crate::bench::stats::{MetricSummary, PeakMemoryMetrics, ProcMemoryMonitor};
use crate::cli::BenchServeArgs;
use crate::client::{ChatCompletionRequest, HttpDaemonClient, ResponseMode};
use crate::qualify::memory::MemoryProbeFn;

/// Canonical JSON schema version emitted by `xedeek bench serve`.
pub const BENCH_SERVE_SCHEMA_VERSION: u32 = 2;

const GIB_F64: f64 = 1024.0 * 1024.0 * 1024.0;

const SYNTH_WORDS: &[&str] = &[
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet",
    "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo", "sierra", "tango",
    "uniform", "victor", "whiskey", "xray", "yankee", "zulu", "matrix", "vector", "tensor",
    "kernel", "memory", "cache", "stream", "buffer", "signal", "packet", "router", "worker",
    "thread", "socket", "server", "client", "metric", "sample", "window", "prefix", "decode",
    "prompt", "system", "engine", "device", "driver", "shader", "global", "shared", "branch",
    "target", "verify", "accept", "reject", "weight", "expert", "hidden", "output",
];

/// Runtime configuration for [`run_bench_serve`].
#[derive(Debug, Clone)]
pub struct BenchServeConfig {
    /// OpenAI-compatible server base URL.
    pub base_url: String,
    /// Target model identifier sent in `/v1/chat/completions`.
    pub model: String,
    /// Concurrent in-flight request workers (`1..=16`).
    pub concurrency: usize,
    /// Target input prompt length in approximate tokens (`--isl`).
    pub isl: usize,
    /// Target output length (`max_tokens`, `--osl`).
    pub osl: usize,
    /// Number of measured prompt chains/conversations (`--prompts`).
    pub prompts: usize,
    /// Number of unmeasured warmup requests before the timed window (`--warmup`).
    pub warmup: usize,
    /// Turns per conversation sharing a common system prefix + history (`--multi-turn`).
    pub multi_turn: usize,
    /// Whether to pass `"ignore_eos": true` in the request payload.
    pub ignore_eos: bool,
    /// Deterministic PRNG seed for prompt synthesis.
    pub seed: u64,
    /// Optional server PID for Linux `/proc/<pid>` DRM VRAM/GTT + `VmRSS` sampling.
    pub server_pid: Option<u32>,
    /// Per-request HTTP timeout.
    pub timeout: Duration,
    /// Optional Bearer API key.
    pub api_key: Option<String>,
}

impl BenchServeConfig {
    /// Validates CLI arguments and constructs a serving benchmark configuration.
    pub fn from_args(args: &BenchServeArgs) -> Result<Self> {
        let t = &args.target;
        if !t.timeout.is_finite() || t.timeout <= 0.0 {
            bail!("--timeout must be a finite positive number of seconds");
        }
        for (flag, val) in [
            ("--isl", args.isl),
            ("--osl", args.osl),
            ("--prompts", args.prompts),
            ("--multi-turn", args.multi_turn),
        ] {
            if val == 0 {
                bail!("{flag} must be >= 1");
            }
        }
        Ok(Self {
            base_url: t.base_url.clone(),
            model: t.model.clone(),
            concurrency: usize::from(t.concurrency),
            isl: args.isl,
            osl: args.osl,
            prompts: args.prompts,
            warmup: args.warmup,
            multi_turn: args.multi_turn,
            ignore_eos: args.ignore_eos,
            seed: args.seed,
            server_pid: t.server_pid,
            timeout: Duration::from_secs_f64(t.timeout),
            api_key: t.api_key.clone(),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchServeSummaryConfig {
    pub concurrency: usize,
    pub isl: usize,
    pub osl: usize,
    pub prompts: usize,
    pub warmup: usize,
    pub multi_turn: usize,
    pub ignore_eos: bool,
    pub seed: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct SpecSummary {
    pub accept_rate_mean: f64,
    pub avg_k_mean: f64,
    pub tokens_per_step_mean: f64,
    pub samples: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ServeProvenance {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_ctx: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moe_quant: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dflash2_enabled: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_used_gib: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_cap_gib: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_vram_total_gib: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_clock_mhz: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_temp_pkg_c: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchServeReport {
    pub schema_version: u32,
    pub timestamp_utc: String,
    pub xedeek_version: String,
    pub base_url: String,
    pub model: String,
    pub config: BenchServeSummaryConfig,
    pub completed_requests: usize,
    pub failed_requests: usize,
    pub total_wall_s: f64,
    pub total_input_tokens: u64,
    pub total_output_tokens: u64,
    pub total_cached_tokens: u64,
    pub ttft_ms: MetricSummary,
    pub tpot_ms: MetricSummary,
    pub itl_ms: MetricSummary,
    pub e2e_ms: MetricSummary,
    pub per_user_decode_tok_s: MetricSummary,
    pub system_output_tok_s: f64,
    pub system_input_tok_s: f64,
    pub request_throughput_req_s: f64,
    pub prompt_cache_hit_pct: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speculative: Option<SpecSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_memory: Option<PeakMemoryMetrics>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server_provenance: Option<ServeProvenance>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub errors: Vec<String>,
}

impl BenchServeReport {
    pub fn write_json(&self, path: &Path) -> Result<()> {
        crate::write_pretty_json(self, path, "serving bench report")
    }
}

fn synth_words(rng: &mut ChaCha8Rng, count: usize) -> String {
    let mut out = String::with_capacity(count.saturating_mul(7));
    for i in 0..count {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(SYNTH_WORDS[rng.random_range(0..SYNTH_WORDS.len())]);
    }
    out
}

pub fn build_shared_system_prompt(seed: u64, target_tokens: usize) -> String {
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x5359_535F_5052_4F4D);
    let body = synth_words(&mut rng, target_tokens.max(16).saturating_sub(8));
    format!("You are a deterministic benchmark assistant (seed={seed}). Context: {body}")
}

pub fn build_user_prompt(
    seed: u64,
    prompt_idx: usize,
    turn_idx: usize,
    target_tokens: usize,
) -> String {
    let mixed = seed
        ^ (prompt_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (turn_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ 0x5553_4552_5F54_5552;
    let mut rng = ChaCha8Rng::seed_from_u64(mixed);
    let body = synth_words(&mut rng, target_tokens.max(8).saturating_sub(8));
    format!(
        "[bench-req-{prompt_idx:04}-t{turn_idx:02} seed={seed}] Summarize this sequence: {body}"
    )
}

pub fn parse_api_metrics_provenance(
    val: &Value,
) -> (Option<ServeProvenance>, Option<PeakMemoryMetrics>) {
    let (rt, hw, host) = (val.get("runtime"), val.get("hardware"), val.get("host"));
    let s = |o: Option<&Value>, k: &str| {
        o?.get(k)?
            .as_str()
            .filter(|v| !v.is_empty())
            .map(str::to_owned)
    };
    let u = |o: Option<&Value>, k: &str| o?.get(k)?.as_u64();
    let gib = |o: Option<&Value>, k: &str| {
        u(o, k)
            .filter(|&b| b > 0)
            .map(|b| round_metric(b as f64 / GIB_F64, 4))
    };

    let prov = ServeProvenance {
        model_name: s(rt, "model_name"),
        max_ctx: u(rt, "max_ctx"),
        moe_quant: s(rt, "moe_quant"),
        dflash2_enabled: rt.and_then(|r| r.get("dflash2_enabled")?.as_bool()),
        vram_used_gib: gib(rt, "vram_used_bytes"),
        vram_cap_gib: gib(rt, "vram_cap_bytes"),
        gpu_vram_total_gib: gib(hw, "gpu_vram_total_bytes"),
        gpu_clock_mhz: u(hw, "gpu_clock_mhz"),
        gpu_temp_pkg_c: hw.and_then(|h| h.get("gpu_temp_pkg_c")?.as_f64()),
    };
    let has_prov = prov.model_name.is_some()
        || prov.max_ctx.is_some()
        || prov.vram_used_gib.is_some()
        || prov.gpu_vram_total_gib.is_some();

    let vram = u(hw, "gpu_vram_resident_bytes")
        .or_else(|| u(rt, "vram_used_bytes"))
        .unwrap_or(0);
    let gtt = u(hw, "gpu_gtt_resident_bytes").unwrap_or(0);
    let drm_tot = vram
        .saturating_add(gtt)
        .saturating_add(u(hw, "gpu_system_resident_bytes").unwrap_or(0));
    let rss = u(host, "mem_used_bytes").unwrap_or(0);
    let mem = (drm_tot > 0 || rss > 0).then(|| PeakMemoryMetrics {
        peak_drm_vram_gib: round_metric(vram as f64 / GIB_F64, 4),
        peak_drm_gtt_gib: round_metric(gtt as f64 / GIB_F64, 4),
        peak_drm_total_gib: round_metric(drm_tot as f64 / GIB_F64, 4),
        peak_rss_gib: round_metric(rss as f64 / GIB_F64, 4),
        peak_total_gib: round_metric(drm_tot.saturating_add(rss) as f64 / GIB_F64, 4),
        samples: 1,
        source: "api_metrics".to_owned(),
    });
    (has_prov.then_some(prov), mem)
}

#[derive(Debug, Clone)]
struct TurnSample {
    prompt_tokens: u64,
    completion_tokens: u64,
    cached_tokens: u64,
    ttft_ms: f64,
    tpot_ms: Option<f64>,
    decode_tok_s: Option<f64>,
    e2e_ms: f64,
    itl_ms: Vec<f64>,
    spec_accept_rate: Option<f64>,
    spec_avg_k: Option<f64>,
    spec_tokens_per_step: Option<f64>,
}

async fn execute_conversation(
    client: &HttpDaemonClient,
    config: &BenchServeConfig,
    prompt_idx: usize,
    shared_system: Option<&str>,
) -> (Vec<TurnSample>, Vec<String>) {
    let turns = config.multi_turn.max(1);
    let mut messages = Vec::with_capacity(turns * 2 + 1);
    if let Some(sys) = shared_system {
        messages.push(json!({ "role": "system", "content": sys }));
    }
    let (mut samples, mut errors) = (Vec::with_capacity(turns), Vec::new());
    let user_target = if shared_system.is_some() {
        (config.isl / 2).max(16)
    } else {
        config.isl.max(8)
    };

    for turn in 0..turns {
        messages.push(json!({ "role": "user", "content": build_user_prompt(config.seed, prompt_idx, turn, user_target) }));
        let extra_body = config
            .ignore_eos
            .then(|| Map::from_iter([("ignore_eos".into(), Value::Bool(true))]));
        let req = ChatCompletionRequest {
            messages: messages.clone(),
            max_tokens: config.osl.max(1),
            temperature: 0.0,
            tools: None,
            extra_body,
        };
        match client
            .chat_completion(&config.model, ResponseMode::Stream, &req)
            .await
        {
            Ok(resp) => {
                let e2e_ms = resp.wall_s * 1000.0;
                let ttft_ms = resp.ttft_ms.unwrap_or(e2e_ms);
                let prompt_tokens = resp.prompt_tokens.unwrap_or(config.isl as u64);
                let completion_tokens = resp
                    .completion_tokens
                    .unwrap_or(resp.sse_token_chunks as u64);
                let (tpot_ms, decode_tok_s) = if completion_tokens > 1 {
                    let span = (e2e_ms - ttft_ms).max(0.0);
                    if span > 0.0 {
                        let tpot = span / ((completion_tokens - 1) as f64);
                        (Some(tpot), Some(1000.0 / tpot))
                    } else {
                        (None, None)
                    }
                } else {
                    (None, None)
                };
                let t = resp.timings.as_ref();
                let f = |k: &str| t.and_then(|v| v.get(k)?.as_f64()).filter(|v| v.is_finite());
                samples.push(TurnSample {
                    prompt_tokens,
                    completion_tokens,
                    cached_tokens: resp.cached_tokens,
                    ttft_ms,
                    tpot_ms,
                    decode_tok_s,
                    e2e_ms,
                    itl_ms: resp.itl_ms,
                    spec_accept_rate: f("accept_rate"),
                    spec_avg_k: f("avg_k"),
                    spec_tokens_per_step: f("tokens_per_step"),
                });
                if turn + 1 < turns {
                    let reply = if resp.content.is_empty() {
                        "ok"
                    } else {
                        resp.content.as_str()
                    };
                    messages.push(json!({ "role": "assistant", "content": reply }));
                }
            }
            Err(err) => {
                errors.push(format!("prompt[{prompt_idx}] turn[{turn}]: {err:#}"));
                break;
            }
        }
    }
    (samples, errors)
}

/// Runs the native online concurrency serving benchmark against `client`.
pub async fn run_bench_serve(
    client: &HttpDaemonClient,
    config: &BenchServeConfig,
) -> Result<BenchServeReport> {
    let monitor = config.server_pid.map(|pid| {
        ProcMemoryMonitor::spawn_proc(
            pid,
            None,
            Duration::from_millis(250),
            PathBuf::from("/proc"),
        )
    });
    run_bench_serve_inner(client, config, monitor).await
}

/// Runs `xedeek bench serve` with an injected [`MemoryProbeFn`] seam for deterministic tests.
pub async fn run_bench_serve_with_memory_probe(
    client: &HttpDaemonClient,
    config: &BenchServeConfig,
    probe: MemoryProbeFn,
) -> Result<BenchServeReport> {
    let monitor = Some(ProcMemoryMonitor::spawn_with_probe(
        None,
        Duration::from_secs(60),
        probe,
    ));
    run_bench_serve_inner(client, config, monitor).await
}

fn validate_bench_serve_config(config: &BenchServeConfig) -> Result<()> {
    if config.concurrency == 0 || config.concurrency > 16 {
        bail!("--concurrency must be in 1..=16");
    }
    for (flag, val) in [
        ("--prompts", config.prompts),
        ("--isl", config.isl),
        ("--osl", config.osl),
        ("--multi-turn", config.multi_turn),
    ] {
        if val == 0 {
            bail!("{flag} must be >= 1");
        }
    }
    Ok(())
}

async fn run_serve_workers(
    client: &HttpDaemonClient,
    config: &BenchServeConfig,
) -> Result<(Vec<TurnSample>, Vec<String>, f64)> {
    let shared_system = (config.multi_turn > 1).then(|| {
        Arc::new(build_shared_system_prompt(
            config.seed,
            ((config.isl * 2) / 5).max(16),
        ))
    });
    for w in 0..config.warmup {
        let _ = execute_conversation(
            client,
            config,
            1_000_000 + w,
            shared_system.as_deref().map(String::as_str),
        )
        .await;
    }

    let next_idx = Arc::new(AtomicUsize::new(0));
    let (client_arc, config_arc) = (Arc::new(client.clone()), Arc::new(config.clone()));
    let bench_start = Instant::now();
    let handles: Vec<_> = (0..config.concurrency.min(config.prompts))
        .map(|_| {
            let (ni, c, cfg, sys) = (
                Arc::clone(&next_idx),
                Arc::clone(&client_arc),
                Arc::clone(&config_arc),
                shared_system.clone(),
            );
            tokio::spawn(async move {
                let (mut ls, mut le) = (Vec::new(), Vec::new());
                loop {
                    let idx = ni.fetch_add(1, Ordering::Relaxed);
                    if idx >= cfg.prompts {
                        break;
                    }
                    let (s, e) =
                        execute_conversation(&c, &cfg, idx, sys.as_deref().map(String::as_str))
                            .await;
                    ls.extend(s);
                    le.extend(e);
                }
                (ls, le)
            })
        })
        .collect();

    let (mut all_samples, mut all_errors) = (
        Vec::with_capacity(config.prompts * config.multi_turn),
        Vec::new(),
    );
    for h in handles {
        let (s, e) = h.await.context("bench serve worker task panicked")?;
        all_samples.extend(s);
        all_errors.extend(e);
    }
    Ok((all_samples, all_errors, bench_start.elapsed().as_secs_f64()))
}

fn summarize_speculative(samples: &[TurnSample]) -> Option<SpecSummary> {
    let spec_ars: Vec<f64> = samples.iter().filter_map(|s| s.spec_accept_rate).collect();
    let spec_aks: Vec<f64> = samples.iter().filter_map(|s| s.spec_avg_k).collect();
    let spec_tps: Vec<f64> = samples
        .iter()
        .filter_map(|s| s.spec_tokens_per_step)
        .collect();
    let spec_n = spec_ars.len().max(spec_aks.len()).max(spec_tps.len());
    let mean = |v: &[f64]| {
        if v.is_empty() {
            0.0
        } else {
            v.iter().sum::<f64>() / v.len() as f64
        }
    };
    (spec_n > 0).then(|| SpecSummary {
        accept_rate_mean: round_metric(mean(&spec_ars), 4),
        avg_k_mean: round_metric(mean(&spec_aks), 2),
        tokens_per_step_mean: round_metric(mean(&spec_tps), 2),
        samples: spec_n,
    })
}

async fn run_bench_serve_inner(
    client: &HttpDaemonClient,
    config: &BenchServeConfig,
    memory_monitor: Option<ProcMemoryMonitor>,
) -> Result<BenchServeReport> {
    validate_bench_serve_config(config)?;
    let (all_samples, all_errors, total_wall_s) = run_serve_workers(client, config).await?;

    let proc_memory = match memory_monitor {
        Some(m) => Some(m.stop().await.bench_metrics("proc_pid")),
        None => None,
    };
    let (server_provenance, api_memory) = client
        .fetch_api_metrics()
        .await
        .map_or((None, None), |val| parse_api_metrics_provenance(&val));

    let completed_requests = all_samples.len();
    let total_input_tokens: u64 = all_samples.iter().map(|s| s.prompt_tokens).sum();
    let total_output_tokens: u64 = all_samples.iter().map(|s| s.completion_tokens).sum();
    let total_cached_tokens: u64 = all_samples.iter().map(|s| s.cached_tokens).sum();

    let ttft_ms =
        MetricSummary::from_samples(&all_samples.iter().map(|s| s.ttft_ms).collect::<Vec<_>>());
    let tpot_ms = MetricSummary::from_samples(
        &all_samples
            .iter()
            .filter_map(|s| s.tpot_ms)
            .collect::<Vec<_>>(),
    );
    let itl_ms = MetricSummary::from_samples(
        &all_samples
            .iter()
            .flat_map(|s| s.itl_ms.iter().copied())
            .collect::<Vec<_>>(),
    );
    let e2e_ms =
        MetricSummary::from_samples(&all_samples.iter().map(|s| s.e2e_ms).collect::<Vec<_>>());
    let per_user_decode_tok_s = MetricSummary::from_samples(
        &all_samples
            .iter()
            .filter_map(|s| s.decode_tok_s)
            .collect::<Vec<_>>(),
    );

    let inv_wall = if total_wall_s > 0.0 {
        1.0 / total_wall_s
    } else {
        0.0
    };
    let prompt_cache_hit_pct = if total_input_tokens > 0 {
        round_metric(
            ((total_cached_tokens as f64) * 100.0 / (total_input_tokens as f64)).clamp(0.0, 100.0),
            2,
        )
    } else {
        0.0
    };

    Ok(BenchServeReport {
        schema_version: BENCH_SERVE_SCHEMA_VERSION,
        timestamp_utc: timestamp_iso8601_utc(),
        xedeek_version: xedeek_core::XEDEEK_VERSION.to_owned(),
        base_url: client.base_url().to_owned(),
        model: config.model.clone(),
        config: BenchServeSummaryConfig {
            concurrency: config.concurrency,
            isl: config.isl,
            osl: config.osl,
            prompts: config.prompts,
            warmup: config.warmup,
            multi_turn: config.multi_turn,
            ignore_eos: config.ignore_eos,
            seed: config.seed,
        },
        completed_requests,
        failed_requests: all_errors.len(),
        total_wall_s: round_metric(total_wall_s, 4),
        total_input_tokens,
        total_output_tokens,
        total_cached_tokens,
        ttft_ms,
        tpot_ms,
        itl_ms,
        e2e_ms,
        per_user_decode_tok_s,
        system_output_tok_s: round_metric(total_output_tokens as f64 * inv_wall, 2),
        system_input_tok_s: round_metric(total_input_tokens as f64 * inv_wall, 2),
        request_throughput_req_s: round_metric(completed_requests as f64 * inv_wall, 3),
        prompt_cache_hit_pct,
        speculative: summarize_speculative(&all_samples),
        peak_memory: proc_memory.or(api_memory),
        server_provenance,
        errors: all_errors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_system_and_user_prompts_are_deterministic_and_salted() {
        let s1 = build_shared_system_prompt(42, 64);
        assert_eq!(s1, build_shared_system_prompt(42, 64));
        assert!(s1.contains("seed=42"));

        let u0 = build_user_prompt(42, 0, 0, 32);
        assert_ne!(u0, build_user_prompt(42, 1, 0, 32));
        assert_ne!(u0, build_user_prompt(42, 0, 1, 32));
        assert_eq!(u0, build_user_prompt(42, 0, 0, 32));
    }

    #[test]
    fn parse_api_metrics_provenance_extracts_runtime_and_memory() {
        let gib = 1024 * 1024 * 1024u64;
        let payload = json!({
            "runtime": { "model_name": "qwen4-35b-a3b", "max_ctx": 65536, "moe_quant": "w3_gu_w4_dn", "dflash2_enabled": true, "vram_used_bytes": 14 * gib, "vram_cap_bytes": 15 * gib },
            "hardware": { "gpu_vram_total_bytes": 16 * gib, "gpu_vram_resident_bytes": 13 * gib, "gpu_gtt_resident_bytes": gib, "gpu_clock_mhz": 2400, "gpu_temp_pkg_c": 61.5 },
            "host": { "mem_used_bytes": 24 * gib }
        });
        let (prov_opt, mem_opt) = parse_api_metrics_provenance(&payload);
        let p = prov_opt.expect("provenance");
        assert_eq!(
            (
                p.model_name.as_deref(),
                p.max_ctx,
                p.moe_quant.as_deref(),
                p.dflash2_enabled,
                p.gpu_clock_mhz
            ),
            (
                Some("qwen4-35b-a3b"),
                Some(65536),
                Some("w3_gu_w4_dn"),
                Some(true),
                Some(2400)
            )
        );
        let m = mem_opt.expect("memory");
        assert_eq!(m.source, "api_metrics");
        assert!(
            (m.peak_drm_vram_gib - 13.0).abs() < 1e-6
                && (m.peak_drm_gtt_gib - 1.0).abs() < 1e-6
                && (m.peak_drm_total_gib - 14.0).abs() < 1e-6
                && (m.peak_rss_gib - 24.0).abs() < 1e-6
        );
    }
}

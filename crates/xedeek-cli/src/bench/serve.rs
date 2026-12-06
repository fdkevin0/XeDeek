//! Native zero-Python online concurrency benchmark (`xedeek bench serve`).
//!
//! Drives `1..=16` concurrent SSE streaming OpenAI `/v1/chat/completions` workers against
//! a live server, computing client-side TTFT/TPOT/ITL/E2E distributions, throughput,
//! prefix-cache hit ratio, speculative acceptance stats, `/api/metrics` provenance,
//! and peak Linux DRM VRAM/GTT + `VmRSS` memory residency.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use xedeek_runtime::telemetry::{round_metric, timestamp_iso8601_utc};

use crate::bench::stats::{MetricSummary, PeakMemoryMetrics, PeakMemoryMonitor};
use crate::qualify::client::{ChatCompletionRequest, OpenAiQualifyClient};
use crate::qualify::memory::MemoryProbeFn;

/// Canonical JSON schema version emitted by `xedeek bench serve`.
pub const BENCH_SERVE_SCHEMA_VERSION: u32 = 2;

const GIB_F64: f64 = 1024.0 * 1024.0 * 1024.0;

/// Common single-token English words used for deterministic synthetic prompts without
/// requiring a local tokenizer file.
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
    /// OpenAI-compatible server base URL (e.g. `http://127.0.0.1:8080`).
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

/// Echoed benchmark configuration block inside [`BenchServeReport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchServeSummaryConfig {
    /// Concurrency level `B`.
    pub concurrency: usize,
    /// Target input sequence length in approximate tokens.
    pub isl: usize,
    /// Target output sequence length (`max_tokens`).
    pub osl: usize,
    /// Number of measured prompt chains.
    pub prompts: usize,
    /// Number of warmup requests executed before measurement.
    pub warmup: usize,
    /// Turns per conversation (`1` = single-turn).
    pub multi_turn: usize,
    /// Whether `"ignore_eos": true` was sent.
    pub ignore_eos: bool,
    /// Seed used for deterministic prompt generation.
    pub seed: u64,
}

/// Aggregated speculative decoding metrics extracted from server response `timings`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct SpecSummary {
    /// Mean speculative acceptance rate (`alpha`, `0.0..=1.0`).
    pub accept_rate_mean: f64,
    /// Mean speculative draft burst length `K`.
    pub avg_k_mean: f64,
    /// Mean emitted tokens per verification step.
    pub tokens_per_step_mean: f64,
    /// Number of responses carrying speculative timing telemetry.
    pub samples: usize,
}

/// Optional server & hardware provenance fetched from `GET /api/metrics`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ServeProvenance {
    /// Served model name reported by `/api/metrics` `runtime.model_name`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_name: Option<String>,
    /// Configured `max_ctx` reported by `/api/metrics`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_ctx: Option<u64>,
    /// Configured MoE weight quantization mode reported by `/api/metrics`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moe_quant: Option<String>,
    /// Whether DFlash2/speculative drafting is enabled on the server.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dflash2_enabled: Option<bool>,
    /// Server-reported static VRAM allocation in GiB.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_used_gib: Option<f64>,
    /// Server-reported VRAM cap in GiB.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_cap_gib: Option<f64>,
    /// Total GPU VRAM in GiB reported by `/api/metrics` `hardware`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_vram_total_gib: Option<f64>,
    /// GPU clock in MHz reported by `/api/metrics` `hardware`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_clock_mhz: Option<u64>,
    /// GPU package temperature in Celsius reported by `/api/metrics` `hardware`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_temp_pkg_c: Option<f64>,
}

/// Structured schema-v2 JSON report produced by `xedeek bench serve`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchServeReport {
    /// Report schema version (`2`).
    pub schema_version: u32,
    /// UTC RFC-3339 timestamp when the benchmark finished.
    pub timestamp_utc: String,
    /// XeDeek CLI crate version (`CARGO_PKG_VERSION`).
    pub xedeek_version: String,
    /// Normalized OpenAI server base URL ending in `/v1`.
    pub base_url: String,
    /// Target model identifier benchmarked.
    pub model: String,
    /// Echoed benchmark configuration knobs.
    pub config: BenchServeSummaryConfig,
    /// Number of successfully completed chat turns.
    pub completed_requests: usize,
    /// Number of failed chat turns.
    pub failed_requests: usize,
    /// Total timed wall-clock window in seconds across all measured workers.
    pub total_wall_s: f64,
    /// Total prompt tokens across completed turns.
    pub total_input_tokens: u64,
    /// Total generated completion tokens across completed turns.
    pub total_output_tokens: u64,
    /// Total prompt tokens served from prefix cache (`usage.prompt_tokens_details.cached_tokens`).
    pub total_cached_tokens: u64,
    /// Client-side Time To First Token distribution in milliseconds.
    pub ttft_ms: MetricSummary,
    /// Client-side Time Per Output Token distribution in milliseconds (`(E2E - TTFT) / (OSL - 1)`).
    pub tpot_ms: MetricSummary,
    /// Client-side Inter-Token/Chunk Latency distribution in milliseconds.
    pub itl_ms: MetricSummary,
    /// Client-side End-to-End request latency distribution in milliseconds.
    pub e2e_ms: MetricSummary,
    /// Per-user decode throughput distribution in tokens/second (`1000 / TPOT`).
    pub per_user_decode_tok_s: MetricSummary,
    /// Aggregate system output throughput in tokens/second (`total_output_tokens / total_wall_s`).
    pub system_output_tok_s: f64,
    /// Aggregate system input throughput in tokens/second (`total_input_tokens / total_wall_s`).
    pub system_input_tok_s: f64,
    /// Aggregate completed request throughput in requests/second (`completed_requests / total_wall_s`).
    pub request_throughput_req_s: f64,
    /// Aggregate prompt prefix-cache hit percentage (`0.0..=100.0`).
    pub prompt_cache_hit_pct: f64,
    /// Optional aggregated speculative decoding stats from response `timings`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speculative: Option<SpecSummary>,
    /// Optional peak Linux DRM VRAM/GTT + `VmRSS` metrics (from `--server-pid` or `/api/metrics`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_memory: Option<PeakMemoryMetrics>,
    /// Optional server/hardware provenance fetched from `/api/metrics`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server_provenance: Option<ServeProvenance>,
    /// Sample error messages if any requests failed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub errors: Vec<String>,
}

impl BenchServeReport {
    /// Writes this report atomically as pretty-printed JSON to `path`, creating parent directories if needed.
    pub fn write_json(&self, path: &Path) -> Result<()> {
        let rendered = serde_json::to_string_pretty(self)
            .context("failed to serialize BenchServeReport to JSON")?;
        xedeek_core::write_atomic(path, format!("{rendered}\n").as_bytes())
            .with_context(|| format!("failed to write serving bench report to {}", path.display()))
    }
}

fn synth_words(rng: &mut ChaCha8Rng, count: usize) -> String {
    let mut out = String::with_capacity(count.saturating_mul(7));
    for i in 0..count {
        if i > 0 {
            out.push(' ');
        }
        let idx = rng.random_range(0..SYNTH_WORDS.len());
        out.push_str(SYNTH_WORDS[idx]);
    }
    out
}

/// Builds deterministic shared system prompt text for multi-turn runs.
///
/// Keyed strictly by `seed` so all turns (and concurrent conversations) share an identical
/// leading system prompt prefix.
#[must_use]
pub fn build_shared_system_prompt(seed: u64, target_tokens: usize) -> String {
    let words = target_tokens.max(16);
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x5359_535F_5052_4F4D);
    let body = synth_words(&mut rng, words.saturating_sub(8));
    format!("You are a deterministic benchmark assistant (seed={seed}). Context: {body}")
}

/// Builds a uniquely salted single-turn or multi-turn user message targeting `target_tokens` words.
#[must_use]
pub fn build_user_prompt(
    seed: u64,
    prompt_idx: usize,
    turn_idx: usize,
    target_tokens: usize,
) -> String {
    let words = target_tokens.max(8);
    let mixed = seed
        ^ (prompt_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (turn_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ 0x5553_4552_5F54_5552;
    let mut rng = ChaCha8Rng::seed_from_u64(mixed);
    let body = synth_words(&mut rng, words.saturating_sub(8));
    format!(
        "[bench-req-{prompt_idx:04}-t{turn_idx:02} seed={seed}] Summarize this sequence: {body}"
    )
}

/// Parses optional server provenance and fallback memory metrics from a `/api/metrics` JSON object.
#[must_use]
pub fn parse_api_metrics_provenance(
    val: &Value,
) -> (Option<ServeProvenance>, Option<PeakMemoryMetrics>) {
    let runtime = val.get("runtime");
    let hardware = val.get("hardware");
    let host = val.get("host");

    let prov = ServeProvenance {
        model_name: runtime
            .and_then(|r| r.get("model_name"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned),
        max_ctx: runtime
            .and_then(|r| r.get("max_ctx"))
            .and_then(Value::as_u64),
        moe_quant: runtime
            .and_then(|r| r.get("moe_quant"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned),
        dflash2_enabled: runtime
            .and_then(|r| r.get("dflash2_enabled"))
            .and_then(Value::as_bool),
        vram_used_gib: runtime
            .and_then(|r| r.get("vram_used_bytes"))
            .and_then(Value::as_u64)
            .filter(|&b| b > 0)
            .map(|b| round_metric(b as f64 / GIB_F64, 4)),
        vram_cap_gib: runtime
            .and_then(|r| r.get("vram_cap_bytes"))
            .and_then(Value::as_u64)
            .filter(|&b| b > 0)
            .map(|b| round_metric(b as f64 / GIB_F64, 4)),
        gpu_vram_total_gib: hardware
            .and_then(|h| h.get("gpu_vram_total_bytes"))
            .and_then(Value::as_u64)
            .filter(|&b| b > 0)
            .map(|b| round_metric(b as f64 / GIB_F64, 4)),
        gpu_clock_mhz: hardware
            .and_then(|h| h.get("gpu_clock_mhz"))
            .and_then(Value::as_u64),
        gpu_temp_pkg_c: hardware
            .and_then(|h| h.get("gpu_temp_pkg_c"))
            .and_then(Value::as_f64),
    };
    let has_prov = prov.model_name.is_some()
        || prov.max_ctx.is_some()
        || prov.vram_used_gib.is_some()
        || prov.gpu_vram_total_gib.is_some();

    let vram_bytes = hardware
        .and_then(|h| h.get("gpu_vram_resident_bytes"))
        .and_then(Value::as_u64)
        .or_else(|| {
            runtime
                .and_then(|r| r.get("vram_used_bytes"))
                .and_then(Value::as_u64)
        })
        .unwrap_or(0);
    let gtt_bytes = hardware
        .and_then(|h| h.get("gpu_gtt_resident_bytes"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let sys_bytes = hardware
        .and_then(|h| h.get("gpu_system_resident_bytes"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let drm_total = vram_bytes
        .saturating_add(gtt_bytes)
        .saturating_add(sys_bytes);
    let rss_bytes = host
        .and_then(|h| h.get("mem_used_bytes"))
        .and_then(Value::as_u64)
        .unwrap_or(0);

    let mem = if drm_total > 0 || rss_bytes > 0 {
        Some(PeakMemoryMetrics {
            peak_drm_vram_gib: round_metric(vram_bytes as f64 / GIB_F64, 4),
            peak_drm_gtt_gib: round_metric(gtt_bytes as f64 / GIB_F64, 4),
            peak_drm_total_gib: round_metric(drm_total as f64 / GIB_F64, 4),
            peak_rss_gib: round_metric(rss_bytes as f64 / GIB_F64, 4),
            peak_total_gib: round_metric(drm_total.saturating_add(rss_bytes) as f64 / GIB_F64, 4),
            samples: 1,
            source: "api_metrics".to_owned(),
        })
    } else {
        None
    };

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
    client: &OpenAiQualifyClient,
    config: &BenchServeConfig,
    prompt_idx: usize,
    shared_system: Option<&str>,
) -> (Vec<TurnSample>, Vec<String>) {
    let turns = config.multi_turn.max(1);
    let mut messages: Vec<Value> = Vec::with_capacity(turns * 2 + 1);
    if let Some(sys) = shared_system {
        messages.push(json!({ "role": "system", "content": sys }));
    }

    let mut samples = Vec::with_capacity(turns);
    let mut errors = Vec::new();
    let user_target = if shared_system.is_some() {
        (config.isl / 2).max(16)
    } else {
        config.isl.max(8)
    };

    for turn in 0..turns {
        let user_text = build_user_prompt(config.seed, prompt_idx, turn, user_target);
        messages.push(json!({ "role": "user", "content": user_text }));

        let extra_body = if config.ignore_eos {
            let mut m = Map::new();
            m.insert("ignore_eos".to_owned(), Value::Bool(true));
            Some(m)
        } else {
            None
        };

        let req = ChatCompletionRequest {
            messages: messages.clone(),
            max_tokens: config.osl.max(1),
            temperature: 0.0,
            tools: None,
            extra_body,
        };

        match client.chat(&req).await {
            Ok(resp) => {
                let e2e_ms = resp.wall_s * 1000.0;
                let ttft_ms = resp.ttft_ms.unwrap_or(e2e_ms);
                let prompt_tokens = resp.prompt_tokens.unwrap_or(config.isl as u64);
                let completion_tokens = resp
                    .completion_tokens
                    .unwrap_or(resp.sse_token_chunks as u64);
                let (tpot_ms, decode_tok_s) = if completion_tokens > 1 {
                    let decode_span_ms = (e2e_ms - ttft_ms).max(0.0);
                    if decode_span_ms > 0.0 {
                        let tpot = decode_span_ms / ((completion_tokens - 1) as f64);
                        (Some(tpot), Some(1000.0 / tpot))
                    } else {
                        (None, None)
                    }
                } else {
                    (None, None)
                };

                let (spec_accept_rate, spec_avg_k, spec_tokens_per_step) =
                    if let Some(ref t) = resp.timings {
                        let ar = t.get("accept_rate").and_then(Value::as_f64);
                        let ak = t.get("avg_k").and_then(Value::as_f64);
                        let tps = t.get("tokens_per_step").and_then(Value::as_f64);
                        // Only treat as speculative telemetry if avg_k or tokens_per_step or positive accept_rate is present.
                        if ak.is_some() || tps.is_some() || ar.is_some_and(|v| v > 0.0) {
                            (ar, ak, tps)
                        } else {
                            (None, None, None)
                        }
                    } else {
                        (None, None, None)
                    };

                samples.push(TurnSample {
                    prompt_tokens,
                    completion_tokens,
                    cached_tokens: resp.cached_tokens,
                    ttft_ms,
                    tpot_ms,
                    decode_tok_s,
                    e2e_ms,
                    itl_ms: resp.itl_ms,
                    spec_accept_rate,
                    spec_avg_k,
                    spec_tokens_per_step,
                });

                if turn + 1 < turns {
                    let reply = if resp.content.is_empty() {
                        "acknowledged".to_owned()
                    } else {
                        resp.content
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
    client: &OpenAiQualifyClient,
    config: &BenchServeConfig,
) -> Result<BenchServeReport> {
    let monitor = config.server_pid.map(|pid| {
        PeakMemoryMonitor::spawn_proc(
            pid,
            Duration::from_millis(250),
            PathBuf::from("/proc"),
            "proc_pid",
        )
    });
    run_bench_serve_inner(client, config, monitor).await
}

/// Runs `xedeek bench serve` with an injected [`MemoryProbeFn`] seam for deterministic tests.
pub async fn run_bench_serve_with_memory_probe(
    client: &OpenAiQualifyClient,
    config: &BenchServeConfig,
    probe: MemoryProbeFn,
) -> Result<BenchServeReport> {
    let monitor = Some(PeakMemoryMonitor::spawn_with_probe(
        Duration::from_secs(60),
        "proc_pid",
        probe,
    ));
    run_bench_serve_inner(client, config, monitor).await
}

async fn run_bench_serve_inner(
    client: &OpenAiQualifyClient,
    config: &BenchServeConfig,
    memory_monitor: Option<PeakMemoryMonitor>,
) -> Result<BenchServeReport> {
    if config.concurrency == 0 || config.concurrency > 16 {
        bail!("--concurrency must be in 1..=16");
    }
    if config.prompts == 0 {
        bail!("--prompts must be >= 1");
    }
    if config.isl == 0 {
        bail!("--isl must be >= 1");
    }
    if config.osl == 0 {
        bail!("--osl must be >= 1");
    }
    if config.multi_turn == 0 {
        bail!("--multi-turn must be >= 1");
    }

    let shared_system: Option<Arc<String>> = if config.multi_turn > 1 {
        let sys_tokens = ((config.isl * 2) / 5).max(16);
        Some(Arc::new(build_shared_system_prompt(
            config.seed,
            sys_tokens,
        )))
    } else {
        None
    };

    // Unmeasured warmup requests (distinct negative/high index range so they do not pollute cold slots).
    for w in 0..config.warmup {
        let warmup_idx = 1_000_000usize.saturating_add(w);
        let (_, _) = execute_conversation(
            client,
            config,
            warmup_idx,
            shared_system.as_deref().map(String::as_str),
        )
        .await;
    }

    let next_idx = Arc::new(AtomicUsize::new(0));
    let worker_count = config.concurrency.min(config.prompts);
    let client_arc = Arc::new(client.clone());
    let config_arc = Arc::new(config.clone());

    let bench_start = Instant::now();
    let mut handles = Vec::with_capacity(worker_count);
    for _ in 0..worker_count {
        let next_idx = Arc::clone(&next_idx);
        let client_w = Arc::clone(&client_arc);
        let config_w = Arc::clone(&config_arc);
        let sys_w = shared_system.clone();
        handles.push(tokio::spawn(async move {
            let mut local_samples = Vec::new();
            let mut local_errors = Vec::new();
            loop {
                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                if idx >= config_w.prompts {
                    break;
                }
                let (s, e) = execute_conversation(
                    &client_w,
                    &config_w,
                    idx,
                    sys_w.as_deref().map(String::as_str),
                )
                .await;
                local_samples.extend(s);
                local_errors.extend(e);
            }
            (local_samples, local_errors)
        }));
    }

    let mut all_samples = Vec::with_capacity(config.prompts * config.multi_turn);
    let mut all_errors = Vec::new();
    for handle in handles {
        let (s, e) = handle.await.context("bench serve worker task panicked")?;
        all_samples.extend(s);
        all_errors.extend(e);
    }
    let total_wall_s = bench_start.elapsed().as_secs_f64();

    let proc_memory = match memory_monitor {
        Some(m) => Some(m.stop_and_summary().await),
        None => None,
    };

    // Best-effort `/api/metrics` query for server provenance and fallback memory metrics.
    let (server_provenance, api_memory) = match client.fetch_api_metrics().await {
        Ok(val) => parse_api_metrics_provenance(&val),
        Err(_) => (None, None),
    };
    let peak_memory = proc_memory.or(api_memory);

    let completed_requests = all_samples.len();
    let failed_requests = all_errors.len();
    let total_input_tokens: u64 = all_samples.iter().map(|s| s.prompt_tokens).sum();
    let total_output_tokens: u64 = all_samples.iter().map(|s| s.completion_tokens).sum();
    let total_cached_tokens: u64 = all_samples.iter().map(|s| s.cached_tokens).sum();

    let ttft_vals: Vec<f64> = all_samples.iter().map(|s| s.ttft_ms).collect();
    let tpot_vals: Vec<f64> = all_samples.iter().filter_map(|s| s.tpot_ms).collect();
    let decode_tok_s_vals: Vec<f64> = all_samples.iter().filter_map(|s| s.decode_tok_s).collect();
    let e2e_vals: Vec<f64> = all_samples.iter().map(|s| s.e2e_ms).collect();
    let mut itl_vals = Vec::new();
    for s in &all_samples {
        itl_vals.extend_from_slice(&s.itl_ms);
    }

    let ttft_ms = MetricSummary::from_samples(&ttft_vals);
    let tpot_ms = MetricSummary::from_samples(&tpot_vals);
    let itl_ms = MetricSummary::from_samples(&itl_vals);
    let e2e_ms = MetricSummary::from_samples(&e2e_vals);
    let per_user_decode_tok_s = MetricSummary::from_samples(&decode_tok_s_vals);

    let inv_wall = if total_wall_s > 0.0 {
        1.0 / total_wall_s
    } else {
        0.0
    };
    let system_output_tok_s = round_metric((total_output_tokens as f64) * inv_wall, 2);
    let system_input_tok_s = round_metric((total_input_tokens as f64) * inv_wall, 2);
    let request_throughput_req_s = round_metric((completed_requests as f64) * inv_wall, 3);
    let prompt_cache_hit_pct = if total_input_tokens > 0 {
        round_metric(
            ((total_cached_tokens as f64) * 100.0 / (total_input_tokens as f64)).clamp(0.0, 100.0),
            2,
        )
    } else {
        0.0
    };

    let spec_ars: Vec<f64> = all_samples
        .iter()
        .filter_map(|s| s.spec_accept_rate)
        .collect();
    let spec_aks: Vec<f64> = all_samples.iter().filter_map(|s| s.spec_avg_k).collect();
    let spec_tps: Vec<f64> = all_samples
        .iter()
        .filter_map(|s| s.spec_tokens_per_step)
        .collect();
    let spec_samples = spec_ars.len().max(spec_aks.len()).max(spec_tps.len());
    let speculative = if spec_samples > 0 {
        let mean_of = |v: &[f64]| {
            if v.is_empty() {
                0.0
            } else {
                v.iter().sum::<f64>() / (v.len() as f64)
            }
        };
        Some(SpecSummary {
            accept_rate_mean: round_metric(mean_of(&spec_ars), 4),
            avg_k_mean: round_metric(mean_of(&spec_aks), 2),
            tokens_per_step_mean: round_metric(mean_of(&spec_tps), 2),
            samples: spec_samples,
        })
    } else {
        None
    };

    Ok(BenchServeReport {
        schema_version: BENCH_SERVE_SCHEMA_VERSION,
        timestamp_utc: timestamp_iso8601_utc(),
        xedeek_version: env!("CARGO_PKG_VERSION").to_owned(),
        base_url: client.base_url().to_owned(),
        model: client.model().to_owned(),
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
        failed_requests,
        total_wall_s: round_metric(total_wall_s, 4),
        total_input_tokens,
        total_output_tokens,
        total_cached_tokens,
        ttft_ms,
        tpot_ms,
        itl_ms,
        e2e_ms,
        per_user_decode_tok_s,
        system_output_tok_s,
        system_input_tok_s,
        request_throughput_req_s,
        prompt_cache_hit_pct,
        speculative,
        peak_memory,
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
        let s2 = build_shared_system_prompt(42, 64);
        assert_eq!(s1, s2);
        assert!(s1.contains("seed=42"));

        let u0 = build_user_prompt(42, 0, 0, 32);
        let u1 = build_user_prompt(42, 1, 0, 32);
        let u0_t1 = build_user_prompt(42, 0, 1, 32);
        assert_ne!(u0, u1);
        assert_ne!(u0, u0_t1);
        assert_eq!(u0, build_user_prompt(42, 0, 0, 32));
    }

    #[test]
    fn parse_api_metrics_provenance_extracts_runtime_and_memory() {
        let gib = 1024 * 1024 * 1024u64;
        let payload = json!({
            "runtime": {
                "model_name": "qwen4-35b-a3b",
                "max_ctx": 65536,
                "moe_quant": "w3_gu_w4_dn",
                "dflash2_enabled": true,
                "vram_used_bytes": 14 * gib,
                "vram_cap_bytes": 15 * gib
            },
            "hardware": {
                "gpu_vram_total_bytes": 16 * gib,
                "gpu_vram_resident_bytes": 13 * gib,
                "gpu_gtt_resident_bytes": gib,
                "gpu_clock_mhz": 2400,
                "gpu_temp_pkg_c": 61.5
            },
            "host": {
                "mem_used_bytes": 24 * gib
            }
        });
        let (prov_opt, mem_opt) = parse_api_metrics_provenance(&payload);
        let prov = prov_opt.expect("provenance parsed");
        assert_eq!(prov.model_name.as_deref(), Some("qwen4-35b-a3b"));
        assert_eq!(prov.max_ctx, Some(65536));
        assert_eq!(prov.moe_quant.as_deref(), Some("w3_gu_w4_dn"));
        assert_eq!(prov.dflash2_enabled, Some(true));
        assert_eq!(prov.gpu_clock_mhz, Some(2400));

        let mem = mem_opt.expect("memory parsed");
        assert_eq!(mem.source, "api_metrics");
        assert!((mem.peak_drm_vram_gib - 13.0).abs() < 1e-6);
        assert!((mem.peak_drm_gtt_gib - 1.0).abs() < 1e-6);
        assert!((mem.peak_drm_total_gib - 14.0).abs() < 1e-6);
        assert!((mem.peak_rss_gib - 24.0).abs() < 1e-6);
    }
}

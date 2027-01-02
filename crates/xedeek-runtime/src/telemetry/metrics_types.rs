//! Core telemetry data structures (`ModelRuntimeInfo`, `DaemonLifecycleSnapshot`,
//! `CompletedRequestRecord`) and formatting helpers.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::telemetry::hw_cost::HardwareCostMetrics;

/// Daemon model-lifecycle state exposed via `/api/metrics`, `/metrics`, and `dashboard.html`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DaemonStateKind {
    /// No model is loaded and GPU VRAM is released.
    #[default]
    Unloaded,
    /// A runner child process is starting and loading model weights.
    Loading,
    /// A model is loaded and ready to serve inference requests.
    Ready,
    /// Active requests are draining before unloading or switching models.
    Draining,
    /// The runner process is shutting down and releasing GPU memory.
    Unloading,
    /// The most recent load or runner transition failed.
    Failed,
}

impl DaemonStateKind {
    /// All daemon lifecycle states in canonical order.
    pub const ALL: [Self; 6] = [
        Self::Unloaded,
        Self::Loading,
        Self::Ready,
        Self::Draining,
        Self::Unloading,
        Self::Failed,
    ];

    /// Returns the lowercase wire and Prometheus label identifier for this state.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unloaded => "unloaded",
            Self::Loading => "loading",
            Self::Ready => "ready",
            Self::Draining => "draining",
            Self::Unloading => "unloading",
            Self::Failed => "failed",
        }
    }
}

impl fmt::Display for DaemonStateKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Sanitized message exposed on unauthenticated TCP endpoints (`/ready`, `/api/metrics`,
/// `/v1/chat/completions`, `/v1/completions`) when a daemon model transition fails.
///
/// Detailed internal errors (which may contain host filesystem paths, socket paths, or
/// OS/driver diagnostics) are preserved only on the owner-only `0600` UDS control plane.
pub const REDACTED_DAEMON_ERROR: &str =
    "Model failed to load; check daemon logs or run `xedeek status`";

/// Snapshot of the daemon's current model lifecycle and runner process state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DaemonLifecycleSnapshot {
    /// Current daemon lifecycle phase.
    pub state: DaemonStateKind,
    /// Identifier of the currently loaded model, if any.
    pub active_model: Option<String>,
    /// Identifier of the model being loaded or switched to, if any.
    pub target_model: Option<String>,
    /// Human-readable loading stage (e.g., `"spawning"`, `"loading_weights"`).
    pub loading_stage: Option<String>,
    /// OS process ID of the isolated runner child process, if active.
    pub runner_pid: Option<u32>,
    /// Whether the GPU is currently idle (e.g., parked in `gt-c0` with no active model/work).
    pub gpu_idle: bool,
    /// Remaining idle keep-alive seconds before automatic unload, if armed.
    pub keep_alive_remaining_s: Option<u64>,
    /// Most recent lifecycle transition error message, if any.
    pub last_error: Option<String>,
}

impl Default for DaemonLifecycleSnapshot {
    fn default() -> Self {
        Self {
            state: DaemonStateKind::Unloaded,
            active_model: None,
            target_model: None,
            loading_stage: None,
            runner_pid: None,
            gpu_idle: true,
            keep_alive_remaining_s: None,
            last_error: None,
        }
    }
}

/// Live external runtime status sampled on demand when rendering metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeStatus {
    /// Whether background mmap page-cache prewarming has completed.
    pub prewarm_complete: bool,
    /// Number of session log records dropped due to backpressure.
    pub session_log_dropped: u64,
}

impl Default for RuntimeStatus {
    fn default() -> Self {
        Self {
            prewarm_complete: true,
            session_log_dropped: 0,
        }
    }
}

/// Static model and runtime capacity metadata exposed via `/metrics` and `/api/metrics`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelRuntimeInfo {
    /// Served OpenAI model identifier.
    pub model_name: String,
    /// Maximum context length in tokens.
    pub max_ctx: i32,
    /// Hot expert VRAM capacity per layer.
    pub hot_cap: i32,
    /// Total MoE expert count per layer (`0` for dense).
    pub num_experts: i32,
    /// MoE quantization label (e.g., `"w3a16_g64+w4a16_g128"`).
    pub moe_quant: String,
    /// Effective weight precision summary (e.g., `"native (FP16)"` or `"native (NVFP4_G16+Q8_0)"`).
    #[serde(default)]
    pub weight_precision: String,
    /// Effective KV cache precision (e.g., `"Q8_0"`, `"Q4_0"`, `"K8V4"`).
    #[serde(default)]
    pub kv_precision: String,
    /// GPU VRAM currently allocated by the runtime in bytes.
    pub vram_used_bytes: u64,
    /// Configured or probed GPU VRAM cap in bytes.
    pub vram_cap_bytes: u64,
    /// Whether DFlash2 speculative drafting is enabled.
    pub dflash2_enabled: bool,
}

impl Default for ModelRuntimeInfo {
    fn default() -> Self {
        Self {
            model_name: "xedeek".into(),
            max_ctx: 0,
            hot_cap: 0,
            num_experts: 0,
            moe_quant: String::new(),
            weight_precision: String::new(),
            kv_precision: String::new(),
            vram_used_bytes: 0,
            vram_cap_bytes: 0,
            dflash2_enabled: false,
        }
    }
}

/// Completed inference request telemetry record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletedRequestRecord {
    /// Human-readable timestamp.
    pub timestamp: String,
    /// Client IP address or `"-"`.
    pub client: String,
    /// Whether SSE streaming was requested.
    pub stream: bool,
    /// Prompt token count.
    pub prompt_tokens: usize,
    /// Prompt tokens restored from prefix cache.
    pub cached_tokens: i32,
    /// Total generated completion tokens.
    pub gen_tokens: usize,
    /// Time to first token in milliseconds.
    pub ttft_ms: f64,
    /// Aggregate decode throughput in tokens/second.
    pub decode_tok_s: f64,
    /// Speculative draft token acceptance ratio (`0..=1`).
    pub accept_rate: f64,
    /// Overall MoE hot-expert VRAM hit rate (`< 0.0` means N/A).
    pub vram_hit_rate: f64,
    /// Sampling temperature.
    pub temperature: f32,
    /// OpenAI finish reason (`"stop"`, `"tool_calls"`, `"length"`, `"disconnect"`, `"shutdown"`, `"error"`).
    pub finish_reason: String,
    /// End-to-end wall-clock request duration in seconds.
    pub wall_s: f64,
    /// Queue wait before GPU execution in milliseconds.
    pub queue_wait_ms: f64,
    /// Compute prefill latency in milliseconds.
    pub prefill_ms: f64,
    /// Compute decode latency in milliseconds.
    pub decode_ms: f64,
    /// Mean time per output token in milliseconds.
    pub tpot_ms: f64,
    /// Speculative draft tokens proposed.
    pub spec_proposed_tokens: u64,
    /// Speculative draft tokens accepted.
    pub spec_accepted_tokens: u64,
    /// Speculative verification rounds executed.
    pub spec_verify_rounds: u64,
    /// MoE EPLB promotions during prefill.
    pub prefill_promotions: u64,
    /// MoE EPLB promotions during decode.
    pub decode_promotions: u64,
    /// Mean speculative draft burst length `K`.
    pub avg_k: f64,
    /// Mean emitted tokens per verification step.
    pub tokens_per_step: f64,
    /// Mean verification step latency in milliseconds.
    pub ms_per_step: f64,
    /// Decode-phase MoE VRAM hit rate (`< 0.0` means N/A).
    pub decode_vram_hit_rate: f64,
    /// Prefill-phase MoE VRAM hit rate (`< 0.0` means N/A).
    pub prefill_vram_hit_rate: f64,
    /// Prefix cache hit tier (`-1`=unset, `0`=miss, `1`=l1 VRAM, `2`=l2 NVMe).
    pub cache_tier: i32,
    /// Prefix KV restore latency in milliseconds.
    pub prefix_restore_ms: f64,
    /// Router wait latency during decode verify in milliseconds.
    pub route_wait_ms: f64,
    /// Cold CPU MoE latency during decode verify in milliseconds.
    pub cpu_cold_ms: f64,
    /// Measured DDR5 cold-expert bandwidth in GB/s.
    pub host_ram_gb_s: f64,
    /// Speculative draft execution latency in milliseconds.
    pub draft_ms: f64,
    /// Target LM-head projection & sampling latency in milliseconds.
    pub lm_head_ms: f64,
    /// Token commit & snapshot latency in milliseconds.
    pub commit_ms: f64,
    /// Residual decode telemetry bucket (`decode_ms - accounted_buckets`) in milliseconds
    /// (auto-computed if `<= 0` when `decode_ms > 0`); absorbs uninstrumented GPU/host time
    /// rather than measuring pure CPU submission overhead.
    pub submit_gap_ms: f64,
    /// Live Adaptive-K online RLS slope `beta1` in ms/token.
    pub adaptive_k_rls_slope_ms: f64,
    /// Cross-layer L3 expert prefetch recall (`< 0.0` means N/A).
    pub l3_prefetch_recall: f64,
    /// Histogram of chosen draft burst lengths `K` (`0..=8`).
    pub k_hist: [u64; 9],
    /// Actual 5-medium hardware cost and execution-physics diagnostics.
    #[serde(default)]
    pub hw: HardwareCostMetrics,
}

impl Default for CompletedRequestRecord {
    fn default() -> Self {
        Self {
            timestamp: String::new(),
            client: "-".into(),
            stream: false,
            prompt_tokens: 0,
            cached_tokens: 0,
            gen_tokens: 0,
            ttft_ms: 0.0,
            decode_tok_s: 0.0,
            accept_rate: 0.0,
            vram_hit_rate: -1.0,
            temperature: 0.0,
            finish_reason: "stop".into(),
            wall_s: 0.0,
            queue_wait_ms: 0.0,
            prefill_ms: 0.0,
            decode_ms: 0.0,
            tpot_ms: 0.0,
            spec_proposed_tokens: 0,
            spec_accepted_tokens: 0,
            spec_verify_rounds: 0,
            prefill_promotions: 0,
            decode_promotions: 0,
            avg_k: 0.0,
            tokens_per_step: 0.0,
            ms_per_step: 0.0,
            decode_vram_hit_rate: -1.0,
            prefill_vram_hit_rate: -1.0,
            cache_tier: -1,
            prefix_restore_ms: 0.0,
            route_wait_ms: 0.0,
            cpu_cold_ms: 0.0,
            host_ram_gb_s: 0.0,
            draft_ms: 0.0,
            lm_head_ms: 0.0,
            commit_ms: 0.0,
            submit_gap_ms: 0.0,
            adaptive_k_rls_slope_ms: 0.0,
            l3_prefetch_recall: -1.0,
            k_hist: [0; 9],
            hw: HardwareCostMetrics::default(),
        }
    }
}

pub use crate::telemetry::hw_cost::round_metric;

#[inline]
pub(crate) fn clamp_pos_finite(v: f64) -> f64 {
    if v.is_finite() && v > 0.0 {
        v
    } else {
        0.0
    }
}

/// Computes the residual decode telemetry bucket (`decode_ms - accounted_buckets`) clamped at
/// `0.0`. Despite the legacy `submit_gap_ms` JSON field name, this bucket represents all
/// uninstrumented GPU/host decode time rather than pure CPU submission overhead.
#[must_use]
pub fn compute_submit_gap_ms(
    decode_ms: f64,
    route_wait_ms: f64,
    cpu_cold_ms: f64,
    draft_ms: f64,
    lm_head_ms: f64,
    commit_ms: f64,
) -> f64 {
    let dec = clamp_pos_finite(decode_ms);
    if dec <= 0.0 {
        return 0.0;
    }
    let accounted: f64 = [route_wait_ms, cpu_cold_ms, draft_ms, lm_head_ms, commit_ms]
        .into_iter()
        .map(clamp_pos_finite)
        .sum();
    (dec - accounted).max(0.0)
}

/// Maps a numeric prefix-cache tier code (`0..=2`) to its label (`"miss"`, `"l1"`, `"l2"`).
#[must_use]
pub const fn cache_tier_name(tier: i32) -> &'static str {
    match tier {
        0 => "miss",
        1 => "l1",
        2 => "l2",
        _ => "",
    }
}

/// Formats compact telemetry diagnostics suffix for request info logs.
#[must_use]
pub fn format_telemetry_diag(rec: &CompletedRequestRecord) -> String {
    use std::fmt::Write as _;

    let mut out = String::new();
    if rec.prefill_promotions + rec.decode_promotions > 0 {
        let _ = write!(
            out,
            " swaps={}+{}",
            rec.prefill_promotions, rec.decode_promotions
        );
        if rec.spec_verify_rounds > 0 {
            let spr = (rec.decode_promotions as f64) / (rec.spec_verify_rounds as f64);
            let _ = write!(out, "({spr:.2}/r)");
        }
    }
    let (draft, lm, commit) = (
        clamp_pos_finite(rec.draft_ms),
        clamp_pos_finite(rec.lm_head_ms),
        clamp_pos_finite(rec.commit_ms),
    );
    let gap = if rec.submit_gap_ms.is_finite() && rec.submit_gap_ms > 0.0 {
        rec.submit_gap_ms
    } else {
        compute_submit_gap_ms(
            rec.decode_ms,
            rec.route_wait_ms,
            rec.cpu_cold_ms,
            draft,
            lm,
            commit,
        )
    };
    if draft > 0.0 || lm > 0.0 || commit > 0.0 || gap > 0.0 {
        let _ = write!(out, " gap={draft:.1}+{lm:.1}+{commit:.1}+{gap:.1}ms");
    }
    if rec.adaptive_k_rls_slope_ms.is_finite() && rec.adaptive_k_rls_slope_ms > 0.0 {
        let _ = write!(out, " k_slope={:.2}ms", rec.adaptive_k_rls_slope_ms);
    }
    out
}

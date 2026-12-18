//! Pure-Rust live OpenAI server qualification harness (`xedeek qualify`).
//!
//! Runs 5 functional correctness gates against an OpenAI-compatible inference server:
//! 1. `load`: `GET /v1/models` lists the target model.
//! 2. `chat`: short answer with `finish_reason == "stop"`, zero `U+FFFD`, non-looping.
//! 3. `reasoning`: `<think>...</think>` separation (`enable_thinking=true`) + exact isolated answer.
//! 4. `tools`: two-turn tool-calling round-trip with verbatim secret passcode extraction.
//! 5. `needle`: long-context needle retrieval (~85% depth) + Turn-2 warm prefix-cache hit.

pub mod gates;
pub mod memory;
pub mod prompts;
pub mod report;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::Semaphore;

pub use crate::client::{
    ChatCompletionRequest, ChatCompletionResponse, HttpDaemonClient, ResponseMode,
};
pub use gates::{
    extract_tool_call, gate_chat, gate_load, gate_needle, gate_reasoning, gate_tools,
    ExtractedToolCall, GateResult, GateResults,
};
pub use memory::{
    sample_proc_memory, MemoryGatePolicy, MemoryProbeFn, MemorySummary, PeakMemoryMetrics,
    ProcMemoryMonitor, ProcMemorySample, ProcMemoryTracker,
};
pub use prompts::{
    build_needle_haystack, contains_isolated_answer, count_replacement_chars, detect_looping,
    detect_looping_with, normalize_base_url, parse_reasoning_output, truncate_chars, NeedleConfig,
    NeedleRecord, PanelMessage, ParsedReasoning, PromptPanel, PromptSpec, DEFAULT_LOOP_MIN_NGRAMS,
    DEFAULT_LOOP_NGRAM_SIZE, DEFAULT_LOOP_THRESHOLD, EMBEDDED_PROMPTS_JSON,
};
pub use report::{format_qualify_summary, QualifyReport, QUALIFY_SCHEMA_VERSION};

/// Runtime configuration for [`run_qualify`].
#[derive(Debug, Clone)]
pub struct QualifyConfig {
    /// Target model identifier listed by `/v1/models` and sent to `/v1/chat/completions`.
    pub model: String,
    /// Wire transport mode (`Json` or `Stream`).
    pub mode: ResponseMode,
    /// Target haystack context tokens for the `needle` gate (default `16384`).
    pub needle_ctx: usize,
    /// Maximum concurrent gates (`1` runs strictly sequentially in canonical order).
    pub concurrency: usize,
    /// Process DRM VRAM/RSS monitoring and cap enforcement policy.
    pub memory_policy: MemoryGatePolicy,
}

impl Default for QualifyConfig {
    fn default() -> Self {
        Self {
            model: String::new(),
            mode: ResponseMode::Json,
            needle_ctx: 16_384,
            concurrency: 1,
            memory_policy: MemoryGatePolicy::Skip,
        }
    }
}

impl QualifyConfig {
    /// Builds a [`MemoryGatePolicy::Monitor`] targeting Linux `/proc/<pid>` with a 1-second
    /// sampling interval and optional total GiB cap.
    #[must_use]
    pub fn monitor_pid(pid: u32, memory_cap_gib: Option<f64>) -> MemoryGatePolicy {
        MemoryGatePolicy::Monitor {
            pid,
            cap_gib: memory_cap_gib,
            interval: Duration::from_secs(1),
            proc_root: PathBuf::from("/proc"),
        }
    }
}

/// Runs all 5 qualification gates against `client` using `panel` and `config`.
pub async fn run_qualify(
    client: &HttpDaemonClient,
    panel: &PromptPanel,
    config: &QualifyConfig,
) -> QualifyReport {
    let monitor = match &config.memory_policy {
        MemoryGatePolicy::Skip => None,
        MemoryGatePolicy::Monitor {
            pid,
            cap_gib,
            interval,
            proc_root,
        } => Some((
            *pid,
            ProcMemoryMonitor::spawn_proc(*pid, *cap_gib, *interval, proc_root.clone()),
        )),
    };

    let gates = execute_gates(client, panel, config).await;
    let memory = match monitor {
        Some((pid, m)) => Some(m.stop().await.qualify_summary(pid)),
        None => None,
    };

    QualifyReport::build(client.base_url(), &config.model, gates, memory)
}

/// Runs all 5 qualification gates with an injected [`MemoryProbeFn`] seam for deterministic
/// offline VRAM-cap testing (no live `/proc` or sleeps required).
pub async fn run_qualify_with_memory_probe(
    client: &HttpDaemonClient,
    panel: &PromptPanel,
    config: &QualifyConfig,
    pid: u32,
    cap_gib: Option<f64>,
    probe: MemoryProbeFn,
) -> QualifyReport {
    let monitor = ProcMemoryMonitor::spawn_with_probe(cap_gib, Duration::from_secs(60), probe);
    let gates = execute_gates(client, panel, config).await;
    let memory = Some(monitor.stop().await.qualify_summary(pid));
    QualifyReport::build(client.base_url(), &config.model, gates, memory)
}

async fn execute_gates(
    client: &HttpDaemonClient,
    panel: &PromptPanel,
    config: &QualifyConfig,
) -> GateResults {
    let sem = Arc::new(Semaphore::new(config.concurrency.max(1)));
    let (model, mode, needle_ctx) = (config.model.as_str(), config.mode, config.needle_ctx);
    let (load, chat, reasoning, tools, needle) = tokio::join!(
        async {
            let _permit = sem.acquire().await;
            gate_load(client, model).await
        },
        async {
            let _permit = sem.acquire().await;
            gate_chat(client, model, mode, panel).await
        },
        async {
            let _permit = sem.acquire().await;
            gate_reasoning(client, model, mode, panel).await
        },
        async {
            let _permit = sem.acquire().await;
            gate_tools(client, model, mode, panel).await
        },
        async {
            let _permit = sem.acquire().await;
            gate_needle(client, model, mode, panel, needle_ctx).await
        },
    );

    GateResults {
        load,
        chat,
        reasoning,
        tools,
        needle,
    }
}

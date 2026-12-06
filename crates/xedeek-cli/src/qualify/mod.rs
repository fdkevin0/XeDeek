//! Pure-Rust live OpenAI server qualification harness (`xedeek qualify`).
//!
//! Runs 5 functional correctness gates against an OpenAI-compatible inference server:
//! 1. `load`: `GET /v1/models` lists the target model.
//! 2. `chat`: short answer with `finish_reason == "stop"`, zero `U+FFFD`, non-looping.
//! 3. `reasoning`: `<think>...</think>` separation (`enable_thinking=true`) + exact isolated answer.
//! 4. `tools`: two-turn tool-calling round-trip with verbatim secret passcode extraction.
//! 5. `needle`: long-context needle retrieval (~85% depth) + Turn-2 warm prefix-cache hit.
//!
//! Optionally monitors peak Linux DRM VRAM/GTT residency (via [`xedeek_runtime::telemetry::probe_drm_fdinfo`])
//! plus host `VmRSS` for a running server PID and enforces `--memory-cap-gib`.

pub mod client;
pub mod gates;
pub mod memory;
pub mod prompts;
pub mod report;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::Semaphore;

pub use client::{
    extract_cached_tokens, parse_json_chat_response, parse_sse_chat_payload, ChatCompletionRequest,
    ChatCompletionResponse, OpenAiQualifyClient, ResponseMode,
};
pub use gates::{
    extract_tool_call, gate_chat, gate_load, gate_needle, gate_reasoning, gate_tools,
    ChatGateResult, ExtractedToolCall, GateResults, LoadGateResult, NeedleGateResult,
    ReasoningGateResult, ToolsGateResult,
};
pub use memory::{
    sample_proc_memory, MemoryGatePolicy, MemoryMonitor, MemoryProbeFn, MemorySummary,
    MemoryTracker, ProcMemorySample,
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
    client: &OpenAiQualifyClient,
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
        } => Some(MemoryMonitor::spawn_proc(
            *pid,
            *cap_gib,
            *interval,
            proc_root.clone(),
        )),
    };

    let gates = execute_gates(client, panel, config.needle_ctx, config.concurrency).await;
    let memory = match monitor {
        Some(m) => Some(m.stop_and_summary().await),
        None => None,
    };

    QualifyReport::build(client.base_url(), client.model(), gates, memory)
}

/// Runs all 5 qualification gates with an injected [`MemoryProbeFn`] seam for deterministic
/// offline VRAM-cap testing (no live `/proc` or sleeps required).
pub async fn run_qualify_with_memory_probe(
    client: &OpenAiQualifyClient,
    panel: &PromptPanel,
    needle_ctx: usize,
    concurrency: usize,
    pid: u32,
    cap_gib: Option<f64>,
    probe: MemoryProbeFn,
) -> QualifyReport {
    let monitor = MemoryMonitor::spawn_with_probe(pid, cap_gib, Duration::from_secs(60), probe);
    let gates = execute_gates(client, panel, needle_ctx, concurrency).await;
    let memory = Some(monitor.stop_and_summary().await);
    QualifyReport::build(client.base_url(), client.model(), gates, memory)
}

async fn execute_gates(
    client: &OpenAiQualifyClient,
    panel: &PromptPanel,
    needle_ctx: usize,
    concurrency: usize,
) -> GateResults {
    let max_conc = concurrency.max(1);
    if max_conc == 1 {
        let load = gate_load(client).await;
        let chat = gate_chat(client, panel).await;
        let reasoning = gate_reasoning(client, panel).await;
        let tools = gate_tools(client, panel).await;
        let needle = gate_needle(client, panel, needle_ctx).await;
        return GateResults {
            load,
            chat,
            reasoning,
            tools,
            needle,
        };
    }

    let sem = Arc::new(Semaphore::new(max_conc));
    let (load, chat, reasoning, tools, needle) = tokio::join!(
        async {
            let _permit = sem.acquire().await;
            gate_load(client).await
        },
        async {
            let _permit = sem.acquire().await;
            gate_chat(client, panel).await
        },
        async {
            let _permit = sem.acquire().await;
            gate_reasoning(client, panel).await
        },
        async {
            let _permit = sem.acquire().await;
            gate_tools(client, panel).await
        },
        async {
            let _permit = sem.acquire().await;
            gate_needle(client, panel, needle_ctx).await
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

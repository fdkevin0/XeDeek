//! Per-model session state ([`ModelSession`]), [`SessionConfig`], and request preparation/execution.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::http::{header, HeaderValue, StatusCode};
use axum::response::Response;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::{mpsc, Notify, OwnedSemaphorePermit, Semaphore, SemaphorePermit};
use tokio::task::JoinHandle;
use tokio_util::sync::{CancellationToken, DropGuard};
use xedeek_frontend::tokenizer::{
    build_tool_grammar, hash_chat_turn_fnv1a, ChatMessage, ChatProtocol, EncodedPrompt,
    IncrementalDetokenizer, ModelTokenizer, ToolSpec,
};
use xedeek_frontend::vision::{
    inspect_image_header, ImageHeaderMeta, VisionEmbeddingCache, VisionError,
};
use xedeek_runtime::sampler::{validate_json_schema, ResponseFormatMode, ThinkFence};
use xedeek_runtime::telemetry::{
    fnv1a_32, LcpResult, ModelRuntimeInfo, RecentPromptTracker, ServerMetrics, SessionLogger,
};

use crate::assistant_cache::AssistantTokenCache;
use crate::daemon::vision::{
    resolve_cached_vision_image, LazyCpuVisionBackend, VisionCacheLookupCtx,
};
pub use crate::daemon::vision::{
    VisionBackend, VisionBackendError, VisionEncodeCoordinator, DEFAULT_VIT_MAX_CONCURRENT,
    DEFAULT_VIT_MAX_QUEUED,
};
use crate::engine_trait::{
    GenMetrics, GenerateRequest, InferenceEngine, InferenceError, MultimodalEmbedding,
    MultimodalPayload, PromptCachePlan, TokenBatch, MIN_PREFIX_CHECKPOINT_TOKENS,
};
use crate::forensics::{
    log_and_record_completion, CompletionOutcome, PreparedRequest, ResponseFormat,
};
use crate::lock_unpoison;
use crate::openai::{
    build_prefill_checkpoints, expand_vision_placeholders_from_headers,
    extract_multimodal_images_in_place, format_turns_summary, openai_error_response,
    resolve_vision_token_ids, ExpandedVisionPrompt, RequestForensics, ToolChoice, ToolDef,
    ValidatedChatRequest, ValidatedCommonParams, ValidatedCompletionRequest, VisionTokenIds,
};
use crate::timings::is_eos_token_id;

fn tok_err_resp(metrics: &ServerMetrics, err: impl std::fmt::Display) -> Response {
    reject_bad_request(
        metrics,
        format!("Tokenization error: {err}"),
        Some("tokenization_error"),
    )
}

fn join_err_resp(err: &tokio::task::JoinError) -> Response {
    tracing::error!(error = %err, "tokenization blocking task failed");
    server_error_resp("Internal tokenization error", "tokenization_error")
}

fn summarize_chat_prefix_and_forensics(
    req: &ValidatedChatRequest,
    messages: &[ChatMessage],
    encoded: &EncodedPrompt,
    expanded: Option<&ExpandedVisionPrompt>,
    prompt_len: usize,
    assistant_turns: usize,
) -> (usize, usize, Vec<usize>, RequestForensics) {
    let remap = |raw: usize| expanded.map_or(raw, |exp| exp.remap_offset(raw));
    let mut explicit_breakpoints: Vec<usize> = encoded
        .cache_breakpoints
        .iter()
        .map(|&bp| remap(bp))
        .filter(|&bp| bp >= MIN_PREFIX_CHECKPOINT_TOKENS && bp < prompt_len)
        .collect();
    if let Some(exp) = expanded {
        for span in &exp.span_keys {
            let post_img = span
                .token_offset
                .saturating_add(span.num_tokens)
                .saturating_add(1);
            if post_img >= MIN_PREFIX_CHECKPOINT_TOKENS && post_img < prompt_len {
                explicit_breakpoints.push(post_img);
            }
        }
    }
    explicit_breakpoints.sort_unstable();
    explicit_breakpoints.dedup();

    let sys_tokens = if encoded.system_end > 0 {
        remap(encoded.system_end)
    } else {
        0
    };
    let turn_prefix_len = if encoded.turn_prefix > 0 {
        remap(encoded.turn_prefix)
    } else {
        0
    };
    let tools_hash = req
        .common
        .body
        .get("tools")
        .filter(|t| t.is_array())
        .map_or(0, |t| fnv1a_32(t.to_string().as_bytes()));
    let forensics = RequestForensics {
        tool_count: req.tool_count,
        tools_hash,
        sys_tokens,
        sys_hash: messages
            .first()
            .filter(|m| m.role == "system")
            .map_or(0, |m| fnv1a_32(m.text().as_bytes())),
        turns: format_turns_summary(messages),
        splice_hits: encoded.splice_hits,
        assistant_turns,
        enable_thinking: req.enable_thinking,
        ..RequestForensics::default()
    };
    (sys_tokens, turn_prefix_len, explicit_breakpoints, forensics)
}

fn build_tool_choice_grammar(
    protocol: ChatProtocol,
    tokenizer: &ModelTokenizer,
    tools: &[ToolDef],
    tool_choice: &ToolChoice,
) -> Option<ResponseFormatMode> {
    let selected: Vec<ToolSpec<'_>> = match tool_choice {
        ToolChoice::Auto | ToolChoice::None => return None,
        ToolChoice::Required => tools
            .iter()
            .map(|t| ToolSpec {
                name: &t.name,
                parameters: t.parameters.as_ref(),
            })
            .collect(),
        ToolChoice::Function(name) => tools
            .iter()
            .filter(|t| t.name == *name)
            .map(|t| ToolSpec {
                name: &t.name,
                parameters: t.parameters.as_ref(),
            })
            .collect(),
    };
    let allow_multiple = matches!(tool_choice, ToolChoice::Required);
    build_tool_grammar(
        protocol,
        |marker| tokenizer.token_to_id(marker),
        &selected,
        allow_multiple,
        |schema| validate_json_schema(schema).is_ok(),
    )
    .map(ResponseFormatMode::LarkGrammar)
}

fn attach_chat_constraints(
    tokenizer: &ModelTokenizer,
    mode: &mut ResponseFormatMode,
    extras: &PreparedExtras,
    max_tokens: usize,
    effective_eos_id: i32,
) {
    let ResponseFormat::Chat(style) = extras.format else {
        return;
    };
    if let Some(tool_mode) =
        build_tool_choice_grammar(style, tokenizer, &extras.tool_defs, &extras.tool_choice)
    {
        *mode = tool_mode;
    }
    let clamped_budget = extras
        .thinking_budget
        .map(|b| b.min(max_tokens.saturating_sub(2)));
    if !mode.is_constrained() && clamped_budget.is_none() {
        return;
    }
    let (open_str, close_str) = match style {
        ChatProtocol::Mistral5 => ("[THINK]", "[/THINK]"),
        ChatProtocol::Qwen4
        | ChatProtocol::Jinja
        | ChatProtocol::JinjaParts
        | ChatProtocol::DeepseekV3 => ("<think>", "</think>"),
        ChatProtocol::Inkling | ChatProtocol::Harmony => return,
    };
    let resolve = |marker: &str| {
        tokenizer
            .token_to_id(marker)
            .filter(|&id| id >= 0 && id != effective_eos_id)
            .and_then(|id| u32::try_from(id).ok())
    };
    let Some(close_id) = resolve(close_str) else {
        return;
    };
    let open_id = resolve(open_str).filter(|&id| id != close_id);
    let mut fence = if extras.initially_in_think {
        Some(ThinkFence::inside(open_id, close_id))
    } else if extras.forensics.enable_thinking {
        open_id.map(|open| ThinkFence::optional(open, close_id))
    } else {
        None
    };
    if let Some(budget) = clamped_budget {
        fence = fence.map(|f| f.with_budget(budget));
    }
    if let Some(fence) = fence {
        let taken = std::mem::take(mode);
        *mode = taken.with_think_fence(fence);
    }
}

/// Long-lived daemon telemetry, logging, and activity handles passed into session execution.
#[derive(Clone)]
pub(crate) struct DaemonServices {
    pub(crate) metrics: Arc<ServerMetrics>,
    pub(crate) session_logger: Arc<SessionLogger>,
    pub(crate) activity: Arc<ActivityTracker>,
}

/// Join handle returned by [`ModelSession::spawn_generation`].
pub(crate) type EngineTaskHandle = JoinHandle<(
    Instant,
    Result<GenMetrics, InferenceError>,
    Option<ActiveRequestGuard>,
)>;

/// Per-session inference limits and batching configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionConfig {
    /// Maximum context length in tokens.
    pub max_ctx: usize,
    /// Default max generation tokens (`0` = remaining context).
    pub default_max_tokens: usize,
    /// Explicit EOS token ID override (`-1` uses tokenizer EOS).
    pub eos_id: i32,
    /// Maximum concurrent active inference slots (`>= 1`).
    pub max_batch_size: usize,
    /// Maximum concurrent queued requests before HTTP 503 rejection (`0` = unlimited).
    pub max_queued_requests: usize,
    /// Maximum milliseconds a queued request waits for a batch slot before HTTP 503 rejection
    /// (`0` = wait indefinitely).
    #[serde(default)]
    pub queue_wait_timeout_ms: u64,
    /// When `true`, reject immediately with HTTP 503 (`Retry-After: 1`) if all batch slots are busy.
    pub fail_fast_on_full: bool,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            max_ctx: 4096,
            default_max_tokens: 0,
            eos_id: -1,
            max_batch_size: 1,
            max_queued_requests: 4,
            queue_wait_timeout_ms: 0,
            fail_fast_on_full: false,
        }
    }
}

enum SessionVisionBackend {
    None,
    Lazy(Arc<LazyCpuVisionBackend>),
    Custom(Arc<dyn VisionBackend>),
}

impl SessionVisionBackend {
    fn as_dyn(&self) -> Option<Arc<dyn VisionBackend>> {
        match self {
            Self::None => None,
            Self::Lazy(b) => Some(Arc::clone(b) as Arc<dyn VisionBackend>),
            Self::Custom(b) => Some(Arc::clone(b)),
        }
    }
}

/// Ephemeral per-model session state created when a model loads and dropped on unload/switch.
pub struct ModelSession {
    /// Monotonically increasing session generation counter.
    pub generation: u64,
    /// Logical model identifier served by this session.
    pub model_id: String,
    /// Static model and VRAM capacity metadata for this session.
    pub runtime_info: ModelRuntimeInfo,
    /// Optional resolved path to the CPU vision encoder safetensors weights (`0 B` VRAM).
    pub vision_model_path: Option<PathBuf>,
    session_cfg: SessionConfig,
    engine: Arc<dyn InferenceEngine>,
    tokenizer: Arc<ModelTokenizer>,
    assistant_cache: Mutex<AssistantTokenCache>,
    prompt_tracker: RecentPromptTracker,
    gpu_semaphore: Arc<Semaphore>,
    cancel: CancellationToken,
    vision_backend: SessionVisionBackend,
    vision_cache: Arc<VisionEmbeddingCache>,
    vision_coordinator: Arc<VisionEncodeCoordinator>,
}

impl std::fmt::Debug for ModelSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelSession")
            .field("generation", &self.generation)
            .field("model_id", &self.model_id)
            .field("session_cfg", &self.session_cfg)
            .field("available_slots", &self.gpu_semaphore.available_permits())
            .field("cancelled", &self.cancel.is_cancelled())
            .finish_non_exhaustive()
    }
}

/// Shared activity tracker used by the lifecycle idle watchdog to detect inference traffic.
#[derive(Debug)]
pub(crate) struct ActivityTracker {
    notify: Notify,
    last_activity: Mutex<tokio::time::Instant>,
}

impl ActivityTracker {
    pub(crate) fn new() -> Self {
        Self {
            notify: Notify::new(),
            last_activity: Mutex::new(tokio::time::Instant::now()),
        }
    }

    pub(crate) fn mark_activity(&self) {
        *lock_unpoison(&self.last_activity) = tokio::time::Instant::now();
        self.notify.notify_one();
    }

    pub(crate) fn last_activity(&self) -> tokio::time::Instant {
        *lock_unpoison(&self.last_activity)
    }

    pub(crate) async fn notified(&self) {
        self.notify.notified().await;
    }
}

/// Admission ticket granting either an immediate GPU slot or a queued slot.
pub(crate) enum AdmittedSlot {
    Acquired(OwnedSemaphorePermit),
    Queued(Arc<Semaphore>, QueueSlot),
}

pub(crate) struct QueueSlot(Arc<ServerMetrics>);

impl Drop for QueueSlot {
    fn drop(&mut self) {
        self.0.dec_queued_requests();
    }
}

impl AdmittedSlot {
    async fn acquire(self, cancel: &CancellationToken) -> Option<OwnedSemaphorePermit> {
        let wait = async move {
            match self {
                Self::Acquired(permit) => Some(permit),
                Self::Queued(sem, _ticket) => sem.acquire_owned().await.ok(),
            }
        };
        tokio::select! {
            biased;
            () = cancel.cancelled() => None,
            permit = wait => permit,
        }
    }
}

/// Cancels an active request in [`ServerMetrics`] on drop unless explicitly disarmed.
pub(crate) struct ActiveRequestGuard {
    // Drain must also wait for terminal frames and metrics to be finalized.
    _permit: OwnedSemaphorePermit,
    metrics: Arc<ServerMetrics>,
    cmpl_id: String,
    activity: Arc<ActivityTracker>,
    armed: bool,
}

impl ActiveRequestGuard {
    pub(crate) fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ActiveRequestGuard {
    fn drop(&mut self) {
        if self.armed {
            self.metrics.cancel_request(&self.cmpl_id);
        }
        self.activity.mark_activity();
    }
}

/// Awaits `engine_task` and returns `(queue_wait_ms, result, active_guard)`.
pub(crate) async fn await_engine_task(
    engine_task: EngineTaskHandle,
    t_enqueue: Instant,
) -> (
    f64,
    Result<GenMetrics, InferenceError>,
    Option<ActiveRequestGuard>,
) {
    let (t_run, gen_res, active_guard) = engine_task.await.unwrap_or_else(|e| {
        (
            t_enqueue,
            Err(InferenceError::Execution(format!(
                "engine task panicked: {e}"
            ))),
            None,
        )
    });
    let queue_wait_ms = t_run.saturating_duration_since(t_enqueue).as_secs_f64() * 1000.0;
    (queue_wait_ms, gen_res, active_guard)
}

fn server_error_resp(msg: &str, code: &'static str) -> Response {
    openai_error_response(
        StatusCode::INTERNAL_SERVER_ERROR,
        msg,
        "server_error",
        Some(code),
    )
}

pub(crate) fn reject_bad_request(
    metrics: &ServerMetrics,
    message: impl Into<String>,
    code: Option<&'static str>,
) -> Response {
    metrics.record_http_rejection(400);
    openai_error_response(
        StatusCode::BAD_REQUEST,
        message,
        "invalid_request_error",
        code,
    )
}

pub(crate) fn reject_unavailable(
    metrics: &ServerMetrics,
    message: &str,
    code: &'static str,
) -> Response {
    metrics.record_http_rejection(503);
    let mut resp = openai_error_response(
        StatusCode::SERVICE_UNAVAILABLE,
        message,
        "server_error",
        Some(code),
    );
    resp.headers_mut()
        .insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
    resp
}

pub(crate) enum PrepareInput {
    Chat(ValidatedChatRequest),
    Completion(ValidatedCompletionRequest),
}

impl PrepareInput {
    pub(crate) const fn stream(&self) -> bool {
        match self {
            Self::Chat(r) => r.common.stream,
            Self::Completion(r) => r.common.stream,
        }
    }
}

struct PreparedExtras {
    format: ResponseFormat,
    cmpl_id: String,
    client_ip: String,
    t_arrival: Instant,
    prompt_ids: Vec<i32>,
    multimodal_inputs: Vec<MultimodalEmbedding>,
    skipped_images: Vec<(usize, Vec<u8>)>,
    sys_tokens: usize,
    turn_prefix_len: usize,
    explicit_breakpoints: Vec<usize>,
    initially_in_think: bool,
    prev_turn_fnv1a: u64,
    has_tools: bool,
    tool_defs: Vec<ToolDef>,
    tool_choice: ToolChoice,
    thinking_budget: Option<usize>,
    forensics: RequestForensics,
}

struct VisionHeaderPlan {
    metas: Vec<ImageHeaderMeta>,
    vision_ids: VisionTokenIds,
    backend: Arc<dyn VisionBackend>,
    config_fingerprint: u64,
}

struct EvictionRetryVisionCtx {
    backend: Option<Arc<dyn VisionBackend>>,
    cache: Arc<VisionEmbeddingCache>,
    coordinator: Arc<VisionEncodeCoordinator>,
    metrics: Arc<ServerMetrics>,
    model_id: Arc<str>,
}

/// Prepared request metadata, engine payload, and raw image bytes retained for eviction fallback.
pub(crate) struct PreparedGeneration {
    pub(crate) req: PreparedRequest,
    pub(crate) gen_req: GenerateRequest,
    pub(crate) skipped_images: Vec<(usize, Vec<u8>)>,
}

impl ModelSession {
    /// Creates a new [`ModelSession`] with fresh caches and a semaphore sized to `session_cfg.max_batch_size`.
    #[must_use]
    pub fn new(
        generation: u64,
        model_id: impl Into<String>,
        session_cfg: SessionConfig,
        engine: Arc<dyn InferenceEngine>,
        tokenizer: Arc<ModelTokenizer>,
        cancel: CancellationToken,
        runtime_info: ModelRuntimeInfo,
    ) -> Self {
        let max_slots = session_cfg.max_batch_size.max(1);
        Self {
            generation,
            model_id: model_id.into(),
            session_cfg,
            engine,
            tokenizer,
            assistant_cache: Mutex::new(AssistantTokenCache::new()),
            prompt_tracker: RecentPromptTracker::new(),
            gpu_semaphore: Arc::new(Semaphore::new(max_slots)),
            cancel,
            runtime_info,
            vision_model_path: None,
            vision_backend: SessionVisionBackend::None,
            vision_cache: Arc::new(VisionEmbeddingCache::default()),
            vision_coordinator: Arc::new(VisionEncodeCoordinator::default()),
        }
    }

    /// Attaches an optional resolved HuggingFace model directory for lazy CPU vision encoding.
    #[must_use]
    pub fn with_vision_model_path(mut self, path: Option<PathBuf>) -> Self {
        self.vision_backend = match &path {
            Some(p) => SessionVisionBackend::Lazy(Arc::new(LazyCpuVisionBackend::new(
                p.clone(),
                Arc::clone(&self.vision_coordinator),
            ))),
            None => SessionVisionBackend::None,
        };
        self.vision_model_path = path;
        self
    }

    /// Installs a custom [`VisionBackend`] (e.g. deterministic counting encoder in offline tests).
    #[must_use]
    pub fn with_vision_backend(mut self, backend: Arc<dyn VisionBackend>) -> Self {
        self.vision_backend = SessionVisionBackend::Custom(backend);
        self
    }

    /// Installs a shared process-local [`VisionEmbeddingCache`] retained across model switches.
    #[must_use]
    pub fn with_vision_cache(mut self, cache: Arc<VisionEmbeddingCache>) -> Self {
        self.vision_cache = cache;
        self
    }

    /// Installs the shared core-isolated [`VisionEncodeCoordinator`] for this session.
    #[must_use]
    pub fn with_vision_coordinator(mut self, coordinator: Arc<VisionEncodeCoordinator>) -> Self {
        self.vision_coordinator = coordinator;
        if matches!(self.vision_backend, SessionVisionBackend::Lazy(_)) {
            if let Some(path) = self.vision_model_path.clone() {
                self.vision_backend = SessionVisionBackend::Lazy(Arc::new(
                    LazyCpuVisionBackend::new(path, Arc::clone(&self.vision_coordinator)),
                ));
            }
        }
        self
    }

    /// Returns the process-local [`VisionEmbeddingCache`] bound to this session.
    #[must_use]
    pub fn vision_cache(&self) -> &Arc<VisionEmbeddingCache> {
        &self.vision_cache
    }

    /// Returns the core-isolated [`VisionEncodeCoordinator`] bound to this session.
    #[must_use]
    pub fn vision_coordinator(&self) -> &Arc<VisionEncodeCoordinator> {
        &self.vision_coordinator
    }

    /// Effective concurrent batch capacity (`>= 1`).
    #[must_use]
    pub fn max_batch_size(&self) -> usize {
        self.session_cfg.max_batch_size.max(1)
    }

    /// Effective configured maximum context length in tokens.
    #[must_use]
    pub const fn max_ctx(&self) -> usize {
        self.session_cfg.max_ctx
    }

    /// Total KV cache token capacity across all concurrent batch slots.
    #[must_use]
    pub fn kv_cache_capacity_tokens(&self) -> u64 {
        let kv_ctx = self
            .session_cfg
            .max_ctx
            .max(usize::try_from(self.runtime_info.max_ctx).unwrap_or(0));
        (kv_ctx as u64).saturating_mul(self.max_batch_size() as u64)
    }

    /// Cancels all in-flight inference tasks bound to this session.
    pub fn cancel(&self) {
        self.cancel.cancel();
    }

    /// Returns `true` if this session has been cancelled.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }

    pub(crate) async fn cancelled(&self) {
        self.cancel.cancelled().await;
    }

    /// Inserts an EOS-terminated assistant turn into the session's token splice LRU cache.
    fn cache_assistant_tokens(
        &self,
        prev_turn_fnv1a: u64,
        content: &str,
        reasoning: &str,
        tokens: &[i32],
    ) {
        if let Some(segment) = self.tokenizer.assistant_segment(content, tokens) {
            lock_unpoison(&self.assistant_cache).put(prev_turn_fnv1a, reasoning, segment);
        }
    }

    /// Records `prompt_ids` against the per-session recent prompt LCP tracker.
    #[must_use]
    pub fn record_prompt_lcp(&self, prompt_ids: &[i32], sys_tokens: usize) -> LcpResult {
        self.prompt_tracker.match_and_record(prompt_ids, sys_tokens)
    }

    /// Number of currently free GPU batch slots.
    #[must_use]
    pub fn available_slots(&self) -> usize {
        self.gpu_semaphore.available_permits()
    }

    /// Attempts to acquire all GPU batch slots exclusively without waiting.
    #[must_use]
    pub fn try_acquire_all_slots(&self) -> Option<SemaphorePermit<'_>> {
        self.gpu_semaphore
            .try_acquire_many(self.max_batch_size() as u32)
            .ok()
    }

    pub(crate) async fn drain_active_slots(&self, force: bool, drain_secs: u64) -> bool {
        if force {
            self.cancel();
        }
        let permits = if drain_secs == 0 && !force {
            self.try_acquire_all_slots()
        } else {
            tokio::time::timeout(
                Duration::from_secs(drain_secs.max(1)),
                self.gpu_semaphore
                    .acquire_many(self.max_batch_size() as u32),
            )
            .await
            .ok()
            .and_then(Result::ok)
        };
        // A request admitted before drain can still be tokenizing. Seal the old
        // session before releasing the permits so it cannot reach a retired runner.
        self.gpu_semaphore.close();
        self.cancel();
        if permits.is_none() {
            tracing::warn!(model = %self.model_id, timeout_secs = drain_secs, "drain timed out; escalating to force cancel");
        }
        force || permits.is_none()
    }

    pub(crate) fn new_detokenizer(&self, chat: bool) -> IncrementalDetokenizer<'_> {
        self.tokenizer.detokenizer(chat)
    }

    pub(crate) fn decode_tokens(&self, tokens: &[i32], chat: bool) -> String {
        self.tokenizer
            .decode_output(tokens, chat)
            .unwrap_or_default()
    }

    pub(crate) fn decode_token(&self, token_id: u32) -> String {
        self.tokenizer.token_label(token_id).unwrap_or_default()
    }

    pub(crate) fn cache_assistant_turn(
        &self,
        prev_turn_fnv1a: u64,
        content: &str,
        reasoning: &str,
        generated: &[i32],
        effective_eos_id: i32,
        effective_stop_token_ids: &[i32],
    ) {
        if generated.len() > 1
            && generated
                .last()
                .is_some_and(|&t| is_eos_token_id(t, effective_eos_id, effective_stop_token_ids))
        {
            self.cache_assistant_tokens(
                prev_turn_fnv1a,
                content,
                reasoning,
                &generated[..generated.len() - 1],
            );
        }
    }

    /// Non-holding fast-fail capacity check executed before request preparation (CPU tokenization
    /// and CPU ViT encoding) so saturated servers still reject with HTTP 503 before validating
    /// multimodal inputs while holding zero GPU permits or queue slots during CPU ViT.
    pub(crate) fn check_admission_capacity(
        &self,
        services: &DaemonServices,
    ) -> Result<(), Box<Response>> {
        let metrics = &services.metrics;
        if self.is_cancelled() {
            return Err(Box::new(reject_unavailable(
                metrics,
                "Server not ready",
                "server_not_ready",
            )));
        }
        services.activity.mark_activity();
        if self.session_cfg.fail_fast_on_full {
            if self.gpu_semaphore.available_permits() == 0 {
                return Err(Box::new(reject_unavailable(
                    metrics,
                    "Server busy; all batch slots active",
                    "server_busy",
                )));
            }
            return Ok(());
        }
        let max_q = self.session_cfg.max_queued_requests;
        if max_q > 0 && metrics.queued_requests() >= max_q as i64 {
            return Err(Box::new(reject_unavailable(
                metrics,
                "Server busy; too many queued requests",
                "server_busy",
            )));
        }
        Ok(())
    }

    pub(crate) fn admit_request(
        &self,
        services: &DaemonServices,
    ) -> Result<AdmittedSlot, Box<Response>> {
        let metrics = &services.metrics;
        if self.is_cancelled() {
            return Err(Box::new(reject_unavailable(
                metrics,
                "Server not ready",
                "server_not_ready",
            )));
        }
        services.activity.mark_activity();
        if self.session_cfg.fail_fast_on_full {
            return Arc::clone(&self.gpu_semaphore)
                .try_acquire_owned()
                .ok()
                .map(AdmittedSlot::Acquired)
                .ok_or_else(|| {
                    Box::new(reject_unavailable(
                        metrics,
                        "Server busy; all batch slots active",
                        "server_busy",
                    ))
                });
        }
        let prev = metrics.inc_queued_requests();
        let max_q = self.session_cfg.max_queued_requests;
        if max_q > 0 && prev >= max_q as i64 {
            metrics.dec_queued_requests();
            return Err(Box::new(reject_unavailable(
                metrics,
                "Server busy; too many queued requests",
                "server_busy",
            )));
        }
        Ok(AdmittedSlot::Queued(
            Arc::clone(&self.gpu_semaphore),
            QueueSlot(Arc::clone(metrics)),
        ))
    }

    /// Awaits a batch slot for a queued request when `queue_wait_timeout_ms > 0`, rejecting with
    /// HTTP 503 (`Retry-After: 1`) if the timeout elapses before a slot frees up.
    pub(crate) async fn wait_for_slot(
        &self,
        services: &DaemonServices,
        admitted: AdmittedSlot,
    ) -> Result<AdmittedSlot, Box<Response>> {
        let timeout_ms = self.session_cfg.queue_wait_timeout_ms;
        if timeout_ms == 0 {
            return Ok(admitted);
        }
        let AdmittedSlot::Queued(sem, _ticket) = admitted else {
            return Ok(admitted);
        };
        tokio::select! {
            biased;
            () = self.cancelled() => Err(Box::new(reject_unavailable(
                &services.metrics,
                "Server shutting down",
                "server_shutting_down",
            ))),
            res = tokio::time::timeout(Duration::from_millis(timeout_ms), sem.acquire_owned()) => {
                match res {
                    Ok(Ok(permit)) => Ok(AdmittedSlot::Acquired(permit)),
                    Ok(Err(_closed)) => Err(Box::new(reject_unavailable(
                        &services.metrics,
                        "Server shutting down",
                        "server_shutting_down",
                    ))),
                    Err(_elapsed) => Err(Box::new(reject_unavailable(
                        &services.metrics,
                        "Server busy; queue wait timeout exceeded",
                        "queue_wait_timeout",
                    ))),
                }
            }
        }
    }

    async fn inspect_vision_headers(
        &self,
        metrics: &ServerMetrics,
        images: &[Vec<u8>],
    ) -> Result<VisionHeaderPlan, Box<Response>> {
        let vision_ids = resolve_vision_token_ids(&self.tokenizer).map_err(|msg| {
            Box::new(reject_bad_request(
                metrics,
                msg,
                Some("vision_not_supported"),
            ))
        })?;
        let Some(backend) = self.vision_backend.as_dyn() else {
            return Err(Box::new(reject_bad_request(
                metrics,
                "Vision input is not enabled for this model: no vision encoder weights found in model directory",
                Some("vision_not_configured"),
            )));
        };
        let cfg = backend.vision_config().await.map_err(|err| {
            tracing::error!(error = %err, "failed to load vision configuration");
            Box::new(server_error_resp(
                "Vision encoder failed to initialize",
                "vision_load_error",
            ))
        })?;
        let config_fingerprint = cfg.fingerprint();
        let metas = images
            .iter()
            .map(|img| inspect_image_header(img, &cfg))
            .collect::<Result<Vec<_>, VisionError>>()
            .map_err(|e| {
                Box::new(reject_bad_request(
                    metrics,
                    format!("Image encoding failed: {e}"),
                    Some("invalid_image"),
                ))
            })?;
        Ok(VisionHeaderPlan {
            metas,
            vision_ids,
            backend,
            config_fingerprint,
        })
    }

    async fn resolve_multimodal_payloads(
        &self,
        lookup_ctx: &VisionCacheLookupCtx<'_>,
        expanded: &ExpandedVisionPrompt,
        images: Vec<Vec<u8>>,
        need_logits: bool,
    ) -> Result<(Vec<MultimodalEmbedding>, Vec<(usize, Vec<u8>)>), Box<Response>> {
        let matched_len = self
            .engine
            .prefix_cache_match_len(&expanded.prompt_ids, &expanded.span_keys, need_logits)
            .await;
        let mut skipped_images = Vec::new();
        let mut inputs = Vec::with_capacity(expanded.span_keys.len());
        let mut encoded_count = 0usize;
        for ((idx, span), raw_bytes) in expanded.span_keys.iter().enumerate().zip(images) {
            if span.token_offset.saturating_add(span.num_tokens) <= matched_len {
                skipped_images.push((idx, raw_bytes));
                inputs.push(MultimodalEmbedding {
                    token_offset: span.token_offset,
                    grid_thw: span.grid_thw,
                    content_hash: span.content_hash,
                    payload: MultimodalPayload::CachedPrefixSkip,
                });
            } else {
                let emb = resolve_cached_vision_image(
                    lookup_ctx,
                    idx,
                    span.content_hash,
                    raw_bytes,
                )
                .await
                .map_err(|err| match err {
                    VisionBackendError::Load(detail) => {
                        tracing::error!(error = %detail, "failed to load CPU vision encoder");
                        Box::new(server_error_resp(
                            "Vision encoder failed to initialize",
                            "vision_load_error",
                        ))
                    }
                    VisionBackendError::Encode(e) => Box::new(reject_bad_request(
                        lookup_ctx.metrics,
                        format!("Image encoding failed: {e}"),
                        Some("invalid_image"),
                    )),
                    VisionBackendError::Busy => Box::new(reject_unavailable(
                        lookup_ctx.metrics,
                        "Vision encoder busy; too many queued multimodal requests",
                        "vision_busy",
                    )),
                    VisionBackendError::Cancelled => Box::new(reject_unavailable(
                        lookup_ctx.metrics,
                        "Vision encoding cancelled",
                        "server_shutting_down",
                    )),
                })?;
                encoded_count += 1;
                inputs.push(MultimodalEmbedding {
                    token_offset: span.token_offset,
                    grid_thw: emb.grid_thw,
                    content_hash: span.content_hash,
                    payload: MultimodalPayload::Encoded(Arc::clone(&emb.embeddings_f16)),
                });
            }
        }
        if !skipped_images.is_empty() {
            tracing::info!(
                skipped_images = skipped_images.len(),
                encoded_images = encoded_count,
                matched_len,
                "multimodal prefix cache pre-query skipped CPU ViT encoding"
            );
        }
        Ok((inputs, skipped_images))
    }

    fn build_prepared(
        &self,
        services: &DaemonServices,
        mut common: ValidatedCommonParams,
        empty_prompt_msg: &str,
        mut extras: PreparedExtras,
    ) -> Result<PreparedGeneration, Box<Response>> {
        let metrics = &services.metrics;
        let prompt_len = extras.prompt_ids.len();
        if prompt_len == 0 {
            return Err(Box::new(reject_bad_request(
                metrics,
                empty_prompt_msg,
                Some("empty_prompt"),
            )));
        }
        let max_ctx = self.session_cfg.max_ctx.max(1);
        if prompt_len >= max_ctx {
            return Err(Box::new(reject_bad_request(
                metrics,
                format!("Prompt length ({prompt_len} tokens) exceeds max_ctx ({max_ctx})"),
                Some("context_length_exceeded"),
            )));
        }
        let remaining = max_ctx - prompt_len;
        let default_max = if self.session_cfg.default_max_tokens > 0 {
            self.session_cfg.default_max_tokens
        } else {
            remaining
        };
        let max_tokens = common
            .requested_max_tokens
            .unwrap_or(default_max)
            .min(remaining);
        let (effective_eos_id, effective_stop_token_ids) = self.tokenizer.stops(
            self.session_cfg.eos_id,
            common.ignore_eos,
            matches!(extras.format, ResponseFormat::Chat(_)),
        );
        attach_chat_constraints(
            &self.tokenizer,
            &mut common.sampling.response_format,
            &extras,
            max_tokens,
            effective_eos_id,
        );

        let cache_key_hash = common
            .prompt_cache_key
            .as_deref()
            .map(|s| fnv1a_32(&s.as_bytes()[..s.len().min(128)]));
        let cache_plan = PromptCachePlan {
            sys_prefix_len: extras.sys_tokens,
            turn_prefix_len: extras.turn_prefix_len,
            explicit_breakpoints: extras.explicit_breakpoints,
            has_cache_key: cache_key_hash.is_some(),
            allow_nvme_spill: common.allow_nvme_spill,
        };
        let lcp = self.record_prompt_lcp(&extras.prompt_ids, extras.sys_tokens);
        let session_log_enabled = services.session_logger.enabled();
        extras.forensics.checkpoints =
            build_prefill_checkpoints(prompt_len, 0, lcp.best_lcp, &cache_plan);
        extras.forensics.cache_key_hash = cache_key_hash;
        extras.forensics.allow_nvme_spill = common.allow_nvme_spill;
        extras.forensics.lcp = lcp;
        extras.forensics.raw_request = if session_log_enabled {
            common.body
        } else {
            Value::Null
        };

        let prepared = PreparedRequest {
            format: extras.format,
            cmpl_id: extras.cmpl_id,
            client_ip: extras.client_ip,
            model_name: self.model_id.clone(),
            session_log_enabled,
            prompt_len,
            effective_eos_id,
            effective_stop_token_ids: effective_stop_token_ids.clone(),
            temperature: common.sampling.temperature,
            stop_sequences: common.stop_sequences,
            include_usage: common.include_usage,
            logprobs_enabled: common.sampling.logprobs.is_some(),
            initially_in_think: extras.initially_in_think,
            prev_turn_fnv1a: extras.prev_turn_fnv1a,
            has_tools: extras.has_tools,
            t_arrival: extras.t_arrival,
            t_enqueue: Instant::now(),
            forensics: extras.forensics,
        };
        let gen_req = GenerateRequest {
            prompt_ids: extras.prompt_ids,
            cache_plan,
            max_tokens,
            eos_id: effective_eos_id,
            stop_token_ids: effective_stop_token_ids,
            sampling: common.sampling,
            multimodal_inputs: extras.multimodal_inputs,
        };
        Ok(PreparedGeneration {
            req: prepared,
            gen_req,
            skipped_images: extras.skipped_images,
        })
    }

    async fn expand_and_resolve_vision(
        &self,
        metrics: &ServerMetrics,
        raw_ids: &[i32],
        plan: VisionHeaderPlan,
        images: Vec<Vec<u8>>,
        need_logits: bool,
    ) -> Result<
        (
            ExpandedVisionPrompt,
            Vec<MultimodalEmbedding>,
            Vec<(usize, Vec<u8>)>,
        ),
        Box<Response>,
    > {
        let expanded =
            expand_vision_placeholders_from_headers(raw_ids, &plan.metas, plan.vision_ids)
                .map_err(|msg| {
                    Box::new(reject_bad_request(
                        metrics,
                        msg,
                        Some("vision_tokenization_error"),
                    ))
                })?;
        let max_ctx = self.session_cfg.max_ctx.max(1);
        if expanded.prompt_ids.len() >= max_ctx {
            return Err(Box::new(reject_bad_request(
                metrics,
                format!(
                    "Prompt length ({} tokens) exceeds max_ctx ({max_ctx})",
                    expanded.prompt_ids.len()
                ),
                Some("context_length_exceeded"),
            )));
        }
        let model_id: Arc<str> = Arc::from(self.model_id.as_str());
        let req_cancel = self.cancel.child_token();
        let _cancel_guard = req_cancel.clone().drop_guard();
        let lookup_ctx = VisionCacheLookupCtx {
            backend: &plan.backend,
            cache: &self.vision_cache,
            coordinator: &self.vision_coordinator,
            cancel: &req_cancel,
            metrics,
            model_id: &model_id,
            vision_config_fingerprint: plan.config_fingerprint,
        };
        let (mm_inputs, skipped) = self
            .resolve_multimodal_payloads(&lookup_ctx, &expanded, images, need_logits)
            .await?;
        Ok((expanded, mm_inputs, skipped))
    }

    async fn prepare_chat_extras(
        self: &Arc<Self>,
        metrics: &ServerMetrics,
        mut req: ValidatedChatRequest,
        cmpl_id: String,
        client_ip: String,
        t_arrival: Instant,
    ) -> Result<(ValidatedCommonParams, PreparedExtras), Box<Response>> {
        let style = self.tokenizer.chat_protocol().ok_or_else(|| {
            Box::new(reject_bad_request(
                metrics,
                "No supported chat template was identified for this model",
                Some("unsupported_chat_template"),
            ))
        })?;
        let request = self
            .tokenizer
            .prepare_chat(
                &mut req.common.body,
                &mut req.common.stop_sequences,
                req.common.ignore_eos,
            )
            .map_err(|e| Box::new(tok_err_resp(metrics, e)))?;
        let images = extract_multimodal_images_in_place(&mut req.common.body)
            .map_err(|msg| Box::new(reject_bad_request(metrics, msg, Some("invalid_image_url"))))?;
        let vision_headers = if images.is_empty() {
            None
        } else {
            Some(self.inspect_vision_headers(metrics, &images).await?)
        };

        let messages = request.messages();
        let enable_thinking = req.enable_thinking;
        let assistant_turns = messages.iter().filter(|m| m.role == "assistant").count();
        let prev_turn_fnv1a = messages
            .last()
            .map_or(0, |m| hash_chat_turn_fnv1a(&m.role, &m.text()));

        let session = Arc::clone(self);
        let (request, encoded) = tokio::task::spawn_blocking(move || {
            let mut lookup = |prev_hash: u64, norm_c: &str, norm_r: &str| {
                lock_unpoison(&session.assistant_cache).find(prev_hash, norm_c, norm_r)
            };
            let res =
                session
                    .tokenizer
                    .encode_chat(&request, enable_thinking, Some(&mut lookup as _));
            (request, res)
        })
        .await
        .map_err(|e| Box::new(join_err_resp(&e)))?;
        let messages = request.messages();
        let mut encoded = encoded.map_err(|e| Box::new(tok_err_resp(metrics, e)))?;
        let raw_ids = std::mem::take(&mut encoded.token_ids);

        let (prompt_ids, expanded_opt, multimodal_inputs, skipped_images) = match vision_headers {
            Some(hdrs) => {
                let need_logits = !req.common.sampling.is_pure_greedy();
                let (expanded, mm_inputs, skipped) = self
                    .expand_and_resolve_vision(metrics, &raw_ids, hdrs, images, need_logits)
                    .await?;
                let prompt_ids = expanded.prompt_ids.clone();
                (prompt_ids, Some(expanded), mm_inputs, skipped)
            }
            None => (raw_ids, None, Vec::new(), Vec::new()),
        };

        let (sys_tokens, turn_prefix_len, explicit_breakpoints, forensics) =
            summarize_chat_prefix_and_forensics(
                &req,
                messages,
                &encoded,
                expanded_opt.as_ref(),
                prompt_ids.len(),
                assistant_turns,
            );
        Ok((
            req.common,
            PreparedExtras {
                format: ResponseFormat::Chat(style),
                cmpl_id,
                client_ip,
                t_arrival,
                prompt_ids,
                multimodal_inputs,
                skipped_images,
                sys_tokens,
                turn_prefix_len,
                explicit_breakpoints,
                initially_in_think: encoded.initially_in_think,
                prev_turn_fnv1a,
                has_tools: req.has_tools,
                tool_defs: req.tool_defs,
                tool_choice: req.tool_choice,
                thinking_budget: req.thinking_budget,
                forensics,
            },
        ))
    }

    pub(crate) async fn prepare_request(
        self: &Arc<Self>,
        services: &DaemonServices,
        input: PrepareInput,
        cmpl_id: String,
        client_ip: String,
        t_arrival: Instant,
    ) -> Result<PreparedGeneration, Box<Response>> {
        let metrics = &services.metrics;
        let (common, empty_msg, extras) = match input {
            PrepareInput::Chat(req) => {
                let (common, extras) = self
                    .prepare_chat_extras(metrics, req, cmpl_id, client_ip, t_arrival)
                    .await?;
                (common, "Empty prompt after chat formatting", extras)
            }
            PrepareInput::Completion(req) => {
                let session = Arc::clone(self);
                let prompt = req.prompt;
                let prompt_ids =
                    tokio::task::spawn_blocking(move || session.tokenizer.encode_text(&prompt))
                        .await
                        .map_err(|e| Box::new(join_err_resp(&e)))?
                        .map_err(|e| Box::new(tok_err_resp(metrics, e)))?;
                (
                    req.common,
                    "Prompt tokenized to zero tokens",
                    PreparedExtras {
                        format: ResponseFormat::TextCompletion,
                        cmpl_id,
                        client_ip,
                        t_arrival,
                        prompt_ids,
                        multimodal_inputs: Vec::new(),
                        skipped_images: Vec::new(),
                        sys_tokens: 0,
                        turn_prefix_len: 0,
                        explicit_breakpoints: Vec::new(),
                        initially_in_think: false,
                        prev_turn_fnv1a: 0,
                        has_tools: false,
                        tool_defs: Vec::new(),
                        tool_choice: ToolChoice::Auto,
                        thinking_budget: None,
                        forensics: RequestForensics {
                            turns: "RAW".into(),
                            ..RequestForensics::default()
                        },
                    },
                )
            }
        };
        self.build_prepared(services, common, empty_msg, extras)
    }

    pub(crate) fn spawn_generation(
        &self,
        services: &DaemonServices,
        cmpl_id: String,
        prompt_len: usize,
        gen_req: GenerateRequest,
        skipped_images: Vec<(usize, Vec<u8>)>,
        admitted: AdmittedSlot,
    ) -> (
        mpsc::Receiver<TokenBatch>,
        EngineTaskHandle,
        CancellationToken,
    ) {
        let child_cancel = self.cancel.child_token();
        let (token_tx, token_rx) = mpsc::channel::<TokenBatch>(64);
        let engine = Arc::clone(&self.engine);
        let retry_vision = EvictionRetryVisionCtx {
            backend: self.vision_backend.as_dyn(),
            cache: Arc::clone(&self.vision_cache),
            coordinator: Arc::clone(&self.vision_coordinator),
            metrics: Arc::clone(&services.metrics),
            model_id: Arc::from(self.model_id.as_str()),
        };
        let (task_cancel, metrics, activity) = (
            child_cancel.clone(),
            Arc::clone(&services.metrics),
            Arc::clone(&services.activity),
        );
        let engine_task = tokio::spawn(async move {
            let permit = admitted.acquire(&task_cancel).await;
            let t_run = Instant::now();
            let Some(permit) = permit else {
                return (
                    t_run,
                    Ok(GenMetrics {
                        cancelled: true,
                        ..GenMetrics::default()
                    }),
                    None,
                );
            };
            activity.mark_activity();
            metrics.begin_request_with_id(&cmpl_id, prompt_len, 0);
            let guard = ActiveRequestGuard {
                _permit: permit,
                metrics,
                cmpl_id,
                activity,
                armed: true,
            };
            let res = run_generate_with_eviction_retry(
                engine,
                retry_vision,
                gen_req,
                skipped_images,
                token_tx,
                task_cancel,
            )
            .await;
            (t_run, res, Some(guard))
        });
        (token_rx, engine_task, child_cancel)
    }

    pub(crate) fn finalize_completion(
        &self,
        services: &DaemonServices,
        req: &PreparedRequest,
        outcome: &CompletionOutcome<'_>,
        active_guard: &mut Option<ActiveRequestGuard>,
        drop_guard: DropGuard,
    ) {
        log_and_record_completion(
            &services.metrics,
            &services.session_logger,
            &self.model_id,
            req,
            outcome,
        );
        if let Some(guard) = active_guard.as_mut() {
            guard.disarm();
        }
        drop_guard.disarm();
    }
}

async fn run_generate_with_eviction_retry(
    engine: Arc<dyn InferenceEngine>,
    retry_vision: EvictionRetryVisionCtx,
    gen_req: GenerateRequest,
    skipped_images: Vec<(usize, Vec<u8>)>,
    token_tx: mpsc::Sender<TokenBatch>,
    task_cancel: CancellationToken,
) -> Result<GenMetrics, InferenceError> {
    if skipped_images.is_empty() {
        return engine.generate(gen_req, token_tx, task_cancel).await;
    }
    let mut retry_req = gen_req.clone();
    match engine
        .generate(gen_req, token_tx.clone(), task_cancel.clone())
        .await
    {
        Err(InferenceError::MultimodalPrefixEvicted { required, actual })
            if !task_cancel.is_cancelled() =>
        {
            tracing::info!(
                required,
                actual,
                skipped_count = skipped_images.len(),
                "multimodal prefix evicted before execution; resolving skipped images and retrying once"
            );
            let Some(backend) = retry_vision.backend else {
                return Err(InferenceError::Execution(
                    "vision backend unavailable during eviction retry".into(),
                ));
            };
            let cfg = backend.vision_config().await.map_err(|e| {
                InferenceError::Execution(format!("eviction retry vision config failed: {e}"))
            })?;
            let lookup_ctx = VisionCacheLookupCtx {
                backend: &backend,
                cache: &retry_vision.cache,
                coordinator: &retry_vision.coordinator,
                cancel: &task_cancel,
                metrics: &retry_vision.metrics,
                model_id: &retry_vision.model_id,
                vision_config_fingerprint: cfg.fingerprint(),
            };
            for (idx, raw_bytes) in skipped_images {
                if let Some(slot) = retry_req.multimodal_inputs.get_mut(idx) {
                    let emb =
                        resolve_cached_vision_image(&lookup_ctx, idx, slot.content_hash, raw_bytes)
                            .await
                            .map_err(|e| {
                                InferenceError::Execution(format!(
                                    "eviction retry vision encode failed: {e}"
                                ))
                            })?;
                    slot.grid_thw = emb.grid_thw;
                    slot.payload = MultimodalPayload::Encoded(Arc::clone(&emb.embeddings_f16));
                }
            }
            engine.generate(retry_req, token_tx, task_cancel).await
        }
        other => other,
    }
}

#[cfg(test)]
#[path = "session_tests.rs"]
mod tests;

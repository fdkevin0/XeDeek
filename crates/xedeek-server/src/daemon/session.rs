//! Per-model session state ([`ModelSession`]), [`SessionConfig`], and request preparation/execution.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::Response;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;
use tokio::sync::{mpsc, Notify, OnceCell, OwnedSemaphorePermit, Semaphore, SemaphorePermit};
use tokio::task::JoinHandle;
use tokio_util::sync::{CancellationToken, DropGuard};
use xedeek_hf::tokenizer::{
    hash_chat_turn_fnv1a, ChatMessage, EncodedPrompt, IncrementalDetokenizer, ModelTokenizer,
};
use xedeek_hf::vision::{
    inspect_image_header, CpuVisionEncoder, ImageHeaderMeta, VisionConfig, VisionEmbedding,
    VisionError,
};
use xedeek_runtime::telemetry::{
    fnv1a_32, LcpResult, ModelRuntimeInfo, RecentPromptTracker, ServerMetrics, SessionLogger,
};

use crate::assistant_cache::AssistantTokenCache;
use crate::engine_trait::{
    GenMetrics, GenerateRequest, InferenceEngine, InferenceError, MultimodalEmbedding,
    MultimodalPayload, MultimodalSpanKey, PromptCachePlan, TokenBatch,
    MIN_PREFIX_CHECKPOINT_TOKENS,
};
use crate::forensics::{
    log_and_record_completion, CompletionOutcome, PreparedRequest, ResponseFormat,
};
use crate::lock_unpoison;
use crate::openai::{
    build_prefill_checkpoints, expand_vision_placeholders_from_headers,
    extract_multimodal_images_in_place, format_turns_summary, openai_error_response,
    resolve_vision_token_ids, ExpandedVisionPrompt, RequestForensics, ValidatedChatRequest,
    ValidatedCommonParams, ValidatedCompletionRequest, VisionTokenIds,
};
use crate::timings::is_eos_token_id;

/// Error returned by a [`VisionBackend`] during config/weight initialization or image encoding.
#[derive(Debug, Error)]
pub enum VisionBackendError {
    /// Failed to load lightweight `config.json` or ViT weights (HTTP 500 `vision_load_error`).
    #[error("vision backend load failed: {0}")]
    Load(String),
    /// Image bytes could not be decoded or encoded (HTTP 400 `invalid_image`).
    #[error(transparent)]
    Encode(#[from] VisionError),
}

/// Boundary seam decoupling [`ModelSession`] from concrete CPU ViT loading/encoding so
/// header-only pre-queries load zero weights and offline tests can count ViT invocations.
#[async_trait]
pub trait VisionBackend: Send + Sync {
    /// Returns [`VisionConfig`] without loading ViT weights.
    async fn vision_config(&self) -> Result<VisionConfig, VisionBackendError>;
    /// Encodes `images` into FP16 visual token embeddings (lazily loading ViT weights on first call).
    async fn encode_images(
        &self,
        images: Vec<Vec<u8>>,
    ) -> Result<Vec<VisionEmbedding>, VisionBackendError>;
}

struct LazyCpuVisionBackend {
    path: PathBuf,
    config: OnceCell<VisionConfig>,
    encoder: OnceCell<Arc<CpuVisionEncoder>>,
}

impl LazyCpuVisionBackend {
    fn new(path: PathBuf) -> Self {
        Self {
            path,
            config: OnceCell::new(),
            encoder: OnceCell::new(),
        }
    }
}

#[async_trait]
impl VisionBackend for LazyCpuVisionBackend {
    async fn vision_config(&self) -> Result<VisionConfig, VisionBackendError> {
        let path = self.path.clone();
        let cfg = self
            .config
            .get_or_try_init(|| async move {
                let p = path.clone();
                tokio::task::spawn_blocking(move || {
                    if p.is_dir() {
                        VisionConfig::from_hf_dir(&p)
                    } else {
                        Ok(VisionConfig::qwen4_35b_a3b())
                    }
                })
                .await
                .map_err(|e| VisionBackendError::Load(format!("vision config task failed: {e}")))?
                .map_err(|e| VisionBackendError::Load(e.to_string()))
            })
            .await?;
        Ok(cfg.clone())
    }

    async fn encode_images(
        &self,
        images: Vec<Vec<u8>>,
    ) -> Result<Vec<VisionEmbedding>, VisionBackendError> {
        let load_path = self.path.clone();
        let encoder = self
            .encoder
            .get_or_try_init(|| async move {
                let t0 = Instant::now();
                let p = load_path.clone();
                let enc = tokio::task::spawn_blocking(move || CpuVisionEncoder::load(&p))
                    .await
                    .map_err(|e| {
                        VisionBackendError::Load(format!("vision encoder load task failed: {e}"))
                    })?
                    .map_err(|e| VisionBackendError::Load(e.to_string()))?;
                tracing::info!(
                    path = %load_path.display(),
                    load_ms = format_args!("{:.1}", t0.elapsed().as_secs_f64() * 1000.0),
                    "loaded CPU vision encoder (0 B VRAM)"
                );
                Ok::<Arc<CpuVisionEncoder>, VisionBackendError>(Arc::new(enc))
            })
            .await?;
        let enc = Arc::clone(encoder);
        let embeddings = tokio::task::spawn_blocking(move || {
            images
                .iter()
                .map(|img| enc.encode_image_bytes(img))
                .collect::<Result<Vec<_>, VisionError>>()
        })
        .await
        .map_err(|e| VisionBackendError::Load(format!("vision encode task failed: {e}")))??;
        for (idx, emb) in embeddings.iter().enumerate() {
            tracing::info!(
                image_index = idx,
                grid_thw = ?emb.grid_thw,
                num_tokens = emb.num_tokens,
                encode_ms = format_args!("{:.1}", emb.encode_ms),
                "CPU ViT encoded image (0 B VRAM)"
            );
        }
        Ok(embeddings)
    }
}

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
            fail_fast_on_full: false,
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
    vision_backend: Option<Arc<dyn VisionBackend>>,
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
    forensics: RequestForensics,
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
            vision_backend: None,
        }
    }

    /// Attaches an optional resolved HuggingFace model directory for lazy CPU vision encoding.
    #[must_use]
    pub fn with_vision_model_path(mut self, path: Option<PathBuf>) -> Self {
        self.vision_backend = path
            .as_ref()
            .map(|p| Arc::new(LazyCpuVisionBackend::new(p.clone())) as Arc<dyn VisionBackend>);
        self.vision_model_path = path;
        self
    }

    /// Installs a custom [`VisionBackend`] (e.g. deterministic counting encoder in offline tests).
    #[must_use]
    pub fn with_vision_backend(mut self, backend: Arc<dyn VisionBackend>) -> Self {
        self.vision_backend = Some(backend);
        self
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

    async fn inspect_vision_headers(
        &self,
        metrics: &ServerMetrics,
        images: &[Vec<u8>],
    ) -> Result<(Vec<ImageHeaderMeta>, VisionTokenIds, Arc<dyn VisionBackend>), Box<Response>> {
        let vision_ids = resolve_vision_token_ids(&self.tokenizer).map_err(|msg| {
            Box::new(reject_bad_request(
                metrics,
                msg,
                Some("vision_not_supported"),
            ))
        })?;
        let Some(backend) = self.vision_backend.as_ref().map(Arc::clone) else {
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
        Ok((metas, vision_ids, backend))
    }

    async fn resolve_multimodal_payloads(
        &self,
        metrics: &ServerMetrics,
        backend: &Arc<dyn VisionBackend>,
        prompt_ids: &[i32],
        span_keys: &[MultimodalSpanKey],
        images: Vec<Vec<u8>>,
        need_logits: bool,
    ) -> Result<(Vec<MultimodalEmbedding>, Vec<(usize, Vec<u8>)>), Box<Response>> {
        let matched_len = self
            .engine
            .prefix_cache_match_len(prompt_ids, span_keys, need_logits)
            .await;
        let mut to_encode_indices = Vec::new();
        let mut to_encode_bytes = Vec::new();
        let mut skipped_images = Vec::new();
        let mut is_skipped = vec![false; span_keys.len()];
        for ((idx, span), raw_bytes) in span_keys.iter().enumerate().zip(images) {
            if span.token_offset.saturating_add(span.num_tokens) <= matched_len {
                is_skipped[idx] = true;
                skipped_images.push((idx, raw_bytes));
            } else {
                to_encode_indices.push(idx);
                to_encode_bytes.push(raw_bytes);
            }
        }
        let encoded_embs = if to_encode_bytes.is_empty() {
            Vec::new()
        } else {
            backend
                .encode_images(to_encode_bytes)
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
                        metrics,
                        format!("Image encoding failed: {e}"),
                        Some("invalid_image"),
                    )),
                })?
        };
        if !skipped_images.is_empty() {
            tracing::info!(
                skipped_images = skipped_images.len(),
                encoded_images = encoded_embs.len(),
                matched_len,
                "multimodal prefix cache pre-query skipped CPU ViT encoding"
            );
        }
        let mut enc_iter = encoded_embs.into_iter();
        let mut inputs = Vec::with_capacity(span_keys.len());
        for (idx, span) in span_keys.iter().enumerate() {
            if is_skipped[idx] {
                inputs.push(MultimodalEmbedding {
                    token_offset: span.token_offset,
                    grid_thw: span.grid_thw,
                    content_hash: span.content_hash,
                    payload: MultimodalPayload::CachedPrefixSkip,
                });
            } else {
                let emb = enc_iter.next().ok_or_else(|| {
                    Box::new(server_error_resp(
                        "Vision encoding output count mismatch",
                        "vision_encode_error",
                    ))
                })?;
                inputs.push(MultimodalEmbedding {
                    token_offset: span.token_offset,
                    grid_thw: emb.grid_thw,
                    content_hash: span.content_hash,
                    payload: MultimodalPayload::Encoded(Arc::from(emb.embeddings_f16)),
                });
            }
        }
        Ok((inputs, skipped_images))
    }

    fn build_prepared(
        &self,
        services: &DaemonServices,
        common: ValidatedCommonParams,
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
        vision_headers: (Vec<ImageHeaderMeta>, VisionTokenIds, Arc<dyn VisionBackend>),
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
        let (metas, vision_ids, backend) = vision_headers;
        let expanded = expand_vision_placeholders_from_headers(raw_ids, &metas, vision_ids)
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
        let (mm_inputs, skipped) = self
            .resolve_multimodal_payloads(
                metrics,
                &backend,
                &expanded.prompt_ids,
                &expanded.span_keys,
                images,
                need_logits,
            )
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
        let (engine, vision_backend, task_cancel, metrics, activity) = (
            Arc::clone(&self.engine),
            self.vision_backend.clone(),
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
                vision_backend,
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
    vision_backend: Option<Arc<dyn VisionBackend>>,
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
                "multimodal prefix evicted before execution; encoding skipped images and retrying once"
            );
            let Some(backend) = vision_backend else {
                return Err(InferenceError::Execution(
                    "vision backend unavailable during eviction retry".into(),
                ));
            };
            let (indices, raw_images): (Vec<usize>, Vec<Vec<u8>>) =
                skipped_images.into_iter().unzip();
            let encoded = backend.encode_images(raw_images).await.map_err(|e| {
                InferenceError::Execution(format!("eviction retry vision encode failed: {e}"))
            })?;
            for (idx, emb) in indices.into_iter().zip(encoded) {
                if let Some(slot) = retry_req.multimodal_inputs.get_mut(idx) {
                    slot.grid_thw = emb.grid_thw;
                    slot.payload = MultimodalPayload::Encoded(Arc::from(emb.embeddings_f16));
                }
            }
            engine.generate(retry_req, token_tx, task_cancel).await
        }
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use std::future::Future;
    use std::pin::pin;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::task::{Context, Poll, Waker};

    use base64::Engine as _;
    use serde_json::json;
    use xedeek_hf::build_byte_level_vocab;
    use xedeek_runtime::telemetry::TelemetryProbePaths;

    use super::*;
    use crate::control_routes::bind_control_uds;
    use crate::runner_proto::{
        serve_internal_runner_listener, InternalRunnerState, UdsRunnerClient,
    };

    fn crc32_ieee(bytes: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in bytes {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    fn png_chunk(kind: [u8; 4], data: &[u8]) -> Vec<u8> {
        let mut crc_in = Vec::with_capacity(4 + data.len());
        crc_in.extend_from_slice(&kind);
        crc_in.extend_from_slice(data);
        let mut out = Vec::with_capacity(12 + data.len());
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(&crc_in);
        out.extend_from_slice(&crc32_ieee(&crc_in).to_be_bytes());
        out
    }

    fn synthetic_png_data_url(width: u32, height: u32, tag: &[u8]) -> String {
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        let mut text = Vec::with_capacity(4 + tag.len());
        text.extend_from_slice(b"tag\0");
        text.extend_from_slice(tag);
        let mut bytes = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        bytes.extend_from_slice(&png_chunk(*b"IHDR", &ihdr));
        bytes.extend_from_slice(&png_chunk(*b"tEXt", &text));
        bytes.extend_from_slice(&png_chunk(
            *b"IDAT",
            &[
                0x78, 0x01, 0x01, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x01,
            ],
        ));
        bytes.extend_from_slice(&png_chunk(*b"IEND", &[]));
        let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
        format!("data:image/png;base64,{b64}")
    }

    fn session_vision_tokenizer() -> Arc<ModelTokenizer> {
        let specs = [
            ("<|im_start|>", 301u32),
            ("<|im_end|>", 302),
            ("<think>", 303),
            ("</think>", 304),
            ("<tool_call>", 305),
            ("</tool_call>", 306),
            ("<|vision_start|>", 307),
            ("<|image_pad|>", 308),
            ("<|vision_end|>", 309),
        ];
        let added: Vec<Value> = specs
            .iter()
            .map(|&(c, id)| json!({"id": id, "content": c, "special": true}))
            .collect();
        Arc::new(
            ModelTokenizer::with_metadata(
                json!({
                    "version": "2.0",
                    "model": { "type": "BPE", "byte_level": true, "vocab": build_byte_level_vocab(), "merges": [] },
                    "added_tokens": added
                }),
                &json!({"tokenizer_class": "Qwen4Tokenizer", "eos_token": "<|im_end|>"}),
                None,
            )
            .expect("vision tokenizer"),
        )
    }

    fn test_services() -> DaemonServices {
        DaemonServices {
            metrics: Arc::new(ServerMetrics::new(
                ModelRuntimeInfo::default(),
                TelemetryProbePaths::default(),
            )),
            session_logger: Arc::new(SessionLogger::disabled()),
            activity: Arc::new(ActivityTracker::new()),
        }
    }

    struct CountingVisionBackend {
        cfg: VisionConfig,
        encode_calls: AtomicUsize,
        images_encoded: AtomicUsize,
    }

    impl CountingVisionBackend {
        fn new() -> Self {
            let mut cfg = VisionConfig::qwen4_35b_a3b();
            cfg.min_pixels = 32 * 32;
            Self {
                cfg,
                encode_calls: AtomicUsize::new(0),
                images_encoded: AtomicUsize::new(0),
            }
        }

        fn encoded_images(&self) -> usize {
            self.images_encoded.load(Ordering::Acquire)
        }
    }

    #[async_trait]
    impl VisionBackend for CountingVisionBackend {
        async fn vision_config(&self) -> Result<VisionConfig, VisionBackendError> {
            Ok(self.cfg.clone())
        }

        async fn encode_images(
            &self,
            images: Vec<Vec<u8>>,
        ) -> Result<Vec<VisionEmbedding>, VisionBackendError> {
            self.encode_calls.fetch_add(1, Ordering::AcqRel);
            self.images_encoded
                .fetch_add(images.len(), Ordering::AcqRel);
            images
                .iter()
                .map(|raw| {
                    let meta = inspect_image_header(raw, &self.cfg)?;
                    Ok(VisionEmbedding {
                        embeddings_f16: vec![0x3C00; meta.num_tokens * 4],
                        num_tokens: meta.num_tokens,
                        grid_thw: meta.grid_thw,
                        encode_ms: 0.1,
                    })
                })
                .collect()
        }
    }

    struct PrefixTrackingEngine {
        cached: Mutex<Option<(Vec<i32>, Vec<MultimodalSpanKey>)>>,
        evict_once: AtomicBool,
        generate_calls: AtomicUsize,
    }

    impl PrefixTrackingEngine {
        fn new(evict_once: bool) -> Self {
            Self {
                cached: Mutex::new(None),
                evict_once: AtomicBool::new(evict_once),
                generate_calls: AtomicUsize::new(0),
            }
        }

        fn cache_prefix(&self, tokens: Vec<i32>, spans: Vec<MultimodalSpanKey>) {
            *lock_unpoison(&self.cached) = Some((tokens, spans));
        }

        fn generate_calls(&self) -> usize {
            self.generate_calls.load(Ordering::Acquire)
        }
    }

    fn spans_prefix_eq(
        query: &[MultimodalSpanKey],
        prefix_len: usize,
        cached: &[MultimodalSpanKey],
    ) -> bool {
        let q: Vec<_> = query
            .iter()
            .copied()
            .filter(|s| s.token_offset < prefix_len)
            .collect();
        q == cached
    }

    #[async_trait]
    impl InferenceEngine for PrefixTrackingEngine {
        fn runtime_info(&self) -> ModelRuntimeInfo {
            ModelRuntimeInfo::default()
        }

        async fn prefix_cache_match_len(
            &self,
            prompt_ids: &[i32],
            multimodal_spans: &[MultimodalSpanKey],
            _need_logits: bool,
        ) -> usize {
            let guard = lock_unpoison(&self.cached);
            let Some((ref toks, ref spans)) = *guard else {
                return 0;
            };
            if prompt_ids.starts_with(toks) && spans_prefix_eq(multimodal_spans, toks.len(), spans)
            {
                toks.len()
            } else {
                0
            }
        }

        async fn generate(
            &self,
            req: GenerateRequest,
            tx: mpsc::Sender<TokenBatch>,
            _cancel: CancellationToken,
        ) -> Result<GenMetrics, InferenceError> {
            self.generate_calls.fetch_add(1, Ordering::AcqRel);
            let has_skip = req
                .multimodal_inputs
                .iter()
                .any(|m| matches!(m.payload, MultimodalPayload::CachedPrefixSkip));
            if has_skip && self.evict_once.swap(false, Ordering::AcqRel) {
                return Err(InferenceError::MultimodalPrefixEvicted {
                    required: req.prompt_ids.len(),
                    actual: 0,
                });
            }
            let spans: Vec<_> = req
                .multimodal_inputs
                .iter()
                .map(MultimodalEmbedding::span_key)
                .collect();
            self.cache_prefix(req.prompt_ids, spans);
            let _ = tx.send(TokenBatch::from_tokens(vec![42])).await;
            Ok(GenMetrics {
                generated: vec![42],
                ..Default::default()
            })
        }
    }

    fn build_session(
        engine: Arc<dyn InferenceEngine>,
        vision: Arc<CountingVisionBackend>,
    ) -> Arc<ModelSession> {
        Arc::new(
            ModelSession::new(
                1,
                "qwen4-vl-test",
                SessionConfig {
                    max_ctx: 4096,
                    ..SessionConfig::default()
                },
                engine,
                session_vision_tokenizer(),
                CancellationToken::new(),
                ModelRuntimeInfo::default(),
            )
            .with_vision_backend(vision),
        )
    }

    async fn prepare_chat_ok(
        session: &Arc<ModelSession>,
        services: &DaemonServices,
        body: Value,
    ) -> PreparedGeneration {
        let raw = serde_json::to_vec(&body).expect("serialize chat body");
        let parsed = ValidatedChatRequest::parse(&raw).expect("valid chat request");
        match session
            .prepare_request(
                services,
                PrepareInput::Chat(parsed),
                "cmpl-test".into(),
                "127.0.0.1".into(),
                Instant::now(),
            )
            .await
        {
            Ok(p) => p,
            Err(resp) => {
                let status = resp.status();
                let bytes = axum::body::to_bytes(resp.into_body(), 16_384)
                    .await
                    .unwrap_or_default();
                panic!(
                    "prepare_request must succeed: status={status} body={}",
                    String::from_utf8_lossy(&bytes)
                );
            }
        }
    }

    async fn prepare_chat_err_status(
        session: &Arc<ModelSession>,
        services: &DaemonServices,
        body: Value,
    ) -> StatusCode {
        let raw = serde_json::to_vec(&body).expect("serialize chat body");
        let parsed = ValidatedChatRequest::parse(&raw).expect("valid chat request");
        session
            .prepare_request(
                services,
                PrepareInput::Chat(parsed),
                "cmpl-err".into(),
                "127.0.0.1".into(),
                Instant::now(),
            )
            .await
            .err()
            .expect("expected error response")
            .status()
    }

    #[test]
    fn cancelled_waiter_releases_queue_capacity_while_gpu_is_busy() {
        let metrics = Arc::new(ServerMetrics::new(
            ModelRuntimeInfo::default(),
            TelemetryProbePaths::default(),
        ));
        let sem = Arc::new(Semaphore::new(1));
        let _busy = sem.try_acquire().unwrap();
        metrics.inc_queued_requests();
        let ticket = AdmittedSlot::Queued(Arc::clone(&sem), QueueSlot(Arc::clone(&metrics)));
        let cancel = CancellationToken::new();
        let mut wait = pin!(ticket.acquire(&cancel));
        let mut cx = Context::from_waker(Waker::noop());
        assert!(wait.as_mut().poll(&mut cx).is_pending());
        assert_eq!(metrics.queued_requests(), 1);
        cancel.cancel();
        assert!(matches!(wait.as_mut().poll(&mut cx), Poll::Ready(None)));
        assert_eq!(metrics.queued_requests(), 0);
    }

    #[tokio::test]
    async fn multimodal_same_image_skips_vit_while_different_same_res_encodes() {
        let services = test_services();
        let engine = Arc::new(PrefixTrackingEngine::new(false));
        let vision = Arc::new(CountingVisionBackend::new());
        let session = build_session(
            Arc::clone(&engine) as Arc<dyn InferenceEngine>,
            Arc::clone(&vision),
        );

        let img_a = synthetic_png_data_url(64, 64, b"image-A");
        let img_b_same_res = synthetic_png_data_url(64, 64, b"image-B");

        // Turn 1: cold miss -> encodes image A once and caches prefix.
        let t1_body = json!({"messages": [
            {"role": "system", "content": "You are a helpful vision assistant."},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": img_a}},
                {"type": "text", "text": "Describe this image in detail."}
            ]}
        ]});
        let p1 = prepare_chat_ok(&session, &services, t1_body).await;
        assert_eq!(vision.encoded_images(), 1);
        assert_eq!(p1.skipped_images.len(), 0);
        assert!(matches!(
            p1.gen_req.multimodal_inputs[0].payload,
            MultimodalPayload::Encoded(_)
        ));
        let spans1: Vec<_> = p1
            .gen_req
            .multimodal_inputs
            .iter()
            .map(MultimodalEmbedding::span_key)
            .collect();
        let img_a_end = spans1[0].token_offset + spans1[0].num_tokens;
        engine.cache_prefix(p1.gen_req.prompt_ids.clone(), spans1);

        // Turn 2 (same image A, follow-up turn): pre-query hits -> 0 new ViT encodes!
        let t2_body = json!({"messages": [
            {"role": "system", "content": "You are a helpful vision assistant."},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": img_a}},
                {"type": "text", "text": "Describe this image in detail."}
            ]},
            {"role": "assistant", "content": "It is a test square."},
            {"role": "user", "content": "What color is it?"}
        ]});
        let p2 = prepare_chat_ok(&session, &services, t2_body).await;
        assert_eq!(vision.encoded_images(), 1);
        assert_eq!(p2.skipped_images.len(), 1);
        assert!(matches!(
            p2.gen_req.multimodal_inputs[0].payload,
            MultimodalPayload::CachedPrefixSkip
        ));
        assert!(p2.gen_req.cache_plan.sys_prefix_len > 0);
        assert!(p2.gen_req.cache_plan.turn_prefix_len > img_a_end);

        // Same-resolution DIFFERENT image B: MUST miss prefix cache and encode (count -> 2).
        let diff_body = json!({"messages": [
            {"role": "system", "content": "You are a helpful vision assistant."},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": img_b_same_res}},
                {"type": "text", "text": "Describe this image in detail."}
            ]}
        ]});
        let p3 = prepare_chat_ok(&session, &services, diff_body).await;
        assert_eq!(vision.encoded_images(), 2);
        assert_eq!(p3.skipped_images.len(), 0);
        assert!(matches!(
            p3.gen_req.multimodal_inputs[0].payload,
            MultimodalPayload::Encoded(_)
        ));
    }

    #[tokio::test]
    async fn multimodal_selective_multi_image_and_bad_oversized_400_rejection() {
        let services = test_services();
        let engine = Arc::new(PrefixTrackingEngine::new(false));
        let vision = Arc::new(CountingVisionBackend::new());
        let session = build_session(
            Arc::clone(&engine) as Arc<dyn InferenceEngine>,
            Arc::clone(&vision),
        );

        let img_a = synthetic_png_data_url(64, 64, b"multi-A");
        let img_b = synthetic_png_data_url(64, 64, b"multi-B");

        // Bad / corrupt and oversized 9000x9000 images fail with HTTP 400 and 0 ViT calls.
        let corrupt = json!({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AQIDBA=="}},
            {"type": "text", "text": "corrupt"}
        ]}]});
        let oversized = json!({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": synthetic_png_data_url(9000, 9000, b"big")}},
            {"type": "text", "text": "oversized"}
        ]}]});
        assert_eq!(
            prepare_chat_err_status(&session, &services, corrupt).await,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            prepare_chat_err_status(&session, &services, oversized).await,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(vision.encoded_images(), 0);

        // Cache Turn 1 with [A], then send Turn 2 with [A, B]: skips A, encodes ONLY B.
        let t1 = prepare_chat_ok(
            &session,
            &services,
            json!({"messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": img_a}},
                {"type": "text", "text": "First image"}
            ]}]}),
        )
        .await;
        assert_eq!(vision.encoded_images(), 1);
        let spans1: Vec<_> = t1
            .gen_req
            .multimodal_inputs
            .iter()
            .map(MultimodalEmbedding::span_key)
            .collect();
        engine.cache_prefix(t1.gen_req.prompt_ids, spans1);

        let t2 = prepare_chat_ok(
            &session,
            &services,
            json!({"messages": [
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": img_a}},
                    {"type": "text", "text": "First image"}
                ]},
                {"role": "assistant", "content": "Noted."},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": img_b}},
                    {"type": "text", "text": "Compare with second"}
                ]}
            ]}),
        )
        .await;
        assert_eq!(vision.encoded_images(), 2);
        assert_eq!(t2.skipped_images.len(), 1);
        assert_eq!(t2.gen_req.multimodal_inputs.len(), 2);
        assert!(matches!(
            t2.gen_req.multimodal_inputs[0].payload,
            MultimodalPayload::CachedPrefixSkip
        ));
        assert!(matches!(
            t2.gen_req.multimodal_inputs[1].payload,
            MultimodalPayload::Encoded(_)
        ));
    }

    #[tokio::test]
    async fn multimodal_prefix_evicted_over_uds_retries_once_transparently() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sock_path = dir.path().join("mm-evict-retry.sock");
        let backing = Arc::new(PrefixTrackingEngine::new(true));
        let runner_state = Arc::new(InternalRunnerState::new(
            "qwen4-vl-uds",
            Arc::clone(&backing) as Arc<dyn InferenceEngine>,
            SessionConfig::default(),
        ));
        let srv_sock = sock_path.clone();
        let srv_state = Arc::clone(&runner_state);
        let listener = bind_control_uds(&sock_path).expect("bind runner UDS");
        let server_task = tokio::spawn(async move {
            serve_internal_runner_listener(listener, &srv_sock, srv_state).await
        });
        let client = Arc::new(UdsRunnerClient::new(&sock_path));
        assert_eq!(
            client.ready().await.expect("runner ready").model_id,
            "qwen4-vl-uds"
        );

        let services = test_services();
        let vision = Arc::new(CountingVisionBackend::new());
        let session = build_session(
            Arc::clone(&client) as Arc<dyn InferenceEngine>,
            Arc::clone(&vision),
        );
        let img_a = synthetic_png_data_url(64, 64, b"evict-A");
        let req_body = json!({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": img_a}},
            {"type": "text", "text": "Will evict before exec"}
        ]}]});

        // Pre-seed cache so UDS pre-query reports a full hit and skips ViT during prepare.
        let seed = prepare_chat_ok(&session, &services, req_body.clone()).await;
        assert_eq!(vision.encoded_images(), 1);
        let seed_spans: Vec<_> = seed
            .gen_req
            .multimodal_inputs
            .iter()
            .map(MultimodalEmbedding::span_key)
            .collect();
        backing.cache_prefix(seed.gen_req.prompt_ids, seed_spans);

        // Next request skips ViT during prepare (count stays 1), hits PrefixEvicted over UDS,
        // transparently encodes skipped image (count -> 2), and succeeds on retry!
        let prepared = prepare_chat_ok(&session, &services, req_body).await;
        assert_eq!(vision.encoded_images(), 1);
        assert_eq!(prepared.skipped_images.len(), 1);
        let admitted = session.admit_request(&services).expect("admit slot");
        let (mut token_rx, engine_task, _cancel) = session.spawn_generation(
            &services,
            prepared.req.cmpl_id,
            prepared.req.prompt_len,
            prepared.gen_req,
            prepared.skipped_images,
            admitted,
        );
        let (_wait_ms, gen_res, _guard) = await_engine_task(engine_task, Instant::now()).await;
        let metrics = gen_res.expect("transparent eviction retry must succeed");
        assert_eq!(metrics.generated, vec![42]);
        assert_eq!(token_rx.recv().await.unwrap().tokens, vec![42]);
        assert_eq!(vision.encoded_images(), 2);
        assert_eq!(backing.generate_calls(), 2);

        client.shutdown(true).await.expect("shutdown");
        server_task.await.expect("join").expect("serve");
    }
}

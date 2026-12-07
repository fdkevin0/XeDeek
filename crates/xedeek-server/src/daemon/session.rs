//! Per-model session state ([`ModelSession`]), [`SessionConfig`], and shared
//! chat-execution context used by [`crate::DaemonState`].

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::http::{header, HeaderValue, StatusCode};
use axum::response::Response;
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, Notify, OnceCell, OwnedSemaphorePermit, Semaphore, SemaphorePermit};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use xedeek_hf::tokenizer::{
    encode_chat_messages, hash_chat_turn_fnv1a, parse_chat_messages, BpeTokenizer, ChatMessage,
    ChatTemplateStyle, IncrementalDetokenizer, TokenizerError,
};
use xedeek_hf::vision::{CpuVisionEncoder, VisionError};
use xedeek_runtime::telemetry::{
    fnv1a_32, LcpResult, ModelRuntimeInfo, RecentPromptTracker, ServerMetrics, SessionLogger,
};

use crate::assistant_cache::AssistantTokenCache;
use crate::engine_trait::{
    GenMetrics, GenerateRequest, InferenceEngine, InferenceError, MultimodalEmbedding,
    PromptCachePlan, TokenBatch, MIN_PREFIX_CHECKPOINT_TOKENS,
};
use crate::forensics::{
    log_and_record_completion, CancelOnDrop, ChatCompletionParams, CompletionLog, CompletionOutcome,
};
use crate::lock_unpoison;
use crate::openai::{
    expand_vision_placeholders_with_ids, extract_multimodal_images_in_place, openai_error_response,
    resolve_vision_token_ids, ValidatedChatRequest, ValidatedCompletionRequest, VisionTokenIds,
};
use crate::timings::{make_completed_record, CompletedRecordInput};

/// Join handle returned by [`ChatContext::spawn_generation`].
pub(crate) type EngineTaskHandle = JoinHandle<(
    Instant,
    Result<GenMetrics, InferenceError>,
    Option<ActiveRequestGuard>,
)>;

enum VisionLoadError {
    NotConfigured,
    Failed { path: PathBuf, detail: String },
}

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
///
/// Dropping [`ModelSession`] automatically purges the per-model [`AssistantTokenCache`] and
/// [`RecentPromptTracker`] so cross-model token IDs never leak across switches.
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
    tokenizer: Arc<BpeTokenizer>,
    assistant_cache: Mutex<AssistantTokenCache>,
    prompt_tracker: RecentPromptTracker,
    gpu_semaphore: Arc<Semaphore>,
    cancel: CancellationToken,
    /// Lazily loaded CPU vision encoder (initialized on first multimodal request).
    vision_encoder: Arc<OnceCell<Arc<CpuVisionEncoder>>>,
}

impl std::fmt::Debug for ModelSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelSession")
            .field("generation", &self.generation)
            .field("model_id", &self.model_id)
            .field("session_cfg", &self.session_cfg)
            .field("runtime_info", &self.runtime_info)
            .field("available_slots", &self.gpu_semaphore.available_permits())
            .field("cancelled", &self.cancel.is_cancelled())
            .finish_non_exhaustive()
    }
}

impl ModelSession {
    /// Creates a new [`ModelSession`] with fresh caches and a semaphore sized to `session_cfg.max_batch_size`.
    #[must_use]
    pub fn new(
        generation: u64,
        model_id: impl Into<String>,
        session_cfg: SessionConfig,
        engine: Arc<dyn InferenceEngine>,
        tokenizer: Arc<BpeTokenizer>,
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
            vision_encoder: Arc::new(OnceCell::new()),
        }
    }

    /// Attaches an optional resolved HuggingFace model directory (or safetensors path) for lazy CPU vision encoding.
    #[must_use]
    pub fn with_vision_model_path(mut self, path: Option<PathBuf>) -> Self {
        self.vision_model_path = path;
        self
    }

    /// Lazily loads and returns the CPU vision encoder (`0 B` VRAM) for this session.
    async fn get_or_load_vision_encoder(&self) -> Result<Arc<CpuVisionEncoder>, VisionLoadError> {
        let Some(ref path) = self.vision_model_path else {
            return Err(VisionLoadError::NotConfigured);
        };
        let path = path.clone();
        let encoder = self
            .vision_encoder
            .get_or_try_init(|| async move {
                let t0 = Instant::now();
                let load_path = path.clone();
                let enc = tokio::task::spawn_blocking(move || CpuVisionEncoder::load(&load_path))
                    .await
                    .map_err(|e| VisionLoadError::Failed {
                        path: path.clone(),
                        detail: format!("vision encoder load task failed: {e}"),
                    })?
                    .map_err(|e| VisionLoadError::Failed {
                        path: path.clone(),
                        detail: e.to_string(),
                    })?;
                tracing::info!(
                    path = %path.display(),
                    load_ms = format_args!("{:.1}", t0.elapsed().as_secs_f64() * 1000.0),
                    "loaded CPU vision encoder (0 B VRAM)"
                );
                Ok::<Arc<CpuVisionEncoder>, VisionLoadError>(Arc::new(enc))
            })
            .await?;
        Ok(Arc::clone(encoder))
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

    /// Inserts an EOS-terminated assistant turn into the session's token splice LRU cache.
    pub fn cache_assistant_tokens(
        &self,
        prev_turn_fnv1a: u64,
        content: &str,
        reasoning: &str,
        tokens: &[i32],
        initially_in_think: bool,
    ) {
        lock_unpoison(&self.assistant_cache).put(
            prev_turn_fnv1a,
            content,
            reasoning,
            tokens,
            initially_in_think,
        );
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
        let slots = self.max_batch_size() as u32;
        self.gpu_semaphore.try_acquire_many(slots).ok()
    }

    /// Drains all GPU batch slots up to `drain_secs`, cancelling in-flight work immediately when
    /// `force` is set or on timeout. Returns whether forced cancellation occurred.
    pub(crate) async fn drain_active_slots(&self, force: bool, drain_secs: u64) -> bool {
        let mut effective_force = force;
        if force {
            self.cancel.cancel();
        }
        let total_slots = self.max_batch_size() as u32;
        let drain_fut = self.gpu_semaphore.acquire_many(total_slots);
        if drain_secs == 0 && !force {
            if self.gpu_semaphore.try_acquire_many(total_slots).is_err() {
                self.cancel.cancel();
                effective_force = true;
            }
        } else {
            let timeout = Duration::from_secs(drain_secs.max(1));
            if !matches!(tokio::time::timeout(timeout, drain_fut).await, Ok(Ok(_))) {
                tracing::warn!(
                    model = %self.model_id,
                    timeout_secs = drain_secs,
                    "drain timed out; escalating to force cancel"
                );
                self.cancel.cancel();
                effective_force = true;
            }
        }
        effective_force
    }

    pub(crate) fn try_acquire_slot_owned(&self) -> Option<OwnedSemaphorePermit> {
        Arc::clone(&self.gpu_semaphore).try_acquire_owned().ok()
    }

    pub(crate) const fn fail_fast_on_full(&self) -> bool {
        self.session_cfg.fail_fast_on_full
    }

    pub(crate) const fn max_queued_requests(&self) -> usize {
        self.session_cfg.max_queued_requests
    }

    pub(crate) fn resolve_limits(
        &self,
        prompt_len: usize,
        requested_max_tokens: Option<usize>,
        ignore_eos: bool,
    ) -> Result<(usize, i32, i32, Vec<i32>), usize> {
        let max_ctx = self.session_cfg.max_ctx.max(1);
        if prompt_len >= max_ctx {
            return Err(max_ctx);
        }
        let remaining_ctx = max_ctx - prompt_len;
        let effective_default = if self.session_cfg.default_max_tokens > 0 {
            self.session_cfg.default_max_tokens
        } else {
            remaining_ctx
        };
        let max_tokens = match requested_max_tokens {
            Some(requested) => requested.min(remaining_ctx),
            None => effective_default.min(remaining_ctx),
        };
        let base_eos_id = if self.session_cfg.eos_id >= 0 {
            self.session_cfg.eos_id
        } else {
            self.tokenizer.eos_token_id()
        };
        let effective_eos_id = if ignore_eos { -1 } else { base_eos_id };
        let effective_stop_token_ids = if ignore_eos {
            Vec::new()
        } else {
            self.tokenizer
                .eos_token_ids()
                .iter()
                .copied()
                .filter(|&id| id >= 0 && id != effective_eos_id)
                .collect()
        };
        Ok((
            max_tokens,
            base_eos_id,
            effective_eos_id,
            effective_stop_token_ids,
        ))
    }

    pub(crate) fn resolve_vision_token_ids(&self) -> Result<VisionTokenIds, String> {
        resolve_vision_token_ids(&self.tokenizer)
    }

    pub(crate) fn chat_template_style(&self) -> ChatTemplateStyle {
        self.tokenizer.chat_template_style()
    }

    pub(crate) async fn encode_chat_messages_async(
        self: &Arc<Self>,
        messages: Vec<ChatMessage>,
        template_style: ChatTemplateStyle,
        enable_thinking: bool,
        use_splice_cache: bool,
    ) -> Result<
        (
            Vec<ChatMessage>,
            Result<(Vec<i32>, Vec<usize>), TokenizerError>,
            usize,
        ),
        tokio::task::JoinError,
    > {
        let session = Arc::clone(self);
        tokio::task::spawn_blocking(move || {
            let mut splice_hits = 0usize;
            let encoded = if use_splice_cache {
                let mut lookup = |prev_hash: u64, norm_c: &str, norm_r: &str| {
                    let hit =
                        lock_unpoison(&session.assistant_cache).find(prev_hash, norm_c, norm_r);
                    if hit.is_some() {
                        splice_hits += 1;
                    }
                    hit
                };
                encode_chat_messages(
                    &session.tokenizer,
                    &messages,
                    template_style,
                    enable_thinking,
                    Some(&mut lookup),
                )
            } else {
                encode_chat_messages(
                    &session.tokenizer,
                    &messages,
                    template_style,
                    enable_thinking,
                    None,
                )
            };
            (messages, encoded, splice_hits)
        })
        .await
    }

    pub(crate) async fn encode_raw_prompt_async(
        self: &Arc<Self>,
        prompt: String,
    ) -> Result<Result<Vec<i32>, TokenizerError>, tokio::task::JoinError> {
        let session = Arc::clone(self);
        tokio::task::spawn_blocking(move || session.tokenizer.encode(&prompt)).await
    }

    pub(crate) fn new_detokenizer(&self) -> IncrementalDetokenizer<'_> {
        IncrementalDetokenizer::new(&self.tokenizer)
    }

    pub(crate) fn decode_tokens(&self, tokens: &[i32]) -> String {
        self.tokenizer.decode(tokens, true).unwrap_or_default()
    }

    pub(crate) fn decode_token(&self, token_id: u32) -> String {
        i32::try_from(token_id)
            .ok()
            .and_then(|id| self.tokenizer.decode(&[id], false).ok())
            .unwrap_or_default()
    }

    pub(crate) fn spawn_engine_generation(
        &self,
        cmpl_id: String,
        prompt_len: usize,
        gen_req: GenerateRequest,
        mut admitted: AdmittedSlot,
        metrics: Arc<ServerMetrics>,
        activity: Option<Arc<ActivityTracker>>,
    ) -> (
        mpsc::Receiver<TokenBatch>,
        EngineTaskHandle,
        CancellationToken,
    ) {
        let child_cancel = self.cancel.child_token();
        let (token_tx, token_rx) = mpsc::channel::<TokenBatch>(64);
        let engine = Arc::clone(&self.engine);
        let sem = Arc::clone(&self.gpu_semaphore);
        let task_cancel = child_cancel.clone();

        let engine_task = tokio::spawn(async move {
            let permit = match admitted.pre_acquired_permit.take() {
                Some(p) => Ok(p),
                None => sem.acquire_owned().await,
            };
            if let Some(slot) = admitted.queue_slot.as_mut() {
                slot.release();
            }
            let t_run = Instant::now();
            let (res, active_guard) = match permit {
                Ok(_permit) => {
                    if task_cancel.is_cancelled() {
                        (
                            Err(InferenceError::Execution("request cancelled".into())),
                            None,
                        )
                    } else {
                        if let Some(ref tracker) = activity {
                            tracker.mark_activity();
                        }
                        metrics.begin_request_with_id(&cmpl_id, prompt_len, 0);
                        let guard = ActiveRequestGuard::new(
                            Arc::clone(&metrics),
                            cmpl_id,
                            activity.clone(),
                        );
                        let res = engine.generate(gen_req, token_tx, task_cancel).await;
                        (res, Some(guard))
                    }
                }
                Err(_) => (
                    Err(InferenceError::Execution("server shutting down".into())),
                    None,
                ),
            };
            (t_run, res, active_guard)
        });

        (token_rx, engine_task, child_cancel)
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

/// Validated, tokenized raw text prompt and server-derived request metadata for `/v1/completions`.
pub(crate) struct EncodedCompletionPrompt {
    pub(crate) prompt_ids: Vec<i32>,
    pub(crate) cache_plan: PromptCachePlan,
    pub(crate) max_tokens: usize,
    pub(crate) effective_eos_id: i32,
    pub(crate) effective_stop_token_ids: Vec<i32>,
    pub(crate) cache_key_hash: Option<u32>,
    pub(crate) allow_l3_spill: bool,
    pub(crate) lcp: LcpResult,
    pub(crate) model_name: String,
    pub(crate) session_log_enabled: bool,
}

/// Validated, tokenized chat prompt and server-derived request metadata.
pub(crate) struct EncodedChatPrompt {
    pub(crate) messages: Vec<ChatMessage>,
    pub(crate) prompt_ids: Vec<i32>,
    pub(crate) multimodal_inputs: Vec<MultimodalEmbedding>,
    pub(crate) cache_plan: PromptCachePlan,
    pub(crate) max_tokens: usize,
    pub(crate) effective_eos_id: i32,
    pub(crate) effective_stop_token_ids: Vec<i32>,
    pub(crate) sys_tokens: usize,
    pub(crate) splice_hits: usize,
    pub(crate) assistant_turns: usize,
    pub(crate) prev_turn_fnv1a: u64,
    pub(crate) template_style: ChatTemplateStyle,
    pub(crate) enable_thinking: bool,
    pub(crate) initially_in_think: bool,
    pub(crate) cache_key_hash: Option<u32>,
    pub(crate) allow_l3_spill: bool,
    pub(crate) lcp: LcpResult,
    pub(crate) model_name: String,
    pub(crate) session_log_enabled: bool,
}

/// Admission ticket granting either an immediate GPU slot or a queued slot.
pub(crate) struct AdmittedSlot {
    pre_acquired_permit: Option<OwnedSemaphorePermit>,
    queue_slot: Option<QueueSlot>,
}

struct QueueSlot {
    metrics: Arc<ServerMetrics>,
    released: bool,
}

impl QueueSlot {
    fn new(metrics: Arc<ServerMetrics>) -> Self {
        Self {
            metrics,
            released: false,
        }
    }

    fn release(&mut self) {
        if !self.released {
            self.metrics.dec_queued_requests();
            self.released = true;
        }
    }
}

impl Drop for QueueSlot {
    fn drop(&mut self) {
        self.release();
    }
}

/// Cancels an active request in [`ServerMetrics`] on drop unless explicitly disarmed.
pub(crate) struct ActiveRequestGuard {
    metrics: Arc<ServerMetrics>,
    cmpl_id: String,
    activity: Option<Arc<ActivityTracker>>,
    armed: bool,
}

impl ActiveRequestGuard {
    pub(crate) fn new(
        metrics: Arc<ServerMetrics>,
        cmpl_id: String,
        activity: Option<Arc<ActivityTracker>>,
    ) -> Self {
        Self {
            metrics,
            cmpl_id,
            activity,
            armed: true,
        }
    }

    pub(crate) fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ActiveRequestGuard {
    fn drop(&mut self) {
        if self.armed {
            self.metrics.cancel_request(&self.cmpl_id);
        }
        if let Some(ref tracker) = self.activity {
            tracker.mark_activity();
        }
    }
}

/// Execution context pairing a pinned [`ModelSession`] with long-lived daemon telemetry
/// and session logging services.
#[derive(Clone)]
pub(crate) struct ChatContext {
    session: Arc<ModelSession>,
    metrics: Arc<ServerMetrics>,
    session_logger: Arc<SessionLogger>,
    activity: Option<Arc<ActivityTracker>>,
}

impl ChatContext {
    pub(crate) fn new(
        session: Arc<ModelSession>,
        metrics: Arc<ServerMetrics>,
        session_logger: Arc<SessionLogger>,
        activity: Option<Arc<ActivityTracker>>,
    ) -> Self {
        Self {
            session,
            metrics,
            session_logger,
            activity,
        }
    }

    pub(crate) fn is_shutting_down(&self) -> bool {
        self.session.is_cancelled()
    }

    /// Unified completion teardown shared by streaming and non-streaming paths:
    /// records metrics, emits tracing + session logs, and disarms active/cancel guards.
    pub(crate) fn finalize_completion(
        &self,
        params: &ChatCompletionParams,
        outcome: &CompletionOutcome<'_>,
        active_guard: &mut Option<ActiveRequestGuard>,
        drop_guard: &mut CancelOnDrop,
    ) {
        let rec = make_completed_record(
            &CompletedRecordInput {
                client_ip: &params.client_ip,
                stream: outcome.stream,
                prompt_tokens: params.prompt_len,
                queue_wait_ms: outcome.queue_wait_ms,
                ttft_ms: outcome.ttft_ms,
                decode_ms: outcome.decode_ms,
                tpot_ms: outcome.tpot_ms,
                temperature: params.temperature,
                finish_reason: outcome.finish_reason,
                wall_s: outcome.wall_s,
            },
            outcome.gen,
        );
        log_and_record_completion(
            &self.metrics,
            &self.session_logger,
            &self.session.model_id,
            &CompletionLog {
                cmpl_id: &params.cmpl_id,
                client_ip: &params.client_ip,
                stream: outcome.stream,
                prompt_tokens: params.prompt_len,
                temperature: params.temperature,
                finish_reason: outcome.finish_reason,
                queue_wait_ms: outcome.queue_wait_ms,
                ttft_ms: outcome.ttft_ms,
                wall_s: outcome.wall_s,
                content: outcome.content,
                reasoning: outcome.reasoning,
                tool_calls: outcome.tool_calls,
                gen: outcome.gen,
                forensics: &params.forensics,
            },
            rec,
        );
        if let Some(guard) = active_guard.as_mut() {
            guard.disarm();
        }
        drop_guard.disarm();
    }

    /// Records a 400 HTTP rejection and builds an OpenAI-formatted error response.
    pub(crate) fn reject_bad_request(
        &self,
        message: impl Into<String>,
        code: Option<&'static str>,
    ) -> Response {
        self.metrics.record_http_rejection(400);
        openai_error_response(
            StatusCode::BAD_REQUEST,
            message,
            "invalid_request_error",
            code,
        )
    }

    /// Parses, tokenizes (with assistant-turn splice cache), validates context limits,
    /// constructs the prefix cache plan, and records prompt LCP forensics.
    pub(crate) async fn encode_chat_request(
        &self,
        req: &mut ValidatedChatRequest,
    ) -> Result<EncodedChatPrompt, Box<Response>> {
        let images = match extract_multimodal_images_in_place(&mut req.body) {
            Ok(v) => v,
            Err(msg) => {
                return Err(Box::new(
                    self.reject_bad_request(msg, Some("invalid_image_url")),
                ));
            }
        };

        let vision_data = if images.is_empty() {
            None
        } else {
            let vision_ids = match self.session.resolve_vision_token_ids() {
                Ok(ids) => ids,
                Err(msg) => {
                    return Err(Box::new(
                        self.reject_bad_request(msg, Some("vision_not_supported")),
                    ));
                }
            };
            let encoder = match self.session.get_or_load_vision_encoder().await {
                Ok(enc) => enc,
                Err(VisionLoadError::NotConfigured) => {
                    return Err(Box::new(self.reject_bad_request(
                        "Vision input is not enabled for this model: no vision encoder weights found in model directory",
                        Some("vision_not_configured"),
                    )));
                }
                Err(VisionLoadError::Failed { path, detail }) => {
                    tracing::error!(
                        path = %path.display(),
                        error = %detail,
                        "failed to load CPU vision encoder"
                    );
                    return Err(Box::new(openai_error_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "Vision encoder failed to initialize",
                        "server_error",
                        Some("vision_load_error"),
                    )));
                }
            };
            let enc_res = tokio::task::spawn_blocking(move || {
                let mut out = Vec::with_capacity(images.len());
                for img_bytes in &images {
                    out.push(encoder.encode_image_bytes(img_bytes)?);
                }
                Ok::<Vec<_>, VisionError>(out)
            })
            .await;
            let embeddings = match enc_res {
                Ok(Ok(embs)) => embs,
                Ok(Err(e)) => {
                    return Err(Box::new(self.reject_bad_request(
                        format!("Image encoding failed: {e}"),
                        Some("invalid_image"),
                    )));
                }
                Err(e) => {
                    tracing::error!(error = %e, "vision encode blocking task failed");
                    return Err(Box::new(openai_error_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "Vision encoding failed unexpectedly",
                        "server_error",
                        Some("vision_encode_error"),
                    )));
                }
            };
            for (idx, emb) in embeddings.iter().enumerate() {
                tracing::info!(
                    image_index = idx,
                    grid_thw = ?emb.grid_thw,
                    num_tokens = emb.num_tokens,
                    encode_ms = format_args!("{:.1}", emb.encode_ms),
                    "CPU ViT encoded image (0 B VRAM)"
                );
            }
            Some((embeddings, vision_ids))
        };

        let has_images = vision_data.is_some();

        let template_style = self.session.chat_template_style();
        let messages = parse_chat_messages(&req.body, template_style);
        let enable_thinking = req.enable_thinking;
        let initially_in_think =
            enable_thinking && template_style.opens_think_prefix_when_enabled();
        let assistant_turns = messages.iter().filter(|m| m.role == "assistant").count();
        let prev_turn_fnv1a = messages
            .last()
            .map_or(0, |m| hash_chat_turn_fnv1a(&m.role, &m.content));

        let tok_res = self
            .session
            .encode_chat_messages_async(messages, template_style, enable_thinking, !has_images)
            .await;

        let (messages, encoded, splice_hits) = match tok_res {
            Ok(triple) => triple,
            Err(e) => {
                tracing::error!(error = %e, "tokenization blocking task failed");
                return Err(Box::new(openai_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "Internal tokenization error",
                    "server_error",
                    Some("tokenization_error"),
                )));
            }
        };
        let (raw_prompt_ids, explicit_bps) = match encoded {
            Ok(pair) => pair,
            Err(e) => {
                return Err(Box::new(self.reject_bad_request(
                    format!("Tokenization error: {e}"),
                    Some("tokenization_error"),
                )));
            }
        };
        let (prompt_ids, multimodal_inputs) = if let Some((embs, vision_ids)) = vision_data {
            match expand_vision_placeholders_with_ids(&raw_prompt_ids, embs, vision_ids) {
                Ok(pair) => pair,
                Err(msg) => {
                    return Err(Box::new(
                        self.reject_bad_request(msg, Some("vision_tokenization_error")),
                    ));
                }
            }
        } else {
            (raw_prompt_ids, Vec::new())
        };
        let (max_tokens, base_eos_id, effective_eos_id, effective_stop_token_ids) = self
            .resolve_generation_limits(
                prompt_ids.len(),
                req.requested_max_tokens,
                req.ignore_eos,
                "Empty prompt after chat formatting",
            )?;

        let mut cache_plan = PromptCachePlan::default();
        for bp in explicit_bps {
            if bp >= MIN_PREFIX_CHECKPOINT_TOKENS {
                cache_plan.explicit_breakpoints.push(bp);
            }
        }
        cache_plan.explicit_breakpoints.sort_unstable();
        cache_plan.explicit_breakpoints.dedup();

        let mut sys_tokens = 0usize;
        if base_eos_id >= 0 {
            if messages.first().is_some_and(|m| m.role == "system") {
                if let Some(idx) = prompt_ids.iter().position(|&id| id == base_eos_id) {
                    cache_plan.sys_prefix_len = idx + 1;
                    sys_tokens = idx + 1;
                }
            }
            if messages.len() >= 4 {
                let mut seen_last = false;
                for i in (0..prompt_ids.len()).rev() {
                    if prompt_ids[i] == base_eos_id {
                        if seen_last {
                            cache_plan.turn_prefix_len = i + 1;
                            break;
                        }
                        seen_last = true;
                    }
                }
            }
        }

        let cache_key_hash = req
            .prompt_cache_key
            .as_deref()
            .map(|s| fnv1a_32(&s.as_bytes()[..s.len().min(128)]));
        let allow_l3_spill = req.allow_l3_spill;
        cache_plan.has_cache_key = cache_key_hash.is_some();
        cache_plan.allow_l3_spill = allow_l3_spill;

        let lcp = self.session.record_prompt_lcp(&prompt_ids, sys_tokens);

        Ok(EncodedChatPrompt {
            messages,
            prompt_ids,
            multimodal_inputs,
            cache_plan,
            max_tokens,
            effective_eos_id,
            effective_stop_token_ids,
            sys_tokens,
            splice_hits,
            assistant_turns,
            prev_turn_fnv1a,
            template_style,
            enable_thinking,
            initially_in_think,
            cache_key_hash,
            allow_l3_spill,
            lcp,
            model_name: self.session.model_id.clone(),
            session_log_enabled: self.session_logger.enabled(),
        })
    }

    /// Tokenizes a raw `/v1/completions` prompt directly (without chat template wrapping),
    /// validates context limits, builds the prefix cache plan, and records prompt LCP forensics.
    pub(crate) async fn encode_completion_request(
        &self,
        req: &ValidatedCompletionRequest,
    ) -> Result<EncodedCompletionPrompt, Box<Response>> {
        let tok_res = self
            .session
            .encode_raw_prompt_async(req.prompt.clone())
            .await;

        let encoded = match tok_res {
            Ok(res) => res,
            Err(e) => {
                tracing::error!(error = %e, "tokenization blocking task failed");
                return Err(Box::new(openai_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "Internal tokenization error",
                    "server_error",
                    Some("tokenization_error"),
                )));
            }
        };
        let prompt_ids = match encoded {
            Ok(ids) => ids,
            Err(e) => {
                return Err(Box::new(self.reject_bad_request(
                    format!("Tokenization error: {e}"),
                    Some("tokenization_error"),
                )));
            }
        };

        let (max_tokens, _base_eos_id, effective_eos_id, effective_stop_token_ids) = self
            .resolve_generation_limits(
                prompt_ids.len(),
                req.requested_max_tokens,
                req.ignore_eos,
                "Prompt tokenized to zero tokens",
            )?;

        let cache_key_hash = req
            .prompt_cache_key
            .as_deref()
            .map(|s| fnv1a_32(&s.as_bytes()[..s.len().min(128)]));
        let allow_l3_spill = req.allow_l3_spill;
        let cache_plan = PromptCachePlan {
            has_cache_key: cache_key_hash.is_some(),
            allow_l3_spill,
            ..PromptCachePlan::default()
        };

        let lcp = self.session.record_prompt_lcp(&prompt_ids, 0);

        Ok(EncodedCompletionPrompt {
            prompt_ids,
            cache_plan,
            max_tokens,
            effective_eos_id,
            effective_stop_token_ids,
            cache_key_hash,
            allow_l3_spill,
            lcp,
            model_name: self.session.model_id.clone(),
            session_log_enabled: self.session_logger.enabled(),
        })
    }

    fn resolve_generation_limits(
        &self,
        prompt_len: usize,
        requested_max_tokens: Option<usize>,
        ignore_eos: bool,
        empty_prompt_msg: &str,
    ) -> Result<(usize, i32, i32, Vec<i32>), Box<Response>> {
        if prompt_len == 0 {
            return Err(Box::new(
                self.reject_bad_request(empty_prompt_msg, Some("empty_prompt")),
            ));
        }

        self.session
            .resolve_limits(prompt_len, requested_max_tokens, ignore_eos)
            .map_err(|max_ctx| {
                Box::new(self.reject_bad_request(
                    format!("Prompt length ({prompt_len} tokens) exceeds max_ctx ({max_ctx})"),
                    Some("context_length_exceeded"),
                ))
            })
    }

    /// Checks admission limits for this session, returning an [`AdmittedSlot`] or a 503 response.
    pub(crate) fn admit_request(&self) -> Result<AdmittedSlot, Box<Response>> {
        if self.session.is_cancelled() {
            self.metrics.record_http_rejection(503);
            let mut resp = openai_error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "Server not ready",
                "server_error",
                Some("server_not_ready"),
            );
            resp.headers_mut()
                .insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
            return Err(Box::new(resp));
        }

        if let Some(ref tracker) = self.activity {
            tracker.mark_activity();
        }

        if self.session.fail_fast_on_full() {
            if let Some(permit) = self.session.try_acquire_slot_owned() {
                return Ok(AdmittedSlot {
                    pre_acquired_permit: Some(permit),
                    queue_slot: None,
                });
            }
            self.metrics.record_http_rejection(503);
            let mut resp = openai_error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "Server busy; all batch slots active",
                "server_error",
                Some("server_busy"),
            );
            resp.headers_mut()
                .insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
            return Err(Box::new(resp));
        }

        let prev_queued = self.metrics.inc_queued_requests();
        let max_queued = self.session.max_queued_requests();
        if max_queued > 0 && prev_queued >= max_queued as i64 {
            self.metrics.dec_queued_requests();
            self.metrics.record_http_rejection(503);
            let mut resp = openai_error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "Server busy; too many queued requests",
                "server_error",
                Some("server_busy"),
            );
            resp.headers_mut()
                .insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
            return Err(Box::new(resp));
        }

        Ok(AdmittedSlot {
            pre_acquired_permit: None,
            queue_slot: Some(QueueSlot::new(Arc::clone(&self.metrics))),
        })
    }

    /// Spawns the background engine generation task under the session's GPU semaphore and
    /// cancellation hierarchy.
    pub(crate) fn spawn_generation(
        &self,
        cmpl_id: String,
        prompt_len: usize,
        gen_req: GenerateRequest,
        admitted: AdmittedSlot,
    ) -> (
        mpsc::Receiver<TokenBatch>,
        EngineTaskHandle,
        CancellationToken,
    ) {
        self.session.spawn_engine_generation(
            cmpl_id,
            prompt_len,
            gen_req,
            admitted,
            Arc::clone(&self.metrics),
            self.activity.clone(),
        )
    }

    /// Creates an incremental detokenizer backed by the session's loaded tokenizer.
    pub(crate) fn new_detokenizer(&self) -> IncrementalDetokenizer<'_> {
        self.session.new_detokenizer()
    }

    /// Decodes a complete generated token slice to text (skipping special tokens).
    pub(crate) fn decode_tokens(&self, tokens: &[i32]) -> String {
        self.session.decode_tokens(tokens)
    }

    /// Decodes a single token ID for OpenAI `logprobs` payloads (preserving raw token text).
    pub(crate) fn decode_token(&self, token_id: u32) -> String {
        self.session.decode_token(token_id)
    }

    /// Records live token generation progress for an active request.
    pub(crate) fn record_active_tokens(&self, cmpl_id: &str, count: usize) {
        self.metrics.on_active_tokens_for(cmpl_id, count, None);
    }

    /// Caches a clean EOS-terminated assistant turn in the session's token splice LRU cache.
    pub(crate) fn cache_assistant_turn(
        &self,
        prev_turn_fnv1a: u64,
        content: &str,
        reasoning: &str,
        generated: &[i32],
        effective_eos_id: i32,
        effective_stop_token_ids: &[i32],
        initially_in_think: bool,
    ) {
        let ended_with_eos = generated.last().is_some_and(|&tok| {
            crate::timings::is_eos_token_id(tok, effective_eos_id, effective_stop_token_ids)
        });
        if ended_with_eos && generated.len() > 1 {
            let keep = generated.len() - 1;
            self.session.cache_assistant_tokens(
                prev_turn_fnv1a,
                content,
                reasoning,
                &generated[..keep],
                initially_in_think,
            );
        }
    }
}

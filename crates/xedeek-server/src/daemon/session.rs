//! Per-model session state ([`ModelSession`]), [`SessionConfig`], and request preparation/execution.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::http::{header, HeaderValue, StatusCode};
use axum::response::Response;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::{
    mpsc, AcquireError, Notify, OnceCell, OwnedSemaphorePermit, Semaphore, SemaphorePermit,
};
use tokio::task::JoinHandle;
use tokio_util::sync::{CancellationToken, DropGuard};
use xedeek_hf::tokenizer::{
    encode_chat_messages, hash_chat_turn_fnv1a, parse_chat_messages, BpeTokenizer,
    ChatTemplateStyle, IncrementalDetokenizer,
};
use xedeek_hf::vision::{CpuVisionEncoder, VisionEmbedding, VisionError};
use xedeek_runtime::telemetry::{
    fnv1a_32, LcpResult, ModelRuntimeInfo, RecentPromptTracker, ServerMetrics, SessionLogger,
};

use crate::assistant_cache::AssistantTokenCache;
use crate::engine_trait::{
    GenMetrics, GenerateRequest, InferenceEngine, InferenceError, MultimodalEmbedding,
    PromptCachePlan, TokenBatch, MIN_PREFIX_CHECKPOINT_TOKENS,
};
use crate::forensics::{
    log_and_record_completion, CompletionOutcome, PreparedRequest, ResponseFormat,
};
use crate::lock_unpoison;
use crate::openai::{
    build_prefill_checkpoints, expand_vision_placeholders_with_ids,
    extract_multimodal_images_in_place, format_turns_summary, openai_error_response,
    resolve_vision_token_ids, RequestForensics, ValidatedChatRequest, ValidatedCommonParams,
    ValidatedCompletionRequest, VisionTokenIds,
};
use crate::timings::is_eos_token_id;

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
    tokenizer: Arc<BpeTokenizer>,
    assistant_cache: Mutex<AssistantTokenCache>,
    prompt_tracker: RecentPromptTracker,
    gpu_semaphore: Arc<Semaphore>,
    cancel: CancellationToken,
    vision_encoder: Arc<OnceCell<Arc<CpuVisionEncoder>>>,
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
    async fn acquire(
        self,
        cancel: &CancellationToken,
    ) -> Option<Result<OwnedSemaphorePermit, AcquireError>> {
        let wait = async move {
            match self {
                Self::Acquired(permit) => Ok(permit),
                Self::Queued(sem, _ticket) => sem.acquire_owned().await,
            }
        };
        tokio::select! {
            biased;
            () = cancel.cancelled() => None,
            permit = wait => Some(permit),
        }
    }
}

/// Cancels an active request in [`ServerMetrics`] on drop unless explicitly disarmed.
pub(crate) struct ActiveRequestGuard {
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

fn reject_unavailable(metrics: &ServerMetrics, message: &str, code: &'static str) -> Response {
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
    sys_tokens: usize,
    turn_prefix_len: usize,
    explicit_breakpoints: Vec<usize>,
    initially_in_think: bool,
    prev_turn_fnv1a: u64,
    has_tools: bool,
    forensics: RequestForensics,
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

    /// Attaches an optional resolved HuggingFace model directory for lazy CPU vision encoding.
    #[must_use]
    pub fn with_vision_model_path(mut self, path: Option<PathBuf>) -> Self {
        self.vision_model_path = path;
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
        self.gpu_semaphore
            .try_acquire_many(self.max_batch_size() as u32)
            .ok()
    }

    pub(crate) async fn drain_active_slots(&self, force: bool, drain_secs: u64) -> bool {
        let mut effective_force = force;
        if force {
            self.cancel.cancel();
        }
        let total = self.max_batch_size() as u32;
        if drain_secs == 0 && !force {
            if self.gpu_semaphore.try_acquire_many(total).is_err() {
                self.cancel.cancel();
                effective_force = true;
            }
        } else if !matches!(
            tokio::time::timeout(
                Duration::from_secs(drain_secs.max(1)),
                self.gpu_semaphore.acquire_many(total),
            )
            .await,
            Ok(Ok(_))
        ) {
            tracing::warn!(model = %self.model_id, timeout_secs = drain_secs, "drain timed out; escalating to force cancel");
            self.cancel.cancel();
            effective_force = true;
        }
        effective_force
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
                initially_in_think,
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

    async fn encode_vision_images(
        &self,
        metrics: &ServerMetrics,
        images: Vec<Vec<u8>>,
    ) -> Result<(Vec<VisionEmbedding>, VisionTokenIds), Box<Response>> {
        let vision_ids = resolve_vision_token_ids(&self.tokenizer).map_err(|msg| {
            Box::new(reject_bad_request(
                metrics,
                msg,
                Some("vision_not_supported"),
            ))
        })?;
        let Some(ref path) = self.vision_model_path else {
            return Err(Box::new(reject_bad_request(
                metrics,
                "Vision input is not enabled for this model: no vision encoder weights found in model directory",
                Some("vision_not_configured"),
            )));
        };
        let load_path = path.clone();
        let encoder = self
            .vision_encoder
            .get_or_try_init(|| async move {
                let t0 = Instant::now();
                let p = load_path.clone();
                let enc = tokio::task::spawn_blocking(move || CpuVisionEncoder::load(&p))
                    .await
                    .map_err(|e| format!("vision encoder load task failed: {e}"))?
                    .map_err(|e| e.to_string())?;
                tracing::info!(
                    path = %load_path.display(),
                    load_ms = format_args!("{:.1}", t0.elapsed().as_secs_f64() * 1000.0),
                    "loaded CPU vision encoder (0 B VRAM)"
                );
                Ok::<Arc<CpuVisionEncoder>, String>(Arc::new(enc))
            })
            .await
            .map_err(|detail| {
                tracing::error!(path = %path.display(), error = %detail, "failed to load CPU vision encoder");
                Box::new(server_error_resp("Vision encoder failed to initialize", "vision_load_error"))
            })?;
        let enc = Arc::clone(encoder);
        let embeddings = tokio::task::spawn_blocking(move || {
            images
                .iter()
                .map(|img| enc.encode_image_bytes(img))
                .collect::<Result<Vec<_>, VisionError>>()
        })
        .await
        .map_err(|e| {
            tracing::error!(error = %e, "vision encode blocking task failed");
            Box::new(server_error_resp(
                "Vision encoding failed unexpectedly",
                "vision_encode_error",
            ))
        })?
        .map_err(|e| {
            Box::new(reject_bad_request(
                metrics,
                format!("Image encoding failed: {e}"),
                Some("invalid_image"),
            ))
        })?;
        for (idx, emb) in embeddings.iter().enumerate() {
            tracing::info!(
                image_index = idx,
                grid_thw = ?emb.grid_thw,
                num_tokens = emb.num_tokens,
                encode_ms = format_args!("{:.1}", emb.encode_ms),
                "CPU ViT encoded image (0 B VRAM)"
            );
        }
        Ok((embeddings, vision_ids))
    }

    fn base_eos_id(&self) -> i32 {
        if self.session_cfg.eos_id >= 0 {
            self.session_cfg.eos_id
        } else {
            self.tokenizer.eos_token_id()
        }
    }

    fn build_prepared(
        &self,
        services: &DaemonServices,
        common: ValidatedCommonParams,
        empty_prompt_msg: &str,
        mut extras: PreparedExtras,
    ) -> Result<(PreparedRequest, GenerateRequest), Box<Response>> {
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
        let effective_eos_id = if common.ignore_eos {
            -1
        } else {
            self.base_eos_id()
        };
        let effective_stop_token_ids = if common.ignore_eos {
            Vec::new()
        } else {
            self.tokenizer
                .eos_token_ids()
                .iter()
                .copied()
                .filter(|&id| id >= 0 && id != effective_eos_id)
                .collect()
        };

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
        Ok((prepared, gen_req))
    }

    pub(crate) async fn prepare_request(
        self: &Arc<Self>,
        services: &DaemonServices,
        input: PrepareInput,
        cmpl_id: String,
        client_ip: String,
        t_arrival: Instant,
    ) -> Result<(PreparedRequest, GenerateRequest), Box<Response>> {
        let metrics = &services.metrics;
        let tok_err = |e: &dyn std::fmt::Display| {
            Box::new(reject_bad_request(
                metrics,
                format!("Tokenization error: {e}"),
                Some("tokenization_error"),
            ))
        };
        let join_err = |e: tokio::task::JoinError| {
            tracing::error!(error = %e, "tokenization blocking task failed");
            Box::new(server_error_resp(
                "Internal tokenization error",
                "tokenization_error",
            ))
        };

        let (common, empty_msg, extras) = match input {
            PrepareInput::Chat(mut req) => {
                let images =
                    extract_multimodal_images_in_place(&mut req.common.body).map_err(|msg| {
                        Box::new(reject_bad_request(metrics, msg, Some("invalid_image_url")))
                    })?;
                let vision_data = if images.is_empty() {
                    None
                } else {
                    Some(self.encode_vision_images(metrics, images).await?)
                };

                let style = self.tokenizer.chat_template_style();
                let messages = parse_chat_messages(&req.common.body, style);
                let enable_thinking = req.enable_thinking;
                let initially_in_think = enable_thinking && style.opens_think_prefix_when_enabled();
                let assistant_turns = messages.iter().filter(|m| m.role == "assistant").count();
                let prev_turn_fnv1a = messages
                    .last()
                    .map_or(0, |m| hash_chat_turn_fnv1a(&m.role, &m.content));

                let use_splice = vision_data.is_none();
                let session = Arc::clone(self);
                let (messages, encoded, splice_hits) = tokio::task::spawn_blocking(move || {
                    let mut splice_hits = 0usize;
                    let mut lookup = |prev_hash: u64, norm_c: &str, norm_r: &str| {
                        let hit =
                            lock_unpoison(&session.assistant_cache).find(prev_hash, norm_c, norm_r);
                        splice_hits += usize::from(hit.is_some());
                        hit
                    };
                    let res = encode_chat_messages(
                        &session.tokenizer,
                        &messages,
                        style,
                        enable_thinking,
                        use_splice.then_some(&mut lookup as _),
                    );
                    (messages, res, splice_hits)
                })
                .await
                .map_err(join_err)?;
                let (raw_ids, explicit_bps) = encoded.map_err(|e| tok_err(&e))?;
                let (prompt_ids, multimodal_inputs) = match vision_data {
                    Some((embs, vision_ids)) => expand_vision_placeholders_with_ids(
                        &raw_ids, embs, vision_ids,
                    )
                    .map_err(|msg| {
                        Box::new(reject_bad_request(
                            metrics,
                            msg,
                            Some("vision_tokenization_error"),
                        ))
                    })?,
                    None => (raw_ids, Vec::new()),
                };

                if !req.common.ignore_eos && style == ChatTemplateStyle::Harmony {
                    for &stop in &["<|call|>", "<|endoftext|>"] {
                        if !req.common.stop_sequences.iter().any(|s| s == stop) {
                            req.common.stop_sequences.push(stop.to_owned());
                        }
                    }
                }

                let mut explicit_breakpoints: Vec<usize> = explicit_bps
                    .into_iter()
                    .filter(|&bp| bp >= MIN_PREFIX_CHECKPOINT_TOKENS)
                    .collect();
                explicit_breakpoints.sort_unstable();
                explicit_breakpoints.dedup();

                let base_eos_id = self.base_eos_id();
                let (mut sys_tokens, mut turn_prefix_len) = (0usize, 0usize);
                if base_eos_id >= 0 {
                    if messages.first().is_some_and(|m| m.role == "system") {
                        if let Some(idx) = prompt_ids.iter().position(|&id| id == base_eos_id) {
                            sys_tokens = idx + 1;
                        }
                    }
                    if messages.len() >= 4 {
                        if let Some(idx) = prompt_ids
                            .iter()
                            .enumerate()
                            .rev()
                            .filter(|&(_, &id)| id == base_eos_id)
                            .nth(1)
                            .map(|(i, _)| i)
                        {
                            turn_prefix_len = idx + 1;
                        }
                    }
                }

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
                        .map_or(0, |m| fnv1a_32(m.content.as_bytes())),
                    turns: format_turns_summary(&messages),
                    splice_hits,
                    assistant_turns,
                    enable_thinking,
                    ..RequestForensics::default()
                };
                (
                    req.common,
                    "Empty prompt after chat formatting",
                    PreparedExtras {
                        format: ResponseFormat::Chat(style),
                        cmpl_id,
                        client_ip,
                        t_arrival,
                        prompt_ids,
                        multimodal_inputs,
                        sys_tokens,
                        turn_prefix_len,
                        explicit_breakpoints,
                        initially_in_think,
                        prev_turn_fnv1a,
                        has_tools: req.has_tools,
                        forensics,
                    },
                )
            }
            PrepareInput::Completion(req) => {
                let session = Arc::clone(self);
                let prompt = req.prompt;
                let prompt_ids =
                    tokio::task::spawn_blocking(move || session.tokenizer.encode(&prompt))
                        .await
                        .map_err(join_err)?
                        .map_err(|e| tok_err(&e))?;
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
        admitted: AdmittedSlot,
    ) -> (
        mpsc::Receiver<TokenBatch>,
        EngineTaskHandle,
        CancellationToken,
    ) {
        let child_cancel = self.cancel.child_token();
        let (token_tx, token_rx) = mpsc::channel::<TokenBatch>(64);
        let (engine, task_cancel, metrics, activity) = (
            Arc::clone(&self.engine),
            child_cancel.clone(),
            Arc::clone(&services.metrics),
            Arc::clone(&services.activity),
        );
        let engine_task = tokio::spawn(async move {
            let permit = admitted.acquire(&task_cancel).await;
            let t_run = Instant::now();
            let _permit = match permit {
                Some(Ok(permit)) => permit,
                Some(Err(_)) => {
                    return (
                        t_run,
                        Err(InferenceError::Execution("server shutting down".into())),
                        None,
                    )
                }
                None => {
                    return (
                        t_run,
                        Ok(GenMetrics {
                            cancelled: true,
                            ..GenMetrics::default()
                        }),
                        None,
                    )
                }
            };
            activity.mark_activity();
            metrics.begin_request_with_id(&cmpl_id, prompt_len, 0);
            let guard = ActiveRequestGuard {
                metrics,
                cmpl_id,
                activity,
                armed: true,
            };
            let res = engine.generate(gen_req, token_tx, task_cancel).await;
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

#[cfg(test)]
mod tests {
    use std::future::Future;
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};

    use xedeek_runtime::telemetry::TelemetryProbePaths;

    use super::*;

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
}

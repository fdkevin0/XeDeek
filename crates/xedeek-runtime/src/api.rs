//! GPU-agnostic async [`InferenceEngine`] trait and pure request/metric DTOs.
//!
//! Decouples hardware inference implementations (`xedeek-engine`) from HTTP/SSE
//! serving transport (`xedeek-server`) while keeping `xedeek-core` strictly
//! synchronous and free of `tokio`/`async-trait` dependencies.

pub use crate::sampler::{ResponseFormatMode, SamplingParams, TokenLogprob, MAX_TOP_LOGPROBS};
use crate::telemetry::{HardwareCostMetrics, ModelRuntimeInfo};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use thiserror::Error;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// Minimum prefix length before persisting a KV checkpoint.
pub const MIN_PREFIX_CHECKPOINT_TOKENS: usize = 64;

/// Prefix cache checkpoint hints extracted from chat turns and `cache_control`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptCachePlan {
    /// Length in tokens of the leading system turn (`0` if none).
    pub sys_prefix_len: usize,
    /// Length in tokens up to the previous turn boundary (`0` if none).
    pub turn_prefix_len: usize,
    /// Explicit Anthropic-style `cache_control: ephemeral` breakpoint offsets.
    pub explicit_breakpoints: Vec<usize>,
    /// Whether `prompt_cache_key` was supplied by the caller.
    pub has_cache_key: bool,
    /// Whether L2 NVMe spill is permitted (`false` when `prompt_cache_retention == "in_memory"`).
    pub allow_nvme_spill: bool,
}

/// Content-addressed identity of a multimodal visual span within a prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MultimodalSpanKey {
    /// Start index in [`GenerateRequest::prompt_ids`] of the `<|image_pad|>` span.
    pub token_offset: usize,
    /// Number of merged visual tokens occupying `[token_offset..token_offset + num_tokens)`.
    pub num_tokens: usize,
    /// Raw pre-merge ViT patch grid `[grid_t, grid_h, grid_w]`.
    pub grid_thw: [u32; 3],
    /// 128-bit XXH3 content hash of the raw encoded image bytes.
    pub content_hash: [u8; 16],
}

/// Visual token embedding payload for a [`MultimodalEmbedding`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "data", rename_all = "snake_case")]
pub enum MultimodalPayload {
    /// Merged visual token embeddings in IEEE-754 FP16 (`[num_tokens * hidden_size]`).
    Encoded(Arc<[u16]>),
    /// Image span is fully covered by a cached KV prefix; ViT encoding was skipped.
    CachedPrefixSkip,
}

/// Visual token embeddings (or cached-prefix skip marker) and M-RoPE geometry injected at `token_offset`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultimodalEmbedding {
    /// Start index in [`GenerateRequest::prompt_ids`] of the `<|image_pad|>` span to overwrite.
    pub token_offset: usize,
    /// Raw pre-merge ViT patch grid `[grid_t, grid_h, grid_w]`.
    pub grid_thw: [u32; 3],
    /// 128-bit XXH3 content hash of the raw encoded image bytes.
    #[serde(default)]
    pub content_hash: [u8; 16],
    /// Either encoded FP16 visual embeddings or a cached-prefix skip marker.
    pub payload: MultimodalPayload,
}

impl MultimodalEmbedding {
    /// Merged visual token count derived from [`Self::grid_thw`] (2x2 spatial merge).
    #[must_use]
    pub const fn num_tokens(&self) -> usize {
        (self.grid_thw[0] as usize)
            * ((self.grid_thw[1] as usize) / 2)
            * ((self.grid_thw[2] as usize) / 2)
    }

    /// Content-addressed prefix-cache span key for this visual input.
    #[must_use]
    pub const fn span_key(&self) -> MultimodalSpanKey {
        MultimodalSpanKey {
            token_offset: self.token_offset,
            num_tokens: self.num_tokens(),
            grid_thw: self.grid_thw,
            content_hash: self.content_hash,
        }
    }
}

/// Request handed off to [`InferenceEngine::generate`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateRequest {
    /// Encoded prompt token IDs.
    pub prompt_ids: Vec<i32>,
    /// Prefix cache checkpoint plan.
    pub cache_plan: PromptCachePlan,
    /// Maximum new tokens to generate.
    pub max_tokens: usize,
    /// Effective primary EOS token ID (`-1` disables EOS stop).
    pub eos_id: i32,
    /// Additional EOS / turn-stop token IDs (e.g. GLM-4 `<|user|>`, `<|observation|>`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop_token_ids: Vec<i32>,
    /// Sampling hyperparameters.
    pub sampling: SamplingParams,
    /// Optional multimodal visual embeddings to inject during prefill (empty for text-only).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub multimodal_inputs: Vec<MultimodalEmbedding>,
}

/// Borrowed stop policy shared by ordinary decoding, speculative verification and serving.
#[derive(Debug, Clone, Copy)]
pub struct StopTokens<'a> {
    primary: i32,
    additional: &'a [i32],
}

impl<'a> StopTokens<'a> {
    /// A negative primary ID disables only the primary stop.
    #[must_use]
    pub const fn new(primary: i32, additional: &'a [i32]) -> Self {
        Self {
            primary,
            additional,
        }
    }

    /// Whether generation must stop immediately after emitting this token.
    #[must_use]
    pub fn contains(self, token: i32) -> bool {
        (self.primary >= 0 && token == self.primary) || self.additional.contains(&token)
    }
}

impl From<i32> for StopTokens<'_> {
    fn from(primary: i32) -> Self {
        Self::new(primary, &[])
    }
}

impl GenerateRequest {
    /// All token IDs that terminate this generation.
    #[must_use]
    pub fn stop_tokens(&self) -> StopTokens<'_> {
        StopTokens::new(self.eos_id, &self.stop_token_ids)
    }

    /// Returns `true` if `token_id` matches either `eos_id` or any entry in `stop_token_ids`.
    #[must_use]
    pub fn is_eos_token(&self, token_id: i32) -> bool {
        self.stop_tokens().contains(token_id)
    }

    /// Returns `true` if at least one EOS / stop token ID is active for this request.
    #[must_use]
    pub fn has_eos(&self) -> bool {
        self.eos_id >= 0 || !self.stop_token_ids.is_empty()
    }
}

/// Incremental batch of newly generated token IDs streamed from the engine.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TokenBatch {
    /// Newly emitted token IDs (1 for greedy/sampled, `1..=K+1` for speculative verify).
    pub tokens: Vec<i32>,
    /// Optional per-token log-probabilities aligned 1:1 with [`Self::tokens`] when
    /// `SamplingParams::logprobs` is enabled (empty otherwise).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub logprobs: Vec<TokenLogprob>,
}

impl TokenBatch {
    /// Creates a [`TokenBatch`] carrying only token IDs with no log-probabilities.
    #[must_use]
    pub fn from_tokens(tokens: Vec<i32>) -> Self {
        Self {
            tokens,
            logprobs: Vec::new(),
        }
    }
}

/// Detailed execution & hardware telemetry returned when [`InferenceEngine::generate`] finishes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenMetrics {
    /// Full sequence of generated token IDs (including EOS if reached).
    pub generated: Vec<i32>,
    /// Prompt tokens restored from prefix cache.
    pub cached_tokens: i32,
    /// Compute prefill time in milliseconds.
    pub prefill_ms: f64,
    /// Compute decode time in milliseconds.
    pub decode_ms: f64,
    /// Aggregate decode throughput in tokens/second.
    pub tok_s: f64,
    /// Total speculative verification rounds.
    pub verify_rounds: usize,
    /// Speculative draft tokens proposed.
    pub spec_proposed_tokens: u64,
    /// Speculative draft tokens accepted.
    pub spec_accepted_tokens: u64,
    /// Speculative acceptance ratio (`0..=1`).
    pub accept_rate: f64,
    /// Mean speculative draft burst length `K`.
    pub avg_k: f64,
    /// Mean tokens emitted per verification step.
    pub tokens_per_step: f64,
    /// Mean milliseconds per verification step.
    pub ms_per_step: f64,
    /// Overall MoE hot-expert VRAM hit rate (`< 0.0` means N/A).
    pub vram_hit_rate: f64,
    /// Decode-phase MoE VRAM hit rate (`< 0.0` means N/A).
    pub decode_vram_hit_rate: f64,
    /// Prefill-phase MoE VRAM hit rate (`< 0.0` means N/A).
    pub prefill_vram_hit_rate: f64,
    /// MoE EPLB promotions during prefill.
    pub prefill_promotions: u64,
    /// MoE EPLB promotions during decode.
    pub decode_promotions: u64,
    /// Prefix cache hit tier (`-1`=unset, `0`=miss, `1`=l1 VRAM, `2`=l2 NVMe).
    pub cache_tier: i32,
    /// Prefix KV restore time in milliseconds.
    pub prefix_restore_ms: f64,
    /// Router wait latency during decode verify in milliseconds.
    pub route_wait_ms: f64,
    /// Cold CPU MoE latency during decode verify in milliseconds.
    pub cpu_cold_ms: f64,
    /// Measured DDR5 bandwidth in GB/s.
    pub host_ram_gb_s: f64,
    /// Speculative draft execution latency in milliseconds.
    pub draft_ms: f64,
    /// Target LM-head projection & sampling latency in milliseconds.
    pub lm_head_ms: f64,
    /// Token commit & snapshot latency in milliseconds.
    pub commit_ms: f64,
    /// Residual decode telemetry bucket (`decode_ms - accounted_buckets`) in milliseconds;
    /// captures uninstrumented GPU/host time rather than pure CPU submission overhead.
    pub submit_gap_ms: f64,
    /// Adaptive-K RLS slope `beta1` in ms/token.
    pub adaptive_k_rls_slope_ms: f64,
    /// L3 cross-layer prefetch recall (`< 0.0` means N/A).
    pub l3_prefetch_recall: f64,
    /// Histogram of draft `K` choices (`0..=8`).
    pub k_hist: [u64; 9],
    /// Mean active routed experts per token.
    pub mean_active_experts: f64,
    /// Actual 5-medium hardware cost and execution-physics diagnostics.
    pub hw: HardwareCostMetrics,
    /// Whether generation terminated due to cancellation.
    pub cancelled: bool,
}

impl Default for GenMetrics {
    fn default() -> Self {
        Self {
            generated: Vec::new(),
            cached_tokens: 0,
            prefill_ms: 0.0,
            decode_ms: 0.0,
            tok_s: 0.0,
            verify_rounds: 0,
            spec_proposed_tokens: 0,
            spec_accepted_tokens: 0,
            accept_rate: 0.0,
            avg_k: 0.0,
            tokens_per_step: 0.0,
            ms_per_step: 0.0,
            vram_hit_rate: -1.0,
            decode_vram_hit_rate: -1.0,
            prefill_vram_hit_rate: -1.0,
            prefill_promotions: 0,
            decode_promotions: 0,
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
            mean_active_experts: 0.0,
            hw: HardwareCostMetrics::default(),
            cancelled: false,
        }
    }
}

/// Errors returned by an [`InferenceEngine`] implementation.
#[derive(Debug, Error)]
pub enum InferenceError {
    /// Invalid request configuration or context overflow detected by the engine.
    #[error("invalid inference request: {0}")]
    InvalidRequest(String),
    /// Cached prefix covering skipped multimodal images was evicted before execution.
    #[error("cached multimodal prefix evicted: required {required} tokens, restored {actual}")]
    MultimodalPrefixEvicted {
        /// End offset of the furthest `CachedPrefixSkip` span.
        required: usize,
        /// Actual prefix length restored from L1/L2 cache.
        actual: usize,
    },
    /// Runtime execution or device error.
    #[error("inference engine failed: {0}")]
    Execution(String),
}

/// GPU-agnostic async inference engine abstraction decoupling HTTP/SSE transport
/// from concrete hardware runners.
#[async_trait]
pub trait InferenceEngine: Send + Sync + 'static {
    /// Returns static model and VRAM capacity metadata for `/metrics` and `/api/metrics`.
    fn runtime_info(&self) -> ModelRuntimeInfo;

    /// Returns `true` when background weight page-cache prewarming has completed.
    fn is_prewarm_complete(&self) -> bool {
        true
    }

    /// Read-only prefix-cache match probe returning the longest cached prefix length
    /// (in tokens) matching `(prompt_ids, multimodal_spans)` without mutating cache state.
    async fn prefix_cache_match_len(
        &self,
        _prompt_ids: &[i32],
        _multimodal_spans: &[MultimodalSpanKey],
        _need_logits: bool,
    ) -> usize {
        0
    }

    /// Generates completion tokens for `req`, streaming batches non-blockingly over `tx`
    /// and aborting promptly when `cancel` is triggered. Drain the stream concurrently.
    /// A saturated GPU output channel ends the affected request with an execution error.
    async fn generate(
        &self,
        req: GenerateRequest,
        tx: mpsc::Sender<TokenBatch>,
        cancel: CancellationToken,
    ) -> Result<GenMetrics, InferenceError>;
}

/// Static metadata describing a loaded embedding model (for `/v1/models` and validation).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbeddingModelInfo {
    /// Logical model identifier served on `/v1/embeddings` and listed in `/v1/models`.
    pub model_id: String,
    /// Native output embedding dimension (`hidden_size`).
    pub hidden_size: usize,
    /// Maximum supported input sequence length in tokens.
    pub max_ctx: usize,
    /// Human-readable weight precision summary (e.g. `"F32"`, `"Q8_0"`, `"W4A16_G128"`).
    pub weight_precision: String,
    /// GPU VRAM allocated by this embedding model (`0` for pure-CPU runners).
    pub vram_used_bytes: u64,
}

/// Tokenized batch request handed off to [`EmbeddingEngine::embed`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbeddingRequest {
    /// Batch of non-empty input token-ID sequences (`1..=N`).
    pub token_ids: Vec<Vec<i32>>,
    /// Optional Matryoshka Representation Learning (MRL) truncation dimension (`1..=hidden_size`),
    /// applied before L2 normalization.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dimensions: Option<usize>,
}

/// Embedding vectors and token usage returned by [`EmbeddingEngine::embed`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbeddingResponse {
    /// L2-normalized embedding vector for each input sequence, in input order.
    pub embeddings: Vec<Vec<f32>>,
    /// Total prompt tokens across all input sequences.
    pub prompt_tokens: usize,
}

/// Async embedding engine abstraction decoupling `/v1/embeddings` HTTP transport from
/// concrete CPU (0-VRAM) or future hardware embedding runners.
#[async_trait]
pub trait EmbeddingEngine: Send + Sync + 'static {
    /// Returns static model metadata (`hidden_size`, `max_ctx`, `vram_used_bytes`).
    fn info(&self) -> EmbeddingModelInfo;

    /// Computes last-token pooled, optionally MRL-truncated, L2-normalized embeddings
    /// for each input token sequence in `req`.
    async fn embed(&self, req: EmbeddingRequest) -> Result<EmbeddingResponse, InferenceError>;
}

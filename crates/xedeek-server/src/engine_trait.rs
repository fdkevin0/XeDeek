//! Re-exports of the GPU-agnostic [`InferenceEngine`] trait and DTOs from [`xedeek_runtime::api`].

pub use xedeek_runtime::api::{
    GenMetrics, GenerateRequest, InferenceEngine, InferenceError, MultimodalEmbedding,
    MultimodalPayload, MultimodalSpanKey, PromptCachePlan, ResponseFormatMode, TokenBatch,
    TokenLogprob, MAX_TOP_LOGPROBS, MIN_PREFIX_CHECKPOINT_TOKENS,
};

//! Re-exports of the GPU-agnostic [`InferenceEngine`] and [`EmbeddingEngine`] traits and DTOs from [`xedeek_runtime::api`].

pub use xedeek_runtime::api::{
    EmbeddingEngine, EmbeddingModelInfo, EmbeddingRequest, EmbeddingResponse, GenMetrics,
    GenerateRequest, InferenceEngine, InferenceError, MultimodalEmbedding, MultimodalPayload,
    MultimodalSpanKey, PromptCachePlan, ResponseFormatMode, TokenBatch, TokenLogprob,
    MAX_TOP_LOGPROBS, MIN_PREFIX_CHECKPOINT_TOKENS,
};

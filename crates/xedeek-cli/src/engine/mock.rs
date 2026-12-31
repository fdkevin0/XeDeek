//! Deterministic in-process [`MockEngine`] requiring no GPU hardware.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use xedeek_runtime::telemetry::ModelRuntimeInfo;
use xedeek_server::{
    EmbeddingEngine, EmbeddingModelInfo, EmbeddingRequest, EmbeddingResponse, GenMetrics,
    GenerateRequest, InferenceEngine, InferenceError, TokenBatch,
};

use crate::traits::ManagedEngine;

/// Configuration for [`MockEngine`].
#[derive(Debug, Clone)]
pub struct MockEngineConfig {
    /// Reported model name in `/v1/models` and `/metrics`.
    pub model_name: String,
    /// Reported max context window (`<= 0` disables prompt overflow check).
    pub max_ctx: i32,
    /// Deterministic token sequence to emit repeatedly until `max_tokens`.
    pub reply_tokens: Vec<i32>,
    /// Whether to emit `req.eos_id` after `reply_tokens` when space permits.
    pub append_eos: bool,
    /// Whether DFlash2 speculative drafting is reported as active.
    pub dflash2_enabled: bool,
    /// Simulated per-token prefill cost (ms) recorded in [`GenMetrics`].
    pub prefill_ms_per_tok: f64,
    /// Simulated per-token decode cost (ms) recorded in [`GenMetrics`].
    pub decode_ms_per_tok: f64,
}

impl Default for MockEngineConfig {
    fn default() -> Self {
        Self {
            model_name: "xedeek-mock".into(),
            max_ctx: 32_768,
            // ASCII byte-level tokens for "ok" in standard byte BPE test fixtures.
            reply_tokens: vec![111, 107],
            append_eos: true,
            dflash2_enabled: false,
            prefill_ms_per_tok: 0.01,
            decode_ms_per_tok: 0.05,
        }
    }
}

/// Deterministic in-process CPU [`EmbeddingEngine`] (`0 B` VRAM) used with `--mock-engine`.
#[derive(Debug, Clone)]
pub struct MockEmbeddingEngine {
    info: EmbeddingModelInfo,
}

impl MockEmbeddingEngine {
    /// Creates a deterministic mock embedding engine with `hidden_size` and `max_ctx`.
    #[must_use]
    pub fn new(model_id: impl Into<String>, hidden_size: usize, max_ctx: usize) -> Self {
        Self {
            info: EmbeddingModelInfo {
                model_id: model_id.into(),
                hidden_size,
                max_ctx,
                weight_precision: "MOCK".into(),
                vram_used_bytes: 0,
            },
        }
    }
}

#[async_trait]
impl EmbeddingEngine for MockEmbeddingEngine {
    fn info(&self) -> EmbeddingModelInfo {
        self.info.clone()
    }

    async fn embed(&self, req: EmbeddingRequest) -> Result<EmbeddingResponse, InferenceError> {
        if req.token_ids.is_empty() {
            return Err(InferenceError::InvalidRequest(
                "`input` must contain at least one item".into(),
            ));
        }
        let mut embeddings = Vec::with_capacity(req.token_ids.len());
        let mut prompt_tokens = 0usize;
        for seq in &req.token_ids {
            if seq.is_empty() {
                return Err(InferenceError::InvalidRequest(
                    "embedding input must not be empty".into(),
                ));
            }
            if seq.len() > self.info.max_ctx {
                return Err(InferenceError::InvalidRequest(format!(
                    "embedding input length {} exceeds max_ctx {}",
                    seq.len(),
                    self.info.max_ctx
                )));
            }
            prompt_tokens = prompt_tokens.saturating_add(seq.len());
            let mut raw = vec![0.0f32; self.info.hidden_size];
            let last = *seq.last().unwrap_or(&0) as u64;
            let seed = seq.iter().fold(last.wrapping_mul(0x9E37_79B9), |acc, &t| {
                acc.wrapping_mul(31).wrapping_add(t as u64 + 1)
            });
            for (i, slot) in raw.iter_mut().enumerate() {
                let h = seed
                    .wrapping_add((i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                    .rotate_left(17);
                *slot = ((h & 0xFFFF) as f32 / 32768.0) - 1.0;
            }
            embeddings.push(xedeek_engine::finalize_embedding(&raw, req.dimensions)?);
        }
        Ok(EmbeddingResponse {
            embeddings,
            prompt_tokens,
        })
    }
}

/// Deterministic in-process [`ManagedEngine`] requiring no GPU hardware.
#[derive(Debug)]
pub struct MockEngine {
    cfg: MockEngineConfig,
    idle_calls: AtomicU64,
}

impl MockEngine {
    /// Construct a new [`MockEngine`] with explicit configuration.
    #[must_use]
    pub fn new(cfg: MockEngineConfig) -> Self {
        Self {
            cfg,
            idle_calls: AtomicU64::new(0),
        }
    }
}

impl ManagedEngine for MockEngine {
    fn as_inference_engine(self: Arc<Self>) -> Arc<dyn InferenceEngine> {
        self
    }

    fn enter_idle(&self) -> std::result::Result<(), InferenceError> {
        let count = self.idle_calls.fetch_add(1, Ordering::Relaxed) + 1;
        tracing::debug!(idle_calls = count, model = %self.cfg.model_name, "mock engine entered idle");
        Ok(())
    }
}

#[async_trait]
impl InferenceEngine for MockEngine {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: self.cfg.model_name.clone(),
            max_ctx: self.cfg.max_ctx,
            weight_precision: "native (mock)".into(),
            kv_precision: "Q8_0".into(),
            dflash2_enabled: self.cfg.dflash2_enabled,
            ..ModelRuntimeInfo::default()
        }
    }

    async fn generate(
        &self,
        req: GenerateRequest,
        tx: mpsc::Sender<TokenBatch>,
        cancel: CancellationToken,
    ) -> std::result::Result<GenMetrics, InferenceError> {
        if req.prompt_ids.is_empty() {
            return Err(InferenceError::InvalidRequest(
                "prompt_ids must not be empty".into(),
            ));
        }
        if self.cfg.max_ctx > 0 && req.prompt_ids.len() >= self.cfg.max_ctx as usize {
            return Err(InferenceError::InvalidRequest(format!(
                "prompt length {} meets or exceeds max_ctx {}",
                req.prompt_ids.len(),
                self.cfg.max_ctx
            )));
        }

        let max_tokens = req.max_tokens.max(1);
        let mut generated = Vec::with_capacity(max_tokens);

        let template: &[i32] = if self.cfg.reply_tokens.is_empty() {
            &[111, 107]
        } else {
            &self.cfg.reply_tokens
        };

        let should_append_eos = self.cfg.append_eos && req.eos_id >= 0;
        let body_limit = if should_append_eos && template.len() < max_tokens {
            template.len()
        } else {
            max_tokens
        };

        for idx in 0..body_limit {
            if cancel.is_cancelled() {
                return Ok(GenMetrics {
                    generated,
                    cancelled: true,
                    ..GenMetrics::default()
                });
            }
            let mut tok = template[idx % template.len()];
            if tok == req.eos_id {
                tok = tok.saturating_add(1);
            }
            generated.push(tok);
            let batch = if let Some(top_k) = req.sampling.logprobs {
                let vocab_len = (tok.max(0) as usize).saturating_add(1).max(256);
                let mut logits = vec![-4.0f32; vocab_len];
                if tok >= 0 {
                    logits[tok as usize] = 4.0;
                }
                logits[0] = logits[0].max(0.5);
                logits[1] = logits[1].max(-0.5);
                TokenBatch {
                    tokens: vec![tok],
                    logprobs: vec![xedeek_runtime::sampler::compute_token_logprob(
                        &logits,
                        tok.max(0) as u32,
                        usize::from(top_k),
                    )],
                }
            } else {
                TokenBatch::from_tokens(vec![tok])
            };
            if tx.send(batch).await.is_err() {
                return Ok(GenMetrics {
                    generated,
                    cancelled: true,
                    ..GenMetrics::default()
                });
            }
        }

        if should_append_eos && generated.len() < max_tokens && !cancel.is_cancelled() {
            generated.push(req.eos_id);
            let _ = tx.send(TokenBatch::from_tokens(vec![req.eos_id])).await;
        }

        let prefill_ms = (req.prompt_ids.len() as f64) * self.cfg.prefill_ms_per_tok;
        let decode_ms = (generated.len() as f64) * self.cfg.decode_ms_per_tok;
        let tok_s = if decode_ms > 0.0 {
            (generated.len() as f64) * 1000.0 / decode_ms
        } else {
            0.0
        };

        Ok(GenMetrics {
            generated,
            prefill_ms,
            decode_ms,
            tok_s,
            verify_rounds: 1,
            spec_proposed_tokens: if self.cfg.dflash2_enabled { 4 } else { 0 },
            spec_accepted_tokens: if self.cfg.dflash2_enabled { 3 } else { 0 },
            accept_rate: if self.cfg.dflash2_enabled { 0.75 } else { 0.0 },
            avg_k: if self.cfg.dflash2_enabled { 4.0 } else { 0.0 },
            tokens_per_step: 1.0,
            ms_per_step: self.cfg.decode_ms_per_tok,
            ..GenMetrics::default()
        })
    }
}

//! Leaf structured-output factory cache and masked Top-64 fallback sampling helper
//! shared by `causal_target`, `causal_actor`, and `slot_pool`.

use std::sync::Arc;

use xedeek_runtime::api::ResponseFormatMode;
use xedeek_runtime::sampler::{
    CanonicalByteEncoder, StructuredOutputFactory, StructuredOutputMask, TokenSampler,
};

use crate::EngineError;

/// Per-engine cache holding vocabulary byte pieces and a lazily built [`StructuredOutputFactory`]
/// keyed by `eos_id` so `json_object` and `json_schema` requests avoid rebuilding the `TokTrie`.
#[derive(Default)]
pub(crate) struct StructuredOutputCache {
    vocab_pieces: Option<Arc<Vec<Vec<u8>>>>,
    encoder: Option<CanonicalByteEncoder>,
    cached_factory: Option<(Option<u32>, Arc<StructuredOutputFactory>)>,
}

impl StructuredOutputCache {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            vocab_pieces: None,
            encoder: None,
            cached_factory: None,
        }
    }

    pub(crate) fn set_vocab_with_encoder(
        &mut self,
        vocab: Arc<Vec<Vec<u8>>>,
        encoder: Option<CanonicalByteEncoder>,
    ) {
        self.vocab_pieces = Some(vocab);
        self.encoder = encoder;
        self.cached_factory = None;
    }

    pub(crate) fn create_mask(
        &mut self,
        mode: &ResponseFormatMode,
        eos_id: i32,
    ) -> Result<Option<StructuredOutputMask>, EngineError> {
        if !mode.is_constrained() {
            return Ok(None);
        }
        let Some(ref vocab) = self.vocab_pieces else {
            return Ok(None);
        };
        let eos = u32::try_from(eos_id).ok();
        let needs_rebuild =
            !matches!(self.cached_factory, Some((cached_eos, _)) if cached_eos == eos);
        if needs_rebuild {
            let factory = StructuredOutputFactory::new_with_encoder(
                vocab.as_slice(),
                eos,
                self.encoder.clone(),
            )
            .map_err(|err| EngineError::InvalidInput(err.to_string()))?;
            self.cached_factory = Some((eos, Arc::new(factory)));
        }
        let (_, ref factory) = self.cached_factory.as_ref().ok_or_else(|| {
            EngineError::Runtime("structured output factory missing after init".into())
        })?;
        factory
            .create_mask(mode)
            .map_err(|err| EngineError::InvalidInput(err.to_string()))
    }
}

/// Samples a token from GPU-masked Top-64 candidates, falling back safely to the first allowed
/// mask token or `eos_id` when all Top-64 candidate IDs are `-1` (`popcount == 0` / NaN).
pub(crate) fn sample_masked_topk_with_fallback(
    sampler: &mut TokenSampler,
    mask: Option<&StructuredOutputMask>,
    eos_id: i32,
    topk_vals: &[f32],
    topk_ids: &[i32],
    recent_tokens: &[i32],
) -> i32 {
    if topk_ids.iter().any(|&id| id >= 0) {
        sampler.sample_from_topk(topk_vals, topk_ids, recent_tokens)
    } else {
        mask.and_then(StructuredOutputMask::first_allowed_token)
            .map_or_else(|| eos_id.max(0), |id| id as i32)
    }
}

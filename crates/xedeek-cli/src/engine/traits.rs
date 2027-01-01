//! Leaf trait decoupling engine lifecycle (`ManagedEngine`) from concrete
//! production and mock inference engines.

use std::sync::Arc;

use xedeek_engine::OpProfileReport;
use xedeek_server::{InferenceEngine, InferenceError};

/// Extension of [`InferenceEngine`] adding explicit GPU idle residency control
/// for Linux `xe` `gt-c0` power management during daemon idle periods.
pub trait ManagedEngine: InferenceEngine {
    /// Upcast view for `xedeek-server` runner and daemon states.
    fn as_inference_engine(self: Arc<Self>) -> Arc<dyn InferenceEngine>;

    /// Cold model load duration in milliseconds (`0.0` for in-memory mocks).
    fn load_ms(&self) -> f64 {
        0.0
    }

    /// Drain device queues / free transient GPU work so the `xe` GPU can enter RC6/gt-c0 idle.
    fn enter_idle(&self) -> std::result::Result<(), InferenceError>;

    /// Attaches decoded per-token byte pieces for grammar-constrained sampling
    /// (e.g. OpenAI `response_format: {"type": "json_object"}`).
    fn set_vocab_pieces(
        &self,
        _vocab: Arc<Vec<Vec<u8>>>,
    ) -> std::result::Result<(), InferenceError> {
        Ok(())
    }

    /// Attaches decoded per-token byte pieces and an optional canonical BPE encoder enabling
    /// multi-token `llguidance` fast-forward jump-forward decoding.
    fn set_structured_vocab(
        &self,
        vocab: Arc<Vec<Vec<u8>>>,
        _encoder: Option<xedeek_runtime::sampler::CanonicalByteEncoder>,
    ) -> std::result::Result<(), InferenceError> {
        self.set_vocab_pieces(vocab)
    }

    /// Run a calibrated per-op GPU hardware timestamp waterfall across warm `M=1` decode
    /// (`batch_m == 1`) or `M=2..=8` speculative verify (`batch_m > 1`) steps.
    ///
    /// Returns `Ok(None)` for engine families that do not implement per-op GPU profiling.
    fn profile_decode_ops(
        &self,
        _prompt_ids: &[i32],
        _batch_m: usize,
        _warmup_steps: usize,
        _measure_steps: usize,
        _measured_d2d_bw_gb_s: f64,
    ) -> std::result::Result<Option<OpProfileReport>, InferenceError> {
        Ok(None)
    }
}

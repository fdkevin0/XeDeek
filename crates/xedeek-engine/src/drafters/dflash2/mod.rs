//! Model-agnostic DFlash2 speculative block-diffusion drafter runtime.
//!
//! Covers:
//! - [`loader`]: Direct HF Safetensors DFlash2 weight/KV/workspace/selector loader.
//! - [`runner`]: [`DFlash2Runner`] (`append_context_aux`, `draft_step_ref` with 40 KB embed trick).
//! - [`spec`]: [`DFlash2SpecRunner`] implementing [`crate::spec_driver::DraftBackend`].

pub mod loader;
pub mod runner;
pub(crate) mod spec;

pub use runner::DFlash2Runner;
pub(crate) use spec::{load_compiled_with_dflash2, DFlash2SpecRunner};

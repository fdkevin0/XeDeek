//! Model-agnostic DFlash2 speculative block-diffusion drafter runtime.
//!
//! Strictly L1: depends only on `common_exec` (L0) and `kernels`.
//!
//! Covers:
//! - [`kernels`]: Level Zero `.zebin` bindings for the 7 `KernelUnit::Dflash2` kernels
//!   plus 3 Target spec-verify/rollback kernels.
//! - [`loader`]: Direct HF Safetensors DFlash2 weight/KV/workspace/selector loader.
//! - [`runner`]: [`DFlash2Runner`] (`append_context_aux`, `draft_step_ref` with 40 KB embed trick).

pub mod kernels;
pub mod loader;
pub mod runner;

pub use runner::DFlash2Runner;

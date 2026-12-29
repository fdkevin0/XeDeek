//! Pure safe-Rust multimodal frontend for XeDeek: BPE/Tekken/GGUF tokenizers, chat protocol
//! templates/parsers, and the 0-VRAM CPU Vision Encoder.
//!
//! Enforces `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]

#[cfg(feature = "tokenizer")]
pub mod tokenizer;
#[cfg(feature = "vision")]
pub mod vision;

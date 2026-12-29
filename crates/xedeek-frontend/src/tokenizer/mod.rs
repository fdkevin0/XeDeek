//! Checkpoint loading, BPE, generation policy and chat protocols.
pub(crate) mod bpe;
mod bpe_json;
pub mod chat;
mod checkpoint;
mod detokenizer;
mod generation;
mod gguf;
mod tekken;

pub use bpe::{BpeTokenizer, TokenizerError};
pub use chat::*;
pub use checkpoint::ModelTokenizer;
pub use detokenizer::IncrementalDetokenizer;
pub use generation::GenerationPolicy;

fn token_text(v: &serde_json::Value) -> Option<&str> {
    v.as_str().or_else(|| v["content"].as_str())
}

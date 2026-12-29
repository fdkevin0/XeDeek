//! Checkpoint loading, BPE, generation policy and chat protocols.
pub(crate) mod bpe;
mod bpe_json;
pub mod chat;
mod checkpoint;
mod detokenizer;
mod generation;
mod gguf;
mod tekken;

use serde_json::{Map, Value};
pub use xedeek_model_io::byte_level_char;

pub use bpe::{BpeTokenizer, TokenizerError};
pub use chat::*;
pub use checkpoint::ModelTokenizer;
pub use detokenizer::IncrementalDetokenizer;
pub use generation::GenerationPolicy;

/// Builds the 256-entry GPT-2 / Qwen byte-level BPE base vocabulary JSON map (`char -> byte_id`).
#[must_use]
pub fn build_byte_level_vocab() -> Map<String, Value> {
    (0..=255u8)
        .map(|b| (byte_level_char(b).to_string(), Value::from(b)))
        .collect()
}

fn token_text(v: &Value) -> Option<&str> {
    v.as_str().or_else(|| v["content"].as_str())
}

#[cfg(test)]
mod tests {
    use super::build_byte_level_vocab;

    #[test]
    fn build_byte_level_vocab_maps_256_gpt2_entries() {
        let vocab = build_byte_level_vocab();
        assert_eq!(vocab.len(), 256);
        assert_eq!(vocab["¬"], 0xAC);
        assert_eq!(vocab["Ń"], 0xAD);
        assert_eq!(vocab["®"], 0xAE);
    }
}

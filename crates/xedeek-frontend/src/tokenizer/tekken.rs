//! Pure Safe Rust Mistral `tekken.json` (v7–v15) to HuggingFace `tokenizer.json` converter.
//!
//! Reconstructs exact BPE merge rules from Tekken's Tiktoken-style rank table in memory
//! so [`crate::tokenizer::BpeTokenizer`] executes Tekken natively through HuggingFace
//! `tokenizers` with zero additional crate dependencies.

use std::collections::HashMap;

use base64::Engine as _;
use serde::Deserialize;
use serde_json::{json, Map, Value};

#[derive(Deserialize)]
struct TekkenConfig {
    pattern: String,
    #[serde(default)]
    default_num_special_tokens: usize,
    #[serde(default)]
    default_vocab_size: usize,
}

#[derive(Deserialize)]
struct TekkenVocabEntry {
    rank: usize,
    token_bytes: String,
}

#[derive(Deserialize)]
struct TekkenSpecialEntry {
    rank: usize,
    token_str: String,
}

#[derive(Deserialize)]
struct TekkenRoot {
    config: TekkenConfig,
    vocab: Vec<TekkenVocabEntry>,
    #[serde(default)]
    special_tokens: Vec<TekkenSpecialEntry>,
}

/// Returns `true` if a parsed JSON value looks like a Mistral `tekken.json` document.
#[must_use]
pub(crate) fn is_tekken_json(val: &Value) -> bool {
    val.get("config")
        .and_then(|c| c.get("pattern"))
        .and_then(Value::as_str)
        .is_some()
        && val.get("vocab").and_then(Value::as_array).is_some()
        && val.get("model").is_none()
}

fn reconstruct_tekken_vocab_and_merges(
    rank_bytes: &[Vec<u8>],
    rank_unicode: &[String],
    num_special: usize,
) -> (Map<String, Value>, Vec<Value>) {
    let n_bpe = rank_bytes.len();
    let mut bytes_to_rank: HashMap<&[u8], usize> = HashMap::with_capacity(n_bpe);
    for (rank, bytes) in rank_bytes.iter().enumerate() {
        if !bytes.is_empty() {
            bytes_to_rank.entry(bytes.as_slice()).or_insert(rank);
        }
    }

    let mut vocab_map = Map::with_capacity(n_bpe);
    let mut merges: Vec<Value> = Vec::with_capacity(n_bpe.saturating_sub(256));
    let mut parts: Vec<(usize, usize)> = Vec::with_capacity(64);

    for rank in 0..n_bpe {
        let tok = &rank_bytes[rank];
        if tok.is_empty() {
            continue;
        }
        vocab_map.insert(rank_unicode[rank].clone(), json!(rank + num_special));
        if tok.len() <= 1 {
            continue;
        }
        // Reconstruct the unique Tiktoken BPE merge pair that produces `tok` at priority `rank`.
        parts.clear();
        for i in 0..tok.len() {
            parts.push((i, i + 1));
        }
        while parts.len() > 2 {
            let mut best_idx = None;
            let mut best_rank = rank;
            for i in 0..parts.len() - 1 {
                let cand = &tok[parts[i].0..parts[i + 1].1];
                if let Some(&r) = bytes_to_rank.get(cand) {
                    if r < best_rank {
                        best_rank = r;
                        best_idx = Some(i);
                    }
                }
            }
            let Some(i) = best_idx else {
                break;
            };
            parts[i].1 = parts[i + 1].1;
            parts.remove(i + 1);
        }
        if parts.len() == 2 {
            let left = &tok[parts[0].0..parts[0].1];
            let right = &tok[parts[1].0..parts[1].1];
            if let (Some(&lr), Some(&rr)) = (bytes_to_rank.get(left), bytes_to_rank.get(right)) {
                merges.push(json!([rank_unicode[lr], rank_unicode[rr]]));
            }
        }
    }
    (vocab_map, merges)
}

/// Converts a Mistral `tekken.json` [`Value`] into a canonical HuggingFace `tokenizer.json` [`Value`].
pub(crate) fn tekken_to_hf_tokenizer_json(val: Value) -> Result<Value, String> {
    let root: TekkenRoot = serde_json::from_value(val).map_err(|e| e.to_string())?;
    let max_special_rank = root
        .special_tokens
        .iter()
        .map(|s| s.rank.saturating_add(1))
        .max()
        .unwrap_or(0);
    let num_special = root
        .config
        .default_num_special_tokens
        .max(root.special_tokens.len())
        .max(max_special_rank);
    let max_vocab_rank = root
        .vocab
        .iter()
        .map(|e| e.rank.saturating_add(1))
        .max()
        .unwrap_or(0);
    let max_bpe_tokens = if root.config.default_vocab_size > num_special {
        root.config.default_vocab_size - num_special
    } else {
        max_vocab_rank
    };
    let n_bpe = max_vocab_rank.min(max_bpe_tokens);

    let mut rank_bytes: Vec<Vec<u8>> = vec![Vec::new(); n_bpe];
    for entry in root.vocab {
        if entry.rank < n_bpe {
            rank_bytes[entry.rank] = base64::engine::general_purpose::STANDARD
                .decode(entry.token_bytes.trim())
                .map_err(|e| format!("invalid base64 in tekken.json rank {}: {e}", entry.rank))?;
        }
    }

    let b2u = byte_to_unicode_table();
    let mut rank_unicode: Vec<String> = Vec::with_capacity(n_bpe);
    for bytes in &rank_bytes {
        let mut s = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            s.push(b2u[usize::from(b)]);
        }
        rank_unicode.push(s);
    }

    let (vocab_map, merges) =
        reconstruct_tekken_vocab_and_merges(&rank_bytes, &rank_unicode, num_special);

    let mut added_tokens: Vec<Value> = Vec::with_capacity(root.special_tokens.len());
    for sp in root.special_tokens {
        if sp.rank < num_special {
            added_tokens.push(json!({
                "id": sp.rank,
                "content": sp.token_str,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true,
            }));
        }
    }

    Ok(json!({
        "version": "1.0",
        "truncation": Value::Null,
        "padding": Value::Null,
        "added_tokens": added_tokens,
        "normalizer": Value::Null,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": { "Regex": root.config.pattern },
                    "behavior": "Isolated",
                    "invert": false
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": false,
                    "trim_offsets": false,
                    "use_regex": false
                }
            ]
        },
        "post_processor": Value::Null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": false,
            "use_regex": false
        },
        "model": {
            "type": "BPE",
            "dropout": Value::Null,
            "unk_token": Value::Null,
            "continuing_subword_prefix": Value::Null,
            "end_of_word_suffix": Value::Null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": Value::Object(vocab_map),
            "merges": merges
        }
    }))
}

fn byte_to_unicode_table() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut assigned = [false; 256];
    for b in (33u8..=126).chain(161..=172).chain(174..=255) {
        table[usize::from(b)] = char::from(b);
        assigned[usize::from(b)] = true;
    }
    let mut next_cp = 256u32;
    for b in 0..256usize {
        if !assigned[b] {
            table[b] = char::from_u32(next_cp).expect("256..324 are valid Unicode scalar values");
            next_cp += 1;
        }
    }
    table
}

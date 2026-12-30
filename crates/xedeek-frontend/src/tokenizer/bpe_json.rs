//! Checkpoint metadata and XeDeek tokenizer policy.

use std::collections::HashMap;

use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
struct AddedTokenMeta<'a> {
    #[serde(rename = "content")]
    _content: &'a str,
    id: i32,
}

#[derive(Deserialize)]
struct ModelVocabMeta<'a> {
    #[serde(borrow)]
    vocab: HashMap<&'a str, i32>,
}

#[derive(Deserialize)]
pub(crate) struct TokenizerMeta<'a> {
    #[serde(default, borrow)]
    added_tokens: Vec<AddedTokenMeta<'a>>,
    #[serde(borrow)]
    model: ModelVocabMeta<'a>,
}

impl TokenizerMeta<'_> {
    // The backend counts entries. Checkpoints can have holes and repeated special tokens.
    pub(crate) fn max_vocab_len(&self) -> usize {
        self.model
            .vocab
            .values()
            .copied()
            .chain(self.added_tokens.iter().map(|token| token.id))
            .max()
            .and_then(|id| usize::try_from(id).ok())
            .map_or(0, |id| id + 1)
    }
}

pub(crate) fn prepare_vocab(val: &mut Value, strip_unused_think: bool) {
    let Some(root) = val.as_object_mut() else {
        return;
    };
    // Always clear baked-in calibration truncation/padding (e.g. AutoRound `max_length: 2048`):
    // sequence length enforcement belongs strictly to the engine's `max_ctx` check.
    root.insert("truncation".into(), Value::Null);
    root.insert("padding".into(), Value::Null);

    let Some(Value::Array(mut added)) = root.remove("added_tokens") else {
        return;
    };
    if strip_unused_think {
        // Non-thinking Instruct checkpoints (e.g. Qwen3-Coder / Qwen3-Instruct-2507) ship
        // untrained `<think>`/`</think>` placeholder IDs in `added_tokens`. Removing them lets
        // literal `<think>` text tokenize into trained BPE subwords instead of untrained IDs.
        added.retain(|token| {
            !matches!(
                token.get("content").and_then(Value::as_str),
                Some("<think>" | "</think>")
            )
        });
    }
    // The backend assigns new IDs in insertion order for tokens outside the model.
    // Pin the declared IDs first, including gaps and Tekken's low reserved IDs.
    let vocab = &mut root["model"]["vocab"];
    for token in added.iter_mut().filter_map(Value::as_object_mut) {
        for flag in ["single_word", "lstrip", "rstrip", "normalized", "special"] {
            token.entry(flag).or_insert(Value::Bool(false));
        }
        let Some(content) = token.get("content").and_then(Value::as_str) else {
            continue;
        };
        if !content.is_empty() && vocab.get(content).is_none() {
            vocab[content] = token["id"].clone();
        }
    }
    root.insert("added_tokens".into(), Value::Array(added));
}

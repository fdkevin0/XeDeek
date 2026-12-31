//! Pure safe-Rust GGUF embedded tokenizer (`tokenizer.ggml.*` + `tokenizer.chat_template`)
//! builder for both `gpt2` byte-level BPE and `llama` score-priority SentencePiece BPE.

use std::collections::{HashMap, HashSet};

use serde_json::{json, Map, Value};

use crate::tokenizer::{ChatProtocol, TokenizerError};
use xedeek_model_io::gguf::{GgufLoader, GgufValue};

const TOKEN_TYPE_NORMAL: i32 = 1;
const TOKEN_TYPE_UNKNOWN: i32 = 2;
const TOKEN_TYPE_CONTROL: i32 = 3;
const TOKEN_TYPE_USER_DEFINED: i32 = 4;
const TOKEN_TYPE_UNUSED: i32 = 5;
const TOKEN_TYPE_BYTE: i32 = 6;

/// Canonical end-of-generation control token texts scanned across `token_type == CONTROL (3)`
/// to supplement single-scalar `tokenizer.ggml.eos_token_id` in GGUF metadata.
const STANDARD_EOG_MARKERS: &[&str] = &[
    "<|eot_id|>",
    "<|eom_id|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|end_of_text|>",
    "<|end|>",
    "<end_of_turn>",
    "<｜end▁of▁sentence｜>",
    "<|return|>",
    "<|call|>",
];

const QWEN2_PRE_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN35_PRE_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const LLAMA3_PRE_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const MINICPM5_PRE_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const GPT4O_PRE_REGEX: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const TEKKEN_PRE_REGEX: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const GPT2_PRE_REGEX: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

fn split_rule(regex: &str) -> Value {
    json!({
        "type": "Split",
        "pattern": { "Regex": regex },
        "behavior": "Isolated",
        "invert": false
    })
}

fn byte_level_stage(add_prefix_space: bool) -> Value {
    json!({
        "type": "ByteLevel",
        "add_prefix_space": add_prefix_space,
        "trim_offsets": false,
        "use_regex": false
    })
}

/// Maps `tokenizer.ggml.pre` preset names to `(normalizer, pre_tokenizer)` HuggingFace JSON objects.
///
/// Explicitly rejects unknown `pre` strings so unsupported pre-tokenizers never silently corrupt text.
fn resolve_bpe_pre_tokenizer(
    pre: Option<&str>,
    add_space_prefix: bool,
) -> Result<(Value, Value), TokenizerError> {
    let name = pre.unwrap_or("gpt-2");
    let seq = |splits: &[&str]| -> Value {
        let mut stages: Vec<Value> = splits.iter().map(|r| split_rule(r)).collect();
        stages.push(byte_level_stage(add_space_prefix));
        json!({ "type": "Sequence", "pretokenizers": stages })
    };
    match name {
        "qwen2" | "qwen3" | "deepseek-r1-qwen" => {
            Ok((json!({ "type": "NFC" }), seq(&[QWEN2_PRE_REGEX])))
        }
        "qwen35" | "qwen4" => Ok((Value::Null, seq(&[QWEN35_PRE_REGEX]))),
        "minicpm5" => Ok((Value::Null, seq(&[r"\p{N}{1,3}", MINICPM5_PRE_REGEX]))),
        "llama3" | "llama-bpe" | "llama-v3" | "chatglm-bpe" | "chatglm4" | "glm4" | "glm-4" => {
            Ok((Value::Null, seq(&[LLAMA3_PRE_REGEX])))
        }
        "gpt-4o" | "gpt4o" | "o200k" | "o200k_base" | "gpt-oss" => {
            Ok((Value::Null, seq(&[GPT4O_PRE_REGEX])))
        }
        "tekken" | "pixtral" => Ok((Value::Null, seq(&[TEKKEN_PRE_REGEX]))),
        "deepseek-v3" => Ok((
            Value::Null,
            seq(&[
                r"\p{N}{1,3}",
                r"[一-龥぀-ゟ゠-ヿ]+",
                r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##,
            ]),
        )),
        "deepseek-llm" => Ok((
            Value::Null,
            seq(&[
                r"[\r\n]",
                r"[一-龥ࠀ-一぀-ゟ゠-ヿ가-퟿]+",
                r"\s?[\p{L}\p{M}]+",
                r"\s?[\p{P}\p{S}]+",
                r"\p{N}",
            ]),
        )),
        "smollm" | "gpt-2" | "gpt2" | "default" => Ok((Value::Null, seq(&[GPT2_PRE_REGEX]))),
        other => Err(TokenizerError::Chat(format!(
            "unsupported GGUF `tokenizer.ggml.pre` preset {other:?}"
        ))),
    }
}

struct PartitionedVocab {
    vocab_map: Map<String, Value>,
    vocab_keys: HashSet<String>,
    added_tokens: Vec<Value>,
}

fn partition_gguf_tokens(tokens: &[String], token_types: &[i32]) -> PartitionedVocab {
    let mut vocab_map = Map::with_capacity(tokens.len());
    let mut vocab_keys = HashSet::with_capacity(tokens.len());
    let mut seen_added = HashSet::new();
    let mut added_tokens = Vec::new();

    for (id, raw_tok) in tokens.iter().enumerate() {
        let ttype = token_types.get(id).copied().unwrap_or(TOKEN_TYPE_NORMAL);
        let is_special = matches!(
            ttype,
            TOKEN_TYPE_CONTROL | TOKEN_TYPE_UNUSED | TOKEN_TYPE_UNKNOWN
        );
        let is_user_added = ttype == TOKEN_TYPE_USER_DEFINED;

        if is_special || is_user_added {
            let content = if raw_tok.is_empty()
                || vocab_keys.contains(raw_tok.as_str())
                || seen_added.contains(raw_tok.as_str())
            {
                format!("<|xedeek_gguf_special_{id}|>")
            } else {
                raw_tok.clone()
            };
            seen_added.insert(content.clone());
            // Keep `<unk>` in `model.vocab` when `ttype == UNKNOWN` so BPE `unk_token` lookup resolves.
            if ttype == TOKEN_TYPE_UNKNOWN && vocab_keys.insert(content.clone()) {
                vocab_map.insert(content.clone(), json!(id));
            }
            added_tokens.push(json!({
                "id": id,
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": is_special,
            }));
        } else if !raw_tok.is_empty() && vocab_keys.insert(raw_tok.clone()) {
            vocab_map.insert(raw_tok.clone(), json!(id));
        } else {
            let placeholder = format!("<|xedeek_gguf_pad_{id}|>");
            seen_added.insert(placeholder.clone());
            added_tokens.push(json!({
                "id": id,
                "content": placeholder,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true,
            }));
        }
    }

    PartitionedVocab {
        vocab_map,
        vocab_keys,
        added_tokens,
    }
}

fn build_gguf_post_processor(
    gguf: &GgufLoader,
    tokens: &[String],
    bos_id: Option<u32>,
    eos_id: Option<u32>,
) -> Value {
    let add_bos = gguf
        .kv_bool("tokenizer.ggml.add_bos_token")
        .unwrap_or(false);
    let add_eos = gguf
        .kv_bool("tokenizer.ggml.add_eos_token")
        .unwrap_or(false);
    let bos = add_bos
        .then(|| bos_id.and_then(|id| token_str_at(tokens, Some(id)).map(|s| (id, s))))
        .flatten();
    let eos = add_eos
        .then(|| eos_id.and_then(|id| token_str_at(tokens, Some(id)).map(|s| (id, s))))
        .flatten();
    if bos.is_none() && eos.is_none() {
        return Value::Null;
    }
    let mut single = Vec::with_capacity(3);
    let mut pair = Vec::with_capacity(4);
    let mut special_tokens = Map::new();
    let mut add_special = |id: u32, tok: &str| {
        special_tokens.entry(tok.to_owned()).or_insert_with(|| {
            json!({
                "id": tok,
                "ids": [id],
                "tokens": [tok],
            })
        });
        json!({ "SpecialToken": { "id": tok, "type_id": 0 } })
    };
    if let Some((id, tok)) = bos {
        let node = add_special(id, tok);
        single.push(node.clone());
        pair.push(node);
    }
    single.push(json!({ "Sequence": { "id": "A", "type_id": 0 } }));
    pair.push(json!({ "Sequence": { "id": "A", "type_id": 0 } }));
    pair.push(json!({ "Sequence": { "id": "B", "type_id": 0 } }));
    if let Some((id, tok)) = eos {
        let node = add_special(id, tok);
        single.push(node.clone());
        pair.push(node);
    }
    json!({
        "type": "TemplateProcessing",
        "single": single,
        "pair": pair,
        "special_tokens": special_tokens,
    })
}

fn build_gpt2_bpe_spec(
    gguf: &GgufLoader,
    tokens: &[String],
    token_types: &[i32],
    post_processor: &Value,
) -> Result<Value, TokenizerError> {
    let pre = gguf.kv_str("tokenizer.ggml.pre");
    let add_space_prefix = gguf
        .kv_bool("tokenizer.ggml.add_space_prefix")
        .unwrap_or(false);
    let (normalizer, pre_tokenizer) = resolve_bpe_pre_tokenizer(pre, add_space_prefix)?;
    let part = partition_gguf_tokens(tokens, token_types);

    // Know all valid vocab + added token strings so pruned dead merges are skipped safely.
    let mut all_known = part.vocab_keys;
    for item in &part.added_tokens {
        if let Some(c) = item.get("content").and_then(Value::as_str) {
            all_known.insert(c.to_owned());
        }
    }

    let raw_merges = gguf.kv_str_array("tokenizer.ggml.merges").unwrap_or(&[]);
    let mut merges = Vec::with_capacity(raw_merges.len());
    for entry in raw_merges {
        let Some((left, right)) = entry.split_once(' ') else {
            return Err(TokenizerError::Chat(format!(
                "malformed GGUF BPE merge entry {entry:?} (expected `left right`)"
            )));
        };
        if left.is_empty() || right.is_empty() {
            continue;
        }
        let merged = format!("{left}{right}");
        if all_known.contains(left) && all_known.contains(right) && all_known.contains(&merged) {
            merges.push(json!([left, right]));
        }
    }

    Ok(json!({
        "version": "1.0",
        "truncation": Value::Null,
        "padding": Value::Null,
        "added_tokens": part.added_tokens,
        "normalizer": normalizer,
        "pre_tokenizer": pre_tokenizer,
        "post_processor": post_processor,
        "decoder": byte_level_stage(false),
        "model": {
            "type": "BPE",
            "dropout": Value::Null,
            "unk_token": Value::Null,
            "continuing_subword_prefix": Value::Null,
            "end_of_word_suffix": Value::Null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": gguf.kv_bool("tokenizer.ggml.ignore_merges").unwrap_or(matches!(pre, Some("qwen4" | "minicpm5"))),
            "vocab": Value::Object(part.vocab_map),
            "merges": merges,
        }
    }))
}

#[derive(Default)]
struct ByteTrieNode {
    edges: Vec<(u8, u32)>,
    terminal: bool,
}

struct PrefixTrie {
    nodes: Vec<ByteTrieNode>,
}

impl PrefixTrie {
    fn new() -> Self {
        Self {
            nodes: vec![ByteTrieNode::default()],
        }
    }

    fn insert(&mut self, word: &str) {
        let mut cur = 0usize;
        for &b in word.as_bytes() {
            if let Some(&(_, nxt)) = self.nodes[cur].edges.iter().find(|&&(eb, _)| eb == b) {
                cur = nxt as usize;
            } else {
                let nxt = self.nodes.len() as u32;
                self.nodes[cur].edges.push((b, nxt));
                self.nodes.push(ByteTrieNode::default());
                cur = nxt as usize;
            }
        }
        self.nodes[cur].terminal = true;
    }

    fn contains(&self, word: &str) -> bool {
        let mut cur = 0usize;
        for &b in word.as_bytes() {
            let Some(&(_, nxt)) = self.nodes[cur].edges.iter().find(|&&(eb, _)| eb == b) else {
                return false;
            };
            cur = nxt as usize;
        }
        self.nodes[cur].terminal
    }

    /// Invokes `on_prefix(byte_len)` for every proper non-empty prefix `word[..byte_len]` in the Trie.
    fn for_each_proper_prefix(&self, word: &str, mut on_prefix: impl FnMut(usize)) {
        let bytes = word.as_bytes();
        let mut cur = 0usize;
        for (i, &b) in bytes.iter().enumerate() {
            if i > 0 && self.nodes[cur].terminal && word.is_char_boundary(i) {
                on_prefix(i);
            }
            let Some(&(_, nxt)) = self.nodes[cur].edges.iter().find(|&&(eb, _)| eb == b) else {
                return;
            };
            cur = nxt as usize;
        }
    }
}

fn build_llama_spm_spec(
    gguf: &GgufLoader,
    tokens: &[String],
    token_types: &[i32],
    unk_token: Option<&str>,
    post_processor: &Value,
) -> Result<Value, TokenizerError> {
    let scores = gguf
        .kv_val("tokenizer.ggml.scores")
        .and_then(GgufValue::to_f32_vec)
        .unwrap_or_else(|| vec![0.0f32; tokens.len()]);
    if scores.len() < tokens.len() {
        return Err(TokenizerError::Chat(format!(
            "GGUF `tokenizer.ggml.scores` len {} < tokens len {}",
            scores.len(),
            tokens.len()
        )));
    }

    let part = partition_gguf_tokens(tokens, token_types);
    let mut trie = PrefixTrie::new();
    let mut merge_targets: Vec<(usize, &str)> = Vec::new();

    for (id, tok) in tokens.iter().enumerate() {
        let ttype = token_types.get(id).copied().unwrap_or(TOKEN_TYPE_NORMAL);
        if ttype != TOKEN_TYPE_NORMAL || tok.is_empty() {
            continue;
        }
        // Exclude `<0xNN>` byte-fallback tokens from subword merge splits even if typed NORMAL.
        if ttype == TOKEN_TYPE_BYTE || crate::tokenizer::bpe::parse_spm_byte_token(tok).is_some() {
            continue;
        }
        if part.vocab_map.get(tok.as_str()).and_then(Value::as_u64) == Some(id as u64) {
            trie.insert(tok);
            if tok.chars().nth(1).is_some() {
                merge_targets.push((id, tok.as_str()));
            }
        }
    }

    // Enumerate ALL valid 2-piece splits `(T[..k], T[k..])` sorted by `scores[id(T)]` desc, ID asc.
    let mut candidates: Vec<(f32, usize, usize, &str, &str)> = Vec::new();
    for &(id, tok) in &merge_targets {
        let score = scores[id];
        trie.for_each_proper_prefix(tok, |k| {
            let right = &tok[k..];
            if trie.contains(right) {
                candidates.push((score, id, k, &tok[..k], right));
            }
        });
    }
    candidates.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    let merges: Vec<Value> = candidates
        .into_iter()
        .map(|(_, _, _, l, r)| json!([l, r]))
        .collect();

    let add_space_prefix = gguf
        .kv_bool("tokenizer.ggml.add_space_prefix")
        .unwrap_or(true);
    let normalizer = if add_space_prefix {
        json!({
            "type": "Sequence",
            "normalizers": [
                { "type": "Prepend", "prepend": "\u{2581}" },
                { "type": "Replace", "pattern": { "String": " " }, "content": "\u{2581}" }
            ]
        })
    } else {
        json!({
            "type": "Replace",
            "pattern": { "String": " " },
            "content": "\u{2581}"
        })
    };

    let mut decoders = vec![
        json!({ "type": "Replace", "pattern": { "String": "\u{2581}" }, "content": " " }),
        json!({ "type": "ByteFallback" }),
        json!({ "type": "Fuse" }),
    ];
    if add_space_prefix {
        decoders.push(json!({ "type": "Strip", "content": " ", "start": 1, "stop": 0 }));
    }

    let unk_val = unk_token
        .filter(|u| part.vocab_map.contains_key(*u))
        .map_or(Value::Null, |u| Value::String(u.to_owned()));

    Ok(json!({
        "version": "1.0",
        "truncation": Value::Null,
        "padding": Value::Null,
        "added_tokens": part.added_tokens,
        "normalizer": normalizer,
        "pre_tokenizer": Value::Null,
        "post_processor": post_processor,
        "decoder": { "type": "Sequence", "decoders": decoders },
        "model": {
            "type": "BPE",
            "dropout": Value::Null,
            "unk_token": unk_val,
            "continuing_subword_prefix": Value::Null,
            "end_of_word_suffix": Value::Null,
            "fuse_unk": true,
            "byte_fallback": true,
            "ignore_merges": gguf.kv_bool("tokenizer.ggml.ignore_merges").unwrap_or(false),
            "vocab": Value::Object(part.vocab_map),
            "merges": merges,
        }
    }))
}

fn token_str_at(tokens: &[String], id: Option<u32>) -> Option<&str> {
    let idx = usize::try_from(id?).ok()?;
    tokens
        .get(idx)
        .map(String::as_str)
        .filter(|s| !s.is_empty())
}

fn collect_gguf_eos_ids(
    gguf: &GgufLoader,
    vocab_len: usize,
    eos_id: Option<u32>,
    control_by_text: &HashMap<&str, i32>,
    inferred_protocol: Option<ChatProtocol>,
) -> Vec<i32> {
    // Collect primary EOS + optional `eos_token_ids` array + `CONTROL (3)` standard EOG scan.
    // In OpenAI Harmony, `<|end|>` is the intra-turn channel delimiter (`analysis` -> `final`),
    // never an end-of-generation stop (`<|return|>`, `<|call|>`, and `<|endoftext|>` end generation).
    let mut eos_ids: Vec<i32> = Vec::new();
    let mut push_eos = |id: i32| {
        if id >= 0 && (id as usize) < vocab_len && !eos_ids.contains(&id) {
            eos_ids.push(id);
        }
    };
    if let Some(id) = eos_id.and_then(|u| i32::try_from(u).ok()) {
        push_eos(id);
    }
    if let Some(arr) = gguf
        .kv_val("tokenizer.ggml.eos_token_ids")
        .and_then(GgufValue::to_i32_vec)
    {
        for id in arr {
            push_eos(id);
        }
    }
    for &marker in STANDARD_EOG_MARKERS {
        if inferred_protocol == Some(ChatProtocol::Harmony) && marker == "<|end|>" {
            continue;
        }
        if let Some(&id) = control_by_text.get(marker) {
            push_eos(id);
        }
    }
    // GLM-4 chat templates (`[gMASK]<sop><|user|>...<|assistant|>...`) omit an assistant turn-end
    // delimiter; generation stops when the next `<|user|>` or `<|observation|>` turn header arrives.
    if control_by_text.contains_key("[gMASK]") && control_by_text.contains_key("<sop>") {
        for glm_stop in ["<|user|>", "<|observation|>"] {
            if let Some(&id) = control_by_text.get(glm_stop) {
                push_eos(id);
            }
        }
    }
    eos_ids
}

/// Builds `(tokenizer_spec, synthetic_tokenizer_config, generation_config, inferred_protocol)`
/// from embedded GGUF metadata.
pub(super) fn build_gguf_tokenizer_parts(
    gguf: &GgufLoader,
    protocol_override: Option<ChatProtocol>,
) -> Result<(Value, Value, Value, Option<ChatProtocol>), TokenizerError> {
    let tokens = gguf
        .kv_str_array("tokenizer.ggml.tokens")
        .filter(|t| !t.is_empty())
        .ok_or_else(|| {
            TokenizerError::Chat("GGUF missing non-empty `tokenizer.ggml.tokens`".into())
        })?;
    let token_types = gguf
        .kv_val("tokenizer.ggml.token_type")
        .and_then(GgufValue::to_i32_vec)
        .unwrap_or_default();

    let bos_id = gguf.kv_u32("tokenizer.ggml.bos_token_id");
    let eos_id = gguf.kv_u32("tokenizer.ggml.eos_token_id");
    let pad_id = gguf.kv_u32("tokenizer.ggml.padding_token_id");
    let unk_id = gguf.kv_u32("tokenizer.ggml.unknown_token_id");

    let bos_str = token_str_at(tokens, bos_id);
    let eos_str = token_str_at(tokens, eos_id);
    let pad_str = token_str_at(tokens, pad_id);
    let unk_str = token_str_at(tokens, unk_id);

    let model_kind = gguf
        .kv_str("tokenizer.ggml.model")
        .ok_or_else(|| TokenizerError::Chat("GGUF missing `tokenizer.ggml.model` string".into()))?;
    let post_processor = build_gguf_post_processor(gguf, tokens, bos_id, eos_id);
    let spec = match model_kind {
        "gpt2" => build_gpt2_bpe_spec(gguf, tokens, &token_types, &post_processor)?,
        "llama" => build_llama_spm_spec(gguf, tokens, &token_types, unk_str, &post_processor)?,
        other => {
            return Err(TokenizerError::Chat(format!(
                "unsupported GGUF `tokenizer.ggml.model` {other:?} (expected \"gpt2\" or \"llama\")"
            )));
        }
    };

    // Synthesize `tokenizer_config.json` equivalent so `minijinja` receives `bos_token` / `eos_token` / `pad_token` / `unk_token`.
    let mut cfg = Map::new();
    for (key, val) in [
        ("bos_token", bos_str),
        ("eos_token", eos_str),
        ("pad_token", pad_str),
        ("unk_token", unk_str),
    ] {
        if let Some(s) = val {
            cfg.insert(key.to_owned(), Value::String(s.to_owned()));
        }
    }
    if let Some(tmpl) = gguf
        .kv_str("tokenizer.chat_template")
        .filter(|s| !s.trim().is_empty())
    {
        cfg.insert("chat_template".to_owned(), Value::String(tmpl.to_owned()));
    }

    // Map token text -> control token IDs for protocol inference and standard EOG scan.
    let mut control_by_text: HashMap<&str, i32> = HashMap::new();
    for (idx, tok) in tokens.iter().enumerate() {
        let ttype = token_types.get(idx).copied().unwrap_or(TOKEN_TYPE_NORMAL);
        if ttype == TOKEN_TYPE_CONTROL {
            if let Ok(id32) = i32::try_from(idx) {
                control_by_text.entry(tok.as_str()).or_insert(id32);
            }
        }
    }

    let inferred_protocol = protocol_override.or_else(|| {
        if eos_str == Some("<|return|>")
            || (gguf.kv_str("general.architecture") == Some("gpt-oss")
                && [
                    "<|start|>",
                    "<|end|>",
                    "<|channel|>",
                    "<|message|>",
                    "<|return|>",
                    "<|call|>",
                ]
                .iter()
                .all(|m| control_by_text.contains_key(m)))
        {
            Some(ChatProtocol::Harmony)
        } else {
            None
        }
    });

    let eos_ids = collect_gguf_eos_ids(
        gguf,
        tokens.len(),
        eos_id,
        &control_by_text,
        inferred_protocol,
    );
    let generation_json = if eos_ids.is_empty() {
        Value::Null
    } else {
        json!({ "eos_token_id": eos_ids })
    };

    Ok((spec, Value::Object(cfg), generation_json, inferred_protocol))
}

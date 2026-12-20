//! Shared test fixtures for `xedeek-hf` integration tests.
#![allow(
    dead_code,
    reason = "Shared test helpers used by subsets of integration test binaries"
)]

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{json, Value};
#[cfg(feature = "tokenizer")]
use xedeek_hf::tokenizer::{ChatStreamOutput, ChatStreamParser, ModelTokenizer, ParsedToolCall};
use xedeek_hf::{
    build_byte_level_vocab, byte_level_char, write_safetensors, SafetensorsOutputTensor,
};

pub type StEntry = (String, &'static str, Vec<usize>, Vec<u8>);

pub fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

pub fn det_vec(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            (((i.wrapping_add(seed).wrapping_mul(2_654_435_761) >> 20) & 0xFF) as f32 / 128.0 - 1.0)
                * scale
        })
        .collect()
}

pub fn det_mat(rows: usize, cols: usize, scale: f32) -> Vec<f32> {
    det_vec(rows * cols, 0, scale)
}

pub fn write_st<S: AsRef<str>>(path: &Path, entries: &[(S, &'static str, Vec<usize>, Vec<u8>)]) {
    let map: BTreeMap<_, _> = entries
        .iter()
        .map(|(n, dt, sh, d)| {
            (
                n.as_ref().to_owned(),
                SafetensorsOutputTensor {
                    dtype: dt,
                    shape: sh.clone(),
                    data: d.as_slice(),
                },
            )
        })
        .collect();
    write_safetensors(path, &map, None).expect("write_safetensors");
}

pub fn added_tok(id: i64, content: &str, special: bool) -> Value {
    json!({"id": id, "content": content, "special": special})
}

pub fn added_toks(specs: &[(i64, &str, bool)]) -> Value {
    Value::Array(
        specs
            .iter()
            .map(|&(id, c, sp)| added_tok(id, c, sp))
            .collect(),
    )
}

pub fn byte_level() -> Value {
    json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false})
}

pub fn synthetic_tokenizer() -> Value {
    synthetic_with_tokens(&[
        (300, "<|endoftext|>", true),
        (301, "<|im_start|>", true),
        (302, "<|im_end|>", true),
        (303, "<think>", false),
        (304, "</think>", false),
    ])
}

pub fn synthetic_with_tokens(tokens: &[(i64, &str, bool)]) -> Value {
    let mut vocab = build_byte_level_vocab();
    let g = byte_level_char(0x20).to_string();
    let merges: &[[&str; 2]] = &[
        ["h", "e"],
        ["l", "l"],
        ["he", "ll"],
        ["hell", "o"],
        [&g, "w"],
        [&format!("{g}w"), "o"],
        [&format!("{g}wo"), "r"],
        [&format!("{g}wor"), "l"],
        [&format!("{g}worl"), "d"],
        [&g, &g],
    ];
    // Each merge adds one token after the 256 byte symbols, in merge order.
    vocab.extend(
        merges
            .iter()
            .enumerate()
            .map(|(rank, [left, right])| (format!("{left}{right}"), json!(256 + rank))),
    );
    json!({
        "pre_tokenizer": byte_level(),
        "decoder": {"type":"ByteLevel"},
        "model": {"type": "BPE", "vocab": vocab, "merges": merges},
        "added_tokens": added_toks(tokens)
    })
}

#[cfg(feature = "tokenizer")]
pub fn checkpoint(tok_json: &Value, siblings: &[(&str, &str)]) -> ModelTokenizer {
    let dir = tempfile::tempdir().unwrap();
    let tok_path = dir.path().join("tokenizer.json");
    std::fs::write(&tok_path, serde_json::to_string(tok_json).unwrap()).unwrap();
    siblings
        .iter()
        .try_for_each(|(name, content)| std::fs::write(dir.path().join(name), content))
        .unwrap();
    ModelTokenizer::from_file(&tok_path).unwrap()
}

#[cfg(feature = "tokenizer")]
pub fn jinja_model(template: &str) -> ModelTokenizer {
    checkpoint(&synthetic_tokenizer(), &[("chat_template.jinja", template)])
}

pub fn user_request(text: &str) -> Value {
    json!({"messages":[{"role":"user","content":text}]})
}

#[cfg(feature = "tokenizer")]
pub fn encode_chat(
    model: &ModelTokenizer,
    mut body: Value,
    thinking: bool,
) -> xedeek_hf::tokenizer::EncodedPrompt {
    let messages = model
        .prepare_chat(&mut body, &mut Vec::new(), false)
        .unwrap();
    model.encode_chat(&messages, thinking, None).unwrap()
}

#[cfg(feature = "tokenizer")]
pub fn render(model: &ModelTokenizer, body: Value, thinking: bool) -> String {
    let prompt = encode_chat(model, body, thinking);
    model.bpe().decode(&prompt.token_ids, false).unwrap()
}

#[cfg(feature = "tokenizer")]
pub fn run_chat_stream(
    mut parser: ChatStreamParser,
    chunks: &[&str],
) -> (ChatStreamOutput, Vec<ParsedToolCall>) {
    let mut parts: Vec<_> = chunks.iter().map(|chunk| parser.push(chunk)).collect();
    let tail = parser.flush();
    let flush_calls = tail.tool_calls.clone();
    parts.push(tail);
    let output = ChatStreamOutput {
        reasoning: parts.iter().map(|p| p.reasoning.as_str()).collect(),
        content: parts.iter().map(|p| p.content.as_str()).collect(),
        raw_content: parts.iter().map(|p| p.raw_content.as_str()).collect(),
        tool_calls: parts.into_iter().flat_map(|p| p.tool_calls).collect(),
    };
    (output, flush_calls)
}

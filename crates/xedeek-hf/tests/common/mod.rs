//! Shared test fixtures for `xedeek-hf` integration tests.
#![allow(
    dead_code,
    reason = "Shared test helpers used by subsets of integration test binaries"
)]

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{json, Map, Value};
#[cfg(feature = "tokenizer")]
use xedeek_hf::tokenizer::BpeTokenizer;
use xedeek_hf::{write_safetensors, SafetensorsOutputTensor};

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

pub fn byte_level_char(b: u8) -> String {
    let cp = match b {
        33..=126 | 161..=172 | 174..=255 => u32::from(b),
        _ => {
            let extra = (0..b)
                .filter(|v| !matches!(v, 33..=126 | 161..=172 | 174..=255))
                .count() as u32;
            256 + extra
        }
    };
    char::from_u32(cp).unwrap().to_string()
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

pub fn make_synthetic_tokenizer_json() -> Value {
    let mut vocab = Map::new();
    for b in 0..=255u8 {
        vocab.insert(byte_level_char(b), json!(b));
    }
    let g = byte_level_char(0x20);
    for (k, id) in [
        ("he".to_owned(), 256),
        ("ll".to_owned(), 257),
        ("hell".to_owned(), 258),
        ("hello".to_owned(), 259),
        (format!("{g}w"), 260),
        (format!("{g}wo"), 261),
        (format!("{g}wor"), 262),
        (format!("{g}worl"), 263),
        (format!("{g}world"), 264),
        (format!("{g}{g}"), 265),
    ] {
        vocab.insert(k, json!(id));
    }
    let merges = json!([
        ["h", "e"],
        ["l", "l"],
        ["he", "ll"],
        ["hell", "o"],
        [g, "w"],
        [format!("{g}w"), "o"],
        [format!("{g}wo"), "r"],
        [format!("{g}wor"), "l"],
        [format!("{g}worl"), "d"],
        [g, g]
    ]);
    let added = added_toks(&[
        (300, "<|endoftext|>", true),
        (301, "<|im_start|>", true),
        (302, "<|im_end|>", true),
        (303, "<think>", false),
        (304, "</think>", false),
    ]);
    json!({"model": {"type": "BPE", "vocab": vocab, "merges": merges}, "added_tokens": added})
}

#[cfg(feature = "tokenizer")]
pub fn tok_with_sibling(tok_json: &Value, sibling: Option<(&str, &str)>) -> BpeTokenizer {
    let dir = tempfile::tempdir().unwrap();
    let tok_path = dir.path().join("tokenizer.json");
    std::fs::write(&tok_path, serde_json::to_string(tok_json).unwrap()).unwrap();
    if let Some((name, content)) = sibling {
        std::fs::write(dir.path().join(name), content).unwrap();
    }
    BpeTokenizer::from_file(&tok_path).unwrap()
}

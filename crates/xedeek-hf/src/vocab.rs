//! GPT-2 / Qwen byte-level BPE decoding and bilingual draft vocabulary pruning.
//!
//! Builds deterministic pruned draft vocabulary maps (`Prefix` and `Bilingual` CJK-balanced).

use std::collections::{BTreeSet, HashMap};

use serde_json::Value;
use xedeek_core::quant::w4a16::W4A16G128Spec;

use crate::HfError;

/// Strategy for selecting non-pinned tokens in [`build_pruned_vocab_map`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VocabPruneStrategy {
    /// Fill remaining slots strictly from lowest token IDs (`0..vocab_size`).
    Prefix,
    /// Allocate `(1 - cjk_ratio)` of remaining slots to lowest IDs and `cjk_ratio` to CJK tokens.
    Bilingual,
}

/// Summary statistics returned by [`build_pruned_vocab_map`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VocabPruneStats {
    /// Number of pinned (added/byte/explicit) token IDs included.
    pub pinned: usize,
    /// Number of general prefix token IDs included.
    pub general: usize,
    /// Number of CJK-priority token IDs included.
    pub cjk: usize,
}

/// Builds the GPT-2 / Qwen byte-level BPE Unicode character -> raw byte lookup table.
#[must_use]
pub fn build_bpe_char_to_byte() -> HashMap<char, u8> {
    let mut bs: Vec<u32> = Vec::with_capacity(256);
    bs.extend(u32::from(b'!')..=u32::from(b'~'));
    bs.extend(0xA1u32..=0xACu32);
    bs.extend(0xAEu32..=0xFFu32);
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut map = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs) {
        if let Some(ch) = char::from_u32(c) {
            map.insert(ch, b as u8);
        }
    }
    map
}

/// Decodes a byte-level BPE token string to UTF-8 text (`errors="ignore"` semantics).
#[must_use]
pub fn decode_bpe_token<S: std::hash::BuildHasher>(
    token_str: &str,
    char_to_byte: &HashMap<char, u8, S>,
) -> String {
    let mut bytes = Vec::with_capacity(token_str.len());
    for ch in token_str.chars() {
        if let Some(&b) = char_to_byte.get(&ch) {
            bytes.push(b);
        } else {
            return token_str.to_owned();
        }
    }
    utf8_decode_ignore(&bytes)
}

fn utf8_decode_ignore(mut input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len());
    while !input.is_empty() {
        match std::str::from_utf8(input) {
            Ok(valid) => {
                out.push_str(valid);
                break;
            }
            Err(err) => {
                let valid_len = err.valid_up_to();
                if valid_len > 0 {
                    if let Ok(prefix) = std::str::from_utf8(&input[..valid_len]) {
                        out.push_str(prefix);
                    }
                }
                let skip = err.error_len().unwrap_or(input.len() - valid_len);
                input = &input[valid_len + skip..];
            }
        }
    }
    out
}

/// Returns `true` if `text` contains any CJK ideograph or full-width punctuation.
#[must_use]
pub fn is_cjk_text(text: &str) -> bool {
    text.chars().any(|ch| {
        let code = ch as u32;
        (0x3000..=0x303F).contains(&code)
            || (0x3400..=0x4DBF).contains(&code)
            || (0x4E00..=0x9FFF).contains(&code)
            || (0xF900..=0xFAFF).contains(&code)
            || (0xFF00..=0xFFEF).contains(&code)
            || (0x20000..=0x2A6DF).contains(&code)
    })
}

/// Builds a strictly increasing `Vec<u32>` draft -> target token ID map of length `pruned_vocab_size`.
///
/// Returns the sorted 16-aligned token ID map and selection statistics.
///
/// # Errors
///
/// Returns [`HfError::InvalidInput`] if dimensions, strategy parameters, or pinned counts are invalid.
pub fn build_pruned_vocab_map(
    tokenizer_json: &Value,
    pruned_vocab_size: usize,
    vocab_size: usize,
    strategy: Option<VocabPruneStrategy>,
    cjk_ratio: f64,
    pin_byte_tokens: bool,
    extra_pinned: &[u32],
) -> Result<(Vec<u32>, VocabPruneStats), HfError> {
    if pruned_vocab_size == 0 || pruned_vocab_size > vocab_size {
        return Err(HfError::InvalidInput(format!(
            "pruned_vocab_size={pruned_vocab_size} must be in (0, vocab_size={vocab_size}]"
        )));
    }
    if !pruned_vocab_size.is_multiple_of(W4A16G128Spec::TILE_N) {
        return Err(HfError::InvalidInput(format!(
            "pruned_vocab_size={pruned_vocab_size} must be divisible by TILE_N={}",
            W4A16G128Spec::TILE_N
        )));
    }
    if !cjk_ratio.is_finite() || !(0.0..=1.0).contains(&cjk_ratio) {
        return Err(HfError::InvalidInput(format!(
            "cjk_ratio={cjk_ratio} must be in [0.0, 1.0]"
        )));
    }

    let resolved = strategy.unwrap_or(if pruned_vocab_size >= 32_768 {
        VocabPruneStrategy::Bilingual
    } else {
        VocabPruneStrategy::Prefix
    });

    let mut pinned = BTreeSet::new();
    if pin_byte_tokens {
        for tid in 0..vocab_size.min(256) {
            pinned.insert(tid as u32);
        }
    }
    if let Some(added) = tokenizer_json.get("added_tokens").and_then(Value::as_array) {
        for entry in added {
            if let Some(tid) = entry.get("id").and_then(Value::as_u64) {
                if (tid as usize) < vocab_size {
                    pinned.insert(tid as u32);
                }
            }
        }
    }
    for &tid in extra_pinned {
        if (tid as usize) < vocab_size {
            pinned.insert(tid);
        }
    }

    if pruned_vocab_size == vocab_size {
        let map = (0..vocab_size as u32).collect();
        return Ok((
            map,
            VocabPruneStats {
                pinned: vocab_size,
                general: 0,
                cjk: 0,
            },
        ));
    }
    if pinned.len() > pruned_vocab_size {
        return Err(HfError::InvalidInput(format!(
            "too many pinned/added tokens ({}) for pruned_vocab_size={pruned_vocab_size}",
            pinned.len()
        )));
    }

    let mut selected = pinned.clone();
    let remaining = pruned_vocab_size - selected.len();

    let fill_prefix =
        |selected: &mut BTreeSet<u32>, count: usize, start_tid: usize| -> Result<usize, HfError> {
            let mut tid = start_tid;
            let mut filled = 0usize;
            while filled < count {
                if tid >= vocab_size {
                    return Err(HfError::InvalidInput(format!(
                    "exhausted vocab_size={vocab_size} while filling {pruned_vocab_size} tokens"
                )));
                }
                if selected.insert(tid as u32) {
                    filled += 1;
                }
                tid += 1;
            }
            Ok(tid)
        };

    let mut cjk_added = 0usize;
    match resolved {
        VocabPruneStrategy::Prefix => {
            fill_prefix(&mut selected, remaining, 0)?;
        }
        VocabPruneStrategy::Bilingual => {
            let cjk_quota = ((remaining as f64) * cjk_ratio).round_ties_even() as usize;
            let general_quota = remaining.saturating_sub(cjk_quota);
            let next_tid = fill_prefix(&mut selected, general_quota, 0)?;

            if cjk_quota > 0 {
                if let Some(vocab_obj) = tokenizer_json
                    .get("model")
                    .and_then(|m| m.get("vocab"))
                    .and_then(Value::as_object)
                {
                    let char_to_byte = build_bpe_char_to_byte();
                    let mut id_to_tok: Vec<(u32, &str)> = vocab_obj
                        .iter()
                        .filter_map(|(tok, tid_val)| {
                            let tid = tid_val.as_u64()?;
                            if (tid as usize) < vocab_size {
                                Some((tid as u32, tok.as_str()))
                            } else {
                                None
                            }
                        })
                        .collect();
                    id_to_tok.sort_unstable_by_key(|&(tid, _)| tid);
                    for (tid, tok) in id_to_tok {
                        if cjk_added >= cjk_quota {
                            break;
                        }
                        if selected.contains(&tid) {
                            continue;
                        }
                        if is_cjk_text(&decode_bpe_token(tok, &char_to_byte)) {
                            selected.insert(tid);
                            cjk_added += 1;
                        }
                    }
                }
            }

            let shortfall = pruned_vocab_size.saturating_sub(selected.len());
            if shortfall > 0 {
                fill_prefix(&mut selected, shortfall, next_tid)?;
            }
        }
    }

    let vocab_map: Vec<u32> = selected.into_iter().collect();
    let stats = VocabPruneStats {
        pinned: pinned.len(),
        general: pruned_vocab_size - pinned.len() - cjk_added,
        cjk: cjk_added,
    };
    Ok((vocab_map, stats))
}

fn is_common_bmp_cjk(text: &str) -> bool {
    text.chars().any(|ch| {
        let code = ch as u32;
        (0x3000..=0x303F).contains(&code)
            || (0x4E00..=0x9FFF).contains(&code)
            || (0xFF00..=0xFFEF).contains(&code)
    })
}

/// Builds a strictly increasing `Vec<u32>` draft -> target token ID map of length `pruned_vocab_size`,
/// automatically handling split-block BPE tokenizers (such as Inkling-2-Mini's `o200k`-style layout
/// where leading-space `Ġ...` words live in a high-ID frequency block rather than starting at ID 0).
///
/// Falls back to [`build_pruned_vocab_map`] (`Bilingual`, `cjk_ratio = 0.25`) when no high-ID
/// leading-space block is present.
///
/// # Errors
///
/// Returns [`HfError::InvalidInput`] if dimensions or pinned counts are invalid.
pub fn build_split_bpe_pruned_vocab_map(
    tokenizer_json: &Value,
    pruned_vocab_size: usize,
    vocab_size: usize,
) -> Result<(Vec<u32>, VocabPruneStats), HfError> {
    if pruned_vocab_size == 0
        || pruned_vocab_size > vocab_size
        || !pruned_vocab_size.is_multiple_of(W4A16G128Spec::TILE_N)
    {
        return build_pruned_vocab_map(
            tokenizer_json,
            pruned_vocab_size,
            vocab_size,
            Some(VocabPruneStrategy::Bilingual),
            0.25,
            true,
            &[],
        );
    }

    let Some(vocab_obj) = tokenizer_json
        .get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(Value::as_object)
    else {
        return build_pruned_vocab_map(
            tokenizer_json,
            pruned_vocab_size,
            vocab_size,
            Some(VocabPruneStrategy::Bilingual),
            0.25,
            true,
            &[],
        );
    };

    let mut id_to_tok: Vec<(u32, &str)> = vocab_obj
        .iter()
        .filter_map(|(tok, tid_val)| {
            let tid = tid_val.as_u64()?;
            ((tid as usize) < vocab_size).then_some((tid as u32, tok.as_str()))
        })
        .collect();
    id_to_tok.sort_unstable_by_key(|&(tid, _)| tid);

    let hi_space: Vec<u32> = id_to_tok
        .iter()
        .filter(|&&(tid, tok)| tid >= 10_000 && tok.starts_with('Ġ'))
        .map(|&(tid, _)| tid)
        .collect();
    if hi_space.len() < 4_096 {
        return build_pruned_vocab_map(
            tokenizer_json,
            pruned_vocab_size,
            vocab_size,
            Some(VocabPruneStrategy::Bilingual),
            0.25,
            true,
            &[],
        );
    }

    let mut pinned = BTreeSet::new();
    for tid in 0..vocab_size.min(256) {
        pinned.insert(tid as u32);
    }
    if let Some(added) = tokenizer_json.get("added_tokens").and_then(Value::as_array) {
        for entry in added {
            if let Some(tid) = entry.get("id").and_then(Value::as_u64) {
                if (tid as usize) < vocab_size {
                    pinned.insert(tid as u32);
                }
            }
        }
    }
    if pinned.len() > pruned_vocab_size {
        return Err(HfError::InvalidInput(format!(
            "too many pinned/added tokens ({}) for pruned_vocab_size={pruned_vocab_size}",
            pinned.len()
        )));
    }

    let mut selected = pinned.clone();
    let remaining = pruned_vocab_size - selected.len();
    let space_quota = (remaining * 55) / 100;
    let cjk_quota = (remaining * 25) / 100;
    let subword_quota = remaining.saturating_sub(space_quota + cjk_quota);

    let mut space_added = 0usize;
    for &tid in &hi_space {
        if space_added >= space_quota {
            break;
        }
        if selected.insert(tid) {
            space_added += 1;
        }
    }

    let char_to_byte = build_bpe_char_to_byte();
    let mut subword_added = 0usize;
    for &(tid, tok) in &id_to_tok {
        if subword_added >= subword_quota {
            break;
        }
        if selected.contains(&tid) || tok.starts_with('Ġ') {
            continue;
        }
        let decoded = decode_bpe_token(tok, &char_to_byte);
        if decoded.is_ascii() && selected.insert(tid) {
            subword_added += 1;
        }
    }

    let mut cjk_added = 0usize;
    for &(tid, tok) in &id_to_tok {
        if cjk_added >= cjk_quota {
            break;
        }
        if selected.contains(&tid) {
            continue;
        }
        let decoded = decode_bpe_token(tok, &char_to_byte);
        if is_common_bmp_cjk(&decoded) && selected.insert(tid) {
            cjk_added += 1;
        }
    }

    if selected.len() < pruned_vocab_size {
        for &tid in &hi_space {
            if selected.len() >= pruned_vocab_size {
                break;
            }
            selected.insert(tid);
        }
    }
    for tid in 0..vocab_size {
        if selected.len() >= pruned_vocab_size {
            break;
        }
        selected.insert(tid as u32);
    }

    let vocab_map: Vec<u32> = selected.into_iter().collect();
    let stats = VocabPruneStats {
        pinned: pinned.len(),
        general: pruned_vocab_size - pinned.len() - cjk_added,
        cjk: cjk_added,
    };
    Ok((vocab_map, stats))
}

/// Reads `tokenizer_path` (`tokenizer.json`) and builds a pruned draft -> target vocabulary map
/// via [`build_split_bpe_pruned_vocab_map`].
///
/// # Errors
///
/// Returns [`HfError`] on I/O, JSON parse, or invalid pruning parameters.
pub fn load_split_bpe_pruned_vocab_map(
    tokenizer_path: impl AsRef<std::path::Path>,
    pruned_vocab_size: usize,
    vocab_size: usize,
) -> Result<(Vec<u32>, VocabPruneStats), HfError> {
    let bytes = std::fs::read(tokenizer_path.as_ref())?;
    let tok_json: Value = serde_json::from_slice(&bytes)?;
    build_split_bpe_pruned_vocab_map(&tok_json, pruned_vocab_size, vocab_size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn split_bpe_pruner_captures_high_id_space_block_and_pinned_tokens() {
        let mut vocab = serde_json::Map::new();
        for i in 0..256u32 {
            vocab.insert(format!("b{i}"), json!(i));
        }
        for i in 256..1024u32 {
            vocab.insert(format!("sub{i}"), json!(i));
        }
        for i in 12_000..17_000u32 {
            vocab.insert(format!("Ġword{i}"), json!(i));
        }
        let tok_json = json!({
            "added_tokens": [{"id": 19_000}],
            "model": { "vocab": vocab }
        });
        let (map, stats) =
            build_split_bpe_pruned_vocab_map(&tok_json, 2_048, 20_000).expect("prune");
        assert_eq!(map.len(), 2_048);
        assert!(map.windows(2).all(|w| w[0] < w[1]));
        assert!(map.binary_search(&19_000).is_ok());
        assert!(map.binary_search(&12_000).is_ok());
        assert!(map.binary_search(&12_500).is_ok());
        assert!(stats.pinned >= 257);
    }
}

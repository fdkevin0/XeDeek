//! GPT-2 / Qwen byte-level BPE decoding and bilingual draft vocabulary pruning.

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
    let mut bs: Vec<u32> = (u32::from(b'!')..=u32::from(b'~'))
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    bs.into_iter()
        .zip(cs)
        .filter_map(|(b, c)| char::from_u32(c).map(|ch| (ch, b as u8)))
        .collect()
}

/// Decodes a byte-level BPE token string to UTF-8 text (`errors="ignore"` semantics).
#[must_use]
pub fn decode_bpe_token<S: std::hash::BuildHasher>(
    token_str: &str,
    char_to_byte: &HashMap<char, u8, S>,
) -> String {
    let mut bytes = Vec::with_capacity(token_str.len());
    for ch in token_str.chars() {
        let Some(&b) = char_to_byte.get(&ch) else {
            return token_str.to_owned();
        };
        bytes.push(b);
    }
    let mut input: &[u8] = &bytes;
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
        matches!(
            ch as u32,
            0x3000..=0x303F
                | 0x3400..=0x4DBF
                | 0x4E00..=0x9FFF
                | 0xF900..=0xFAFF
                | 0xFF00..=0xFFEF
                | 0x20000..=0x2A6DF
        )
    })
}

fn is_common_bmp_cjk(text: &str) -> bool {
    text.chars()
        .any(|ch| matches!(ch as u32, 0x3000..=0x303F | 0x4E00..=0x9FFF | 0xFF00..=0xFFEF))
}

fn collect_pinned_tokens(
    tokenizer_json: &Value,
    vocab_size: usize,
    pin_byte_tokens: bool,
    extra_pinned: &[u32],
) -> BTreeSet<u32> {
    let mut pinned = BTreeSet::new();
    if pin_byte_tokens {
        pinned.extend(0..vocab_size.min(256) as u32);
    }
    if let Some(added) = tokenizer_json.get("added_tokens").and_then(Value::as_array) {
        for entry in added {
            if let Some(tid) = entry
                .get("id")
                .and_then(Value::as_u64)
                .filter(|&id| (id as usize) < vocab_size)
            {
                pinned.insert(tid as u32);
            }
        }
    }
    pinned.extend(
        extra_pinned
            .iter()
            .copied()
            .filter(|&tid| (tid as usize) < vocab_size),
    );
    pinned
}

fn sorted_vocab_entries(tokenizer_json: &Value, vocab_size: usize) -> Option<Vec<(u32, &str)>> {
    let vocab_obj = tokenizer_json
        .get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(Value::as_object)?;
    let mut entries: Vec<(u32, &str)> = vocab_obj
        .iter()
        .filter_map(|(tok, val)| {
            let tid = val.as_u64()?;
            ((tid as usize) < vocab_size).then_some((tid as u32, tok.as_str()))
        })
        .collect();
    entries.sort_unstable_by_key(|&(tid, _)| tid);
    Some(entries)
}

fn select_matching(
    selected: &mut BTreeSet<u32>,
    entries: &[(u32, &str)],
    quota: usize,
    mut pred: impl FnMut(&str) -> bool,
) -> usize {
    let mut added = 0usize;
    for &(tid, tok) in entries {
        if added >= quota {
            break;
        }
        if !selected.contains(&tid) && pred(tok) && selected.insert(tid) {
            added += 1;
        }
    }
    added
}

/// Builds a strictly increasing `Vec<u32>` draft -> target token ID map of length `pruned_vocab_size`.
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
    if pruned_vocab_size == vocab_size {
        return Ok((
            (0..vocab_size as u32).collect(),
            VocabPruneStats {
                pinned: vocab_size,
                general: 0,
                cjk: 0,
            },
        ));
    }

    let resolved = strategy.unwrap_or(if pruned_vocab_size >= 32_768 {
        VocabPruneStrategy::Bilingual
    } else {
        VocabPruneStrategy::Prefix
    });
    let pinned = collect_pinned_tokens(tokenizer_json, vocab_size, pin_byte_tokens, extra_pinned);
    if pinned.len() > pruned_vocab_size {
        return Err(HfError::InvalidInput(format!(
            "too many pinned/added tokens ({}) for pruned_vocab_size={pruned_vocab_size}",
            pinned.len()
        )));
    }
    let mut selected = pinned.clone();
    let remaining = pruned_vocab_size - selected.len();
    let fill_prefix =
        |selected: &mut BTreeSet<u32>, count: usize, mut tid: usize| -> Result<usize, HfError> {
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
            let next_tid = fill_prefix(&mut selected, remaining.saturating_sub(cjk_quota), 0)?;
            if cjk_quota > 0 {
                if let Some(id_to_tok) = sorted_vocab_entries(tokenizer_json, vocab_size) {
                    let c2b = build_bpe_char_to_byte();
                    cjk_added = select_matching(&mut selected, &id_to_tok, cjk_quota, |tok| {
                        is_cjk_text(&decode_bpe_token(tok, &c2b))
                    });
                }
            }
            let shortfall = pruned_vocab_size.saturating_sub(selected.len());
            if shortfall > 0 {
                fill_prefix(&mut selected, shortfall, next_tid)?;
            }
        }
    }

    Ok((
        selected.into_iter().collect(),
        VocabPruneStats {
            pinned: pinned.len(),
            general: pruned_vocab_size - pinned.len() - cjk_added,
            cjk: cjk_added,
        },
    ))
}

/// Builds a strictly increasing `Vec<u32>` draft -> target token ID map, automatically handling
/// split-block BPE tokenizers where leading-space `Ġ...` words live in a high-ID block.
pub fn build_split_bpe_pruned_vocab_map(
    tokenizer_json: &Value,
    pruned_vocab_size: usize,
    vocab_size: usize,
) -> Result<(Vec<u32>, VocabPruneStats), HfError> {
    let fallback = || {
        build_pruned_vocab_map(
            tokenizer_json,
            pruned_vocab_size,
            vocab_size,
            Some(VocabPruneStrategy::Bilingual),
            0.25,
            true,
            &[],
        )
    };
    if pruned_vocab_size == 0
        || pruned_vocab_size > vocab_size
        || !pruned_vocab_size.is_multiple_of(W4A16G128Spec::TILE_N)
    {
        return fallback();
    }
    let Some(id_to_tok) = sorted_vocab_entries(tokenizer_json, vocab_size) else {
        return fallback();
    };
    let hi_space: Vec<u32> = id_to_tok
        .iter()
        .filter(|&&(tid, tok)| tid >= 10_000 && tok.starts_with('Ġ'))
        .map(|&(tid, _)| tid)
        .collect();
    if hi_space.len() < 4_096 {
        return fallback();
    }

    let pinned = collect_pinned_tokens(tokenizer_json, vocab_size, true, &[]);
    if pinned.len() > pruned_vocab_size {
        return Err(HfError::InvalidInput(format!(
            "too many pinned/added tokens ({}) for pruned_vocab_size={pruned_vocab_size}",
            pinned.len()
        )));
    }
    let mut selected = pinned.clone();
    let remaining = pruned_vocab_size - selected.len();
    let (space_quota, cjk_quota) = ((remaining * 55) / 100, (remaining * 25) / 100);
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
    let c2b = build_bpe_char_to_byte();
    select_matching(&mut selected, &id_to_tok, subword_quota, |tok| {
        !tok.starts_with('Ġ') && decode_bpe_token(tok, &c2b).is_ascii()
    });
    let cjk_added = select_matching(&mut selected, &id_to_tok, cjk_quota, |tok| {
        is_common_bmp_cjk(&decode_bpe_token(tok, &c2b))
    });
    for &tid in &hi_space {
        if selected.len() >= pruned_vocab_size {
            break;
        }
        selected.insert(tid);
    }
    for tid in 0..vocab_size {
        if selected.len() >= pruned_vocab_size {
            break;
        }
        selected.insert(tid as u32);
    }
    Ok((
        selected.into_iter().collect(),
        VocabPruneStats {
            pinned: pinned.len(),
            general: pruned_vocab_size - pinned.len() - cjk_added,
            cjk: cjk_added,
        },
    ))
}

/// Reads `tokenizer_path` (`tokenizer.json`) and builds a pruned draft -> target vocabulary map.
pub fn load_split_bpe_pruned_vocab_map(
    tokenizer_path: impl AsRef<std::path::Path>,
    pruned_vocab_size: usize,
    vocab_size: usize,
) -> Result<(Vec<u32>, VocabPruneStats), HfError> {
    let tok_json: Value = serde_json::from_slice(&std::fs::read(tokenizer_path.as_ref())?)?;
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

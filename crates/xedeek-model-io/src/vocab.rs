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

/// Maps a raw byte (`0..=255`) to its GPT-2 / Qwen byte-level BPE Unicode character.
#[must_use]
pub const fn byte_level_char(b: u8) -> char {
    let cp = match b {
        0..=32 => 256 + (b as u32),
        33..=126 | 161..=172 | 174..=255 => b as u32,
        127..=160 => 289 + ((b - 127) as u32),
        173 => 323,
    };
    match char::from_u32(cp) {
        Some(ch) => ch,
        None => '\u{FFFD}',
    }
}

/// Builds the GPT-2 / Qwen byte-level BPE Unicode character -> raw byte lookup table.
#[must_use]
pub fn build_bpe_char_to_byte() -> HashMap<char, u8> {
    (0u8..=255).map(|b| (byte_level_char(b), b)).collect()
}

/// Decodes a byte-level BPE token string to UTF-8 text (`errors="ignore"` semantics).
#[must_use]
pub fn decode_bpe_token<S: std::hash::BuildHasher>(
    token_str: &str,
    char_to_byte: &HashMap<char, u8, S>,
) -> String {
    let Some(bytes) = token_str
        .chars()
        .map(|ch| char_to_byte.get(&ch).copied())
        .collect::<Option<Vec<u8>>>()
    else {
        return token_str.to_owned();
    };
    let mut out = String::with_capacity(bytes.len());
    for chunk in bytes.utf8_chunks() {
        out.push_str(chunk.valid());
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

#[derive(Clone, Copy)]
enum PrunePlan {
    Prefix,
    Bilingual { cjk_ratio: f64 },
    SplitBpe,
}

/// Builds a deterministic pruned vocabulary map directly from GGUF `tokenizer.ggml.tokens`.
pub fn build_pruned_vocab_map_from_gguf_tokens(
    tokens: &[String],
    pruned_vocab_size: usize,
    vocab_size: usize,
    cjk_ratio: f64,
    extra_pinned: &[u32],
) -> Result<Vec<u32>, HfError> {
    if pruned_vocab_size == 0
        || pruned_vocab_size > vocab_size
        || !pruned_vocab_size.is_multiple_of(W4A16G128Spec::TILE_N)
    {
        return Err(HfError::InvalidInput(format!(
            "invalid GGUF pruned_vocab_size={pruned_vocab_size} for vocab_size={vocab_size}"
        )));
    }
    if pruned_vocab_size == vocab_size {
        return Ok((0..vocab_size as u32).collect());
    }
    let mut selected: BTreeSet<u32> = (0..vocab_size.min(256) as u32).collect();
    selected.extend(
        extra_pinned
            .iter()
            .copied()
            .filter(|&tid| (tid as usize) < vocab_size),
    );
    let remaining = pruned_vocab_size.saturating_sub(selected.len());
    let cjk_quota = ((remaining as f64) * cjk_ratio).round_ties_even() as usize;
    let next_tid = fill_prefix_ids(
        &mut selected,
        remaining.saturating_sub(cjk_quota),
        0,
        vocab_size,
        pruned_vocab_size,
    )?;
    if cjk_quota > 0 {
        let entries: Vec<(u32, &str)> = tokens
            .iter()
            .take(vocab_size)
            .enumerate()
            .map(|(i, s)| (i as u32, s.as_str()))
            .collect();
        let c2b = build_bpe_char_to_byte();
        let _ = select_matching(&mut selected, &entries, cjk_quota, |tok| {
            is_cjk_text(&decode_bpe_token(tok, &c2b))
        });
    }
    let shortfall = pruned_vocab_size.saturating_sub(selected.len());
    if shortfall > 0 {
        fill_prefix_ids(
            &mut selected,
            shortfall,
            next_tid,
            vocab_size,
            pruned_vocab_size,
        )?;
    }
    Ok(selected.into_iter().collect())
}

fn fill_prefix_ids(
    selected: &mut BTreeSet<u32>,
    count: usize,
    mut tid: usize,
    vocab_size: usize,
    pruned_vocab_size: usize,
) -> Result<usize, HfError> {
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
}

fn fill_bilingual_vocab(
    selected: &mut BTreeSet<u32>,
    tokenizer_json: &Value,
    vocab_size: usize,
    pruned_vocab_size: usize,
    remaining: usize,
    cjk_ratio: f64,
) -> Result<usize, HfError> {
    let cjk_quota = ((remaining as f64) * cjk_ratio).round_ties_even() as usize;
    let next_tid = fill_prefix_ids(
        selected,
        remaining.saturating_sub(cjk_quota),
        0,
        vocab_size,
        pruned_vocab_size,
    )?;
    let mut cjk_added = 0;
    if cjk_quota > 0 {
        if let Some(id_to_tok) = sorted_vocab_entries(tokenizer_json, vocab_size) {
            let c2b = build_bpe_char_to_byte();
            cjk_added = select_matching(selected, &id_to_tok, cjk_quota, |tok| {
                is_cjk_text(&decode_bpe_token(tok, &c2b))
            });
        }
    }
    let shortfall = pruned_vocab_size.saturating_sub(selected.len());
    if shortfall > 0 {
        fill_prefix_ids(selected, shortfall, next_tid, vocab_size, pruned_vocab_size)?;
    }
    Ok(cjk_added)
}

fn fill_split_bpe_vocab(
    selected: &mut BTreeSet<u32>,
    tokenizer_json: &Value,
    vocab_size: usize,
    pruned_vocab_size: usize,
    remaining: usize,
) -> Result<Option<usize>, HfError> {
    let id_to_tok = sorted_vocab_entries(tokenizer_json, vocab_size);
    let hi_space: Vec<u32> = id_to_tok
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .filter(|&&(tid, tok)| tid >= 10_000 && tok.starts_with('Ġ'))
        .map(|&(tid, _)| tid)
        .collect();
    if hi_space.len() < 4_096 {
        return Ok(None);
    }
    let entries = id_to_tok.as_deref().unwrap_or(&[]);
    let (space_quota, cjk_quota) = ((remaining * 55) / 100, (remaining * 25) / 100);
    let subword_quota = remaining.saturating_sub(space_quota + cjk_quota);
    let add_space = |sel: &mut BTreeSet<u32>, limit: usize| {
        let mut added = 0;
        for &tid in &hi_space {
            if added >= limit {
                break;
            }
            added += usize::from(sel.insert(tid));
        }
    };
    add_space(selected, space_quota);
    let c2b = build_bpe_char_to_byte();
    select_matching(selected, entries, subword_quota, |tok| {
        !tok.starts_with('Ġ') && decode_bpe_token(tok, &c2b).is_ascii()
    });
    let cjk_added = select_matching(selected, entries, cjk_quota, |tok| {
        is_common_bmp_cjk(&decode_bpe_token(tok, &c2b))
    });
    let rem = pruned_vocab_size.saturating_sub(selected.len());
    add_space(selected, rem);
    let shortfall = pruned_vocab_size.saturating_sub(selected.len());
    if shortfall > 0 {
        fill_prefix_ids(selected, shortfall, 0, vocab_size, pruned_vocab_size)?;
    }
    Ok(Some(cjk_added))
}

fn prune_vocab_inner(
    tokenizer_json: &Value,
    pruned_vocab_size: usize,
    vocab_size: usize,
    plan: PrunePlan,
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
    if let PrunePlan::Bilingual { cjk_ratio } = plan {
        if !cjk_ratio.is_finite() || !(0.0..=1.0).contains(&cjk_ratio) {
            return Err(HfError::InvalidInput(format!(
                "cjk_ratio={cjk_ratio} must be in [0.0, 1.0]"
            )));
        }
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

    let pinned = collect_pinned_tokens(tokenizer_json, vocab_size, pin_byte_tokens, extra_pinned);
    if pinned.len() > pruned_vocab_size {
        return Err(HfError::InvalidInput(format!(
            "too many pinned/added tokens ({}) for pruned_vocab_size={pruned_vocab_size}",
            pinned.len()
        )));
    }
    let mut selected = pinned.clone();
    let remaining = pruned_vocab_size - selected.len();

    let cjk_added = match plan {
        PrunePlan::Prefix => {
            fill_prefix_ids(&mut selected, remaining, 0, vocab_size, pruned_vocab_size)?;
            0
        }
        PrunePlan::Bilingual { cjk_ratio } => fill_bilingual_vocab(
            &mut selected,
            tokenizer_json,
            vocab_size,
            pruned_vocab_size,
            remaining,
            cjk_ratio,
        )?,
        PrunePlan::SplitBpe => {
            match fill_split_bpe_vocab(
                &mut selected,
                tokenizer_json,
                vocab_size,
                pruned_vocab_size,
                remaining,
            )? {
                Some(cjk) => cjk,
                None => {
                    return prune_vocab_inner(
                        tokenizer_json,
                        pruned_vocab_size,
                        vocab_size,
                        PrunePlan::Bilingual { cjk_ratio: 0.25 },
                        true,
                        &[],
                    );
                }
            }
        }
    };

    Ok((
        selected.into_iter().collect(),
        VocabPruneStats {
            pinned: pinned.len(),
            general: pruned_vocab_size - pinned.len() - cjk_added,
            cjk: cjk_added,
        },
    ))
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
    let plan = match resolved {
        VocabPruneStrategy::Prefix => PrunePlan::Prefix,
        VocabPruneStrategy::Bilingual => PrunePlan::Bilingual { cjk_ratio },
    };
    prune_vocab_inner(
        tokenizer_json,
        pruned_vocab_size,
        vocab_size,
        plan,
        pin_byte_tokens,
        extra_pinned,
    )
}

/// Builds a strictly increasing `Vec<u32>` draft -> target token ID map, automatically handling
/// split-block BPE tokenizers where leading-space `Ġ...` words live in a high-ID block.
pub fn build_split_bpe_pruned_vocab_map(
    tokenizer_json: &Value,
    pruned_vocab_size: usize,
    vocab_size: usize,
) -> Result<(Vec<u32>, VocabPruneStats), HfError> {
    prune_vocab_inner(
        tokenizer_json,
        pruned_vocab_size,
        vocab_size,
        PrunePlan::SplitBpe,
        true,
        &[],
    )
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

    fn synth_split_bpe_tok_json() -> Value {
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
        json!({
            "added_tokens": [{"id": 19_000}],
            "model": { "vocab": vocab }
        })
    }

    #[test]
    fn split_bpe_pruner_captures_high_id_space_block_and_pinned_tokens() {
        let tok_json = synth_split_bpe_tok_json();
        let (map, stats) =
            build_split_bpe_pruned_vocab_map(&tok_json, 2_048, 20_000).expect("prune");
        assert_eq!(map.len(), 2_048);
        assert!(map.windows(2).all(|w| w[0] < w[1]));
        assert!(map.binary_search(&19_000).is_ok());
        assert!(map.binary_search(&12_000).is_ok());
        assert!(map.binary_search(&12_500).is_ok());
        assert!(stats.pinned >= 257);
    }

    #[test]
    fn byte_level_char_is_bijective_and_matches_gpt2_table() {
        assert_eq!(byte_level_char(0x00), '\u{0100}');
        assert_eq!(byte_level_char(0x20), 'Ġ');
        assert_eq!(byte_level_char(0x21), '!');
        assert_eq!(byte_level_char(0x7E), '~');
        assert_eq!(byte_level_char(0x7F), '\u{0121}');
        assert_eq!(byte_level_char(0xAD), '\u{0143}');
        assert_eq!(byte_level_char(0xFF), 'ÿ');

        let c2b = build_bpe_char_to_byte();
        assert_eq!(c2b.len(), 256);
        assert_eq!(c2b.get(&'\u{0142}'), Some(&0xA0));
        assert_eq!(c2b.get(&'¡'), Some(&0xA1));
    }
}

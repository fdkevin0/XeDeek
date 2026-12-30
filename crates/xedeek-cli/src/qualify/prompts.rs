//! Canonical prompt panel loading, deterministic needle-haystack synthesis,
//! URL normalization, and text quality/reasoning detectors for `xedeek qualify`.

use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use rand::RngExt as _;
use rand::SeedableRng as _;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Default canonical prompt panel embedded at compile time from `bench/prompts.json`.
pub const EMBEDDED_PROMPTS_JSON: &str = include_str!("../../../../bench/prompts.json");

const DEFAULT_FILLER_SENTENCE: &str =
    "The quarterly architecture audit reviewed memory alignment, cache line residency, \
asynchronous command queues, and deterministic page table reclamation across nodes.";
const PASSKEY_ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";

/// Default word n-gram length for degenerate looping detection.
pub const DEFAULT_LOOP_NGRAM_SIZE: usize = 8;
/// Default repetition ratio threshold (`1.0 - unique / total`) for looping detection.
pub const DEFAULT_LOOP_THRESHOLD: f64 = 0.5;
/// Default minimum number of word n-grams before evaluating repetition ratio.
pub const DEFAULT_LOOP_MIN_NGRAMS: usize = 32;

/// Single OpenAI-compatible chat message from a prompt panel.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PanelMessage {
    /// Chat role (`"system"`, `"user"`, `"assistant"`, `"tool"`).
    pub role: String,
    /// Message text content.
    pub content: String,
}

/// Prompt specification entry in `bench/prompts.json`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct PromptSpec {
    /// Unique prompt identifier (e.g. `"en_chat"`, `"reasoning_math"`, `"tool_roundtrip"`).
    pub id: String,
    /// Optional logical category label.
    #[serde(default)]
    pub category: Option<String>,
    /// Sampling temperature for this prompt.
    #[serde(default)]
    pub temperature: Option<f64>,
    /// Maximum completion tokens for this prompt.
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// Expected exact answer for reasoning verification.
    #[serde(default)]
    pub expected_answer: Option<String>,
    /// Expected tool function name for tool-calling round-trip verification.
    #[serde(default)]
    pub tool_name: Option<String>,
    /// Expected argument key in tool call payload.
    #[serde(default)]
    pub tool_arg_key: Option<String>,
    /// Fallback argument value when the model omits `tool_arg_key`.
    #[serde(default)]
    pub tool_arg_value: Option<String>,
    /// Secret passcode returned by the simulated tool and expected verbatim in Turn 2.
    #[serde(default)]
    pub tool_secret_code: Option<String>,
    /// OpenAI `tools` JSON definitions supplied to the server.
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    /// Ordered conversation messages for this prompt.
    pub messages: Vec<PanelMessage>,
}

/// Configuration for synthetic long-context needle-in-a-haystack generation.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct NeedleConfig {
    /// Fix the document header across precision comparisons with independent caches.
    pub run_id: Option<u64>,
    /// Base deterministic seed combined with `target_ctx`.
    #[serde(default = "default_needle_seed")]
    pub seed: u64,
    /// Fractional document depths (`0.0..=1.0`) where passkeys are inserted.
    #[serde(default = "default_needle_depths")]
    pub depths: Vec<f64>,
    /// Passkey code prefix (e.g. `"NK"`).
    #[serde(default = "default_passkey_prefix")]
    pub passkey_prefix: String,
    /// Random alphanumeric suffix length of each passkey.
    #[serde(default = "default_passkey_length")]
    pub passkey_length: usize,
    /// Approximate token budget per filler sentence.
    #[serde(default = "default_approx_tokens_per_sentence")]
    pub approx_tokens_per_sentence: usize,
    /// Pool of filler technical sentences sampled into the haystack body.
    #[serde(default)]
    pub filler_sentences: Vec<String>,
}

const fn default_needle_seed() -> u64 {
    20_260_401
}

fn default_needle_depths() -> Vec<f64> {
    vec![0.15, 0.50, 0.85]
}

fn default_passkey_prefix() -> String {
    "NK".to_owned()
}

const fn default_passkey_length() -> usize {
    8
}

const fn default_approx_tokens_per_sentence() -> usize {
    26
}

impl Default for NeedleConfig {
    fn default() -> Self {
        Self {
            run_id: None,
            seed: default_needle_seed(),
            depths: default_needle_depths(),
            passkey_prefix: default_passkey_prefix(),
            passkey_length: default_passkey_length(),
            approx_tokens_per_sentence: default_approx_tokens_per_sentence(),
            filler_sentences: Vec::new(),
        }
    }
}

/// Parsed qualification prompt panel (`bench/prompts.json`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct PromptPanel {
    /// Prompt panel schema version.
    #[serde(default)]
    pub schema_version: Option<u32>,
    /// Canonical panel identifier.
    #[serde(default)]
    pub panel_id: Option<String>,
    /// Functional gate prompt specs.
    pub prompts: Vec<PromptSpec>,
    /// Needle-in-a-haystack generation settings.
    #[serde(default)]
    pub needle_config: NeedleConfig,
}

impl PromptPanel {
    /// Parses the compile-time embedded `bench/prompts.json` panel.
    pub fn embedded() -> Result<Self> {
        serde_json::from_str(EMBEDDED_PROMPTS_JSON)
            .context("failed to parse embedded bench/prompts.json")
    }

    /// Loads a prompt panel from `path`, or falls back to the embedded canonical panel when `None`.
    pub fn load(path: Option<&Path>) -> Result<Self> {
        match path {
            Some(p) => {
                let raw = fs::read_to_string(p)
                    .with_context(|| format!("failed to read prompt panel {}", p.display()))?;
                serde_json::from_str(&raw)
                    .with_context(|| format!("failed to parse prompt panel JSON {}", p.display()))
            }
            None => Self::embedded(),
        }
    }

    /// Looks up a prompt spec by `id`.
    pub fn prompt_by_id(&self, id: &str) -> Result<&PromptSpec> {
        self.prompts
            .iter()
            .find(|item| item.id == id)
            .ok_or_else(|| anyhow::anyhow!("prompt id '{id}' not found in panel"))
    }

    pub(super) fn needle_run_tag(&self) -> String {
        let fallback = || {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        };
        self.needle_config
            .run_id
            .map_or_else(fallback, u128::from)
            .to_string()
    }

    /// Synthesizes a deterministic needle-in-a-haystack document using this panel's needle config.
    pub fn build_needle_haystack(
        &self,
        target_ctx: usize,
        run_tag: &str,
    ) -> Result<(String, Vec<NeedleRecord>)> {
        build_needle_haystack(&self.needle_config, target_ctx, run_tag)
    }
}

/// One seeded needle embedded inside a synthetic haystack document.
#[derive(Debug, Clone, PartialEq)]
pub struct NeedleRecord {
    /// 1-based audit record index (`#1`, `#2`, ...).
    pub index: usize,
    /// Target fractional insertion depth (`0.0..=1.0`).
    pub depth: f64,
    /// Deterministic passkey string (e.g. `"NK-A1B2C3D4"`).
    pub passkey: String,
}

pub use crate::client::normalize_base_url;

/// Counts Unicode replacement characters (`U+FFFD`) indicative of broken UTF-8 detokenization.
#[must_use]
pub fn count_replacement_chars(text: &str) -> usize {
    text.chars().filter(|&c| c == '\u{FFFD}').count()
}

/// Detects degenerate looping output via word n-gram diversity and whitespace-stripped character
/// shingles using the default qualification thresholds (`ngram_size = 8`, `threshold = 0.5`,
/// `min_ngrams = 32`).
#[must_use]
pub fn detect_looping(text: &str) -> bool {
    detect_looping_with(
        text,
        DEFAULT_LOOP_NGRAM_SIZE,
        DEFAULT_LOOP_THRESHOLD,
        DEFAULT_LOOP_MIN_NGRAMS,
    )
}

/// Detects degenerate looping output with configurable word n-gram length, repetition ratio
/// threshold, and minimum n-gram count.
#[must_use]
pub fn detect_looping_with(
    text: &str,
    ngram_size: usize,
    threshold: f64,
    min_ngrams: usize,
) -> bool {
    if ngram_size > 0 {
        let words: Vec<&str> = text.split_whitespace().collect();
        if words.len() >= ngram_size.saturating_add(min_ngrams) {
            let total = words.len() - ngram_size + 1;
            let unique = words
                .windows(ngram_size)
                .collect::<HashSet<&[&str]>>()
                .len();
            if total > 0 && (1.0 - (unique as f64) / (total as f64)) > threshold {
                return true;
            }
        }
    }

    const CHAR_WINDOW: usize = 24;
    const CHAR_STEP: usize = 4;
    const MIN_SHINGLES: usize = 32;

    let compact: Vec<char> = text.chars().filter(|c| !c.is_whitespace()).collect();
    if compact.len() >= CHAR_WINDOW * 10 {
        let mut total = 0usize;
        let mut unique: HashSet<&[char]> = HashSet::new();
        for start in (0..=compact.len() - CHAR_WINDOW).step_by(CHAR_STEP) {
            unique.insert(&compact[start..start + CHAR_WINDOW]);
            total += 1;
        }
        if total >= MIN_SHINGLES && (1.0 - (unique.len() as f64) / (total as f64)) > threshold {
            return true;
        }
    }

    false
}

/// Parsed reasoning separation extracted from assistant content and/or `reasoning_content`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedReasoning {
    /// Whether both non-empty thinking trace and non-empty final answer were cleanly separated.
    pub has_separation: bool,
    /// Extracted reasoning trace text (trimmed).
    pub think_text: String,
    /// Extracted final answer text (trimmed).
    pub answer_text: String,
}

/// Extracts `<think>...</think>` separation from `content`, falling back to explicit
/// OpenAI `reasoning_content` + `content` fields.
#[must_use]
pub fn parse_reasoning_output(content: &str, reasoning_content: &str) -> ParsedReasoning {
    if let Some(open_idx) = content.find("<think>") {
        let after_open = &content[open_idx + "<think>".len()..];
        if let Some(close_rel) = after_open.find("</think>") {
            let think_text = after_open[..close_rel].trim().to_owned();
            let answer_text = after_open[close_rel + "</think>".len()..].trim().to_owned();
            if !think_text.is_empty() && !answer_text.is_empty() {
                return ParsedReasoning {
                    has_separation: true,
                    think_text,
                    answer_text,
                };
            }
        }
    }

    let trimmed_reasoning = reasoning_content.trim().to_owned();
    let trimmed_content = content.trim().to_owned();
    let has_separation = !trimmed_reasoning.is_empty() && !trimmed_content.is_empty();
    ParsedReasoning {
        has_separation,
        think_text: trimmed_reasoning,
        answer_text: trimmed_content,
    }
}

/// Returns `true` if `expected` appears in `answer_text` without adjacent digit characters
/// (equivalent to Python's `(?<!\d)expected(?!\d)`).
#[must_use]
pub fn contains_isolated_answer(answer_text: &str, expected: &str) -> bool {
    if expected.is_empty() {
        return false;
    }
    for (start, _) in answer_text.match_indices(expected) {
        let prev_is_digit = answer_text[..start]
            .chars()
            .next_back()
            .is_some_and(char::is_numeric);
        let next_is_digit = answer_text[start + expected.len()..]
            .chars()
            .next()
            .is_some_and(char::is_numeric);
        if !prev_is_digit && !next_is_digit {
            return true;
        }
    }
    false
}

/// Truncates a string to at most `max_chars` Unicode scalar values (never panicking mid-char).
#[must_use]
pub fn truncate_chars(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

/// Builds a deterministic haystack document with seeded passkeys inserted at configured depths.
///
/// The document header embeds `run_tag` so each qualification run tests a cold Turn-1 prefill
/// followed by a warm Turn-2 prefix-cache hit.
pub fn build_needle_haystack(
    needle_cfg: &NeedleConfig,
    target_ctx: usize,
    run_tag: &str,
) -> Result<(String, Vec<NeedleRecord>)> {
    let depths: Vec<f64> = if needle_cfg.depths.is_empty() {
        default_needle_depths()
    } else {
        needle_cfg.depths.clone()
    };
    let approx_tok_per_sent = needle_cfg.approx_tokens_per_sentence.max(1);
    let sentences: Vec<&str> = if needle_cfg.filler_sentences.is_empty() {
        vec![DEFAULT_FILLER_SENTENCE]
    } else {
        needle_cfg
            .filler_sentences
            .iter()
            .map(String::as_str)
            .collect()
    };
    if needle_cfg.passkey_length == 0 {
        bail!("needle_config.passkey_length must be >= 1");
    }

    let mut rng = ChaCha8Rng::seed_from_u64(needle_cfg.seed.wrapping_add(target_ctx as u64));
    let mut needles = Vec::with_capacity(depths.len());
    for (idx, depth) in depths.into_iter().enumerate() {
        let mut suffix = String::with_capacity(needle_cfg.passkey_length);
        for _ in 0..needle_cfg.passkey_length {
            let ch = PASSKEY_ALPHABET[rng.random_range(0..PASSKEY_ALPHABET.len())] as char;
            suffix.push(ch);
        }
        needles.push(NeedleRecord {
            index: idx + 1,
            depth,
            passkey: format!("{}-{suffix}", needle_cfg.passkey_prefix),
        });
    }

    // Reserve chat-template wrapper, needle records, Turn-1/Turn-2 completion tokens,
    // and proportional cross-tokenizer BPE density variance (~14%, min 256) so `--needle-ctx N`
    // stays safely under `--max-ctx N` on both Turn 1 and Turn 2 even on denser tokenizers
    // (e.g. o200k / Inkling-2-Mini) at 16K, 32K, and larger contexts.
    let headroom = (target_ctx / 7).max(256);
    let overhead_tokens = 128 + needles.len() * 24 + headroom;
    let filler_budget = (approx_tok_per_sent * 4).max(target_ctx.saturating_sub(overhead_tokens));
    let total_sentences = (needles.len() + 2).max(filler_budget / approx_tok_per_sent);

    let mut body_lines: Vec<String> = (0..total_sentences)
        .map(|_| sentences[rng.random_range(0..sentences.len())].to_owned())
        .collect();

    // Insert deepest records first so earlier indices stay accurate.
    let mut sorted_needles = needles.clone();
    sorted_needles.sort_by(|a, b| b.depth.total_cmp(&a.depth));
    for item in &sorted_needles {
        let raw_pos = (total_sentences as f64 * item.depth).floor();
        let pos = if raw_pos <= 0.0 {
            0
        } else {
            (raw_pos as usize).min(body_lines.len())
        };
        let depth_pct = (item.depth * 100.0).round() as i64;
        body_lines.insert(
            pos,
            format!(
                "[AUDIT RECORD #{} | DEPTH {depth_pct}%] The exact passkey code is: {}.",
                item.index, item.passkey
            ),
        );
    }

    let doc = format!(
        "[DOCUMENT-RUN {run_tag} | TARGET-CTX {target_ctx}]\n{}",
        body_lines.join("\n")
    );
    Ok((doc, needles))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_prompts_panel_has_required_gate_specs() {
        let panel = PromptPanel::embedded().expect("embedded panel parses");
        assert!(panel.prompt_by_id("en_chat").is_ok());
        assert!(panel.prompt_by_id("reasoning_math").is_ok());
        assert!(panel.prompt_by_id("tool_roundtrip").is_ok());
        assert_eq!(panel.needle_config.depths, vec![0.15, 0.50, 0.85]);
    }

    #[test]
    fn quality_detectors_and_url_normalization() {
        assert_eq!(
            normalize_base_url("http://127.0.0.1:8080"),
            "http://127.0.0.1:8080/v1"
        );
        assert_eq!(
            normalize_base_url("http://127.0.0.1:8080/v1/"),
            "http://127.0.0.1:8080/v1"
        );
        assert_eq!(
            normalize_base_url("http://127.0.0.1:8080/v1"),
            "http://127.0.0.1:8080/v1"
        );
        assert_eq!(count_replacement_chars("clean text"), 0);
        assert_eq!(count_replacement_chars("bad \u{FFFD}\u{FFFD} utf8"), 2);
        assert!(!detect_looping(
            "This is a completely normal technical paragraph without repetition."
        ));
        let repeated = ["repeat this eight word loop phrase right now"; 12].join(" ");
        assert!(detect_looping(&repeated));
        let repeated_cjk = "测试重复输出检测逻辑中文字符窗口滑动。".repeat(30);
        assert!(detect_looping(&repeated_cjk));
    }

    #[test]
    fn reasoning_parser_and_isolated_answer_matching() {
        let inline = parse_reasoning_output("<think>37 * 29 = 1073</think>\n955", "");
        assert!(inline.has_separation);
        assert_eq!(inline.think_text, "37 * 29 = 1073");
        assert_eq!(inline.answer_text, "955");

        let field_based = parse_reasoning_output("955", "37*29=1073; 1073-118=955");
        assert!(field_based.has_separation);
        assert_eq!(field_based.answer_text, "955");

        let missing_think = parse_reasoning_output("955", "");
        assert!(!missing_think.has_separation);

        // Native channel separation (`reasoning_content`) takes precedence when `content` wraps its
        // final answer inside literal `<think>...</think>` without trailing text.
        let harmony_wrapped = parse_reasoning_output(
            "<think>1073 - 118 = 955</think>",
            "Compute (37 * 29) - 118 = 955.",
        );
        assert!(harmony_wrapped.has_separation);
        assert!(contains_isolated_answer(
            &harmony_wrapped.answer_text,
            "955"
        ));

        assert!(contains_isolated_answer("955", "955"));
        assert!(contains_isolated_answer("The final answer is 955.", "955"));
        assert!(!contains_isolated_answer("1955", "955"));
        assert!(!contains_isolated_answer("9550", "955"));
        assert!(contains_isolated_answer("not 1955, it is 955", "955"));
    }

    #[test]
    fn needle_haystack_is_deterministic_and_embeds_passkeys() {
        let panel = PromptPanel::embedded().expect("embedded panel parses");
        let (doc1, n1) =
            build_needle_haystack(&panel.needle_config, 2048, "tag-a").expect("build doc1");
        let (doc2, n2) =
            build_needle_haystack(&panel.needle_config, 2048, "tag-a").expect("build doc2");
        assert_eq!(doc1, doc2);
        assert_eq!(n1, n2);
        assert_eq!(n1.len(), 3);
        assert!(doc1.contains(&n1[0].passkey));
        assert!(doc1.contains(&n1[2].passkey));
        assert!(doc1.starts_with("[DOCUMENT-RUN tag-a | TARGET-CTX 2048]\n"));

        let (doc16k, n16k) =
            build_needle_haystack(&panel.needle_config, 16_384, "tag-16k").expect("build 16k");
        assert_eq!(n16k.len(), 3);
        let body_lines_16k = doc16k.lines().count() - 1;
        assert!(
            body_lines_16k <= 545,
            "16K haystack should leave Turn-1/Turn-2 + dense-BPE headroom (got {body_lines_16k} lines)"
        );
        assert!(
            body_lines_16k >= 510,
            "16K haystack should remain genuinely long-context (got {body_lines_16k} lines)"
        );

        let (doc32k, n32k) =
            build_needle_haystack(&panel.needle_config, 32_768, "tag-32k").expect("build 32k");
        assert_eq!(n32k.len(), 3);
        let body_lines_32k = doc32k.lines().count() - 1;
        assert!(
            body_lines_32k <= 1100,
            "32K haystack should scale headroom proportionally for dense tokenizers (got {body_lines_32k} lines)"
        );
        assert!(
            body_lines_32k >= 1030,
            "32K haystack should remain genuinely long-context (got {body_lines_32k} lines)"
        );
    }
}

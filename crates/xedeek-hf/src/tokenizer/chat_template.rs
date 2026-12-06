//! Qwen3, Qwen3.8, Qwen4, and Inkling chat template formatting and assistant-turn token splicing.

use crate::tokenizer::bpe::{BpeTokenizer, ChatTemplateSpec, ChatTemplateStyle, TokenizerError};

/// Normalized chat turn passed into template formatting and token encoding.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ChatMessage {
    /// Turn role (`"system"`, `"user"`, `"assistant"`, `"tool"`, or `"tool_declare"` for Inkling).
    pub role: String,
    /// Optional speaker/tool name (used by Inkling `<|message_tool|>{name}` and `<|message_model|>{name}`).
    pub name: Option<String>,
    /// Primary message text (and Qwen XML/JSON `<tool_call>` blocks for assistant turns).
    pub content: String,
    /// Optional reasoning body for assistant turns.
    pub reasoning_content: String,
    /// Optional pre-formatted native tool-call blocks (used by Inkling assistant history).
    pub tool_calls_markup: String,
    /// Explicit Anthropic-style `cache_control: {"type": "ephemeral"}` breakpoint.
    pub cache_breakpoint: bool,
}

impl ChatMessage {
    /// Constructs a new [`ChatMessage`] with empty reasoning and no cache breakpoint.
    #[must_use]
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            name: None,
            content: content.into(),
            reasoning_content: String::new(),
            tool_calls_markup: String::new(),
            cache_breakpoint: false,
        }
    }
}

/// Cached exact token sequence for a previously generated assistant turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssistantTokenEntry {
    /// Generated token IDs for the assistant turn (EOS may be included or stripped).
    pub tokens: Vec<i32>,
    /// Whether the prompt had opened `<think>\n` before assistant generation began.
    pub had_open_think_prefix: bool,
}

/// Callback used by [`encode_chat_messages`] to splice cached assistant-turn tokens.
pub type AssistantTokenLookup<'a> =
    &'a mut dyn FnMut(u64, &str, &str) -> Option<AssistantTokenEntry>;

/// Trims ASCII whitespace (`' '`, `'\t'`, `'\r'`, `'\n'`) from both ends.
#[must_use]
pub fn trim_ws(s: &str) -> &str {
    s.trim_matches([' ', '\t', '\r', '\n'])
}

pub(crate) fn trim_rn(s: &str) -> &str {
    s.trim_matches(['\r', '\n'])
}

pub(crate) fn trim_leading_rn(s: &str) -> &str {
    s.trim_start_matches(['\r', '\n'])
}

/// Computes the 64-bit FNV-1a hash of `(eff_role, 0xff, trim_ws(content))`
/// used to key `AssistantTokenCache` across multi-turn conversations.
#[must_use]
pub fn hash_chat_turn_fnv1a(role: &str, content: &str) -> u64 {
    let eff_role = if role.is_empty() { "user" } else { role };
    let h = xedeek_core::fnv1a_64(eff_role.as_bytes());
    let h = xedeek_core::fnv1a_64_update(h, &[0xff]);
    xedeek_core::fnv1a_64_update(h, trim_ws(content).as_bytes())
}

fn find_last_query_index(messages: &[ChatMessage], spec: &ChatTemplateSpec) -> usize {
    if !spec.reasoning_only_after_last_user_query {
        return messages.len();
    }
    for i in (0..messages.len()).rev() {
        let m = &messages[i];
        let role = if m.role.is_empty() { "user" } else { &m.role };
        if role == "user" && !m.content.starts_with("<tool_response>") {
            return i;
        }
    }
    messages.len()
}

fn append_message_body(
    out: &mut String,
    msg: &ChatMessage,
    idx: usize,
    last_query_idx: usize,
    spec: &ChatTemplateSpec,
) {
    let role = if msg.role.is_empty() {
        "user"
    } else {
        &msg.role
    };
    out.push_str("<|im_start|>");
    out.push_str(role);
    out.push('\n');

    if role == "assistant" && !spec.history_think_open.is_empty() {
        let reasoning = trim_rn(&msg.reasoning_content);
        let should_wrap = spec.always_wrap_assistant_think
            || (spec.reasoning_only_after_last_user_query
                && last_query_idx < usize::MAX
                && idx > last_query_idx
                && !reasoning.is_empty());
        if should_wrap {
            out.push_str(spec.history_think_open);
            out.push_str(reasoning);
            out.push_str(spec.history_think_close);
            out.push_str(trim_leading_rn(&msg.content));
        } else {
            out.push_str(&msg.content);
        }
    } else {
        out.push_str(&msg.content);
    }
    out.push_str("<|im_end|>");
}

fn append_generation_prompt(out: &mut String, spec: &ChatTemplateSpec, enable_thinking: bool) {
    out.push_str("<|im_start|>assistant\n");
    out.push_str(spec.generation_prefix(enable_thinking));
}

fn append_inkling_effort(out: &mut String, enable_thinking: bool) {
    out.push_str("<|message_system|><|content_text|>Thinking effort level: ");
    if enable_thinking {
        out.push_str("0.9");
    } else {
        out.push('0');
    }
    out.push_str("<|end_message|>");
}

fn append_inkling_message(out: &mut String, msg: &ChatMessage) {
    let role = if msg.role.is_empty() {
        "user"
    } else {
        &msg.role
    };
    if role == "tool_declare" {
        out.push_str("<|message_system|>tool_declare<|content_xml|>");
        out.push_str(&msg.content);
        out.push_str("<|end_message|>");
        return;
    }

    let role_tok = match role {
        "system" => "<|message_system|>",
        "assistant" => "<|message_model|>",
        "tool" => "<|message_tool|>",
        _ => "<|message_user|>",
    };
    let mut header = String::from(role_tok);
    if matches!(role, "tool" | "assistant") {
        if let Some(ref name) = msg.name {
            if !name.is_empty() {
                header.push_str(name);
            }
        }
    }

    if role == "assistant" {
        if !msg.reasoning_content.is_empty() {
            out.push_str(&header);
            out.push_str("<|content_thinking|>");
            out.push_str(&msg.reasoning_content);
            out.push_str("<|end_message|>");
        }
        let has_tools_or_reasoning =
            !msg.tool_calls_markup.is_empty() || !msg.reasoning_content.is_empty();
        if !msg.content.is_empty() || !has_tools_or_reasoning {
            out.push_str(&header);
            out.push_str("<|content_text|>");
            out.push_str(&msg.content);
            out.push_str("<|end_message|>");
        }
        if !msg.tool_calls_markup.is_empty() {
            out.push_str(&msg.tool_calls_markup);
        }
        out.push_str("<|content_model_end_sampling|>");
    } else {
        out.push_str(&header);
        out.push_str("<|content_text|>");
        out.push_str(&msg.content);
        out.push_str("<|end_message|>");
    }
}

fn apply_inkling_chat_template(messages: &[ChatMessage], enable_thinking: bool) -> String {
    let mut out = String::new();
    let mut effort_emitted = false;
    for msg in messages {
        let role = if msg.role.is_empty() {
            "user"
        } else {
            &msg.role
        };
        if !effort_emitted && role != "system" && role != "tool_declare" {
            append_inkling_effort(&mut out, enable_thinking);
            effort_emitted = true;
        }
        append_inkling_message(&mut out, msg);
    }
    if !effort_emitted {
        append_inkling_effort(&mut out, enable_thinking);
    }
    out
}

/// Formats `messages` into a prompt string for the target `style`.
///
/// # Example
///
/// ```
/// use xedeek_hf::tokenizer::{ChatMessage, ChatTemplateStyle, apply_chat_template};
///
/// let msgs = vec![ChatMessage::new("user", "Hello")];
/// let s = apply_chat_template(&msgs, ChatTemplateStyle::Inkling, true);
/// assert_eq!(
///     s,
///     "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Hello<|end_message|>"
/// );
/// ```
#[must_use]
pub fn apply_chat_template(
    messages: &[ChatMessage],
    style: ChatTemplateStyle,
    enable_thinking: bool,
) -> String {
    if style == ChatTemplateStyle::Inkling {
        return apply_inkling_chat_template(messages, enable_thinking);
    }
    let spec = style.spec();
    let raw_last = find_last_query_index(messages, spec);
    let last_query_idx = if raw_last < messages.len() {
        raw_last
    } else {
        usize::MAX
    };
    let mut out = String::new();
    for (i, msg) in messages.iter().enumerate() {
        append_message_body(&mut out, msg, i, last_query_idx, spec);
        out.push('\n');
    }
    append_generation_prompt(&mut out, spec, enable_thinking);
    out
}

fn encode_inkling_messages(
    tok: &BpeTokenizer,
    messages: &[ChatMessage],
    enable_thinking: bool,
    mut assistant_token_lookup: Option<AssistantTokenLookup<'_>>,
) -> Result<(Vec<i32>, Vec<usize>), TokenizerError> {
    let mut out = Vec::new();
    let mut breakpoint_lens = Vec::new();
    let mut pending = String::new();
    let eos_id = tok.eos_token_id();
    let mut effort_emitted = false;

    let flush_pending = |pending: &mut String, out: &mut Vec<i32>| -> Result<(), TokenizerError> {
        if !pending.is_empty() {
            let ids = tok.encode(pending)?;
            out.extend_from_slice(&ids);
            pending.clear();
        }
        Ok(())
    };

    for (i, m) in messages.iter().enumerate() {
        let role = if m.role.is_empty() { "user" } else { &m.role };
        if !effort_emitted && role != "system" && role != "tool_declare" {
            append_inkling_effort(&mut pending, enable_thinking);
            effort_emitted = true;
        }

        if let Some(lookup) = assistant_token_lookup.as_deref_mut() {
            if role == "assistant" && m.tool_calls_markup.is_empty() {
                let norm_c = trim_ws(&m.content);
                let norm_r = trim_ws(&m.reasoning_content);
                if !norm_c.is_empty() || !norm_r.is_empty() {
                    let prev_hash = if i > 0 {
                        hash_chat_turn_fnv1a(&messages[i - 1].role, &messages[i - 1].content)
                    } else {
                        0
                    };
                    if let Some(spliced) = lookup(prev_hash, norm_c, norm_r) {
                        let mut splice_len = spliced.tokens.len();
                        if eos_id >= 0 && spliced.tokens.last() == Some(&eos_id) {
                            splice_len = splice_len.saturating_sub(1);
                        }
                        if splice_len > 0 {
                            flush_pending(&mut pending, &mut out)?;
                            out.extend_from_slice(&spliced.tokens[..splice_len]);
                            pending.push_str("<|content_model_end_sampling|>");
                            if m.cache_breakpoint {
                                flush_pending(&mut pending, &mut out)?;
                                breakpoint_lens.push(out.len());
                            }
                            continue;
                        }
                    }
                }
            }
        }

        append_inkling_message(&mut pending, m);
        if m.cache_breakpoint {
            flush_pending(&mut pending, &mut out)?;
            breakpoint_lens.push(out.len());
        }
    }

    if !effort_emitted {
        append_inkling_effort(&mut pending, enable_thinking);
    }
    flush_pending(&mut pending, &mut out)?;
    Ok((out, breakpoint_lens))
}

/// Encodes `messages` into token IDs, optionally splicing exact cached
/// assistant-turn tokens and recording explicit cache breakpoint token lengths.
pub fn encode_chat_messages(
    tok: &BpeTokenizer,
    messages: &[ChatMessage],
    style: ChatTemplateStyle,
    enable_thinking: bool,
    mut assistant_token_lookup: Option<AssistantTokenLookup<'_>>,
) -> Result<(Vec<i32>, Vec<usize>), TokenizerError> {
    if style == ChatTemplateStyle::Inkling {
        return encode_inkling_messages(tok, messages, enable_thinking, assistant_token_lookup);
    }

    let spec = style.spec();
    let raw_last = find_last_query_index(messages, spec);
    let last_query_idx = if raw_last < messages.len() {
        raw_last
    } else {
        usize::MAX
    };

    let mut out = Vec::new();
    let mut breakpoint_lens = Vec::new();
    let mut pending = String::new();

    let flush_pending = |pending: &mut String, out: &mut Vec<i32>| -> Result<(), TokenizerError> {
        if !pending.is_empty() {
            let ids = tok.encode(pending)?;
            out.extend_from_slice(&ids);
            pending.clear();
        }
        Ok(())
    };

    let eos_id = tok.eos_token_id();

    for (i, m) in messages.iter().enumerate() {
        let role = if m.role.is_empty() { "user" } else { &m.role };

        if let Some(lookup) = assistant_token_lookup.as_deref_mut() {
            if role == "assistant" {
                let norm_c = trim_ws(&m.content);
                let norm_r = trim_ws(&m.reasoning_content);
                let allow_splice = !spec.reasoning_only_after_last_user_query
                    || norm_r.is_empty()
                    || (last_query_idx < usize::MAX && i > last_query_idx);
                if allow_splice && (!norm_c.is_empty() || !norm_r.is_empty()) {
                    let prev_hash = if i > 0 {
                        hash_chat_turn_fnv1a(&messages[i - 1].role, &messages[i - 1].content)
                    } else {
                        0
                    };
                    if let Some(spliced) = lookup(prev_hash, norm_c, norm_r) {
                        let mut splice_len = spliced.tokens.len();
                        if eos_id >= 0 && spliced.tokens.last() == Some(&eos_id) {
                            splice_len = splice_len.saturating_sub(1);
                        }
                        if splice_len > 0 {
                            pending.push_str("<|im_start|>assistant\n");
                            pending.push_str(spec.splice_prefix(
                                spliced.had_open_think_prefix,
                                enable_thinking,
                                !norm_r.is_empty(),
                            ));
                            flush_pending(&mut pending, &mut out)?;
                            out.extend_from_slice(&spliced.tokens[..splice_len]);
                            pending.push_str("<|im_end|>");
                            if m.cache_breakpoint {
                                flush_pending(&mut pending, &mut out)?;
                                breakpoint_lens.push(out.len());
                            }
                            pending.push('\n');
                            continue;
                        }
                    }
                }
            }
        }

        append_message_body(&mut pending, m, i, last_query_idx, spec);
        if m.cache_breakpoint {
            flush_pending(&mut pending, &mut out)?;
            breakpoint_lens.push(out.len());
        }
        pending.push('\n');
    }

    append_generation_prompt(&mut pending, spec, enable_thinking);
    flush_pending(&mut pending, &mut out)?;
    Ok((out, breakpoint_lens))
}

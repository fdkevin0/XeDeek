//! Qwen3, Qwen3.8, Qwen4, Inkling, Llama-3, and Mistral chat template formatting and assistant-turn token splicing.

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

fn append_llama3_message(out: &mut String, msg: &ChatMessage) {
    let role = if msg.role.is_empty() {
        "user"
    } else {
        &msg.role
    };
    out.push_str("<|start_header_id|>");
    out.push_str(role);
    out.push_str("<|end_header_id|>\n\n");
    out.push_str(&msg.content);
    out.push_str("<|eot_id|>");
}

fn apply_llama3_chat_template(messages: &[ChatMessage]) -> String {
    let mut out = String::from("<|begin_of_text|>");
    for msg in messages {
        append_llama3_message(&mut out, msg);
    }
    out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    out
}

fn append_mistral_inst(out: &mut String, system_prefix: &mut String, content: &str) {
    out.push_str("[INST] ");
    if !system_prefix.is_empty() {
        out.push_str(system_prefix);
        if !content.is_empty() {
            out.push_str("\n\n");
        }
        system_prefix.clear();
    }
    out.push_str(content);
    out.push_str(" [/INST]");
}

fn apply_mistral_chat_template(messages: &[ChatMessage]) -> String {
    let mut out = String::from("<s>");
    let mut pending_sys = String::new();
    for msg in messages {
        let role = if msg.role.is_empty() {
            "user"
        } else {
            &msg.role
        };
        if role == "system" {
            if !msg.content.is_empty() {
                if !pending_sys.is_empty() {
                    pending_sys.push_str("\n\n");
                }
                pending_sys.push_str(&msg.content);
            }
        } else if role == "assistant" {
            out.push_str(&msg.content);
            out.push_str("</s>");
        } else {
            append_mistral_inst(&mut out, &mut pending_sys, &msg.content);
        }
    }
    if !pending_sys.is_empty() {
        append_mistral_inst(&mut out, &mut pending_sys, "");
    }
    out
}

fn append_harmony_system_and_developer(
    out: &mut String,
    dev_instructions: &str,
    tools_ts: &str,
    enable_thinking: bool,
) {
    let effort = if enable_thinking { "medium" } else { "low" };
    out.push_str(
        "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n\
         Knowledge cutoff: 2024-06\n\n\
         Reasoning: ",
    );
    out.push_str(effort);
    out.push_str(
        "\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.",
    );
    if !tools_ts.is_empty() {
        out.push_str("\nCalls to these tools must go to the commentary channel: 'functions'.");
    }
    out.push_str("<|end|>");

    if !dev_instructions.is_empty() || !tools_ts.is_empty() {
        out.push_str("<|start|>developer<|message|>");
        if !dev_instructions.is_empty() {
            out.push_str("# Instructions\n\n");
            out.push_str(dev_instructions);
            out.push_str("\n\n");
        }
        if !tools_ts.is_empty() {
            out.push_str("# Tools\n\n");
            out.push_str(tools_ts);
        }
        out.push_str("<|end|>");
    }
}

fn append_harmony_message(
    out: &mut String,
    msg: &ChatMessage,
    has_future_final: bool,
    last_tool_name: &mut Option<String>,
) {
    let role = if msg.role.is_empty() {
        "user"
    } else {
        &msg.role
    };
    match role {
        "assistant" => {
            if msg.tool_calls_markup.is_empty() {
                out.push_str("<|start|>assistant<|channel|>final<|message|>");
                out.push_str(&msg.content);
                out.push_str("<|end|>");
                *last_tool_name = None;
            } else {
                if !has_future_final && !msg.reasoning_content.is_empty() {
                    out.push_str("<|start|>assistant<|channel|>analysis<|message|>");
                    out.push_str(&msg.reasoning_content);
                    out.push_str("<|end|>");
                }
                out.push_str(&msg.tool_calls_markup);
                if let Some(ref name) = msg.name {
                    if !name.is_empty() {
                        *last_tool_name = Some(name.clone());
                    }
                }
            }
        }
        "tool" => {
            let fn_name = msg
                .name
                .as_deref()
                .filter(|s| !s.is_empty())
                .or(last_tool_name.as_deref())
                .unwrap_or("tool");
            out.push_str("<|start|>functions.");
            out.push_str(fn_name);
            out.push_str(" to=assistant<|channel|>commentary<|message|>");
            let json_content =
                serde_json::to_string(&msg.content).unwrap_or_else(|_| "\"\"".to_owned());
            out.push_str(&json_content);
            out.push_str("<|end|>");
        }
        _ => {
            out.push_str("<|start|>user<|message|>");
            out.push_str(&msg.content);
            out.push_str("<|end|>");
        }
    }
}

fn collect_harmony_header(messages: &[ChatMessage]) -> (String, String, usize) {
    let mut dev = String::new();
    let mut tools = String::new();
    let mut start_idx = 0;
    while start_idx < messages.len() {
        let role = messages[start_idx].role.as_str();
        if role == "tool_declare" {
            if !tools.is_empty() {
                tools.push_str("\n\n");
            }
            tools.push_str(&messages[start_idx].content);
            start_idx += 1;
        } else if matches!(role, "system" | "developer") {
            if !messages[start_idx].content.is_empty() {
                if !dev.is_empty() {
                    dev.push_str("\n\n");
                }
                dev.push_str(&messages[start_idx].content);
            }
            start_idx += 1;
        } else {
            break;
        }
    }
    (dev, tools, start_idx)
}

fn apply_harmony_chat_template(messages: &[ChatMessage], enable_thinking: bool) -> String {
    let mut out = String::new();
    let (dev, tools, start_idx) = collect_harmony_header(messages);
    append_harmony_system_and_developer(&mut out, &dev, &tools, enable_thinking);
    let body = &messages[start_idx..];
    let mut last_tool_name = None;
    for (i, msg) in body.iter().enumerate() {
        let has_future_final = body[i + 1..]
            .iter()
            .any(|m| m.role == "assistant" && m.tool_calls_markup.is_empty());
        append_harmony_message(&mut out, msg, has_future_final, &mut last_tool_name);
    }
    out.push_str("<|start|>assistant");
    out
}

fn encode_harmony_messages(
    tok: &BpeTokenizer,
    messages: &[ChatMessage],
    enable_thinking: bool,
) -> Result<(Vec<i32>, Vec<usize>), TokenizerError> {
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

    let (dev, tools, start_idx) = collect_harmony_header(messages);
    let header_bp = messages[..start_idx].iter().any(|m| m.cache_breakpoint);
    append_harmony_system_and_developer(&mut pending, &dev, &tools, enable_thinking);
    if header_bp {
        flush_pending(&mut pending, &mut out)?;
        breakpoint_lens.push(out.len());
    }

    let body = &messages[start_idx..];
    let mut last_tool_name = None;
    for (i, m) in body.iter().enumerate() {
        let has_future_final = body[i + 1..]
            .iter()
            .any(|fm| fm.role == "assistant" && fm.tool_calls_markup.is_empty());
        append_harmony_message(&mut pending, m, has_future_final, &mut last_tool_name);
        if m.cache_breakpoint {
            flush_pending(&mut pending, &mut out)?;
            breakpoint_lens.push(out.len());
        }
    }

    pending.push_str("<|start|>assistant");
    flush_pending(&mut pending, &mut out)?;
    Ok((out, breakpoint_lens))
}

fn append_glm4_message(
    out: &mut String,
    msg: &ChatMessage,
    prev_role: Option<&str>,
    idx: usize,
    last_query_idx: usize,
) {
    let role = if msg.role.is_empty() {
        "user"
    } else {
        &msg.role
    };
    match role {
        "system" => {
            out.push_str("<|system|>");
            out.push_str(&msg.content);
        }
        "assistant" => {
            out.push_str("<|assistant|>");
            let reasoning = trim_ws(&msg.reasoning_content);
            if !reasoning.is_empty() && last_query_idx < usize::MAX && idx > last_query_idx {
                out.push_str("<think>");
                out.push_str(reasoning);
                out.push_str("</think>");
            } else {
                out.push_str("</think>");
            }
            let content = trim_ws(&msg.content);
            if !content.is_empty() {
                out.push_str(content);
            }
        }
        "tool" => {
            if prev_role != Some("tool") {
                out.push_str("<|observation|>");
            }
            out.push_str("<tool_response>");
            out.push_str(&msg.content);
            out.push_str("</tool_response>");
        }
        _ => {
            out.push_str("<|user|>");
            out.push_str(&msg.content);
        }
    }
}

fn apply_glm4_chat_template(messages: &[ChatMessage], enable_thinking: bool) -> String {
    let spec = ChatTemplateStyle::Glm4.spec();
    let raw_last = find_last_query_index(messages, spec);
    let last_query_idx = if raw_last < messages.len() {
        raw_last
    } else {
        usize::MAX
    };
    let mut out = String::from("[gMASK]<sop>");
    let mut prev_role: Option<&str> = None;
    for (i, msg) in messages.iter().enumerate() {
        append_glm4_message(&mut out, msg, prev_role, i, last_query_idx);
        prev_role = Some(if msg.role.is_empty() {
            "user"
        } else {
            &msg.role
        });
    }
    out.push_str("<|assistant|>");
    out.push_str(spec.generation_prefix(enable_thinking));
    out
}

fn encode_glm4_messages(
    tok: &BpeTokenizer,
    messages: &[ChatMessage],
    enable_thinking: bool,
) -> Result<(Vec<i32>, Vec<usize>), TokenizerError> {
    let spec = ChatTemplateStyle::Glm4.spec();
    let raw_last = find_last_query_index(messages, spec);
    let last_query_idx = if raw_last < messages.len() {
        raw_last
    } else {
        usize::MAX
    };
    let mut out = Vec::new();
    let mut breakpoint_lens = Vec::new();
    let mut pending = String::from("[gMASK]<sop>");
    let flush_pending = |pending: &mut String, out: &mut Vec<i32>| -> Result<(), TokenizerError> {
        if !pending.is_empty() {
            let ids = tok.encode(pending)?;
            out.extend_from_slice(&ids);
            pending.clear();
        }
        Ok(())
    };
    let mut prev_role: Option<&str> = None;
    for (i, m) in messages.iter().enumerate() {
        append_glm4_message(&mut pending, m, prev_role, i, last_query_idx);
        prev_role = Some(if m.role.is_empty() { "user" } else { &m.role });
        if m.cache_breakpoint {
            flush_pending(&mut pending, &mut out)?;
            breakpoint_lens.push(out.len());
        }
    }
    pending.push_str("<|assistant|>");
    pending.push_str(spec.generation_prefix(enable_thinking));
    flush_pending(&mut pending, &mut out)?;
    Ok((out, breakpoint_lens))
}

fn append_deepseek_v3_message(out: &mut String, msg: &ChatMessage) {
    let role = if msg.role.is_empty() {
        "user"
    } else {
        &msg.role
    };
    match role {
        "system" => {
            out.push_str(&msg.content);
        }
        "assistant" => {
            out.push_str("<｜Assistant｜>");
            out.push_str(&msg.content);
            out.push_str("<｜end▁of▁sentence｜>");
        }
        _ => {
            out.push_str("<｜User｜>");
            out.push_str(&msg.content);
        }
    }
}

fn apply_deepseek_v3_chat_template(messages: &[ChatMessage], enable_thinking: bool) -> String {
    let spec = ChatTemplateStyle::DeepSeekV3.spec();
    let mut out = String::from("<｜begin▁of▁sentence｜>");
    for msg in messages {
        append_deepseek_v3_message(&mut out, msg);
    }
    out.push_str("<｜Assistant｜>");
    out.push_str(spec.generation_prefix(enable_thinking));
    out
}

fn encode_deepseek_v3_messages(
    tok: &BpeTokenizer,
    messages: &[ChatMessage],
    enable_thinking: bool,
) -> Result<(Vec<i32>, Vec<usize>), TokenizerError> {
    let spec = ChatTemplateStyle::DeepSeekV3.spec();
    let mut out = Vec::new();
    let mut breakpoint_lens = Vec::new();
    let mut pending = String::from("<｜begin▁of▁sentence｜>");
    let flush_pending = |pending: &mut String, out: &mut Vec<i32>| -> Result<(), TokenizerError> {
        if !pending.is_empty() {
            let ids = tok.encode(pending)?;
            out.extend_from_slice(&ids);
            pending.clear();
        }
        Ok(())
    };
    for m in messages {
        append_deepseek_v3_message(&mut pending, m);
        if m.cache_breakpoint {
            flush_pending(&mut pending, &mut out)?;
            breakpoint_lens.push(out.len());
        }
    }
    pending.push_str("<｜Assistant｜>");
    pending.push_str(spec.generation_prefix(enable_thinking));
    flush_pending(&mut pending, &mut out)?;
    Ok((out, breakpoint_lens))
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
    match style {
        ChatTemplateStyle::Inkling => {
            return apply_inkling_chat_template(messages, enable_thinking)
        }
        ChatTemplateStyle::Llama3 => return apply_llama3_chat_template(messages),
        ChatTemplateStyle::Mistral => return apply_mistral_chat_template(messages),
        ChatTemplateStyle::Harmony => {
            return apply_harmony_chat_template(messages, enable_thinking)
        }
        ChatTemplateStyle::Glm4 => return apply_glm4_chat_template(messages, enable_thinking),
        ChatTemplateStyle::DeepSeekV3 => {
            return apply_deepseek_v3_chat_template(messages, enable_thinking)
        }
        ChatTemplateStyle::Qwen3
        | ChatTemplateStyle::Qwen3Instruct
        | ChatTemplateStyle::Qwen38
        | ChatTemplateStyle::Qwen4 => {}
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

fn encode_llama3_messages(
    tok: &BpeTokenizer,
    messages: &[ChatMessage],
    mut assistant_token_lookup: Option<AssistantTokenLookup<'_>>,
) -> Result<(Vec<i32>, Vec<usize>), TokenizerError> {
    let mut out = Vec::new();
    let mut breakpoint_lens = Vec::new();
    let mut pending = String::from("<|begin_of_text|>");
    let eos_id = tok.eos_token_id();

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
        if let Some(lookup) = assistant_token_lookup.as_deref_mut() {
            if role == "assistant" {
                let norm_c = trim_ws(&m.content);
                if !norm_c.is_empty() {
                    let prev_hash = if i > 0 {
                        hash_chat_turn_fnv1a(&messages[i - 1].role, &messages[i - 1].content)
                    } else {
                        0
                    };
                    if let Some(spliced) = lookup(prev_hash, norm_c, "") {
                        let mut splice_len = spliced.tokens.len();
                        if eos_id >= 0 && spliced.tokens.last() == Some(&eos_id) {
                            splice_len = splice_len.saturating_sub(1);
                        }
                        if splice_len > 0 {
                            pending.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
                            flush_pending(&mut pending, &mut out)?;
                            out.extend_from_slice(&spliced.tokens[..splice_len]);
                            pending.push_str("<|eot_id|>");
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

        append_llama3_message(&mut pending, m);
        if m.cache_breakpoint {
            flush_pending(&mut pending, &mut out)?;
            breakpoint_lens.push(out.len());
        }
    }

    pending.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    flush_pending(&mut pending, &mut out)?;
    Ok((out, breakpoint_lens))
}

fn encode_mistral_messages(
    tok: &BpeTokenizer,
    messages: &[ChatMessage],
    mut assistant_token_lookup: Option<AssistantTokenLookup<'_>>,
) -> Result<(Vec<i32>, Vec<usize>), TokenizerError> {
    let mut out = Vec::new();
    let mut breakpoint_lens = Vec::new();
    let mut pending = String::from("<s>");
    let mut pending_sys = String::new();
    let mut pending_sys_bp = false;
    let eos_id = tok.eos_token_id();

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
        if role == "system" {
            if !m.content.is_empty() {
                if !pending_sys.is_empty() {
                    pending_sys.push_str("\n\n");
                }
                pending_sys.push_str(&m.content);
            }
            pending_sys_bp |= m.cache_breakpoint;
            continue;
        }
        if role == "assistant" {
            if let Some(lookup) = assistant_token_lookup.as_deref_mut() {
                let norm_c = trim_ws(&m.content);
                if !norm_c.is_empty() {
                    let prev_hash = if i > 0 {
                        hash_chat_turn_fnv1a(&messages[i - 1].role, &messages[i - 1].content)
                    } else {
                        0
                    };
                    if let Some(spliced) = lookup(prev_hash, norm_c, "") {
                        let mut splice_len = spliced.tokens.len();
                        if eos_id >= 0 && spliced.tokens.last() == Some(&eos_id) {
                            splice_len = splice_len.saturating_sub(1);
                        }
                        if splice_len > 0 {
                            flush_pending(&mut pending, &mut out)?;
                            out.extend_from_slice(&spliced.tokens[..splice_len]);
                            pending.push_str("</s>");
                            if m.cache_breakpoint {
                                flush_pending(&mut pending, &mut out)?;
                                breakpoint_lens.push(out.len());
                            }
                            continue;
                        }
                    }
                }
            }
            pending.push_str(&m.content);
            pending.push_str("</s>");
            if m.cache_breakpoint {
                flush_pending(&mut pending, &mut out)?;
                breakpoint_lens.push(out.len());
            }
        } else {
            append_mistral_inst(&mut pending, &mut pending_sys, &m.content);
            if m.cache_breakpoint || pending_sys_bp {
                flush_pending(&mut pending, &mut out)?;
                breakpoint_lens.push(out.len());
                pending_sys_bp = false;
            }
        }
    }

    if !pending_sys.is_empty() {
        append_mistral_inst(&mut pending, &mut pending_sys, "");
        if pending_sys_bp {
            flush_pending(&mut pending, &mut out)?;
            breakpoint_lens.push(out.len());
        }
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
    match style {
        ChatTemplateStyle::Inkling => {
            return encode_inkling_messages(tok, messages, enable_thinking, assistant_token_lookup);
        }
        ChatTemplateStyle::Llama3 => {
            return encode_llama3_messages(tok, messages, assistant_token_lookup);
        }
        ChatTemplateStyle::Mistral => {
            return encode_mistral_messages(tok, messages, assistant_token_lookup);
        }
        ChatTemplateStyle::Harmony => {
            return encode_harmony_messages(tok, messages, enable_thinking);
        }
        ChatTemplateStyle::Glm4 => {
            return encode_glm4_messages(tok, messages, enable_thinking);
        }
        ChatTemplateStyle::DeepSeekV3 => {
            return encode_deepseek_v3_messages(tok, messages, enable_thinking);
        }
        ChatTemplateStyle::Qwen3
        | ChatTemplateStyle::Qwen3Instruct
        | ChatTemplateStyle::Qwen38
        | ChatTemplateStyle::Qwen4 => {}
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

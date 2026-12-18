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

#[inline]
fn eff_role(role: &str) -> &str {
    if role.is_empty() {
        "user"
    } else {
        role
    }
}

/// Computes the 64-bit FNV-1a hash of `(eff_role, 0xff, trim_ws(content))`
/// used to key `AssistantTokenCache` across multi-turn conversations.
#[must_use]
pub fn hash_chat_turn_fnv1a(role: &str, content: &str) -> u64 {
    let h = xedeek_core::fnv1a_64(eff_role(role).as_bytes());
    let h = xedeek_core::fnv1a_64_update(h, &[0xff]);
    xedeek_core::fnv1a_64_update(h, trim_ws(content).as_bytes())
}

fn find_last_query_idx(messages: &[ChatMessage], spec: &ChatTemplateSpec) -> usize {
    if !spec.reasoning_only_after_last_user_query {
        return usize::MAX;
    }
    messages
        .iter()
        .rposition(|m| eff_role(&m.role) == "user" && !m.content.starts_with("<tool_response>"))
        .unwrap_or(usize::MAX)
}

enum PromptSink<'t, 'l> {
    Text(String),
    Encoded {
        tok: &'t BpeTokenizer,
        out: Vec<i32>,
        breakpoints: Vec<usize>,
        pending: String,
        eos_id: i32,
        lookup: Option<AssistantTokenLookup<'l>>,
    },
}

impl PromptSink<'_, '_> {
    fn buf(&mut self) -> &mut String {
        match self {
            Self::Text(s) | Self::Encoded { pending: s, .. } => s,
        }
    }

    fn push_str(&mut self, s: &str) {
        self.buf().push_str(s);
    }

    fn flush(&mut self) -> Result<(), TokenizerError> {
        if let Self::Encoded {
            tok, out, pending, ..
        } = self
        {
            if !pending.is_empty() {
                out.extend_from_slice(&tok.encode(pending)?);
                pending.clear();
            }
        }
        Ok(())
    }

    fn breakpoint(&mut self, enabled: bool) -> Result<(), TokenizerError> {
        if enabled {
            self.flush()?;
            if let Self::Encoded {
                out, breakpoints, ..
            } = self
            {
                breakpoints.push(out.len());
            }
        }
        Ok(())
    }

    fn try_splice(
        &mut self,
        messages: &[ChatMessage],
        idx: usize,
        include_reasoning: bool,
        suffix: &str,
        on_hit: impl FnOnce(&mut String, &AssistantTokenEntry, &str),
    ) -> Result<bool, TokenizerError> {
        let Self::Encoded {
            tok,
            out,
            breakpoints,
            pending,
            eos_id,
            lookup,
        } = self
        else {
            return Ok(false);
        };
        let Some(lookup_fn) = lookup.as_deref_mut() else {
            return Ok(false);
        };
        let m = &messages[idx];
        let norm_c = trim_ws(&m.content);
        let norm_r = if include_reasoning {
            trim_ws(&m.reasoning_content)
        } else {
            ""
        };
        if norm_c.is_empty() && norm_r.is_empty() {
            return Ok(false);
        }
        let prev_hash = if idx > 0 {
            hash_chat_turn_fnv1a(&messages[idx - 1].role, &messages[idx - 1].content)
        } else {
            0
        };
        let Some(spliced) = lookup_fn(prev_hash, norm_c, norm_r) else {
            return Ok(false);
        };
        let mut splice_len = spliced.tokens.len();
        if *eos_id >= 0 && spliced.tokens.last() == Some(eos_id) {
            splice_len = splice_len.saturating_sub(1);
        }
        if splice_len == 0 {
            return Ok(false);
        }
        on_hit(pending, &spliced, norm_r);
        if !pending.is_empty() {
            out.extend_from_slice(&tok.encode(pending)?);
            pending.clear();
        }
        out.extend_from_slice(&spliced.tokens[..splice_len]);
        pending.push_str(suffix);
        if m.cache_breakpoint {
            out.extend_from_slice(&tok.encode(pending)?);
            pending.clear();
            breakpoints.push(out.len());
        }
        Ok(true)
    }
}

fn append_role_turn(
    out: &mut String,
    msg: &ChatMessage,
    role: &str,
    idx: usize,
    last_query_idx: usize,
    spec: &ChatTemplateSpec,
) {
    out.push_str(spec.role_open);
    out.push_str(role);
    out.push_str(spec.role_close);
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
    out.push_str(spec.turn_end);
}

fn append_inkling_effort(out: &mut String, enable_thinking: bool) {
    out.push_str("<|message_system|><|content_text|>Thinking effort level: ");
    out.push_str(if enable_thinking { "0.9" } else { "0" });
    out.push_str("<|end_message|>");
}

fn append_inkling_message(out: &mut String, msg: &ChatMessage) {
    let role = eff_role(&msg.role);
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
        if let Some(name) = msg.name.as_deref().filter(|n| !n.is_empty()) {
            header.push_str(name);
        }
    }
    if role == "assistant" {
        if !msg.reasoning_content.is_empty() {
            out.push_str(&header);
            out.push_str("<|content_thinking|>");
            out.push_str(&msg.reasoning_content);
            out.push_str("<|end_message|>");
        }
        if !msg.content.is_empty()
            || (msg.tool_calls_markup.is_empty() && msg.reasoning_content.is_empty())
        {
            out.push_str(&header);
            out.push_str("<|content_text|>");
            out.push_str(&msg.content);
            out.push_str("<|end_message|>");
        }
        out.push_str(&msg.tool_calls_markup);
        out.push_str("<|content_model_end_sampling|>");
    } else {
        out.push_str(&header);
        out.push_str("<|content_text|>");
        out.push_str(&msg.content);
        out.push_str("<|end_message|>");
    }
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

fn collect_harmony_header(messages: &[ChatMessage]) -> (String, String, usize) {
    let (mut dev, mut tools, mut start_idx) = (String::new(), String::new(), 0);
    while let Some(msg) = messages.get(start_idx) {
        let dst = match msg.role.as_str() {
            "tool_declare" => &mut tools,
            "system" | "developer" => &mut dev,
            _ => break,
        };
        if msg.role == "tool_declare" || !msg.content.is_empty() {
            if !dst.is_empty() {
                dst.push_str("\n\n");
            }
            dst.push_str(&msg.content);
        }
        start_idx += 1;
    }
    (dev, tools, start_idx)
}

fn append_harmony_system_and_developer(
    out: &mut String,
    dev_instructions: &str,
    tools_ts: &str,
    enable_thinking: bool,
) {
    out.push_str(
        "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n\
         Knowledge cutoff: 2024-06\n\n\
         Reasoning: ",
    );
    out.push_str(if enable_thinking { "medium" } else { "low" });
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
    match eff_role(&msg.role) {
        "assistant" if msg.tool_calls_markup.is_empty() => {
            out.push_str("<|start|>assistant<|channel|>final<|message|>");
            out.push_str(&msg.content);
            out.push_str("<|end|>");
            *last_tool_name = None;
        }
        "assistant" => {
            if !has_future_final && !msg.reasoning_content.is_empty() {
                out.push_str("<|start|>assistant<|channel|>analysis<|message|>");
                out.push_str(&msg.reasoning_content);
                out.push_str("<|end|>");
            }
            out.push_str(&msg.tool_calls_markup);
            if let Some(name) = msg.name.as_deref().filter(|n| !n.is_empty()) {
                *last_tool_name = Some(name.to_owned());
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
            out.push_str(
                &serde_json::to_string(&msg.content).unwrap_or_else(|_| "\"\"".to_owned()),
            );
            out.push_str("<|end|>");
        }
        _ => {
            out.push_str("<|start|>user<|message|>");
            out.push_str(&msg.content);
            out.push_str("<|end|>");
        }
    }
}

fn append_glm4_message(
    out: &mut String,
    msg: &ChatMessage,
    prev_role: Option<&str>,
    idx: usize,
    last_query_idx: usize,
) {
    match eff_role(&msg.role) {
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
            }
            out.push_str("</think>");
            out.push_str(trim_ws(&msg.content));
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

fn render_standard_template(
    sink: &mut PromptSink<'_, '_>,
    messages: &[ChatMessage],
    style: ChatTemplateStyle,
    spec: &ChatTemplateSpec,
    enable_thinking: bool,
) -> Result<(), TokenizerError> {
    let last_query_idx = find_last_query_idx(messages, spec);
    let has_role_delims = !spec.role_open.is_empty();
    let has_think_history = !spec.history_think_open.is_empty();
    sink.push_str(spec.bos);
    let mut prev_role: Option<&str> = None;
    for (i, m) in messages.iter().enumerate() {
        let role = eff_role(&m.role);
        let allow_splice = has_role_delims
            && role == "assistant"
            && (!spec.reasoning_only_after_last_user_query
                || trim_ws(&m.reasoning_content).is_empty()
                || (last_query_idx < usize::MAX && i > last_query_idx));
        let spliced = allow_splice
            && sink.try_splice(
                messages,
                i,
                has_think_history,
                spec.turn_end,
                |p, entry, norm_r| {
                    p.push_str(spec.gen_open);
                    if has_think_history {
                        p.push_str(spec.splice_prefix(
                            entry.had_open_think_prefix,
                            enable_thinking,
                            !norm_r.is_empty(),
                        ));
                    }
                },
            )?;
        if !spliced {
            let b = sink.buf();
            if has_role_delims {
                append_role_turn(b, m, role, i, last_query_idx, spec);
            } else if style == ChatTemplateStyle::Glm4 {
                append_glm4_message(b, m, prev_role, i, last_query_idx);
            } else {
                match role {
                    "system" => b.push_str(&m.content),
                    "assistant" => {
                        b.push_str("<｜Assistant｜>");
                        b.push_str(&m.content);
                        b.push_str("<｜end▁of▁sentence｜>");
                    }
                    _ => {
                        b.push_str("<｜User｜>");
                        b.push_str(&m.content);
                    }
                }
            }
            sink.breakpoint(m.cache_breakpoint)?;
        }
        if !spec.turn_sep.is_empty() {
            sink.push_str(spec.turn_sep);
        }
        prev_role = Some(role);
    }
    sink.push_str(spec.gen_open);
    sink.push_str(spec.generation_prefix(enable_thinking));
    Ok(())
}

fn render_chat_messages(
    sink: &mut PromptSink<'_, '_>,
    messages: &[ChatMessage],
    style: ChatTemplateStyle,
    enable_thinking: bool,
) -> Result<(), TokenizerError> {
    let spec = style.spec();
    match style {
        ChatTemplateStyle::Inkling => {
            let mut effort_emitted = false;
            for (i, m) in messages.iter().enumerate() {
                let role = eff_role(&m.role);
                if !effort_emitted && !matches!(role, "system" | "tool_declare") {
                    append_inkling_effort(sink.buf(), enable_thinking);
                    effort_emitted = true;
                }
                let allow = role == "assistant" && m.tool_calls_markup.is_empty();
                if !allow
                    || !sink.try_splice(
                        messages,
                        i,
                        true,
                        "<|content_model_end_sampling|>",
                        |_, _, _| {},
                    )?
                {
                    append_inkling_message(sink.buf(), m);
                    sink.breakpoint(m.cache_breakpoint)?;
                }
            }
            if !effort_emitted {
                append_inkling_effort(sink.buf(), enable_thinking);
            }
        }
        ChatTemplateStyle::Mistral => {
            sink.push_str("<s>");
            let mut pending_sys = String::new();
            let mut pending_sys_bp = false;
            for (i, m) in messages.iter().enumerate() {
                match eff_role(&m.role) {
                    "system" => {
                        if !m.content.is_empty() {
                            if !pending_sys.is_empty() {
                                pending_sys.push_str("\n\n");
                            }
                            pending_sys.push_str(&m.content);
                        }
                        pending_sys_bp |= m.cache_breakpoint;
                    }
                    "assistant" => {
                        if !sink.try_splice(messages, i, false, "</s>", |_, _, _| {})? {
                            sink.push_str(&m.content);
                            sink.push_str("</s>");
                            sink.breakpoint(m.cache_breakpoint)?;
                        }
                    }
                    _ => {
                        append_mistral_inst(sink.buf(), &mut pending_sys, &m.content);
                        if m.cache_breakpoint || pending_sys_bp {
                            sink.breakpoint(true)?;
                            pending_sys_bp = false;
                        }
                    }
                }
            }
            if !pending_sys.is_empty() {
                append_mistral_inst(sink.buf(), &mut pending_sys, "");
                sink.breakpoint(pending_sys_bp)?;
            }
        }
        ChatTemplateStyle::Mistral5 => {
            sink.push_str("<s>");
            let mut emitted_settings = false;
            let mut tools_json: Option<&str> = None;
            let effort = if enable_thinking { "high" } else { "low" };
            for (i, m) in messages.iter().enumerate() {
                match eff_role(&m.role) {
                    "tool_declare" => {
                        if !m.content.is_empty() {
                            tools_json = Some(&m.content);
                        }
                    }
                    "system" => {
                        if !m.content.is_empty() {
                            sink.push_str("[SYSTEM_PROMPT]");
                            sink.push_str(&m.content);
                            sink.push_str("[/SYSTEM_PROMPT]");
                            sink.breakpoint(m.cache_breakpoint)?;
                        }
                    }
                    "assistant" => {
                        if !sink.try_splice(messages, i, false, "</s>", |_, _, _| {})? {
                            if !m.reasoning_content.is_empty() {
                                sink.push_str("[THINK]");
                                sink.push_str(&m.reasoning_content);
                                sink.push_str("[/THINK]");
                            }
                            sink.push_str(&m.content);
                            if !m.tool_calls_markup.is_empty() {
                                sink.push_str(&m.tool_calls_markup);
                            }
                            sink.push_str("</s>");
                            sink.breakpoint(m.cache_breakpoint)?;
                        }
                    }
                    "tool" => {
                        sink.push_str("[TOOL_RESULTS]");
                        sink.push_str(&m.content);
                        sink.push_str("[/TOOL_RESULTS]");
                        sink.breakpoint(m.cache_breakpoint)?;
                    }
                    _ => {
                        if !emitted_settings {
                            emitted_settings = true;
                            if let Some(tj) = tools_json.take() {
                                sink.push_str("[AVAILABLE_TOOLS]");
                                sink.push_str(tj);
                                sink.push_str("[/AVAILABLE_TOOLS]");
                            }
                            sink.push_str("[MODEL_SETTINGS]{\"reasoning_effort\": \"");
                            sink.push_str(effort);
                            sink.push_str("\"}[/MODEL_SETTINGS]");
                        }
                        sink.push_str("[INST]");
                        sink.push_str(&m.content);
                        sink.push_str("[/INST]");
                        sink.breakpoint(m.cache_breakpoint)?;
                    }
                }
            }
        }
        ChatTemplateStyle::Harmony => {
            let (dev, tools, start_idx) = collect_harmony_header(messages);
            let header_bp = messages[..start_idx].iter().any(|m| m.cache_breakpoint);
            append_harmony_system_and_developer(sink.buf(), &dev, &tools, enable_thinking);
            sink.breakpoint(header_bp)?;
            let body = &messages[start_idx..];
            let mut last_tool_name = None;
            for (i, m) in body.iter().enumerate() {
                let has_future_final = body[i + 1..]
                    .iter()
                    .any(|fm| fm.role == "assistant" && fm.tool_calls_markup.is_empty());
                append_harmony_message(sink.buf(), m, has_future_final, &mut last_tool_name);
                sink.breakpoint(m.cache_breakpoint)?;
            }
            sink.push_str("<|start|>assistant");
        }
        ChatTemplateStyle::Llama3
        | ChatTemplateStyle::Glm4
        | ChatTemplateStyle::DeepSeekV3
        | ChatTemplateStyle::Qwen3
        | ChatTemplateStyle::Qwen3Instruct
        | ChatTemplateStyle::Qwen38
        | ChatTemplateStyle::Qwen4 => {
            render_standard_template(sink, messages, style, spec, enable_thinking)?;
        }
    }
    sink.flush()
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
    let mut sink = PromptSink::Text(String::new());
    let _ = render_chat_messages(&mut sink, messages, style, enable_thinking);
    match sink {
        PromptSink::Text(s) => s,
        PromptSink::Encoded { .. } => String::new(),
    }
}

/// Encodes `messages` into token IDs, optionally splicing exact cached
/// assistant-turn tokens and recording explicit cache breakpoint token lengths.
pub fn encode_chat_messages(
    tok: &BpeTokenizer,
    messages: &[ChatMessage],
    style: ChatTemplateStyle,
    enable_thinking: bool,
    assistant_token_lookup: Option<AssistantTokenLookup<'_>>,
) -> Result<(Vec<i32>, Vec<usize>), TokenizerError> {
    let mut sink = PromptSink::Encoded {
        tok,
        out: Vec::new(),
        breakpoints: Vec::new(),
        pending: String::new(),
        eos_id: tok.eos_token_id(),
        lookup: assistant_token_lookup,
    };
    render_chat_messages(&mut sink, messages, style, enable_thinking)?;
    match sink {
        PromptSink::Encoded {
            out, breakpoints, ..
        } => Ok((out, breakpoints)),
        PromptSink::Text(_) => Ok((Vec::new(), Vec::new())),
    }
}

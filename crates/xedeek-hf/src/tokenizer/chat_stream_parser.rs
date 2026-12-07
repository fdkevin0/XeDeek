//! Unified dialect-aware streaming parser separating reasoning, content, and tool calls
//! for both Qwen ChatML (`<think>` / `<tool_call>`) and Inkling-2-Mini native protocol
//! (`<|message_model|>` / `<|content_thinking|>` / `<|content_text|>` /
//! `<|content_invoke_tool_json|>` / `<|end_message|>`).

use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;

use crate::tokenizer::bpe::ChatTemplateStyle;
use crate::tokenizer::stream_parsers::{partial_tag_suffix_len, ThinkStreamParser};
use crate::tokenizer::tool_call_parser::{
    ParsedToolCall, ToolCallStreamParser, DEFAULT_MAX_TOOL_CALL_BYTES,
};

const INKLING_MSG_MODEL: &str = "<|message_model|>";
const INKLING_THINKING: &str = "<|content_thinking|>";
const INKLING_TEXT: &str = "<|content_text|>";
const INKLING_TOOL_ERR: &str = "<|content_tool_error|>";
const INKLING_TOOL_TEXT: &str = "<|content_invoke_tool_text|>";
const INKLING_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
const INKLING_END_MSG: &str = "<|end_message|>";
const INKLING_END_SAMPLING: &str = "<|content_model_end_sampling|>";

const INKLING_OPEN_TAGS: &[&str] = &[
    INKLING_MSG_MODEL,
    INKLING_THINKING,
    INKLING_TEXT,
    INKLING_TOOL_ERR,
    INKLING_TOOL_TEXT,
    INKLING_TOOL_JSON,
    INKLING_END_MSG,
    INKLING_END_SAMPLING,
];

const INKLING_CONTENT_TAGS: &[&str] = &[
    INKLING_THINKING,
    INKLING_TEXT,
    INKLING_TOOL_ERR,
    INKLING_TOOL_TEXT,
    INKLING_TOOL_JSON,
];

const MAX_INKLING_HEADER_NAME_BYTES: usize = 256;

static INKLING_CALL_SEQ: AtomicU64 = AtomicU64::new(0);

fn next_inkling_call_id() -> String {
    let seq = INKLING_CALL_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
    format!("call_{seq}")
}

/// Output chunk emitted by [`ChatStreamParser`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ChatStreamOutput {
    /// Assistant reasoning content.
    pub reasoning: String,
    /// Assistant user-visible content (excluding parsed tool calls).
    pub content: String,
    /// Raw non-reasoning content before tool-call stripping (for assistant-turn splice cache parity).
    pub raw_content: String,
    /// Completed structured tool calls extracted from the stream.
    pub tool_calls: Vec<ParsedToolCall>,
}

/// Dialect-aware streaming parser separating reasoning, content, and tool calls.
#[derive(Debug, Clone)]
pub struct ChatStreamParser {
    inner: ParserDialect,
}

#[derive(Debug, Clone)]
enum ParserDialect {
    ChatMl {
        think: ThinkStreamParser,
        tools: Option<ToolCallStreamParser>,
    },
    Inkling(InklingStreamParser),
}

impl ChatStreamParser {
    /// Creates a new [`ChatStreamParser`] for `style`.
    #[must_use]
    pub const fn new(
        style: ChatTemplateStyle,
        initially_in_think: bool,
        parse_tools: bool,
    ) -> Self {
        let inner = match style {
            ChatTemplateStyle::Inkling => {
                ParserDialect::Inkling(InklingStreamParser::new(parse_tools))
            }
            ChatTemplateStyle::Qwen3
            | ChatTemplateStyle::Qwen3Instruct
            | ChatTemplateStyle::Qwen38
            | ChatTemplateStyle::Qwen4
            | ChatTemplateStyle::Llama3
            | ChatTemplateStyle::Mistral => ParserDialect::ChatMl {
                think: ThinkStreamParser::new(initially_in_think),
                tools: if parse_tools {
                    Some(ToolCallStreamParser::new())
                } else {
                    None
                },
            },
        };
        Self { inner }
    }

    /// Configures a deterministic call-ID prefix (`<prefix>_1`, `<prefix>_2`, ...).
    #[must_use]
    pub fn with_id_prefix(mut self, prefix: impl Into<String>) -> Self {
        let p = prefix.into();
        match &mut self.inner {
            ParserDialect::ChatMl {
                tools: Some(ref mut tc),
                ..
            } => {
                let updated = std::mem::take(tc).with_id_prefix(p);
                *tc = updated;
            }
            ParserDialect::ChatMl { tools: None, .. } => {}
            ParserDialect::Inkling(ref mut ink) => ink.set_id_prefix(p),
        }
        self
    }

    /// Feeds an incremental decoded text chunk into the parser.
    #[must_use]
    pub fn push(&mut self, text: &str) -> ChatStreamOutput {
        match &mut self.inner {
            ParserDialect::ChatMl { think, tools } => {
                let think_out = think.push(text);
                let mut out = ChatStreamOutput {
                    reasoning: think_out.reasoning,
                    raw_content: think_out.content.clone(),
                    content: String::new(),
                    tool_calls: Vec::new(),
                };
                if let Some(tc) = tools {
                    let tc_out = tc.push(&think_out.content);
                    out.content = tc_out.content;
                    out.tool_calls = tc_out.tool_calls;
                } else {
                    out.content = think_out.content;
                }
                out
            }
            ParserDialect::Inkling(ink) => ink.push(text),
        }
    }

    /// Flushes any buffered partial tags at end-of-stream.
    #[must_use]
    pub fn flush(&mut self) -> ChatStreamOutput {
        match &mut self.inner {
            ParserDialect::ChatMl { think, tools } => {
                let think_out = think.flush();
                let mut out = ChatStreamOutput {
                    reasoning: think_out.reasoning,
                    raw_content: think_out.content.clone(),
                    content: String::new(),
                    tool_calls: Vec::new(),
                };
                if let Some(tc) = tools {
                    let tc_push = tc.push(&think_out.content);
                    let tc_flush = tc.flush();
                    out.content.push_str(&tc_push.content);
                    out.content.push_str(&tc_flush.content);
                    out.tool_calls.extend(tc_push.tool_calls);
                    out.tool_calls.extend(tc_flush.tool_calls);
                } else {
                    out.content = think_out.content;
                }
                out
            }
            ParserDialect::Inkling(ink) => ink.flush(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InklingState {
    Idle,
    Header,
    InThinking,
    InContent,
    InToolJson,
}

#[derive(Debug, Clone)]
struct InklingStreamParser {
    state: InklingState,
    parse_tools: bool,
    buf: String,
    max_tool_bytes: usize,
    id_prefix: Option<String>,
    local_seq: u64,
}

impl InklingStreamParser {
    const fn new(parse_tools: bool) -> Self {
        Self {
            state: InklingState::Idle,
            parse_tools,
            buf: String::new(),
            max_tool_bytes: DEFAULT_MAX_TOOL_CALL_BYTES,
            id_prefix: None,
            local_seq: 0,
        }
    }

    fn set_id_prefix(&mut self, prefix: String) {
        self.id_prefix = Some(prefix);
        self.local_seq = 0;
    }

    fn next_call_id(&mut self) -> String {
        if let Some(ref prefix) = self.id_prefix {
            self.local_seq += 1;
            format!("{prefix}_{}", self.local_seq)
        } else {
            next_inkling_call_id()
        }
    }

    fn push(&mut self, text: &str) -> ChatStreamOutput {
        let mut out = ChatStreamOutput::default();
        self.buf.push_str(text);
        self.drain(&mut out, false);
        out
    }

    fn flush(&mut self) -> ChatStreamOutput {
        let mut out = ChatStreamOutput::default();
        self.drain(&mut out, true);
        out
    }

    fn try_parse_inkling_tool_json(&mut self, raw: &str) -> Option<ParsedToolCall> {
        let val = serde_json::from_str::<Value>(raw).ok()?;
        let name = val.get("name")?.as_str()?.to_owned();
        let arguments = match val.get("args").or_else(|| val.get("arguments")) {
            Some(Value::String(s)) => s.clone(),
            Some(other) => other.to_string(),
            None => "{}".to_owned(),
        };
        Some(ParsedToolCall {
            id: self.next_call_id(),
            name,
            arguments,
        })
    }

    fn drain(&mut self, out: &mut ChatStreamOutput, flush: bool) {
        while !self.buf.is_empty() {
            match self.state {
                InklingState::Idle => {
                    if !self.step_idle(out, flush) {
                        break;
                    }
                }
                InklingState::Header => {
                    if !self.step_header(out, flush) {
                        break;
                    }
                }
                InklingState::InThinking => {
                    if !self.step_delimited(out, flush, true) {
                        break;
                    }
                }
                InklingState::InContent => {
                    if !self.step_delimited(out, flush, false) {
                        break;
                    }
                }
                InklingState::InToolJson => {
                    if !self.step_tool_json(out, flush) {
                        break;
                    }
                }
            }
        }
    }

    fn step_idle(&mut self, out: &mut ChatStreamOutput, flush: bool) -> bool {
        if let Some(rest_len) = self.match_idle_prefix_tag() {
            self.buf.drain(..rest_len);
            return true;
        }
        if !flush && is_prefix_of_any(&self.buf, INKLING_OPEN_TAGS) {
            return false;
        }
        if let Some(lt_pos) = self.buf.find('<') {
            if lt_pos > 0 {
                let piece = &self.buf[..lt_pos];
                out.content.push_str(piece);
                out.raw_content.push_str(piece);
                self.buf.drain(..lt_pos);
                return true;
            }
            // Starts with '<' but does not match any opening tag.
            if !flush && is_prefix_of_any(&self.buf, INKLING_OPEN_TAGS) {
                return false;
            }
            out.content.push('<');
            out.raw_content.push('<');
            self.buf.drain(..1);
            return true;
        }
        out.content.push_str(&self.buf);
        out.raw_content.push_str(&self.buf);
        self.buf.clear();
        false
    }

    fn match_idle_prefix_tag(&mut self) -> Option<usize> {
        if self.buf.starts_with(INKLING_END_MSG) {
            return Some(INKLING_END_MSG.len());
        }
        if self.buf.starts_with(INKLING_END_SAMPLING) {
            return Some(INKLING_END_SAMPLING.len());
        }
        if self.buf.starts_with(INKLING_MSG_MODEL) {
            self.state = InklingState::Header;
            return Some(INKLING_MSG_MODEL.len());
        }
        self.match_content_tag_prefix()
    }

    fn match_content_tag_prefix(&mut self) -> Option<usize> {
        if self.buf.starts_with(INKLING_THINKING) {
            self.state = InklingState::InThinking;
            return Some(INKLING_THINKING.len());
        }
        if self.buf.starts_with(INKLING_TEXT) {
            self.state = InklingState::InContent;
            return Some(INKLING_TEXT.len());
        }
        if self.buf.starts_with(INKLING_TOOL_ERR) {
            self.state = InklingState::InContent;
            return Some(INKLING_TOOL_ERR.len());
        }
        if self.buf.starts_with(INKLING_TOOL_TEXT) {
            self.state = InklingState::InContent;
            return Some(INKLING_TOOL_TEXT.len());
        }
        if self.buf.starts_with(INKLING_TOOL_JSON) {
            self.state = if self.parse_tools {
                InklingState::InToolJson
            } else {
                InklingState::InContent
            };
            return Some(INKLING_TOOL_JSON.len());
        }
        None
    }

    fn step_header(&mut self, out: &mut ChatStreamOutput, flush: bool) -> bool {
        if let Some(lt_pos) = self.buf.find('<') {
            if lt_pos > 0 {
                // Drop optional speaker/tool name between `<|message_model|>` and `<|content_*|>`.
                self.buf.drain(..lt_pos);
            }
            if let Some(len) = self.match_content_tag_prefix() {
                self.buf.drain(..len);
                return true;
            }
            if !flush && is_prefix_of_any(&self.buf, INKLING_CONTENT_TAGS) {
                return false;
            }
            // Unexpected `<...` after `<|message_model|>` -> return to Idle and re-evaluate.
            self.state = InklingState::Idle;
            return true;
        }
        if flush || self.buf.len() > MAX_INKLING_HEADER_NAME_BYTES {
            out.content.push_str(&self.buf);
            out.raw_content.push_str(&self.buf);
            self.buf.clear();
            self.state = InklingState::Idle;
        }
        false
    }

    fn step_delimited(&mut self, out: &mut ChatStreamOutput, flush: bool, is_think: bool) -> bool {
        if let Some(pos) = self.buf.find(INKLING_END_MSG) {
            if pos > 0 {
                let piece = &self.buf[..pos];
                if is_think {
                    out.reasoning.push_str(piece);
                } else {
                    out.content.push_str(piece);
                    out.raw_content.push_str(piece);
                }
            }
            self.buf.drain(..pos + INKLING_END_MSG.len());
            self.state = InklingState::Idle;
            return true;
        }
        if flush {
            if is_think {
                out.reasoning.push_str(&self.buf);
            } else {
                out.content.push_str(&self.buf);
                out.raw_content.push_str(&self.buf);
            }
            self.buf.clear();
            self.state = InklingState::Idle;
            return false;
        }
        let hold = partial_tag_suffix_len(&self.buf, INKLING_END_MSG);
        let safe = self.buf.len() - hold;
        if safe > 0 {
            let piece = &self.buf[..safe];
            if is_think {
                out.reasoning.push_str(piece);
            } else {
                out.content.push_str(piece);
                out.raw_content.push_str(piece);
            }
            self.buf.drain(..safe);
        }
        false
    }

    fn step_tool_json(&mut self, out: &mut ChatStreamOutput, flush: bool) -> bool {
        if let Some(pos) = self.buf.find(INKLING_END_MSG) {
            let body = self.buf[..pos].to_owned();
            self.buf.drain(..pos + INKLING_END_MSG.len());
            self.state = InklingState::Idle;
            if let Some(call) = self.try_parse_inkling_tool_json(&body) {
                out.tool_calls.push(call);
            } else {
                out.content.push_str(&body);
                out.raw_content.push_str(&body);
            }
            return true;
        }
        if flush || self.buf.len() > self.max_tool_bytes {
            out.content.push_str(&self.buf);
            out.raw_content.push_str(&self.buf);
            self.buf.clear();
            self.state = InklingState::Idle;
        }
        false
    }
}

fn is_prefix_of_any(s: &str, tags: &[&str]) -> bool {
    tags.iter().any(|tag| tag.starts_with(s))
}

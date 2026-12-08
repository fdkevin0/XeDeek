//! Unified dialect-aware streaming parser separating reasoning, content, and tool calls
//! for both Qwen ChatML (`<think>` / `<tool_call>`) and Inkling-2-Mini native protocol
//! (`<|message_model|>` / `<|content_thinking|>` / `<|content_text|>` /
//! `<|content_invoke_tool_json|>` / `<|end_message|>`).

use serde_json::Value;

use crate::tokenizer::bpe::ChatTemplateStyle;
use crate::tokenizer::stream_parsers::{partial_tag_suffix_len, ThinkStreamParser};
use crate::tokenizer::tool_call_parser::{
    CallIdGen, ParsedToolCall, ToolCallStreamParser, DEFAULT_MAX_TOOL_CALL_BYTES,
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

const HARMONY_START: &str = "<|start|>";
const HARMONY_END: &str = "<|end|>";
const HARMONY_CHANNEL: &str = "<|channel|>";
const HARMONY_MESSAGE: &str = "<|message|>";
const HARMONY_CALL: &str = "<|call|>";
const HARMONY_RETURN: &str = "<|return|>";

const HARMONY_END_TAGS: &[&str] = &[HARMONY_END, HARMONY_CALL, HARMONY_RETURN];
const HARMONY_IDLE_TAGS: &[&str] = &[
    HARMONY_START,
    HARMONY_CHANNEL,
    HARMONY_END,
    HARMONY_CALL,
    HARMONY_RETURN,
];
const MAX_HARMONY_HEADER_BYTES: usize = 512;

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

impl ChatStreamOutput {
    fn push_text(&mut self, piece: &str, is_think: bool) {
        if piece.is_empty() {
            return;
        }
        if is_think {
            self.reasoning.push_str(piece);
        } else {
            self.content.push_str(piece);
            self.raw_content.push_str(piece);
        }
    }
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
    Harmony(HarmonyStreamParser),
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
            ChatTemplateStyle::Harmony => {
                ParserDialect::Harmony(HarmonyStreamParser::new(parse_tools))
            }
            _ => ParserDialect::ChatMl {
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
                tools: Some(tc), ..
            } => *tc = std::mem::take(tc).with_id_prefix(p),
            ParserDialect::ChatMl { tools: None, .. } => {}
            ParserDialect::Inkling(ink) => ink.set_id_prefix(p),
            ParserDialect::Harmony(har) => har.set_id_prefix(p),
        }
        self
    }

    /// Feeds an incremental decoded text chunk into the parser.
    #[must_use]
    pub fn push(&mut self, text: &str) -> ChatStreamOutput {
        self.step(Some(text))
    }

    /// Flushes any buffered partial tags at end-of-stream.
    #[must_use]
    pub fn flush(&mut self) -> ChatStreamOutput {
        self.step(None)
    }

    fn step(&mut self, text: Option<&str>) -> ChatStreamOutput {
        match &mut self.inner {
            ParserDialect::ChatMl { think, tools } => {
                let think_out = match text {
                    Some(t) => think.push(t),
                    None => think.flush(),
                };
                let mut out = ChatStreamOutput {
                    reasoning: think_out.reasoning,
                    raw_content: think_out.content.clone(),
                    content: String::new(),
                    tool_calls: Vec::new(),
                };
                if let Some(tc) = tools {
                    let tc_push = tc.push(&think_out.content);
                    out.content.push_str(&tc_push.content);
                    out.tool_calls.extend(tc_push.tool_calls);
                    if text.is_none() {
                        let tc_flush = tc.flush();
                        out.content.push_str(&tc_flush.content);
                        out.tool_calls.extend(tc_flush.tool_calls);
                    }
                } else {
                    out.content = think_out.content;
                }
                out
            }
            ParserDialect::Inkling(ink) => match text {
                Some(t) => ink.push(t),
                None => ink.flush(),
            },
            ParserDialect::Harmony(har) => match text {
                Some(t) => har.push(t),
                None => har.flush(),
            },
        }
    }
}

fn is_prefix_of_any(s: &str, tags: &[&str]) -> bool {
    tags.iter().any(|tag| tag.starts_with(s))
}

fn find_earliest_tag(s: &str, tags: &[&str]) -> Option<(usize, usize)> {
    tags.iter()
        .filter_map(|tag| s.find(tag).map(|pos| (pos, tag.len())))
        .min_by_key(|&(pos, _)| pos)
}

fn step_idle_text(
    buf: &mut String,
    open_tags: &[&str],
    out: &mut ChatStreamOutput,
    flush: bool,
) -> bool {
    if !flush && is_prefix_of_any(buf, open_tags) {
        return false;
    }
    if let Some(lt_pos) = buf.find('<') {
        let take = if lt_pos > 0 { lt_pos } else { 1 };
        out.push_text(&buf[..take], false);
        buf.drain(..take);
        return true;
    }
    out.push_text(buf, false);
    buf.clear();
    false
}

/// Emits text up to the earliest end tag (or safe holdback). Returns `(progressed, hit_end_or_flush)`.
fn step_delimited_buf(
    buf: &mut String,
    end_tags: &[&str],
    out: &mut ChatStreamOutput,
    flush: bool,
    is_think: bool,
) -> (bool, bool) {
    if let Some((pos, tag_len)) = find_earliest_tag(buf, end_tags) {
        out.push_text(&buf[..pos], is_think);
        buf.drain(..pos + tag_len);
        return (true, true);
    }
    if flush {
        out.push_text(buf, is_think);
        buf.clear();
        return (false, true);
    }
    let hold = end_tags
        .iter()
        .map(|tag| partial_tag_suffix_len(buf, tag))
        .max()
        .unwrap_or(0);
    let safe = buf.len() - hold;
    if safe > 0 {
        out.push_text(&buf[..safe], is_think);
        buf.drain(..safe);
    }
    (false, false)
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
    ids: CallIdGen,
}

impl InklingStreamParser {
    const fn new(parse_tools: bool) -> Self {
        Self {
            state: InklingState::Idle,
            parse_tools,
            buf: String::new(),
            max_tool_bytes: DEFAULT_MAX_TOOL_CALL_BYTES,
            ids: CallIdGen::new(),
        }
    }

    fn set_id_prefix(&mut self, prefix: String) {
        self.ids.set_prefix(prefix);
    }

    fn push(&mut self, text: &str) -> ChatStreamOutput {
        self.buf.push_str(text);
        self.drain(false)
    }

    fn flush(&mut self) -> ChatStreamOutput {
        self.drain(true)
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
            id: self.ids.next(),
            name,
            arguments,
        })
    }

    fn drain(&mut self, flush: bool) -> ChatStreamOutput {
        let mut out = ChatStreamOutput::default();
        while !self.buf.is_empty() {
            let progressed = match self.state {
                InklingState::Idle => self.step_idle(&mut out, flush),
                InklingState::Header => self.step_header(&mut out, flush),
                InklingState::InThinking | InklingState::InContent => {
                    let (p, done) = step_delimited_buf(
                        &mut self.buf,
                        &[INKLING_END_MSG],
                        &mut out,
                        flush,
                        self.state == InklingState::InThinking,
                    );
                    if done {
                        self.state = InklingState::Idle;
                    }
                    p
                }
                InklingState::InToolJson => self.step_tool_json(&mut out, flush),
            };
            if !progressed {
                break;
            }
        }
        out
    }

    fn match_content_tag_prefix(&mut self) -> Option<usize> {
        let tool_state = if self.parse_tools {
            InklingState::InToolJson
        } else {
            InklingState::InContent
        };
        let table = [
            (INKLING_THINKING, InklingState::InThinking),
            (INKLING_TEXT, InklingState::InContent),
            (INKLING_TOOL_ERR, InklingState::InContent),
            (INKLING_TOOL_TEXT, InklingState::InContent),
            (INKLING_TOOL_JSON, tool_state),
        ];
        let (tag, next) = table.into_iter().find(|&(t, _)| self.buf.starts_with(t))?;
        self.state = next;
        Some(tag.len())
    }

    fn flush_to_idle(&mut self, out: &mut ChatStreamOutput) -> bool {
        out.push_text(&self.buf, false);
        self.buf.clear();
        self.state = InklingState::Idle;
        false
    }

    fn step_idle(&mut self, out: &mut ChatStreamOutput, flush: bool) -> bool {
        let matched = [INKLING_END_MSG, INKLING_END_SAMPLING]
            .into_iter()
            .find(|&t| self.buf.starts_with(t))
            .map(str::len)
            .or_else(|| {
                self.buf.starts_with(INKLING_MSG_MODEL).then(|| {
                    self.state = InklingState::Header;
                    INKLING_MSG_MODEL.len()
                })
            })
            .or_else(|| self.match_content_tag_prefix());
        if let Some(len) = matched {
            self.buf.drain(..len);
            return true;
        }
        step_idle_text(&mut self.buf, INKLING_OPEN_TAGS, out, flush)
    }

    fn step_header(&mut self, out: &mut ChatStreamOutput, flush: bool) -> bool {
        if let Some(lt_pos) = self.buf.find('<') {
            self.buf.drain(..lt_pos);
            if let Some(len) = self.match_content_tag_prefix() {
                self.buf.drain(..len);
                return true;
            }
            if !flush && is_prefix_of_any(&self.buf, INKLING_CONTENT_TAGS) {
                return false;
            }
            self.state = InklingState::Idle;
            return true;
        }
        if flush || self.buf.len() > MAX_INKLING_HEADER_NAME_BYTES {
            return self.flush_to_idle(out);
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
                out.push_text(&body, false);
            }
            return true;
        }
        if flush || self.buf.len() > self.max_tool_bytes {
            return self.flush_to_idle(out);
        }
        false
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum HarmonyState {
    Header,
    Idle,
    InAnalysis,
    InFinal,
    InToolCall(String),
}

#[derive(Debug, Clone)]
struct HarmonyStreamParser {
    state: HarmonyState,
    parse_tools: bool,
    buf: String,
    max_tool_bytes: usize,
    ids: CallIdGen,
}

impl HarmonyStreamParser {
    const fn new(parse_tools: bool) -> Self {
        Self {
            // Generation prompt ends with `<|start|>assistant`, so the first token begins the header.
            state: HarmonyState::Header,
            parse_tools,
            buf: String::new(),
            max_tool_bytes: DEFAULT_MAX_TOOL_CALL_BYTES,
            ids: CallIdGen::new(),
        }
    }

    fn set_id_prefix(&mut self, prefix: String) {
        self.ids.set_prefix(prefix);
    }

    fn push(&mut self, text: &str) -> ChatStreamOutput {
        self.buf.push_str(text);
        self.drain(false)
    }

    fn flush(&mut self) -> ChatStreamOutput {
        let mut out = self.drain(true);
        if let HarmonyState::InToolCall(fn_name) =
            std::mem::replace(&mut self.state, HarmonyState::Idle)
        {
            if !fn_name.is_empty() {
                self.finalize_tool_body(&fn_name, "", &mut out);
            }
        }
        out
    }

    fn drain(&mut self, flush: bool) -> ChatStreamOutput {
        let mut out = ChatStreamOutput::default();
        while !self.buf.is_empty() {
            let progressed = match self.state.clone() {
                HarmonyState::Header => self.step_header(&mut out, flush),
                HarmonyState::Idle => self.step_idle(&mut out, flush),
                HarmonyState::InAnalysis | HarmonyState::InFinal => {
                    let (p, done) = step_delimited_buf(
                        &mut self.buf,
                        HARMONY_END_TAGS,
                        &mut out,
                        flush,
                        self.state == HarmonyState::InAnalysis,
                    );
                    if done {
                        self.state = HarmonyState::Idle;
                    }
                    p
                }
                HarmonyState::InToolCall(fn_name) => self.step_tool_call(&mut out, flush, &fn_name),
            };
            if !progressed {
                break;
            }
        }
        out
    }

    fn classify_header(&self, header: &str) -> HarmonyState {
        let channel = header.find(HARMONY_CHANNEL).and_then(|pos| {
            header[pos + HARMONY_CHANNEL.len()..]
                .split(|c: char| c.is_ascii_whitespace() || c == '<')
                .find(|s| !s.is_empty())
        });
        if self.parse_tools {
            if let Some(name) = header
                .split(|c: char| c.is_ascii_whitespace() || c == '<' || c == '>')
                .filter_map(|tok| tok.strip_prefix("to="))
                .map(|t| t.strip_prefix("functions.").unwrap_or(t))
                .find(|c| {
                    !c.is_empty()
                        && !matches!(*c, "assistant" | "commentary" | "analysis" | "final")
                })
            {
                return HarmonyState::InToolCall(name.to_owned());
            }
        }
        match channel {
            Some("analysis") => HarmonyState::InAnalysis,
            _ => HarmonyState::InFinal,
        }
    }

    fn step_header(&mut self, out: &mut ChatStreamOutput, flush: bool) -> bool {
        if let Some(msg_pos) = self.buf.find(HARMONY_MESSAGE) {
            let header = self.buf[..msg_pos].to_owned();
            self.buf.drain(..msg_pos + HARMONY_MESSAGE.len());
            self.state = self.classify_header(&header);
            return true;
        }
        if flush || self.buf.len() > MAX_HARMONY_HEADER_BYTES {
            out.push_text(&self.buf, false);
            self.buf.clear();
            self.state = HarmonyState::Idle;
        }
        false
    }

    fn step_idle(&mut self, out: &mut ChatStreamOutput, flush: bool) -> bool {
        if self.buf.starts_with(HARMONY_START) {
            self.buf.drain(..HARMONY_START.len());
            self.state = HarmonyState::Header;
            return true;
        }
        if self.buf.starts_with(HARMONY_CHANNEL) {
            self.state = HarmonyState::Header;
            return true;
        }
        if let Some(&tag) = HARMONY_END_TAGS.iter().find(|&&t| self.buf.starts_with(t)) {
            self.buf.drain(..tag.len());
            return true;
        }
        step_idle_text(&mut self.buf, HARMONY_IDLE_TAGS, out, flush)
    }

    fn finalize_tool_body(&mut self, fn_name: &str, raw_body: &str, out: &mut ChatStreamOutput) {
        let trimmed = raw_body.trim();
        let arguments = if trimmed.is_empty() {
            "{}".to_owned()
        } else if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
            val.to_string()
        } else {
            trimmed.to_owned()
        };
        out.tool_calls.push(ParsedToolCall {
            id: self.ids.next(),
            name: fn_name.to_owned(),
            arguments,
        });
    }

    fn step_tool_call(&mut self, out: &mut ChatStreamOutput, flush: bool, fn_name: &str) -> bool {
        if let Some((pos, tag_len)) = find_earliest_tag(&self.buf, HARMONY_END_TAGS) {
            let body = self.buf[..pos].to_owned();
            self.buf.drain(..pos + tag_len);
            self.state = HarmonyState::Idle;
            self.finalize_tool_body(fn_name, &body, out);
            return true;
        }
        if flush {
            let body = std::mem::take(&mut self.buf);
            self.state = HarmonyState::Idle;
            if !body.trim().is_empty() || !fn_name.is_empty() {
                self.finalize_tool_body(fn_name, &body, out);
            }
            return false;
        }
        if self.buf.len() > self.max_tool_bytes {
            out.push_text(&self.buf, false);
            self.buf.clear();
            self.state = HarmonyState::Idle;
        }
        false
    }
}

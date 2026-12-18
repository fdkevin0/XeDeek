//! Unified table-driven streaming delimiter-router separating reasoning, content, and tool calls
//! across ChatML (`<think>` / `<tool_call>`), Inkling-2-Mini (`<|message_model|>` /
//! `<|content_thinking|>` / `<|content_text|>` / `<|content_invoke_tool_json|>`), and OpenAI
//! Harmony (`<|start|>` / `<|channel|>` / `<|message|>` / `<|end|>` / `<|call|>` / `<|return|>`).

use serde_json::Value;

use crate::tokenizer::bpe::ChatTemplateStyle;
use crate::tokenizer::stream_parsers::{drain_until_tag_idx, find_earliest_tag_idx};
use crate::tokenizer::tool_call_parser::{
    try_parse_tool_call, CallIdGen, ParsedToolCall, DEFAULT_MAX_TOOL_CALL_BYTES,
};

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";

const MISTRAL5_THINK_OPEN: &str = "[THINK]";
const MISTRAL5_THINK_CLOSE: &str = "[/THINK]";
const MISTRAL5_TOOL_CALLS: &str = "[TOOL_CALLS]";
const MISTRAL5_ARGS: &str = "[ARGS]";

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamDialect {
    ChatMl,
    Inkling,
    Harmony,
    Mistral5,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum StreamMode {
    Idle,
    Header,
    Thinking,
    Content,
    ToolCall(String),
}

/// Dialect-aware streaming parser separating reasoning, content, and tool calls.
#[derive(Debug, Clone)]
pub struct ChatStreamParser {
    dialect: StreamDialect,
    mode: StreamMode,
    parse_tools: bool,
    strip_leading_nl_content: bool,
    strip_one_nl_reasoning: bool,
    buf: String,
    max_tool_bytes: usize,
    ids: CallIdGen,
}

impl ChatStreamParser {
    /// Creates a new [`ChatStreamParser`] for `style`.
    #[must_use]
    pub const fn new(
        style: ChatTemplateStyle,
        initially_in_think: bool,
        parse_tools: bool,
    ) -> Self {
        let (dialect, mode) = match style {
            ChatTemplateStyle::Inkling => (StreamDialect::Inkling, StreamMode::Idle),
            // Generation prompt ends with `<|start|>assistant`, so the first token begins the header.
            ChatTemplateStyle::Harmony => (StreamDialect::Harmony, StreamMode::Header),
            ChatTemplateStyle::Mistral5 => (
                StreamDialect::Mistral5,
                if initially_in_think {
                    StreamMode::Thinking
                } else {
                    StreamMode::Content
                },
            ),
            _ => (
                StreamDialect::ChatMl,
                if initially_in_think {
                    StreamMode::Thinking
                } else {
                    StreamMode::Content
                },
            ),
        };
        Self {
            dialect,
            mode,
            parse_tools,
            strip_leading_nl_content: false,
            strip_one_nl_reasoning: false,
            buf: String::new(),
            max_tool_bytes: DEFAULT_MAX_TOOL_CALL_BYTES,
            ids: CallIdGen::new(),
        }
    }

    /// Configures a deterministic call-ID prefix (`<prefix>_1`, `<prefix>_2`, ...).
    #[must_use]
    pub fn with_id_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.ids.set_prefix(prefix.into());
        self
    }

    /// Feeds an incremental decoded text chunk into the parser.
    #[must_use]
    pub fn push(&mut self, text: &str) -> ChatStreamOutput {
        self.buf.push_str(text);
        self.drain(false)
    }

    /// Flushes any buffered partial tags at end-of-stream.
    #[must_use]
    pub fn flush(&mut self) -> ChatStreamOutput {
        let mut out = self.drain(true);
        if self.dialect == StreamDialect::Harmony {
            if let StreamMode::ToolCall(fn_name) =
                std::mem::replace(&mut self.mode, StreamMode::Idle)
            {
                if !fn_name.is_empty() {
                    self.finalize_harmony_tool(&fn_name, "", &mut out);
                }
            }
        }
        out
    }

    fn drain(&mut self, flush: bool) -> ChatStreamOutput {
        let mut out = ChatStreamOutput::default();
        while !self.buf.is_empty() {
            let progressed = match self.mode {
                StreamMode::Idle => self.step_idle(&mut out, flush),
                StreamMode::Header => self.step_header(&mut out, flush),
                StreamMode::Thinking => self.step_thinking(&mut out, flush),
                StreamMode::Content => self.step_content(&mut out, flush),
                StreamMode::ToolCall(_) => self.step_tool_call(&mut out, flush),
            };
            if !progressed {
                break;
            }
        }
        out
    }

    fn step_thinking(&mut self, out: &mut ChatStreamOutput, flush: bool) -> bool {
        if self.dialect == StreamDialect::ChatMl && self.strip_one_nl_reasoning {
            let bytes = self.buf.as_bytes();
            if bytes[0] == b'\r' {
                if bytes.len() == 1 && !flush {
                    return false;
                }
                self.buf
                    .drain(..if bytes.get(1) == Some(&b'\n') { 2 } else { 1 });
            } else if bytes[0] == b'\n' {
                self.buf.drain(..1);
            }
            self.strip_one_nl_reasoning = false;
            if self.buf.is_empty() {
                return false;
            }
        }
        let end_tags: &[&str] = match self.dialect {
            StreamDialect::ChatMl => &[THINK_CLOSE],
            StreamDialect::Mistral5 => &[MISTRAL5_THINK_CLOSE],
            StreamDialect::Inkling => &[INKLING_END_MSG],
            StreamDialect::Harmony => HARMONY_END_TAGS,
        };
        let hit = drain_until_tag_idx(&mut self.buf, end_tags, flush, |s| out.push_text(s, true));
        if hit.is_some() {
            if matches!(
                self.dialect,
                StreamDialect::ChatMl | StreamDialect::Mistral5
            ) {
                self.mode = StreamMode::Content;
                self.strip_leading_nl_content = self.dialect == StreamDialect::ChatMl;
            } else {
                self.mode = StreamMode::Idle;
            }
            return true;
        }
        if flush
            && !matches!(
                self.dialect,
                StreamDialect::ChatMl | StreamDialect::Mistral5
            )
        {
            self.mode = StreamMode::Idle;
        }
        false
    }

    fn step_content(&mut self, out: &mut ChatStreamOutput, flush: bool) -> bool {
        if self.dialect == StreamDialect::Mistral5 {
            let tags: &[&str] = if self.parse_tools {
                &[MISTRAL5_THINK_OPEN, MISTRAL5_TOOL_CALLS]
            } else {
                &[MISTRAL5_THINK_OPEN]
            };
            if let Some(idx) =
                drain_until_tag_idx(&mut self.buf, tags, flush, |s| out.push_text(s, false))
            {
                if idx == 0 {
                    self.mode = StreamMode::Thinking;
                } else {
                    self.mode = StreamMode::ToolCall(String::new());
                }
                return true;
            }
            return false;
        }
        if self.dialect == StreamDialect::ChatMl {
            if self.strip_leading_nl_content {
                let skip = self
                    .buf
                    .bytes()
                    .take_while(|&b| b == b'\r' || b == b'\n')
                    .count();
                if skip > 0 {
                    self.buf.drain(..skip);
                }
                if self.buf.is_empty() {
                    return false;
                }
                self.strip_leading_nl_content = false;
            }
            let tags: &[&str] = if self.parse_tools {
                &[THINK_OPEN, TOOL_OPEN]
            } else {
                &[THINK_OPEN]
            };
            if let Some(idx) =
                drain_until_tag_idx(&mut self.buf, tags, flush, |s| out.push_text(s, false))
            {
                if idx == 0 {
                    self.mode = StreamMode::Thinking;
                    self.strip_one_nl_reasoning = true;
                } else {
                    self.mode = StreamMode::ToolCall(String::new());
                }
                return true;
            }
            return false;
        }
        let end_tags: &[&str] = match self.dialect {
            StreamDialect::Inkling => &[INKLING_END_MSG],
            StreamDialect::Harmony => HARMONY_END_TAGS,
            StreamDialect::ChatMl | StreamDialect::Mistral5 => unreachable!(),
        };
        let hit = drain_until_tag_idx(&mut self.buf, end_tags, flush, |s| out.push_text(s, false));
        if hit.is_some() || flush {
            self.mode = StreamMode::Idle;
        }
        hit.is_some()
    }

    fn match_inkling_content_tag(&mut self) -> Option<usize> {
        let tool_mode = if self.parse_tools {
            StreamMode::ToolCall(String::new())
        } else {
            StreamMode::Content
        };
        let table = [
            (INKLING_THINKING, StreamMode::Thinking),
            (INKLING_TEXT, StreamMode::Content),
            (INKLING_TOOL_ERR, StreamMode::Content),
            (INKLING_TOOL_TEXT, StreamMode::Content),
            (INKLING_TOOL_JSON, tool_mode),
        ];
        let (tag, next) = table.into_iter().find(|&(t, _)| self.buf.starts_with(t))?;
        self.mode = next;
        Some(tag.len())
    }

    fn step_idle(&mut self, out: &mut ChatStreamOutput, flush: bool) -> bool {
        let open_tags = match self.dialect {
            StreamDialect::Inkling => {
                let matched = [INKLING_END_MSG, INKLING_END_SAMPLING]
                    .into_iter()
                    .find(|&t| self.buf.starts_with(t))
                    .map(str::len)
                    .or_else(|| {
                        self.buf.starts_with(INKLING_MSG_MODEL).then(|| {
                            self.mode = StreamMode::Header;
                            INKLING_MSG_MODEL.len()
                        })
                    })
                    .or_else(|| self.match_inkling_content_tag());
                if let Some(len) = matched {
                    self.buf.drain(..len);
                    return true;
                }
                INKLING_OPEN_TAGS
            }
            StreamDialect::Harmony => {
                if self.buf.starts_with(HARMONY_START) {
                    self.buf.drain(..HARMONY_START.len());
                    self.mode = StreamMode::Header;
                    return true;
                }
                if self.buf.starts_with(HARMONY_CHANNEL) {
                    self.mode = StreamMode::Header;
                    return true;
                }
                if let Some(&tag) = HARMONY_END_TAGS.iter().find(|&&t| self.buf.starts_with(t)) {
                    self.buf.drain(..tag.len());
                    return true;
                }
                HARMONY_IDLE_TAGS
            }
            StreamDialect::ChatMl | StreamDialect::Mistral5 => return false,
        };
        if !flush && is_prefix_of_any(&self.buf, open_tags) {
            return false;
        }
        if let Some(lt_pos) = self.buf.find('<') {
            let take = if lt_pos > 0 { lt_pos } else { 1 };
            out.push_text(&self.buf[..take], false);
            self.buf.drain(..take);
            return true;
        }
        out.push_text(&self.buf, false);
        self.buf.clear();
        false
    }

    fn step_header(&mut self, out: &mut ChatStreamOutput, flush: bool) -> bool {
        match self.dialect {
            StreamDialect::Inkling => {
                if let Some(lt_pos) = self.buf.find('<') {
                    self.buf.drain(..lt_pos);
                    if let Some(len) = self.match_inkling_content_tag() {
                        self.buf.drain(..len);
                        return true;
                    }
                    if !flush && is_prefix_of_any(&self.buf, INKLING_CONTENT_TAGS) {
                        return false;
                    }
                    self.mode = StreamMode::Idle;
                    return true;
                }
                if flush || self.buf.len() > MAX_INKLING_HEADER_NAME_BYTES {
                    return self.flush_to_idle(out);
                }
                false
            }
            StreamDialect::Harmony => {
                if let Some(msg_pos) = self.buf.find(HARMONY_MESSAGE) {
                    let header = self.buf[..msg_pos].to_owned();
                    self.buf.drain(..msg_pos + HARMONY_MESSAGE.len());
                    self.mode = self.classify_harmony_header(&header);
                    return true;
                }
                if flush || self.buf.len() > MAX_HARMONY_HEADER_BYTES {
                    return self.flush_to_idle(out);
                }
                false
            }
            StreamDialect::ChatMl | StreamDialect::Mistral5 => false,
        }
    }

    fn classify_harmony_header(&self, header: &str) -> StreamMode {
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
                return StreamMode::ToolCall(name.to_owned());
            }
        }
        match channel {
            Some("analysis") => StreamMode::Thinking,
            _ => StreamMode::Content,
        }
    }

    fn step_tool_call(&mut self, out: &mut ChatStreamOutput, flush: bool) -> bool {
        if self.dialect == StreamDialect::Mistral5 {
            if let Some((pos, _, tag_len)) =
                find_earliest_tag_idx(&self.buf, &[MISTRAL5_TOOL_CALLS])
            {
                let body = self.buf[..pos].to_owned();
                self.buf.drain(..pos + tag_len);
                self.emit_mistral5_tool_call(&body, out);
                return true;
            }
            if flush || self.buf.len() > self.max_tool_bytes {
                let body = std::mem::take(&mut self.buf);
                self.mode = StreamMode::Content;
                self.emit_mistral5_tool_call(&body, out);
            }
            return false;
        }
        let end_tags: &[&str] = match self.dialect {
            StreamDialect::ChatMl => &[TOOL_CLOSE],
            StreamDialect::Inkling => &[INKLING_END_MSG],
            StreamDialect::Harmony => HARMONY_END_TAGS,
            StreamDialect::Mistral5 => unreachable!(),
        };
        if let Some((pos, _, tag_len)) = find_earliest_tag_idx(&self.buf, end_tags) {
            let body = self.buf[..pos].to_owned();
            self.buf.drain(..pos + tag_len);
            let prev = std::mem::replace(
                &mut self.mode,
                if self.dialect == StreamDialect::ChatMl {
                    StreamMode::Content
                } else {
                    StreamMode::Idle
                },
            );
            match self.dialect {
                StreamDialect::ChatMl => {
                    let mut next_id = || self.ids.next();
                    if let Some(call) = try_parse_tool_call(&body, &mut next_id) {
                        out.tool_calls.push(call);
                        out.raw_content.push_str(TOOL_OPEN);
                        out.raw_content.push_str(&body);
                        out.raw_content.push_str(TOOL_CLOSE);
                    } else {
                        out.push_text(TOOL_OPEN, false);
                        out.push_text(&body, false);
                        out.push_text(TOOL_CLOSE, false);
                    }
                }
                StreamDialect::Inkling => {
                    if let Some(call) = self.try_parse_inkling_tool_json(&body) {
                        out.tool_calls.push(call);
                    } else {
                        out.push_text(&body, false);
                    }
                }
                StreamDialect::Harmony => {
                    if let StreamMode::ToolCall(fn_name) = prev {
                        self.finalize_harmony_tool(&fn_name, &body, out);
                    }
                }
                StreamDialect::Mistral5 => unreachable!(),
            }
            return true;
        }
        if flush || self.buf.len() > self.max_tool_bytes {
            let body = std::mem::take(&mut self.buf);
            let prev = std::mem::replace(
                &mut self.mode,
                if self.dialect == StreamDialect::ChatMl {
                    StreamMode::Content
                } else {
                    StreamMode::Idle
                },
            );
            match self.dialect {
                StreamDialect::ChatMl => {
                    out.push_text(TOOL_OPEN, false);
                    out.push_text(&body, false);
                }
                StreamDialect::Inkling => out.push_text(&body, false),
                StreamDialect::Harmony => {
                    if flush {
                        if let StreamMode::ToolCall(fn_name) = prev {
                            if !body.trim().is_empty() || !fn_name.is_empty() {
                                self.finalize_harmony_tool(&fn_name, &body, out);
                            }
                        }
                    } else {
                        out.push_text(&body, false);
                    }
                }
                StreamDialect::Mistral5 => unreachable!(),
            }
        }
        false
    }

    fn emit_mistral5_tool_call(&mut self, body: &str, out: &mut ChatStreamOutput) {
        if let Some((name, raw_args)) = body.split_once(MISTRAL5_ARGS) {
            let name = name.trim();
            if !name.is_empty() {
                let trimmed = raw_args.trim();
                let arguments = if trimmed.is_empty() {
                    "{}".to_owned()
                } else if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
                    val.to_string()
                } else {
                    trimmed.to_owned()
                };
                out.tool_calls.push(ParsedToolCall {
                    id: self.ids.next(),
                    name: name.to_owned(),
                    arguments,
                });
                out.raw_content.push_str(MISTRAL5_TOOL_CALLS);
                out.raw_content.push_str(body);
                return;
            }
        }
        out.push_text(MISTRAL5_TOOL_CALLS, false);
        out.push_text(body, false);
    }

    fn flush_to_idle(&mut self, out: &mut ChatStreamOutput) -> bool {
        out.push_text(&self.buf, false);
        self.buf.clear();
        self.mode = StreamMode::Idle;
        false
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

    fn finalize_harmony_tool(&mut self, fn_name: &str, raw_body: &str, out: &mut ChatStreamOutput) {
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
}

fn is_prefix_of_any(s: &str, tags: &[&str]) -> bool {
    tags.iter().any(|tag| tag.starts_with(s))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_stream_parser_caps_unclosed_tool_call_buffer() {
        let mut capped = ChatStreamParser::new(ChatTemplateStyle::Qwen3, false, true);
        capped.max_tool_bytes = 16;
        let o_open = capped.push("hi <tool_call>0123456789");
        assert_eq!(o_open.content, "hi ");
        assert_eq!(o_open.tool_calls, []);
        let o_overflow = capped.push("abcdefg");
        assert_eq!(o_overflow.content, "<tool_call>0123456789abcdefg");
        assert_eq!(o_overflow.tool_calls, []);
        let o_next = capped.push("<tool_call>{\"name\":\"ok\",\"arguments\":{}}</tool_call>");
        assert_eq!(o_next.tool_calls.len(), 1);
        assert_eq!(o_next.tool_calls[0].name, "ok");
    }
}

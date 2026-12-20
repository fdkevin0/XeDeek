use super::super::stream_parsers::{drain_until_tag, first_tag};
use super::super::tool_call_parser::DEFAULT_MAX_TOOL_CALL_BYTES;
use super::harmony::{
    HARMONY_CHANNEL, HARMONY_END_TAGS, HARMONY_IDLE_TAGS, HARMONY_MESSAGE, HARMONY_START,
    MAX_HARMONY_HEADER_BYTES,
};
use super::inkling::{INKLING_END_MSG, INKLING_OPEN_TAGS, MAX_INKLING_HEADER_NAME_BYTES};
use super::mistral5::{MISTRAL5_THINK_CLOSE, MISTRAL5_THINK_OPEN, MISTRAL5_TOOL_CALLS};
use super::{
    ChatProtocol, ChatStreamOutput, ChatStreamParser, StreamDialect, StreamMode, ToolCallParser,
};
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";

impl ChatStreamParser {
    /// Creates a new [`ChatStreamParser`] for `style`.
    #[must_use]
    pub fn new(style: ChatProtocol, initially_in_think: bool, parse_tools: bool) -> Self {
        let initial = if initially_in_think {
            StreamMode::Thinking
        } else {
            StreamMode::Content
        };
        let (dialect, mode) = match style {
            ChatProtocol::Inkling => (StreamDialect::Inkling, StreamMode::Idle),
            // The Harmony prompt ends inside the assistant header.
            ChatProtocol::Harmony => (StreamDialect::Harmony, StreamMode::Header),
            ChatProtocol::Mistral5 => (StreamDialect::Mistral5, initial),
            _ => (StreamDialect::ChatMl, initial),
        };
        Self {
            qwen4: (style == ChatProtocol::Qwen4)
                .then(|| Box::new(super::qwen4::Output::default())),
            dialect,
            mode,
            parse_tools,
            buf: String::new(),
            max_tool_bytes: DEFAULT_MAX_TOOL_CALL_BYTES,
            calls: ToolCallParser::default(),
        }
    }

    /// Configures a deterministic call-ID prefix (`<prefix>_1`, `<prefix>_2`, ...).
    #[must_use]
    pub fn with_id_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.calls.set_prefix(prefix.into());
        self
    }

    /// Identify native control IDs before any text passes through stop-string holdback.
    pub fn decode(
        &mut self,
        detok: &mut crate::tokenizer::IncrementalDetokenizer<'_>,
        ids: &[i32],
    ) -> Result<String, crate::tokenizer::TokenizerError> {
        match &mut self.qwen4 {
            Some(state) => state.decode(detok, ids),
            None => detok.push(ids),
        }
    }

    /// Feeds an incremental decoded text chunk into the parser.
    #[must_use]
    pub fn push(&mut self, text: &str) -> ChatStreamOutput {
        if let Some(state) = &mut self.qwen4 {
            return state.push(
                text,
                &mut self.mode,
                self.parse_tools,
                &mut self.calls,
                self.max_tool_bytes,
            );
        }
        self.buf.push_str(text);
        self.drain(false)
    }

    /// Flushes any buffered partial tags at end-of-stream.
    #[must_use]
    pub fn flush(&mut self) -> ChatStreamOutput {
        if let Some(state) = &mut self.qwen4 {
            return state.finish();
        }
        let mut out = self.drain(true);
        if self.dialect == StreamDialect::Harmony {
            if let StreamMode::ToolCall(fn_name) =
                std::mem::replace(&mut self.mode, StreamMode::Idle)
            {
                if !fn_name.is_empty() {
                    out.tool_calls.push(self.calls.named_call(&fn_name, ""));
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
                StreamMode::BeforeThinking => {
                    // A CRLF after the ChatML start tag may straddle two chunks.
                    if self.buf == "\r" && !flush {
                        break;
                    }
                    if let Some(nl) = ["\r\n", "\r", "\n"]
                        .iter()
                        .find(|nl| self.buf.starts_with(**nl))
                    {
                        self.buf.drain(..nl.len());
                    }
                    self.mode = StreamMode::Thinking;
                    true
                }
                StreamMode::BeforeContent => {
                    let rest = self.buf.trim_start_matches(['\r', '\n']);
                    self.buf.drain(..self.buf.len() - rest.len());
                    if !self.buf.is_empty() {
                        self.mode = StreamMode::Content;
                    }
                    true
                }
                StreamMode::Thinking | StreamMode::Content => self.step_text(&mut out, flush),
                StreamMode::ToolCall(_) => self.step_tool_call(&mut out, flush),
            };
            if !progressed {
                break;
            }
        }
        out
    }

    fn step_text(&mut self, out: &mut ChatStreamOutput, flush: bool) -> bool {
        use StreamDialect::{ChatMl, Harmony, Inkling, Mistral5};
        let thinking = self.mode == StreamMode::Thinking;
        let tags: &[&str] = match (self.dialect, thinking) {
            (Inkling, _) => &[INKLING_END_MSG],
            (Harmony, _) => HARMONY_END_TAGS,
            (ChatMl, true) => &[THINK_CLOSE],
            (Mistral5, true) => &[MISTRAL5_THINK_CLOSE],
            (ChatMl, false) if self.parse_tools => &[THINK_OPEN, TOOL_OPEN],
            (Mistral5, false) if self.parse_tools => &[MISTRAL5_THINK_OPEN, MISTRAL5_TOOL_CALLS],
            (ChatMl, false) => &[THINK_OPEN],
            (Mistral5, false) => &[MISTRAL5_THINK_OPEN],
        };
        let hit = drain_until_tag(&mut self.buf, tags, flush, |s| out.push_text(s, thinking));
        self.mode = match hit {
            Some(THINK_OPEN) => StreamMode::BeforeThinking,
            Some(THINK_CLOSE) => StreamMode::BeforeContent,
            Some(MISTRAL5_THINK_OPEN) => StreamMode::Thinking,
            Some(MISTRAL5_THINK_CLOSE) => StreamMode::Content,
            Some(TOOL_OPEN | MISTRAL5_TOOL_CALLS) => StreamMode::ToolCall(String::new()),
            Some(_) => StreamMode::Idle,
            None if flush && matches!(self.dialect, Inkling | Harmony) => StreamMode::Idle,
            None => return false,
        };
        hit.is_some()
    }

    fn step_idle(&mut self, out: &mut ChatStreamOutput, flush: bool) -> bool {
        let tags = match self.dialect {
            StreamDialect::Inkling => INKLING_OPEN_TAGS,
            StreamDialect::Harmony => HARMONY_IDLE_TAGS,
            _ => return false,
        };
        if let Some(&tag) = tags.iter().find(|&&tag| self.buf.starts_with(tag)) {
            self.mode = match tag {
                HARMONY_START | HARMONY_CHANNEL => StreamMode::Header,
                _ if self.dialect == StreamDialect::Inkling => self.inkling_channel(tag),
                _ => StreamMode::Idle,
            };
            // The channel marker is itself part of the Harmony header.
            if tag != HARMONY_CHANNEL {
                self.buf.drain(..tag.len());
            }
            return true;
        }
        if !flush && tags.iter().any(|tag| tag.starts_with(&self.buf)) {
            return false;
        }
        let take = self.buf.find('<').unwrap_or(self.buf.len()).max(1);
        out.push_text(&self.buf[..take], false);
        self.buf.drain(..take);
        true
    }

    fn step_header(&mut self, out: &mut ChatStreamOutput, flush: bool) -> bool {
        let limit = match self.dialect {
            StreamDialect::Inkling => {
                if let Some(pos) = self.buf.find('<') {
                    self.buf.drain(..pos);
                    self.mode = StreamMode::Idle;
                    return true;
                }
                MAX_INKLING_HEADER_NAME_BYTES
            }
            StreamDialect::Harmony => {
                if let Some(pos) = self.buf.find(HARMONY_MESSAGE) {
                    self.mode = self.classify_harmony_header(&self.buf[..pos]);
                    self.buf.drain(..pos + HARMONY_MESSAGE.len());
                    return true;
                }
                MAX_HARMONY_HEADER_BYTES
            }
            _ => return false,
        };
        if flush || self.buf.len() > limit {
            out.push_text(&self.buf, false);
            self.buf.clear();
            self.mode = StreamMode::Idle;
        }
        false
    }

    fn step_tool_call(&mut self, out: &mut ChatStreamOutput, flush: bool) -> bool {
        use StreamDialect::{ChatMl, Harmony, Inkling, Mistral5};
        let tags: &[&str] = match self.dialect {
            ChatMl => &[TOOL_CLOSE],
            Inkling => &[INKLING_END_MSG],
            Harmony => HARMONY_END_TAGS,
            Mistral5 => &[MISTRAL5_TOOL_CALLS],
        };
        let end = first_tag(&self.buf, tags);
        let body = match end {
            Some((pos, tag)) => {
                let body = self.buf[..pos].to_owned();
                self.buf.drain(..pos + tag.len());
                body
            }
            None if flush || self.buf.len() > self.max_tool_bytes => std::mem::take(&mut self.buf),
            None => return false,
        };
        let next = match self.dialect {
            // In Mistral the delimiter also opens the next call.
            Mistral5 if end.is_some() => StreamMode::ToolCall(String::new()),
            Mistral5 | ChatMl => StreamMode::Content,
            Harmony | Inkling => StreamMode::Idle,
        };
        let StreamMode::ToolCall(name) = std::mem::replace(&mut self.mode, next) else {
            unreachable!()
        };
        match self.dialect {
            Mistral5 => self.emit_mistral5_tool_call(&body, out),
            Harmony if flush || end.is_some() => {
                out.tool_calls.push(self.calls.named_call(&name, &body));
            }
            Inkling if end.is_some() => match self.calls.json_call(&body, &["args", "arguments"]) {
                Some(call) => out.tool_calls.push(call),
                None => out.push_text(&body, false),
            },
            ChatMl if end.is_some() => {
                out.inline_call(
                    self.calls.chatml_call(&body),
                    &[TOOL_OPEN, &body, TOOL_CLOSE],
                );
            }
            ChatMl => out.inline_call(None, &[TOOL_OPEN, &body]),
            _ => out.push_text(&body, false),
        }
        end.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_stream_parser_caps_unclosed_tool_call_buffer() {
        let mut capped = ChatStreamParser::new(ChatProtocol::Jinja, false, true);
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

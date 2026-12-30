use super::super::stream_parsers::{drain_until_tag, first_tag};
use super::super::tool_call_parser::DEFAULT_MAX_TOOL_CALL_BYTES;
use super::spec::{self, FramedKind, StreamKind, HARMONY_TAGS, INKLING_TAGS};
use super::{ChatProtocol, ChatStreamOutput, ChatStreamParser, StreamMode, ToolCallParser};

const INKLING_END_MSG: &str = "<|end_message|>";
const HARMONY_CHANNEL: &str = "<|channel|>";
const HARMONY_END_TAGS: &[&str] = HARMONY_TAGS.split_at(4).1;
const HARMONY_IDLE_TAGS: &[&str] = &[
    "<|start|>",
    HARMONY_CHANNEL,
    "<|end|>",
    "<|call|>",
    "<|return|>",
];

impl ChatStreamParser {
    /// Creates a new [`ChatStreamParser`] for `style`.
    #[must_use]
    pub fn new(style: ChatProtocol, initially_in_think: bool, parse_tools: bool) -> Self {
        let stream = &spec::spec(style).stream;
        let mode = match *stream {
            StreamKind::Framed(FramedKind::Inkling) => StreamMode::Idle,
            // The Harmony prompt ends inside the assistant header.
            StreamKind::Framed(FramedKind::Harmony) => StreamMode::Header,
            _ if initially_in_think => StreamMode::Thinking,
            _ => StreamMode::Content,
        };
        Self {
            qwen4: matches!(*stream, StreamKind::TokenAnchoredXml)
                .then(|| Box::new(super::qwen4::Output::default())),
            stream,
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
        match *self.stream {
            StreamKind::Framed(FramedKind::Harmony) => {
                if let StreamMode::ToolCall(name) =
                    std::mem::replace(&mut self.mode, StreamMode::Idle)
                {
                    if !name.is_empty() {
                        out.tool_calls.push(self.calls.named_call(&name, ""));
                    }
                }
            }
            StreamKind::Delimited(d) if matches!(self.mode, StreamMode::ToolCall(_)) => {
                let StreamMode::ToolCall(open) =
                    std::mem::replace(&mut self.mode, StreamMode::Content)
                else {
                    unreachable!()
                };
                let tag = if open.is_empty() {
                    d.tool.0
                } else {
                    open.as_str()
                };
                out.inline_call(None, &[tag]);
            }
            StreamKind::Framed(FramedKind::Inkling)
                if matches!(self.mode, StreamMode::ToolCall(_)) =>
            {
                self.mode = StreamMode::Idle;
            }
            _ => {}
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
                        .into_iter()
                        .find(|n| self.buf.starts_with(n))
                    {
                        self.buf.drain(..nl.len());
                    }
                    self.mode = StreamMode::Thinking;
                    true
                }
                StreamMode::BeforeContent => {
                    let drop = self.buf.len() - self.buf.trim_start_matches(['\r', '\n']).len();
                    self.buf.drain(..drop);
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
        let thinking = self.mode == StreamMode::Thinking;
        let tags: &[&str] = match *self.stream {
            StreamKind::Delimited(d) if thinking => &[d.think.1],
            StreamKind::Delimited(d) if self.parse_tools => match d.alt_tool {
                Some((alt_open, _)) => &[d.think.0, d.tool.0, alt_open],
                None => &[d.think.0, d.tool.0],
            },
            StreamKind::Delimited(d) => &[d.think.0],
            StreamKind::Framed(FramedKind::Inkling) => &[INKLING_END_MSG],
            StreamKind::Framed(FramedKind::Harmony) => HARMONY_END_TAGS,
            StreamKind::TokenAnchoredXml => return false,
        };
        let hit = drain_until_tag(&mut self.buf, tags, flush, |s| out.push_text(s, thinking));
        self.mode = match (*self.stream, hit) {
            (StreamKind::Delimited(d), Some(t)) => {
                let (open, close) = if d.trim_newlines_after_think {
                    (StreamMode::BeforeThinking, StreamMode::BeforeContent)
                } else {
                    (StreamMode::Thinking, StreamMode::Content)
                };
                if t == d.think.0 {
                    open
                } else if t == d.think.1 {
                    close
                } else {
                    StreamMode::ToolCall(t.to_owned())
                }
            }
            (StreamKind::Framed(_), Some(_)) => StreamMode::Idle,
            (StreamKind::Framed(_), None) if flush => StreamMode::Idle,
            _ => return false,
        };
        hit.is_some()
    }

    fn step_idle(&mut self, out: &mut ChatStreamOutput, flush: bool) -> bool {
        let StreamKind::Framed(kind) = *self.stream else {
            return false;
        };
        let tags = match kind {
            FramedKind::Inkling => INKLING_TAGS,
            FramedKind::Harmony => HARMONY_IDLE_TAGS,
        };
        if let Some(&tag) = tags.iter().find(|&&tag| self.buf.starts_with(tag)) {
            self.mode = match (kind, tag) {
                (FramedKind::Inkling, "<|message_model|>")
                | (FramedKind::Harmony, "<|start|>" | HARMONY_CHANNEL) => StreamMode::Header,
                (FramedKind::Inkling, "<|content_thinking|>") => StreamMode::Thinking,
                (FramedKind::Inkling, INKLING_END_MSG | "<|content_model_end_sampling|>")
                | (FramedKind::Harmony, _) => StreamMode::Idle,
                (FramedKind::Inkling, "<|content_invoke_tool_json|>") if self.parse_tools => {
                    StreamMode::ToolCall(String::new())
                }
                (FramedKind::Inkling, _) => StreamMode::Content,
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
        let (delim, limit, is_harmony) = match *self.stream {
            StreamKind::Framed(FramedKind::Inkling) => ("<", 256, false),
            StreamKind::Framed(FramedKind::Harmony) => ("<|message|>", 512, true),
            _ => return false,
        };
        if let Some(pos) = self.buf.find(delim) {
            self.mode = if is_harmony {
                self.classify_harmony_header(&self.buf[..pos])
            } else {
                StreamMode::Idle
            };
            self.buf
                .drain(..pos + if is_harmony { delim.len() } else { 0 });
            return true;
        }
        if flush || self.buf.len() > limit {
            out.push_text(&self.buf, false);
            self.buf.clear();
            self.mode = StreamMode::Idle;
        }
        false
    }

    fn step_tool_call(&mut self, out: &mut ChatStreamOutput, flush: bool) -> bool {
        let delim = match (*self.stream, &self.mode) {
            (StreamKind::Delimited(d), StreamMode::ToolCall(open)) => match d.alt_tool {
                Some(alt) if open == alt.0 => Some((alt, true)),
                _ => Some((d.tool, false)),
            },
            _ => None,
        };
        let tags: &[&str] = match *self.stream {
            StreamKind::Delimited(_) => &[delim.expect("delimited tool pair").0 .1],
            StreamKind::Framed(FramedKind::Inkling) => &[INKLING_END_MSG],
            StreamKind::Framed(FramedKind::Harmony) => HARMONY_END_TAGS,
            StreamKind::TokenAnchoredXml => return false,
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
        let is_alt = delim.is_some_and(|(_, alt)| alt);
        let next = match *self.stream {
            // In Mistral the delimiter also opens the next call.
            StreamKind::Delimited(d) if d.tool_reopens_next && end.is_some() && !is_alt => {
                StreamMode::ToolCall(d.tool.0.to_owned())
            }
            StreamKind::Delimited(_) => StreamMode::Content,
            _ => StreamMode::Idle,
        };
        let StreamMode::ToolCall(name) = std::mem::replace(&mut self.mode, next) else {
            unreachable!()
        };
        match (*self.stream, end.is_some()) {
            (StreamKind::Delimited(d), closed) if d.args_sep.is_some() => {
                let call = (closed || flush)
                    .then(|| body.split_once(d.args_sep.unwrap_or_default()))
                    .flatten()
                    .and_then(|(n, args)| self.calls.mistral_call(n, args));
                out.inline_call(call, &[d.tool.0, &body]);
            }
            (StreamKind::Delimited(_), true) => {
                let (pair, alt) = delim.expect("delimited tool pair");
                let call = if alt {
                    self.calls.attr_xml_call(&body)
                } else {
                    self.calls.chatml_call(&body)
                };
                out.inline_call(call, &[pair.0, &body, pair.1]);
            }
            (StreamKind::Delimited(_), false) => {
                let (pair, _) = delim.expect("delimited tool pair");
                out.inline_call(None, &[pair.0, &body]);
            }
            (StreamKind::Framed(FramedKind::Harmony), closed) if flush || closed => {
                out.tool_calls.push(self.calls.named_call(&name, &body));
            }
            (StreamKind::Framed(FramedKind::Inkling), true) => {
                match self.calls.json_call(&body, &["args", "arguments"]) {
                    Some(call) => out.tool_calls.push(call),
                    None => out.push_text(&body, false),
                }
            }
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

    #[test]
    fn jinja_stream_parser_extracts_minicpm5_attr_xml_tool_calls() {
        let mut p = ChatStreamParser::new(ChatProtocol::Jinja, true, true).with_id_prefix("cpm");
        let o1 = p.push("plan</think>\n\n<function name=\"get_vault_passcode\"><param ");
        assert_eq!(o1.reasoning, "plan");
        assert_eq!(o1.content, "");
        assert_eq!(o1.tool_calls, []);
        let o2 = p.push("name=\"sector\">7</param><param name=\"note\"><![CDATA[a < b & c]]></param></function> done");
        let o3 = p.flush();
        assert_eq!(o2.tool_calls.len(), 1);
        assert_eq!(o2.tool_calls[0].id, "cpm_1");
        assert_eq!(o2.tool_calls[0].name, "get_vault_passcode");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&o2.tool_calls[0].arguments).unwrap(),
            serde_json::json!({"sector": 7, "note": "a < b & c"})
        );
        assert_eq!(format!("{}{}", o2.content, o3.content), " done");
    }
}

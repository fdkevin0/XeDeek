pub(super) mod encoder;
use super::{ChatStreamParser, StreamMode};
pub(crate) const STOPS: &[&str] = &["<|call|>", "<|endoftext|>"];
pub(crate) const PRESERVED: &[&str] = &[
    "<|start|>",
    "<|end|>",
    "<|channel|>",
    "<|message|>",
    "<|constrain|>",
    "<|call|>",
];
pub(super) const HARMONY_START: &str = "<|start|>";
pub(super) const HARMONY_END: &str = "<|end|>";
pub(super) const HARMONY_CHANNEL: &str = "<|channel|>";
pub(super) const HARMONY_MESSAGE: &str = "<|message|>";
pub(super) const HARMONY_CALL: &str = "<|call|>";
pub(super) const HARMONY_RETURN: &str = "<|return|>";

pub(super) const HARMONY_END_TAGS: &[&str] = &[HARMONY_END, HARMONY_CALL, HARMONY_RETURN];
pub(super) const HARMONY_IDLE_TAGS: &[&str] = &[
    HARMONY_START,
    HARMONY_CHANNEL,
    HARMONY_END,
    HARMONY_CALL,
    HARMONY_RETURN,
];
pub(super) const MAX_HARMONY_HEADER_BYTES: usize = 512;

impl ChatStreamParser {
    pub(super) fn classify_harmony_header(&self, header: &str) -> StreamMode {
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
}

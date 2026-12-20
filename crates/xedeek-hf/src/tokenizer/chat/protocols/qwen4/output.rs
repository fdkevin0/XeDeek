use super::super::{ChatStreamOutput, Result, StreamMode, ToolCallParser};
use crate::tokenizer::IncrementalDetokenizer;
use std::collections::VecDeque;

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";

/// Stop strings can delay or split decoded bytes across batches. Keep the
/// original control boundaries until those bytes actually reach the parser.
#[derive(Debug, Default, Clone)]
pub(in crate::tokenizer::chat::protocols) struct Output {
    controls: Vec<(i32, &'static str)>,
    pending: VecDeque<(usize, &'static str)>,
    decoded: usize,
    consumed: usize,
    tool: Option<String>,
}

impl Output {
    pub(in crate::tokenizer::chat::protocols) fn decode(
        &mut self,
        detok: &mut IncrementalDetokenizer<'_>,
        ids: &[i32],
    ) -> Result<String> {
        if self.controls.is_empty() {
            for marker in ["<think>", "</think>", OPEN, CLOSE] {
                if let Some(id) = detok.token_id(marker) {
                    self.controls.push((id, marker));
                }
            }
        }
        let mut delta = String::new();
        let mut start = 0;
        for (i, id) in ids.iter().enumerate() {
            if let Some(&(_, tag)) = self.controls.iter().find(|(control, _)| control == id) {
                delta.push_str(&detok.push(&ids[start..i])?);
                delta.push_str(&detok.control_boundary(*id)?);
                self.pending.push_back((self.decoded + delta.len(), tag));
                delta.push_str(tag);
                start = i + 1;
            }
        }
        delta.push_str(&detok.push(&ids[start..])?);
        self.decoded += delta.len();
        Ok(delta)
    }

    pub(in crate::tokenizer::chat::protocols) fn push(
        &mut self,
        mut text: &str,
        mode: &mut StreamMode,
        tools: bool,
        calls: &mut ToolCallParser,
        limit: usize,
    ) -> ChatStreamOutput {
        let mut out = ChatStreamOutput::default();
        while !text.is_empty() {
            let len = self.pending.front().map_or(text.len(), |(at, _)| {
                at.saturating_sub(self.consumed).min(text.len())
            });
            if len > 0 {
                let piece = &text[..len];
                if let Some(body) = &mut self.tool {
                    body.push_str(piece);
                    if body.len() > limit {
                        self.literal_tool(&mut out);
                    }
                } else {
                    out.push_text(piece, *mode == StreamMode::Thinking);
                }
                self.consumed += len;
                text = &text[len..];
                continue;
            }
            let (at, tag) = self.pending[0];
            let remaining = at + tag.len() - self.consumed;
            self.consumed += remaining.min(text.len());
            if text.len() < remaining {
                break;
            }
            text = &text[remaining..];
            self.pending.pop_front();
            if let Some(body) = &mut self.tool {
                if tag == CLOSE {
                    out.inline_call(calls.xml_call(body), &[OPEN, body, CLOSE]);
                    self.tool = None;
                } else {
                    body.push_str(tag);
                }
                continue;
            }
            match tag {
                "<think>" => *mode = StreamMode::Thinking,
                "</think>" => *mode = StreamMode::Content,
                OPEN if tools && *mode == StreamMode::Content => self.tool = Some(String::new()),
                _ => out.push_text(tag, *mode == StreamMode::Thinking),
            }
        }
        out
    }

    fn literal_tool(&mut self, out: &mut ChatStreamOutput) {
        if let Some(body) = self.tool.take() {
            out.push_text(OPEN, false);
            out.push_text(&body, false);
        }
    }

    pub(in crate::tokenizer::chat::protocols) fn finish(&mut self) -> ChatStreamOutput {
        let mut out = ChatStreamOutput::default();
        self.literal_tool(&mut out);
        out
    }
}

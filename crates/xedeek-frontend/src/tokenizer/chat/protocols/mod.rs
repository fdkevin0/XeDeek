//! Native prompt construction and streaming state shared by the protocol modules.
mod harmony;
mod mistral5;
pub(super) mod qwen4;
pub(super) mod spec;
mod stream;
pub(super) mod template;
mod tool_grammar;

pub use tool_grammar::{build_tool_grammar, ToolSpec};

use super::message::{
    hash_chat_turn_fnv1a, trim_ws, AssistantTokenLookup, ChatMessage, ChatRequest, EncodedPrompt,
};
use super::tool_call_parser::{ParsedToolCall, ToolCallParser};
use crate::tokenizer::{BpeTokenizer, TokenizerError};
use serde_json::Value;
use spec::{EncodingSpec, NativeEncoder, StreamKind};
use xedeek_core::model_registry::ChatProtocol;

type Result<T> = std::result::Result<T, TokenizerError>;

struct Writer<'a, 'b> {
    tok: &'a BpeTokenizer,
    messages: &'a [ChatMessage],
    tools: &'a [Value],
    lookup: Option<AssistantTokenLookup<'b>>,
    out: EncodedPrompt,
}
impl Writer<'_, '_> {
    fn control(&mut self, text: &str) -> Result<()> {
        self.out.token_ids.extend(self.tok.encode(text)?);
        Ok(())
    }
    fn data(&mut self, text: &str) -> Result<()> {
        self.out.token_ids.extend(self.tok.encode_ordinary(text)?);
        Ok(())
    }
    fn mark(&mut self, i: usize) {
        self.out.mark(
            i,
            &self.messages[i],
            self.messages.len(),
            self.out.token_ids.len(),
        );
    }
    fn assistant(&mut self, i: usize, text: &str) -> Result<()> {
        let m = &self.messages[i];
        if let Some(lookup) = self.lookup.as_deref_mut() {
            let prev = i.checked_sub(1).map_or(0, |p| {
                hash_chat_turn_fnv1a(&self.messages[p].role, &self.messages[p].text())
            });
            if let Some(entry) =
                lookup(prev, text, trim_ws(&m.reasoning_content)).filter(|e| e.text() == text)
            {
                self.out.token_ids.extend(entry.into_tokens());
                self.out.splice_hits += 1;
                return Ok(());
            }
        }
        self.data(text)
    }
}

pub(super) fn encode(
    protocol: ChatProtocol,
    tok: &BpeTokenizer,
    request: &ChatRequest,
    thinking: bool,
    lookup: Option<AssistantTokenLookup<'_>>,
) -> Result<EncodedPrompt> {
    let tools = request.tools.as_deref().unwrap_or_default();
    let mut w = Writer {
        tok,
        messages: &request.messages,
        tools,
        lookup,
        out: EncodedPrompt::default(),
    };
    let explicit_effort = request
        .kwargs
        .get("reasoning_effort")
        .filter(|e| !e.is_null())
        .map(|e| {
            e.as_str()
                .ok_or_else(|| TokenizerError::Chat("reasoning_effort must be a string".into()))
        })
        .transpose()?;
    let EncodingSpec::Native(encoder, effort_off, effort_on) = spec::spec(protocol).encoding else {
        unreachable!("template protocols are compiled at load")
    };
    let effort = explicit_effort.unwrap_or(if thinking { effort_on } else { effort_off });
    match encoder {
        NativeEncoder::Qwen4 => qwen4::encode(&mut w, &request.kwargs, effort)?,
        NativeEncoder::Mistral5 => mistral5::encode(&mut w, effort)?,
        NativeEncoder::Harmony => harmony::encode(&mut w, effort)?,
    }
    Ok(w.out)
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

impl ChatStreamOutput {
    // Inline calls remain in the raw transcript. Only unparsed markup reaches visible content.
    fn inline_call(&mut self, call: Option<ParsedToolCall>, raw: &[&str]) {
        self.raw_content.extend(raw.iter().copied());
        if let Some(call) = call {
            self.tool_calls.push(call);
        } else {
            self.content.extend(raw.iter().copied());
        }
    }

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

#[derive(Debug, Clone, PartialEq, Eq)]
enum StreamMode {
    Idle,
    Header,
    BeforeThinking,
    Thinking,
    BeforeContent,
    Content,
    ToolCall(String),
}

/// Dialect-aware streaming parser separating reasoning, content, and tool calls.
#[derive(Debug, Clone)]
pub struct ChatStreamParser {
    qwen4: Option<Box<qwen4::Output>>,
    stream: &'static StreamKind,
    mode: StreamMode,
    parse_tools: bool,
    buf: String,
    max_tool_bytes: usize,
    calls: ToolCallParser,
}

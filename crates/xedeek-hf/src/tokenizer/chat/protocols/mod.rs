//! Native prompt construction and streaming state shared by the protocol modules.
mod deepseek_v3;
mod stream;
pub(super) mod template;
use super::tool_call_parser::{ParsedToolCall, ToolCallParser};
pub(super) mod harmony;
pub(super) mod inkling;
pub(super) mod mistral5;
pub(super) mod qwen4;
use super::{
    hash_chat_turn_fnv1a, trim_ws, AssistantTokenLookup, BpeTokenizer, ChatMessage, ChatProtocol,
    EncodedPrompt, TokenizerError,
};
use serde_json::Value;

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
    request: &super::ChatRequest,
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
    let effort = request
        .kwargs
        .get("reasoning_effort")
        .filter(|e| !e.is_null())
        .map(|e| {
            e.as_str()
                .ok_or_else(|| TokenizerError::Chat("reasoning_effort must be a string".into()))
        })
        .transpose()?;
    match protocol {
        ChatProtocol::Qwen4 => qwen4::encode(
            &mut w,
            &request.kwargs,
            effort.unwrap_or(if thinking { "high" } else { "off" }),
        )?,
        ChatProtocol::Mistral5 => mistral5::encoder::encode(
            &mut w,
            effort.unwrap_or(if thinking { "high" } else { "low" }),
        )?,
        ChatProtocol::Harmony => harmony::encoder::encode(
            &mut w,
            effort.unwrap_or(if thinking { "medium" } else { "low" }),
        )?,
        _ => unreachable!("template protocols are compiled at load"),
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
    dialect: StreamDialect,
    mode: StreamMode,
    parse_tools: bool,
    buf: String,
    max_tool_bytes: usize,
    calls: ToolCallParser,
}

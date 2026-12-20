//! Message encoding and streaming output protocols.
mod jinja;
mod message;
mod protocols;
mod stream_parsers;
mod tool_call_parser;

use super::{BpeTokenizer, TokenizerError};
pub use message::*;
pub use protocols::{ChatStreamOutput, ChatStreamParser};
use serde::Deserialize;
use serde_json::Value;
pub use tool_call_parser::ParsedToolCall;
pub use xedeek_core::model_registry::ChatProtocol;

/// Token-exact prompt and cache offsets relative to those tokens.
#[derive(Default, Debug)]
pub struct EncodedPrompt {
    /// Input to the inference engine.
    pub token_ids: Vec<i32>,
    /// Explicit cache boundaries.
    pub cache_breakpoints: Vec<usize>,
    /// End of the leading system message.
    pub system_end: usize,
    /// End of the penultimate turn.
    pub turn_prefix: usize,
    /// Generation begins inside a reasoning block.
    pub initially_in_think: bool,
    /// Number of verified assistant spans reused.
    pub splice_hits: usize,
}
impl EncodedPrompt {
    fn mark(&mut self, i: usize, m: &ChatMessage, n: usize, len: usize) {
        if m.cache_breakpoint {
            self.cache_breakpoints.push(len);
        }
        if i == 0 && m.role == "system" {
            self.system_end = len;
        }
        if n >= 4 && i + 2 == n {
            self.turn_prefix = len;
        }
    }
}

/// A compiled checkpoint encoder and its selected response protocol.
#[derive(Debug, Clone)]
pub struct ChatEncoder {
    protocol: ChatProtocol,
    template: Option<jinja::Template>,
    stop_ids: Vec<i32>,
}
impl ChatEncoder {
    pub(crate) fn load(
        protocol: ChatProtocol,
        tok: &BpeTokenizer,
        cfg: &Value,
    ) -> Result<Self, TokenizerError> {
        use ChatProtocol::{DeepseekV3, Harmony, Inkling, Jinja, JinjaParts, Mistral5, Qwen4};
        let required: &[&str] = match protocol {
            Jinja | JinjaParts | DeepseekV3 => &[],
            Inkling => &["<|message_model|>", "<|content_model_end_sampling|>"],
            Qwen4 => protocols::qwen4::CONTROLS,
            Mistral5 => &[
                "<s>",
                "</s>",
                "[INST]",
                "[/INST]",
                "[MODEL_SETTINGS]",
                "[/MODEL_SETTINGS]",
            ],
            Harmony => &[
                "<|start|>",
                "<|end|>",
                "<|channel|>",
                "<|message|>",
                "<|return|>",
                "<|call|>",
            ],
        };
        let mut ids = Vec::new();
        for marker in required {
            let Some(id) = tok.token_to_id(marker) else {
                return Err(TokenizerError::Chat(format!(
                    "{protocol:?} requires {marker}"
                )));
            };
            if protocol == Qwen4
                && (ids.contains(&id)
                    || tok.encode(marker)? != [id]
                    || tok.encode_ordinary(marker)?.contains(&id)
                    || tok.decode(&[id], false)? != *marker)
            {
                return Err(TokenizerError::Chat(format!(
                    "{protocol:?} requires a distinct control token for {marker}"
                )));
            }
            ids.push(id);
        }
        let template = matches!(protocol, Jinja | JinjaParts | DeepseekV3 | Inkling)
            .then(|| jinja::Template::compile(cfg))
            .transpose()?;
        let stops: &[&str] = match protocol {
            Harmony => &["<|return|>", "<|call|>", "<|endoftext|>"],
            Inkling => &["<|content_model_end_sampling|>"],
            Qwen4 => &["<|im_end|>"],
            Mistral5 => &["</s>"],
            Jinja | JinjaParts | DeepseekV3 => &[],
        };
        let stop_ids = stops.iter().filter_map(|s| tok.token_to_id(s)).collect();
        Ok(Self {
            protocol,
            template,
            stop_ids,
        })
    }

    /// Additional stops for chat generation only.
    #[must_use]
    pub fn stop_ids(&self) -> &[i32] {
        &self.stop_ids
    }

    /// Chat-only delimiters used by engines that surface stop tokens as output.
    #[must_use]
    pub fn stop_sequences(&self) -> &'static [&'static str] {
        match self.protocol {
            ChatProtocol::Harmony => protocols::harmony::STOPS,
            _ => &[],
        }
    }

    /// Only native encoders know the exact ordinary-text boundaries.
    #[must_use]
    pub fn can_splice(&self) -> bool {
        self.template.is_none()
    }

    /// Response parser selected at checkpoint load time.
    #[must_use]
    pub const fn protocol(&self) -> ChatProtocol {
        self.protocol
    }

    pub(super) fn preserved(&self) -> &'static [&'static str] {
        match self.protocol {
            ChatProtocol::Mistral5 => protocols::mistral5::PRESERVED,
            ChatProtocol::Harmony => protocols::harmony::PRESERVED,
            ChatProtocol::Inkling => protocols::inkling::PRESERVED,
            ChatProtocol::Jinja
            | ChatProtocol::JinjaParts
            | ChatProtocol::DeepseekV3
            | ChatProtocol::Qwen4 => &[
                "<think>",
                "</think>",
                "<tool_call>",
                "</tool_call>",
                "<arg_key>",
                "</arg_key>",
                "<arg_value>",
                "</arg_value>",
                "<｜tool▁calls▁begin｜>",
                "<｜tool▁calls▁end｜>",
                "<｜tool▁call▁begin｜>",
                "<｜tool▁call▁end｜>",
                "<｜tool▁sep｜>",
            ],
        }
    }

    /// Encode a normalized request with its original structured fields.
    pub fn encode(
        &self,
        tok: &BpeTokenizer,
        request: &ChatRequest,
        thinking: bool,
        lookup: Option<AssistantTokenLookup<'_>>,
    ) -> Result<EncodedPrompt, TokenizerError> {
        if let Some(template) = &self.template {
            return template.encode(
                tok,
                &request.messages,
                protocols::template::parameters(request, self.protocol, thinking),
            );
        }
        protocols::encode(self.protocol, tok, request, thinking, lookup)
    }

    /// Normalize tool arguments and put results in protocol order before extracting images.
    pub fn parse_messages(&self, body: &mut Value) -> Result<ChatRequest, TokenizerError> {
        let messages = body
            .get_mut("messages")
            .and_then(Value::as_array_mut)
            .ok_or_else(|| TokenizerError::Chat("expected messages".into()))?;
        if self.protocol == ChatProtocol::Qwen4 {
            protocols::qwen4::order_results(messages);
        }

        let images = matches!(
            self.protocol,
            ChatProtocol::Qwen4 | ChatProtocol::JinjaParts
        );
        let messages = message::parse_turns(messages, images)?;
        let mut kwargs = body["chat_template_kwargs"]
            .as_object()
            .cloned()
            .unwrap_or_default();
        if let Some(effort) = body.get("reasoning_effort").filter(|e| !e.is_null()) {
            kwargs.insert("reasoning_effort".into(), effort.clone());
        }
        Ok(ChatRequest {
            messages,
            kwargs,
            tools: Option::deserialize(&body["tools"])?,
        })
    }
}

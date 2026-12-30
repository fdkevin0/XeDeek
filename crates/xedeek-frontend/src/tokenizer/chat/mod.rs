//! Message encoding and streaming output protocols.
mod jinja;
mod message;
mod protocols;
mod stream_parsers;
mod tool_call_parser;

use super::{BpeTokenizer, TokenizerError};
pub use message::*;
pub use protocols::{build_tool_grammar, ChatStreamOutput, ChatStreamParser, ToolSpec};
use serde::Deserialize;
use serde_json::Value;
pub use tool_call_parser::ParsedToolCall;
pub use xedeek_core::model_registry::ChatProtocol;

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
        let spec = protocols::spec::spec(protocol);
        let mut ids = Vec::new();
        for marker in spec.required_controls {
            let Some(id) = tok.token_to_id(marker) else {
                return Err(TokenizerError::Chat(format!(
                    "{protocol:?} requires {marker}"
                )));
            };
            if spec.strict_distinct_controls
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
        let template = spec
            .uses_template()
            .then(|| jinja::Template::compile(cfg))
            .transpose()?;
        let stop_ids = spec
            .stop_tokens
            .iter()
            .filter_map(|s| tok.token_to_id(s))
            .collect();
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
        protocols::spec::spec(self.protocol).stop_sequences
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
        protocols::spec::spec(self.protocol).preserved_tokens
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
        let spec = protocols::spec::spec(self.protocol);
        let messages = body
            .get_mut("messages")
            .and_then(Value::as_array_mut)
            .ok_or_else(|| TokenizerError::Chat("expected messages".into()))?;
        if spec.reorder_tool_results {
            protocols::qwen4::order_results(messages);
        }

        let messages = message::parse_turns(messages, spec.accepts_image_parts)?;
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

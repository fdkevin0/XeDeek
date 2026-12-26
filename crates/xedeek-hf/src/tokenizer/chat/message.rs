use crate::tokenizer::{BpeTokenizer, TokenizerError};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::borrow::Cow;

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
    pub(super) fn mark(&mut self, i: usize, m: &ChatMessage, n: usize, len: usize) {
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

/// A validated request. Encoders never consult the transport's message array.
#[derive(Debug)]
pub struct ChatRequest {
    pub(super) messages: Vec<ChatMessage>,
    pub(super) tools: Option<Vec<Value>>,
    pub(super) kwargs: Map<String, Value>,
}
impl ChatRequest {
    /// Turns in protocol order, including reordered parallel tool results.
    #[must_use]
    pub fn messages(&self) -> &[ChatMessage] {
        &self.messages
    }
}

#[derive(Debug)]
pub(super) enum Part {
    Text(String),
    Image,
}

#[derive(Debug)]
pub(super) enum Content {
    Missing,
    Null,
    Text(String),
    Parts(Vec<Part>),
}

impl Content {
    fn parse(value: Option<&Value>, images: bool) -> Result<Self, TokenizerError> {
        match value {
            None => Ok(Self::Missing),
            Some(Value::Null) => Ok(Self::Null),
            Some(Value::String(s)) => Ok(Self::Text(s.clone())),
            Some(Value::Array(parts)) => parts
                .iter()
                .map(|p| match (p.as_str(), p["type"].as_str()) {
                    (Some(s), _) => Ok(Part::Text(s.to_owned())),
                    (_, Some("text")) => p["text"]
                        .as_str()
                        .map(|s| Part::Text(s.to_owned()))
                        .ok_or_else(|| TokenizerError::Chat("missing text in content part".into())),
                    (_, Some("image_url")) if images && p.get("image_url").is_some() => {
                        Ok(Part::Image)
                    }
                    _ => Err(TokenizerError::Chat("unsupported content part".into())),
                })
                .collect::<Result<Vec<_>, _>>()
                .map(Self::Parts),
            _ => Err(TokenizerError::Chat(
                "expected text or content parts".into(),
            )),
        }
    }
    pub(super) fn text(&self) -> Cow<'_, str> {
        match self {
            Self::Text(s) => Cow::Borrowed(s),
            Self::Missing | Self::Null => Cow::Borrowed(""),
            Self::Parts(parts) => Cow::Owned(
                parts
                    .iter()
                    .filter_map(|p| match p {
                        Part::Text(s) => Some(s.as_str()),
                        Part::Image => None,
                    })
                    .collect(),
            ),
        }
    }
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub(super) struct ToolCall {
    pub(super) function: Function,
    #[serde(flatten)]
    pub(super) fields: Map<String, Value>,
}
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub(super) struct Function {
    pub(super) name: String,
    #[serde(default = "empty_arguments")]
    pub(super) arguments: Value,
    // Some templates splice the original JSON string, including its spacing.
    #[serde(skip)]
    pub(super) original: Option<String>,
    #[serde(flatten)]
    fields: Map<String, Value>,
}
fn empty_arguments() -> Value {
    json!({})
}

/// A turn preserves segment boundaries until its protocol projects it.
#[derive(Debug)]
pub struct ChatMessage {
    /// OpenAI role.
    pub role: String,
    pub(super) content: Content,
    pub(super) reasoning_content: String,
    pub(super) tool_calls: Vec<ToolCall>,
    pub(super) name: Option<String>,
    pub(super) tool_call_id: Option<String>,
    pub(super) cache_breakpoint: bool,
    pub(super) fields: Map<String, Value>,
}
impl ChatMessage {
    /// Text view used for request summaries and ordinary-text protocols.
    #[must_use]
    pub fn text(&self) -> Cow<'_, str> {
        self.content.text()
    }
}
/// A canonical ordinary-text assistant segment captured at a clean generation stop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssistantTokenEntry {
    text: String,
    tokens: Vec<i32>,
}

impl AssistantTokenEntry {
    /// Generated tokens may use a different BPE segmentation. Never splice those into a canonical prompt.
    #[must_use]
    pub fn from_generated(tok: &BpeTokenizer, text: &str, generated: &[i32]) -> Option<Self> {
        if text.is_empty() {
            return None;
        }
        let tokens = tok.encode_ordinary(text).ok()?;
        (!tokens.is_empty() && generated.ends_with(&tokens)).then(|| Self {
            text: text.to_owned(),
            tokens,
        })
    }

    /// Exact text of this ordinary segment.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    pub(super) fn into_tokens(self) -> Vec<i32> {
        self.tokens
    }
}

/// Callback used by native encoders to splice cached assistant-turn tokens.
pub type AssistantTokenLookup<'a> =
    &'a mut dyn FnMut(u64, &str, &str) -> Option<AssistantTokenEntry>;

/// Trims ASCII whitespace (`' '`, `'\t'`, `'\r'`, `'\n'`) from both ends.
#[must_use]
pub fn trim_ws(s: &str) -> &str {
    s.trim_matches([' ', '\t', '\r', '\n'])
}

/// Computes the 64-bit FNV-1a hash of `(role, 0xff, trim_ws(content))`
/// used to key `AssistantTokenCache` across multi-turn conversations.
#[must_use]
pub fn hash_chat_turn_fnv1a(role: &str, content: &str) -> u64 {
    let role = if role.is_empty() { "user" } else { role };
    let h = xedeek_core::fnv1a_64(role.as_bytes());
    let h = xedeek_core::fnv1a_64_update(h, &[0xff]);
    xedeek_core::fnv1a_64_update(h, trim_ws(content).as_bytes())
}

fn has_ephemeral_cache_control(obj: &Value) -> bool {
    obj["cache_control"]["type"] == "ephemeral"
}

pub(super) fn parse_turns(
    messages: &[Value],
    images: bool,
) -> Result<Vec<ChatMessage>, TokenizerError> {
    let mut out = Vec::with_capacity(messages.len());
    for m in messages {
        let role = m["role"]
            .as_str()
            .ok_or_else(|| TokenizerError::Chat("missing message role".into()))?
            .to_owned();
        let content = Content::parse(m.get("content"), images)?;
        let reasoning = Content::parse(
            m.get("reasoning_content").or_else(|| m.get("reasoning")),
            false,
        )?;
        let cache_breakpoint = has_ephemeral_cache_control(m)
            || m["content"]
                .as_array()
                .is_some_and(|v| v.iter().any(has_ephemeral_cache_control));
        let mut calls = Option::<Vec<ToolCall>>::deserialize(&m["tool_calls"])?.unwrap_or_default();
        for call in &mut calls {
            let f = &mut call.function;
            if let Value::String(raw) = &mut f.arguments {
                let parsed = serde_json::from_str(raw)?;
                f.original = Some(std::mem::take(raw));
                f.arguments = parsed;
            }
            if !f.arguments.is_object() {
                return Err(TokenizerError::Chat(
                    "tool arguments must be a JSON object".into(),
                ));
            }
        }
        const KNOWN: &[&str] = &[
            "role",
            "content",
            "reasoning",
            "reasoning_content",
            "tool_calls",
            "name",
            "tool_call_id",
        ];
        let fields = m
            .as_object()
            .expect("role checked")
            .iter()
            .filter(|(k, _)| !KNOWN.contains(&k.as_str()))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        out.push(ChatMessage {
            role,
            content,
            reasoning_content: reasoning.text().into_owned(),
            name: m["name"].as_str().map(str::to_owned),
            tool_call_id: m["tool_call_id"].as_str().map(str::to_owned),
            tool_calls: calls,
            cache_breakpoint,
            fields,
        });
    }
    Ok(out)
}

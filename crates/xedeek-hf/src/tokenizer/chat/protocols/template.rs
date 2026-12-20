//! Convert validated turns to each template's input contract.
use super::super::{ChatMessage, ChatProtocol, ChatRequest};
use serde_json::{json, Value};

pub(in crate::tokenizer::chat) fn parameters(
    request: &ChatRequest,
    protocol: ChatProtocol,
    thinking: bool,
) -> Value {
    let mut ctx = Value::Object(request.kwargs.clone());
    if let Some(tools) = &request.tools {
        ctx["tools"] = json!(tools);
    }
    if protocol == ChatProtocol::Inkling {
        super::inkling::apply_effort(&mut ctx, thinking);
    }
    ctx["enable_thinking"] = json!(thinking);
    ctx["messages"] = Value::Array(
        request
            .messages
            .iter()
            .map(|m| project(m, protocol))
            .collect(),
    );
    ctx
}
fn project(m: &ChatMessage, protocol: ChatProtocol) -> Value {
    use super::super::message::{Content, Part};
    let mut value = Value::Object(m.fields.clone());
    value["role"] = json!(m.role);
    value["content"] = match (&m.content, protocol) {
        (Content::Parts(parts), ChatProtocol::JinjaParts) => Value::Array(
            parts
                .iter()
                .map(|p| match p {
                    Part::Text(text) => json!({"type":"text","text":text}),
                    Part::Image => json!({"type":"image"}),
                })
                .collect(),
        ),
        _ => json!(m.text()),
    };
    if !m.reasoning_content.is_empty() {
        value["reasoning_content"] = json!(m.reasoning_content);
    }
    if !m.tool_calls.is_empty() {
        value["tool_calls"] = json!(m.tool_calls);
    }
    if protocol == ChatProtocol::DeepseekV3 {
        super::deepseek_v3::project(m, &mut value);
    }
    if let Some(name) = &m.name {
        value["name"] = json!(name);
    }
    if let Some(id) = &m.tool_call_id {
        value["tool_call_id"] = json!(id);
    }
    value
}

//! Convert validated turns to each template's input contract.
use super::super::message::{ChatMessage, ChatRequest, Content, Part};
use super::spec::{self, EncodingSpec, TemplateKind};
use serde_json::{json, Value};
use xedeek_core::model_registry::ChatProtocol;

pub(in crate::tokenizer::chat) fn parameters(
    request: &ChatRequest,
    protocol: ChatProtocol,
    thinking: bool,
) -> Value {
    let EncodingSpec::Template(kind) = spec::spec(protocol).encoding else {
        unreachable!("native protocols do not use Jinja templates")
    };
    let mut ctx = Value::Object(request.kwargs.clone());
    if let Some(tools) = &request.tools {
        ctx["tools"] = json!(tools);
    }
    if kind == TemplateKind::InklingNoThink && !thinking && ctx["reasoning_effort"].is_null() {
        ctx["reasoning_effort"] = Value::String("none".into());
    }
    ctx["enable_thinking"] = json!(thinking);
    ctx["messages"] = Value::Array(request.messages.iter().map(|m| project(m, kind)).collect());
    ctx
}

fn project(m: &ChatMessage, kind: TemplateKind) -> Value {
    let mut value = Value::Object(m.fields.clone());
    value["role"] = json!(m.role);
    value["content"] = match (&m.content, kind) {
        (Content::Parts(parts), TemplateKind::MultimodalParts) => Value::Array(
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
    if kind == TemplateKind::DeepseekV3 {
        if m.role == "assistant" && !m.tool_calls.is_empty() && value["content"] == "" {
            value["content"] = Value::Null;
        }
        for (i, call) in m.tool_calls.iter().enumerate() {
            let f = &call.function;
            value["tool_calls"][i]["function"]["arguments"] = Value::String(
                f.original
                    .clone()
                    .unwrap_or_else(|| f.arguments.to_string()),
            );
        }
    }
    if let Some(name) = &m.name {
        value["name"] = json!(name);
    }
    if let Some(id) = &m.tool_call_id {
        value["tool_call_id"] = json!(id);
    }
    value
}

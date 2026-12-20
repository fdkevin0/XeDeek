use super::ChatMessage;
use serde_json::Value;

// V3 branches on null content and concatenates the argument JSON verbatim.
pub(super) fn project(turn: &ChatMessage, message: &mut Value) {
    if turn.role == "assistant" && !turn.tool_calls.is_empty() && message["content"] == "" {
        message["content"] = Value::Null;
    }
    for (i, call) in turn.tool_calls.iter().enumerate() {
        let f = &call.function;
        message["tool_calls"][i]["function"]["arguments"] = Value::String(
            f.original
                .clone()
                .unwrap_or_else(|| f.arguments.to_string()),
        );
    }
}

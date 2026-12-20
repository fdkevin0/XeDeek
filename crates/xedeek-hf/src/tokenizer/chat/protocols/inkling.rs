pub(crate) const PRESERVED: &[&str] = &[
    INKLING_MSG_MODEL,
    INKLING_TEXT,
    INKLING_THINKING,
    INKLING_TOOL_ERR,
    INKLING_TOOL_JSON,
    INKLING_TOOL_TEXT,
    INKLING_END_MSG,
];

use super::{ChatStreamParser, StreamMode};
use serde_json::Value;
pub(super) const INKLING_MSG_MODEL: &str = "<|message_model|>";
pub(super) const INKLING_THINKING: &str = "<|content_thinking|>";
pub(super) const INKLING_TEXT: &str = "<|content_text|>";
pub(super) const INKLING_TOOL_ERR: &str = "<|content_tool_error|>";
pub(super) const INKLING_TOOL_TEXT: &str = "<|content_invoke_tool_text|>";
pub(super) const INKLING_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
pub(super) const INKLING_END_MSG: &str = "<|end_message|>";
pub(super) const INKLING_END_SAMPLING: &str = "<|content_model_end_sampling|>";

pub(super) const INKLING_OPEN_TAGS: &[&str] = &[
    INKLING_MSG_MODEL,
    INKLING_THINKING,
    INKLING_TEXT,
    INKLING_TOOL_ERR,
    INKLING_TOOL_TEXT,
    INKLING_TOOL_JSON,
    INKLING_END_MSG,
    INKLING_END_SAMPLING,
];
pub(super) const MAX_INKLING_HEADER_NAME_BYTES: usize = 256;

impl ChatStreamParser {
    pub(super) fn inkling_channel(&self, tag: &str) -> StreamMode {
        match tag {
            INKLING_MSG_MODEL => StreamMode::Header,
            INKLING_THINKING => StreamMode::Thinking,
            INKLING_END_MSG | INKLING_END_SAMPLING => StreamMode::Idle,
            INKLING_TOOL_JSON if self.parse_tools => StreamMode::ToolCall(String::new()),
            _ => StreamMode::Content,
        }
    }
}

pub(super) fn apply_effort(ctx: &mut Value, thinking: bool) {
    if !thinking && ctx["reasoning_effort"].is_null() {
        ctx["reasoning_effort"] = Value::String("none".into());
    }
}

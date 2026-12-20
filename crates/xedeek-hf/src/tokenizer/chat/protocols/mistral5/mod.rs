pub(super) mod encoder;
pub(crate) const PRESERVED: &[&str] = &["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"];

use super::{ChatStreamOutput, ChatStreamParser};
pub(super) const MISTRAL5_THINK_OPEN: &str = "[THINK]";
pub(super) const MISTRAL5_THINK_CLOSE: &str = "[/THINK]";
pub(super) const MISTRAL5_TOOL_CALLS: &str = "[TOOL_CALLS]";
pub(super) const MISTRAL5_ARGS: &str = "[ARGS]";

impl ChatStreamParser {
    pub(super) fn emit_mistral5_tool_call(&mut self, body: &str, out: &mut ChatStreamOutput) {
        let call = body
            .split_once(MISTRAL5_ARGS)
            .map(|(name, args)| (name.trim(), args))
            .filter(|(name, _)| !name.is_empty())
            .map(|(name, args)| self.calls.named_call(name, args));
        out.inline_call(call, &[MISTRAL5_TOOL_CALLS, body]);
    }
}

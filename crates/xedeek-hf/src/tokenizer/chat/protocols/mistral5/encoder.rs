use super::super::{Result, TokenizerError, Writer};
pub(in crate::tokenizer::chat::protocols) fn encode(
    w: &mut Writer<'_, '_>,
    effort: &str,
) -> Result<()> {
    if !matches!(effort, "low" | "high" | "max") {
        return Err(TokenizerError::Chat(format!(
            "invalid Mistral5 reasoning_effort {effort}"
        )));
    }
    w.control("<s>")?;
    let mut settings = true;
    for (i, m) in w.messages.iter().enumerate() {
        match m.role.as_str() {
            "system" | "developer" => {
                w.control("[SYSTEM_PROMPT]")?;
                w.data(&m.text())?;
                w.control("[/SYSTEM_PROMPT]")?;
            }
            "user" => {
                if settings {
                    if !w.tools.is_empty() {
                        w.control("[AVAILABLE_TOOLS]")?;
                        w.data(&crate::tokenizer::chat::jinja::spaced_json(
                            &serde_json::json!(w.tools),
                        ))?;
                        w.control("[/AVAILABLE_TOOLS]")?;
                    }
                    w.control("[MODEL_SETTINGS]")?;
                    w.data(&format!("{{\"reasoning_effort\": \"{effort}\"}}"))?;
                    w.control("[/MODEL_SETTINGS]")?;
                    settings = false;
                }
                w.control("[INST]")?;
                w.data(&m.text())?;
                w.control("[/INST]")?;
            }
            "assistant" => {
                if !m.reasoning_content.is_empty() {
                    w.control("[THINK]")?;
                    w.data(&m.reasoning_content)?;
                    w.control("[/THINK]")?;
                }
                w.assistant(i, &m.text())?;
                for call in &m.tool_calls {
                    let f = &call.function;
                    w.control("[TOOL_CALLS]")?;
                    w.data(&f.name)?;
                    w.control("[ARGS]")?;
                    w.data(&crate::tokenizer::chat::jinja::spaced_json(&f.arguments))?;
                }
                w.control("</s>")?;
            }
            "tool" => {
                w.control("[TOOL_RESULTS]")?;
                w.data(&m.text())?;
                w.control("[/TOOL_RESULTS]")?;
            }
            role => return Err(TokenizerError::Chat(format!("unsupported role {role}"))),
        }
        w.mark(i);
    }
    Ok(())
}

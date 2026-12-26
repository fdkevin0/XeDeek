use std::fmt::Write as _;

use super::{ChatStreamParser, Result, StreamMode, Writer};
use crate::tokenizer::TokenizerError;
use serde_json::Value;

impl ChatStreamParser {
    pub(super) fn classify_harmony_header(&self, header: &str) -> StreamMode {
        const CH: &str = "<|channel|>";
        let channel = header.find(CH).and_then(|pos| {
            header[pos + CH.len()..]
                .split(|c: char| c.is_ascii_whitespace() || c == '<')
                .find(|s| !s.is_empty())
        });
        if self.parse_tools {
            if let Some(name) = header
                .split(|c: char| c.is_ascii_whitespace() || c == '<' || c == '>')
                .filter_map(|tok| tok.strip_prefix("to="))
                .map(|t| t.strip_prefix("functions.").unwrap_or(t))
                .find(|c| {
                    !c.is_empty()
                        && !matches!(*c, "assistant" | "commentary" | "analysis" | "final")
                })
            {
                return StreamMode::ToolCall(name.to_owned());
            }
        }
        if channel == Some("analysis") {
            StreamMode::Thinking
        } else {
            StreamMode::Content
        }
    }
}

fn non_empty_str<'a>(val: &'a Value, key: &str) -> Option<&'a str> {
    val.get(key)?.as_str().filter(|s| !s.is_empty())
}

fn required_keys(val: &Value) -> Vec<&str> {
    val.get("required")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default()
}

fn render_harmony_ts_type(spec: &Value) -> String {
    let mut base = match spec.get("type") {
        Some(Value::String(t)) => match t.as_str() {
            "string" => {
                let en: Vec<String> = spec
                    .get("enum")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .map(|s| format!("\"{s}\""))
                    .collect();
                if !en.is_empty() {
                    return en.join(" | ");
                }
                "string".to_owned()
            }
            "number" | "integer" => "number".to_owned(),
            "boolean" => "boolean".to_owned(),
            "array" => match spec.get("items").map(render_harmony_ts_type) {
                Some(inner) if inner.len() <= 50 => format!("{inner}[]"),
                _ => "any[]".to_owned(),
            },
            "object" => match spec.get("properties").and_then(Value::as_object) {
                Some(props) => {
                    let req = required_keys(spec);
                    let fields: Vec<String> = props
                        .iter()
                        .map(|(k, v)| {
                            let opt = if req.contains(&k.as_str()) { "" } else { "?" };
                            format!("{k}{opt}: {}", render_harmony_ts_type(v))
                        })
                        .collect();
                    format!("{{\n{}}}", fields.join(", "))
                }
                None => "object".to_owned(),
            },
            _ => "any".to_owned(),
        },
        Some(Value::Array(arr)) => {
            let parts: Vec<&str> = arr.iter().filter_map(Value::as_str).collect();
            if parts.is_empty() {
                "any".to_owned()
            } else {
                parts.join(" | ")
            }
        }
        _ => "any".to_owned(),
    };
    if spec.get("nullable").and_then(Value::as_bool) == Some(true) && !base.contains("null") {
        base.push_str(" | null");
    }
    base
}

fn tools_ts(tools: &[Value]) -> String {
    let mut ts = String::from("## functions\n\nnamespace functions {\n\n");
    for tool in tools {
        let fn_val = tool.get("function").unwrap_or(tool);
        if let Some(d) = non_empty_str(fn_val, "description") {
            let _ = writeln!(ts, "// {d}");
        }
        let _ = write!(ts, "type {} = ", fn_val["name"].as_str().unwrap_or(""));
        if let Some((params, props)) = fn_val
            .get("parameters")
            .and_then(|p| p.get("properties")?.as_object().map(|o| (p, o)))
        {
            let req = required_keys(params);
            ts.push_str("(_: {\n");
            for (k, v) in props {
                if let Some(d) = non_empty_str(v, "description") {
                    let _ = writeln!(ts, "// {d}");
                }
                let opt = if req.contains(&k.as_str()) { "" } else { "?" };
                let _ = write!(ts, "{k}{opt}: {}", render_harmony_ts_type(v));
                if let Some(def) = v.get("default") {
                    let _ = write!(ts, ", // default: {def}");
                }
                ts.push_str(",\n");
            }
            ts.push_str("}) => any;\n\n");
        } else {
            ts.push_str("() => any;\n\n");
        }
    }
    ts.push_str("} // namespace functions");
    ts
}

fn framed(w: &mut Writer<'_, '_>, open: &str, body: &str) -> Result<()> {
    w.control(open)?;
    w.data(body)?;
    w.control("<|end|>")
}

pub(super) fn encode(w: &mut Writer<'_, '_>, effort: &str) -> Result<()> {
    if !matches!(effort, "low" | "medium" | "high") {
        return Err(TokenizerError::Chat(format!(
            "invalid Harmony reasoning_effort {effort}"
        )));
    }
    let mut system = format!("You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\n\nReasoning: {effort}\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.");
    if !w.tools.is_empty() {
        system.push_str("\nCalls to these tools must go to the commentary channel: 'functions'.");
    }
    framed(w, "<|start|>system<|message|>", &system)?;
    let n = w
        .messages
        .iter()
        .take_while(|m| matches!(m.role.as_str(), "system" | "developer"))
        .count();
    if n > 0 || !w.tools.is_empty() {
        let mut text = String::new();
        if n > 0 {
            let instructions: Vec<_> = w.messages[..n].iter().map(|m| m.text()).collect();
            let _ = write!(text, "# Instructions\n\n{}", instructions.join("\n\n"));
            if !w.tools.is_empty() {
                text.push_str("\n\n");
            }
        }
        if !w.tools.is_empty() {
            let _ = write!(text, "# Tools\n\n{}", tools_ts(w.tools));
        }
        framed(w, "<|start|>developer<|message|>", &text)?;
        if n > 0 {
            w.mark(n - 1);
        }
    }
    for (i, m) in w.messages.iter().enumerate().skip(n) {
        match m.role.as_str() {
            "user" => framed(w, "<|start|>user<|message|>", &m.text())?,
            "assistant" if m.tool_calls.is_empty() => {
                w.control("<|start|>assistant<|channel|>final<|message|>")?;
                w.assistant(i, &m.text())?;
                w.control("<|end|>")?;
            }
            "assistant" => {
                if !m.reasoning_content.is_empty()
                    && !w.messages[i + 1..]
                        .iter()
                        .any(|m| m.role == "assistant" && m.tool_calls.is_empty())
                {
                    framed(
                        w,
                        "<|start|>assistant<|channel|>analysis<|message|>",
                        &m.reasoning_content,
                    )?;
                }
                for tc in &m.tool_calls {
                    w.control("<|start|>")?;
                    w.data(&format!("assistant to=functions.{}", tc.function.name))?;
                    w.control("<|channel|>commentary json<|message|>")?;
                    w.data(&tc.function.arguments.to_string())?;
                    w.control("<|call|>")?;
                }
            }
            "tool" => {
                let name = m
                    .name
                    .as_deref()
                    .or_else(|| {
                        w.messages[..i]
                            .iter()
                            .rev()
                            .flat_map(|m| &m.tool_calls)
                            .find(|tc| {
                                tc.fields.get("id").and_then(Value::as_str)
                                    == m.tool_call_id.as_deref()
                            })
                            .map(|tc| tc.function.name.as_str())
                    })
                    .ok_or_else(|| TokenizerError::Chat("unresolved Harmony tool result".into()))?;
                w.control("<|start|>")?;
                w.data(&format!("functions.{name} to=assistant"))?;
                framed(w, "<|channel|>commentary<|message|>", &m.text())?;
            }
            role => return Err(TokenizerError::Chat(format!("unsupported role {role}"))),
        }
        w.mark(i);
    }
    w.control("<|start|>assistant")
}

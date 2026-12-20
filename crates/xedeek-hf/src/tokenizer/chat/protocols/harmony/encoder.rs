use super::super::{Result, TokenizerError, Writer};
use serde_json::Value;
fn required_keys(val: &Value) -> Vec<&str> {
    val.get("required")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default()
}

fn render_harmony_ts_type(spec: &Value) -> String {
    let nullable = spec
        .get("nullable")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let mut base = match spec.get("type") {
        Some(Value::String(t)) => match t.as_str() {
            "string" => {
                if let Some(en) = spec.get("enum").and_then(Value::as_array) {
                    let parts: Vec<String> = en
                        .iter()
                        .filter_map(Value::as_str)
                        .map(|s| format!("\"{s}\""))
                        .collect();
                    if !parts.is_empty() {
                        return parts.join(" | ");
                    }
                }
                "string".to_owned()
            }
            "number" | "integer" => "number".to_owned(),
            "boolean" => "boolean".to_owned(),
            "array" => {
                let inner = spec
                    .get("items")
                    .map_or_else(|| "any".to_owned(), render_harmony_ts_type);
                if inner.len() > 50 {
                    "any[]".to_owned()
                } else {
                    format!("{inner}[]")
                }
            }
            "object" => {
                if let Some(props) = spec.get("properties").and_then(Value::as_object) {
                    let req = required_keys(spec);
                    let fields: Vec<String> = props
                        .iter()
                        .map(|(k, v)| {
                            let opt = if req.contains(&k.as_str()) { "" } else { "?" };
                            format!("{k}{opt}: {}", render_harmony_ts_type(v))
                        })
                        .collect();
                    format!("{{\n{}}}", fields.join(", "))
                } else {
                    "object".to_owned()
                }
            }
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
    if nullable && !base.contains("null") {
        base.push_str(" | null");
    }
    base
}

fn tools_ts(tools: &[Value]) -> String {
    let mut ts = String::from("## functions\n\nnamespace functions {\n\n");
    for tool in tools {
        let fn_val = tool.get("function").unwrap_or(tool);
        if let Some(desc) = fn_val
            .get("description")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            ts.push_str("// ");
            ts.push_str(desc);
            ts.push('\n');
        }
        ts.push_str("type ");
        ts.push_str(fn_val.get("name").and_then(Value::as_str).unwrap_or(""));
        ts.push_str(" = ");
        if let Some(params) = fn_val.get("parameters") {
            if let Some(props) = params.get("properties").and_then(Value::as_object) {
                let req = required_keys(params);
                ts.push_str("(_: {\n");
                for (k, v) in props {
                    if let Some(pdesc) = v
                        .get("description")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        ts.push_str("// ");
                        ts.push_str(pdesc);
                        ts.push('\n');
                    }
                    ts.push_str(k);
                    if !req.contains(&k.as_str()) {
                        ts.push('?');
                    }
                    ts.push_str(": ");
                    ts.push_str(&render_harmony_ts_type(v));
                    if let Some(def) = v.get("default") {
                        ts.push_str(", // default: ");
                        ts.push_str(&def.to_string());
                    }
                    ts.push_str(",\n");
                }
                ts.push_str("}) => any;\n\n");
                continue;
            }
        }
        ts.push_str("() => any;\n\n");
    }
    ts.push_str("} // namespace functions");
    ts
}

pub(in crate::tokenizer::chat::protocols) fn encode(
    w: &mut Writer<'_, '_>,
    effort: &str,
) -> Result<()> {
    if !matches!(effort, "low" | "medium" | "high") {
        return Err(TokenizerError::Chat(format!(
            "invalid Harmony reasoning_effort {effort}"
        )));
    }
    w.control("<|start|>system<|message|>")?;
    let mut system=format!("You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\n\nReasoning: {effort}\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.");
    if !w.tools.is_empty() {
        system.push_str("\nCalls to these tools must go to the commentary channel: 'functions'.");
    }
    w.data(&system)?;
    w.control("<|end|>")?;
    let n = w
        .messages
        .iter()
        .take_while(|m| matches!(m.role.as_str(), "system" | "developer"))
        .count();
    if n > 0 || !w.tools.is_empty() {
        w.control("<|start|>developer<|message|>")?;
        let mut text = String::new();
        if n > 0 {
            let instructions = w.messages[..n]
                .iter()
                .map(|m| m.text())
                .collect::<Vec<_>>()
                .join("\n\n");
            text = format!("# Instructions\n\n{instructions}");
            if !w.tools.is_empty() {
                text.push_str("\n\n");
            }
        }
        if !w.tools.is_empty() {
            text.push_str("# Tools\n\n");
            text.push_str(&tools_ts(w.tools));
        }
        w.data(&text)?;
        w.control("<|end|>")?;
        if n > 0 {
            w.mark(n - 1);
        }
    }
    for (i, m) in w.messages.iter().enumerate().skip(n) {
        match m.role.as_str() {
            "user" => {
                w.control("<|start|>user<|message|>")?;
                w.data(&m.text())?;
                w.control("<|end|>")?;
            }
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
                    w.control("<|start|>assistant<|channel|>analysis<|message|>")?;
                    w.data(&m.reasoning_content)?;
                    w.control("<|end|>")?;
                }
                for tc in &m.tool_calls {
                    let f = &tc.function;
                    let name = &f.name;
                    w.control("<|start|>")?;
                    w.data(&format!("assistant to=functions.{name}"))?;
                    w.control("<|channel|>commentary json<|message|>")?;
                    w.data(&f.arguments.to_string())?;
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
                w.control("<|channel|>commentary<|message|>")?;
                w.data(&m.text())?;
                w.control("<|end|>")?;
            }
            role => return Err(TokenizerError::Chat(format!("unsupported role {role}"))),
        }
        w.mark(i);
    }
    w.control("<|start|>assistant")
}

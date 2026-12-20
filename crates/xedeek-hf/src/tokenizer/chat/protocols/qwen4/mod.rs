use super::super::jinja::spaced_json;
mod output;
pub(super) use output::Output;
pub(in crate::tokenizer::chat) const CONTROLS: &[&str] = &[
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
];
use super::{Result, TokenizerError, Writer};
use serde_json::Value;
use std::fmt::Write as _;

fn tools(w: &mut Writer<'_, '_>) -> Result<()> {
    w.control("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")?;
    for schema in w.tools {
        w.data(&spaced_json(schema))?;
        w.control("\n")?;
    }
    w.control("</tools>\n\nIf you choose to call a function, use exactly this format:\n")?;
    w.control("<tool_call>\n")?;
    w.data("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n")?;
    w.control("</tool_call>")
}

fn calls(w: &mut Writer<'_, '_>, calls: &[super::super::message::ToolCall]) -> Result<()> {
    for call in calls {
        let f = &call.function;
        let name = &f.name;
        let mut body = format!("<function={name}>\n");
        if let Some(args) = f.arguments.as_object() {
            for (k, v) in args {
                let value = v.as_str().map_or_else(|| spaced_json(v), str::to_owned);
                let _ = writeln!(body, "<parameter={k}>\n{value}\n</parameter>");
            }
        }
        body.push_str("</function>\n");
        w.control("<tool_call>\n")?;
        w.data(&body)?;
        w.control("</tool_call>")?;
    }
    Ok(())
}

pub(super) fn encode(
    w: &mut Writer<'_, '_>,
    opts: &serde_json::Map<String, Value>,
    effort: &str,
) -> Result<()> {
    if !matches!(effort, "off" | "low" | "high" | "xhigh") {
        return Err(TokenizerError::Chat(format!(
            "invalid Qwen4 reasoning_effort {effort}"
        )));
    }
    if opts.get("enable_thinking").and_then(Value::as_bool) == Some(effort == "off") {
        return Err(TokenizerError::Chat(
            "conflicting Qwen4 thinking options".into(),
        ));
    }
    w.control("<|im_start|>system\n")?;
    w.data(&format!("Reasoning effort is set to {effort}."))?;
    if !w.tools.is_empty() {
        w.control("\n\n")?;
        tools(w)?;
    }
    w.control("<|im_end|>\n")?;
    let last = w
        .messages
        .iter()
        .rposition(|m| m.role == "user")
        .unwrap_or(0);
    for (i, m) in w.messages.iter().enumerate() {
        let role = match m.role.as_str() {
            "developer" => "system",
            "user" | "system" | "assistant" | "tool" => &m.role,
            _ => return Err(TokenizerError::Chat(format!("unsupported role {}", m.role))),
        };
        w.control(&format!("<|im_start|>{role}\n"))?;
        if role == "assistant" {
            w.control("<think>")?;
            if i >= last || opts.get("preserve_thinking").and_then(Value::as_bool) != Some(false) {
                w.data(m.reasoning_content.trim())?;
            }
            w.control("</think>")?;
        }
        content(w, i, &m.content, role == "assistant")?;
        if role == "assistant" {
            calls(w, &m.tool_calls)?;
        }
        w.control(if role == "tool" {
            "\n<|im_end|>\n"
        } else {
            "<|im_end|>\n"
        })?;
        w.mark(i);
    }
    w.control("<|im_start|>assistant\n<think>")?;
    if effort == "off" {
        w.control("</think>")?;
    }
    w.out.initially_in_think = effort != "off";
    Ok(())
}

// Keep unresolved runs in wire order. Reorder before the server extracts image payloads.
pub(in crate::tokenizer::chat) fn order_results(messages: &mut [Value]) {
    let mut order = std::collections::HashMap::new();
    for run in messages.chunk_by_mut(|a, b| a["role"] == b["role"]) {
        if run[0]["role"] == "assistant" {
            order.clear();
            if let Some(calls) = run[run.len() - 1]["tool_calls"].as_array() {
                for (i, call) in calls.iter().enumerate() {
                    if let Some(id) = call["id"].as_str() {
                        order.insert(id.to_owned(), i);
                    }
                }
            }
        } else if run[0]["role"] == "tool" {
            let position = |m: &Value| {
                m.get("tool_call_id")
                    .or_else(|| m.get("id"))?
                    .as_str()
                    .and_then(|id| order.get(id).copied())
            };
            if run.iter().all(|m| position(m).is_some()) {
                run.sort_by_key(position);
            }
        }
    }
}

fn content(
    w: &mut Writer<'_, '_>,
    index: usize,
    value: &super::super::message::Content,
    assistant: bool,
) -> Result<()> {
    use super::super::message::{Content, Part};
    match value {
        Content::Missing | Content::Null => Ok(()),
        Content::Text(s) if assistant => w.assistant(index, s.trim()),
        Content::Text(s) => w.data(s),
        Content::Parts(parts) => {
            // Only the outer edges of assistant text are trimmed. Media is a hard boundary.
            let significant = |p: &Part| !matches!(p,Part::Text(s) if s.trim().is_empty());
            let first = parts.iter().position(significant).unwrap_or(parts.len());
            let last = parts.iter().rposition(significant).unwrap_or(0);
            for (i, p) in parts.iter().enumerate() {
                match p {
                    Part::Image => w.control("<|vision_start|><|image_pad|><|vision_end|>")?,
                    Part::Text(text) => {
                        let mut s = text.as_str();
                        if assistant && i <= first {
                            s = s.trim_start();
                        }
                        if assistant && i >= last {
                            s = s.trim_end();
                        }
                        w.data(s)?;
                    }
                }
            }
            Ok(())
        }
    }
}

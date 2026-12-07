//! OpenAI `/v1/chat/completions` message and `tools` normalization.

use std::collections::BTreeMap;

use serde_json::{json, Map, Value};

use crate::tokenizer::bpe::ChatTemplateStyle;
use crate::tokenizer::chat_template::{trim_leading_rn, trim_rn, ChatMessage};

fn sort_json_keys(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let sorted: BTreeMap<&str, Value> = map
                .iter()
                .map(|(k, v)| (k.as_str(), sort_json_keys(v)))
                .collect();
            let mut out = Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                out.insert(k.to_owned(), v);
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(sort_json_keys).collect()),
        other => other.clone(),
    }
}

fn has_ephemeral_cache_control(obj: &Value) -> bool {
    obj.get("cache_control")
        .and_then(|cc| cc.get("type"))
        .and_then(Value::as_str)
        == Some("ephemeral")
}

fn extract_content_and_breakpoint(msg: &Value, cm: &mut ChatMessage) {
    let Some(c) = msg.get("content") else {
        return;
    };
    if let Some(s) = c.as_str() {
        s.clone_into(&mut cm.content);
    } else if let Some(arr) = c.as_array() {
        for part in arr {
            if part.is_object() {
                if has_ephemeral_cache_control(part) {
                    cm.cache_breakpoint = true;
                }
                if part.get("type").and_then(Value::as_str) == Some("text") {
                    if let Some(txt) = part.get("text").and_then(Value::as_str) {
                        cm.content.push_str(txt);
                    }
                }
            }
        }
    }
}

fn lookup_tool_name_by_call_id(msgs: &[Value], call_id: &str) -> Option<String> {
    for prev in msgs {
        if prev.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        let Some(tcs) = prev.get("tool_calls").and_then(Value::as_array) else {
            continue;
        };
        for tc in tcs {
            if tc.get("id").and_then(Value::as_str) == Some(call_id) {
                if let Some(name) = tc
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    return Some(name.to_owned());
                }
            }
        }
    }
    None
}

fn format_inkling_tool_call(out: &mut String, fn_name: &str, args_val: &Value) {
    let args_obj = match args_val {
        Value::Object(_) => sort_json_keys(args_val),
        _ => Value::Object(Map::new()),
    };
    out.push_str("<|message_model|>");
    out.push_str(fn_name);
    out.push_str("<|content_invoke_tool_json|>{\"name\":");
    out.push_str(&serde_json::to_string(fn_name).unwrap_or_else(|_| "\"\"".to_owned()));
    out.push_str(",\"args\":");
    out.push_str(&serde_json::to_string(&args_obj).unwrap_or_else(|_| "{}".to_owned()));
    out.push_str("}<|end_message|>");
}

fn format_harmony_tool_call(out: &mut String, fn_name: &str, args_val: &Value) {
    out.push_str("<|start|>assistant to=functions.");
    out.push_str(fn_name);
    out.push_str("<|channel|>commentary json<|message|>");
    out.push_str(&serde_json::to_string(args_val).unwrap_or_else(|_| "{}".to_owned()));
    out.push_str("<|call|>");
}

fn format_assistant_tool_calls(msg: &Value, cm: &mut ChatMessage, style: ChatTemplateStyle) {
    let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) else {
        return;
    };
    for tc in tcs {
        let Some(fn_obj) = tc.get("function").and_then(Value::as_object) else {
            continue;
        };
        let fn_name = fn_obj.get("name").and_then(Value::as_str).unwrap_or("");
        let args_val = match fn_obj.get("arguments") {
            Some(Value::String(raw)) => {
                serde_json::from_str::<Value>(raw).unwrap_or_else(|_| Value::String(raw.clone()))
            }
            Some(other) => other.clone(),
            None => Value::Object(Map::new()),
        };

        if style == ChatTemplateStyle::Inkling {
            format_inkling_tool_call(&mut cm.tool_calls_markup, fn_name, &args_val);
            continue;
        }
        if style == ChatTemplateStyle::Harmony {
            if !fn_name.is_empty() {
                cm.name = Some(fn_name.to_owned());
            }
            format_harmony_tool_call(&mut cm.tool_calls_markup, fn_name, &args_val);
            continue;
        }

        if !cm.content.is_empty() {
            cm.content.push('\n');
        }
        if style == ChatTemplateStyle::Glm4 {
            cm.content.push_str("<tool_call>");
            cm.content.push_str(fn_name);
            if let Some(obj) = args_val.as_object() {
                for (k, v) in obj {
                    cm.content.push_str("<arg_key>");
                    cm.content.push_str(k);
                    cm.content.push_str("</arg_key><arg_value>");
                    if let Some(s) = v.as_str() {
                        cm.content.push_str(s);
                    } else {
                        cm.content.push_str(&v.to_string());
                    }
                    cm.content.push_str("</arg_value>");
                }
            }
            cm.content.push_str("</tool_call>");
        } else if style.uses_xml_tool_calls() {
            cm.content.push_str("<tool_call>\n<function=");
            cm.content.push_str(fn_name);
            cm.content.push('>');
            if let Some(obj) = args_val.as_object() {
                for (k, v) in obj {
                    cm.content.push_str("\n<parameter=");
                    cm.content.push_str(k);
                    cm.content.push_str(">\n");
                    if let Some(s) = v.as_str() {
                        cm.content.push_str(s);
                    } else {
                        cm.content.push_str(&v.to_string());
                    }
                    cm.content.push_str("\n</parameter>");
                }
            }
            cm.content.push_str("\n</function>\n</tool_call>");
        } else {
            let call_json = json!({ "name": fn_name, "arguments": args_val });
            cm.content.push_str("<tool_call>\n");
            cm.content.push_str(&call_json.to_string());
            cm.content.push_str("\n</tool_call>");
        }
    }
}

/// Parses OpenAI `/v1/chat/completions` JSON `messages` and `tools` into normalized
/// [`ChatMessage`] turns for `style`.
#[must_use]
pub fn parse_chat_messages(body: &Value, style: ChatTemplateStyle) -> Vec<ChatMessage> {
    let mut out = Vec::new();
    let Some(msgs) = body.get("messages").and_then(Value::as_array) else {
        return out;
    };

    let mut prev_was_tool = false;
    for msg in msgs {
        if !msg.is_object() {
            continue;
        }
        let explicit_name = msg
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let mut cm = ChatMessage {
            role: msg
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("user")
                .to_owned(),
            name: explicit_name,
            cache_breakpoint: has_ephemeral_cache_control(msg),
            ..Default::default()
        };
        extract_content_and_breakpoint(msg, &mut cm);

        if cm.role == "assistant" {
            if let Some(r) = msg
                .get("reasoning_content")
                .or_else(|| msg.get("reasoning"))
                .and_then(Value::as_str)
            {
                r.clone_into(&mut cm.reasoning_content);
            }
            if cm.reasoning_content.is_empty()
                && !matches!(
                    style,
                    ChatTemplateStyle::Inkling | ChatTemplateStyle::Harmony
                )
            {
                if let Some(open) = cm.content.find("<think>") {
                    let body_start = open + "<think>".len();
                    if let Some(rel_close) = cm.content[body_start..].find("</think>") {
                        let close = body_start + rel_close;
                        cm.content[body_start..close].clone_into(&mut cm.reasoning_content);
                        let mut stripped = String::with_capacity(cm.content.len());
                        stripped.push_str(&cm.content[..open]);
                        stripped.push_str(&cm.content[close + "</think>".len()..]);
                        cm.content = stripped;
                    }
                }
            }
            if !matches!(
                style,
                ChatTemplateStyle::Inkling | ChatTemplateStyle::Harmony
            ) {
                let trimmed_reasoning = trim_rn(&cm.reasoning_content).to_owned();
                cm.reasoning_content = trimmed_reasoning;
                let trimmed_content = trim_leading_rn(&cm.content).to_owned();
                cm.content = trimmed_content;
            }
            format_assistant_tool_calls(msg, &mut cm, style);
            prev_was_tool = false;
            out.push(cm);
        } else if cm.role == "tool" {
            if matches!(
                style,
                ChatTemplateStyle::Inkling | ChatTemplateStyle::Harmony
            ) {
                if cm.name.is_none() {
                    if let Some(call_id) = msg
                        .get("tool_call_id")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        cm.name = lookup_tool_name_by_call_id(msgs, call_id);
                    }
                }
                prev_was_tool = false;
                out.push(cm);
            } else if style == ChatTemplateStyle::Glm4 {
                prev_was_tool = false;
                out.push(cm);
            } else if style.uses_native_tool_role() {
                // Qwen4 uses native `<|im_start|>tool\n{content}\n<|im_end|>`
                // (`<tool_response>` is no longer used in Qwen4 chat encoding).
                if !cm.content.ends_with('\n') {
                    cm.content.push('\n');
                }
                prev_was_tool = false;
                out.push(cm);
            } else {
                let wrapped = format!("<tool_response>\n{}\n</tool_response>", cm.content);
                if prev_was_tool && out.last().is_some_and(|m: &ChatMessage| m.role == "user") {
                    if let Some(last) = out.last_mut() {
                        last.content.push('\n');
                        last.content.push_str(&wrapped);
                        if cm.cache_breakpoint {
                            last.cache_breakpoint = true;
                        }
                    }
                } else {
                    cm.role = "user".into();
                    cm.content = wrapped;
                    out.push(cm);
                    prev_was_tool = true;
                }
            }
        } else {
            prev_was_tool = false;
            out.push(cm);
        }
    }

    if let Some(tools) = body
        .get("tools")
        .and_then(Value::as_array)
        .filter(|t| !t.is_empty())
    {
        if style == ChatTemplateStyle::Inkling {
            inject_inkling_tools(&mut out, tools);
        } else if style == ChatTemplateStyle::Harmony {
            inject_harmony_tools(&mut out, tools);
        } else {
            inject_tools_into_system(&mut out, tools, style);
        }
    }
    out
}

fn inject_inkling_tools(out: &mut Vec<ChatMessage>, tools: &[Value]) {
    let mut specs = Vec::with_capacity(tools.len());
    for tool in tools {
        let fn_val = tool.get("function").unwrap_or(tool);
        let description = fn_val
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("");
        let name = fn_val
            .get("name")
            .cloned()
            .unwrap_or_else(|| Value::String(String::new()));
        let parameters = fn_val
            .get("parameters")
            .filter(|v| !v.is_null())
            .cloned()
            .unwrap_or_else(|| Value::Object(Map::new()));
        let tool_type = tool
            .get("type")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("function");

        let mut spec = Map::new();
        spec.insert("description".into(), Value::String(description.to_owned()));
        spec.insert("name".into(), name);
        spec.insert("parameters".into(), sort_json_keys(&parameters));
        spec.insert("type".into(), Value::String(tool_type.to_owned()));
        specs.push(Value::Object(spec));
    }
    let json_str = serde_json::to_string(&Value::Array(specs)).unwrap_or_else(|_| "[]".to_owned());
    out.insert(0, ChatMessage::new("tool_declare", json_str));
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
                    let req: Vec<&str> = spec
                        .get("required")
                        .and_then(Value::as_array)
                        .map(|a| a.iter().filter_map(Value::as_str).collect())
                        .unwrap_or_default();
                    let mut s = String::from("{\n");
                    for (idx, (k, v)) in props.iter().enumerate() {
                        s.push_str(k);
                        if !req.contains(&k.as_str()) {
                            s.push('?');
                        }
                        s.push_str(": ");
                        s.push_str(&render_harmony_ts_type(v));
                        if idx + 1 < props.len() {
                            s.push_str(", ");
                        }
                    }
                    s.push('}');
                    s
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

fn inject_harmony_tools(out: &mut Vec<ChatMessage>, tools: &[Value]) {
    let mut ts = String::from("## functions\n\nnamespace functions {\n\n");
    for tool in tools {
        let fn_val = tool.get("function").unwrap_or(tool);
        let desc = fn_val
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("");
        let name = fn_val.get("name").and_then(Value::as_str).unwrap_or("");
        if !desc.is_empty() {
            ts.push_str("// ");
            ts.push_str(desc);
            ts.push('\n');
        }
        ts.push_str("type ");
        ts.push_str(name);
        ts.push_str(" = ");
        if let Some(props) = fn_val
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(Value::as_object)
        {
            let req: Vec<&str> = fn_val
                .get("parameters")
                .and_then(|p| p.get("required"))
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_str).collect())
                .unwrap_or_default();
            ts.push_str("(_: {\n");
            for (k, v) in props {
                if let Some(pdesc) = v.get("description").and_then(Value::as_str) {
                    if !pdesc.is_empty() {
                        ts.push_str("// ");
                        ts.push_str(pdesc);
                        ts.push('\n');
                    }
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
        } else {
            ts.push_str("() => any;\n\n");
        }
    }
    ts.push_str("} // namespace functions");
    out.insert(0, ChatMessage::new("tool_declare", ts));
}

fn inject_tools_into_system(out: &mut Vec<ChatMessage>, tools: &[Value], style: ChatTemplateStyle) {
    let mut block = String::new();
    if style == ChatTemplateStyle::Glm4 {
        block.push_str(
            "# Tools\n\n\
            You may call one or more functions to assist with the user query.\n\n\
            You are provided with function signatures within <tools></tools> XML tags:\n\
            <tools>\n",
        );
        for t in tools {
            block.push_str(&t.to_string());
            block.push('\n');
        }
        block.push_str(
            "</tools>\n\n\
            For each function call, output the function name and arguments within the following XML format:\n\
            <tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>",
        );
    } else if style.uses_xml_tool_calls() {
        block.push_str("# Tools\n\nYou have access to the following functions:\n\n<tools>\n");
        for t in tools {
            block.push_str(&t.to_string());
            block.push('\n');
        }
        block.push_str(
            "</tools>\n\n\
            If you choose to call a function ONLY reply in the following format with NO suffix:\n\n\
            <tool_call>\n\
            <function=example_function_name>\n\
            <parameter=example_parameter_1>\nvalue_1\n</parameter>\n\
            <parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n\
            </function>\n\
            </tool_call>\n\n\
            <IMPORTANT>\nReminder:\n\
            - Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n\
            - Required parameters MUST be specified\n\
            - You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n\
            - If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n\
            </IMPORTANT>",
        );
    } else {
        block.push_str(
            "# Tools\n\n\
            You may call one or more functions to assist with the user query.\n\n\
            You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        );
        for t in tools {
            block.push_str(&t.to_string());
            block.push('\n');
        }
        block.push_str(
            "</tools>\n\n\
            For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n\
            <tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
        );
    }

    if out.first().is_some_and(|m| m.role == "system") {
        if !out[0].content.is_empty() {
            out[0].content.push_str("\n\n");
        }
        out[0].content.push_str(&block);
    } else {
        out.insert(0, ChatMessage::new("system", block));
    }
}

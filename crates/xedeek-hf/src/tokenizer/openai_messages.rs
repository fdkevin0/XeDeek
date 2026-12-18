//! OpenAI `/v1/chat/completions` message and `tools` normalization.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde_json::{json, Map, Value};

use crate::tokenizer::bpe::ChatTemplateStyle;
use crate::tokenizer::chat_template::{trim_leading_rn, trim_rn, ChatMessage};

fn str_field<'a>(obj: &'a Value, key: &str) -> Option<&'a str> {
    obj.get(key).and_then(Value::as_str)
}

fn non_empty_str<'a>(obj: &'a Value, key: &str) -> Option<&'a str> {
    str_field(obj, key).filter(|s| !s.is_empty())
}

fn sort_json_keys(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let sorted: BTreeMap<&str, Value> = map
                .iter()
                .map(|(k, v)| (k.as_str(), sort_json_keys(v)))
                .collect();
            Value::Object(sorted.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
        }
        Value::Array(arr) => Value::Array(arr.iter().map(sort_json_keys).collect()),
        other => other.clone(),
    }
}

fn has_ephemeral_cache_control(obj: &Value) -> bool {
    obj.get("cache_control")
        .and_then(|cc| str_field(cc, "type"))
        == Some("ephemeral")
}

fn extract_content_and_breakpoint(msg: &Value, cm: &mut ChatMessage) {
    let Some(c) = msg.get("content") else {
        return;
    };
    if let Some(s) = c.as_str() {
        s.clone_into(&mut cm.content);
    } else if let Some(arr) = c.as_array() {
        for part in arr.iter().filter(|p| p.is_object()) {
            cm.cache_breakpoint |= has_ephemeral_cache_control(part);
            if str_field(part, "type") == Some("text") {
                if let Some(txt) = str_field(part, "text") {
                    cm.content.push_str(txt);
                }
            }
        }
    }
}

fn lookup_tool_name_by_call_id(msgs: &[Value], call_id: &str) -> Option<String> {
    msgs.iter()
        .filter(|prev| str_field(prev, "role") == Some("assistant"))
        .filter_map(|prev| prev.get("tool_calls").and_then(Value::as_array))
        .flatten()
        .find(|tc| str_field(tc, "id") == Some(call_id))
        .and_then(|tc| tc.get("function").and_then(|f| non_empty_str(f, "name")))
        .map(str::to_owned)
}

fn format_inkling_tool_call(out: &mut String, fn_name: &str, args_val: &Value) {
    let args_obj = if args_val.is_object() {
        sort_json_keys(args_val)
    } else {
        Value::Object(Map::new())
    };
    let name_json = serde_json::to_string(fn_name).unwrap_or_else(|_| "\"\"".to_owned());
    let args_json = serde_json::to_string(&args_obj).unwrap_or_else(|_| "{}".to_owned());
    let _ = write!(
        out,
        "<|message_model|>{fn_name}<|content_invoke_tool_json|>{{\"name\":{name_json},\"args\":{args_json}}}<|end_message|>"
    );
}

fn format_harmony_tool_call(out: &mut String, fn_name: &str, args_val: &Value) {
    let args_json = serde_json::to_string(args_val).unwrap_or_else(|_| "{}".to_owned());
    let _ = write!(
        out,
        "<|start|>assistant to=functions.{fn_name}<|channel|>commentary json<|message|>{args_json}<|call|>"
    );
}

fn append_json_or_str(out: &mut String, v: &Value) {
    match v.as_str() {
        Some(s) => out.push_str(s),
        None => out.push_str(&v.to_string()),
    }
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
        if style == ChatTemplateStyle::Mistral5 {
            let args_json = serde_json::to_string(&args_val).unwrap_or_else(|_| "{}".to_owned());
            let _ = write!(
                cm.tool_calls_markup,
                "[TOOL_CALLS]{fn_name}[ARGS]{args_json}"
            );
            continue;
        }

        if !cm.content.is_empty() {
            cm.content.push('\n');
        }
        if style == ChatTemplateStyle::Glm4 {
            let _ = write!(cm.content, "<tool_call>{fn_name}");
            if let Some(obj) = args_val.as_object() {
                for (k, v) in obj {
                    let _ = write!(cm.content, "<arg_key>{k}</arg_key><arg_value>");
                    append_json_or_str(&mut cm.content, v);
                    cm.content.push_str("</arg_value>");
                }
            }
            cm.content.push_str("</tool_call>");
        } else if style.uses_xml_tool_calls() {
            let _ = write!(cm.content, "<tool_call>\n<function={fn_name}>");
            if let Some(obj) = args_val.as_object() {
                for (k, v) in obj {
                    let _ = write!(cm.content, "\n<parameter={k}>\n");
                    append_json_or_str(&mut cm.content, v);
                    cm.content.push_str("\n</parameter>");
                }
            }
            cm.content.push_str("\n</function>\n</tool_call>");
        } else {
            let call_json = json!({ "name": fn_name, "arguments": args_val });
            let _ = write!(cm.content, "<tool_call>\n{call_json}\n</tool_call>");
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
    let is_protocol_style = matches!(
        style,
        ChatTemplateStyle::Inkling | ChatTemplateStyle::Harmony
    );

    let mut prev_was_tool = false;
    for msg in msgs.iter().filter(|m| m.is_object()) {
        let mut cm = ChatMessage {
            role: str_field(msg, "role").unwrap_or("user").to_owned(),
            name: non_empty_str(msg, "name").map(str::to_owned),
            cache_breakpoint: has_ephemeral_cache_control(msg),
            ..Default::default()
        };
        extract_content_and_breakpoint(msg, &mut cm);

        match cm.role.as_str() {
            "assistant" => {
                if let Some(r) =
                    str_field(msg, "reasoning_content").or_else(|| str_field(msg, "reasoning"))
                {
                    r.clone_into(&mut cm.reasoning_content);
                }
                if !is_protocol_style {
                    if cm.reasoning_content.is_empty() {
                        if let Some(open) = cm.content.find("<think>") {
                            let body_start = open + "<think>".len();
                            if let Some(rel_close) = cm.content[body_start..].find("</think>") {
                                let close = body_start + rel_close;
                                cm.content[body_start..close].clone_into(&mut cm.reasoning_content);
                                cm.content = format!(
                                    "{}{}",
                                    &cm.content[..open],
                                    &cm.content[close + "</think>".len()..]
                                );
                            }
                        }
                    }
                    let trimmed_r = trim_rn(&cm.reasoning_content).to_owned();
                    cm.reasoning_content = trimmed_r;
                    let trimmed_c = trim_leading_rn(&cm.content).to_owned();
                    cm.content = trimmed_c;
                }
                format_assistant_tool_calls(msg, &mut cm, style);
                prev_was_tool = false;
                out.push(cm);
            }
            "tool" => {
                if is_protocol_style {
                    if cm.name.is_none() {
                        if let Some(call_id) = non_empty_str(msg, "tool_call_id") {
                            cm.name = lookup_tool_name_by_call_id(msgs, call_id);
                        }
                    }
                    prev_was_tool = false;
                    out.push(cm);
                } else if matches!(style, ChatTemplateStyle::Glm4 | ChatTemplateStyle::Mistral5) {
                    prev_was_tool = false;
                    out.push(cm);
                } else if style.uses_native_tool_role() {
                    if !cm.content.ends_with('\n') {
                        cm.content.push('\n');
                    }
                    prev_was_tool = false;
                    out.push(cm);
                } else {
                    let wrapped = format!("<tool_response>\n{}\n</tool_response>", cm.content);
                    if prev_was_tool && out.last().is_some_and(|m: &ChatMessage| m.role == "user") {
                        if let Some(last) = out.last_mut() {
                            let _ = write!(last.content, "\n{wrapped}");
                            last.cache_breakpoint |= cm.cache_breakpoint;
                        }
                    } else {
                        cm.role = "user".into();
                        cm.content = wrapped;
                        out.push(cm);
                        prev_was_tool = true;
                    }
                }
            }
            _ => {
                prev_was_tool = false;
                out.push(cm);
            }
        }
    }

    if let Some(tools) = body
        .get("tools")
        .and_then(Value::as_array)
        .filter(|t| !t.is_empty())
    {
        match style {
            ChatTemplateStyle::Inkling => inject_inkling_tools(&mut out, tools),
            ChatTemplateStyle::Harmony => inject_harmony_tools(&mut out, tools),
            ChatTemplateStyle::Mistral5 => inject_mistral5_tools(&mut out, tools),
            _ => inject_tools_into_system(&mut out, tools, style),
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

fn inject_mistral5_tools(out: &mut Vec<ChatMessage>, tools: &[Value]) {
    let mut specs = Vec::with_capacity(tools.len());
    for tool in tools {
        let fn_val = tool.get("function").unwrap_or(tool);
        let name = fn_val.get("name").and_then(Value::as_str).unwrap_or("");
        let description = fn_val
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("");
        let parameters = fn_val
            .get("parameters")
            .filter(|v| !v.is_null())
            .cloned()
            .unwrap_or_else(|| Value::Object(Map::new()));
        specs.push(json!({
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            }
        }));
    }
    let json_str = serde_json::to_string(&Value::Array(specs)).unwrap_or_else(|_| "[]".to_owned());
    out.insert(0, ChatMessage::new("tool_declare", json_str));
}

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

fn inject_harmony_tools(out: &mut Vec<ChatMessage>, tools: &[Value]) {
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
    out.insert(0, ChatMessage::new("tool_declare", ts));
}

fn inject_tools_into_system(out: &mut Vec<ChatMessage>, tools: &[Value], style: ChatTemplateStyle) {
    let (header, footer) = if style == ChatTemplateStyle::Glm4 {
        (
            "# Tools\n\n\
            You may call one or more functions to assist with the user query.\n\n\
            You are provided with function signatures within <tools></tools> XML tags:\n\
            <tools>\n",
            "</tools>\n\n\
            For each function call, output the function name and arguments within the following XML format:\n\
            <tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>",
        )
    } else if style.uses_xml_tool_calls() {
        (
            "# Tools\n\nYou have access to the following functions:\n\n<tools>\n",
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
        )
    } else {
        (
            "# Tools\n\n\
            You may call one or more functions to assist with the user query.\n\n\
            You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
            "</tools>\n\n\
            For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n\
            <tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
        )
    };
    let mut block = String::from(header);
    for t in tools {
        block.push_str(&t.to_string());
        block.push('\n');
    }
    block.push_str(footer);

    if out.first().is_some_and(|m| m.role == "system") {
        if !out[0].content.is_empty() {
            out[0].content.push_str("\n\n");
        }
        out[0].content.push_str(&block);
    } else {
        out.insert(0, ChatMessage::new("system", block));
    }
}

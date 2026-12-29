//! Protocol-native `llguidance` Lark grammar compilation for constrained `tool_choice`.

use std::fmt::Write as _;

use serde_json::{json, Value};
use xedeek_frontend::tokenizer::{ChatProtocol, ModelTokenizer};
use xedeek_runtime::sampler::{validate_json_schema, ResponseFormatMode};

use crate::openai::{ToolChoice, ToolDef};

fn lark_lit(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_owned())
}

fn normalized_params_schema(params: Option<&Value>) -> Value {
    let base = params
        .filter(|v| v.is_object())
        .cloned()
        .unwrap_or_else(|| json!({ "type": "object" }));
    if validate_json_schema(&base).is_ok() {
        base
    } else {
        json!({ "type": "object" })
    }
}

fn json_tool_call_schema(name: &str, params: Option<&Value>) -> String {
    let schema = json!({
        "type": "object",
        "properties": {
            "name": { "const": name },
            "arguments": normalized_params_schema(params),
        },
        "required": ["name", "arguments"],
        "additionalProperties": false,
    });
    schema.to_string()
}

fn qwen4_param_value_rule(prop: &Value) -> String {
    let ty = prop.get("type").and_then(Value::as_str);
    match ty {
        Some("integer" | "number" | "boolean" | "array" | "object") => {
            if validate_json_schema(prop).is_ok() {
                format!("%json {prop}")
            } else {
                r"/(?:[^<]|<[^\/])*/".to_owned()
            }
        }
        Some("string") => {
            if let Some(vals) = prop.get("enum").and_then(Value::as_array) {
                let literals: Vec<String> = vals
                    .iter()
                    .filter_map(Value::as_str)
                    .map(lark_lit)
                    .collect();
                if !literals.is_empty() {
                    return format!("({})", literals.join(" | "));
                }
            }
            r"/(?:[^<]|<[^\/])*/".to_owned()
        }
        _ => r"/(?:[^<]|<[^\/])*/".to_owned(),
    }
}

fn qwen4_tool_rule(tool: &ToolDef) -> String {
    let mut out = format!("\"\\n<function={}>\\n\"", escape_lit_inner(&tool.name));
    let Some(props) = tool
        .parameters
        .as_ref()
        .and_then(|p| p.get("properties"))
        .and_then(Value::as_object)
    else {
        out.push_str(
            r#" ("<parameter=" /[A-Za-z_][A-Za-z0-9_-]*/ ">\n" /(?:[^<]|<[^\/])*/ "\n</parameter>\n")* "</function>\n""#,
        );
        return out;
    };
    let required: Vec<&str> = tool
        .parameters
        .as_ref()
        .and_then(|p| p.get("required"))
        .and_then(Value::as_array)
        .map_or_default(|arr| arr.iter().filter_map(Value::as_str).collect());
    for (k, prop) in props {
        let val = qwen4_param_value_rule(prop);
        let clause = format!(
            "\"<parameter={}>\\n\" {val} \"\\n</parameter>\\n\"",
            escape_lit_inner(k)
        );
        if required.contains(&k.as_str()) {
            let _ = write!(out, " {clause}");
        } else {
            let _ = write!(out, " ({clause})?");
        }
    }
    out.push_str(r#" "</function>\n""#);
    out
}

fn escape_lit_inner(s: &str) -> String {
    let quoted = lark_lit(s);
    quoted[1..quoted.len().saturating_sub(1)].to_owned()
}

fn token_or_lit(tokenizer: &ModelTokenizer, marker: &str) -> String {
    tokenizer
        .token_to_id(marker)
        .and_then(|id| u32::try_from(id).ok())
        .map_or_else(|| lark_lit(marker), |id| format!("<[{id}]>"))
}

/// Builds a protocol-native `llguidance` Lark grammar constraining output to valid tool calls
/// matching `tool_choice` and `tools`. Returns `None` for unconstrained `Auto` / `None`.
#[must_use]
pub(crate) fn build_tool_choice_grammar(
    protocol: ChatProtocol,
    tokenizer: &ModelTokenizer,
    tools: &[ToolDef],
    tool_choice: &ToolChoice,
) -> Option<ResponseFormatMode> {
    let selected: Vec<&ToolDef> = match tool_choice {
        ToolChoice::Auto | ToolChoice::None => return None,
        ToolChoice::Required => tools.iter().collect(),
        ToolChoice::Function(name) => tools.iter().filter(|t| t.name == *name).collect(),
    };
    if selected.is_empty() {
        return None;
    }
    let allow_multiple = matches!(tool_choice, ToolChoice::Required);
    let mut lark = String::new();
    let alts: Vec<String> = (0..selected.len()).map(|i| format!("fn_{i}")).collect();
    let alt_expr = alts.join(" | ");

    match protocol {
        ChatProtocol::Jinja | ChatProtocol::JinjaParts | ChatProtocol::DeepseekV3 => {
            let open = token_or_lit(tokenizer, "<tool_call>");
            let close = token_or_lit(tokenizer, "</tool_call>");
            if allow_multiple {
                lark.push_str("start: call (\"\\n\"? call)*\n");
            } else {
                lark.push_str("start: call\n");
            }
            let _ = writeln!(lark, r"call: {open} /\n?/ ({alt_expr}) /\n?/ {close}");
            for (i, tool) in selected.iter().enumerate() {
                let schema = json_tool_call_schema(&tool.name, tool.parameters.as_ref());
                let _ = writeln!(lark, "fn_{i}: %json {schema}");
            }
        }
        ChatProtocol::Mistral5 => {
            let open = token_or_lit(tokenizer, "[TOOL_CALLS]");
            let args = token_or_lit(tokenizer, "[ARGS]");
            if allow_multiple {
                lark.push_str("start: call+\n");
            } else {
                lark.push_str("start: call\n");
            }
            let _ = writeln!(lark, "call: {open} ({alt_expr})");
            for (i, tool) in selected.iter().enumerate() {
                let params = normalized_params_schema(tool.parameters.as_ref());
                let _ = writeln!(
                    lark,
                    "fn_{i}: {} {args} %json {params}",
                    lark_lit(&tool.name)
                );
            }
        }
        ChatProtocol::Qwen4 => {
            let open = token_or_lit(tokenizer, "<tool_call>");
            let close = token_or_lit(tokenizer, "</tool_call>");
            if allow_multiple {
                lark.push_str("start: call (\"\\n\"? call)*\n");
            } else {
                lark.push_str("start: call\n");
            }
            let _ = writeln!(lark, "call: {open} ({alt_expr}) {close}");
            for (i, tool) in selected.iter().enumerate() {
                let _ = writeln!(lark, "fn_{i}: {}", qwen4_tool_rule(tool));
            }
        }
        ChatProtocol::Inkling => {
            let open = token_or_lit(tokenizer, "<|content_invoke_tool_json|>");
            let close = token_or_lit(tokenizer, "<|end_message|>");
            if allow_multiple {
                lark.push_str("start: call+\n");
            } else {
                lark.push_str("start: call\n");
            }
            let _ = writeln!(lark, "call: {open} ({alt_expr}) {close}");
            for (i, tool) in selected.iter().enumerate() {
                let schema = json_tool_call_schema(&tool.name, tool.parameters.as_ref());
                let _ = writeln!(lark, "fn_{i}: %json {schema}");
            }
        }
        ChatProtocol::Harmony => {
            let channel = token_or_lit(tokenizer, "<|channel|>");
            let constrain = token_or_lit(tokenizer, "<|constrain|>");
            let message = token_or_lit(tokenizer, "<|message|>");
            let call_end = token_or_lit(tokenizer, "<|call|>");
            // `<|call|>` is a Harmony stop token, so a single call terminates cleanly.
            let _ = writeln!(
                lark,
                r#"start: {channel} "commentary to=functions." ({alt_expr}) {call_end}"#
            );
            for (i, tool) in selected.iter().enumerate() {
                let params = normalized_params_schema(tool.parameters.as_ref());
                let _ = writeln!(
                    lark,
                    r#"fn_{i}: {} " " {constrain} "json" {message} %json {params}"#,
                    lark_lit(&tool.name)
                );
            }
        }
    }
    Some(ResponseFormatMode::LarkGrammar(lark))
}

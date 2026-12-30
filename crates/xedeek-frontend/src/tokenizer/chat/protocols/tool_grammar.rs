//! Protocol-native `llguidance` Lark grammar synthesis for constrained `tool_choice`.

use std::fmt::Write as _;

use serde_json::{json, Value};
use xedeek_core::model_registry::ChatProtocol;

/// Lightweight borrowed tool definition for protocol-native Lark grammar synthesis.
#[derive(Debug, Clone, Copy)]
pub struct ToolSpec<'a> {
    /// Function/tool name exposed to the model.
    pub name: &'a str,
    /// Optional JSON Schema object describing the tool's parameters.
    pub parameters: Option<&'a Value>,
}

fn lark_lit(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_owned())
}

fn normalized_params_schema(
    params: Option<&Value>,
    is_valid_schema: &impl Fn(&Value) -> bool,
) -> Value {
    let base = params
        .filter(|v| v.is_object())
        .cloned()
        .unwrap_or_else(|| json!({ "type": "object" }));
    if is_valid_schema(&base) {
        base
    } else {
        json!({ "type": "object" })
    }
}

fn json_tool_call_schema(
    name: &str,
    params: Option<&Value>,
    is_valid_schema: &impl Fn(&Value) -> bool,
) -> String {
    json!({
        "type": "object",
        "properties": {
            "name": { "const": name },
            "arguments": normalized_params_schema(params, is_valid_schema),
        },
        "required": ["name", "arguments"],
        "additionalProperties": false,
    })
    .to_string()
}

// Lazy `suffix` keeps `</parameter>\n` visible in one DFA so a framing `\n` never
// deadlocks greedy lexing against `</parameter>\n` across split or merged BPE tokens.
const QWEN4_STR_RULE: &str = r#"qwen4_str[suffix="</parameter>\n"]: /(?s:.*)/"#;

fn qwen4_structured_param_rule(
    prop: &Value,
    is_valid_schema: &impl Fn(&Value) -> bool,
) -> Option<String> {
    match prop.get("type").and_then(Value::as_str) {
        Some("integer" | "number" | "boolean" | "array" | "object") if is_valid_schema(prop) => {
            Some(format!("%json {prop}"))
        }
        Some("string") => {
            let literals: Vec<String> = prop
                .get("enum")
                .and_then(Value::as_array)?
                .iter()
                .filter_map(Value::as_str)
                .map(lark_lit)
                .collect();
            (!literals.is_empty()).then(|| format!("({})", literals.join(" | ")))
        }
        _ => None,
    }
}

fn qwen4_tool_rule(
    tool: &ToolSpec<'_>,
    is_valid_schema: &impl Fn(&Value) -> bool,
) -> (String, bool) {
    let mut out = format!("\"\\n<function={}>\\n\"", escape_lit_inner(tool.name));
    let Some(props) = tool
        .parameters
        .and_then(|p| p.get("properties"))
        .and_then(Value::as_object)
    else {
        out.push_str(
            r#" ("<parameter=" /[A-Za-z_][A-Za-z0-9_-]*/ ">\n" qwen4_str)* "</function>\n""#,
        );
        return (out, true);
    };
    let required: Vec<&str> = tool
        .parameters
        .and_then(|p| p.get("required"))
        .and_then(Value::as_array)
        .map_or_default(|arr| arr.iter().filter_map(Value::as_str).collect());
    let mut uses_str = false;
    for (k, prop) in props {
        let key = escape_lit_inner(k);
        let clause = if let Some(val) = qwen4_structured_param_rule(prop, is_valid_schema) {
            format!("\"<parameter={key}>\\n\" {val} /\\n?/ \"</parameter>\\n\"")
        } else {
            uses_str = true;
            format!("\"<parameter={key}>\\n\" qwen4_str")
        };
        if required.contains(&k.as_str()) {
            let _ = write!(out, " {clause}");
        } else {
            let _ = write!(out, " ({clause})?");
        }
    }
    out.push_str(r#" "</function>\n""#);
    (out, uses_str)
}

fn escape_lit_inner(s: &str) -> String {
    let quoted = lark_lit(s);
    quoted[1..quoted.len().saturating_sub(1)].to_owned()
}

fn token_or_lit(token_to_id: &impl Fn(&str) -> Option<i32>, marker: &str) -> String {
    token_to_id(marker)
        .and_then(|id| u32::try_from(id).ok())
        .map_or_else(|| lark_lit(marker), |id| format!("<[{id}]>"))
}

/// Builds a protocol-native `llguidance` Lark grammar constraining output to valid tool calls
/// matching `tools` (pre-filtered by the caller's `tool_choice`).
///
/// Returns `None` when `tools` is empty. `token_to_id` resolves control markers (such as
/// `<tool_call>`) to vocabulary IDs when present, and `is_valid_schema` validates embedded
/// `%json` parameter schemas (callers typically pass `|v| validate_json_schema(v).is_ok()`).
#[must_use]
pub fn build_tool_grammar(
    protocol: ChatProtocol,
    token_to_id: impl Fn(&str) -> Option<i32>,
    tools: &[ToolSpec<'_>],
    allow_multiple: bool,
    is_valid_schema: impl Fn(&Value) -> bool,
) -> Option<String> {
    if tools.is_empty() {
        return None;
    }
    let mut lark = String::new();
    let alts: Vec<String> = (0..tools.len()).map(|i| format!("fn_{i}")).collect();
    let alt_expr = alts.join(" | ");

    match protocol {
        ChatProtocol::Jinja | ChatProtocol::JinjaParts | ChatProtocol::DeepseekV3 => {
            let open = token_or_lit(&token_to_id, "<tool_call>");
            let close = token_or_lit(&token_to_id, "</tool_call>");
            if allow_multiple {
                lark.push_str("start: call (\"\\n\"? call)*\n");
            } else {
                lark.push_str("start: call\n");
            }
            let _ = writeln!(lark, r"call: {open} /\n?/ ({alt_expr}) /\n?/ {close}");
            for (i, tool) in tools.iter().enumerate() {
                let schema = json_tool_call_schema(tool.name, tool.parameters, &is_valid_schema);
                let _ = writeln!(lark, "fn_{i}: %json {schema}");
            }
        }
        ChatProtocol::Mistral5 => {
            let open = token_or_lit(&token_to_id, "[TOOL_CALLS]");
            let args = token_or_lit(&token_to_id, "[ARGS]");
            if allow_multiple {
                lark.push_str("start: call+\n");
            } else {
                lark.push_str("start: call\n");
            }
            let _ = writeln!(lark, "call: {open} ({alt_expr})");
            for (i, tool) in tools.iter().enumerate() {
                let params = normalized_params_schema(tool.parameters, &is_valid_schema);
                let _ = writeln!(
                    lark,
                    "fn_{i}: {} {args} %json {params}",
                    lark_lit(tool.name)
                );
            }
        }
        ChatProtocol::Qwen4 => {
            let open = token_or_lit(&token_to_id, "<tool_call>");
            let close = token_or_lit(&token_to_id, "</tool_call>");
            if allow_multiple {
                lark.push_str("start: call (\"\\n\"? call)*\n");
            } else {
                lark.push_str("start: call\n");
            }
            let _ = writeln!(lark, "call: {open} ({alt_expr}) {close}");
            let mut uses_str = false;
            for (i, tool) in tools.iter().enumerate() {
                let (rule, tool_uses_str) = qwen4_tool_rule(tool, &is_valid_schema);
                uses_str |= tool_uses_str;
                let _ = writeln!(lark, "fn_{i}: {rule}");
            }
            if uses_str {
                let _ = writeln!(lark, "{QWEN4_STR_RULE}");
            }
        }
        ChatProtocol::Inkling => {
            let open = token_or_lit(&token_to_id, "<|content_invoke_tool_json|>");
            let close = token_or_lit(&token_to_id, "<|end_message|>");
            if allow_multiple {
                lark.push_str("start: call+\n");
            } else {
                lark.push_str("start: call\n");
            }
            let _ = writeln!(lark, "call: {open} ({alt_expr}) {close}");
            for (i, tool) in tools.iter().enumerate() {
                let schema = json_tool_call_schema(tool.name, tool.parameters, &is_valid_schema);
                let _ = writeln!(lark, "fn_{i}: %json {schema}");
            }
        }
        ChatProtocol::Harmony => {
            let channel = token_or_lit(&token_to_id, "<|channel|>");
            let constrain = token_or_lit(&token_to_id, "<|constrain|>");
            let message = token_or_lit(&token_to_id, "<|message|>");
            let call_end = token_or_lit(&token_to_id, "<|call|>");
            // `<|call|>` is a Harmony stop token, so a single call terminates cleanly.
            let _ = writeln!(
                lark,
                r#"start: {channel} "commentary to=functions." ({alt_expr}) {call_end}"#
            );
            for (i, tool) in tools.iter().enumerate() {
                let params = normalized_params_schema(tool.parameters, &is_valid_schema);
                let _ = writeln!(
                    lark,
                    r#"fn_{i}: {} " " {constrain} "json" {message} %json {params}"#,
                    lark_lit(tool.name)
                );
            }
        }
    }
    Some(lark)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_token_id(marker: &str) -> Option<i32> {
        match marker {
            "<tool_call>" => Some(305),
            "</tool_call>" => Some(306),
            _ => None,
        }
    }

    #[test]
    fn build_tool_grammar_synthesizes_protocol_grammars_and_handles_empty() {
        assert_eq!(
            build_tool_grammar(ChatProtocol::Qwen4, sample_token_id, &[], false, |_| true),
            None
        );

        let params = json!({
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "count": {"type": "integer"}
            },
            "required": ["city"]
        });
        let spec = [ToolSpec {
            name: "get_weather",
            parameters: Some(&params),
        }];

        let qwen = build_tool_grammar(ChatProtocol::Qwen4, sample_token_id, &spec, false, |_| true)
            .expect("qwen4 grammar");
        assert!(qwen.contains("<[305]>"));
        assert!(qwen.contains("<[306]>"));
        assert!(qwen.contains("<function=get_weather>"));
        assert!(qwen.contains("qwen4_str"));

        let mistral =
            build_tool_grammar(ChatProtocol::Mistral5, sample_token_id, &spec, true, |_| {
                true
            })
            .expect("mistral5 grammar");
        assert!(mistral.contains("start: call+"));
        assert!(mistral.contains("[TOOL_CALLS]"));

        let harmony =
            build_tool_grammar(ChatProtocol::Harmony, sample_token_id, &spec, false, |_| {
                false
            })
            .expect("harmony grammar");
        assert!(harmony.contains("commentary to=functions."));
        // Invalid schema callback falls back to generic `{"type":"object"}`.
        assert!(harmony.contains(r#"%json {"type":"object"}"#));
    }
}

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

// Lazy `suffix` keeps `</parameter>\n` visible in one DFA so a framing `\n` never
// deadlocks greedy lexing against `</parameter>\n` across split or merged BPE tokens.
const QWEN4_STR_RULE: &str = r#"qwen4_str[suffix="</parameter>\n"]: /(?s:.*)/"#;

fn qwen4_structured_param_rule(prop: &Value) -> Option<String> {
    match prop.get("type").and_then(Value::as_str) {
        Some("integer" | "number" | "boolean" | "array" | "object")
            if validate_json_schema(prop).is_ok() =>
        {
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

fn qwen4_tool_rule(tool: &ToolDef) -> (String, bool) {
    let mut out = format!("\"\\n<function={}>\\n\"", escape_lit_inner(&tool.name));
    let Some(props) = tool
        .parameters
        .as_ref()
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
        .as_ref()
        .and_then(|p| p.get("required"))
        .and_then(Value::as_array)
        .map_or_default(|arr| arr.iter().filter_map(Value::as_str).collect());
    let mut uses_str = false;
    for (k, prop) in props {
        let key = escape_lit_inner(k);
        let clause = if let Some(val) = qwen4_structured_param_rule(prop) {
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
            let mut uses_str = false;
            for (i, tool) in selected.iter().enumerate() {
                let (rule, tool_uses_str) = qwen4_tool_rule(tool);
                uses_str |= tool_uses_str;
                let _ = writeln!(lark, "fn_{i}: {rule}");
            }
            if uses_str {
                let _ = writeln!(lark, "{QWEN4_STR_RULE}");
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

#[cfg(test)]
mod tests {
    use super::*;
    use xedeek_frontend::tokenizer::{build_byte_level_vocab, ChatStreamParser};
    use xedeek_runtime::sampler::{StructuredOutputFactory, StructuredOutputMask};

    const QWEN4_EOS: u32 = 302;

    fn qwen4_bpe_tokenizer() -> ModelTokenizer {
        let specs: &[(&str, u32, bool)] = &[
            ("<|im_start|>", 301, true),
            ("<|im_end|>", QWEN4_EOS, true),
            ("<think>", 303, true),
            ("</think>", 304, true),
            ("<tool_call>", 305, true),
            ("</tool_call>", 306, true),
            ("<function=get_weather>\n", 310, false),
            ("<parameter=city>\n", 311, false),
            ("Tokyo", 312, false),
            ("</", 313, false),
            ("parameter>\n", 314, false),
            ("<parameter=unit>\n", 315, false),
            ("celsius", 316, false),
            ("</function>\n", 317, false),
            ("\n</", 318, false),
            ("Japan", 319, false),
            ("<b>", 320, false),
            ("</b>", 321, false),
            ("<parameter=count>\n", 322, false),
            ("42", 323, false),
            ("<parameter=meta>\n", 324, false),
            ("{\"a\":1}", 325, false),
        ];
        let added: Vec<Value> = specs
            .iter()
            .map(|&(c, id, sp)| json!({"id": id, "content": c, "special": sp}))
            .collect();
        ModelTokenizer::with_metadata(
            json!({
                "version": "2.0",
                "model": {
                    "type": "BPE",
                    "byte_level": true,
                    "vocab": build_byte_level_vocab(),
                    "merges": []
                },
                "added_tokens": added
            }),
            &json!({"tokenizer_class": "Qwen4Tokenizer", "eos_token": "<|im_end|>"}),
            None,
        )
        .expect("qwen4 test tokenizer")
    }

    fn tok_id(tok: &ModelTokenizer, piece: &str) -> u32 {
        if let Some(id) = tok.token_to_id(piece) {
            return u32::try_from(id).expect("non-negative token id");
        }
        let ids = tok.bpe().encode(piece).expect("encode single-byte piece");
        assert_eq!(
            ids.len(),
            1,
            "expected single token for {piece:?}, got {ids:?}"
        );
        u32::try_from(ids[0]).expect("non-negative token id")
    }

    fn is_token_allowed(mask: &StructuredOutputMask, vocab_len: usize, id: u32) -> bool {
        let mut logits = vec![0.0f32; vocab_len];
        mask.mask_logits(&mut logits);
        logits[id as usize].is_finite()
    }

    fn build_qwen4_mask(
        tok: &ModelTokenizer,
        tools: &[ToolDef],
        choice: &ToolChoice,
    ) -> StructuredOutputMask {
        let mode =
            build_tool_choice_grammar(ChatProtocol::Qwen4, tok, tools, choice).expect("grammar");
        let factory =
            StructuredOutputFactory::new(&tok.vocab_pieces(), Some(QWEN4_EOS)).expect("factory");
        factory
            .create_mask(&mode)
            .expect("compile qwen4 grammar")
            .expect("constrained")
    }

    fn advance_pieces(
        tok: &ModelTokenizer,
        mask: &mut StructuredOutputMask,
        pieces: &[&str],
    ) -> Vec<i32> {
        let mut ids = Vec::with_capacity(pieces.len());
        for &piece in pieces {
            let id = tok_id(tok, piece);
            assert!(
                mask.advance_token(id),
                "grammar rejected piece {piece:?} (id={id})"
            );
            ids.push(i32::try_from(id).expect("i32 token id"));
        }
        ids
    }

    fn parse_single_qwen4_call(tok: &ModelTokenizer, ids: &[i32]) -> (String, Value) {
        let mut detok = tok.detokenizer(true);
        let mut parser = ChatStreamParser::new(ChatProtocol::Qwen4, false, true);
        let text = parser.decode(&mut detok, ids).expect("decode qwen4 tokens");
        let mut calls = parser.push(&text).tool_calls;
        let tail = detok.flush().expect("flush detok");
        calls.extend(parser.push(&tail).tool_calls);
        calls.extend(parser.flush().tool_calls);
        assert_eq!(calls.len(), 1, "decoded text:\n{text}{tail}");
        let args: Value = serde_json::from_str(&calls[0].arguments).expect("valid args json");
        (calls[0].name.clone(), args)
    }

    fn weather_tool(extra_json_props: bool) -> ToolDef {
        let parameters = if extra_json_props {
            json!({
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    "count": {"type": "integer"},
                    "meta": {"type": "object", "properties": {"a": {"type": "integer"}}}
                },
                "required": ["city", "unit", "count", "meta"]
            })
        } else {
            json!({
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                },
                "required": ["city", "unit"]
            })
        };
        ToolDef {
            name: "get_weather".to_owned(),
            parameters: Some(parameters),
        }
    }

    #[test]
    fn qwen4_tool_grammar_allows_closing_tag_after_framing_newline() {
        let tok = qwen4_bpe_tokenizer();
        let vocab_len = tok.vocab_pieces().len();
        let tools = [weather_tool(false)];
        let choice = ToolChoice::Function("get_weather".to_owned());
        let mut mask = build_qwen4_mask(&tok, &tools, &choice);

        let mut ids = advance_pieces(
            &tok,
            &mut mask,
            &[
                "<tool_call>",
                "\n",
                "<function=get_weather>\n",
                "<parameter=city>\n",
                "Tokyo",
                "\n",
            ],
        );
        // Right after `Tokyo` + `\n`, `</` must be permitted immediately (no second `\n` required),
        // while prematurely closing `</tool_call>` must remain masked out.
        assert!(is_token_allowed(&mask, vocab_len, tok_id(&tok, "</")));
        assert!(!is_token_allowed(
            &mask,
            vocab_len,
            tok_id(&tok, "</tool_call>")
        ));

        ids.extend(advance_pieces(
            &tok,
            &mut mask,
            &[
                "</",
                "parameter>\n",
                "<parameter=unit>\n",
                "celsius",
                "\n",
                "</",
                "parameter>\n",
                "</function>\n",
                "</tool_call>",
            ],
        ));
        assert!(mask.is_complete());
        assert!(mask.advance_token(QWEN4_EOS));

        let (name, args) = parse_single_qwen4_call(&tok, &ids);
        assert_eq!(name, "get_weather");
        assert_eq!(args, json!({"city": "Tokyo", "unit": "celsius"}));
    }

    fn assert_qwen4_sequence_parses(
        tok: &ModelTokenizer,
        tools: &[ToolDef],
        choice: &ToolChoice,
        pieces: &[&str],
        expected_args: &Value,
    ) {
        let mut mask = build_qwen4_mask(tok, tools, choice);
        let ids = advance_pieces(tok, &mut mask, pieces);
        assert!(
            mask.is_complete(),
            "grammar did not complete for {pieces:?}"
        );
        assert!(mask.advance_token(QWEN4_EOS));
        let (_, args) = parse_single_qwen4_call(tok, &ids);
        assert_eq!(&args, expected_args);
    }

    #[test]
    fn qwen4_tool_grammar_handles_merged_split_multiline_json_and_untyped() {
        let tok = qwen4_bpe_tokenizer();
        let choice = ToolChoice::Function("get_weather".to_owned());

        // Merged `\n</` and split `\n` + `</` across string, enum, `%json` integer, and `%json` object.
        assert_qwen4_sequence_parses(
            &tok,
            &[weather_tool(true)],
            &choice,
            &[
                "<tool_call>",
                "\n",
                "<function=get_weather>\n",
                "<parameter=city>\n",
                "Tokyo",
                "\n</",
                "parameter>\n",
                "<parameter=unit>\n",
                "celsius",
                "\n</",
                "parameter>\n",
                "<parameter=count>\n",
                "42",
                "\n</",
                "parameter>\n",
                "<parameter=meta>\n",
                "{\"a\":1}",
                "\n",
                "</",
                "parameter>\n",
                "</function>\n",
                "</tool_call>",
            ],
            &json!({"city": "Tokyo", "unit": "celsius", "count": 42, "meta": {"a": 1}}),
        );

        // Multi-line string with embedded `<b>...</b>` and split `<` + `/` closing tokens.
        assert_qwen4_sequence_parses(
            &tok,
            &[weather_tool(false)],
            &choice,
            &[
                "<tool_call>",
                "\n",
                "<function=get_weather>\n",
                "<parameter=city>\n",
                "<b>",
                "Tokyo",
                "</b>",
                "\n",
                "Japan",
                "\n",
                "<",
                "/",
                "parameter>\n",
                "<parameter=unit>\n",
                "celsius",
                "\n",
                "<",
                "/",
                "parameter>\n",
                "</function>\n",
                "</tool_call>",
            ],
            &json!({"city": "<b>Tokyo</b>\nJapan", "unit": "celsius"}),
        );

        // Untyped fallback tool (no `properties` schema).
        assert_qwen4_sequence_parses(
            &tok,
            &[ToolDef {
                name: "get_weather".to_owned(),
                parameters: None,
            }],
            &choice,
            &[
                "<tool_call>",
                "\n",
                "<function=get_weather>\n",
                "<parameter=city>\n",
                "Tokyo",
                "\n",
                "</",
                "parameter>\n",
                "</function>\n",
                "</tool_call>",
            ],
            &json!({"city": "Tokyo"}),
        );
    }
}

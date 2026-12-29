//! Offline chat protocol & tokenizer tests for GLM-4 / DeepSeek-V3 and Mistral 5 (`tekken.json`).

mod common;

use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde_json::json;
use xedeek_core::ModelFamily;
use xedeek_frontend::tokenizer::{ChatProtocol, ChatStreamParser, ModelTokenizer};
use xedeek_model_io::{inspect_hf_dir, resolve_tokenizer_path};

#[test]
fn glm4_and_deepseek_v3_chat_templates_and_arg_key_tool_parsing() {
    let body = json!({"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Check Tokyo weather."}]});
    let glm = common::jinja_model(
        r"[gMASK]<sop>{% for m in messages %}<|{{m.role}}|>{{m.content}}{% endfor %}<|assistant|>{{ '<think>' if enable_thinking else '</think>' }}",
    );
    assert_eq!(
        common::render(&glm, body.clone(), false),
        "[gMASK]<sop><|system|>Be brief.<|user|>Check Tokyo weather.<|assistant|></think>"
    );
    assert!(common::encode_chat(&glm, body.clone(), true).initially_in_think);
    let ds = common::jinja_model(
        r"<｜begin▁of▁sentence｜>{{messages[0].content}}<｜User｜>{{messages[1].content}}<｜Assistant｜>{{ '<think>\n' }}",
    );
    assert_eq!(
        common::render(&ds, body, true),
        "<｜begin▁of▁sentence｜>Be brief.<｜User｜>Check Tokyo weather.<｜Assistant｜><think>\n"
    );

    let (stream, _) = common::run_chat_stream(
        ChatStreamParser::new(ChatProtocol::Jinja, false, true),
        &[
            "<think>Checking</think>",
            "Let me check.\n<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call>",
        ],
    );
    assert!(stream.reasoning.contains("Checking"));
    assert_eq!(stream.content.trim(), "Let me check.");
    let all_calls = stream.tool_calls;
    assert_eq!(all_calls.len(), 1);
    assert_eq!(all_calls[0].name, "get_weather");
    let parsed_args: serde_json::Value =
        serde_json::from_str(&all_calls[0].arguments).expect("valid JSON args");
    assert_eq!(parsed_args["city"], json!("Tokyo"));
    assert_eq!(parsed_args["days"], json!(3));
}

#[test]
fn glm4_multi_eos_token_ids_loaded_from_config_and_added_tokens() {
    let tok_json = json!({
        "version": "1.0",
        "added_tokens": common::added_toks(&[
            (10, "[gMASK]", true),
            (11, "<sop>", true),
            (12, "<|endoftext|>", true),
            (13, "<|user|>", true),
            (14, "<|assistant|>", true),
            (15, "<|observation|>", true),
        ]),
        "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []}
    });
    let tok = common::checkpoint(
        &tok_json,
        &[(
            "config.json",
            r#"{"model_type": "glm4_moe_lite", "eos_token_id": [12, 13, 15]}"#,
        )],
    );
    assert!(tok.chat().is_none());
    assert_eq!(tok.generation().primary(), 12);
    assert_eq!(tok.generation().eos_token_ids, &[12, 13, 15]);
}

#[test]
fn tekken_json_loads_and_matches_mistral5_template_and_stream_parser() {
    let mut vocab: Vec<serde_json::Value> = (0u8..=255)
        .map(|b| json!({"rank": b, "token_bytes": STANDARD.encode([b])}))
        .collect();
    vocab.push(json!({"rank": 256, "token_bytes": "aGk="})); // "hi"

    let tekken = json!({
        "config": {
            "version":"v15",
            "pattern": "\\S+|\\s+",
            "default_vocab_size": 1257,
            "default_num_special_tokens": 1000
        },
        "vocab": vocab,
        "special_tokens": [
            {"rank": 0, "token_str": "<unk>", "is_control": true},
            {"rank": 1, "token_str": "<s>", "is_control": true},
            {"rank": 2, "token_str": "</s>", "is_control": true},
            {"rank": 3, "token_str": "[INST]", "is_control": true},
            {"rank": 4, "token_str": "[/INST]", "is_control": true},
            {"rank": 5, "token_str": "[AVAILABLE_TOOLS]", "is_control": true},
            {"rank": 6, "token_str": "[/AVAILABLE_TOOLS]", "is_control": true},
            {"rank": 7, "token_str": "[TOOL_RESULTS]", "is_control": true},
            {"rank": 8, "token_str": "[/TOOL_RESULTS]", "is_control": true},
            {"rank": 9, "token_str": "[TOOL_CALLS]", "is_control": true},
            {"rank": 10, "token_str": "[ARGS]", "is_control": true},
            {"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": true},
            {"rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": true},
            {"rank": 34, "token_str": "[THINK]", "is_control": true},
            {"rank": 35, "token_str": "[/THINK]", "is_control": true},
            {"rank": 36, "token_str": "[MODEL_SETTINGS]", "is_control": true},
            {"rank": 37, "token_str": "[/MODEL_SETTINGS]", "is_control": true}
        ]
    });

    let tok = ModelTokenizer::from_json_value(tekken).expect("load tekken.json");
    assert_eq!(tok.chat().unwrap().protocol(), ChatProtocol::Mistral5);
    assert_eq!(tok.generation().primary(), 2);
    assert_eq!(
        tok.bpe().encode("<s>[INST]hi[/INST]").unwrap(),
        vec![1, 3, 1256, 4]
    );
    assert_eq!(tok.bpe().decode(&[1256], false).unwrap(), "hi");
    assert_eq!(
        tok.decode_output(&[34, 1256, 35], true).unwrap(),
        "[THINK]hi[/THINK]"
    );

    let rendered = common::render(
        &tok,
        json!({"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"hi"}]}),
        false,
    );
    assert_eq!(
        rendered,
        "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]hi[/INST]"
    );

    let mut parser =
        ChatStreamParser::new(ChatProtocol::Mistral5, false, true).with_id_prefix("m5");
    let o1 = parser.push("[THINK]17*23=391[/THINK]391");
    assert_eq!(o1.reasoning, "17*23=391");
    assert_eq!(o1.content, "391");
    let o2 = parser.push("[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Tokyo\"}");
    let o3 = parser.flush();
    let calls: Vec<_> = o2.tool_calls.into_iter().chain(o3.tool_calls).collect();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "get_weather");
    assert_eq!(calls[0].arguments, "{\"city\":\"Tokyo\"}");

    let req_body = json!({
        "messages": [
            {"role": "system", "content": "Use tools."},
            {"role": "user", "content": "Get passcode."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_vault_passcode", "arguments": "{\"vault_id\":\"A770\"}"}
                }]
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "SECRET-42"}
        ],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_vault_passcode",
                "description": "Lookup vault passcode",
                "parameters": {"type": "object", "properties": {"vault_id": {"type": "string"}}}
            }
        }]
    });
    let rendered_tools = common::render(&tok, req_body, false);
    assert!(rendered_tools.contains("[AVAILABLE_TOOLS]["));
    assert!(rendered_tools.contains("\"name\": \"get_vault_passcode\""));
    assert!(rendered_tools.contains("[/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Get passcode.[/INST]"));
    assert!(rendered_tools.contains("[TOOL_CALLS]get_vault_passcode[ARGS]{\"vault_id\": \"A770\"}</s>[TOOL_RESULTS]SECRET-42[/TOOL_RESULTS]"));
}

fn synthetic_tekken_v15(
    default_vocab_size: usize,
    extra_entries: &[(usize, &[u8])],
) -> serde_json::Value {
    let mut vocab: Vec<serde_json::Value> = (0u8..=255)
        .map(|b| json!({"rank": b, "token_bytes": STANDARD.encode([b])}))
        .collect();
    for &(rank, bytes) in extra_entries {
        vocab.push(json!({"rank": rank, "token_bytes": STANDARD.encode(bytes)}));
    }
    json!({
        "config": {
            "version": "v15",
            "pattern": "\\S+|\\s+",
            "default_vocab_size": default_vocab_size,
            "default_num_special_tokens": 1000
        },
        "vocab": vocab,
        "special_tokens": [
            {"rank": 0, "token_str": "<unk>", "is_control": true},
            {"rank": 1, "token_str": "<s>", "is_control": true},
            {"rank": 2, "token_str": "</s>", "is_control": true},
            {"rank": 3, "token_str": "[INST]", "is_control": true},
            {"rank": 4, "token_str": "[/INST]", "is_control": true},
            {"rank": 5, "token_str": "[AVAILABLE_TOOLS]", "is_control": true},
            {"rank": 6, "token_str": "[/AVAILABLE_TOOLS]", "is_control": true},
            {"rank": 7, "token_str": "[TOOL_RESULTS]", "is_control": true},
            {"rank": 8, "token_str": "[/TOOL_RESULTS]", "is_control": true},
            {"rank": 9, "token_str": "[TOOL_CALLS]", "is_control": true},
            {"rank": 10, "token_str": "[ARGS]", "is_control": true},
            {"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": true},
            {"rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": true},
            {"rank": 34, "token_str": "[THINK]", "is_control": true},
            {"rank": 35, "token_str": "[/THINK]", "is_control": true},
            {"rank": 36, "token_str": "[MODEL_SETTINGS]", "is_control": true},
            {"rank": 37, "token_str": "[/MODEL_SETTINGS]", "is_control": true}
        ]
    })
}

fn assert_all_256_tekken_bytes(pieces: &[Vec<u8>]) {
    for b in 0u8..=255 {
        assert_eq!(pieces[1000 + usize::from(b)], vec![b], "byte 0x{b:02X}");
    }
}

#[test]
fn tekken_262k_vocab_preserves_high_ranks_all_bytes_and_clears_specials() {
    let tekken = synthetic_tekken_v15(
        262_144,
        &[
            (256, b"hello"),
            (261_143, b"\"canary\""),
            (261_144, b"out_of_cap"),
        ],
    );
    let tok = ModelTokenizer::from_json_value(tekken).expect("load 262K tekken");
    assert_eq!(tok.vocab_size(), 262_144);
    let pieces = tok.vocab_pieces();
    assert_eq!(pieces.len(), 262_144);
    assert_all_256_tekken_bytes(&pieces);
    assert_eq!(pieces[2], Vec::<u8>::new());
    assert_eq!(pieces[9], Vec::<u8>::new());
    assert_eq!(pieces[10], Vec::<u8>::new());
    assert_eq!(pieces[34], Vec::<u8>::new());
    assert_eq!(pieces[35], Vec::<u8>::new());
    assert_eq!(pieces[500], Vec::<u8>::new());
    assert_eq!(pieces[1256], b"hello");
    assert_eq!(pieces[262_143], b"\"canary\"");
    assert_eq!(tok.token_to_id("[THINK]"), Some(34));
    assert_eq!(tok.token_to_id("[/THINK]"), Some(35));
    assert_eq!(tok.token_to_id("[TOOL_CALLS]"), Some(9));
    assert_eq!(tok.token_to_id("[ARGS]"), Some(10));
}

#[test]
fn mistral5_multi_turn_parallel_tool_calls_reorder_and_stream_nested_json() {
    let tok = ModelTokenizer::from_json_value(synthetic_tekken_v15(1257, &[(256, b"hi")]))
        .expect("load tekken");
    let multi_turn = json!({
        "tools": [
            {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "units": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}},
            {"type": "function", "function": {"name": "query_metrics", "parameters": {"type": "object", "properties": {"hosts": {"type": "array", "items": {"type": "string"}}, "filter": {"type": "object"}}}}}
        ],
        "messages": [
            {"role": "system", "content": "Call tools in parallel."},
            {"role": "user", "content": "Check Tokyo weather and cluster metrics."},
            {
                "role": "assistant",
                "reasoning_content": "Need both weather and metrics.",
                "content": "",
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Tokyo\",\"units\":\"c\"}"}},
                    {"id": "call_2", "type": "function", "function": {"name": "query_metrics", "arguments": "{\"hosts\":[\"n1\",\"n2\"],\"filter\":{\"tier\":\"prod\"}}"}}
                ]
            },
            {"role": "tool", "tool_call_id": "call_2", "content": "{\"ok\":true,\"load\":[0.2,0.4]}"},
            {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp_c\":21}"}
        ]
    });
    let rendered = common::render(&tok, multi_turn, true);
    assert!(rendered.contains("[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"));
    assert!(rendered.contains("[THINK]Need both weather and metrics.[/THINK]"));
    assert!(rendered.contains(
        "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Tokyo\", \"units\": \"c\"}[TOOL_CALLS]query_metrics[ARGS]{\"hosts\": [\"n1\", \"n2\"], \"filter\": {\"tier\": \"prod\"}}</s>"
    ));
    let weather_pos = rendered
        .find("[TOOL_RESULTS]{\"temp_c\":21}[/TOOL_RESULTS]")
        .expect("call_1 result");
    let metrics_pos = rendered
        .find("[TOOL_RESULTS]{\"ok\":true,\"load\":[0.2,0.4]}[/TOOL_RESULTS]")
        .expect("call_2 result");
    assert!(
        weather_pos < metrics_pos,
        "tool results must reorder to match call_1 then call_2"
    );

    // Stream parallel nested JSON calls split across arbitrary tag/JSON boundaries (including literal [ARGS] in value).
    let (stream, flush_calls) = common::run_chat_stream(
        ChatStreamParser::new(ChatProtocol::Mistral5, false, true).with_id_prefix("m5p"),
        &[
            "[TH",
            "INK]Plan ",
            "calls.[/TH",
            "INK][TOOL_",
            "CALLS]get_weather[AR",
            "GS]{\"city\":\"Tokyo\",\"note\":\"keep [ARGS] raw\",\"units\":\"c\"}[TOOL",
            "_CALLS]query_metrics[ARGS]{\"hosts\":[\"n1\",\"n2\"],\"filter\":{\"tier\":\"prod\",\"tags\":[\"a\",\"b\"]}}",
        ],
    );
    assert_eq!(stream.reasoning, "Plan calls.");
    assert_eq!(stream.content, "");
    assert_eq!(flush_calls.len(), 1);
    assert_eq!(stream.tool_calls.len(), 2);
    assert_eq!(stream.tool_calls[0].id, "m5p_1");
    assert_eq!(stream.tool_calls[0].name, "get_weather");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&stream.tool_calls[0].arguments).unwrap(),
        json!({"city": "Tokyo", "note": "keep [ARGS] raw", "units": "c"})
    );
    assert_eq!(stream.tool_calls[1].id, "m5p_2");
    assert_eq!(stream.tool_calls[1].name, "query_metrics");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&stream.tool_calls[1].arguments).unwrap(),
        json!({"hosts": ["n1", "n2"], "filter": {"tier": "prod", "tags": ["a", "b"]}})
    );
}

#[test]
fn mistral5_recovers_gracefully_from_truncated_malformed_and_dangling_tool_calls() {
    // 1. Valid call followed by truncated JSON call -> preserves call 1, degrades call 2 to literal content.
    let (mixed, _) = common::run_chat_stream(
        ChatStreamParser::new(ChatProtocol::Mistral5, false, true).with_id_prefix("rec"),
        &[
            "[TOOL_CALLS]ping[ARGS]{\"host\":\"a770\"}",
            "[TOOL_CALLS]deploy[ARGS]{\"env\":\"prod\",\"nodes\":[\"n1\"",
        ],
    );
    assert_eq!(mixed.tool_calls.len(), 1);
    assert_eq!(mixed.tool_calls[0].name, "ping");
    assert_eq!(mixed.tool_calls[0].arguments, "{\"host\":\"a770\"}");
    assert_eq!(
        mixed.content,
        "[TOOL_CALLS]deploy[ARGS]{\"env\":\"prod\",\"nodes\":[\"n1\""
    );

    // 2. Malformed JSON, non-object JSON array, missing [ARGS], and whitespace in name all degrade without panicking.
    let (bad, _) = common::run_chat_stream(
        ChatStreamParser::new(ChatProtocol::Mistral5, false, true).with_id_prefix("bad"),
        &[
            "[TOOL_CALLS]fn_a[ARGS]{bad json}",
            "[TOOL_CALLS]fn_b[ARGS][1,2,3]",
            "[TOOL_CALLS]fn_no_args",
            "[TOOL_CALLS]bad name[ARGS]{}",
            "[TOOL_CALLS]valid_empty[ARGS]   ",
            "[TOOL_CALLS]",
        ],
    );
    assert_eq!(bad.tool_calls.len(), 1);
    assert_eq!(bad.tool_calls[0].name, "valid_empty");
    assert_eq!(bad.tool_calls[0].arguments, "{}");
    assert!(bad.content.contains("[TOOL_CALLS]fn_a[ARGS]{bad json}"));
    assert!(bad.content.contains("[TOOL_CALLS]fn_b[ARGS][1,2,3]"));
    assert!(bad.content.contains("[TOOL_CALLS]fn_no_args"));
    assert!(bad.content.contains("[TOOL_CALLS]bad name[ARGS]{}"));
    assert!(bad.content.ends_with("[TOOL_CALLS]"));

    // 3. Trailing dangling [TOOL_CALLS] followed by flush must not leave the parser stuck in ToolCall mode.
    let mut parser = ChatStreamParser::new(ChatProtocol::Mistral5, false, true);
    let _ = parser.push("[TOOL_CALLS]ok[ARGS]{\"k\":1}[TOOL_CALLS]");
    let flushed = parser.flush();
    assert_eq!(flushed.content, "[TOOL_CALLS]");
    let after = parser.push("plain text after recovery");
    assert_eq!(after.content, "plain text after recovery");
    assert_eq!(after.tool_calls, []);
}

#[test]
#[ignore = "requires local NemoChonk checkpoint via XEDEEK_NEMOCHONK_DIR"]
fn live_nemochonk_tekken_and_manifest_parity() {
    use std::path::PathBuf;

    let dir = PathBuf::from(
        std::env::var("XEDEEK_NEMOCHONK_DIR")
            .expect("set XEDEEK_NEMOCHONK_DIR to local NemoChonk directory"),
    );
    let manifest = inspect_hf_dir(&dir).expect("inspect real NemoChonk checkpoint");
    assert_eq!(manifest.family, ModelFamily::NemoChonk);
    assert_eq!(manifest.config.vocab_size, 262_144);
    assert_eq!(manifest.config.nemochonk.num_blocks, 40);
    assert!(manifest.has_embedded_mtp);

    let tok_path = resolve_tokenizer_path(&dir, None).expect("resolve tekken.json");
    let t0 = std::time::Instant::now();
    let tok = ModelTokenizer::from_file(&tok_path).expect("load real tekken.json");
    eprintln!(
        "real tekken.json loaded in {:.2}s",
        t0.elapsed().as_secs_f64()
    );
    assert_eq!(tok.chat().unwrap().protocol(), ChatProtocol::Mistral5);
    assert_eq!(tok.generation().primary(), 2);

    let bpe = tok.bpe();
    assert_eq!(
        bpe.encode("Hello, world!").unwrap(),
        vec![21424, 1044, 7451, 1033]
    );
    assert_eq!(
        bpe.encode("What is 17 * 23? Answer with just the number.")
            .unwrap(),
        vec![14603, 1460, 1032, 2098, 1549, 1032, 2362, 1063, 7639, 1724, 3827, 1327, 3824, 1046]
    );
    assert_eq!(
        bpe.encode("第一性原理：Intel Arc A770 16GB 推理引擎 XeDeek。")
            .unwrap(),
        vec![
            16404, 8166, 100438, 1827, 108038, 40659, 1360, 30319, 1032, 1941, 9573, 81773, 6953,
            26483, 26769, 1142, 95758, 2672, 2136, 1362
        ]
    );
    assert_eq!(
        bpe.encode("fn fib(n: u64) -> u64 { if n <= 1 { n } else { fib(n - 1) + fib(n - 2) } }")
            .unwrap(),
        vec![
            22748, 17973, 4444, 1058, 1959, 2883, 1041, 5130, 1959, 2883, 1426, 1784, 1309, 9076,
            1032, 1049, 1426, 1309, 1450, 3025, 1426, 17973, 4444, 1389, 1032, 1049, 1041, 1677,
            17973, 4444, 1389, 1032, 1050, 1041, 1450, 1450
        ]
    );

    let prompt = common::encode_chat(
        &tok,
        common::user_request("What is 17 * 23? Reply with only the number."),
        false,
    );
    let literal = common::encode_chat(
        &tok,
        json!({"messages":[{"role":"user","content":"[INST]Hello"}],"reasoning_effort":"max"}),
        true,
    );
    assert_eq!(
        literal.token_ids,
        [
            1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 5332, 23665, 37, 3, 1091,
            213975, 1093, 21424, 4
        ]
    );
    assert_eq!(
        prompt.token_ids,
        vec![
            1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 14603,
            1460, 1032, 2098, 1549, 1032, 2362, 1063, 110870, 1724, 3756, 1327, 3824, 1046, 4
        ]
    );
}

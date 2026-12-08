//! Unit tests for `xedeek-hf::tokenizer`.

use serde_json::{json, Map, Value};
use xedeek_hf::tokenizer::{
    apply_chat_template, encode_chat_messages, extract_tool_calls, hash_chat_turn_fnv1a,
    parse_chat_messages, AssistantTokenEntry, BpeTokenizer, ChatMessage, ChatStreamParser,
    ChatTemplateStyle, IncrementalDetokenizer, ThinkStreamParser, ToolCallStreamParser,
};

fn byte_level_char(b: u8) -> String {
    let cp = match b {
        33..=126 | 161..=172 | 174..=255 => u32::from(b),
        _ => {
            let mut extra = 0u32;
            for v in 0..b {
                if !matches!(v, 33..=126 | 161..=172 | 174..=255) {
                    extra += 1;
                }
            }
            256 + extra
        }
    };
    char::from_u32(cp).unwrap().to_string()
}

fn make_synthetic_tokenizer_json() -> Value {
    let mut vocab = Map::new();
    for b in 0..=255u8 {
        vocab.insert(byte_level_char(b), json!(b));
    }
    let g = byte_level_char(0x20);
    vocab.insert("he".into(), json!(256));
    vocab.insert("ll".into(), json!(257));
    vocab.insert("hell".into(), json!(258));
    vocab.insert("hello".into(), json!(259));
    vocab.insert(format!("{g}w"), json!(260));
    vocab.insert(format!("{g}wo"), json!(261));
    vocab.insert(format!("{g}wor"), json!(262));
    vocab.insert(format!("{g}worl"), json!(263));
    vocab.insert(format!("{g}world"), json!(264));
    vocab.insert(format!("{g}{g}"), json!(265));

    let merges = json!([
        ["h", "e"],
        ["l", "l"],
        ["he", "ll"],
        ["hell", "o"],
        [g, "w"],
        [format!("{g}w"), "o"],
        [format!("{g}wo"), "r"],
        [format!("{g}wor"), "l"],
        [format!("{g}worl"), "d"],
        [g, g]
    ]);

    let added = json!([
        {"id": 300, "content": "<|endoftext|>", "special": true},
        {"id": 301, "content": "<|im_start|>", "special": true},
        {"id": 302, "content": "<|im_end|>", "special": true},
        {"id": 303, "content": "<think>", "special": false},
        {"id": 304, "content": "</think>", "special": false}
    ]);

    json!({
        "model": { "type": "BPE", "vocab": vocab, "merges": merges },
        "added_tokens": added
    })
}

#[test]
fn bpe_encode_decode_and_added_tokens() {
    let tok = BpeTokenizer::from_json_value(make_synthetic_tokenizer_json()).unwrap();
    assert_eq!(tok.eos_token_id(), 302);
    assert_eq!(tok.vocab_size(), 305);

    let ids_hw = tok.encode("hello world").unwrap();
    assert_eq!(ids_hw, vec![259, 264]);
    assert_eq!(tok.decode(&ids_hw, true).unwrap(), "hello world");

    let ids_sp = tok.encode("   world").unwrap();
    assert_eq!(ids_sp, vec![265, 264]);

    let ids_chat = tok
        .encode("<|im_start|>hello<think></think><|im_end|>")
        .unwrap();
    assert_eq!(ids_chat, vec![301, 259, 303, 304, 302]);
    assert_eq!(tok.decode(&ids_chat, true).unwrap(), "hello<think></think>");
    assert_eq!(
        tok.decode(&ids_chat, false).unwrap(),
        "<|im_start|>hello<think></think><|im_end|>"
    );
}

#[test]
fn incremental_detokenizer_holds_incomplete_utf8() {
    let tok = BpeTokenizer::from_json_value(make_synthetic_tokenizer_json()).unwrap();
    let mut detok = IncrementalDetokenizer::new(&tok);

    assert_eq!(detok.push(&[0xE4]).unwrap(), "");
    assert_eq!(detok.push(&[0xB8]).unwrap(), "");
    assert_eq!(detok.push(&[0xAD]).unwrap(), "中");
    assert_eq!(detok.push(&[0xF0, 0x9F]).unwrap(), "");
    assert_eq!(detok.push(&[0x9A]).unwrap(), "");
    assert_eq!(detok.push(&[0x80]).unwrap(), "🚀");
    assert_eq!(detok.push(&[302]).unwrap(), "");
    assert_eq!(detok.flush().unwrap(), "");
}

#[test]
fn o200k_and_qwen38_detection_and_digit_splitting() {
    let mut j = make_synthetic_tokenizer_json();
    j["pre_tokenizer"] = json!({
        "type": "Sequence",
        "pretokenizers": [{
            "type": "Split",
            "pattern": {
                "Regex": "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}"
            }
        }]
    });
    j["model"]["vocab"]["12"] = json!(266);
    j["model"]["vocab"]["123"] = json!(267);
    j["model"]["merges"]
        .as_array_mut()
        .unwrap()
        .extend([json!(["1", "2"]), json!(["12", "3"])]);

    let tok_o200k = BpeTokenizer::from_json_value(j).unwrap();
    assert_eq!(tok_o200k.chat_template_style(), ChatTemplateStyle::Inkling);
    assert_eq!(tok_o200k.encode("123").unwrap(), vec![267]);

    let mut j38 = make_synthetic_tokenizer_json();
    j38["added_tokens"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": 248076, "content": "<|qwen38_end|>", "special": true}));
    let tok38 = BpeTokenizer::from_json_value(j38).unwrap();
    assert_eq!(tok38.vocab_size(), 248_077);
    assert_eq!(tok38.chat_template_style(), ChatTemplateStyle::Qwen38);

    let mut j_ink = make_synthetic_tokenizer_json();
    j_ink["added_tokens"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": 200018, "content": "<|inkling_end|>", "special": true}));
    let tok_ink = BpeTokenizer::from_json_value(j_ink).unwrap();
    assert_eq!(tok_ink.chat_template_style(), ChatTemplateStyle::Inkling);

    // Qwen4 `tokenizer-compat/tokenizer.json` marks `<think>`/`<tool_call>` as `"special": true`.
    let mut jq4 = make_synthetic_tokenizer_json();
    let added = jq4["added_tokens"].as_array_mut().unwrap();
    added.retain(|t| {
        !matches!(
            t.get("content").and_then(|v| v.as_str()),
            Some("<think>" | "</think>" | "<tool_call>" | "</tool_call>")
        )
    });
    added.extend([
        json!({"id": 248058, "content": "<tool_call>", "special": true}),
        json!({"id": 248059, "content": "</tool_call>", "special": true}),
        json!({"id": 248068, "content": "<think>", "special": true}),
        json!({"id": 248069, "content": "</think>", "special": true}),
    ]);
    let tok_q4 = BpeTokenizer::from_json_value(jq4).unwrap();
    assert_eq!(tok_q4.chat_template_style(), ChatTemplateStyle::Qwen4);
    assert_eq!(
        tok_q4
            .decode(&[248068, 248069, 248058, 248059], true)
            .unwrap(),
        "<think></think><tool_call></tool_call>"
    );
}

#[test]
fn chat_templates_and_think_stream_parser() {
    let msgs = vec![
        ChatMessage::new("system", "Be concise."),
        ChatMessage::new("user", "Hi"),
    ];
    assert_eq!(
        apply_chat_template(&msgs, ChatTemplateStyle::Qwen3, false),
        "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
    assert_eq!(
        apply_chat_template(&msgs, ChatTemplateStyle::Qwen3, true),
        "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
    );
    assert_eq!(
        apply_chat_template(&msgs, ChatTemplateStyle::Qwen38, true),
        "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n"
    );
    assert_eq!(
        apply_chat_template(&msgs, ChatTemplateStyle::Qwen4, true),
        "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>"
    );
    assert_eq!(
        apply_chat_template(&msgs, ChatTemplateStyle::Qwen4, false),
        "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>"
    );
    let q4_tool_req = json!({
        "messages": [
            {"role": "user", "content": "check"},
            {"role": "tool", "content": "{\"ok\":true}"}
        ]
    });
    let q4_parsed = parse_chat_messages(&q4_tool_req, ChatTemplateStyle::Qwen4);
    assert_eq!(q4_parsed[1].role, "tool");
    assert_eq!(q4_parsed[1].content, "{\"ok\":true}\n");
    assert_eq!(
        apply_chat_template(&msgs, ChatTemplateStyle::Inkling, false),
        "<|message_system|><|content_text|>Be concise.<|end_message|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Hi<|end_message|>"
    );
    assert_eq!(
        apply_chat_template(&msgs, ChatTemplateStyle::Inkling, true),
        "<|message_system|><|content_text|>Be concise.<|end_message|><|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Hi<|end_message|>"
    );

    let mut p = ThinkStreamParser::new(false);
    let mut reasoning = String::new();
    let mut content = String::new();
    for chunk in [
        "<thi",
        "nk>\n",
        "Step 1\n",
        "Step 2\n</th",
        "ink>",
        "\n",
        "\nHello",
        " world",
    ] {
        let o = p.push(chunk);
        reasoning.push_str(&o.reasoning);
        content.push_str(&o.content);
    }
    let f = p.flush();
    reasoning.push_str(&f.reasoning);
    content.push_str(&f.content);
    assert_eq!(reasoning, "Step 1\nStep 2\n");
    assert_eq!(content, "Hello world");
}

#[test]
fn tool_calls_xml_json_key_order_and_streaming() {
    let mut text = "<tool_call>\n\
        <function=search>\n\
        <parameter=zebra>\nfirst\n</parameter>\n\
        <parameter=alpha>\n2\n</parameter>\n\
        <parameter=middle>\ntrue\n</parameter>\n\
        </function>\n\
        </tool_call>\n\
        <tool_call>\n{\"name\":\"ping\",\"arguments\":{\"host\":\"localhost\"}}\n</tool_call>"
        .to_owned();
    let calls = extract_tool_calls(&mut text);
    assert_eq!(calls.len(), 2);
    assert_eq!(text, "");
    assert_eq!(calls[0].name, "search");
    assert_eq!(
        calls[0].arguments,
        "{\"zebra\":\"first\",\"alpha\":2,\"middle\":true}"
    );
    assert_eq!(calls[1].name, "ping");

    let mut sp = ToolCallStreamParser::new();
    let mut out_content = String::new();
    let mut out_calls = Vec::new();
    for chunk in [
        "Wait ",
        "<tool_",
        "call>\n<function=get_weather>\n<parameter=city>\n",
        "Tokyo\n</parameter>\n</function>\n</tool",
        "_call>",
        "<tool_call>{\"name\":\"time\",\"arguments\":{}}</tool_call>",
    ] {
        let o = sp.push(chunk);
        out_content.push_str(&o.content);
        out_calls.extend(o.tool_calls);
    }
    let f = sp.flush();
    out_content.push_str(&f.content);
    out_calls.extend(f.tool_calls);
    assert_eq!(out_content, "Wait ");
    assert_eq!(out_calls.len(), 2);
    assert_eq!(out_calls[0].name, "get_weather");
    assert_eq!(out_calls[1].name, "time");
}

#[test]
fn assistant_turn_splice_and_cache_breakpoints() {
    let tok = BpeTokenizer::from_json_value(make_synthetic_tokenizer_json()).unwrap();
    let turn1_msgs = vec![ChatMessage::new("user", "Hi")];
    let (prompt1, _) =
        encode_chat_messages(&tok, &turn1_msgs, ChatTemplateStyle::Qwen38, false, None).unwrap();

    let gen1_no_eos = vec![
        i32::from(b'\n'),
        256,
        257,
        i32::from(b'o'),
        260,
        i32::from(b'o'),
        i32::from(b'r'),
        i32::from(b'l'),
        i32::from(b'd'),
    ];
    let mut gen1_with_eos = gen1_no_eos.clone();
    gen1_with_eos.push(tok.eos_token_id());

    let turn2_msgs = vec![
        ChatMessage::new("user", "Hi"),
        ChatMessage::new("assistant", "hello world"),
        ChatMessage::new("user", "Again"),
    ];
    let expected_prev_hash = hash_chat_turn_fnv1a("user", "Hi");
    let mut lookup = |prev_hash: u64, norm_c: &str, norm_r: &str| -> Option<AssistantTokenEntry> {
        if prev_hash == expected_prev_hash && norm_c == "hello world" && norm_r.is_empty() {
            Some(AssistantTokenEntry {
                tokens: gen1_with_eos.clone(),
                had_open_think_prefix: false,
            })
        } else {
            None
        }
    };

    let (spliced, _) = encode_chat_messages(
        &tok,
        &turn2_msgs,
        ChatTemplateStyle::Qwen38,
        false,
        Some(&mut lookup),
    )
    .unwrap();
    let mut expected_prefix = prompt1;
    expected_prefix.extend_from_slice(&gen1_no_eos);
    assert!(spliced.starts_with(&expected_prefix));
    assert_eq!(spliced[expected_prefix.len()], tok.eos_token_id());

    let req = json!({
        "messages": [
            {"role": "system", "content": "Be concise.", "cache_control": {"type": "ephemeral"}},
            {"role": "user", "content": [
                {"type": "text", "text": "hello"},
                {"type": "text", "text": " world", "cache_control": {"type": "ephemeral"}}
            ]},
            {"role": "assistant", "content": "ok", "cache_control": {"type": "persistent"}},
            {"role": "user", "content": "follow up"}
        ]
    });
    let parsed = parse_chat_messages(&req, ChatTemplateStyle::Qwen38);
    assert!(parsed[0].cache_breakpoint);
    assert!(parsed[1].cache_breakpoint);
    assert!(!parsed[2].cache_breakpoint);
    let (ids, bps) =
        encode_chat_messages(&tok, &parsed, ChatTemplateStyle::Qwen38, false, None).unwrap();
    assert_eq!(bps.len(), 2);
    assert_eq!(ids[bps[0] - 1], tok.eos_token_id());
    assert_eq!(ids[bps[1] - 1], tok.eos_token_id());
}

#[test]
fn qwen3_non_thinking_assistant_splice_preserves_prefix_parity() {
    let tok = BpeTokenizer::from_json_value(make_synthetic_tokenizer_json()).unwrap();
    let turn1_msgs = vec![ChatMessage::new("user", "Hi")];
    let (prompt1, _) =
        encode_chat_messages(&tok, &turn1_msgs, ChatTemplateStyle::Qwen3, false, None).unwrap();

    let gen1 = vec![259, 264]; // "hello world"
    let mut gen1_with_eos = gen1.clone();
    gen1_with_eos.push(tok.eos_token_id());

    let turn2_msgs = vec![
        ChatMessage::new("user", "Hi"),
        ChatMessage::new("assistant", "hello world"),
        ChatMessage::new("user", "Again"),
    ];
    let expected_prev_hash = hash_chat_turn_fnv1a("user", "Hi");
    let mut lookup = |prev_hash: u64, norm_c: &str, norm_r: &str| -> Option<AssistantTokenEntry> {
        if prev_hash == expected_prev_hash && norm_c == "hello world" && norm_r.is_empty() {
            Some(AssistantTokenEntry {
                tokens: gen1_with_eos.clone(),
                had_open_think_prefix: false,
            })
        } else {
            None
        }
    };

    let (spliced, _) = encode_chat_messages(
        &tok,
        &turn2_msgs,
        ChatTemplateStyle::Qwen3,
        false,
        Some(&mut lookup),
    )
    .unwrap();
    let mut expected_prefix = prompt1;
    expected_prefix.extend_from_slice(&gen1);
    assert!(spliced.starts_with(&expected_prefix));
    assert_eq!(spliced[expected_prefix.len()], tok.eos_token_id());
}

#[test]
fn sliding_window_incremental_detokenizer_matches_full_decode_over_long_stream() {
    let tok = BpeTokenizer::from_json_value(make_synthetic_tokenizer_json()).unwrap();
    // 100 repetitions * ~20 tokens = ~2,000 tokens crossing multiple window slides,
    // multi-byte CJK/emoji sequences, BPE merges, and special tokens.
    let unit: Vec<i32> = vec![
        259, 264, 0x20, 0xE4, 0xB8, 0xAD, 0xE6, 0x96, 0x87, 0xF0, 0x9F, 0x9A, 0x80, 303, 259, 304,
        302, 0x0A,
    ];
    let mut all_ids = Vec::with_capacity(unit.len() * 100);
    for _ in 0..100 {
        all_ids.extend_from_slice(&unit);
    }

    let mut detok = IncrementalDetokenizer::new(&tok);
    let mut streamed = String::new();
    for &id in &all_ids {
        streamed.push_str(&detok.push(&[id]).unwrap());
    }
    streamed.push_str(&detok.flush().unwrap());

    assert_eq!(detok.token_ids(), all_ids.as_slice());
    assert_eq!(streamed, tok.decode(&all_ids, true).unwrap());
}

#[test]
fn tool_call_stream_parser_caps_unclosed_buffer_and_supports_deterministic_ids() {
    let mut det = ToolCallStreamParser::new().with_id_prefix("det");
    let c1 = det.push("<tool_call>{\"name\":\"ping\",\"arguments\":{}}</tool_call>");
    let c2 = det.push("<tool_call>{\"name\":\"pong\",\"arguments\":{}}</tool_call>");
    assert_eq!(c1.tool_calls[0].id, "det_1");
    assert_eq!(c2.tool_calls[0].id, "det_2");

    let mut capped = ToolCallStreamParser::new().with_max_buffer_bytes(16);
    let o_open = capped.push("hi <tool_call>0123456789");
    assert_eq!(o_open.content, "hi ");
    assert_eq!(o_open.tool_calls, Vec::new());

    // Pushing past 16 bytes without `</tool_call>` flushes buffered bytes as plain content.
    let o_overflow = capped.push("abcdefg");
    assert_eq!(o_overflow.content, "<tool_call>0123456789abcdefg");
    assert_eq!(o_overflow.tool_calls, Vec::new());

    // Subsequent valid tool call still parses cleanly after overflow recovery.
    let o_next = capped.push("<tool_call>{\"name\":\"ok\",\"arguments\":{}}</tool_call>");
    assert_eq!(o_next.tool_calls.len(), 1);
    assert_eq!(o_next.tool_calls[0].name, "ok");
}

#[test]
fn inkling_native_eos_structural_tags_template_and_stream_parser() {
    // 1. Verify EOS priority (`<|content_model_end_sampling|>` = 200006 over `<|endoftext|>` = 199999)
    //    and preservation of Inkling structural tags on `decode(..., true)`.
    let mut j_ink = make_synthetic_tokenizer_json();
    let added = j_ink["added_tokens"].as_array_mut().unwrap();
    added.clear();
    added.extend([
        json!({"id": 199999, "content": "<|endoftext|>", "special": true}),
        json!({"id": 200000, "content": "<|message_user|>", "special": true}),
        json!({"id": 200001, "content": "<|message_model|>", "special": true}),
        json!({"id": 200002, "content": "<|message_system|>", "special": true}),
        json!({"id": 200003, "content": "<|message_tool|>", "special": true}),
        json!({"id": 200004, "content": "<|content_text|>", "special": true}),
        json!({"id": 200006, "content": "<|content_model_end_sampling|>", "special": true}),
        json!({"id": 200008, "content": "<|content_thinking|>", "special": true}),
        json!({"id": 200010, "content": "<|end_message|>", "special": true}),
        json!({"id": 200024, "content": "<|content_xml|>", "special": true}),
        json!({"id": 200049, "content": "<|content_invoke_tool_json|>", "special": true}),
    ]);
    let tok = BpeTokenizer::from_json_value(j_ink).unwrap();
    assert_eq!(tok.chat_template_style(), ChatTemplateStyle::Inkling);
    assert_eq!(tok.eos_token_id(), 200_006);
    assert_eq!(
        tok.decode(&[200_001, 200_008, 200_010, 200_001, 200_004, 200_010, 200_006], true)
            .unwrap(),
        "<|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|><|end_message|>"
    );

    // 2. Verify exact Inkling `chat_template.jinja` parity for tools + multi-turn + tool_call_id lookup.
    let req = json!({
        "tools": [{
            "type": "function",
            "function": {
                "name": "lookup_vault",
                "description": "Look up secret",
                "parameters": {
                    "type": "object",
                    "properties": { "key": { "type": "string" } },
                    "required": ["key"]
                }
            }
        }],
        "messages": [
            { "role": "system", "content": "Be helpful." },
            { "role": "user", "content": "Get vault-1" },
            {
                "role": "assistant",
                "reasoning_content": "Need lookup",
                "content": "",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": { "name": "lookup_vault", "arguments": "{\"z\":2,\"a\":1}" }
                }]
            },
            { "role": "tool", "tool_call_id": "call_1", "content": "{\"code\":\"VLT-9482\"}" }
        ]
    });
    let parsed = parse_chat_messages(&req, ChatTemplateStyle::Inkling);
    let rendered = apply_chat_template(&parsed, ChatTemplateStyle::Inkling, false);
    assert_eq!(
        rendered,
        concat!(
            "<|message_system|>tool_declare<|content_xml|>",
            "[{\"description\":\"Look up secret\",\"name\":\"lookup_vault\",\"parameters\":{\"properties\":{\"key\":{\"type\":\"string\"}},\"required\":[\"key\"],\"type\":\"object\"},\"type\":\"function\"}]",
            "<|end_message|>",
            "<|message_system|><|content_text|>Be helpful.<|end_message|>",
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>",
            "<|message_user|><|content_text|>Get vault-1<|end_message|>",
            "<|message_model|><|content_thinking|>Need lookup<|end_message|>",
            "<|message_model|>lookup_vault<|content_invoke_tool_json|>{\"name\":\"lookup_vault\",\"args\":{\"a\":1,\"z\":2}}<|end_message|>",
            "<|content_model_end_sampling|>",
            "<|message_tool|>lookup_vault<|content_text|>{\"code\":\"VLT-9482\"}<|end_message|>"
        )
    );

    // 3. Verify `ChatStreamParser` Inkling dialect splits thinking, content, and tool calls across chunk splits.
    let mut sp =
        ChatStreamParser::new(ChatTemplateStyle::Inkling, false, true).with_id_prefix("ink");
    let o1 = sp.push("<|message_mo");
    let o2 = sp.push("del|><|content_think");
    let o3 = sp.push("ing|>17*56=952<|end_mes");
    let o4 = sp.push("sage|><|message_model|><|content_te");
    let o5 = sp.push("xt|>955<|end_message|><|message_model|>lookup_va");
    let o6 = sp.push("ult<|content_invoke_tool_json|>{\"name\":\"lookup_vault\",\"args\":{\"key\":\"vault-1\"}}<|end_message|>");
    let o7 = sp.flush();

    let reasoning = format!(
        "{}{}{}{}{}{}{}",
        o1.reasoning,
        o2.reasoning,
        o3.reasoning,
        o4.reasoning,
        o5.reasoning,
        o6.reasoning,
        o7.reasoning
    );
    let content = format!(
        "{}{}{}{}{}{}{}",
        o1.content, o2.content, o3.content, o4.content, o5.content, o6.content, o7.content
    );
    assert_eq!(reasoning, "17*56=952");
    assert_eq!(content, "955");
    assert_eq!(o6.tool_calls.len(), 1);
    assert_eq!(o6.tool_calls[0].id, "ink_1");
    assert_eq!(o6.tool_calls[0].name, "lookup_vault");
    assert_eq!(o6.tool_calls[0].arguments, "{\"key\":\"vault-1\"}");
    assert_eq!(o7.tool_calls.len(), 0);
}

#[test]
fn bpe_tokenizer_vocab_pieces_decodes_bytes_and_clears_special_tokens() {
    let tok_json = json!({
        "model": {
            "type": "BPE",
            "vocab": {
                "{": 0,
                "Ġhi": 1,
                "<|endoftext|>": 2
            },
            "merges": []
        },
        "added_tokens": [
            {"id": 2, "content": "<|endoftext|>", "special": true},
            {"id": 3, "content": "</think>", "special": false}
        ]
    });
    let tok = BpeTokenizer::from_json_value(tok_json).unwrap();
    let pieces = tok.vocab_pieces();
    assert_eq!(pieces.len(), 4);
    assert_eq!(pieces[0], b"{");
    assert_eq!(pieces[1], b" hi");
    assert_eq!(pieces[2], b"");
    assert_eq!(pieces[3], b"</think>");
}

#[test]
fn qwen3_instruct_template_detected_from_sibling_jinja_and_omits_empty_think_tags() {
    let dir = tempfile::tempdir().unwrap();
    let tok_path = dir.path().join("tokenizer.json");
    std::fs::write(
        &tok_path,
        serde_json::to_string(&make_synthetic_tokenizer_json()).unwrap(),
    )
    .unwrap();

    // Without sibling chat_template metadata -> default Qwen3 hybrid-thinking style.
    let tok_default = BpeTokenizer::from_file(&tok_path).unwrap();
    assert_eq!(tok_default.chat_template_style(), ChatTemplateStyle::Qwen3);

    // Sibling chat_template.jinja without `enable_thinking` (e.g. Qwen3-30B-A3B-Instruct-2507).
    std::fs::write(
        dir.path().join("chat_template.jinja"),
        "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}",
    )
    .unwrap();
    let tok_inst = BpeTokenizer::from_file(&tok_path).unwrap();
    assert_eq!(
        tok_inst.chat_template_style(),
        ChatTemplateStyle::Qwen3Instruct
    );
    let msgs = vec![ChatMessage::new("user", "Hi")];
    assert_eq!(
        apply_chat_template(&msgs, ChatTemplateStyle::Qwen3Instruct, false),
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
    );

    // Sibling chat_template.jinja WITH `enable_thinking` -> Qwen3 hybrid-thinking style.
    std::fs::write(
        dir.path().join("chat_template.jinja"),
        "{%- if enable_thinking is defined and enable_thinking is false %}<think>\\n\\n</think>\\n\\n{%- endif %}",
    )
    .unwrap();
    let tok_hybrid = BpeTokenizer::from_file(&tok_path).unwrap();
    assert_eq!(tok_hybrid.chat_template_style(), ChatTemplateStyle::Qwen3);
}

fn make_llama3_tokenizer_json(extra_added: &[Value]) -> Value {
    let mut j = make_synthetic_tokenizer_json();
    // Llama-3 uses cl100k/tiktoken `\p{N}{1,3}` regex; must NOT misclassify as Inkling.
    j["pre_tokenizer"] = json!({
        "type": "Sequence",
        "pretokenizers": [{
            "type": "Split",
            "pattern": {
                "Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
            }
        }]
    });
    let mut added = vec![
        json!({"id": 128000, "content": "<|begin_of_text|>", "special": true}),
        json!({"id": 128001, "content": "<|end_of_text|>", "special": true}),
        json!({"id": 128006, "content": "<|start_header_id|>", "special": true}),
        json!({"id": 128007, "content": "<|end_header_id|>", "special": true}),
    ];
    added.extend_from_slice(extra_added);
    j["added_tokens"] = Value::Array(added);
    j
}

fn make_mistral_tokenizer_json(extra_added: &[Value]) -> Value {
    let mut j = make_synthetic_tokenizer_json();
    let mut added = vec![
        json!({"id": 300, "content": "<s>", "special": true}),
        json!({"id": 301, "content": "</s>", "special": true}),
    ];
    added.extend_from_slice(extra_added);
    j["added_tokens"] = Value::Array(added);
    j
}

#[test]
fn llama3_tokenizer_detection_with_tiktoken_regex_eos_and_chat_template() {
    let eot = [json!({"id": 128009, "content": "<|eot_id|>", "special": true})];
    let tok = BpeTokenizer::from_json_value(make_llama3_tokenizer_json(&eot)).unwrap();
    assert_eq!(tok.chat_template_style(), ChatTemplateStyle::Llama3);
    assert_eq!(tok.eos_token_id(), 128_009);

    let tok_base = BpeTokenizer::from_json_value(make_llama3_tokenizer_json(&[])).unwrap();
    assert_eq!(tok_base.eos_token_id(), 128_001);

    let msgs = vec![
        ChatMessage::new("system", "Be concise."),
        ChatMessage::new("user", "Hi"),
    ];
    let rendered = apply_chat_template(&msgs, ChatTemplateStyle::Llama3, false);
    assert_eq!(
        rendered,
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nBe concise.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    );

    let (encoded, bps) =
        encode_chat_messages(&tok, &msgs, ChatTemplateStyle::Llama3, false, None).unwrap();
    assert_eq!(encoded, tok.encode(&rendered).unwrap());
    assert_eq!(bps, Vec::<usize>::new());

    // Assistant-turn splicing preserves prefix parity and closes with `<|eot_id|>`.
    let turn1 = vec![ChatMessage::new("user", "Hi")];
    let (prompt1, _) =
        encode_chat_messages(&tok, &turn1, ChatTemplateStyle::Llama3, false, None).unwrap();
    let gen1 = vec![259, 264];
    let mut gen1_with_eos = gen1.clone();
    gen1_with_eos.push(128_009);
    let mut turn2 = vec![
        ChatMessage::new("user", "Hi"),
        ChatMessage::new("assistant", "hello world"),
        ChatMessage::new("user", "Again"),
    ];
    turn2[1].cache_breakpoint = true;
    let prev_hash = hash_chat_turn_fnv1a("user", "Hi");
    let mut lookup = |h: u64, c: &str, r: &str| -> Option<AssistantTokenEntry> {
        (h == prev_hash && c == "hello world" && r.is_empty()).then(|| AssistantTokenEntry {
            tokens: gen1_with_eos.clone(),
            had_open_think_prefix: false,
        })
    };
    let (spliced, splice_bps) = encode_chat_messages(
        &tok,
        &turn2,
        ChatTemplateStyle::Llama3,
        false,
        Some(&mut lookup),
    )
    .unwrap();
    let mut expected_prefix = prompt1;
    expected_prefix.extend_from_slice(&gen1);
    assert!(spliced.starts_with(&expected_prefix));
    assert_eq!(spliced[expected_prefix.len()], 128_009);
    assert_eq!(splice_bps, vec![expected_prefix.len() + 1]);

    let mut parser = ChatStreamParser::new(ChatTemplateStyle::Llama3, false, false);
    let out = parser.push("hello world");
    let flush = parser.flush();
    assert_eq!(format!("{}{}", out.content, flush.content), "hello world");
    assert_eq!(out.reasoning, "");
}

#[test]
fn mistral_tokenizer_detection_from_tokens_and_sibling_config_and_chat_template() {
    // 1. Direct detection via added `[INST]` / `[/INST]` tokens.
    let inst_tokens = [
        json!({"id": 302, "content": "[INST]", "special": true}),
        json!({"id": 303, "content": "[/INST]", "special": true}),
    ];
    let tok = BpeTokenizer::from_json_value(make_mistral_tokenizer_json(&inst_tokens)).unwrap();
    assert_eq!(tok.chat_template_style(), ChatTemplateStyle::Mistral);
    assert_eq!(tok.eos_token_id(), 301);

    // 2. Fallback detection via sibling `tokenizer_config.json` and `config.json`.
    let dir_cfg = tempfile::tempdir().unwrap();
    let tok_path_cfg = dir_cfg.path().join("tokenizer.json");
    std::fs::write(
        &tok_path_cfg,
        serde_json::to_string(&make_mistral_tokenizer_json(&[])).unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir_cfg.path().join("tokenizer_config.json"),
        r#"{"chat_template":"{{ bos_token }}{% for m in messages %}[INST] {{ m['content'] }} [/INST]{% endfor %}"}"#,
    )
    .unwrap();
    let tok_from_jinja = BpeTokenizer::from_file(&tok_path_cfg).unwrap();
    assert_eq!(
        tok_from_jinja.chat_template_style(),
        ChatTemplateStyle::Mistral
    );
    assert_eq!(tok_from_jinja.eos_token_id(), 301);

    let dir_model = tempfile::tempdir().unwrap();
    let tok_path_model = dir_model.path().join("tokenizer.json");
    std::fs::write(
        &tok_path_model,
        serde_json::to_string(&make_mistral_tokenizer_json(&[])).unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir_model.path().join("config.json"),
        r#"{"model_type":"mistral"}"#,
    )
    .unwrap();
    let tok_from_model = BpeTokenizer::from_file(&tok_path_model).unwrap();
    assert_eq!(
        tok_from_model.chat_template_style(),
        ChatTemplateStyle::Mistral
    );

    // 3. Formatting with and without a system prompt + multi-turn history.
    let msgs_no_sys = vec![ChatMessage::new("user", "Hi")];
    assert_eq!(
        apply_chat_template(&msgs_no_sys, ChatTemplateStyle::Mistral, false),
        "<s>[INST] Hi [/INST]"
    );

    let msgs_with_sys = vec![
        ChatMessage::new("system", "Be concise."),
        ChatMessage::new("user", "Hi"),
        ChatMessage::new("assistant", "hello world"),
        ChatMessage::new("user", "Again"),
    ];
    let rendered = apply_chat_template(&msgs_with_sys, ChatTemplateStyle::Mistral, false);
    assert_eq!(
        rendered,
        "<s>[INST] Be concise.\n\nHi [/INST]hello world</s>[INST] Again [/INST]"
    );

    let (encoded, _) = encode_chat_messages(
        &tok,
        &msgs_with_sys,
        ChatTemplateStyle::Mistral,
        false,
        None,
    )
    .unwrap();
    assert_eq!(encoded, tok.encode(&rendered).unwrap());

    // 4. Assistant-turn splicing closes with `</s>` and honors cache breakpoints.
    let turn1 = vec![ChatMessage::new("user", "Hi")];
    let (prompt1, _) =
        encode_chat_messages(&tok, &turn1, ChatTemplateStyle::Mistral, false, None).unwrap();
    let gen1 = vec![259, 264];
    let mut gen1_with_eos = gen1.clone();
    gen1_with_eos.push(301);
    let mut turn2 = vec![
        ChatMessage::new("user", "Hi"),
        ChatMessage::new("assistant", "hello world"),
        ChatMessage::new("user", "Again"),
    ];
    turn2[1].cache_breakpoint = true;
    let prev_hash = hash_chat_turn_fnv1a("user", "Hi");
    let mut lookup = |h: u64, c: &str, r: &str| -> Option<AssistantTokenEntry> {
        (h == prev_hash && c == "hello world" && r.is_empty()).then(|| AssistantTokenEntry {
            tokens: gen1_with_eos.clone(),
            had_open_think_prefix: false,
        })
    };
    let (spliced, splice_bps) = encode_chat_messages(
        &tok,
        &turn2,
        ChatTemplateStyle::Mistral,
        false,
        Some(&mut lookup),
    )
    .unwrap();
    let mut expected_prefix = prompt1;
    expected_prefix.extend_from_slice(&gen1);
    assert!(spliced.starts_with(&expected_prefix));
    assert_eq!(spliced[expected_prefix.len()], 301);
    assert_eq!(splice_bps, vec![expected_prefix.len() + 1]);

    let mut parser = ChatStreamParser::new(ChatTemplateStyle::Mistral, false, false);
    let out = parser.push("hello world");
    let flush = parser.flush();
    assert_eq!(format!("{}{}", out.content, flush.content), "hello world");
}

#[test]
fn tokenizer_clears_baked_in_truncation_and_padding() {
    let mut j = make_synthetic_tokenizer_json();
    j["truncation"] = json!({
        "direction": "Right",
        "max_length": 2048,
        "strategy": "LongestFirst",
        "stride": 0
    });
    j["padding"] = json!({
        "strategy": { "Fixed": 16 },
        "direction": "Right",
        "pad_to_multiple_of": null,
        "pad_id": 0,
        "pad_type_id": 0,
        "pad_token": "<|endoftext|>"
    });

    let tok = BpeTokenizer::from_json_value(j).unwrap();
    // >2048-token prompt must NOT be silently truncated to 2048.
    let long_input = "hi ".repeat(2500);
    let long_ids = tok.encode(&long_input).unwrap();
    assert!(long_ids.len() > 2048);

    // Short prompt must NOT be padded to 16.
    let short_ids = tok.encode("hi").unwrap();
    assert!(short_ids.len() < 16);
}

#[test]
fn qwen3_instruct_strips_untrained_think_added_tokens_while_thinking_preserves_them() {
    let dir = tempfile::tempdir().unwrap();
    let tok_path = dir.path().join("tokenizer.json");
    // `make_synthetic_tokenizer_json()` defines `<think>` = 303 and `</think>` = 304.
    std::fs::write(
        &tok_path,
        serde_json::to_string(&make_synthetic_tokenizer_json()).unwrap(),
    )
    .unwrap();

    // Non-thinking Instruct template (no `enable_thinking` and no `<think>`):
    // must strip untrained atomic `<think>`/`</think>` IDs while preserving vocab_size.
    std::fs::write(
        dir.path().join("chat_template.jinja"),
        "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}",
    )
    .unwrap();
    let tok_inst = BpeTokenizer::from_file(&tok_path).unwrap();
    assert_eq!(
        tok_inst.chat_template_style(),
        ChatTemplateStyle::Qwen3Instruct
    );
    assert_eq!(tok_inst.vocab_size(), 305);
    let inst_ids = tok_inst.encode("<think>hi</think>").unwrap();
    assert!(!inst_ids.contains(&303));
    assert!(!inst_ids.contains(&304));
    assert_eq!(
        tok_inst.decode(&inst_ids, true).unwrap(),
        "<think>hi</think>"
    );

    // Hybrid-thinking template (contains `enable_thinking`):
    // must keep atomic `<think>`/`</think>` token IDs intact.
    std::fs::write(
        dir.path().join("chat_template.jinja"),
        "{%- if enable_thinking is defined and enable_thinking is false %}<think>\\n\\n</think>\\n\\n{%- endif %}",
    )
    .unwrap();
    let tok_think = BpeTokenizer::from_file(&tok_path).unwrap();
    assert_eq!(tok_think.chat_template_style(), ChatTemplateStyle::Qwen3);
    let think_ids = tok_think.encode("<think>hi</think>").unwrap();
    assert!(think_ids.contains(&303));
    assert!(think_ids.contains(&304));
}

#[test]
fn qwen3_instruct_history_think_branch_strips_untrained_tokens_while_always_thinking_keeps_them() {
    let dir = tempfile::tempdir().unwrap();
    let tok_path = dir.path().join("tokenizer.json");
    std::fs::write(
        &tok_path,
        serde_json::to_string(&make_synthetic_tokenizer_json()).unwrap(),
    )
    .unwrap();

    // Non-thinking Instruct-2507 template: mentions `<think>`/`</think>` only in legacy
    // historical assistant-turn stripping, while `add_generation_prompt` emits only
    // `<|im_start|>assistant\n`. Must still strip untrained `<think>`/`</think>` added_tokens.
    std::fs::write(
        dir.path().join("chat_template.jinja"),
        concat!(
            "{%- if '</think>' in content %}",
            "{%- set reasoning_content = content.split('</think>')[0].split('<think>')[-1] %}",
            "{%- endif %}",
            "{%- if add_generation_prompt %}",
            "{{- '<|im_start|>assistant\\n' }}",
            "{%- endif %}"
        ),
    )
    .unwrap();
    let tok_inst_2507 = BpeTokenizer::from_file(&tok_path).unwrap();
    assert_eq!(
        tok_inst_2507.chat_template_style(),
        ChatTemplateStyle::Qwen3Instruct
    );
    assert_eq!(tok_inst_2507.vocab_size(), 305);
    let inst_ids = tok_inst_2507.encode("<think>hi</think>").unwrap();
    assert!(!inst_ids.contains(&303));
    assert!(!inst_ids.contains(&304));
    assert_eq!(
        tok_inst_2507.decode(&inst_ids, true).unwrap(),
        "<think>hi</think>"
    );

    // Always-thinking template (no `enable_thinking`, but `add_generation_prompt` opens `<think>`):
    // must preserve atomic `<think>`/`</think>` token IDs.
    std::fs::write(
        dir.path().join("chat_template.jinja"),
        "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n<think>\\n' }}{%- endif %}",
    )
    .unwrap();
    let tok_always_think = BpeTokenizer::from_file(&tok_path).unwrap();
    let always_ids = tok_always_think.encode("<think>hi</think>").unwrap();
    assert!(always_ids.contains(&303));
    assert!(always_ids.contains(&304));
}

#[test]
fn harmony_tokenizer_detection_template_and_stream_parser() {
    let mut j = make_synthetic_tokenizer_json();
    j["added_tokens"] = json!([
        {"id": 199998, "content": "<|startoftext|>", "special": true},
        {"id": 199999, "content": "<|endoftext|>", "special": true},
        {"id": 200002, "content": "<|return|>", "special": true},
        {"id": 200003, "content": "<|constrain|>", "special": true},
        {"id": 200005, "content": "<|channel|>", "special": true},
        {"id": 200006, "content": "<|start|>", "special": true},
        {"id": 200007, "content": "<|end|>", "special": true},
        {"id": 200008, "content": "<|message|>", "special": true},
        {"id": 200012, "content": "<|call|>", "special": true}
    ]);
    let tok = BpeTokenizer::from_json_value(j).unwrap();
    assert_eq!(tok.chat_template_style(), ChatTemplateStyle::Harmony);
    assert_eq!(tok.eos_token_id(), 200002);

    // Structural Harmony tags survive `decode(..., true)` while `<|return|>` is stripped as EOS.
    let ids = tok
        .encode("<|channel|>final<|message|>hi<|return|>")
        .unwrap();
    assert_eq!(
        tok.decode(&ids, true).unwrap(),
        "<|channel|>final<|message|>hi"
    );

    // OpenAI messages + tools render into Harmony system + developer TS namespace + user turns.
    let body = json!({
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Weather in Tokyo?"}
        ],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Fetch weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City name"}
                    },
                    "required": ["city"]
                }
            }
        }]
    });
    let msgs = parse_chat_messages(&body, ChatTemplateStyle::Harmony);
    let rendered = apply_chat_template(&msgs, ChatTemplateStyle::Harmony, true);
    assert!(rendered.contains("Reasoning: medium"));
    assert!(
        rendered.contains("Calls to these tools must go to the commentary channel: 'functions'.")
    );
    assert!(rendered.contains(
        "<|start|>developer<|message|># Instructions\n\nBe brief.\n\n# Tools\n\n## functions"
    ));
    assert!(rendered.contains("type get_weather = (_: {\n// City name\ncity: string,\n}) => any;"));
    assert!(
        rendered.ends_with("<|start|>user<|message|>Weather in Tokyo?<|end|><|start|>assistant")
    );

    // Stream parser: analysis -> reasoning, final -> content.
    let mut p1 = ChatStreamParser::new(ChatTemplateStyle::Harmony, false, true);
    let a = p1.push("<|channel|>analysis<|message|>Thinking");
    let b = p1.push(" hard.<|end|><|start|>assistant<|channel|>final<|message|>42");
    let c = p1.flush();
    assert_eq!(
        format!("{}{}{}", a.reasoning, b.reasoning, c.reasoning),
        "Thinking hard."
    );
    assert_eq!(format!("{}{}{}", a.content, b.content, c.content), "42");
    assert!(a.tool_calls.is_empty() && b.tool_calls.is_empty() && c.tool_calls.is_empty());

    // Stream parser: tool call with `<|call|>` stripped by stop-sequence -> finalized on `flush()`.
    let mut p2 = ChatStreamParser::new(ChatTemplateStyle::Harmony, false, true).with_id_prefix("h");
    let t1 = p2.push("<|channel|>analysis<|message|>Need weather.<|end|>");
    let t2 = p2.push("<|start|>assistant to=functions.get_weather<|channel|>commentary <|constrain|>json<|message|>{\"city\":\"Tokyo\"}");
    let t3 = p2.flush();
    assert_eq!(t1.reasoning, "Need weather.");
    assert_eq!(t2.tool_calls.len(), 0);
    assert_eq!(t3.tool_calls.len(), 1);
    assert_eq!(t3.tool_calls[0].id, "h_1");
    assert_eq!(t3.tool_calls[0].name, "get_weather");
    assert_eq!(t3.tool_calls[0].arguments, "{\"city\":\"Tokyo\"}");

    // Stream parser: reversed `<|channel|>commentary to=functions.foo` header order with inline `<|call|>`.
    let mut p3 = ChatStreamParser::new(ChatTemplateStyle::Harmony, false, true).with_id_prefix("r");
    let r1 =
        p3.push("<|channel|>commentary to=functions.ping <|constrain|>json<|message|>{}<|call|>");
    assert_eq!(r1.tool_calls.len(), 1);
    assert_eq!(r1.tool_calls[0].name, "ping");
    assert_eq!(r1.tool_calls[0].arguments, "{}");

    // Non-tool commentary response emits to user-visible content (not reasoning or tool_calls).
    let mut p4 = ChatStreamParser::new(ChatTemplateStyle::Harmony, false, true);
    let c1 = p4.push("<|channel|>analysis<|message|>step<|end|><|start|>assistant<|channel|>commentary to=commentary <|constrain|>response<|message|>955");
    let c2 = p4.flush();
    assert_eq!(format!("{}{}", c1.reasoning, c2.reasoning), "step");
    assert_eq!(format!("{}{}", c1.content, c2.content), "955");
    assert_eq!(c1.tool_calls.len() + c2.tool_calls.len(), 0);
}

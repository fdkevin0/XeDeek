//! Unit tests for `xedeek-hf::tokenizer`.

use serde_json::{json, Map, Value};
use xedeek_hf::tokenizer::{
    apply_chat_template, encode_chat_messages, extract_tool_calls, hash_chat_turn_fnv1a,
    parse_chat_messages, AssistantTokenEntry, BpeTokenizer, ChatMessage, ChatStreamOutput,
    ChatStreamParser, ChatTemplateStyle, IncrementalDetokenizer, ParsedToolCall, ThinkOutput,
    ThinkStreamParser, ToolCallOutput, ToolCallStreamParser,
};

fn byte_level_char(b: u8) -> String {
    let cp = match b {
        33..=126 | 161..=172 | 174..=255 => u32::from(b),
        _ => {
            let extra = (0..b)
                .filter(|v| !matches!(v, 33..=126 | 161..=172 | 174..=255))
                .count() as u32;
            256 + extra
        }
    };
    char::from_u32(cp).unwrap().to_string()
}

fn added_tok(id: i64, content: &str, special: bool) -> Value {
    json!({"id": id, "content": content, "special": special})
}

fn added_toks(specs: &[(i64, &str, bool)]) -> Value {
    Value::Array(
        specs
            .iter()
            .map(|&(id, c, sp)| added_tok(id, c, sp))
            .collect(),
    )
}

fn make_synthetic_tokenizer_json() -> Value {
    let mut vocab = Map::new();
    for b in 0..=255u8 {
        vocab.insert(byte_level_char(b), json!(b));
    }
    let g = byte_level_char(0x20);
    for (k, id) in [
        ("he".to_owned(), 256),
        ("ll".to_owned(), 257),
        ("hell".to_owned(), 258),
        ("hello".to_owned(), 259),
        (format!("{g}w"), 260),
        (format!("{g}wo"), 261),
        (format!("{g}wor"), 262),
        (format!("{g}worl"), 263),
        (format!("{g}world"), 264),
        (format!("{g}{g}"), 265),
    ] {
        vocab.insert(k, json!(id));
    }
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
    let added = added_toks(&[
        (300, "<|endoftext|>", true),
        (301, "<|im_start|>", true),
        (302, "<|im_end|>", true),
        (303, "<think>", false),
        (304, "</think>", false),
    ]);
    json!({"model": {"type": "BPE", "vocab": vocab, "merges": merges}, "added_tokens": added})
}

fn tok_from(v: Value) -> BpeTokenizer {
    BpeTokenizer::from_json_value(v).unwrap()
}

fn tok_with_sibling(tok_json: &Value, sibling: Option<(&str, &str)>) -> BpeTokenizer {
    let dir = tempfile::tempdir().unwrap();
    let tok_path = dir.path().join("tokenizer.json");
    std::fs::write(&tok_path, serde_json::to_string(tok_json).unwrap()).unwrap();
    if let Some((name, content)) = sibling {
        std::fs::write(dir.path().join(name), content).unwrap();
    }
    BpeTokenizer::from_file(&tok_path).unwrap()
}

fn tok_with_jinja(tok_json: &Value, jinja: &str) -> BpeTokenizer {
    tok_with_sibling(tok_json, Some(("chat_template.jinja", jinja)))
}

fn assert_stream(
    out: &ChatStreamOutput,
    reasoning: &str,
    content: &str,
    calls: &[(&str, &str, &str)],
) {
    assert_eq!(out.reasoning, reasoning);
    assert_eq!(out.content, content);
    assert_eq!(out.tool_calls.len(), calls.len());
    for (got, &(id, name, args)) in out.tool_calls.iter().zip(calls) {
        if !id.is_empty() {
            assert_eq!(got.id, id);
        }
        assert_eq!(got.name, name);
        assert_eq!(got.arguments, args);
    }
}

fn run_think_stream(initially_in_think: bool, chunks: &[&str]) -> ThinkOutput {
    let mut p = ThinkStreamParser::new(initially_in_think);
    let mut out = ThinkOutput::default();
    for c in chunks {
        let o = p.push(c);
        out.reasoning.push_str(&o.reasoning);
        out.content.push_str(&o.content);
    }
    let f = p.flush();
    out.reasoning.push_str(&f.reasoning);
    out.content.push_str(&f.content);
    out
}

fn run_tool_stream(chunks: &[&str]) -> ToolCallOutput {
    let mut sp = ToolCallStreamParser::new();
    let mut out = ToolCallOutput::default();
    for c in chunks {
        let o = sp.push(c);
        out.content.push_str(&o.content);
        out.tool_calls.extend(o.tool_calls);
    }
    let f = sp.flush();
    out.content.push_str(&f.content);
    out.tool_calls.extend(f.tool_calls);
    out
}

fn run_chat_stream(
    style: ChatTemplateStyle,
    parse_tools: bool,
    id_prefix: Option<&str>,
    chunks: &[&str],
) -> (ChatStreamOutput, Vec<ParsedToolCall>) {
    let mut sp = ChatStreamParser::new(style, false, parse_tools);
    if let Some(p) = id_prefix {
        sp = sp.with_id_prefix(p);
    }
    let mut out = ChatStreamOutput::default();
    for c in chunks {
        let o = sp.push(c);
        out.reasoning.push_str(&o.reasoning);
        out.content.push_str(&o.content);
        out.tool_calls.extend(o.tool_calls);
    }
    let f = sp.flush();
    out.reasoning.push_str(&f.reasoning);
    out.content.push_str(&f.content);
    let flush_calls = f.tool_calls.clone();
    out.tool_calls.extend(f.tool_calls);
    (out, flush_calls)
}

fn run_detok_stream(tok: &BpeTokenizer, ids: &[i32]) -> (String, Vec<i32>) {
    let mut detok = IncrementalDetokenizer::new(tok);
    let mut streamed = String::new();
    for &id in ids {
        streamed.push_str(&detok.push(&[id]).unwrap());
    }
    streamed.push_str(&detok.flush().unwrap());
    (streamed, detok.token_ids().to_vec())
}

fn assert_assistant_splice(
    tok: &BpeTokenizer,
    style: ChatTemplateStyle,
    gen1_no_eos: &[i32],
    eos_id: i32,
    check_bp: bool,
) {
    let (prompt1, _) =
        encode_chat_messages(tok, &[ChatMessage::new("user", "Hi")], style, false, None).unwrap();
    let mut gen1_with_eos = gen1_no_eos.to_vec();
    gen1_with_eos.push(eos_id);
    let mut turn2 = vec![
        ChatMessage::new("user", "Hi"),
        ChatMessage::new("assistant", "hello world"),
        ChatMessage::new("user", "Again"),
    ];
    turn2[1].cache_breakpoint = check_bp;
    let prev_hash = hash_chat_turn_fnv1a("user", "Hi");
    let mut lookup = |h: u64, c: &str, r: &str| -> Option<AssistantTokenEntry> {
        (h == prev_hash && c == "hello world" && r.is_empty()).then(|| AssistantTokenEntry {
            tokens: gen1_with_eos.clone(),
            had_open_think_prefix: false,
        })
    };
    let (spliced, bps) =
        encode_chat_messages(tok, &turn2, style, false, Some(&mut lookup)).unwrap();
    let mut expected_prefix = prompt1;
    expected_prefix.extend_from_slice(gen1_no_eos);
    assert!(spliced.starts_with(&expected_prefix));
    assert_eq!(spliced[expected_prefix.len()], eos_id);
    if check_bp {
        assert_eq!(bps, vec![expected_prefix.len() + 1]);
    }
}

fn make_llama3_tokenizer_json(extra_added: &[(i64, &str, bool)]) -> Value {
    let mut j = make_synthetic_tokenizer_json();
    // Llama-3 uses cl100k/tiktoken `\p{N}{1,3}` regex; must NOT misclassify as Inkling.
    j["pre_tokenizer"] = json!({
        "type": "Sequence",
        "pretokenizers": [{
            "type": "Split",
            "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}
        }]
    });
    let mut specs = vec![
        (128000, "<|begin_of_text|>", true),
        (128001, "<|end_of_text|>", true),
        (128006, "<|start_header_id|>", true),
        (128007, "<|end_header_id|>", true),
    ];
    specs.extend_from_slice(extra_added);
    j["added_tokens"] = added_toks(&specs);
    j
}

fn make_mistral_tokenizer_json(extra_added: &[(i64, &str, bool)]) -> Value {
    let mut j = make_synthetic_tokenizer_json();
    let mut specs = vec![(300, "<s>", true), (301, "</s>", true)];
    specs.extend_from_slice(extra_added);
    j["added_tokens"] = added_toks(&specs);
    j
}

#[test]
fn bpe_encode_decode_and_added_tokens() {
    let tok = tok_from(make_synthetic_tokenizer_json());
    assert_eq!(tok.eos_token_id(), 302);
    assert_eq!(tok.vocab_size(), 305);

    let ids_hw = tok.encode("hello world").unwrap();
    assert_eq!(ids_hw, vec![259, 264]);
    assert_eq!(tok.decode(&ids_hw, true).unwrap(), "hello world");
    assert_eq!(tok.encode("   world").unwrap(), vec![265, 264]);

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
    let tok = tok_from(make_synthetic_tokenizer_json());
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
    j["pre_tokenizer"] = json!({"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex": "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}"}}]});
    j["model"]["vocab"]["12"] = json!(266);
    j["model"]["vocab"]["123"] = json!(267);
    j["model"]["merges"]
        .as_array_mut()
        .unwrap()
        .extend([json!(["1", "2"]), json!(["12", "3"])]);
    let tok_o200k = tok_from(j);
    assert_eq!(tok_o200k.chat_template_style(), ChatTemplateStyle::Inkling);
    assert_eq!(tok_o200k.encode("123").unwrap(), vec![267]);

    let mut j38 = make_synthetic_tokenizer_json();
    j38["added_tokens"]
        .as_array_mut()
        .unwrap()
        .push(added_tok(248076, "<|qwen38_end|>", true));
    let tok38 = tok_from(j38);
    assert_eq!(tok38.vocab_size(), 248_077);
    assert_eq!(tok38.chat_template_style(), ChatTemplateStyle::Qwen38);

    let mut j_ink = make_synthetic_tokenizer_json();
    j_ink["added_tokens"]
        .as_array_mut()
        .unwrap()
        .push(added_tok(200018, "<|inkling_end|>", true));
    assert_eq!(
        tok_from(j_ink).chat_template_style(),
        ChatTemplateStyle::Inkling
    );

    // Qwen4 `tokenizer-compat/tokenizer.json` marks `<think>`/`<tool_call>` as `"special": true`.
    let mut jq4 = make_synthetic_tokenizer_json();
    let added = jq4["added_tokens"].as_array_mut().unwrap();
    added.retain(|t| {
        !matches!(
            t.get("content").and_then(Value::as_str),
            Some("<think>" | "</think>" | "<tool_call>" | "</tool_call>")
        )
    });
    added.extend([
        added_tok(248058, "<tool_call>", true),
        added_tok(248059, "</tool_call>", true),
        added_tok(248068, "<think>", true),
        added_tok(248069, "</think>", true),
    ]);
    let tok_q4 = tok_from(jq4);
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
    let pfx = "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n";
    assert_eq!(
        apply_chat_template(&msgs, ChatTemplateStyle::Qwen3, false),
        format!("{pfx}<think>\n\n</think>\n\n")
    );
    assert_eq!(
        apply_chat_template(&msgs, ChatTemplateStyle::Qwen3, true),
        pfx
    );
    assert_eq!(
        apply_chat_template(&msgs, ChatTemplateStyle::Qwen38, true),
        format!("{pfx}<think>\n")
    );
    assert_eq!(
        apply_chat_template(&msgs, ChatTemplateStyle::Qwen4, true),
        format!("{pfx}<think>")
    );
    assert_eq!(
        apply_chat_template(&msgs, ChatTemplateStyle::Qwen4, false),
        format!("{pfx}<think></think>")
    );

    let q4_parsed = parse_chat_messages(
        &json!({"messages": [{"role": "user", "content": "check"}, {"role": "tool", "content": "{\"ok\":true}"}]}),
        ChatTemplateStyle::Qwen4,
    );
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

    let o = run_think_stream(
        false,
        &[
            "<thi",
            "nk>\n",
            "Step 1\n",
            "Step 2\n</th",
            "ink>",
            "\n",
            "\nHello",
            " world",
        ],
    );
    assert_eq!(o.reasoning, "Step 1\nStep 2\n");
    assert_eq!(o.content, "Hello world");
}

#[test]
fn tool_calls_xml_json_key_order_and_streaming() {
    let mut text = "<tool_call>\n<function=search>\n<parameter=zebra>\nfirst\n</parameter>\n\
        <parameter=alpha>\n2\n</parameter>\n<parameter=middle>\ntrue\n</parameter>\n\
        </function>\n</tool_call>\n\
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

    let out = run_tool_stream(&[
        "Wait ",
        "<tool_",
        "call>\n<function=get_weather>\n<parameter=city>\n",
        "Tokyo\n</parameter>\n</function>\n</tool",
        "_call>",
        "<tool_call>{\"name\":\"time\",\"arguments\":{}}</tool_call>",
    ]);
    assert_eq!(out.content, "Wait ");
    assert_eq!(out.tool_calls.len(), 2);
    assert_eq!(out.tool_calls[0].name, "get_weather");
    assert_eq!(out.tool_calls[1].name, "time");
}

#[test]
fn assistant_turn_splice_and_cache_breakpoints() {
    let tok = tok_from(make_synthetic_tokenizer_json());
    let gen1 = [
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
    assert_assistant_splice(
        &tok,
        ChatTemplateStyle::Qwen38,
        &gen1,
        tok.eos_token_id(),
        false,
    );

    let req = json!({"messages": [
        {"role": "system", "content": "Be concise.", "cache_control": {"type": "ephemeral"}},
        {"role": "user", "content": [{"type": "text", "text": "hello"}, {"type": "text", "text": " world", "cache_control": {"type": "ephemeral"}}]},
        {"role": "assistant", "content": "ok", "cache_control": {"type": "persistent"}},
        {"role": "user", "content": "follow up"}
    ]});
    let parsed = parse_chat_messages(&req, ChatTemplateStyle::Qwen38);
    assert!(
        parsed[0].cache_breakpoint && parsed[1].cache_breakpoint && !parsed[2].cache_breakpoint
    );
    let (ids, bps) =
        encode_chat_messages(&tok, &parsed, ChatTemplateStyle::Qwen38, false, None).unwrap();
    assert_eq!(bps.len(), 2);
    assert_eq!(ids[bps[0] - 1], tok.eos_token_id());
    assert_eq!(ids[bps[1] - 1], tok.eos_token_id());
}

#[test]
fn qwen3_non_thinking_assistant_splice_preserves_prefix_parity() {
    let tok = tok_from(make_synthetic_tokenizer_json());
    assert_assistant_splice(
        &tok,
        ChatTemplateStyle::Qwen3,
        &[259, 264],
        tok.eos_token_id(),
        false,
    );
}

#[test]
fn sliding_window_incremental_detokenizer_matches_full_decode_over_long_stream() {
    let tok = tok_from(make_synthetic_tokenizer_json());
    let unit: &[i32] = &[
        259, 264, 0x20, 0xE4, 0xB8, 0xAD, 0xE6, 0x96, 0x87, 0xF0, 0x9F, 0x9A, 0x80, 303, 259, 304,
        302, 0x0A,
    ];
    let all_ids: Vec<i32> = unit.repeat(100);
    let (streamed, recorded) = run_detok_stream(&tok, &all_ids);
    assert_eq!(recorded, all_ids);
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
    assert_eq!(o_open.tool_calls, []);
    let o_overflow = capped.push("abcdefg");
    assert_eq!(o_overflow.content, "<tool_call>0123456789abcdefg");
    assert_eq!(o_overflow.tool_calls, []);
    let o_next = capped.push("<tool_call>{\"name\":\"ok\",\"arguments\":{}}</tool_call>");
    assert_eq!(o_next.tool_calls.len(), 1);
    assert_eq!(o_next.tool_calls[0].name, "ok");
}

#[test]
fn inkling_native_eos_structural_tags_template_and_stream_parser() {
    let mut j_ink = make_synthetic_tokenizer_json();
    j_ink["added_tokens"] = added_toks(&[
        (199999, "<|endoftext|>", true),
        (200000, "<|message_user|>", true),
        (200001, "<|message_model|>", true),
        (200002, "<|message_system|>", true),
        (200003, "<|message_tool|>", true),
        (200004, "<|content_text|>", true),
        (200006, "<|content_model_end_sampling|>", true),
        (200008, "<|content_thinking|>", true),
        (200010, "<|end_message|>", true),
        (200024, "<|content_xml|>", true),
        (200049, "<|content_invoke_tool_json|>", true),
    ]);
    let tok = tok_from(j_ink);
    assert_eq!(tok.chat_template_style(), ChatTemplateStyle::Inkling);
    assert_eq!(tok.eos_token_id(), 200_006);
    assert_eq!(
        tok.decode(&[200_001, 200_008, 200_010, 200_001, 200_004, 200_010, 200_006], true).unwrap(),
        "<|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|><|end_message|>"
    );

    let req = json!({
        "tools": [{"type": "function", "function": {"name": "lookup_vault", "description": "Look up secret", "parameters": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}}}],
        "messages": [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": "Get vault-1"},
            {"role": "assistant", "reasoning_content": "Need lookup", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "lookup_vault", "arguments": "{\"z\":2,\"a\":1}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "{\"code\":\"VLT-9482\"}"}
        ]
    });
    let parsed = parse_chat_messages(&req, ChatTemplateStyle::Inkling);
    assert_eq!(
        apply_chat_template(&parsed, ChatTemplateStyle::Inkling, false),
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

    let (out, flush_calls) = run_chat_stream(
        ChatTemplateStyle::Inkling,
        true,
        Some("ink"),
        &[
            "<|message_mo", "del|><|content_think", "ing|>17*56=952<|end_mes",
            "sage|><|message_model|><|content_te", "xt|>955<|end_message|><|message_model|>lookup_va",
            "ult<|content_invoke_tool_json|>{\"name\":\"lookup_vault\",\"args\":{\"key\":\"vault-1\"}}<|end_message|>",
        ],
    );
    assert_eq!(flush_calls, []);
    assert_stream(
        &out,
        "17*56=952",
        "955",
        &[("ink_1", "lookup_vault", "{\"key\":\"vault-1\"}")],
    );
}

#[test]
fn bpe_tokenizer_vocab_pieces_decodes_bytes_and_clears_special_tokens() {
    let tok_json = json!({
        "model": {"type": "BPE", "vocab": {"{": 0, "Ġhi": 1, "<|endoftext|>": 2}, "merges": []},
        "added_tokens": added_toks(&[(2, "<|endoftext|>", true), (3, "</think>", false)])
    });
    let pieces = tok_from(tok_json).vocab_pieces();
    assert_eq!(pieces.len(), 4);
    assert_eq!(pieces[0], b"{");
    assert_eq!(pieces[1], b" hi");
    assert_eq!(pieces[2], b"");
    assert_eq!(pieces[3], b"</think>");
}

#[test]
fn qwen3_instruct_template_detected_from_sibling_jinja_and_omits_empty_think_tags() {
    let j = make_synthetic_tokenizer_json();
    assert_eq!(
        tok_with_sibling(&j, None).chat_template_style(),
        ChatTemplateStyle::Qwen3
    );
    let inst = tok_with_jinja(
        &j,
        "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}",
    );
    assert_eq!(inst.chat_template_style(), ChatTemplateStyle::Qwen3Instruct);
    assert_eq!(
        apply_chat_template(
            &[ChatMessage::new("user", "Hi")],
            ChatTemplateStyle::Qwen3Instruct,
            false
        ),
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
    );
    let think = tok_with_jinja(&j, "{%- if enable_thinking is defined and enable_thinking is false %}<think>\\n\\n</think>\\n\\n{%- endif %}");
    assert_eq!(think.chat_template_style(), ChatTemplateStyle::Qwen3);
}

#[test]
fn llama3_tokenizer_detection_with_tiktoken_regex_eos_and_chat_template() {
    let tok = tok_from(make_llama3_tokenizer_json(&[(128009, "<|eot_id|>", true)]));
    assert_eq!(tok.chat_template_style(), ChatTemplateStyle::Llama3);
    assert_eq!(tok.eos_token_id(), 128_009);
    assert_eq!(
        tok_from(make_llama3_tokenizer_json(&[])).eos_token_id(),
        128_001
    );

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
    assert_assistant_splice(&tok, ChatTemplateStyle::Llama3, &[259, 264], 128_009, true);

    let (out, _) = run_chat_stream(ChatTemplateStyle::Llama3, false, None, &["hello world"]);
    assert_stream(&out, "", "hello world", &[]);
}

#[test]
fn mistral_tokenizer_detection_from_tokens_and_sibling_config_and_chat_template() {
    let tok = tok_from(make_mistral_tokenizer_json(&[
        (302, "[INST]", true),
        (303, "[/INST]", true),
    ]));
    assert_eq!(tok.chat_template_style(), ChatTemplateStyle::Mistral);
    assert_eq!(tok.eos_token_id(), 301);

    let base_j = make_mistral_tokenizer_json(&[]);
    let tok_jinja = tok_with_sibling(
        &base_j,
        Some((
            "tokenizer_config.json",
            r#"{"chat_template":"{{ bos_token }}{% for m in messages %}[INST] {{ m['content'] }} [/INST]{% endfor %}"}"#,
        )),
    );
    assert_eq!(tok_jinja.chat_template_style(), ChatTemplateStyle::Mistral);
    assert_eq!(tok_jinja.eos_token_id(), 301);
    let tok_cfg = tok_with_sibling(
        &base_j,
        Some(("config.json", r#"{"model_type":"mistral"}"#)),
    );
    assert_eq!(tok_cfg.chat_template_style(), ChatTemplateStyle::Mistral);

    assert_eq!(
        apply_chat_template(
            &[ChatMessage::new("user", "Hi")],
            ChatTemplateStyle::Mistral,
            false
        ),
        "<s>[INST] Hi [/INST]"
    );
    let msgs = vec![
        ChatMessage::new("system", "Be concise."),
        ChatMessage::new("user", "Hi"),
        ChatMessage::new("assistant", "hello world"),
        ChatMessage::new("user", "Again"),
    ];
    let rendered = apply_chat_template(&msgs, ChatTemplateStyle::Mistral, false);
    assert_eq!(
        rendered,
        "<s>[INST] Be concise.\n\nHi [/INST]hello world</s>[INST] Again [/INST]"
    );
    let (encoded, _) =
        encode_chat_messages(&tok, &msgs, ChatTemplateStyle::Mistral, false, None).unwrap();
    assert_eq!(encoded, tok.encode(&rendered).unwrap());
    assert_assistant_splice(&tok, ChatTemplateStyle::Mistral, &[259, 264], 301, true);

    let (out, _) = run_chat_stream(ChatTemplateStyle::Mistral, false, None, &["hello world"]);
    assert_eq!(out.content, "hello world");
}

#[test]
fn tokenizer_clears_baked_in_truncation_and_padding() {
    let mut j = make_synthetic_tokenizer_json();
    j["truncation"] =
        json!({"direction": "Right", "max_length": 2048, "strategy": "LongestFirst", "stride": 0});
    j["padding"] = json!({"strategy": {"Fixed": 16}, "direction": "Right", "pad_to_multiple_of": null, "pad_id": 0, "pad_type_id": 0, "pad_token": "<|endoftext|>"});
    let tok = tok_from(j);
    assert!(tok.encode(&"hi ".repeat(2500)).unwrap().len() > 2048);
    assert!(tok.encode("hi").unwrap().len() < 16);
}

#[test]
fn qwen3_instruct_strips_untrained_think_added_tokens_while_thinking_preserves_them() {
    let j = make_synthetic_tokenizer_json();
    let tok_inst = tok_with_jinja(
        &j,
        "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}",
    );
    assert_eq!(
        tok_inst.chat_template_style(),
        ChatTemplateStyle::Qwen3Instruct
    );
    assert_eq!(tok_inst.vocab_size(), 305);
    let inst_ids = tok_inst.encode("<think>hi</think>").unwrap();
    assert!(!inst_ids.contains(&303) && !inst_ids.contains(&304));
    assert_eq!(
        tok_inst.decode(&inst_ids, true).unwrap(),
        "<think>hi</think>"
    );

    let tok_think = tok_with_jinja(&j, "{%- if enable_thinking is defined and enable_thinking is false %}<think>\\n\\n</think>\\n\\n{%- endif %}");
    assert_eq!(tok_think.chat_template_style(), ChatTemplateStyle::Qwen3);
    let think_ids = tok_think.encode("<think>hi</think>").unwrap();
    assert!(think_ids.contains(&303) && think_ids.contains(&304));
}

#[test]
fn qwen3_instruct_history_think_branch_strips_untrained_tokens_while_always_thinking_keeps_them() {
    let j = make_synthetic_tokenizer_json();
    let tok_inst = tok_with_jinja(
        &j,
        "{%- if '</think>' in content %}{%- set reasoning_content = content.split('</think>')[0].split('<think>')[-1] %}{%- endif %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}",
    );
    assert_eq!(
        tok_inst.chat_template_style(),
        ChatTemplateStyle::Qwen3Instruct
    );
    assert_eq!(tok_inst.vocab_size(), 305);
    let inst_ids = tok_inst.encode("<think>hi</think>").unwrap();
    assert!(!inst_ids.contains(&303) && !inst_ids.contains(&304));
    assert_eq!(
        tok_inst.decode(&inst_ids, true).unwrap(),
        "<think>hi</think>"
    );

    let tok_always = tok_with_jinja(
        &j,
        "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n<think>\\n' }}{%- endif %}",
    );
    let always_ids = tok_always.encode("<think>hi</think>").unwrap();
    assert!(always_ids.contains(&303) && always_ids.contains(&304));
}

#[test]
fn harmony_tokenizer_detection_template_and_stream_parser() {
    let mut j = make_synthetic_tokenizer_json();
    j["added_tokens"] = added_toks(&[
        (199998, "<|startoftext|>", true),
        (199999, "<|endoftext|>", true),
        (200002, "<|return|>", true),
        (200003, "<|constrain|>", true),
        (200005, "<|channel|>", true),
        (200006, "<|start|>", true),
        (200007, "<|end|>", true),
        (200008, "<|message|>", true),
        (200012, "<|call|>", true),
    ]);
    let tok = tok_from(j);
    assert_eq!(tok.chat_template_style(), ChatTemplateStyle::Harmony);
    assert_eq!(tok.eos_token_id(), 200002);
    let ids = tok
        .encode("<|channel|>final<|message|>hi<|return|>")
        .unwrap();
    assert_eq!(
        tok.decode(&ids, true).unwrap(),
        "<|channel|>final<|message|>hi"
    );

    let body = json!({
        "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather in Tokyo?"}],
        "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Fetch weather", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}}, "required": ["city"]}}}]
    });
    let rendered = apply_chat_template(
        &parse_chat_messages(&body, ChatTemplateStyle::Harmony),
        ChatTemplateStyle::Harmony,
        true,
    );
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

    let (o1, _) = run_chat_stream(
        ChatTemplateStyle::Harmony,
        true,
        None,
        &[
            "<|channel|>analysis<|message|>Thinking",
            " hard.<|end|><|start|>assistant<|channel|>final<|message|>42",
        ],
    );
    assert_stream(&o1, "Thinking hard.", "42", &[]);

    let (o2, flush2) = run_chat_stream(ChatTemplateStyle::Harmony, true, Some("h"), &["<|channel|>analysis<|message|>Need weather.<|end|>", "<|start|>assistant to=functions.get_weather<|channel|>commentary <|constrain|>json<|message|>{\"city\":\"Tokyo\"}"]);
    assert_eq!(flush2.len(), 1);
    assert_stream(
        &o2,
        "Need weather.",
        "",
        &[("h_1", "get_weather", "{\"city\":\"Tokyo\"}")],
    );

    let (o3, _) = run_chat_stream(
        ChatTemplateStyle::Harmony,
        true,
        Some("r"),
        &["<|channel|>commentary to=functions.ping <|constrain|>json<|message|>{}<|call|>"],
    );
    assert_stream(&o3, "", "", &[("r_1", "ping", "{}")]);

    let (o4, _) = run_chat_stream(ChatTemplateStyle::Harmony, true, None, &["<|channel|>analysis<|message|>step<|end|><|start|>assistant<|channel|>commentary to=commentary <|constrain|>response<|message|>955"]);
    assert_stream(&o4, "step", "955", &[]);
}

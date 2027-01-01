//! Unit tests for `xedeek-frontend::tokenizer`.

mod common;

use common::{
    added_tok, added_toks, byte_level, checkpoint, encode_chat, jinja_model, render,
    run_chat_stream, synthetic_tokenizer, synthetic_with_tokens, user_request,
};
use serde_json::{json, Value};
use xedeek_frontend::tokenizer::{
    BpeTokenizer, ChatProtocol, ChatStreamOutput, ChatStreamParser, IncrementalDetokenizer,
    ModelTokenizer,
};

fn tok_from(v: Value) -> BpeTokenizer {
    BpeTokenizer::from_json_value(v).unwrap()
}

fn assert_stream(out: &ChatStreamOutput, reasoning: &str, content: &str, calls: &[(&str, &str)]) {
    assert_eq!(out.reasoning, reasoning);
    assert_eq!(out.content, content);
    let actual: Vec<_> = out
        .tool_calls
        .iter()
        .map(|call| (call.name.as_str(), call.arguments.as_str()))
        .collect();
    assert_eq!(actual, calls);
}

#[test]
fn bpe_encode_decode_and_added_tokens() {
    let tok = tok_from(synthetic_tokenizer());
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
    let tok = tok_from(synthetic_tokenizer());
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
fn deepseek_markers_keep_the_declared_id_range() {
    let tok = tok_from(json!({
        "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []},
        "added_tokens": added_toks(&[
            (1, "<｜User｜>", true),
            (2, "<｜Assistant｜>", true),
            (3, "<｜end▁of▁sentence｜>", true),
        ])
    }));
    assert_eq!(tok.vocab_size(), 4);
    assert_eq!(tok.vocab_pieces().len(), 4);
    assert_eq!(tok.encode("<｜User｜>a<｜Assistant｜>").unwrap(), [1, 0, 2]);
}

#[test]
fn canonical_eos_role_supplements_checkpoint_stop_ids() {
    let j = json!({
        "version": "2.0",
        "model": {"type": "BPE", "byte_level": true, "vocab": {"a": 0}, "merges": []},
        "added_tokens": added_toks(&[(7, "<stop>", true), (9, "<done>", true)]),
        "role_to_token": {"eos_token": "<stop>"}
    });
    let tok = ModelTokenizer::from_json_value(j.clone()).unwrap();
    assert_eq!(tok.generation().primary(), 7);
    assert_eq!(tok.generation().eos_token_ids, [7]);
    assert_eq!(tok.bpe().encode("a<stop>").unwrap(), [0, 7]);

    let configured = checkpoint(&j, &[("generation_config.json", r#"{"eos_token_id":9}"#)]);
    assert_eq!(configured.generation().primary(), 9);
    assert_eq!(configured.generation().eos_token_ids, [9, 7]);

    let nested = checkpoint(
        &j,
        &[(
            "config.json",
            r#"{"text_config":{"model_type":"llama","eos_token_id":[9,7]}}"#,
        )],
    );
    assert!(nested.chat().is_none());
    assert_eq!(nested.generation().eos_token_ids, [9, 7]);
}

#[test]
fn plain_bpe_preserves_merges_and_utf8_bytes_with_explicit_nulls() {
    let tok = tok_from(json!({
        "version": "1.0",
        "pre_tokenizer": null,
        "decoder": null,
        "model": {"type": "BPE", "vocab": {"1": 0, "2": 1, "12": 2, "é": 3}, "merges": [["1", "2"]]}
    }));
    assert_eq!(tok.encode("12").unwrap(), [2]);
    assert_eq!(tok.vocab_pieces()[3], "é".as_bytes());
}

#[test]
fn byte_level_decoder_sequence_applies_replacements_after_utf8_assembly() {
    let mut j = synthetic_tokenizer();
    j["decoder"] = json!({
        "type": "Sequence",
        "decoders": [
            byte_level(),
            {"type": "Replace", "pattern": {"String": " 中"}, "content": "!"}
        ]
    });
    let tok = tok_from(j);
    assert_eq!(
        tok.decode(&[259, 32, 0xE4, 0xB8, 0xAD, 302], true).unwrap(),
        "hello!"
    );
}

#[test]
fn omitted_stages_preserve_plain_bpe_even_with_sparse_ids() {
    let mut j = json!({
        "version": "1.0",
        "model": {"type":"BPE", "vocab":{"1":0,"2":1,"12":2,"é":3},"merges":[["1","2"]]}
    });
    let plain = tok_from(j.clone());
    assert_eq!(plain.encode("12é").unwrap(), [2, 3]);

    j["added_tokens"] = added_toks(&[(200018, "<unrelated>", true)]);
    let sparse = tok_from(j);
    assert_eq!(sparse.encode("12é").unwrap(), [2, 3]);
    // Without a decoder the backend separates token strings with a space.
    assert_eq!(sparse.decode(&[2, 3], false).unwrap(), "12 é");
}

#[test]
fn digit_split_changes_merges_without_changing_chat_protocol() {
    let mut j = synthetic_tokenizer();
    j["model"]["vocab"]["12"] = json!(266);
    j["model"]["vocab"]["123"] = json!(267);
    j["model"]["vocab"]["1234"] = json!(268);
    j["model"]["merges"].as_array_mut().unwrap().extend([
        json!(["1", "2"]),
        json!(["12", "3"]),
        json!(["123", "4"]),
    ]);
    let template = &[("chat_template.jinja", "{{ messages[0].content }}")];
    let plain = checkpoint(&j, template);
    assert_eq!(plain.bpe().encode("1234").unwrap(), [268]);
    assert_eq!(plain.chat().unwrap().protocol(), ChatProtocol::Jinja);
    j["pre_tokenizer"] = json!({
        "type":"Sequence", "pretokenizers":[
            {"type":"Split","pattern":{"Regex":r"\p{N}{1,3}"},"behavior":"Isolated","invert":false},
            byte_level()
        ]
    });
    let canonical = tk_convert::canonicalize_str(&j.to_string()).unwrap();
    let assert_split = |spec: &Value| {
        let split = checkpoint(spec, template);
        let ids = [267, 52, 228, 184, 173, 32];
        assert_eq!(split.bpe().encode("1234中 ").unwrap(), ids);
        assert_eq!(split.bpe().decode(&ids, false).unwrap(), "1234中 ");
        assert_eq!(split.chat().unwrap().protocol(), ChatProtocol::Jinja);
    };
    assert_split(&j);
    assert_split(&serde_json::from_str(&canonical).unwrap());
}

#[test]
fn qwen_protocol_depends_on_checkpoint_metadata_not_vocab_extent() {
    let mut j = synthetic_tokenizer();
    let q38 = checkpoint(
        &j,
        &[(
            "config.json",
            r#"{"text_config":{"model_type":"qwen4_exp_text"}}"#,
        )],
    );
    assert!(q38.chat().is_none());
    j["added_tokens"]
        .as_array_mut()
        .unwrap()
        .push(added_tok(248076, "<unrelated>", true));
    let sparse = ModelTokenizer::from_json_value(j).unwrap();
    assert_eq!(sparse.bpe().vocab_size(), 248077);
    assert!(sparse.chat().is_none());

    // Qwen4 `tokenizer-compat/tokenizer.json` marks `<think>`/`<tool_call>` as `"special": true`.
    let model = qwen4_model(synthetic_with_tokens(&[
        (300, "<|endoftext|>", true),
        (301, "<|im_start|>", true),
        (302, "<|im_end|>", true),
        (248058, "<tool_call>", true),
        (248059, "</tool_call>", true),
        (248068, "<think>", true),
        (248069, "</think>", true),
    ]));
    let ids = [248068, 248069, 248058, 248059];
    assert_eq!(model.bpe().decode(&ids, true).unwrap(), "");
    assert_eq!(model.bpe().vocab_pieces()[248068], Vec::<u8>::new());
    assert_eq!(
        model.decode_output(&ids, true).unwrap(),
        "<think></think><tool_call></tool_call>"
    );
    let prompt = encode_chat(&model, user_request("<think>"), true);
    assert_eq!(
        prompt.token_ids.iter().filter(|&&id| id == 248068).count(),
        1
    );
    assert_eq!(prompt.token_ids.last(), Some(&248068));
}

#[test]
fn chat_templates_and_think_stream_parser() {
    let model = jinja_model(
        r"{% for m in messages %}{{ '<|im_start|>' ~ m.role ~ '\n' ~ m.content ~ '<|im_end|>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% if not enable_thinking %}{{ '<think>\n\n</think>\n\n' }}{% endif %}{% endif %}",
    );
    let body = json!({"messages":[{"role":"system","content":"Be concise."},{"role":"user","content":"Hi"}]});
    let pfx="<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n";
    assert_eq!(render(&model, body.clone(), true), pfx);
    assert_eq!(
        render(&model, body, false),
        format!("{pfx}<think>\n\n</think>\n\n")
    );

    let (o, _) = run_chat_stream(
        ChatStreamParser::new(ChatProtocol::Jinja, false, false),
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
    let transcript = "<tool_call>\n<function=search>\n<parameter=zebra>\nfirst\n</parameter>\n\
        <parameter=alpha>\n2\n</parameter>\n<parameter=middle>\ntrue\n</parameter>\n\
        </function>\n</tool_call>\n\
        <tool_call>\n{\"name\":\"ping\",\"arguments\":{\"host\":\"localhost\"}}\n</tool_call>";
    let (batch, _) = run_chat_stream(
        ChatStreamParser::new(ChatProtocol::Jinja, false, true),
        &[transcript],
    );
    assert_eq!(batch.raw_content, transcript);
    assert_stream(
        &batch,
        "",
        "\n",
        &[
            (
                "search",
                "{\"zebra\":\"first\",\"alpha\":2,\"middle\":true}",
            ),
            ("ping", "{\"host\":\"localhost\"}"),
        ],
    );

    let (out, _) = run_chat_stream(
        ChatStreamParser::new(ChatProtocol::Jinja, false, true),
        &[
            "Wait ",
            "<tool_",
            "call>\n<function=get_weather>\n<parameter=city>\n",
            "Tokyo\n</parameter>\n</function>\n</tool",
            "_call>",
            "<tool_call>{\"name\":\"time\",\"arguments\":{}}</tool_call>",
        ],
    );
    assert_stream(
        &out,
        "",
        "Wait ",
        &[("get_weather", "{\"city\":\"Tokyo\"}"), ("time", "{}")],
    );
}

#[test]
fn cache_breakpoints_are_verified_against_complete_template_output() {
    let tok = jinja_model(
        "{% for m in messages %}{{ m.content if m.content is string else \
        m.content|map(attribute='text')|join }}<|im_end|>{% endfor %}",
    );
    let req = json!({"messages": [
        {"role": "system", "content": "Be concise.", "cache_control": {"type": "ephemeral"}},
        {"role": "user", "content": [{"type": "text", "text": "hello"}, {"type": "text", "text": " world", "cache_control": {"type": "ephemeral"}}]},
        {"role": "assistant", "content": "ok", "cache_control": {"type": "persistent"}},
        {"role": "user", "content": "follow up"}
    ]});
    let prompt = encode_chat(&tok, req, false);
    let bps = prompt.cache_breakpoints;
    assert_eq!(bps.len(), 2);
    assert_eq!(prompt.token_ids[bps[0] - 1], 302);
    assert_eq!(prompt.token_ids[bps[1] - 1], 302);
    assert_eq!(prompt.system_end, bps[0]);
}

#[test]
fn jinja_does_not_split_bpe_at_a_noncanonical_cache_boundary() {
    let tok = jinja_model("{% for m in messages %}{{m.content}}{% endfor %}");
    let prompt = encode_chat(
        &tok,
        json!({"messages":[{"role":"user","content":"he","cache_control":{"type":"ephemeral"}},{"role":"assistant","content":"llo"}]}),
        false,
    );
    assert_eq!(prompt.token_ids, [259]);
    assert_eq!(prompt.cache_breakpoints, Vec::<usize>::new());
}

#[test]
fn sliding_window_incremental_detokenizer_matches_full_decode_over_long_stream() {
    let tok = tok_from(synthetic_tokenizer());
    let unit: &[i32] = &[
        259, 264, 0x20, 0xE4, 0xB8, 0xAD, 0xE6, 0x96, 0x87, 0xF0, 0x9F, 0x9A, 0x80, 303, 259, 304,
        302, 0x0A,
    ];
    let all_ids: Vec<i32> = unit.repeat(100);
    let mut detok = IncrementalDetokenizer::new(&tok);
    let mut streamed: String = all_ids
        .iter()
        .map(|&id| detok.push(&[id]).unwrap())
        .collect();
    streamed.push_str(&detok.flush().unwrap());
    assert_eq!(detok.token_ids(), all_ids);
    assert_eq!(streamed, tok.decode(&all_ids, true).unwrap());
}

#[test]
fn chat_stream_parser_supports_deterministic_tool_call_ids() {
    let mut det = ChatStreamParser::new(ChatProtocol::Jinja, false, true).with_id_prefix("det");
    let c1 = det.push("<tool_call>{\"name\":\"ping\",\"arguments\":{}}</tool_call>");
    let c2 = det.push("<tool_call>{\"name\":\"pong\",\"arguments\":{}}</tool_call>");
    assert_eq!(c1.tool_calls[0].id, "det_1");
    assert_eq!(c2.tool_calls[0].id, "det_2");
}

#[test]
fn inkling_native_eos_structural_tags_template_and_stream_parser() {
    let j_ink = synthetic_with_tokens(&[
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
    let tok=ModelTokenizer::with_metadata(j_ink,&json!({"eos_token":"<|content_model_end_sampling|>","chat_template":"{%- generation -%}{{ messages[2].tool_calls[0].function.arguments|tojson(sort_keys=true,separators=(',',':')) }}{%- endgeneration -%}"}),None).unwrap();
    assert_eq!(tok.chat().unwrap().protocol(), ChatProtocol::Inkling);
    assert_eq!(tok.generation().primary(), 200006);
    assert_eq!(tok.decode_output(&[200001,200008,200010,200001,200004,200010,200006],true).unwrap(),"<|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|><|end_message|>");
    let req = json!({
        "tools": [{"type": "function", "function": {"name": "lookup_vault", "description": "Look up secret", "parameters": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}}}],
        "messages": [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": "Get vault-1"},
            {"role": "assistant", "reasoning_content": "Need lookup", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "lookup_vault", "arguments": "{\"z\":2,\"a\":1}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "{\"code\":\"VLT-9482\"}"}
        ]
    });
    assert_eq!(render(&tok, req, false), r#"{"a":1,"z":2}"#);
    let (out, flush_calls) = run_chat_stream(
        ChatStreamParser::new(ChatProtocol::Inkling, false, true).with_id_prefix("ink"),
        &[
            "<|message_mo", "del|><|content_think", "ing|>17*56=952<|end_mes",
            "sage|><|message_model|><|content_te", "xt|>955<|end_message|><|message_model|>lookup_va",
            "ult<|content_invoke_tool_json|>{\"name\":\"lookup_vault\",\"args\":{\"key\":\"vault-1\"}}<|end_message|>",
        ],
    );
    assert_eq!(flush_calls, []);
    assert_eq!(out.tool_calls[0].id, "ink_1");
    assert_stream(
        &out,
        "17*56=952",
        "955",
        &[("lookup_vault", "{\"key\":\"vault-1\"}")],
    );
}

#[test]
fn bpe_tokenizer_vocab_pieces_decodes_bytes_and_clears_special_tokens() {
    let tok_json = json!({
        "pre_tokenizer": byte_level(),
        "decoder": byte_level(),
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
fn tokenizer_metadata_and_jinja_are_independent() {
    let bare = checkpoint(&synthetic_tokenizer(), &[]);
    assert!(bare.chat().is_none());
    let inst = jinja_model("{# enable_thinking <think> #}{{messages[0].content.upper()}}");
    let think = jinja_model("{{messages[0].content}}{% if enable_thinking %}<think>{% endif %}");
    let req = user_request("hi");
    assert_eq!(render(&inst, req.clone(), true), "HI");
    assert_eq!(render(&think, req, true), "hi<think>");
    assert_eq!(
        inst.bpe().encode("<think>hi</think>").unwrap(),
        [303, 104, 105, 304]
    );
    assert_eq!(
        think.bpe().encode("<think>hi</think>").unwrap(),
        [303, 104, 105, 304]
    );
}

#[test]
fn llama_markers_do_not_supply_a_template() {
    let mut j = synthetic_with_tokens(&[
        (128000, "<|begin_of_text|>", true),
        (128001, "<|end_of_text|>", true),
        (128006, "<|start_header_id|>", true),
        (128007, "<|end_header_id|>", true),
        (128009, "<|eot_id|>", true),
    ]);
    // Llama-3 uses cl100k/tiktoken `\p{N}{1,3}` regex; must NOT misclassify as Inkling.
    j["pre_tokenizer"] = json!({
        "type": "Sequence",
        "pretokenizers": [{
            "type": "Split",
            "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}
        }, byte_level()]
    });
    let base = ModelTokenizer::from_json_value(j.clone()).unwrap();
    assert!(base.chat().is_none());
    let model = checkpoint(
        &j,
        &[(
            "tokenizer_config.json",
            r#"{"eos_token":"<|eot_id|>","chat_template":"<|begin_of_text|>{% for m in messages %}<|start_header_id|>{{m.role}}<|end_header_id|>\n\n{{m.content}}<|eot_id|>{% endfor %}<|start_header_id|>assistant<|end_header_id|>\n\n{{''}}"}"#,
        )],
    );
    assert_eq!(model.generation().primary(), 128009);
    assert_eq!(
        render(&model, user_request("Hi"), false),
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>\
         <|start_header_id|>assistant<|end_header_id|>\n\n"
    );
}

#[test]
fn mistral_template_uses_declared_bos_and_eos() {
    let j = synthetic_with_tokens(&[
        (300, "<s>", true),
        (301, "</s>", true),
        (302, "[INST]", true),
        (303, "[/INST]", true),
    ]);
    let model = checkpoint(
        &j,
        &[(
            "tokenizer_config.json",
            r#"{"bos_token":"<s>","eos_token":"</s>","chat_template":"{{ bos_token }}{% for m in messages %}[INST] {{m.content}} [/INST]{% endfor %}"}"#,
        )],
    );
    assert_eq!(model.generation().primary(), 301);
    assert_eq!(
        render(&model, user_request("Hi"), false),
        "<s>[INST] Hi [/INST]"
    );
}

#[test]
fn tokenizer_clears_baked_in_truncation_and_padding() {
    let mut j = synthetic_tokenizer();
    j["truncation"] =
        json!({"direction": "Right", "max_length": 2048, "strategy": "LongestFirst", "stride": 0});
    j["padding"] = json!({"strategy": {"Fixed": 16}, "direction": "Right", "pad_to_multiple_of": null, "pad_id": 0, "pad_type_id": 0, "pad_token": "<|endoftext|>"});
    let tok = tok_from(j);
    assert!(tok.encode(&"hi ".repeat(2500)).unwrap().len() > 2048);
    assert!(tok.encode("hi").unwrap().len() < 16);
}

#[test]
fn harmony_tokenizer_detection_template_and_stream_parser() {
    let j = synthetic_with_tokens(&[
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
    let tok = ModelTokenizer::with_metadata(j, &json!({"eos_token":"<|return|>"}), None).unwrap();
    assert_eq!(tok.generation().primary(), 200002);
    let stops = tok.chat().unwrap().stop_ids();
    let (_, extra) = tok.generation().resolve(-1, false, stops);
    assert!(extra.contains(&tok.bpe().token_to_id("<|call|>").unwrap()));
    assert_eq!(tok.generation().resolve(-1, true, stops), (-1, vec![]));
    let ids = tok
        .bpe()
        .encode("<|channel|>final<|message|>hi<|return|>")
        .unwrap();
    assert_eq!(
        tok.decode_output(&ids, true).unwrap(),
        "<|channel|>final<|message|>hi"
    );
    let body = json!({
        "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather in Tokyo?"}],
        "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Fetch weather", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}}, "required": ["city"]}}}]
    });
    let rendered = render(&tok, body, true);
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
        ChatStreamParser::new(ChatProtocol::Harmony, false, true),
        &[
            "<|channel|>analysis<|message|>Thinking",
            " hard.<|end|><|start|>assistant<|channel|>final<|message|>42",
        ],
    );
    assert_stream(&o1, "Thinking hard.", "42", &[]);

    let (o2, flush2) = run_chat_stream(
        ChatStreamParser::new(ChatProtocol::Harmony, false, true).with_id_prefix("h"),
        &[
            "<|channel|>analysis<|message|>Need weather.<|end|>",
            "<|start|>assistant to=functions.get_weather<|channel|>commentary \
             <|constrain|>json<|message|>{\"city\":\"Tokyo\"}",
        ],
    );
    assert_eq!(flush2.len(), 1);
    assert_eq!(o2.tool_calls[0].id, "h_1");
    assert_stream(
        &o2,
        "Need weather.",
        "",
        &[("get_weather", "{\"city\":\"Tokyo\"}")],
    );

    let (o3, _) = run_chat_stream(
        ChatStreamParser::new(ChatProtocol::Harmony, false, true).with_id_prefix("r"),
        &["<|channel|>commentary to=functions.ping <|constrain|>json<|message|>{}<|call|>"],
    );
    assert_eq!(o3.tool_calls[0].id, "r_1");
    assert_stream(&o3, "", "", &[("ping", "{}")]);

    let (o4, _) = run_chat_stream(
        ChatStreamParser::new(ChatProtocol::Harmony, false, true),
        &[
            "<|channel|>analysis<|message|>step<|end|><|start|>assistant<|channel|>commentary \
           to=commentary <|constrain|>response<|message|>955",
        ],
    );
    assert_stream(&o4, "step", "955", &[]);
}

fn qwen4_spec() -> Value {
    synthetic_with_tokens(&[
        (301, "<|im_start|>", true),
        (302, "<|im_end|>", true),
        (303, "<think>", true),
        (304, "</think>", true),
        (305, "<tool_call>", true),
        (306, "</tool_call>", true),
    ])
}

fn qwen4_model(spec: Value) -> ModelTokenizer {
    ModelTokenizer::with_metadata(spec, &json!({"tokenizer_class":"Qwen4Tokenizer"}), None).unwrap()
}

#[test]
fn native_cache_preserves_the_canonical_prompt() {
    use xedeek_frontend::tokenizer::AssistantTokenEntry;
    let model = qwen4_model(qwen4_spec());
    let chat = model.chat().unwrap();
    let mut body = json!({"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"hello world"},{"role":"user","content":"again"}]});
    let messages = chat.parse_messages(&mut body).unwrap();
    let tok = model.bpe();
    assert!(
        AssistantTokenEntry::from_generated(tok, "hello world", &[256, 257, 111, 264]).is_none()
    );
    let entry = AssistantTokenEntry::from_generated(tok, "hello world", &[259, 264]).unwrap();
    let mut lookup = |_: u64, _: &str, _: &str| Some(entry.clone());
    let cached = chat
        .encode(tok, &messages, false, Some(&mut lookup))
        .unwrap();
    assert_eq!(cached.splice_hits, 1);
    assert_eq!(cached.token_ids, encode_chat(&model, body, false).token_ids);
}

#[test]
fn qwen4_reorders_parallel_results_by_call_id() {
    let model = qwen4_model(qwen4_spec());
    let mut body = json!({"messages":[{"role":"assistant","content":"","tool_calls":[{"id":"a","function":{"name":"time","arguments":{}}},{"id":"b","function":{"name":"time","arguments":{}}}]},{"role":"tool","tool_call_id":"b","content":"second"},{"role":"tool","tool_call_id":"a","content":"first"}]});
    let messages = model.chat().unwrap().parse_messages(&mut body).unwrap();
    assert_eq!(messages.messages()[1].text(), "first");
    assert_eq!(body["messages"][2]["content"], "second");
}

#[test]
fn rejects_non_object_tool_arguments_before_rendering() {
    let model = jinja_model("{{ messages[0].content }}");
    let mut body = json!({"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"time","arguments":"[1]"}}]}]});
    let err = model
        .prepare_chat(&mut body, &mut Vec::new(), false)
        .unwrap_err();
    assert_eq!(
        err.to_string(),
        "chat encoding: tool arguments must be a JSON object"
    );
}

#[test]
fn malformed_added_token_reports_missing_content() {
    let mut spec = synthetic_tokenizer();
    spec["added_tokens"] = json!([{"id":300,"special":true}]);
    assert!(BpeTokenizer::from_json_value(spec)
        .unwrap_err()
        .to_string()
        .contains("content"));
}

#[test]
fn qwen4_refuses_control_words_that_are_ordinary_tokens() {
    let mut spec = qwen4_spec();
    spec["added_tokens"][4]["special"] = json!(false);
    let error =
        ModelTokenizer::with_metadata(spec, &Value::Null, Some(ChatProtocol::Qwen4)).unwrap_err();
    assert!(error.to_string().contains("<tool_call>"));
}

#[test]
fn qwen4_history_preserves_assistant_segments_and_image_order() {
    let mut spec = qwen4_spec();
    spec["added_tokens"].as_array_mut().unwrap().extend([
        added_tok(307, "<|vision_start|>", true),
        added_tok(308, "<|image_pad|>", true),
        added_tok(309, "<|vision_end|>", true),
    ]);
    let model =
        ModelTokenizer::with_metadata(spec, &Value::Null, Some(ChatProtocol::Qwen4)).unwrap();
    let body = json!({"messages":[{"role":"assistant","reasoning":[{"type":"text","text":"hello"}],"content":[{"type":"text","text":" he"},{"type":"text","text":"llo"},{"type":"image_url","image_url":{"url":"data:image/png;base64,YQ=="}},{"type":"text","text":"hello "}]}]});
    let prompt = encode_chat(&model, body, false);
    let expected = [303, 259, 304, 256, 257, 111, 307, 308, 309, 259, 302];
    assert!(prompt
        .token_ids
        .windows(expected.len())
        .any(|w| w == expected));
}

#[test]
fn jinja_bounds_checkpoint_replays_without_changing_prompt() {
    let tok = jinja_model("{% for m in messages %}{{m.content}}<|im_end|>{% endfor %}");
    let body = json!({"messages":vec![json!({"role":"user","content":"hello","cache_control":{"type":"ephemeral"}});128]});
    let prompt = encode_chat(&tok, body, false);
    assert_eq!(prompt.cache_breakpoints, [254, 256]);
    assert_eq!(prompt.token_ids, [259, 302].repeat(128));
}

#[test]
fn jinja_preserves_reasoning_alias_and_converts_content_at_the_protocol_boundary() {
    let model =
        jinja_model("{% for m in messages %}{{m.reasoning_content}}[{{m.content}}]{% endfor %}");
    let body = json!({"messages":[{"role":"user","content":[{"type":"text","text":"he"},{"type":"text","text":"llo"}]},{"role":"assistant","reasoning":"why","content":null}]});
    assert_eq!(render(&model, body, false), "[hello]why[]");
}

#[test]
fn non_thinking_instruct_strips_untrained_think_tokens_while_thinking_preserves_them() {
    // Non-thinking Instruct template (including legacy history stripping of `</think>`):
    // must strip untrained `<think>`/`</think>` added_tokens while preserving vocab_size.
    let inst = jinja_model(concat!(
        "{%- for m in messages %}",
        "{%- if '</think>' in m.content %}{{ m.content.split('</think>')[-1] }}{%- else %}{{ m.content }}{%- endif %}",
        "{%- endfor %}",
        "{%- if add_generation_prompt %}<|im_start|>assistant\n{%- endif %}"
    ));
    assert_eq!(inst.vocab_size(), 305);
    let inst_ids = inst.encode_text("<think>hello</think>").unwrap();
    assert!(!inst_ids.contains(&303));
    assert!(!inst_ids.contains(&304));
    assert_eq!(
        inst.bpe().decode(&inst_ids, true).unwrap(),
        "<think>hello</think>"
    );

    // Thinking template with `enable_thinking` preserves atomic `<think>`/`</think>` IDs.
    let think = jinja_model(concat!(
        "{%- for m in messages %}{{ m.content }}{%- endfor %}",
        "{%- if add_generation_prompt %}<|im_start|>assistant\n",
        "{%- if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{%- else %}<think>\n{%- endif %}",
        "{%- endif %}"
    ));
    let think_ids = think.encode_text("<think>hello</think>").unwrap();
    assert!(think_ids.contains(&303));
    assert!(think_ids.contains(&304));

    // Always-thinking template (no `enable_thinking`, `<think>` emitted in generation prompt)
    // also preserves atomic `<think>`/`</think>` IDs.
    let always = jinja_model(
        "{%- for m in messages %}{{ m.content }}{%- endfor %}{%- if add_generation_prompt %}<|im_start|>assistant\n<think>\n{%- endif %}",
    );
    let always_ids = always.encode_text("<think>hello</think>").unwrap();
    assert!(always_ids.contains(&303));
    assert!(always_ids.contains(&304));
}

#[test]
fn thinking_generation_prompt_emits_turn1_pre_gen_cache_breakpoint() {
    let think = jinja_model(concat!(
        "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor %}",
        "{%- if add_generation_prompt %}<|im_start|>assistant\n",
        "{%- if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{%- else %}<think>\n{%- endif %}",
        "{%- endif %}"
    ));
    let turn1 = encode_chat(
        &think,
        json!({"messages":[
            {"role":"system","content":"hello"},
            {"role":"user","content":"hello"}
        ]}),
        false,
    );
    let turn2 = encode_chat(
        &think,
        json!({"messages":[
            {"role":"system","content":"hello"},
            {"role":"user","content":"hello"},
            {"role":"assistant","content":"hello"},
            {"role":"user","content":"hello"}
        ]}),
        false,
    );
    assert_eq!(turn1.cache_breakpoints.len(), 1);
    let bp = turn1.cache_breakpoints[0];
    assert!(bp > turn1.system_end && bp < turn1.token_ids.len());
    assert_eq!(&turn1.token_ids[..bp], &turn2.token_ids[..bp]);
    assert_ne!(
        &turn1.token_ids[..],
        &turn2.token_ids[..turn1.token_ids.len()]
    );

    // Non-thinking template emits no automatic pre-generation breakpoint.
    let plain = jinja_model(concat!(
        "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor %}",
        "{%- if add_generation_prompt %}<|im_start|>assistant\n{%- endif %}"
    ));
    let plain_t1 = encode_chat(
        &plain,
        json!({"messages":[{"role":"user","content":"hello"}]}),
        false,
    );
    assert_eq!(plain_t1.cache_breakpoints, Vec::<usize>::new());
}

#[test]
fn tool_unaware_jinja_template_injects_tools_and_formats_tool_history() {
    let legacy_llama3 = jinja_model(concat!(
        "{% set loop_messages = messages %}",
        "{% for message in loop_messages %}",
        "{% set content = '<|im_start|>' + message['role'] + '\n' + message['content'] | trim + '<|im_end|>' %}",
        "{{ content }}{% endfor %}<|im_start|>assistant\n"
    ));
    let tool_def = json!([{
        "type": "function",
        "function": {
            "name": "get_vault_passcode",
            "description": "Retrieve passcode",
            "parameters": {"type": "object", "properties": {"vault_id": {"type": "string"}}}
        }
    }]);

    // Turn 1 without system message: prepends synthetic system turn containing <tools>.
    let t1 = render(
        &legacy_llama3,
        json!({"messages": [{"role": "user", "content": "Get passcode"}], "tools": tool_def}),
        false,
    );
    assert!(t1.starts_with("<|im_start|>system\n# Tools\n"));
    assert!(t1.contains("<tools>\n"));
    assert!(t1.contains("\"name\":\"get_vault_passcode\""));
    assert!(t1.contains("<tool_call>"));
    assert!(t1.contains("<|im_start|>user\nGet passcode<|im_end|>"));

    // Turn 1 with existing system message: appends <tools> block and keeps single system turn.
    let t1_sys = render(
        &legacy_llama3,
        json!({
            "messages": [
                {"role": "system", "content": "Use tools."},
                {"role": "user", "content": "Get passcode"}
            ],
            "tools": tool_def
        }),
        false,
    );
    assert!(t1_sys.starts_with("<|im_start|>system\nUse tools.\n\n# Tools\n"));
    assert_eq!(t1_sys.matches("<|im_start|>system\n").count(), 1);

    // Turn 2 with assistant tool_calls + tool result: formats <tool_call> and <tool_response>.
    let t2 = render(
        &legacy_llama3,
        json!({
            "messages": [
                {"role": "user", "content": "Get passcode"},
                {"role": "assistant", "content": "", "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_vault_passcode", "arguments": "{\"vault_id\":\"alpha-7\"}"}
                }]},
                {"role": "tool", "tool_call_id": "call_1", "content": "{\"passcode\":\"VLT-9482\"}"}
            ],
            "tools": tool_def
        }),
        false,
    );
    assert!(t2.contains("<|im_start|>assistant\n<tool_call>\n{\"name\":\"get_vault_passcode\",\"arguments\":{\"vault_id\":\"alpha-7\"}}\n</tool_call><|im_end|>"));
    assert!(t2.contains("<|im_start|>user\n<tool_response>\n{\"passcode\":\"VLT-9482\"}\n</tool_response><|im_end|>"));

    // Tool-aware template referencing `tools` is untouched (no fallback injection).
    let tool_aware = jinja_model(
        "{% if tools %}NATIVE:{{ tools|length }}{% endif %}{% for m in messages %}{{ m.role }}:{{ m.content }}{% endfor %}",
    );
    let native = render(
        &tool_aware,
        json!({"messages": [{"role": "user", "content": "hi"}], "tools": tool_def}),
        false,
    );
    assert_eq!(native, "NATIVE:1user:hi");
}

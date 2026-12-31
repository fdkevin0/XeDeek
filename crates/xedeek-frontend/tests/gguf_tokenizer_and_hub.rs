//! Tier-1 integration tests for `ModelTokenizer::from_gguf` (`gpt2` BPE presets, `llama`
//! SentencePiece Prefix-Trie merge reconstruction, `CONTROL` EOG multi-stop scanning, `minijinja`
//! BOS/EOS injection, `vocab_pieces()` decoding) and `select_gguf_repo_files`.

#[path = "../../xedeek-model-io/tests/gguf_synth/mod.rs"]
mod gguf_synth;

use std::path::Path;

use gguf_synth::GgufBuilder;
use serde_json::json;
use xedeek_core::TensorDType;
use xedeek_frontend::tokenizer::{ChatProtocol, ChatStreamParser, ModelTokenizer};
use xedeek_model_io::{
    byte_level_char, inspect_model_path, select_gguf_repo_files, CheckpointSource, GgufArray,
    GgufLoader, GgufValue, RepoFileEntry,
};

fn build_gpt2_gguf(pre: Option<&str>, extra_arch: &str) -> GgufBuilder {
    let g = byte_level_char(0x20);
    let mut tokens: Vec<String> = (0..=255u8)
        .map(|b| byte_level_char(b).to_string())
        .collect();
    let mut types = vec![1i32; 256]; // NORMAL = 1

    let merges = vec![
        "h e".to_owned(),
        "l l".to_owned(),
        "he ll".to_owned(),
        "hell o".to_owned(),
        format!("{g} w"),
        format!("{g}w o"),
        format!("{g}wo r"),
        format!("{g}wor l"),
        format!("{g}worl d"),
    ];
    for m in &merges {
        let (l, r) = m.split_once(' ').unwrap();
        tokens.push(format!("{l}{r}"));
        types.push(1);
    }

    // Add BOS (`<|begin_of_text|>`), primary EOS (`<|end_of_text|>`), secondary CONTROL EOG (`<|eot_id|>`),
    // USER_DEFINED (`<think>`, `</think>`), and UNUSED (`[PAD0]`, `[PAD1]`).
    let bos_id = tokens.len() as u32;
    tokens.push("<|begin_of_text|>".into());
    types.push(3); // CONTROL

    let eos_id = tokens.len() as u32;
    tokens.push("<|end_of_text|>".into());
    types.push(3); // CONTROL

    let eot_id = tokens.len() as u32;
    tokens.push("<|eot_id|>".into());
    types.push(3); // CONTROL

    let _think_id = tokens.len() as u32;
    tokens.push("<think>".into());
    types.push(4); // USER_DEFINED
    tokens.push("</think>".into());
    types.push(4); // USER_DEFINED

    tokens.push("[PAD0]".into());
    types.push(5); // UNUSED
    tokens.push(String::new()); // Empty duplicate padding slot
    types.push(5); // UNUSED

    let _ = eot_id;
    let mut b = GgufBuilder::v3()
        .kv_str("general.architecture", extra_arch)
        .kv_str("tokenizer.ggml.model", "gpt2")
        .kv(
            "tokenizer.ggml.tokens",
            GgufValue::Array(GgufArray::String(tokens)),
        )
        .kv(
            "tokenizer.ggml.merges",
            GgufValue::Array(GgufArray::String(merges)),
        )
        .kv(
            "tokenizer.ggml.token_type",
            GgufValue::Array(GgufArray::I32(types)),
        )
        .kv_u32("tokenizer.ggml.bos_token_id", bos_id)
        .kv_u32("tokenizer.ggml.eos_token_id", eos_id)
        .kv_str(
            "tokenizer.chat_template",
            "{{ bos_token }}{% for m in messages %}<|{{ m.role }}|>{{ m.content }}<|eot_id|>{% endfor %}",
        );
    if let Some(p) = pre {
        b = b.kv_str("tokenizer.ggml.pre", p);
    }
    b
}

fn assert_gpt2_presets_roundtrip(dir: &Path, presets: &[&str]) {
    for &preset in presets {
        let p = dir.join(format!("tok_{preset}.gguf"));
        build_gpt2_gguf(Some(preset), "llama").write_to(&p);
        let gguf = GgufLoader::open(&p).unwrap();
        let tok = ModelTokenizer::from_gguf(&gguf, None).unwrap();

        let ids = tok.encode_text("hello world").unwrap();
        assert_eq!(
            ids.len(),
            2,
            "preset {preset} failed merge on `hello world`"
        );
        assert_eq!(tok.bpe().decode(&ids, true).unwrap(), "hello world");

        let eos_primary = tok.bpe().token_to_id("<|end_of_text|>").unwrap();
        let eot_stop = tok.bpe().token_to_id("<|eot_id|>").unwrap();
        assert_eq!(tok.generation().primary(), eos_primary);
        assert!(tok.generation().eos_token_ids.contains(&eot_stop));

        let mut body = json!({ "messages": [{ "role": "user", "content": "hello world" }] });
        let req = tok.prepare_chat(&mut body, &mut Vec::new(), false).unwrap();
        let prompt = tok.encode_chat(&req, false, None).unwrap();
        let bos_id = tok.bpe().token_to_id("<|begin_of_text|>").unwrap();
        assert_eq!(prompt.token_ids.first().copied(), Some(bos_id));
        assert_eq!(prompt.token_ids.last().copied(), Some(eot_stop));

        let pieces = tok.bpe().vocab_pieces();
        let world_id = tok
            .bpe()
            .token_to_id(&format!("{}world", byte_level_char(0x20)))
            .unwrap() as usize;
        let think_id = tok.bpe().token_to_id("<think>").unwrap() as usize;
        assert_eq!(pieces[world_id], b" world");
        assert_eq!(pieces[think_id], b"<think>");
        assert_eq!(pieces[bos_id as usize], Vec::<u8>::new());
        assert_eq!(pieces[eot_stop as usize], Vec::<u8>::new());
        assert_eq!(pieces.last().unwrap().as_slice(), &[] as &[u8]);
    }
}

#[test]
fn gpt2_bpe_presets_unknown_pre_rejection_control_eog_and_jinja_bos_injection() {
    let dir = tempfile::tempdir().unwrap();
    assert_gpt2_presets_roundtrip(
        dir.path(),
        &[
            "qwen2",
            "qwen35",
            "llama3",
            "llama-bpe",
            "gpt-4o",
            "o200k",
            "deepseek-v3",
            "deepseek-llm",
            "deepseek-r1-qwen",
            "chatglm-bpe",
            "glm4",
            "tekken",
            "pixtral",
            "smollm",
            "gpt-2",
        ],
    );

    // Unknown `tokenizer.ggml.pre` MUST fail instead of silently falling back!
    let bad_path = dir.path().join("unknown_pre.gguf");
    build_gpt2_gguf(Some("totally-unknown-pre-v99"), "qwen3").write_to(&bad_path);
    let bad_gguf = GgufLoader::open(&bad_path).unwrap();
    let err = ModelTokenizer::from_gguf(&bad_gguf, None)
        .unwrap_err()
        .to_string();
    assert!(err.contains("totally-unknown-pre-v99"), "{err}");
}

fn write_controls_gpt2_gguf(
    path: &Path,
    arch: &str,
    pre: &str,
    controls: &[&str],
    bos_id: Option<u32>,
    eos_id: u32,
    chat_template: Option<&str>,
) {
    let tokens: Vec<String> = (0..=255u8)
        .map(|b| byte_level_char(b).to_string())
        .chain(controls.iter().map(|&s| s.to_owned()))
        .collect();
    let types: Vec<i32> = std::iter::repeat_n(1i32, 256)
        .chain(std::iter::repeat_n(3i32, controls.len()))
        .collect();
    let mut b = GgufBuilder::v3()
        .kv_str("general.architecture", arch)
        .kv_str("tokenizer.ggml.model", "gpt2")
        .kv_str("tokenizer.ggml.pre", pre)
        .kv(
            "tokenizer.ggml.tokens",
            GgufValue::Array(GgufArray::String(tokens)),
        )
        .kv(
            "tokenizer.ggml.merges",
            GgufValue::Array(GgufArray::String(Vec::new())),
        )
        .kv(
            "tokenizer.ggml.token_type",
            GgufValue::Array(GgufArray::I32(types)),
        )
        .kv_u32("tokenizer.ggml.eos_token_id", eos_id);
    if let Some(bos) = bos_id {
        b = b.kv_u32("tokenizer.ggml.bos_token_id", bos);
    }
    if let Some(tpl) = chat_template {
        b = b.kv_str("tokenizer.chat_template", tpl);
    }
    b.write_to(path);
}

#[test]
fn harmony_gguf_excludes_intra_turn_end_delimiter_from_eos() {
    let dir = tempfile::tempdir().unwrap();
    let harmony_controls = [
        "<|startoftext|>",
        "<|endoftext|>",
        "<|return|>",
        "<|constrain|>",
        "<|channel|>",
        "<|start|>",
        "<|end|>",
        "<|message|>",
        "<|call|>",
    ];
    let (startoftext_id, endoftext_id, return_id, end_id, call_id) =
        (256u32, 257i32, 258i32, 262i32, 264i32);

    // 1. Auto-inferred Harmony (`gpt-oss` + `eos_token_id == <|return|>`) excludes `<|end|>`.
    let harmony_path = dir.path().join("gpt_oss_harmony.gguf");
    write_controls_gpt2_gguf(
        &harmony_path,
        "gpt-oss",
        "gpt-4o",
        &harmony_controls,
        Some(startoftext_id),
        return_id as u32,
        None,
    );
    let harmony_tok =
        ModelTokenizer::from_gguf(&GgufLoader::open(&harmony_path).unwrap(), None).unwrap();
    assert_eq!(harmony_tok.chat_protocol(), Some(ChatProtocol::Harmony));
    assert_eq!(harmony_tok.generation().primary(), return_id);
    assert_eq!(
        harmony_tok.generation().eos_token_ids,
        vec![return_id, endoftext_id, call_id]
    );
    assert!(!harmony_tok.generation().eos_token_ids.contains(&end_id));
    let (chat_primary, chat_extra) = harmony_tok.stops(-1, false, true);
    assert_eq!(chat_primary, return_id);
    assert_eq!(chat_extra, vec![endoftext_id, call_id]);

    // 2. Explicit `Some(ChatProtocol::Harmony)` override also excludes `<|end|>` while keeping explicit `eos_token_id`.
    let override_path = dir.path().join("harmony_override.gguf");
    write_controls_gpt2_gguf(
        &override_path,
        "llama",
        "gpt-4o",
        &harmony_controls,
        Some(startoftext_id),
        endoftext_id as u32,
        None,
    );
    let override_tok = ModelTokenizer::from_gguf(
        &GgufLoader::open(&override_path).unwrap(),
        Some(ChatProtocol::Harmony),
    )
    .unwrap();
    assert_eq!(override_tok.chat_protocol(), Some(ChatProtocol::Harmony));
    assert_eq!(override_tok.generation().primary(), endoftext_id);
    assert_eq!(
        override_tok.generation().eos_token_ids,
        vec![endoftext_id, return_id, call_id]
    );
}

#[test]
fn phi3_gguf_retains_control_end_delimiter_as_eog_stop() {
    let dir = tempfile::tempdir().unwrap();
    let phi_path = dir.path().join("phi3_eog.gguf");
    write_controls_gpt2_gguf(
        &phi_path,
        "phi3",
        "gpt-2",
        &["<|endoftext|>", "<|end|>"],
        None,
        256,
        Some(
            "{% for m in messages %}<|{{ m.role }}|>\n{{ m.content }}<|end|>\n{% endfor %}<|assistant|>\n",
        ),
    );
    let phi_tok = ModelTokenizer::from_gguf(&GgufLoader::open(&phi_path).unwrap(), None).unwrap();
    assert_eq!(phi_tok.chat_protocol(), Some(ChatProtocol::Jinja));
    assert_eq!(phi_tok.generation().eos_token_ids, vec![256, 257]);
}

#[test]
fn glm4_gguf_preset_and_gmask_sop_register_user_and_observation_eog_stops() {
    let dir = tempfile::tempdir().unwrap();
    let glm_controls = [
        "<|endoftext|>",
        "[MASK]",
        "[gMASK]",
        "<sop>",
        "<|system|>",
        "<|user|>",
        "<|assistant|>",
        "<|observation|>",
    ];
    let (endoftext_id, gmask_id, user_id, assistant_id, observation_id) =
        (256i32, 258u32, 261i32, 262i32, 263i32);

    let glm_path = dir.path().join("glm47_flash_tok.gguf");
    write_controls_gpt2_gguf(
        &glm_path,
        "deepseek2",
        "glm4",
        &glm_controls,
        Some(gmask_id),
        endoftext_id as u32,
        Some(
            "[gMASK]<sop>{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}<|assistant|></think>",
        ),
    );

    let glm_tok = ModelTokenizer::from_gguf(&GgufLoader::open(&glm_path).unwrap(), None).unwrap();
    assert_eq!(glm_tok.chat_protocol(), Some(ChatProtocol::Jinja));
    assert_eq!(glm_tok.generation().primary(), endoftext_id);
    assert_eq!(
        glm_tok.generation().eos_token_ids,
        vec![endoftext_id, user_id, observation_id]
    );
    assert!(!glm_tok.generation().eos_token_ids.contains(&assistant_id));

    let mut body = json!({ "messages": [{ "role": "user", "content": "Hi" }] });
    let req = glm_tok
        .prepare_chat(&mut body, &mut Vec::new(), false)
        .unwrap();
    let prompt = glm_tok.encode_chat(&req, false, None).unwrap();
    assert_eq!(prompt.token_ids[0], gmask_id as i32);

    // Without `[gMASK]` + `<sop>`, `<|user|>` and `<|observation|>` must NOT become EOG stops.
    let non_glm_path = dir.path().join("non_glm_user_tok.gguf");
    write_controls_gpt2_gguf(
        &non_glm_path,
        "qwen3",
        "qwen2",
        &["<|endoftext|>", "<|user|>", "<|observation|>"],
        None,
        256,
        None,
    );
    let non_glm_tok =
        ModelTokenizer::from_gguf(&GgufLoader::open(&non_glm_path).unwrap(), None).unwrap();
    assert_eq!(non_glm_tok.generation().eos_token_ids, vec![256]);
}

#[test]
fn gguf_minicpm5_pre_tokenizer_and_multi_eos_stops() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("minicpm5_tok.gguf");
    write_controls_gpt2_gguf(
        &path,
        "minicpm5_moe",
        "minicpm5",
        &[
            "<s>",
            "</s>",
            "<|im_start|>",
            "<|im_end|>",
            "<function",
            "</function>",
            "<param",
            "</param>",
        ],
        Some(256),
        257,
        Some("{{ bos_token }}{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}<|im_start|>assistant\n"),
    );
    let tok = ModelTokenizer::from_gguf(&GgufLoader::open(&path).unwrap(), None).unwrap();
    assert_eq!(tok.chat_protocol(), Some(ChatProtocol::Jinja));
    assert_eq!(tok.generation().primary(), 257);
    assert_eq!(tok.generation().eos_token_ids, vec![257, 259]);
    let ids = tok.bpe().encode_ordinary("Hi 12345").unwrap();
    assert_eq!(tok.bpe().decode(&ids, false).unwrap(), "Hi 12345");
    // Control XML tool tags (`<function`, `<param`, `</param>`, `</function>`) must survive
    // chat detokenization so `ChatStreamParser` extracts structured tool calls.
    let call_xml = "<function name=\"get_vault_passcode\"><param name=\"vault_id\">ARC-770-VAULT</param></function>";
    let call_ids = tok.encode_text(call_xml).unwrap();
    let mut detok = tok.detokenizer(true);
    let mut parser = ChatStreamParser::new(ChatProtocol::Jinja, false, true).with_id_prefix("cpm");
    let decoded = detok.push(&call_ids).unwrap() + &detok.flush().unwrap();
    assert_eq!(decoded, call_xml);
    let out = parser.push(&decoded);
    assert_eq!(out.tool_calls.len(), 1);
    assert_eq!(out.tool_calls[0].name, "get_vault_passcode");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&out.tool_calls[0].arguments).unwrap(),
        json!({"vault_id": "ARC-770-VAULT"})
    );
}

fn write_synth_llama_spm_gguf(path: &Path) {
    let mut tokens = vec!["<unk>".to_owned(), "<s>".to_owned(), "</s>".to_owned()];
    let mut scores = vec![0.0f32, 0.0, 0.0];
    let mut types = vec![2i32, 3, 3]; // UNKNOWN, CONTROL, CONTROL

    for b in 0..=255u8 {
        tokens.push(format!("<0x{b:02X}>"));
        scores.push(0.0);
        types.push(6); // BYTE
    }

    let spm_pieces: &[(&str, f32)] = &[
        ("\u{2581}", -1.0),
        ("R", -2.0),
        ("u", -2.0),
        ("s", -2.0),
        ("t", -2.0),
        ("o", -2.0),
        ("w", -2.0),
        ("r", -2.0),
        ("l", -2.0),
        ("d", -2.0),
        ("!", -2.0),
        ("\u{2581}R", -3.0),
        ("st", -3.2),
        ("ust", -3.4),
        ("\u{2581}Ru", -4.0),
        ("\u{2581}Rust", -1.5),
        ("\u{2581}w", -3.0),
        ("or", -3.1),
        ("ld", -3.1),
        ("\u{2581}wo", -5.0),
        ("rld", -4.5),
        ("\u{2581}wor", -2.5),
        ("\u{2581}world", -1.2),
    ];
    for &(piece, sc) in spm_pieces {
        tokens.push(piece.to_owned());
        scores.push(sc);
        types.push(1); // NORMAL
    }
    tokens.push("<unused0>".into());
    scores.push(0.0);
    types.push(5); // UNUSED

    GgufBuilder::v3()
        .kv_str("general.architecture", "llama")
        .kv_str("tokenizer.ggml.model", "llama")
        .kv(
            "tokenizer.ggml.tokens",
            GgufValue::Array(GgufArray::String(tokens)),
        )
        .kv(
            "tokenizer.ggml.scores",
            GgufValue::Array(GgufArray::F32(scores)),
        )
        .kv(
            "tokenizer.ggml.token_type",
            GgufValue::Array(GgufArray::I32(types)),
        )
        .kv_u32("tokenizer.ggml.unknown_token_id", 0)
        .kv_u32("tokenizer.ggml.bos_token_id", 1)
        .kv_u32("tokenizer.ggml.eos_token_id", 2)
        .kv_bool("tokenizer.ggml.add_space_prefix", true)
        .write_to(path);
}

#[test]
fn llama_sentencepiece_prefix_trie_merges_byte_fallback_and_vocab_pieces() {
    let dir = tempfile::tempdir().unwrap();
    let spm_path = dir.path().join("llama_spm.gguf");
    write_synth_llama_spm_gguf(&spm_path);

    let gguf = GgufLoader::open(&spm_path).unwrap();
    let tok = ModelTokenizer::from_gguf(&gguf, None).unwrap();

    let rust_id = tok.bpe().token_to_id("\u{2581}Rust").unwrap();
    let world_id = tok.bpe().token_to_id("\u{2581}world").unwrap();
    let ids = tok.encode_text("Rust world! 🚀").unwrap();
    assert_eq!(ids[0], rust_id);
    assert_eq!(ids[1], world_id);
    assert_eq!(tok.bpe().decode(&ids, true).unwrap(), "Rust world! 🚀");

    let pieces = tok.bpe().vocab_pieces();
    let byte_nl_id = tok.bpe().token_to_id("<0x0A>").unwrap() as usize;
    let byte_f0_id = tok.bpe().token_to_id("<0xF0>").unwrap() as usize;
    assert_eq!(pieces[rust_id as usize], b" Rust");
    assert_eq!(pieces[byte_nl_id], &[0x0A]);
    assert_eq!(pieces[byte_f0_id], &[0xF0]);
    assert_eq!(pieces[0], Vec::<u8>::new());
    assert_eq!(pieces[1], Vec::<u8>::new());
    assert_eq!(pieces[2], Vec::<u8>::new());
    assert_eq!(pieces.last().unwrap().as_slice(), &[] as &[u8]);
}

#[test]
fn select_gguf_repo_files_handles_quants_ud_prefixes_nested_splits_and_mmproj() {
    let entry = |name: &str| RepoFileEntry {
        rfilename: name.to_owned(),
        size: Some(1024),
    };
    let repo_files = vec![
        entry("README.md"),
        entry("mmproj-model-f16.gguf"),
        entry("Qwen3-8B-Q4_K_M.gguf"),
        entry("Qwen3-8B-Q4_K_S.gguf"),
        entry("Qwen3-8B-UD-Q4_K_M.gguf"),
        entry("Qwen3-8B-UD-Q4_K_XL.gguf"),
        entry("Q8_0/Qwen3-8B-Q8_0-00001-of-00002.gguf"),
        entry("Q8_0/Qwen3-8B-Q8_0-00002-of-00002.gguf"),
    ];

    // 1. `:Q4_K_M` picks `Qwen3-8B-Q4_K_M.gguf` without colliding with `UD-Q4_K_M`!
    let q4km = select_gguf_repo_files(&repo_files, Some(":Q4_K_M")).unwrap();
    assert_eq!(q4km.len(), 1);
    assert_eq!(q4km[0].rfilename, "Qwen3-8B-Q4_K_M.gguf");

    // 2. `:UD-Q4_K_M` and `:UD-Q4_K_XL` select exact Unsloth Dynamic variants.
    let ud_m = select_gguf_repo_files(&repo_files, Some(":UD-Q4_K_M")).unwrap();
    assert_eq!(ud_m[0].rfilename, "Qwen3-8B-UD-Q4_K_M.gguf");
    let ud_xl = select_gguf_repo_files(&repo_files, Some("UD-Q4_K_XL")).unwrap();
    assert_eq!(ud_xl[0].rfilename, "Qwen3-8B-UD-Q4_K_XL.gguf");

    // 3. Nested split-shard folder `:Q8_0` returns BOTH shards in order.
    let q8 = select_gguf_repo_files(&repo_files, Some("q8_0")).unwrap();
    assert_eq!(
        q8.iter().map(|f| f.rfilename.as_str()).collect::<Vec<_>>(),
        vec![
            "Q8_0/Qwen3-8B-Q8_0-00001-of-00002.gguf",
            "Q8_0/Qwen3-8B-Q8_0-00002-of-00002.gguf",
        ]
    );

    // 4. `None` selector on multi-quant repo fails listing available LLM quants (and excluding `mmproj`!).
    let multi_err = select_gguf_repo_files(&repo_files, None)
        .unwrap_err()
        .to_string();
    assert!(multi_err.contains("Qwen3-8B-Q4_K_M.gguf"), "{multi_err}");
    assert!(!multi_err.contains("mmproj"), "{multi_err}");

    // 5. Single-quant repo with companion `mmproj*.gguf` auto-selects the single LLM quant when `selector == None`.
    let single_with_mmproj = vec![
        entry("mmproj-F16.gguf"),
        entry("Model-Q4_K_M-00001-of-00002.gguf"),
        entry("Model-Q4_K_M-00002-of-00002.gguf"),
    ];
    let auto = select_gguf_repo_files(&single_with_mmproj, None).unwrap();
    assert_eq!(auto.len(), 2);

    // 6. Explicit `mmproj` selector allows downloading `mmproj-model-f16.gguf`.
    let mm = select_gguf_repo_files(&repo_files, Some("mmproj-model-f16.gguf")).unwrap();
    assert_eq!(mm.len(), 1);
    assert_eq!(mm[0].rfilename, "mmproj-model-f16.gguf");
}

#[test]
fn gguf_qwen4_pre_tokenizer_enables_ignore_merges_and_stop_tokens() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("qwen4_tok.gguf");
    let tokens: Vec<String> = [
        "h",
        "e",
        "l",
        "o",
        "he",
        "llo",
        "hello",
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    let types = vec![1i32, 1, 1, 1, 1, 1, 1, 3, 3, 3];
    let merges = vec!["h e".to_owned(), "l o".to_owned()];
    GgufBuilder::v3()
        .kv_str("general.architecture", "qwen4exp")
        .kv_str("tokenizer.ggml.model", "gpt2")
        .kv_str("tokenizer.ggml.pre", "qwen4")
        .kv("tokenizer.ggml.tokens", GgufValue::Array(GgufArray::String(tokens)))
        .kv("tokenizer.ggml.token_type", GgufValue::Array(GgufArray::I32(types)))
        .kv("tokenizer.ggml.merges", GgufValue::Array(GgufArray::String(merges)))
        .kv_u32("tokenizer.ggml.eos_token_id", 9)
        .kv_str(
            "tokenizer.chat_template",
            "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}<|im_start|>assistant\n",
        )
        .write_to(&path);
    let gguf = GgufLoader::open(&path).unwrap();
    let tok = ModelTokenizer::from_gguf(&gguf, None).unwrap();
    assert_eq!(tok.chat_protocol(), Some(ChatProtocol::Jinja));
    assert_eq!(tok.generation().primary(), 9);
    assert!(tok.generation().eos_token_ids.contains(&7));
    assert!(tok.generation().eos_token_ids.contains(&9));
    // With `ignore_merges = true` (upstream `qwen4` rule), `"hello"` matches token 6 directly!
    assert_eq!(tok.bpe().encode("hello").unwrap(), vec![6]);
}

fn assert_real_qwen3_0_6b_gguf(p: &Path, exp_l0_qkv_dt: TensorDType) -> CheckpointSource {
    assert!(p.is_file(), "missing {}", p.display());
    let manifest = inspect_model_path(p).unwrap();
    assert_eq!(manifest.config.num_hidden_layers, 28);
    assert_eq!(manifest.config.hidden_size, 1024);
    assert_eq!(manifest.config.head_dim, 128);
    assert_eq!(manifest.config.vocab_size, 151_936);
    assert_eq!(manifest.config.active_lm_head_vocab, 151_936);
    assert!(manifest.config.tie_word_embeddings);
    assert!(manifest.config.mixer.has_qk_norm);

    let src = CheckpointSource::open(p).unwrap();
    assert_eq!(
        src.probe_qkv_dtype(
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.self_attn.k_proj",
            "model.layers.0.self_attn.v_proj",
            TensorDType::W4A16G32Asym,
        )
        .unwrap(),
        exp_l0_qkv_dt
    );

    let gguf = src.as_gguf().unwrap();
    let tok = ModelTokenizer::from_gguf(gguf, None).unwrap();
    assert_eq!(tok.bpe().vocab_size(), 151_936);
    assert_eq!(tok.chat_protocol(), Some(ChatProtocol::Jinja));
    assert_eq!(tok.generation().primary(), 151_645);
    assert!(tok.generation().eos_token_ids.contains(&151_643));

    let mut body = json!({ "messages": [{ "role": "user", "content": "2 + 2 = ?" }] });
    let req = tok.prepare_chat(&mut body, &mut Vec::new(), false).unwrap();
    let prompt = tok.encode_chat(&req, false, None).unwrap();
    let rendered = tok.bpe().decode(&prompt.token_ids, false).unwrap();
    assert!(
        rendered.contains("<|im_start|>user\n2 + 2 = ?<|im_end|>"),
        "{rendered}"
    );
    assert!(rendered.contains("<think>\n\n</think>"), "{rendered}");
    src
}

#[test]
#[ignore = "requires XEDEEK_TEST_REAL_GGUF_DIR"]
fn optional_real_qwen3_0_6b_gguf_smoke_when_env_set() {
    let dir_str = std::env::var("XEDEEK_TEST_REAL_GGUF_DIR")
        .expect("XEDEEK_TEST_REAL_GGUF_DIR must be set when running --ignored");
    let base = Path::new(&dir_str);

    let s_q4km =
        assert_real_qwen3_0_6b_gguf(&base.join("Qwen3-0.6B-Q4_K_M.gguf"), TensorDType::Q8_0);
    assert_eq!(
        s_q4km
            .load_linear(
                "model.layers.10.self_attn.o_proj",
                TensorDType::W4A16G32Asym,
                (128, 128)
            )
            .unwrap()
            .dtype(),
        TensorDType::W4A16G32Asym
    );

    let _s_q8 = assert_real_qwen3_0_6b_gguf(&base.join("Qwen3-0.6B-Q8_0.gguf"), TensorDType::Q8_0);

    let s_ud =
        assert_real_qwen3_0_6b_gguf(&base.join("Qwen3-0.6B-UD-Q4_K_XL.gguf"), TensorDType::Q8_0);
    assert_eq!(
        s_ud.load_linear(
            "model.layers.10.self_attn.o_proj",
            TensorDType::W4A16G32Asym,
            (128, 128)
        )
        .unwrap()
        .dtype(),
        TensorDType::W4A16G32Asym
    );
    assert_eq!(
        s_ud.load_fused_gate_up(
            "model.layers.4.mlp.gate_proj",
            "model.layers.4.mlp.up_proj",
            TensorDType::W4A16G32Asym,
            (128, 128),
        )
        .unwrap()
        .dtype(),
        TensorDType::W4A16G32Asym
    );
}

#[test]
fn gguf_add_eos_token_synthesizes_post_processor_for_embedding_encoding() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("qwen3_embed.gguf");
    let b = build_gpt2_gguf(Some("qwen2"), "qwen3")
        .kv_bool("tokenizer.ggml.add_bos_token", false)
        .kv_bool("tokenizer.ggml.add_eos_token", true);
    b.write_to(&path);

    let gguf = GgufLoader::open(&path).unwrap();
    let tok = ModelTokenizer::from_gguf(&gguf, None).unwrap();
    let eos_id = tok.token_to_id("<|end_of_text|>").unwrap();

    let plain = tok.encode_text("hello").unwrap();
    let with_special = tok.encode_with_special_tokens("hello").unwrap();
    assert_ne!(plain.len(), 0);
    assert_ne!(plain.last(), Some(&eos_id));
    assert_eq!(with_special.len(), plain.len() + 1);
    assert_eq!(&with_special[..plain.len()], plain.as_slice());
    assert_eq!(with_special.last(), Some(&eos_id));
}

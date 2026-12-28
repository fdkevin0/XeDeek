//! Tier 1 unit tests for Mistral 5 (`NemoChonk`) `params.json` parsing, `consolidated`
//! safetensors loading, native `MXFP4_G32` expert packing, `tekken.json` tokenization,
//! and `ChatProtocol::Mistral5` prompt/stream handling.

#[cfg(feature = "tokenizer")]
mod common;
use std::collections::BTreeMap;
use std::fs;

use serde_json::json;
use tempfile::tempdir;
use xedeek_core::quant::mxfp4::dequantize_unpack_mxfp4_g32;
use xedeek_core::{ModelFamily, NemoChonkFfnKind, NemoChonkMixerKind, TensorDType};
use xedeek_hf::config_parse::parse_nemochonk_hybrid_pattern;
use xedeek_hf::{
    detect_model_family, inspect_hf_dir, load_nemochonk_mxfp4_experts_layer,
    resolve_tokenizer_path, write_safetensors, SafetensorsLoader, SafetensorsOutputTensor,
};

#[test]
fn parse_nemochonk_nano_hybrid_pattern_matches_exact_40_block_schedule() {
    let pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    let (num_blocks, num_sublayers, blocks) =
        parse_nemochonk_hybrid_pattern(pattern, true).expect("parse pattern");
    assert_eq!(num_sublayers, 72);
    assert_eq!(num_blocks, 40);

    let active = &blocks[..num_blocks as usize];
    assert_eq!(
        active
            .iter()
            .filter(|b| b.mixer == NemoChonkMixerKind::Dsa)
            .count(),
        8
    );
    assert_eq!(
        active
            .iter()
            .filter(|b| b.mixer == NemoChonkMixerKind::Gdp)
            .count(),
        32
    );
    assert_eq!(
        active
            .iter()
            .filter(|b| b.ffn == NemoChonkFfnKind::Moe)
            .count(),
        28
    );

    assert_eq!(blocks[0].mixer, NemoChonkMixerKind::Gdp);
    assert_eq!(blocks[0].ffn, NemoChonkFfnKind::Dense);
    assert_eq!((blocks[0].mixer_sublayer, blocks[0].ffn_sublayer), (0, 1));

    assert_eq!(blocks[2].mixer, NemoChonkMixerKind::Gdp);
    assert_eq!(blocks[2].ffn, NemoChonkFfnKind::None);
    assert_eq!(blocks[2].mixer_sublayer, 4);

    assert_eq!(blocks[3].mixer, NemoChonkMixerKind::Dsa);
    assert_eq!(blocks[3].ffn, NemoChonkFfnKind::Moe);
    assert_eq!((blocks[3].mixer_sublayer, blocks[3].ffn_sublayer), (5, 5));

    assert_eq!(blocks[39].mixer, NemoChonkMixerKind::Gdp);
    assert_eq!(blocks[39].ffn, NemoChonkFfnKind::Dense);
    assert_eq!(
        (blocks[39].mixer_sublayer, blocks[39].ffn_sublayer),
        (70, 71)
    );
}

#[expect(
    clippy::too_many_lines,
    reason = "existing long integration test function"
)]
fn write_synth_nemochonk_dir() -> tempfile::TempDir {
    let dir = tempdir().expect("tempdir");
    let params = json!({
        "dim": 256,
        "n_layers": 4,
        "head_dim": 256,
        "hidden_dim": 512,
        "n_heads": 2,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": 512,
        "tied_embeddings": false,
        "max_position_embeddings": 1048576,
        "hybrid_layer_pattern": "M-*E",
        "squared_relu_tanh_clamp_scale": 16.0,
        "gdp": {
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "num_householder": 3
        },
        "dsa": {
            "topk": 2048,
            "n_heads": 4,
            "head_dim": 128,
            "norm_eps": 1e-6
        },
        "moe": {
            "num_experts": 2,
            "num_experts_per_tok": 2,
            "routed_scale": 3.16,
            "expert_hidden_dim": 128,
            "num_shared_experts": 1,
            "expert_latent_dim": 64,
            "shortcut_moe_pos1": true,
            "router_bias_space": "score"
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "retention": { "max_forget": 0.1 }
            }
        },
        "mtp": { "n_layers": 1, "depth": 3 }
    });
    assert_eq!(
        detect_model_family(&params).unwrap(),
        ModelFamily::NemoChonk
    );
    fs::write(
        dir.path().join("params.json"),
        serde_json::to_vec_pretty(&params).unwrap(),
    )
    .unwrap();
    fs::write(dir.path().join("tekken.json"), b"{}").unwrap();

    let mut e0_w1 = vec![0u8; 128 * 32];
    e0_w1[0] = 0xB3;
    let e0_w1_s = vec![128u8; 128 * 2];
    let e0_w2 = vec![0x42u8; 64 * 64];
    let e0_w2_s = vec![127u8; 64 * 4];
    let e1_w1 = vec![0u8; 128 * 32];
    let e1_w1_s = vec![127u8; 128 * 2];
    let e1_w2 = vec![0u8; 64 * 64];
    let e1_w2_s = vec![127u8; 64 * 4];
    let mtp_gate = vec![0u8; 2 * 256 * 2];

    let shard_name = "consolidated-00001-of-00001.safetensors";
    let entries: [(&str, &str, Vec<usize>, &[u8]); 9] = [
        ("layers.2.experts.0.w1.weight", "U8", vec![128, 32], &e0_w1),
        (
            "layers.2.experts.0.w1.weight_scale",
            "U8",
            vec![128, 2],
            &e0_w1_s,
        ),
        ("layers.2.experts.0.w2.weight", "U8", vec![64, 64], &e0_w2),
        (
            "layers.2.experts.0.w2.weight_scale",
            "U8",
            vec![64, 4],
            &e0_w2_s,
        ),
        ("layers.2.experts.1.w1.weight", "U8", vec![128, 32], &e1_w1),
        (
            "layers.2.experts.1.w1.weight_scale",
            "U8",
            vec![128, 2],
            &e1_w1_s,
        ),
        ("layers.2.experts.1.w2.weight", "U8", vec![64, 64], &e1_w2),
        (
            "layers.2.experts.1.w2.weight_scale",
            "U8",
            vec![64, 4],
            &e1_w2_s,
        ),
        ("mtp_layers.0.gate.weight", "BF16", vec![2, 256], &mtp_gate),
    ];
    let tensors: BTreeMap<String, SafetensorsOutputTensor<'_>> = entries
        .iter()
        .map(|(name, dtype, shape, data)| {
            (
                (*name).to_owned(),
                SafetensorsOutputTensor {
                    dtype,
                    shape: shape.clone(),
                    data,
                },
            )
        })
        .collect();
    let wmap: serde_json::Map<String, serde_json::Value> = entries
        .iter()
        .map(|(name, _, _, _)| ((*name).to_owned(), json!(shard_name)))
        .collect();
    write_safetensors(dir.path().join(shard_name), &tensors, None).unwrap();
    fs::write(
        dir.path().join("consolidated.safetensors.index.json"),
        serde_json::to_vec(&json!({ "weight_map": wmap })).unwrap(),
    )
    .unwrap();
    dir
}

#[test]
fn inspect_synthetic_nemochonk_dir_detects_mxfp4_mtp_and_tekken() {
    let dir = write_synth_nemochonk_dir();
    let manifest = inspect_hf_dir(dir.path()).expect("inspect nemochonk dir");
    assert_eq!(manifest.family, ModelFamily::NemoChonk);
    assert_eq!(manifest.lm_head_dtype, TensorDType::Q8_0);
    assert_eq!(manifest.gu_dtype, TensorDType::Mxfp4G32);
    assert_eq!(manifest.dn_dtype, TensorDType::Mxfp4G32);
    assert!(manifest.has_embedded_mtp);
    assert_eq!(
        resolve_tokenizer_path(dir.path(), None),
        Some(dir.path().join("tekken.json"))
    );
}

#[test]
fn load_nemochonk_mxfp4_experts_roundtrips_packed_weights() {
    let dir = write_synth_nemochonk_dir();
    let loader = SafetensorsLoader::open(dir.path()).expect("open consolidated");
    let packed = load_nemochonk_mxfp4_experts_layer(&loader, "layers.2", 2, 128, 64)
        .expect("pack mxfp4 experts");
    let w1_e0_u32 = 128 * 64 / 8;
    let w1_e0_sc = 128 * 64 / 32;
    let w1_e0 = dequantize_unpack_mxfp4_g32(
        &packed.w1_qw[..w1_e0_u32],
        &packed.w1_sc[..w1_e0_sc],
        128,
        64,
    )
    .unwrap();
    assert_eq!(w1_e0[0], 3.0);
    assert_eq!(w1_e0[1], -3.0);
    assert_eq!(w1_e0[2], 0.0);
}

#[cfg(feature = "tokenizer")]
#[test]
fn tekken_json_loads_and_matches_mistral5_template_and_stream_parser() {
    use base64::{engine::general_purpose::STANDARD, Engine as _};
    use xedeek_hf::tokenizer::{ChatProtocol, ChatStreamParser, ModelTokenizer};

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

#[cfg(feature = "tokenizer")]
#[test]
#[ignore = "requires local NemoChonk checkpoint via XEDEEK_NEMOCHONK_DIR"]
fn live_nemochonk_tekken_and_manifest_parity() {
    use std::path::PathBuf;
    use xedeek_hf::tokenizer::{ChatProtocol, ModelTokenizer};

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
    // mistral-common 2.0.0rc1, Tekken v15. User text must not inject an instruction delimiter.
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

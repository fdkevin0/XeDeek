//! Tier 1 unit tests for Mistral 5 (`NemoChonk`) `params.json` parsing, `consolidated`
//! safetensors loading, native `MXFP4_G32` expert packing, `tekken.json` tokenization,
//! and `ChatProtocol::Mistral5` prompt/stream handling.

use std::collections::BTreeMap;
use std::fs;

use serde_json::json;
use tempfile::tempdir;
use xedeek_core::quant::mxfp4::dequantize_unpack_mxfp4_g32;
use xedeek_core::{ModelFamily, NemoChonkFfnKind, NemoChonkMixerKind, TensorDType};
use xedeek_model_io::config_parse::parse_nemochonk_hybrid_pattern;
use xedeek_model_io::{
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

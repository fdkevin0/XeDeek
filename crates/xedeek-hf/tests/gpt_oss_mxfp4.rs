//! Direct HuggingFace Safetensors manifest inspection and MXFP4_G32 weight loader tests
//! for `openai/gpt-oss-20b` (`ModelFamily::GptOssMoe`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use tempfile::TempDir;
use xedeek_core::quant::mxfp4::dequantize_unpack_mxfp4_g32;
use xedeek_core::{ModelFamily, TensorDType};
use xedeek_hf::{
    inspect_hf_dir, load_fused_qkv_bias_f16, load_fused_qkv_q8_padded_k, load_linear_q8_padded_k,
    load_mxfp4_experts_layer, write_safetensors, SafetensorsLoader, SafetensorsOutputTensor,
};

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn bf16_det(rows: usize, cols: usize, scale: f32) -> Vec<u8> {
    let vals: Vec<f32> = (0..rows * cols)
        .map(|i| (((i.wrapping_mul(2_654_435_761) >> 20) & 0xFF) as f32 / 128.0 - 1.0) * scale)
        .collect();
    f32_to_bf16_bytes(&vals)
}

fn write_st(path: &Path, entries: &[(&str, &'static str, Vec<usize>, Vec<u8>)]) {
    let map: BTreeMap<_, _> = entries
        .iter()
        .map(|(name, dtype, shape, data)| {
            (
                (*name).to_owned(),
                SafetensorsOutputTensor {
                    dtype,
                    shape: shape.clone(),
                    data: data.as_slice(),
                },
            )
        })
        .collect();
    write_safetensors(path, &map, None).expect("write_safetensors");
}

#[test]
fn inspect_gpt_oss_manifest_and_mxfp4_loader_roundtrip() {
    let dir = TempDir::new().expect("tempdir");
    let cfg_json = r#"{
        "model_type": "gpt_oss", "num_hidden_layers": 2, "hidden_size": 192,
        "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 64, "vocab_size": 256, "max_position_embeddings": 131072,
        "rms_norm_eps": 1e-5, "rope_theta": 150000.0, "num_local_experts": 2,
        "experts_per_token": 2, "sliding_window": 128, "attention_bias": true,
        "swiglu_limit": 7.0, "layer_types": ["sliding_attention", "full_attention"],
        "quantization_config": {"quant_method": "mxfp4"},
        "rope_scaling": {
            "rope_type": "yarn", "factor": 32.0, "original_max_position_embeddings": 4096,
            "beta_fast": 32.0, "beta_slow": 1.0, "truncate": false
        }
    }"#;
    fs::write(dir.path().join("config.json"), cfg_json).expect("write gpt_oss cfg");

    // 2 experts, H=192 (6 groups of 32), I=128 (4 groups of 32):
    // Expert 0 gate row 0 = +1.0 (0x22, UE8M0 127); up row 0 = -2.0 (0xCC, UE8M0 127); down row 0 = 1.5 * 2^1 = 3.0.
    let mut gu_blocks = vec![0x00u8; 2 * 256 * 6 * 16];
    gu_blocks[0..6 * 16].fill(0x22);
    gu_blocks[6 * 16..12 * 16].fill(0xCC);
    let mut dn_blocks = vec![0x00u8; 2 * 192 * 4 * 16];
    dn_blocks[0..4 * 16].fill(0x33);

    write_st(
        &dir.path().join("model.safetensors"),
        &[
            (
                "model.layers.0.mlp.experts.gate_up_proj_blocks",
                "U8",
                vec![2, 256, 6, 16],
                gu_blocks,
            ),
            (
                "model.layers.0.mlp.experts.gate_up_proj_scales",
                "U8",
                vec![2, 256, 6],
                vec![127u8; 2 * 256 * 6],
            ),
            (
                "model.layers.0.mlp.experts.gate_up_proj_bias",
                "BF16",
                vec![2, 256],
                f32_to_bf16_bytes(&vec![0.5; 2 * 256]),
            ),
            (
                "model.layers.0.mlp.experts.down_proj_blocks",
                "U8",
                vec![2, 192, 4, 16],
                dn_blocks,
            ),
            (
                "model.layers.0.mlp.experts.down_proj_scales",
                "U8",
                vec![2, 192, 4],
                vec![128u8; 2 * 192 * 4],
            ),
            (
                "model.layers.0.mlp.experts.down_proj_bias",
                "BF16",
                vec![2, 192],
                f32_to_bf16_bytes(&vec![-0.25; 2 * 192]),
            ),
            (
                "model.layers.0.self_attn.q_proj.weight",
                "BF16",
                vec![256, 192],
                bf16_det(256, 192, 0.5),
            ),
            (
                "model.layers.0.self_attn.k_proj.weight",
                "BF16",
                vec![128, 192],
                bf16_det(128, 192, 0.5),
            ),
            (
                "model.layers.0.self_attn.v_proj.weight",
                "BF16",
                vec![128, 192],
                bf16_det(128, 192, 0.5),
            ),
            (
                "model.layers.0.self_attn.q_proj.bias",
                "BF16",
                vec![256],
                f32_to_bf16_bytes(&vec![0.25; 256]),
            ),
            (
                "model.layers.0.self_attn.k_proj.bias",
                "BF16",
                vec![128],
                f32_to_bf16_bytes(&vec![0.5; 128]),
            ),
            (
                "model.layers.0.self_attn.v_proj.bias",
                "BF16",
                vec![128],
                f32_to_bf16_bytes(&vec![-0.5; 128]),
            ),
            (
                "lm_head.weight",
                "BF16",
                vec![256, 192],
                bf16_det(256, 192, 0.5),
            ),
        ],
    );

    let m = inspect_hf_dir(dir.path()).expect("inspect gpt_oss");
    assert_eq!(
        (
            m.family,
            m.gu_dtype,
            m.dn_dtype,
            m.lm_head_dtype,
            m.config.global_attn_stride
        ),
        (
            ModelFamily::GptOssMoe,
            TensorDType::Mxfp4G32,
            TensorDType::Mxfp4G32,
            TensorDType::Q8_0,
            2
        )
    );
    assert!(m.config.is_swa_layer(0) && !m.config.is_swa_layer(1) && m.config.has_attention_bias);
    assert_eq!(
        (m.config.swiglu_limit, m.config.rope_yarn.unwrap().factor),
        (7.0, 32.0)
    );

    let loader = SafetensorsLoader::open(dir.path()).expect("open loader");
    let exp =
        load_mxfp4_experts_layer(&loader, "model.layers.", 0, 2, 128, 192).expect("load mxfp4");
    let gu_e0 = dequantize_unpack_mxfp4_g32(
        &exp.gu_qw[..exp.gu_qw.len() / 2],
        &exp.gu_sc[..exp.gu_sc.len() / 2],
        256,
        192,
    )
    .expect("dequant gu_e0");
    assert_eq!((gu_e0[0], gu_e0[16 * 192]), (1.0, -2.0));
    let dn_e0 = dequantize_unpack_mxfp4_g32(
        &exp.dn_qw[..exp.dn_qw.len() / 2],
        &exp.dn_sc[..exp.dn_sc.len() / 2],
        192,
        128,
    )
    .expect("dequant dn_e0");
    assert_eq!(dn_e0[0], 3.0);

    let qkv = load_fused_qkv_q8_padded_k(
        &loader,
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
        256,
    )
    .expect("load_fused_qkv_q8_padded_k");
    assert_eq!(
        (qkv.rows(), qkv.cols(), qkv.dtype()),
        (512, 256, TensorDType::Q8_0)
    );

    let qkv_bias = load_fused_qkv_bias_f16(
        &loader,
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
    )
    .expect("load_fused_qkv_bias_f16")
    .expect("bias present");
    assert_eq!(qkv_bias.len(), 512 * 2);

    let lm = load_linear_q8_padded_k(&loader, "lm_head", 256).expect("load_linear_q8_padded_k");
    assert_eq!((lm.rows(), lm.cols()), (256, 256));
}

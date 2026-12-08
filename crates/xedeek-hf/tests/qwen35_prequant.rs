//! Offline unit test verifying pre-quantized AutoRound `W4A16_G128` `in_proj_{a,b}` dequantization
//! via `load_tensor_f16_bytes` and `qwen3_5_moe` manifest inspection.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use tempfile::TempDir;
use xedeek_core::{AttnGateType, ModelFamily};
use xedeek_hf::{
    dir_has_embedded_mtp, inspect_hf_dir, load_tensor_f16_bytes, write_safetensors,
    SafetensorsLoader, SafetensorsOutputTensor,
};

type StEntry = (String, &'static str, Vec<usize>, Vec<u8>);

fn write_st(path: &Path, entries: &[StEntry]) {
    let map: BTreeMap<_, _> = entries
        .iter()
        .map(|(name, dtype, shape, data)| {
            (
                name.clone(),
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

fn autoround_sym_w4_entries(
    prefix: &str,
    out_rows: usize,
    in_cols: usize,
    nibble: u32,
    scale_f32: f32,
) -> Vec<StEntry> {
    let (packed_k, num_groups) = (in_cols / 8, in_cols / 128);
    let qw = (nibble * 0x1111_1111u32)
        .to_le_bytes()
        .repeat(packed_k * out_rows);
    let sc = half::f16::from_f32(scale_f32)
        .to_bits()
        .to_le_bytes()
        .repeat(num_groups * out_rows);
    let qz = 0x7777_7777u32
        .to_le_bytes()
        .repeat(num_groups * (out_rows / 8));
    vec![
        (
            format!("{prefix}.qweight"),
            "I32",
            vec![packed_k, out_rows],
            qw,
        ),
        (
            format!("{prefix}.scales"),
            "F16",
            vec![num_groups, out_rows],
            sc,
        ),
        (
            format!("{prefix}.qzeros"),
            "I32",
            vec![num_groups, out_rows / 8],
            qz,
        ),
    ]
}

#[test]
fn load_tensor_f16_bytes_dequantizes_prequant_autoround_in_proj_ab_and_skips_non_hc_mtp() {
    let dir = TempDir::new().expect("tempdir");
    let cfg = r#"{
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "quantization_config": {"bits": 4, "group_size": 128, "packing_format": "auto_round:auto_gptq", "quant_method": "auto-round", "sym": true},
        "text_config": {
            "model_type": "qwen3_5_moe_text", "hidden_size": 256, "num_hidden_layers": 4,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
            "partial_rotary_factor": 0.25, "moe_intermediate_size": 128, "shared_expert_intermediate_size": 128,
            "num_experts": 4, "num_experts_per_tok": 2, "vocab_size": 1024, "rms_norm_eps": 1e-6,
            "full_attention_interval": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "linear_num_key_heads": 2, "linear_key_head_dim": 32,
            "linear_num_value_heads": 4, "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4,
            "mtp_num_hidden_layers": 1
        }
    }"#;
    fs::write(dir.path().join("config.json"), cfg).expect("write qwen3_5_moe config");

    // Pre-quantized AutoRound W4A16 in_proj_a/b (32 x 256):
    // nibble=11 => (11 - 8) * 0.25 = +0.75; nibble=5 => (5 - 8) * 0.5 = -1.5.
    let mut entries = autoround_sym_w4_entries(
        "model.language_model.layers.0.linear_attn.in_proj_a",
        32,
        256,
        11,
        0.25,
    );
    entries.extend(autoround_sym_w4_entries(
        "model.language_model.layers.0.linear_attn.in_proj_b",
        32,
        256,
        5,
        0.5,
    ));
    entries.push((
        "model.language_model.embed_tokens.weight".into(),
        "BF16",
        vec![16, 256],
        vec![0u8; 16 * 256 * 2],
    ));
    entries.push((
        "mtp.fc.weight".into(),
        "BF16",
        vec![256, 512],
        vec![0u8; 256 * 512 * 2],
    ));
    write_st(&dir.path().join("model.safetensors"), &entries);

    let m = inspect_hf_dir(dir.path()).expect("inspect qwen3_5_moe");
    assert_eq!(
        (
            m.family,
            m.layer_prefix.as_str(),
            m.config.qsa_indexer_heads,
            m.config.attn_gate_type,
            m.config.gdn_gate_type,
            m.config.effective_gdn_gate_type()
        ),
        (
            ModelFamily::FlashNextMoe,
            "model.language_model.layers.",
            0,
            AttnGateType::Sigmoid,
            AttnGateType::Swish,
            AttnGateType::Swish
        )
    );
    assert!(m.layer_dhc[0].is_none() && m.final_dhc.is_none() && !dir_has_embedded_mtp(dir.path()));

    let loader = SafetensorsLoader::open(dir.path()).expect("open loader");
    let (sh_a, bytes_a) = load_tensor_f16_bytes(
        &loader,
        "model.language_model.layers.0.linear_attn.in_proj_a.weight",
    )
    .expect("dequantize prequant in_proj_a");
    let expected_a = half::f16::from_f32(0.75).to_bits().to_le_bytes();
    assert_eq!((sh_a, bytes_a.len()), (vec![32, 256], 32 * 256 * 2));
    assert_eq!(
        (&bytes_a[..2], &bytes_a[bytes_a.len() - 2..]),
        (&expected_a[..], &expected_a[..])
    );

    let (sh_b, bytes_b) = load_tensor_f16_bytes(
        &loader,
        "model.language_model.layers.0.linear_attn.in_proj_b.weight",
    )
    .expect("dequantize prequant in_proj_b");
    let expected_b = half::f16::from_f32(-1.5).to_bits().to_le_bytes();
    assert_eq!((sh_b, bytes_b.len()), (vec![32, 256], 32 * 256 * 2));
    assert_eq!(
        (&bytes_b[..2], &bytes_b[bytes_b.len() - 2..]),
        (&expected_b[..], &expected_b[..])
    );
}

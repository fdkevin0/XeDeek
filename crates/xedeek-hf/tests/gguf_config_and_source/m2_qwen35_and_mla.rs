//! Tier-1 synthetic GGUF integration tests for Milestone 2:
//! - `Qwen38Dense` (`general.architecture = "qwen35" | "qwen3next"`): `nextn_predict_layers`
//!   subtraction, per-layer `head_count_kv` arrays with `0` on GDN layers, `has_qk_norm` probed
//!   on `blk.{full_attn_stride - 1}`, `ssm_a < 0 -> ln(-ssm_a)`, `ssm_conv1d` `[4, C] -> [4, C]`
//!   tap-major transpose, unshifted RMSNorms, lossless per-head `load_deinterleaved_q_gate` +
//!   mixed `Q4_K`/`Q6_K` QKV join, `ssm_alpha`/`ssm_beta` in `Q8_0`/`F16`/`F32`, and gate types.
//! - `MlaMoe` (`general.architecture = "deepseek2" | "glm4moelite"`): pre-split `attn_k_b` +
//!   `attn_v_b` & fused `attn_kv_b` -> `PackedLinear::Q8` + `W_uk^T` `Q8_0_G64` verified against
//!   an independent FP64 formula, YaRN `mscale_all_dim == mscale`, `rope_interleave == true`,
//!   sigmoid inference from `exp_probs_b.bias` when `expert_gating_func` is omitted, shared expert
//!   `shared_inter` inference, and clean rejection of legacy `q_lora_rank == 0` / softmax checkpoints.

use crate::gguf_synth::{
    encode_f16_bytes, encode_f32_bytes, encode_q4_k_block, encode_q6_k_block, encode_q8_0_block,
    GgufBuilder,
};
use half::f16;
use xedeek_core::quant::q8::dequantize_unpack_q8_g128;
use xedeek_core::quant::w4a16_g32_asym::dequantize_unpack_w4a16_g32_asym;
use xedeek_core::{AttnGateType, ModelFamily, TensorDType};
use xedeek_hf::{
    concat_packed_linears, inspect_model_path, write_safetensors, CheckpointSource, GgmlType,
    GgufArray, GgufValue, MoeQuantMode, PackedExpertBank, PackedLinear, SafetensorsOutputTensor,
};

fn unpack_q8_packed(p: &PackedLinear) -> Vec<f32> {
    match p {
        PackedLinear::Q8 { rows, cols, qw, sc } => {
            dequantize_unpack_q8_g128(qw, sc, *rows, *cols).unwrap()
        }
        other => panic!("expected PackedLinear::Q8, got {other:?}"),
    }
}

fn unpack_w4_asym_packed(p: &PackedLinear) -> Vec<f32> {
    match p {
        PackedLinear::W4a16G32Asym { rows, cols, qw, sc } => {
            dequantize_unpack_w4a16_g32_asym(qw, sc, *rows, *cols).unwrap()
        }
        other => panic!("expected PackedLinear::W4a16G32Asym, got {other:?}"),
    }
}

fn make_uniform_q4k_matrix(rows: usize, cols: usize, val: f32) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    // `u = 4, sc = 1, m = 0 -> weight = 4 * d = val -> d = val / 4.0` (exact for positive dyadic `val`).
    let blk = encode_q4_k_block(
        f16::from_f32(val * 0.25),
        f16::from_f32(0.0),
        [1u8; 8],
        [0u8; 8],
        &[4u8; 256],
    );
    let blocks_per_row = cols / 256;
    (0..rows * blocks_per_row)
        .flat_map(|_| blk)
        .collect::<Vec<u8>>()
}

fn make_uniform_q6k_matrix(rows: usize, cols: usize, q_int: i8) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    // `d = 0.5, sc = 2 -> weight = 0.5 * 2 * q_int = q_int as f32`.
    let blk = encode_q6_k_block(f16::from_f32(0.5), &[2i8; 16], &[q_int; 256]);
    let blocks_per_row = cols / 256;
    (0..rows * blocks_per_row)
        .flat_map(|_| blk)
        .collect::<Vec<u8>>()
}

fn make_qwen35_interleaved_q_gate_q4k() -> Vec<u8> {
    // `n_heads = 2, head_dim = 256, hidden = 256`:
    // `[Head0_Q(256) = 1.0, Head0_Gate(256) = 2.0, Head1_Q(256) = 3.0, Head1_Gate(256) = 4.0]`.
    let mut out = make_uniform_q4k_matrix(256, 256, 1.0);
    out.extend_from_slice(&make_uniform_q4k_matrix(256, 256, 2.0));
    out.extend_from_slice(&make_uniform_q4k_matrix(256, 256, 3.0));
    out.extend_from_slice(&make_uniform_q4k_matrix(256, 256, 4.0));
    out
}

fn make_tagged_conv1d_c_by_k(qkv_dim: usize, conv_k: usize) -> Vec<f32> {
    (0..qkv_dim)
        .flat_map(|c| (0..conv_k).map(move |k| (k as f32) * 1000.0 + (c as f32)))
        .collect()
}

fn make_tagged_conv1d_k_by_c(qkv_dim: usize, conv_k: usize) -> Vec<f32> {
    (0..conv_k)
        .flat_map(|k| (0..qkv_dim).map(move |c| (k as f32) * 1000.0 + (c as f32)))
        .collect()
}

fn make_q8_0_rows(rows: usize, cols: usize, row_val_fn: impl Fn(usize) -> i8) -> Vec<u8> {
    assert_eq!(cols % 32, 0);
    let blocks = cols / 32;
    let mut out = Vec::with_capacity(rows * blocks * 34);
    for r in 0..rows {
        let q = row_val_fn(r);
        let blk = encode_q8_0_block(f16::from_f32(0.25), &[q; 32]);
        for _ in 0..blocks {
            out.extend_from_slice(&blk);
        }
    }
    out
}

/// Builds a miniature valid `qwen35` GGUF (`raw_block_count = 3, nextn_predict_layers = 1` ->
/// `num_hidden_layers = 2`, `full_attention_interval = 2`: `blk.0` is GDN, `blk.1` is Full-Attn,
/// `blk.2` is trailing MTP `nextn.*` ignored by the target loader).
///
/// Dimensions: `hidden = 256`, `inter = 256`, `n_heads = 2`, `n_kv = 1`, `head_dim = 256`,
/// `partial_rotary_dim = 64`, `gdn_k = 1`, `gdn_v = 2`, `gdn_hd = 128`, `gdn_conv_k = 4`
/// (`gdn_qkv = (2*1 + 2)*128 = 512`, `gdn_v_dim = 256`).
fn base_qwen35_gguf(
    arch: &str,
    ssm_a_vals: [f32; 2],
    conv_tap_major: bool,
    ssm_alpha_f16: bool,
) -> GgufBuilder {
    let conv_dims = if conv_tap_major {
        vec![512, 4]
    } else {
        vec![4, 512]
    };
    let conv_data = if conv_tap_major {
        encode_f32_bytes(&make_tagged_conv1d_k_by_c(512, 4))
    } else {
        encode_f32_bytes(&make_tagged_conv1d_c_by_k(512, 4))
    };
    let (alpha_dt, alpha_bytes) = if ssm_alpha_f16 {
        (GgmlType::F16, encode_f16_bytes(&[-1.5f32; 512]))
    } else {
        (GgmlType::Q8_0, make_q8_0_rows(2, 256, |r| [4i8, -8i8][r]))
    };

    GgufBuilder::v3()
        .kv_str("general.architecture", arch)
        .kv_u32(format!("{arch}.block_count"), 3)
        .kv_u32(format!("{arch}.nextn_predict_layers"), 1)
        .kv_u32(format!("{arch}.embedding_length"), 256)
        .kv_u32(format!("{arch}.feed_forward_length"), 256)
        .kv_u32(format!("{arch}.context_length"), 32_768)
        .kv_u32(format!("{arch}.full_attention_interval"), 2)
        .kv_u32(format!("{arch}.attention.head_count"), 2)
        // Per-layer `head_count_kv` with `0` on GDN `blk.0`, `1` on Full-Attn `blk.1`, `1` on MTP `blk.2`.
        .kv(
            format!("{arch}.attention.head_count_kv"),
            GgufValue::Array(GgufArray::I32(vec![0, 1, 1])),
        )
        .kv_u32(format!("{arch}.attention.key_length"), 256)
        .kv_u32(format!("{arch}.attention.value_length"), 256)
        .kv_f32(format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-6)
        .kv_u32(format!("{arch}.rope.dimension_count"), 64)
        .kv_f32(format!("{arch}.rope.freq_base"), 10_000_000.0)
        .kv_u32(format!("{arch}.ssm.conv_kernel"), 4)
        .kv_u32(format!("{arch}.ssm.group_count"), 1)
        .kv_u32(format!("{arch}.ssm.state_size"), 128)
        .kv_u32(format!("{arch}.ssm.time_step_rank"), 2)
        .kv_u32(format!("{arch}.ssm.inner_size"), 256)
        .zero_tensor("token_embd.weight", vec![256, 70], GgmlType::Q6_K)
        .tensor(
            "output_norm.weight",
            vec![256],
            GgmlType::F32,
            encode_f32_bytes(&[2.25f32; 256]),
        )
        // `blk.0`: GDN layer (no `attn_q_norm`/`attn_k_norm` on `blk.0`!)
        .tensor(
            "blk.0.attn_norm.weight",
            vec![256],
            GgmlType::F32,
            encode_f32_bytes(&[1.125f32; 256]),
        )
        .tensor(
            "blk.0.post_attention_norm.weight",
            vec![256],
            GgmlType::F32,
            encode_f32_bytes(&[0.875f32; 256]),
        )
        .zero_tensor("blk.0.attn_qkv.weight", vec![256, 512], GgmlType::Q5_K)
        .zero_tensor("blk.0.attn_gate.weight", vec![256, 256], GgmlType::Q4_K)
        .tensor(
            "blk.0.ssm_a",
            vec![2],
            GgmlType::F32,
            encode_f32_bytes(&ssm_a_vals),
        )
        .tensor(
            "blk.0.ssm_dt.bias",
            vec![2],
            GgmlType::F32,
            encode_f32_bytes(&[-3.5f32, 4.25f32]),
        )
        .tensor(
            "blk.0.ssm_alpha.weight",
            vec![256, 2],
            alpha_dt,
            alpha_bytes,
        )
        .tensor(
            "blk.0.ssm_beta.weight",
            vec![256, 2],
            GgmlType::F32,
            encode_f32_bytes(&[0.75f32; 512]),
        )
        .tensor(
            "blk.0.ssm_conv1d.weight",
            conv_dims,
            GgmlType::F32,
            conv_data,
        )
        .tensor(
            "blk.0.ssm_norm.weight",
            vec![128],
            GgmlType::F32,
            encode_f32_bytes(&[0.9375f32; 128]),
        )
        .zero_tensor("blk.0.ssm_out.weight", vec![256, 256], GgmlType::Q5_K)
        .zero_tensor("blk.0.ffn_gate.weight", vec![256, 256], GgmlType::Q4_K)
        .zero_tensor("blk.0.ffn_up.weight", vec![256, 256], GgmlType::Q4_K)
        .zero_tensor("blk.0.ffn_down.weight", vec![256, 256], GgmlType::Q6_K)
        // `blk.1`: Full-Attn layer (`has_qk_norm` probed here! Mixed `Q4_K` Q/K + `Q6_K` V)
        .tensor(
            "blk.1.attn_norm.weight",
            vec![256],
            GgmlType::F32,
            encode_f32_bytes(&[1.25f32; 256]),
        )
        .tensor(
            "blk.1.post_attention_norm.weight",
            vec![256],
            GgmlType::F32,
            encode_f32_bytes(&[0.95f32; 256]),
        )
        .tensor(
            "blk.1.attn_q_norm.weight",
            vec![256],
            GgmlType::F32,
            encode_f32_bytes(&[1.35f32; 256]),
        )
        .tensor(
            "blk.1.attn_k_norm.weight",
            vec![256],
            GgmlType::F32,
            encode_f32_bytes(&[1.45f32; 256]),
        )
        .tensor(
            "blk.1.attn_q.weight",
            vec![256, 1024],
            GgmlType::Q4_K,
            make_qwen35_interleaved_q_gate_q4k(),
        )
        .tensor(
            "blk.1.attn_k.weight",
            vec![256, 256],
            GgmlType::Q4_K,
            make_uniform_q4k_matrix(256, 256, 5.0),
        )
        .tensor(
            "blk.1.attn_v.weight",
            vec![256, 256],
            GgmlType::Q6_K,
            make_uniform_q6k_matrix(256, 256, 6),
        )
        .zero_tensor("blk.1.attn_output.weight", vec![512, 256], GgmlType::Q4_K)
        .zero_tensor("blk.1.ffn_gate.weight", vec![256, 256], GgmlType::Q4_K)
        .zero_tensor("blk.1.ffn_up.weight", vec![256, 256], GgmlType::Q4_K)
        .zero_tensor("blk.1.ffn_down.weight", vec![256, 256], GgmlType::Q4_K)
        // `blk.2`: Bartowski-style trailing MTP predictor layer (`nextn_predict_layers = 1`)
        .zero_tensor("blk.2.nextn.eh_proj.weight", vec![512, 256], GgmlType::Q8_0)
        .zero_tensor("blk.2.nextn.enorm.weight", vec![256], GgmlType::F32)
}

#[test]
fn qwen35_gguf_nextn_kv_array_gdn_a_log_conv1d_norms_and_mixed_q_gate_split() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("qwen35_m2.gguf");
    base_qwen35_gguf("qwen35", [-0.25f32, -0.125f32], false, false).write_to(&path);

    let manifest = inspect_model_path(&path).unwrap();
    assert_eq!(manifest.family, ModelFamily::Qwen38Dense);
    assert_eq!(manifest.config.num_hidden_layers, 2);
    assert_eq!(manifest.config.num_attention_heads, 2);
    assert_eq!(manifest.config.num_key_value_heads, 1);
    assert_eq!(manifest.config.head_dim, 256);
    assert_eq!(manifest.config.partial_rotary_dim, 64);
    assert_eq!(manifest.config.full_attn_stride, 2);
    assert_eq!(manifest.config.gdn_num_k_heads, 1);
    assert_eq!(manifest.config.gdn_num_v_heads, 2);
    assert_eq!(manifest.config.gdn_head_dim, 128);
    assert_eq!(manifest.config.gdn_conv_k, 4);
    assert!(manifest.config.has_qk_norm);
    assert!(manifest.config.tie_word_embeddings);
    assert_eq!(manifest.config.vocab_size, 70);
    assert_eq!(manifest.config.active_lm_head_vocab, 70);
    assert_eq!(manifest.lm_head_dtype, TensorDType::Q8_0);
    assert_eq!(manifest.config.attn_gate_type, AttnGateType::Sigmoid);
    assert_eq!(manifest.config.gdn_gate_type, AttnGateType::Swish);

    let src = CheckpointSource::open(&path).unwrap();
    // `+1`-shifted norms in GGUF stay completely unshifted even when `hf_zero_centered == true`.
    assert_eq!(
        src.load_norm_f32("model.layers.0.input_layernorm.weight", true)
            .unwrap()[0],
        1.125
    );
    assert_eq!(
        src.load_norm_f32("model.layers.0.post_attention_layernorm.weight", true)
            .unwrap()[0],
        0.875
    );
    assert_eq!(
        src.load_norm_f32("model.layers.0.linear_attn.norm.weight", false)
            .unwrap()[0],
        0.9375
    );
    assert_eq!(
        src.load_norm_f32("model.layers.1.self_attn.q_norm.weight", true)
            .unwrap()[0],
        1.35
    );
    assert_eq!(
        src.load_norm_f32("model.norm.weight", true).unwrap()[0],
        2.25
    );

    // `ssm_a = [-0.25, -0.125] < 0` inverts cleanly to `[ln(0.25), ln(0.125)]` so `-exp(a_log) == ssm_a`.
    let a_log = src
        .load_gdn_a_log_f32("model.layers.0.linear_attn.A_log", 2)
        .unwrap();
    assert!((a_log[0] - 0.25f32.ln()).abs() < 1e-6);
    assert!((a_log[1] - 0.125f32.ln()).abs() < 1e-6);
    assert!((-a_log[0].exp() - (-0.25f32)).abs() < 1e-6);

    let (_, dt_bias) = src.load_f32("model.layers.0.linear_attn.dt_bias").unwrap();
    assert_eq!(dt_bias, vec![-3.5f32, 4.25f32]);

    // `ssm_conv1d.weight` `dims = [4, 512]` (`[C=512, K=4]` in memory) transposes to tap-major `[K=4, C=512]`.
    let conv_tap = src
        .load_conv1d_tap_major_f32("model.layers.0.linear_attn.conv1d.weight", 512, 4)
        .unwrap();
    assert_eq!(conv_tap.len(), 4 * 512);
    assert_eq!(conv_tap[0], 0.0);
    assert_eq!(conv_tap[7], 7.0);
    assert_eq!(conv_tap[512 + 7], 1007.0);
    assert_eq!(conv_tap[3 * 512 + 511], 3511.0);

    // `ssm_alpha` (`Q8_0`) and `ssm_beta` (`F32`) stream to exact FP16 `[2, 256]`.
    let (sh_a, bytes_a) = src
        .load_tensor_f16_bytes("model.layers.0.linear_attn.in_proj_a.weight")
        .unwrap();
    assert_eq!(sh_a, vec![2, 256]);
    assert_eq!(
        f16::from_le_bytes([bytes_a[0], bytes_a[1]]).to_f32(),
        1.0f32
    );
    assert_eq!(
        f16::from_le_bytes([bytes_a[256 * 2], bytes_a[256 * 2 + 1]]).to_f32(),
        -2.0f32
    );
    let (sh_b, bytes_b) = src
        .load_tensor_f16_bytes("model.layers.0.linear_attn.in_proj_b.weight")
        .unwrap();
    assert_eq!(sh_b, vec![2, 256]);
    assert_eq!(
        f16::from_le_bytes([bytes_b[0], bytes_b[1]]).to_f32(),
        0.75f32
    );

    // Full-Attn `blk.1`: `attn_q` (`Q4_K`), `attn_k` (`Q4_K`), `attn_v` (`Q6_K`).
    // Joined `qkv_dt` promotes to `Q8_0`, while separate `gate_dt` stays lossless `W4A16G32Asym`!
    let (qp, kp, vp) = (
        "model.layers.1.self_attn.q_proj",
        "model.layers.1.self_attn.k_proj",
        "model.layers.1.self_attn.v_proj",
    );
    let qkv_dt = src
        .probe_qkv_dtype(qp, kp, vp, TensorDType::W4A16G32Asym)
        .unwrap();
    let gate_dt = src
        .probe_linear_dtype(qp, TensorDType::W4A16G32Asym)
        .unwrap();
    assert_eq!(qkv_dt, TensorDType::Q8_0);
    assert_eq!(gate_dt, TensorDType::W4A16G32Asym);

    let (q_p, gate_p) = src
        .load_deinterleaved_q_gate(qp, 2, 256, 256, qkv_dt, gate_dt)
        .unwrap();
    assert_eq!(q_p.dtype(), TensorDType::Q8_0);
    assert_eq!(gate_p.dtype(), TensorDType::W4A16G32Asym);
    let k_p = src
        .load_linear_with_target_dtype(kp, qkv_dt, (128, 128))
        .unwrap();
    let v_p = src
        .load_linear_with_target_dtype(vp, qkv_dt, (128, 128))
        .unwrap();
    let qkv_p = concat_packed_linears(&[q_p, k_p, v_p]).unwrap();
    assert_eq!((qkv_p.rows(), qkv_p.cols()), (1024, 256));
    let qkv_f32 = unpack_q8_packed(&qkv_p);
    assert!((qkv_f32[0] - 1.0).abs() < 0.02);
    assert!((qkv_f32[256 * 256] - 3.0).abs() < 0.03);
    assert!((qkv_f32[512 * 256] - 5.0).abs() < 0.05);
    assert!((qkv_f32[768 * 256] - 6.0).abs() < 0.06);

    assert_eq!((gate_p.rows(), gate_p.cols()), (512, 256));
    let gate_f32 = unpack_w4_asym_packed(&gate_p);
    assert_eq!(gate_f32[0], 2.0);
    assert_eq!(gate_f32[256 * 256], 4.0);
}

#[test]
fn qwen3next_tap_major_conv1d_f16_ssm_alpha_safetensors_a_log_and_error_guards() {
    let dir = tempfile::tempdir().unwrap();

    // 1. `qwen3next` with already-tap-major `ssm_conv1d` `[512, 4]` and `F16` `ssm_alpha` (`UD-Q4_K_XL`-style).
    let qnext_path = dir.path().join("qwen3next_f16.gguf");
    base_qwen35_gguf("qwen3next", [-0.5f32, -0.0625f32], true, true).write_to(&qnext_path);
    let qnext_src = CheckpointSource::open(&qnext_path).unwrap();
    let conv_direct = qnext_src
        .load_conv1d_tap_major_f32("model.layers.0.linear_attn.conv1d.weight", 512, 4)
        .unwrap();
    assert_eq!(conv_direct[512 + 9], 1009.0);
    assert!(qnext_src
        .load_conv1d_tap_major_f32("model.layers.0.linear_attn.conv1d.weight", 256, 4)
        .is_err());
    let (_, f16_alpha) = qnext_src
        .load_tensor_f16_bytes("model.layers.0.linear_attn.in_proj_a.weight")
        .unwrap();
    assert_eq!(
        f16::from_le_bytes([f16_alpha[0], f16_alpha[1]]).to_f32(),
        -1.5f32
    );

    // 2. Safetensors `CheckpointSource::load_gdn_a_log_f32` loads raw `A_log` as-is (positive & negative allowed).
    let st_dir = dir.path().join("st_a_log");
    std::fs::create_dir_all(&st_dir).unwrap();
    let st_a_bytes = encode_f32_bytes(&[-1.25f32, 0.5f32]);
    let st_map = std::collections::BTreeMap::from([(
        "model.layers.0.linear_attn.A_log".to_owned(),
        SafetensorsOutputTensor {
            dtype: "F32",
            shape: vec![2],
            data: &st_a_bytes,
        },
    )]);
    write_safetensors(st_dir.join("model.safetensors"), &st_map, None).unwrap();
    let st_src = CheckpointSource::open(&st_dir).unwrap();
    assert_eq!(
        st_src
            .load_gdn_a_log_f32("model.layers.0.linear_attn.A_log", 2)
            .unwrap(),
        vec![-1.25f32, 0.5f32]
    );

    // 3. Non-negative `ssm_a >= 0.0` in GGUF must be rejected cleanly.
    let bad_ssm_path = dir.path().join("bad_ssm_a.gguf");
    base_qwen35_gguf("qwen35", [0.0f32, -0.5f32], false, false).write_to(&bad_ssm_path);
    let bad_ssm_src = CheckpointSource::open(&bad_ssm_path).unwrap();
    let ssm_err = bad_ssm_src
        .load_gdn_a_log_f32("model.layers.0.linear_attn.A_log", 2)
        .unwrap_err()
        .to_string();
    assert!(ssm_err.contains("strictly negative"), "{ssm_err}");

    // 4. `qwen35` with `expert_count > 0`, `nextn >= block_count`, or wrong `partial_rotary_dim` must fail cleanly.
    let moe_q35 = dir.path().join("qwen35_with_experts.gguf");
    base_qwen35_gguf("qwen35", [-0.5, -0.5], false, false)
        .kv_u32("qwen35.expert_count", 8)
        .write_to(&moe_q35);
    let moe_err = inspect_model_path(&moe_q35).unwrap_err().to_string();
    assert!(moe_err.contains("MoE routed experts"), "{moe_err}");

    let underflow_nextn = dir.path().join("qwen35_nextn_underflow.gguf");
    GgufBuilder::v3()
        .kv_str("general.architecture", "qwen35")
        .kv_u32("qwen35.block_count", 3)
        .kv_u32("qwen35.nextn_predict_layers", 3)
        .write_to(&underflow_nextn);
    let nextn_err = inspect_model_path(&underflow_nextn)
        .unwrap_err()
        .to_string();
    assert!(
        nextn_err.contains("nextn_predict_layers`=3 >="),
        "{nextn_err}"
    );

    let bad_rot = dir.path().join("qwen35_rot128.gguf");
    GgufBuilder::v3()
        .kv_str("general.architecture", "qwen35")
        .kv_u32("qwen35.block_count", 2)
        .kv_u32("qwen35.embedding_length", 256)
        .kv_u32("qwen35.feed_forward_length", 256)
        .kv_u32("qwen35.full_attention_interval", 2)
        .kv_u32("qwen35.attention.head_count", 2)
        .kv_u32("qwen35.attention.key_length", 256)
        .kv_u32("qwen35.rope.dimension_count", 128)
        .zero_tensor("token_embd.weight", vec![256, 64], GgmlType::Q4_K)
        .write_to(&bad_rot);
    let rot_err = inspect_model_path(&bad_rot).unwrap_err().to_string();
    assert!(rot_err.contains("partial_rotary_dim=64"), "{rot_err}");
}

fn deterministic_f32_vec(len: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            unit * amp
        })
        .collect()
}

/// Independent FP64 reference quantizer for `W_uk^T` `[H, 512, d_nope]` -> `Q8_0_G64` `(i8, f16_bits)`
/// and canonical fused `kv_b` `[H * (d_nope + d_v), 512]` FP64 values.
fn independent_fp64_mla_reference(
    w_uk_t_src: &[f32],
    w_uv_src: &[f32],
    n_heads: usize,
    d_nope: usize,
    d_v: usize,
    kv_lora: usize,
) -> (Vec<i8>, Vec<u16>, Vec<f64>) {
    let num_g = d_nope / 64;
    let total_rows = n_heads * kv_lora;
    let mut ref_q8 = vec![0i8; total_rows * d_nope];
    let mut ref_sc = vec![0u16; total_rows * num_g];

    for r in 0..total_rows {
        for g in 0..num_g {
            let base = r * d_nope + g * 64;
            let slice = &w_uk_t_src[base..base + 64];
            let amax = slice
                .iter()
                .map(|&v| f64::from(v).abs())
                .fold(0.0f64, f64::max);
            let raw_sc = if amax > 1e-12 { amax / 127.0 } else { 0.0 };
            let sc_f16 = f16::from_f32(raw_sc as f32);
            ref_sc[r * num_g + g] = sc_f16.to_bits();
            let q_sc = f64::from(sc_f16.to_f32());
            for j in 0..64 {
                let q = if q_sc > 0.0 {
                    (f64::from(slice[j]) / q_sc).round_ties_even()
                } else {
                    0.0
                };
                ref_q8[base + j] = (q as i64).clamp(-127, 127) as i8;
            }
        }
    }

    let head_rows = d_nope + d_v;
    let mut ref_kvb = vec![0.0f64; n_heads * head_rows * kv_lora];
    for h in 0..n_heads {
        let uk_t_h = &w_uk_t_src[h * kv_lora * d_nope..(h + 1) * kv_lora * d_nope];
        let uv_h = &w_uv_src[h * d_v * kv_lora..(h + 1) * d_v * kv_lora];
        let dst_h = &mut ref_kvb[h * head_rows * kv_lora..(h + 1) * head_rows * kv_lora];
        for r in 0..kv_lora {
            for d in 0..d_nope {
                dst_h[d * kv_lora + r] = f64::from(uk_t_h[r * d_nope + d]);
            }
        }
        for vd in 0..d_v {
            for r in 0..kv_lora {
                dst_h[(d_nope + vd) * kv_lora + r] = f64::from(uv_h[vd * kv_lora + r]);
            }
        }
    }

    (ref_q8, ref_sc, ref_kvb)
}

/// Builds a miniature `GLM-4.7-Flash`-style `deepseek2` GGUF (`n_heads = 4, q_lora_rank = 256,
/// kv_lora_rank = 512, d_nope = 192, d_rope = 64, d_v = 256, hidden = 256, dense_inter = 512,
/// moe_inter = 256, shared_inter = 512, num_experts = 4, top_k = 2`), omitting `expert_gating_func`
/// (Bartowski edge case!) while providing `blk.1.exp_probs_b.bias`, and including YaRN `mscale = 0.75`.
fn build_glm47_style_deepseek2_gguf(w_uk_t: &[f32], w_uv: &[f32]) -> GgufBuilder {
    GgufBuilder::v3()
        .kv_str("general.architecture", "deepseek2")
        .kv_u32("deepseek2.block_count", 2)
        .kv_u32("deepseek2.leading_dense_block_count", 1)
        .kv_u32("deepseek2.embedding_length", 256)
        .kv_u32("deepseek2.feed_forward_length", 512)
        .kv_u32("deepseek2.expert_feed_forward_length", 256)
        .kv_u32("deepseek2.context_length", 65_536)
        .kv_u32("deepseek2.attention.head_count", 4)
        .kv_u32("deepseek2.attention.head_count_kv", 1)
        // Unequal `key_length = 576` vs `value_length = 512` + `*_mla = 256` (exact GLM-4.7-Flash schema!).
        .kv_u32("deepseek2.attention.key_length", 576)
        .kv_u32("deepseek2.attention.value_length", 512)
        .kv_u32("deepseek2.attention.key_length_mla", 256)
        .kv_u32("deepseek2.attention.value_length_mla", 256)
        .kv_u32("deepseek2.attention.q_lora_rank", 256)
        .kv_u32("deepseek2.attention.kv_lora_rank", 512)
        .kv_u32("deepseek2.rope.dimension_count", 64)
        .kv_f32("deepseek2.rope.freq_base", 1_000_000.0)
        .kv_str("deepseek2.rope.scaling.type", "yarn")
        .kv_f32("deepseek2.rope.scaling.factor", 40.0)
        .kv_u32("deepseek2.rope.scaling.original_context_length", 4096)
        .kv_f32("deepseek2.rope.scaling.yarn_log_multiplier", 0.75)
        .kv_u32("deepseek2.expert_count", 4)
        .kv_u32("deepseek2.expert_used_count", 2)
        .kv_u32("deepseek2.expert_shared_count", 1)
        .kv_f32("deepseek2.expert_weights_scale", 1.8)
        .kv_bool("deepseek2.expert_weights_norm", true)
        .zero_tensor("token_embd.weight", vec![256, 128], GgmlType::Q4_K)
        .zero_tensor("output.weight", vec![256, 128], GgmlType::Q6_K)
        .zero_tensor("output_norm.weight", vec![256], GgmlType::F32)
        // `blk.0`: Leading dense layer with pre-split `attn_k_b [192, 512, 4]` + `attn_v_b [512, 256, 4]`
        .zero_tensor("blk.0.attn_norm.weight", vec![256], GgmlType::F32)
        .zero_tensor("blk.0.attn_q_a.weight", vec![256, 256], GgmlType::Q4_K)
        .zero_tensor("blk.0.attn_q_a_norm.weight", vec![256], GgmlType::F32)
        .zero_tensor("blk.0.attn_q_b.weight", vec![256, 1024], GgmlType::Q4_K)
        .zero_tensor("blk.0.attn_kv_a_mqa.weight", vec![256, 576], GgmlType::Q8_0)
        .zero_tensor("blk.0.attn_kv_a_norm.weight", vec![512], GgmlType::F32)
        .tensor(
            "blk.0.attn_k_b.weight",
            vec![192, 512, 4],
            GgmlType::F32,
            encode_f32_bytes(w_uk_t),
        )
        .tensor(
            "blk.0.attn_v_b.weight",
            vec![512, 256, 4],
            GgmlType::F32,
            encode_f32_bytes(w_uv),
        )
        .zero_tensor("blk.0.attn_output.weight", vec![1024, 256], GgmlType::Q4_K)
        .zero_tensor("blk.0.ffn_norm.weight", vec![256], GgmlType::F32)
        .zero_tensor("blk.0.ffn_gate.weight", vec![256, 512], GgmlType::Q4_K)
        .zero_tensor("blk.0.ffn_up.weight", vec![256, 512], GgmlType::Q4_K)
        .zero_tensor("blk.0.ffn_down.weight", vec![512, 256], GgmlType::Q6_K)
        // `blk.1`: MoE layer with shared expert (`rows = 512 != moe_inter = 256`), `exp_probs_b.bias`,
        // and alternate fused `attn_kv_b.weight` `[512, 4 * 448]`.
        .zero_tensor("blk.1.attn_norm.weight", vec![256], GgmlType::F32)
        .zero_tensor("blk.1.attn_q_a.weight", vec![256, 256], GgmlType::Q4_K)
        .zero_tensor("blk.1.attn_q_a_norm.weight", vec![256], GgmlType::F32)
        .zero_tensor("blk.1.attn_q_b.weight", vec![256, 1024], GgmlType::Q4_K)
        .zero_tensor("blk.1.attn_kv_a_mqa.weight", vec![256, 576], GgmlType::Q8_0)
        .zero_tensor("blk.1.attn_kv_a_norm.weight", vec![512], GgmlType::F32)
        .zero_tensor("blk.1.attn_kv_b.weight", vec![512, 1792], GgmlType::Q4_K)
        .zero_tensor("blk.1.attn_output.weight", vec![1024, 256], GgmlType::Q4_K)
        .zero_tensor("blk.1.ffn_norm.weight", vec![256], GgmlType::F32)
        .zero_tensor("blk.1.ffn_gate_inp.weight", vec![256, 4], GgmlType::F32)
        .tensor(
            "blk.1.exp_probs_b.bias",
            vec![4],
            GgmlType::F32,
            encode_f32_bytes(&[8.5f32, 9.0, 8.75, 9.125]),
        )
        .zero_tensor("blk.1.ffn_gate_shexp.weight", vec![256, 512], GgmlType::Q5_K)
        .zero_tensor("blk.1.ffn_up_shexp.weight", vec![256, 512], GgmlType::Q5_K)
        .zero_tensor("blk.1.ffn_down_shexp.weight", vec![512, 256], GgmlType::Q6_K)
        .zero_tensor(
            "blk.1.ffn_gate_exps.weight",
            vec![256, 256, 4],
            GgmlType::Q4_K,
        )
        .zero_tensor(
            "blk.1.ffn_up_exps.weight",
            vec![256, 256, 4],
            GgmlType::Q4_K,
        )
        .zero_tensor(
            "blk.1.ffn_down_exps.weight",
            vec![256, 256, 4],
            GgmlType::Q6_K,
        )
}

#[test]
fn deepseek2_glm47_split_kv_b_matches_fp64_formula_yarn_mscale_and_sigmoid_inference() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("glm47_flash_m2.gguf");

    let (n_heads, d_nope, d_v, kv_lora) = (4usize, 192usize, 256usize, 512usize);
    let w_uk_t = deterministic_f32_vec(n_heads * kv_lora * d_nope, 42, 0.35);
    let w_uv = deterministic_f32_vec(n_heads * d_v * kv_lora, 99, 0.30);
    let (ref_q8, ref_sc, ref_kvb_f64) =
        independent_fp64_mla_reference(&w_uk_t, &w_uv, n_heads, d_nope, d_v, kv_lora);

    build_glm47_style_deepseek2_gguf(&w_uk_t, &w_uv).write_to(&path);

    let manifest = inspect_model_path(&path).unwrap();
    assert_eq!(manifest.family, ModelFamily::MlaMoe);
    assert_eq!(manifest.moe_quant, MoeQuantMode::W4a16G32Asym);
    assert_eq!(manifest.gu_dtype, TensorDType::W4A16G32Asym);
    assert_eq!(manifest.dn_dtype, TensorDType::W4A16G32Asym);
    assert_eq!(manifest.lm_head_dtype, TensorDType::Q8_0);
    assert!(!manifest.config.tie_word_embeddings);
    assert!(!manifest.config.has_qk_norm);
    assert!(manifest.config.rope_interleave);
    assert!(manifest.config.router_use_sigmoid);
    assert_eq!(manifest.config.first_k_dense_replace, 1);
    assert_eq!(manifest.config.q_lora_rank, 256);
    assert_eq!(manifest.config.kv_lora_rank, 512);
    assert_eq!(manifest.config.qk_nope_head_dim, 192);
    assert_eq!(manifest.config.qk_rope_head_dim, 64);
    assert_eq!(manifest.config.v_head_dim, 256);
    assert_eq!(manifest.config.head_dim, 256);
    assert_eq!(manifest.config.num_attention_heads, 4);
    assert_eq!(manifest.config.num_key_value_heads, 4);
    assert_eq!(manifest.config.shared_inter, 512);
    assert!((manifest.config.routed_scaling_factor - 1.8).abs() < 1e-6);

    // YaRN `mscale_all_dim == mscale == 0.75` (`attention_factor() == 1.0` on cos/sin!).
    let yarn = manifest.config.rope_yarn.expect("mla rope_yarn");
    assert_eq!(yarn.mscale, 0.75);
    assert_eq!(yarn.mscale_all_dim, 0.75);
    assert_eq!(manifest.config.mscale_all_dim, 0.75);
    assert!((yarn.attention_factor() - 1.0).abs() < 1e-12);

    let src = CheckpointSource::open(&path).unwrap();
    assert!(!src.gguf_arch_meta().unwrap().needs_rope_unpermute);
    assert!(src.has("model.layers.0.self_attn.kv_b_proj"));
    assert!(src.has("model.layers.1.self_attn.kv_b_proj"));
    assert!(src.has("model.layers.1.mlp.shared_experts.gate_proj.weight"));
    assert!(src.has("model.layers.1.mlp.gate.e_score_correction_bias"));
    assert_eq!(
        src.load_norm_f32("model.layers.1.mlp.gate.e_score_correction_bias", false)
            .unwrap(),
        vec![8.5f32, 9.0, 8.75, 9.125]
    );
    assert_eq!(
        src.probe_mla_kv_b_dtype(
            "model.layers.0.self_attn.kv_b_proj",
            TensorDType::W4A16G32Asym
        )
        .unwrap(),
        TensorDType::Q8_0
    );
    assert_eq!(
        src.probe_mla_kv_b_dtype(
            "model.layers.1.self_attn.kv_b_proj",
            TensorDType::W4A16G32Asym
        )
        .unwrap(),
        TensorDType::Q8_0
    );

    // Layer 0 split `attn_k_b [192, 512, 4]` + `attn_v_b [512, 256, 4]` matches independent FP64 formula bit-for-bit!
    let mla0 = src
        .load_mla_kv_b_proj(
            "model.layers.0.self_attn.kv_b_proj",
            n_heads,
            d_nope,
            d_v,
            kv_lora,
            TensorDType::W4A16G32Asym,
        )
        .unwrap();
    assert_eq!(mla0.w_uk_t_sc, ref_sc);
    assert_eq!(mla0.w_uk_t_q8.len(), ref_q8.len());
    let max_q8_lsb_diff = mla0
        .w_uk_t_q8
        .iter()
        .zip(&ref_q8)
        .map(|(&got, &exp)| (i32::from(got) - i32::from(exp)).abs())
        .max()
        .unwrap();
    assert!(
        max_q8_lsb_diff <= 1,
        "w_uk_t_q8 vs independent FP64 division differed by {max_q8_lsb_diff} LSB (> 1)"
    );
    assert_eq!(
        (mla0.kv_b.rows(), mla0.kv_b.cols()),
        (n_heads * (d_nope + d_v), kv_lora)
    );
    let kvb_unpacked = unpack_q8_packed(&mla0.kv_b);
    let max_kvb_err = kvb_unpacked
        .iter()
        .zip(&ref_kvb_f64)
        .map(|(&got, &exp)| (f64::from(got) - exp).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_kvb_err < 0.004,
        "kv_b Q8_0 max abs error {max_kvb_err} exceeded Q8 tolerance"
    );

    // Layer 1 fused `attn_kv_b.weight` (`Q4_K`) also packs cleanly into `PackedLinear::Q8`!
    let mla1 = src
        .load_mla_kv_b_proj(
            "model.layers.1.self_attn.kv_b_proj",
            n_heads,
            d_nope,
            d_v,
            kv_lora,
            TensorDType::W4A16G32Asym,
        )
        .unwrap();
    assert_eq!(mla1.kv_b.dtype(), TensorDType::Q8_0);
    assert_eq!(
        (mla1.kv_b.rows(), mla1.kv_b.cols()),
        (n_heads * (d_nope + d_v), kv_lora)
    );

    let (gu1, dn1) = src
        .load_moe_experts_layer(
            "model.layers.",
            1,
            4,
            256,
            256,
            manifest.moe_quant,
            (128, 128),
        )
        .unwrap();
    assert!(matches!(
        gu1,
        PackedExpertBank::W4a16G32Asym { num_experts: 4, .. }
    ));
    assert!(matches!(
        dn1,
        PackedExpertBank::W4a16G32Asym { num_experts: 4, .. }
    ));
}

#[test]
fn deepseek2_rejects_legacy_v2_lite_zero_q_lora_softmax_gating_and_unsupported_biases() {
    let dir = tempfile::tempdir().unwrap();

    // 1. Legacy `DeepSeek-V2-Lite` (`q_lora_rank` omitted / `0`) must be rejected with an actionable error.
    let v2_lite_path = dir.path().join("deepseek_v2_lite.gguf");
    GgufBuilder::v3()
        .kv_str("general.architecture", "deepseek2")
        .kv_u32("deepseek2.block_count", 2)
        .kv_u32("deepseek2.leading_dense_block_count", 1)
        .kv_u32("deepseek2.embedding_length", 256)
        .kv_u32("deepseek2.feed_forward_length", 256)
        .kv_u32("deepseek2.expert_feed_forward_length", 128)
        .kv_u32("deepseek2.attention.head_count", 4)
        .kv_u32("deepseek2.attention.key_length", 192)
        .kv_u32("deepseek2.attention.value_length", 128)
        .kv_u32("deepseek2.attention.kv_lora_rank", 512)
        .kv_u32("deepseek2.rope.dimension_count", 64)
        .kv_u32("deepseek2.expert_count", 4)
        .kv_u32("deepseek2.expert_used_count", 2)
        .zero_tensor("token_embd.weight", vec![256, 128], GgmlType::Q4_K)
        .write_to(&v2_lite_path);
    let v2_err = inspect_model_path(&v2_lite_path).unwrap_err().to_string();
    assert!(v2_err.contains("q_lora_rank"), "{v2_err}");

    // 2. Softmax router (`expert_gating_func == 1`, even with `q_lora_rank > 0`) must be rejected cleanly.
    let softmax_path = dir.path().join("deepseek2_softmax.gguf");
    build_glm47_style_deepseek2_gguf(&vec![0.0; 4 * 512 * 192], &vec![0.0; 4 * 256 * 512])
        .kv_u32("deepseek2.expert_gating_func", 1)
        .write_to(&softmax_path);
    let sm_err = inspect_model_path(&softmax_path).unwrap_err().to_string();
    assert!(sm_err.contains("sigmoid"), "{sm_err}");

    // 3. Unsupported MLA projection bias (`blk.0.attn_q_a.bias`) must be rejected cleanly.
    let bias_path = dir.path().join("deepseek2_q_a_bias.gguf");
    build_glm47_style_deepseek2_gguf(&vec![0.0; 4 * 512 * 192], &vec![0.0; 4 * 256 * 512])
        .zero_tensor("blk.0.attn_q_a.bias", vec![256], GgmlType::F32)
        .write_to(&bias_path);
    let bias_err = inspect_model_path(&bias_path).unwrap_err().to_string();
    assert!(bias_err.contains("blk.0.attn_q_a.bias"), "{bias_err}");

    // 4. `glm4moelite` alias with alternate split orientation (`attn_k_b [512, 128, 4]` + `attn_v_b [128, 512, 4]`)
    // and explicit `expert_gating_func = 2` (DeepSeek-V3 dimensions `d_nope = 128, d_v = 128`).
    let glm_alias_path = dir.path().join("glm4moelite_alt_dims.gguf");
    GgufBuilder::v3()
        .kv_str("general.architecture", "glm4moelite")
        .kv_u32("glm4moelite.block_count", 1)
        .kv_u32("glm4moelite.leading_dense_block_count", 0)
        .kv_u32("glm4moelite.embedding_length", 256)
        .kv_u32("glm4moelite.expert_feed_forward_length", 128)
        .kv_u32("glm4moelite.attention.head_count", 4)
        .kv_u32("glm4moelite.attention.key_length", 192)
        .kv_u32("glm4moelite.attention.value_length", 128)
        .kv_u32("glm4moelite.attention.q_lora_rank", 128)
        .kv_u32("glm4moelite.attention.kv_lora_rank", 512)
        .kv_u32("glm4moelite.rope.dimension_count", 64)
        .kv_u32("glm4moelite.expert_count", 4)
        .kv_u32("glm4moelite.expert_used_count", 2)
        .kv_u32("glm4moelite.expert_gating_func", 2)
        .zero_tensor("token_embd.weight", vec![256, 128], GgmlType::Q4_K)
        .zero_tensor("output_norm.weight", vec![256], GgmlType::F32)
        .zero_tensor("blk.0.attn_norm.weight", vec![256], GgmlType::F32)
        .zero_tensor("blk.0.attn_q_a.weight", vec![256, 128], GgmlType::Q4_K)
        .zero_tensor("blk.0.attn_q_a_norm.weight", vec![128], GgmlType::F32)
        .zero_tensor("blk.0.attn_q_b.weight", vec![128, 768], GgmlType::Q8_0)
        .zero_tensor("blk.0.attn_kv_a_mqa.weight", vec![256, 576], GgmlType::Q8_0)
        .zero_tensor("blk.0.attn_kv_a_norm.weight", vec![512], GgmlType::F32)
        .zero_tensor("blk.0.attn_k_b.weight", vec![512, 128, 4], GgmlType::Q8_0)
        .zero_tensor("blk.0.attn_v_b.weight", vec![128, 512, 4], GgmlType::Q8_0)
        .zero_tensor("blk.0.attn_output.weight", vec![512, 256], GgmlType::Q4_K)
        .zero_tensor("blk.0.ffn_norm.weight", vec![256], GgmlType::F32)
        .zero_tensor("blk.0.ffn_gate_inp.weight", vec![256, 4], GgmlType::F32)
        .zero_tensor(
            "blk.0.ffn_gate_exps.weight",
            vec![256, 128, 4],
            GgmlType::Q4_0,
        )
        .zero_tensor(
            "blk.0.ffn_up_exps.weight",
            vec![256, 128, 4],
            GgmlType::Q4_0,
        )
        .zero_tensor(
            "blk.0.ffn_down_exps.weight",
            vec![128, 256, 4],
            GgmlType::Q4_0,
        )
        .write_to(&glm_alias_path);
    let alias_m = inspect_model_path(&glm_alias_path).unwrap();
    assert_eq!(alias_m.family, ModelFamily::MlaMoe);
    assert_eq!(alias_m.config.qk_nope_head_dim, 128);
    assert_eq!(alias_m.config.v_head_dim, 128);
    let alias_src = CheckpointSource::open(&glm_alias_path).unwrap();
    let alias_mla = alias_src
        .load_mla_kv_b_proj(
            "model.layers.0.self_attn.kv_b_proj",
            4,
            128,
            128,
            512,
            TensorDType::Q8_0,
        )
        .unwrap();
    assert_eq!((alias_mla.kv_b.rows(), alias_mla.kv_b.cols()), (1024, 512));
    assert_eq!(alias_mla.w_uk_t_q8.len(), 4 * 512 * 128);
}

/// Encodes a `[rows, 512]` `Q4_K` matrix (`2` super-blocks of `256` cols per row) where each of
/// the 4 `128`-column V-head blocks `[0..128, 128..256, 256..384, 384..512]` has its own distinct
/// scale (`col_vals`), splitting each `256`-wide `Q4_K` super-block across two V-heads!
fn make_4head_col_split_q4k(rows: usize, col_vals: [u8; 4]) -> Vec<u8> {
    // `d = 1.0, dmin = 0.0, u = 1 -> weight = sc6 as f32`.
    // Super-block 0 (`cols 0..256`): `sub 0..4 = col_vals[0]`, `sub 4..8 = col_vals[1]`.
    let sb0 = encode_q4_k_block(
        f16::from_f32(1.0),
        f16::from_f32(0.0),
        [
            col_vals[0],
            col_vals[0],
            col_vals[0],
            col_vals[0],
            col_vals[1],
            col_vals[1],
            col_vals[1],
            col_vals[1],
        ],
        [0u8; 8],
        &[1u8; 256],
    );
    // Super-block 1 (`cols 256..512`): `sub 0..4 = col_vals[2]`, `sub 4..8 = col_vals[3]`.
    let sb1 = encode_q4_k_block(
        f16::from_f32(1.0),
        f16::from_f32(0.0),
        [
            col_vals[2],
            col_vals[2],
            col_vals[2],
            col_vals[2],
            col_vals[3],
            col_vals[3],
            col_vals[3],
            col_vals[3],
        ],
        [0u8; 8],
        &[1u8; 256],
    );
    let mut out = Vec::with_capacity(rows * 2 * 144);
    for _ in 0..rows {
        out.extend_from_slice(&sb0);
        out.extend_from_slice(&sb1);
    }
    out
}

/// Encodes a `[rows, 512]` `Q6_K` matrix (`2` super-blocks of `256` cols per row) where each of
/// the 4 `128`-column V-head blocks `[0..128, 128..256, 256..384, 384..512]` has its own distinct
/// signed value (`col_vals`), splitting each `256`-wide `Q6_K` super-block across two V-heads!
fn make_4head_col_split_q6k(rows: usize, col_vals: [i8; 4]) -> Vec<u8> {
    let make_sb = |lo128: i8, hi128: i8| {
        let mut q256 = [lo128; 256];
        q256[128..256].fill(hi128);
        encode_q6_k_block(f16::from_f32(0.5), &[2i8; 16], &q256)
    };
    let sb0 = make_sb(col_vals[0], col_vals[1]);
    let sb1 = make_sb(col_vals[2], col_vals[3]);
    let mut out = Vec::with_capacity(rows * 2 * 210);
    for _ in 0..rows {
        out.extend_from_slice(&sb0);
        out.extend_from_slice(&sb1);
    }
    out
}

fn make_gdn_qkv_tiled_q4k() -> Vec<u8> {
    // `nk = 2, nv = 4, hd = 128` -> `Q = 256 rows (10.0), K = 256 rows (20.0)`,
    // GGUF tiled V rows: `[G0_v0=1.0 (128), G1_v0=3.0 (128), G0_v1=2.0 (128), G1_v1=4.0 (128)]`.
    let mut out = make_uniform_q4k_matrix(256, 256, 10.0);
    out.extend_from_slice(&make_uniform_q4k_matrix(256, 256, 20.0));
    for v in [1.0f32, 3.0, 2.0, 4.0] {
        out.extend_from_slice(&make_uniform_q4k_matrix(128, 256, v));
    }
    out
}

fn make_gdn_z_tiled_q4k() -> Vec<u8> {
    let mut out = Vec::new();
    for v in [1.0f32, 3.0, 2.0, 4.0] {
        out.extend_from_slice(&make_uniform_q4k_matrix(128, 256, v));
    }
    out
}

fn make_gdn_conv1d_tiled_c_by_k() -> Vec<f32> {
    // `[C = 1024, K = 4]`: Q (`0..256`) = `100 + k`, K (`256..512`) = `200 + k`,
    // GGUF tiled V (`512..1024`): `[G0_v0=10+k, G1_v0=30+k, G0_v1=20+k, G1_v1=40+k]`.
    let mut out = Vec::with_capacity(1024 * 4);
    for c in 0..1024usize {
        let base = if c < 256 {
            100.0
        } else if c < 512 {
            200.0
        } else {
            [10.0f32, 30.0, 20.0, 40.0][(c - 512) / 128]
        };
        for k in 0..4usize {
            out.push(base + (k as f32));
        }
    }
    out
}

fn build_qwen35_vhead_untile_gguf() -> GgufBuilder {
    // `block_count = 4, full_attention_interval = 4`: `blk.0, blk.1, blk.2` are GDN, `blk.3` is Full-Attn.
    // `ssm.group_count = 2 (nk), ssm.time_step_rank = 4 (nv), kv_ratio = 2`:
    // GGUF tiled V-head order `[G0_v0, G1_v0, G0_v1, G1_v1]` = `[1, 3, 2, 4]` MUST untile to
    // HF grouped V-head order `[G0_v0, G0_v1, G1_v0, G1_v1]` = `[1, 2, 3, 4]` across all 8 tensors!
    let mut beta_f16 = Vec::new();
    for v in [1.5f32, 3.5, 2.5, 4.5] {
        beta_f16.extend_from_slice(&encode_f16_bytes(&[v; 256]));
    }

    GgufBuilder::v3()
        .kv_str("general.architecture", "qwen35")
        .kv_u32("qwen35.block_count", 4)
        .kv_u32("qwen35.embedding_length", 256)
        .kv_u32("qwen35.feed_forward_length", 256)
        .kv_u32("qwen35.full_attention_interval", 4)
        .kv_u32("qwen35.attention.head_count", 2)
        .kv_u32("qwen35.attention.head_count_kv", 1)
        .kv_u32("qwen35.attention.key_length", 256)
        .kv_u32("qwen35.attention.value_length", 256)
        .kv_u32("qwen35.rope.dimension_count", 64)
        .kv_u32("qwen35.ssm.conv_kernel", 4)
        .kv_u32("qwen35.ssm.group_count", 2)
        .kv_u32("qwen35.ssm.state_size", 128)
        .kv_u32("qwen35.ssm.time_step_rank", 4)
        .kv_u32("qwen35.ssm.inner_size", 512)
        .zero_tensor("token_embd.weight", vec![256, 64], GgmlType::Q4_K)
        .zero_tensor("output_norm.weight", vec![256], GgmlType::F32)
        // `blk.0`: GDN with `Q4_K` `ssm_out.weight` (tests lossless direct `Q4_K` super-block half-split!)
        .zero_tensor("blk.0.attn_norm.weight", vec![256], GgmlType::F32)
        .zero_tensor("blk.0.post_attention_norm.weight", vec![256], GgmlType::F32)
        .tensor(
            "blk.0.attn_qkv.weight",
            vec![256, 1024],
            GgmlType::Q4_K,
            make_gdn_qkv_tiled_q4k(),
        )
        .tensor(
            "blk.0.attn_gate.weight",
            vec![256, 512],
            GgmlType::Q4_K,
            make_gdn_z_tiled_q4k(),
        )
        .tensor(
            "blk.0.ssm_alpha.weight",
            vec![256, 4],
            GgmlType::Q8_0,
            make_q8_0_rows(4, 256, |r| [4i8, 12, 8, 16][r]),
        )
        .tensor("blk.0.ssm_beta.weight", vec![256, 4], GgmlType::F16, beta_f16)
        .tensor(
            "blk.0.ssm_a",
            vec![4],
            GgmlType::F32,
            encode_f32_bytes(&[-0.1f32, -0.3, -0.2, -0.4]),
        )
        .tensor(
            "blk.0.ssm_dt.bias",
            vec![4],
            GgmlType::F32,
            encode_f32_bytes(&[11.0f32, 13.0, 12.0, 14.0]),
        )
        .tensor(
            "blk.0.ssm_conv1d.weight",
            vec![4, 1024],
            GgmlType::F32,
            encode_f32_bytes(&make_gdn_conv1d_tiled_c_by_k()),
        )
        .zero_tensor("blk.0.ssm_norm.weight", vec![128], GgmlType::F32)
        .tensor(
            "blk.0.ssm_out.weight",
            vec![512, 256],
            GgmlType::Q4_K,
            make_4head_col_split_q4k(256, [1, 3, 2, 4]),
        )
        .zero_tensor("blk.0.ffn_gate.weight", vec![256, 256], GgmlType::Q4_K)
        .zero_tensor("blk.0.ffn_up.weight", vec![256, 256], GgmlType::Q4_K)
        .zero_tensor("blk.0.ffn_down.weight", vec![256, 256], GgmlType::Q4_K)
        // `blk.1`: GDN with `Q6_K` `ssm_out.weight` (tests dequant+untile `Q8_G128` super-block half-split!)
        .zero_tensor("blk.1.attn_norm.weight", vec![256], GgmlType::F32)
        .zero_tensor("blk.1.post_attention_norm.weight", vec![256], GgmlType::F32)
        .zero_tensor("blk.1.attn_qkv.weight", vec![256, 1024], GgmlType::Q4_K)
        .zero_tensor("blk.1.attn_gate.weight", vec![256, 512], GgmlType::Q4_K)
        .zero_tensor("blk.1.ssm_alpha.weight", vec![256, 4], GgmlType::Q8_0)
        .zero_tensor("blk.1.ssm_beta.weight", vec![256, 4], GgmlType::F16)
        .tensor(
            "blk.1.ssm_a",
            vec![4],
            GgmlType::F32,
            encode_f32_bytes(&[-0.1f32, -0.3, -0.2, -0.4]),
        )
        .zero_tensor("blk.1.ssm_dt.bias", vec![4], GgmlType::F32)
        .zero_tensor("blk.1.ssm_conv1d.weight", vec![4, 1024], GgmlType::F32)
        .zero_tensor("blk.1.ssm_norm.weight", vec![128], GgmlType::F32)
        .tensor(
            "blk.1.ssm_out.weight",
            vec![512, 256],
            GgmlType::Q6_K,
            make_4head_col_split_q6k(256, [1, 3, 2, 4]),
        )
        .zero_tensor("blk.1.ffn_gate.weight", vec![256, 256], GgmlType::Q4_K)
        .zero_tensor("blk.1.ffn_up.weight", vec![256, 256], GgmlType::Q4_K)
        .zero_tensor("blk.1.ffn_down.weight", vec![256, 256], GgmlType::Q4_K)
        // `blk.2`: GDN zeroed
        .zero_tensor("blk.2.attn_norm.weight", vec![256], GgmlType::F32)
        .zero_tensor("blk.2.post_attention_norm.weight", vec![256], GgmlType::F32)
        .zero_tensor("blk.2.attn_qkv.weight", vec![256, 1024], GgmlType::Q4_K)
        .zero_tensor("blk.2.attn_gate.weight", vec![256, 512], GgmlType::Q4_K)
        .zero_tensor("blk.2.ssm_alpha.weight", vec![256, 4], GgmlType::Q8_0)
        .zero_tensor("blk.2.ssm_beta.weight", vec![256, 4], GgmlType::F16)
        .tensor(
            "blk.2.ssm_a",
            vec![4],
            GgmlType::F32,
            encode_f32_bytes(&[-0.25f32; 4]),
        )
        .zero_tensor("blk.2.ssm_dt.bias", vec![4], GgmlType::F32)
        .zero_tensor("blk.2.ssm_conv1d.weight", vec![4, 1024], GgmlType::F32)
        .zero_tensor("blk.2.ssm_norm.weight", vec![128], GgmlType::F32)
        .zero_tensor("blk.2.ssm_out.weight", vec![512, 256], GgmlType::Q4_K)
        .zero_tensor("blk.2.ffn_gate.weight", vec![256, 256], GgmlType::Q4_K)
        .zero_tensor("blk.2.ffn_up.weight", vec![256, 256], GgmlType::Q4_K)
        .zero_tensor("blk.2.ffn_down.weight", vec![256, 256], GgmlType::Q4_K)
        // `blk.3`: Full-Attn layer
        .zero_tensor("blk.3.attn_norm.weight", vec![256], GgmlType::F32)
        .zero_tensor("blk.3.post_attention_norm.weight", vec![256], GgmlType::F32)
        .zero_tensor("blk.3.attn_q_norm.weight", vec![256], GgmlType::F32)
        .zero_tensor("blk.3.attn_k_norm.weight", vec![256], GgmlType::F32)
        .zero_tensor("blk.3.attn_q.weight", vec![256, 1024], GgmlType::Q4_K)
        .zero_tensor("blk.3.attn_k.weight", vec![256, 256], GgmlType::Q4_K)
        .zero_tensor("blk.3.attn_v.weight", vec![256, 256], GgmlType::Q4_K)
        .zero_tensor("blk.3.attn_output.weight", vec![512, 256], GgmlType::Q4_K)
        .zero_tensor("blk.3.ffn_gate.weight", vec![256, 256], GgmlType::Q4_K)
        .zero_tensor("blk.3.ffn_up.weight", vec![256, 256], GgmlType::Q4_K)
        .zero_tensor("blk.3.ffn_down.weight", vec![256, 256], GgmlType::Q4_K)
}

#[test]
fn qwen35_untiles_all_8_gdn_v_head_tensors_including_superblock_split_ssm_out() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("qwen35_vhead_untile.gguf");
    build_qwen35_vhead_untile_gguf().write_to(&path);

    let src = CheckpointSource::open(&path).unwrap();
    let untile = src
        .gguf_arch_meta()
        .unwrap()
        .gdn_v_untile()
        .expect("gdn_v_untile active for nk=2, nv=4");
    assert_eq!(
        (untile.num_k_heads, untile.num_v_heads, untile.head_dim),
        (2, 4, 128)
    );

    // 1. `in_proj_qkv` (`blk.0.attn_qkv.weight`): Q (`10.0`), K (`20.0`), V untiled `[1.0, 2.0, 3.0, 4.0]`.
    let qkv = unpack_w4_asym_packed(
        &src.load_linear(
            "model.layers.0.linear_attn.in_proj_qkv",
            TensorDType::W4A16G32Asym,
            (128, 128),
        )
        .unwrap(),
    );
    assert_eq!(qkv[0], 10.0);
    assert_eq!(qkv[256 * 256], 20.0);
    assert_eq!(qkv[512 * 256], 1.0);
    assert_eq!(qkv[(512 + 128) * 256], 2.0);
    assert_eq!(qkv[(512 + 256) * 256], 3.0);
    assert_eq!(qkv[(512 + 384) * 256], 4.0);

    // 2. `in_proj_z` (`blk.0.attn_gate.weight`): V untiled `[1.0, 2.0, 3.0, 4.0]`.
    let z = unpack_w4_asym_packed(
        &src.load_linear(
            "model.layers.0.linear_attn.in_proj_z",
            TensorDType::W4A16G32Asym,
            (128, 128),
        )
        .unwrap(),
    );
    assert_eq!(z[0], 1.0);
    assert_eq!(z[128 * 256], 2.0);
    assert_eq!(z[256 * 256], 3.0);
    assert_eq!(z[384 * 256], 4.0);

    // 3 & 4. `in_proj_a` (`Q8_0` `[1, 3, 2, 4] -> [1, 2, 3, 4]`) & `in_proj_b` (`F16` `[1.5, 3.5, 2.5, 4.5] -> [1.5, 2.5, 3.5, 4.5]`).
    let (_, a_b) = src
        .load_tensor_f16_bytes("model.layers.0.linear_attn.in_proj_a.weight")
        .unwrap();
    let f16_at = |buf: &[u8], elem_idx: usize| {
        f16::from_le_bytes([buf[elem_idx * 2], buf[elem_idx * 2 + 1]]).to_f32()
    };
    assert_eq!(
        [
            f16_at(&a_b, 0),
            f16_at(&a_b, 256),
            f16_at(&a_b, 512),
            f16_at(&a_b, 768)
        ],
        [1.0f32, 2.0, 3.0, 4.0]
    );
    let (_, b_b) = src
        .load_tensor_f16_bytes("model.layers.0.linear_attn.in_proj_b.weight")
        .unwrap();
    assert_eq!(
        [
            f16_at(&b_b, 0),
            f16_at(&b_b, 256),
            f16_at(&b_b, 512),
            f16_at(&b_b, 768)
        ],
        [1.5f32, 2.5, 3.5, 4.5]
    );

    // 5. `A_log` (`blk.0.ssm_a`): `[-0.1, -0.3, -0.2, -0.4] -> [ln(0.1), ln(0.2), ln(0.3), ln(0.4)]`.
    let a_log = src
        .load_gdn_a_log_f32("model.layers.0.linear_attn.A_log", 4)
        .unwrap();
    assert!((a_log[0] - 0.1f32.ln()).abs() < 1e-6);
    assert!((a_log[1] - 0.2f32.ln()).abs() < 1e-6);
    assert!((a_log[2] - 0.3f32.ln()).abs() < 1e-6);
    assert!((a_log[3] - 0.4f32.ln()).abs() < 1e-6);

    // 6. `dt_bias` (`blk.0.ssm_dt.bias`): `[11.0, 13.0, 12.0, 14.0] -> [11.0, 12.0, 13.0, 14.0]`.
    let (_, dt_bias) = src.load_f32("model.layers.0.linear_attn.dt_bias").unwrap();
    assert_eq!(dt_bias, vec![11.0f32, 12.0, 13.0, 14.0]);

    // 7. `conv1d` (`blk.0.ssm_conv1d.weight`): tap-major `[4, 1024]`, Q/K untouched, V untiled on every tap.
    let conv = src
        .load_conv1d_tap_major_f32("model.layers.0.linear_attn.conv1d.weight", 1024, 4)
        .unwrap();
    // Tap `k = 3`: Q=`103`, K=`203`, V=`[13, 23, 33, 43]`.
    let tap3 = &conv[3 * 1024..4 * 1024];
    assert_eq!(
        [
            tap3[0],
            tap3[256],
            tap3[512],
            tap3[512 + 128],
            tap3[512 + 256],
            tap3[512 + 384]
        ],
        [103.0f32, 203.0, 13.0, 23.0, 33.0, 43.0]
    );

    // 8A. `out_proj` (`blk.0.ssm_out.weight` `Q4_K` -> lossless `W4A16G32Asym`):
    // Input columns `[0..128, 128..256, 256..384, 384..512]` untile across 256-col super-block boundary!
    let out_q4 = unpack_w4_asym_packed(
        &src.load_linear(
            "model.layers.0.linear_attn.out_proj",
            TensorDType::W4A16G32Asym,
            (128, 128),
        )
        .unwrap(),
    );
    assert_eq!(
        [out_q4[0], out_q4[128], out_q4[256], out_q4[384]],
        [1.0f32, 2.0, 3.0, 4.0]
    );
    assert_eq!(
        [
            out_q4[19 * 512],
            out_q4[19 * 512 + 128],
            out_q4[19 * 512 + 256],
            out_q4[19 * 512 + 384]
        ],
        [1.0f32, 2.0, 3.0, 4.0]
    );

    // 8B. `out_proj` (`blk.1.ssm_out.weight` `Q6_K` -> dequant+untile `Q8_G128`):
    let out_q8 = unpack_q8_packed(
        &src.load_linear(
            "model.layers.1.linear_attn.out_proj",
            TensorDType::Q8_0,
            (128, 128),
        )
        .unwrap(),
    );
    assert!((out_q8[0] - 1.0).abs() < 0.02);
    assert!((out_q8[128] - 2.0).abs() < 0.02);
    assert!((out_q8[256] - 3.0).abs() < 0.03);
    assert!((out_q8[384] - 4.0).abs() < 0.04);

    // Identity check: when `gdn_num_k_heads == gdn_num_v_heads` (`2 == 2`), `gdn_v_untile()` is `None` (no-op).
    let eq_path = dir.path().join("qwen35_nk_eq_nv.gguf");
    GgufBuilder::v3()
        .kv_str("general.architecture", "qwen35")
        .kv_u32("qwen35.block_count", 2)
        .kv_u32("qwen35.embedding_length", 256)
        .kv_u32("qwen35.feed_forward_length", 256)
        .kv_u32("qwen35.full_attention_interval", 2)
        .kv_u32("qwen35.attention.head_count", 2)
        .kv_u32("qwen35.attention.head_count_kv", 1)
        .kv_u32("qwen35.attention.key_length", 256)
        .kv_u32("qwen35.attention.value_length", 256)
        .kv_u32("qwen35.rope.dimension_count", 64)
        .kv_u32("qwen35.ssm.conv_kernel", 4)
        .kv_u32("qwen35.ssm.group_count", 2)
        .kv_u32("qwen35.ssm.state_size", 128)
        .kv_u32("qwen35.ssm.time_step_rank", 2)
        .kv_u32("qwen35.ssm.inner_size", 256)
        .zero_tensor("token_embd.weight", vec![256, 64], GgmlType::Q4_K)
        .write_to(&eq_path);
    let eq_src = CheckpointSource::open(&eq_path).unwrap();
    assert!(eq_src.gguf_arch_meta().unwrap().gdn_v_untile().is_none());
}

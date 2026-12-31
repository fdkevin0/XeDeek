//! Tier-1 integration tests for `nemotron_h` / `nemotron_h_moe` Safetensors & GGUF manifest
//! inspection, `layers_block_type` + `hybrid_override_pattern`, NoPE (`rope_theta == 0.0`),
//! Mamba-2 `A_log` vs GGUF `ssm_a` sign convention, `ssm_conv1d.bias`, single-projection `ReLU^2`
//! NVFP4 / mixed `(MXFP4, Q4_0)` experts, and `K = 1856` dense `Q8_0 -> F16` lossless promotion.

#[path = "gguf_synth/mod.rs"]
mod gguf_synth;

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use gguf_synth::{encode_f32_bytes, encode_mxfp4_block, encode_q4_0_block, GgufBuilder};
use half::f16;
use serde_json::json;
use tempfile::tempdir;
use xedeek_core::{ModelFamily, NemotronHLayerKind, TensorDType};
use xedeek_model_io::{
    detect_model_family, inspect_hf_dir, inspect_model_path, write_safetensors, CheckpointSource,
    GgmlType, GgufArray, GgufValue, MoeQuantMode, PackedExpertBank, PackedLinear,
    SafetensorsOutputTensor,
};

struct OwnedTensor {
    dtype: &'static str,
    shape: Vec<usize>,
    data: Vec<u8>,
}

fn f32_tensor(shape: Vec<usize>, vals: &[f32]) -> OwnedTensor {
    OwnedTensor {
        dtype: "F32",
        shape,
        data: bytemuck::cast_slice(vals).to_vec(),
    }
}

fn f16_zero_tensor(shape: Vec<usize>) -> OwnedTensor {
    let n: usize = shape.iter().product();
    OwnedTensor {
        dtype: "F16",
        shape,
        data: vec![0u8; n * 2],
    }
}

fn add_nvfp4_proj(
    tensors: &mut BTreeMap<String, OwnedTensor>,
    prefix: &str,
    rows: usize,
    cols: usize,
    s2: f32,
) {
    tensors.insert(
        format!("{prefix}.weight"),
        OwnedTensor {
            dtype: "U8",
            shape: vec![rows, cols / 2],
            data: vec![0x21u8; rows * (cols / 2)],
        },
    );
    tensors.insert(
        format!("{prefix}.weight_scale"),
        OwnedTensor {
            dtype: "F8_E4M3",
            shape: vec![rows, cols / 16],
            data: vec![0x38u8; rows * (cols / 16)],
        },
    );
    tensors.insert(
        format!("{prefix}.weight_scale_2"),
        f32_tensor(vec![1], &[s2]),
    );
}

fn add_synth_st_mamba_and_moe(
    tensors: &mut BTreeMap<String, OwnedTensor>,
    hidden: usize,
    moe_inter: usize,
    n_heads: usize,
    d_inner: usize,
    conv_dim: usize,
    in_proj_dim: usize,
) {
    // Layer 0: Mamba-2
    tensors.insert(
        "backbone.layers.0.mixer.in_proj.weight".into(),
        f16_zero_tensor(vec![in_proj_dim, hidden]),
    );
    tensors.insert(
        "backbone.layers.0.mixer.out_proj.weight".into(),
        f16_zero_tensor(vec![hidden, d_inner]),
    );
    let conv_vals: Vec<f32> = (0..conv_dim * 4).map(|i| (i as f32) * 0.001).collect();
    tensors.insert(
        "backbone.layers.0.mixer.conv1d.weight".into(),
        f32_tensor(vec![conv_dim, 1, 4], &conv_vals),
    );
    tensors.insert(
        "backbone.layers.0.mixer.conv1d.bias".into(),
        f32_tensor(vec![conv_dim], &vec![0.1; conv_dim]),
    );
    tensors.insert(
        "backbone.layers.0.mixer.A_log".into(),
        f32_tensor(vec![n_heads], &[0.0, 1.0, -0.5, 0.25]),
    );
    tensors.insert(
        "backbone.layers.0.mixer.D".into(),
        f32_tensor(vec![n_heads], &[1.0; 4]),
    );
    tensors.insert(
        "backbone.layers.0.mixer.dt_bias".into(),
        f32_tensor(vec![n_heads], &[0.5; 4]),
    );
    tensors.insert(
        "backbone.layers.0.mixer.norm.weight".into(),
        f32_tensor(vec![d_inner], &vec![1.0; d_inner]),
    );

    // Layer 1: MoE (NVFP4 single-projection ReLU^2, K=192 not % 128!)
    tensors.insert(
        "backbone.layers.1.mixer.gate.weight".into(),
        f16_zero_tensor(vec![2, hidden]),
    );
    tensors.insert(
        "backbone.layers.1.mixer.gate.e_score_correction_bias".into(),
        f32_tensor(vec![2], &[0.1, -0.1]),
    );
    for e in 0..2 {
        add_nvfp4_proj(
            tensors,
            &format!("backbone.layers.1.mixer.experts.{e}.up_proj"),
            moe_inter,
            hidden,
            0.5 + e as f32,
        );
        add_nvfp4_proj(
            tensors,
            &format!("backbone.layers.1.mixer.experts.{e}.down_proj"),
            hidden,
            moe_inter,
            0.25 + e as f32,
        );
    }
    tensors.insert(
        "backbone.layers.1.mixer.shared_experts.up_proj.weight".into(),
        f16_zero_tensor(vec![256, hidden]),
    );
    tensors.insert(
        "backbone.layers.1.mixer.shared_experts.down_proj.weight".into(),
        f16_zero_tensor(vec![hidden, 256]),
    );
}

const SYNTH_HIDDEN: usize = 128;
const SYNTH_MOE_INTER: usize = 192; // 3 * 64: % 64 == 0, NOT % 128 == 0!
const SYNTH_N_HEADS: usize = 4;
const SYNTH_HEAD_DIM: usize = 32;
const SYNTH_D_INNER: usize = SYNTH_N_HEADS * SYNTH_HEAD_DIM; // 128
const SYNTH_SSM_STATE: usize = 128;
const SYNTH_N_GROUPS: usize = 2;
const SYNTH_CONV_DIM: usize = SYNTH_D_INNER + 2 * SYNTH_N_GROUPS * SYNTH_SSM_STATE; // 640
const SYNTH_IN_PROJ_DIM: usize =
    2 * SYNTH_D_INNER + 2 * SYNTH_N_GROUPS * SYNTH_SSM_STATE + SYNTH_N_HEADS; // 772

fn write_synth_st_config(dir: &Path, use_block_type: bool) {
    let mut cfg = json!({
        "model_type": "nemotron_h",
        "num_hidden_layers": 4,
        "hidden_size": SYNTH_HIDDEN,
        "intermediate_size": SYNTH_MOE_INTER,
        "moe_intermediate_size": SYNTH_MOE_INTER,
        "moe_shared_expert_intermediate_size": 256,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 128,
        "vocab_size": 256,
        "max_position_embeddings": 1048576,
        "layer_norm_epsilon": 1e-5,
        "tie_word_embeddings": false,
        "mamba_num_heads": SYNTH_N_HEADS,
        "mamba_head_dim": SYNTH_HEAD_DIM,
        "ssm_state_size": SYNTH_SSM_STATE,
        "n_groups": SYNTH_N_GROUPS,
        "conv_kernel": 4,
        "use_conv_bias": true,
        "mlp_hidden_act": "relu2",
        "n_routed_experts": 2,
        "num_experts_per_tok": 2,
        "norm_topk_prob": true,
        "routed_scaling_factor": 2.5
    });
    if use_block_type {
        cfg["layers_block_type"] = json!(["mamba", "moe", "attention", "mlp"]);
    } else {
        cfg["hybrid_override_pattern"] = json!("ME*-");
    }
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec(&cfg).expect("serialize config"),
    )
    .expect("write config.json");
}

fn write_synth_nemotron_h_st(dir: &Path, use_block_type: bool) {
    write_synth_st_config(dir, use_block_type);
    let mut tensors = BTreeMap::new();
    tensors.insert(
        "backbone.embeddings.weight".into(),
        f16_zero_tensor(vec![256, SYNTH_HIDDEN]),
    );
    tensors.insert(
        "backbone.norm_f.weight".into(),
        f32_tensor(vec![SYNTH_HIDDEN], &vec![1.0; SYNTH_HIDDEN]),
    );
    tensors.insert(
        "lm_head.weight".into(),
        f16_zero_tensor(vec![256, SYNTH_HIDDEN]),
    );
    for l in 0..4 {
        tensors.insert(
            format!("backbone.layers.{l}.norm.weight"),
            f32_tensor(vec![SYNTH_HIDDEN], &vec![1.0; SYNTH_HIDDEN]),
        );
    }
    add_synth_st_mamba_and_moe(
        &mut tensors,
        SYNTH_HIDDEN,
        SYNTH_MOE_INTER,
        SYNTH_N_HEADS,
        SYNTH_D_INNER,
        SYNTH_CONV_DIM,
        SYNTH_IN_PROJ_DIM,
    );

    // Layer 2: NoPE GQA Attention
    tensors.insert(
        "backbone.layers.2.mixer.q_proj.weight".into(),
        f16_zero_tensor(vec![256, SYNTH_HIDDEN]),
    );
    tensors.insert(
        "backbone.layers.2.mixer.k_proj.weight".into(),
        f16_zero_tensor(vec![128, SYNTH_HIDDEN]),
    );
    tensors.insert(
        "backbone.layers.2.mixer.v_proj.weight".into(),
        f16_zero_tensor(vec![128, SYNTH_HIDDEN]),
    );
    tensors.insert(
        "backbone.layers.2.mixer.o_proj.weight".into(),
        f16_zero_tensor(vec![SYNTH_HIDDEN, 256]),
    );

    // Layer 3: Dense ReLU^2 MLP
    tensors.insert(
        "backbone.layers.3.mixer.up_proj.weight".into(),
        f16_zero_tensor(vec![SYNTH_MOE_INTER, SYNTH_HIDDEN]),
    );
    tensors.insert(
        "backbone.layers.3.mixer.down_proj.weight".into(),
        f16_zero_tensor(vec![SYNTH_HIDDEN, SYNTH_MOE_INTER]),
    );

    let out_map: BTreeMap<String, SafetensorsOutputTensor<'_>> = tensors
        .iter()
        .map(|(k, v)| {
            (
                k.clone(),
                SafetensorsOutputTensor {
                    dtype: v.dtype,
                    shape: v.shape.clone(),
                    data: &v.data,
                },
            )
        })
        .collect();
    write_safetensors(dir.join("model.safetensors"), &out_map, None).expect("write safetensors");
}

fn add_synth_gguf_blocks(
    b: GgufBuilder,
    up_mxfp4: Vec<u8>,
    dn_q4_0: Vec<u8>,
    ssm_a_vals: &[f32; 4],
) -> GgufBuilder {
    let (h, mi, n_heads, d_inner, conv_dim, ind) = (
        SYNTH_HIDDEN as u64,
        SYNTH_MOE_INTER as u64,
        SYNTH_N_HEADS as u64,
        SYNTH_D_INNER as u64,
        SYNTH_CONV_DIM as u64,
        SYNTH_IN_PROJ_DIM as u64,
    );
    let norm_w = encode_f32_bytes(&vec![1.0; h as usize]);
    let sh_up = "blk.1.ffn_up_shexp.weight";
    let b = (0..4).fold(b, |acc, l| {
        acc.tensor(
            format!("blk.{l}.attn_norm.weight"),
            vec![h],
            GgmlType::F32,
            norm_w.clone(),
        )
    });
    b.zero_tensor("blk.0.ssm_in.weight", vec![h, ind], GgmlType::F16)
        .zero_tensor("blk.0.ssm_out.weight", vec![d_inner, h], GgmlType::F16)
        .tensor(
            "blk.0.ssm_conv1d.weight",
            vec![4, conv_dim],
            GgmlType::F32,
            encode_f32_bytes(&vec![0.25; 4 * conv_dim as usize]),
        )
        .tensor(
            "blk.0.ssm_conv1d.bias",
            vec![conv_dim],
            GgmlType::F32,
            encode_f32_bytes(&vec![0.1; conv_dim as usize]),
        )
        .tensor(
            "blk.0.ssm_a",
            vec![1, n_heads],
            GgmlType::F32,
            encode_f32_bytes(ssm_a_vals),
        )
        .tensor(
            "blk.0.ssm_d",
            vec![n_heads],
            GgmlType::F32,
            encode_f32_bytes(&[1.0; 4]),
        )
        .tensor(
            "blk.0.ssm_dt.bias",
            vec![n_heads],
            GgmlType::F32,
            encode_f32_bytes(&[0.5; 4]),
        )
        .tensor(
            "blk.0.ssm_norm.weight",
            vec![d_inner],
            GgmlType::F32,
            encode_f32_bytes(&vec![1.0; d_inner as usize]),
        )
        .zero_tensor("blk.1.ffn_gate_inp.weight", vec![h, 2], GgmlType::F32)
        .tensor(
            "blk.1.exp_probs_b.bias",
            vec![2],
            GgmlType::F32,
            encode_f32_bytes(&[0.1, -0.1]),
        )
        .tensor(
            "blk.1.ffn_up_exps.weight",
            vec![h, mi, 2],
            GgmlType::MXFP4,
            up_mxfp4,
        )
        .tensor(
            "blk.1.ffn_down_exps.weight",
            vec![mi, h, 2],
            GgmlType::Q4_0,
            dn_q4_0,
        )
        .zero_tensor(sh_up, vec![h, 256], GgmlType::F16)
        .zero_tensor("blk.1.ffn_down_shexp.weight", vec![256, h], GgmlType::F16)
        .zero_tensor("blk.2.attn_q.weight", vec![h, 256], GgmlType::F16)
        .zero_tensor("blk.2.attn_k.weight", vec![h, 128], GgmlType::F16)
        .zero_tensor("blk.2.attn_v.weight", vec![h, 128], GgmlType::F16)
        .zero_tensor("blk.2.attn_output.weight", vec![256, h], GgmlType::F16)
        .zero_tensor("blk.3.ffn_up.weight", vec![h, mi], GgmlType::Q8_0)
        // K = 192 (not % 128!) Q8_0 dense projection must auto-promote losslessly to F16!
        .zero_tensor("blk.3.ffn_down.weight", vec![mi, h], GgmlType::Q8_0)
}

fn write_synth_nemotron_h_gguf(path: &Path) {
    let hidden = SYNTH_HIDDEN as u64;
    let moe_inter = SYNTH_MOE_INTER as u64;
    let n_heads = SYNTH_N_HEADS as u64;
    let d_inner = SYNTH_D_INNER as u64;
    let ssm_state = SYNTH_SSM_STATE as u64;
    let n_groups = SYNTH_N_GROUPS as u64;

    let mx_blk = encode_mxfp4_block(127, &[1u8; 32]);
    let up_mxfp4: Vec<u8> = mx_blk
        .iter()
        .copied()
        .cycle()
        .take(2 * (moe_inter as usize) * (hidden as usize / 32) * 17)
        .collect();
    let q4_blk = encode_q4_0_block(f16::from_f32(0.25), &[9u8; 32]);
    let dn_q4_0: Vec<u8> = q4_blk
        .iter()
        .copied()
        .cycle()
        .take(2 * (hidden as usize) * (moe_inter as usize / 32) * 18)
        .collect();

    // Pre-negated ssm_a [1, 4] (GGUF stores -exp(A_log) < 0 directly!)
    let ssm_a_vals = [
        -1.0f32,
        -std::f32::consts::E,
        -(-0.5f32).exp(),
        -(0.25f32).exp(),
    ];

    let mi32 = moe_inter as u32;
    // 5 total blocks with nextn_predict_layers=1 -> 4 active blocks: M, E, *, -
    let b = GgufBuilder::v3()
        .kv_str("general.architecture", "nemotron_h_moe")
        .kv_u32("nemotron_h_moe.block_count", 5)
        .kv_u32("nemotron_h_moe.nextn_predict_layers", 1)
        .kv_u32("nemotron_h_moe.embedding_length", hidden as u32)
        .kv_u32("nemotron_h_moe.attention.head_count", 2)
        .kv(
            "nemotron_h_moe.attention.head_count_kv",
            GgufValue::Array(GgufArray::I32(vec![0, 0, 1, 0, 0])),
        )
        .kv_u32("nemotron_h_moe.attention.key_length", 128)
        .kv_u32("nemotron_h_moe.attention.value_length", 128)
        .kv_u32("nemotron_h_moe.rope.dimension_count", 84) // unused llama.cpp default!
        .kv_f32("nemotron_h_moe.attention.layer_norm_rms_epsilon", 1e-5)
        .kv(
            "nemotron_h_moe.feed_forward_length",
            GgufValue::Array(GgufArray::I32(vec![
                0,
                moe_inter as i32,
                0,
                moe_inter as i32,
                0,
            ])),
        )
        .kv_u32("nemotron_h_moe.expert_feed_forward_length", mi32)
        .kv_u32("nemotron_h_moe.expert_shared_feed_forward_length", 256)
        .kv_u32("nemotron_h_moe.expert_count", 2)
        .kv_u32("nemotron_h_moe.expert_used_count", 2)
        .kv_u32("nemotron_h_moe.expert_gating_func", 2)
        .kv_f32("nemotron_h_moe.expert_weights_scale", 2.5)
        .kv_bool("nemotron_h_moe.expert_weights_norm", true)
        .kv_u32("nemotron_h_moe.ssm.conv_kernel", 4)
        .kv_u32("nemotron_h_moe.ssm.state_size", ssm_state as u32)
        .kv_u32("nemotron_h_moe.ssm.group_count", n_groups as u32)
        .kv_u32("nemotron_h_moe.ssm.inner_size", d_inner as u32)
        .kv_u32("nemotron_h_moe.ssm.time_step_rank", n_heads as u32)
        .zero_tensor("token_embd.weight", vec![hidden, 256], GgmlType::F16)
        .zero_tensor("output.weight", vec![hidden, 256], GgmlType::F16)
        .tensor(
            "output_norm.weight",
            vec![hidden],
            GgmlType::F32,
            encode_f32_bytes(&vec![1.0; hidden as usize]),
        );
    add_synth_gguf_blocks(b, up_mxfp4, dn_q4_0, &ssm_a_vals).write_to(path);
}

#[test]
fn nemotron_h_safetensors_block_type_and_pattern_load_nvfp4_relu2_and_a_neg() {
    assert_eq!(
        detect_model_family(&json!({ "model_type": "nemotron_h" })).unwrap(),
        ModelFamily::NemotronH
    );

    let d1 = tempdir().unwrap();
    write_synth_nemotron_h_st(d1.path(), true);
    let m1 = inspect_hf_dir(d1.path()).unwrap();
    assert_eq!(m1.family, ModelFamily::NemotronH);
    assert_eq!(m1.layer_prefix, "backbone.layers.");
    assert_eq!(m1.config.rope_theta, 0.0);
    assert_eq!(m1.config.num_full_attn_layers(), 1);
    assert!(m1.config.moe.mlp_use_relu2);
    assert!(m1.config.moe.router_use_sigmoid);
    assert_eq!(m1.config.moe.routed_scaling_factor, 2.5);
    assert_eq!(m1.gu_dtype, TensorDType::Nvfp4G16);
    assert_eq!(m1.dn_dtype, TensorDType::Nvfp4G16);
    assert_eq!(
        &m1.config.mixer.mamba2.pattern[..4],
        &[
            NemotronHLayerKind::Mamba,
            NemotronHLayerKind::Moe,
            NemotronHLayerKind::Attention,
            NemotronHLayerKind::Mlp,
        ]
    );

    let src = CheckpointSource::open(d1.path()).unwrap();
    let a_neg = src
        .load_mamba2_a_neg_f32("backbone.layers.0.mixer.A_log", 4)
        .unwrap();
    assert!((a_neg[0] + 1.0).abs() < 1e-6);
    assert!((a_neg[1] + std::f32::consts::E).abs() < 1e-5);
    assert!((a_neg[2] + (-0.5f32).exp()).abs() < 1e-6);

    let conv = src
        .load_conv1d_tap_major_f32("backbone.layers.0.mixer.conv1d.weight", 640, 4)
        .unwrap();
    assert_eq!(conv.len(), 4 * 640);
    assert!((conv[640] - 0.001).abs() < 1e-6);

    let (up_b, dn_b) = src
        .load_relu2_moe_experts_layer(
            "backbone.layers.",
            1,
            2,
            192,
            128,
            MoeQuantMode::W4a16G128,
            (128, 128),
        )
        .unwrap();
    assert_eq!(up_b.dtype(), TensorDType::Nvfp4G16);
    assert_eq!(dn_b.dtype(), TensorDType::Nvfp4G16);
    assert_eq!(up_b.global_scales(), &[0.5, 1.5]);
    assert_eq!(dn_b.global_scales(), &[0.25, 1.25]);

    // Also verify legacy hybrid_override_pattern string yields identical config.
    let d2 = tempdir().unwrap();
    write_synth_nemotron_h_st(d2.path(), false);
    let m2 = inspect_hf_dir(d2.path()).unwrap();
    assert_eq!(m2.config, m1.config);
}

#[test]
fn nemotron_h_moe_gguf_inspects_pattern_preserves_ssm_a_sign_and_loads_mixed_mxfp4_q4() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("nemotron_h_moe.gguf");
    write_synth_nemotron_h_gguf(&path);

    let man = inspect_model_path(&path).unwrap();
    assert_eq!(man.family, ModelFamily::NemotronH);
    assert_eq!(man.config.num_hidden_layers, 4);
    assert_eq!(man.config.rope_theta, 0.0);
    assert_eq!(man.config.num_full_attn_layers(), 1);
    assert_eq!(man.config.moe.shared_inter, 256);
    assert_eq!(
        man.moe_layer_dtypes(1),
        (TensorDType::Mxfp4G32, TensorDType::W4A16G32Asym)
    );
    assert_eq!(
        &man.config.mixer.mamba2.pattern[..4],
        &[
            NemotronHLayerKind::Mamba,
            NemotronHLayerKind::Moe,
            NemotronHLayerKind::Attention,
            NemotronHLayerKind::Mlp,
        ]
    );

    let src = CheckpointSource::open(&path).unwrap();
    // GGUF ssm_a is ALREADY -exp(A_log) < 0: must load directly without negating/exp!
    let a_neg = src
        .load_mamba2_a_neg_f32("model.layers.0.mixer.A_log", 4)
        .unwrap();
    assert!((a_neg[0] + 1.0).abs() < 1e-6);
    assert!((a_neg[1] + std::f32::consts::E).abs() < 1e-5);

    // Mixed (MXFP4, Q4_0) single-projection ReLU^2 experts load cleanly at K = 192.
    let (up_b, dn_b) = src
        .load_relu2_moe_experts_layer(
            "model.layers.",
            1,
            2,
            192,
            128,
            MoeQuantMode::W4a16G32Asym,
            (128, 128),
        )
        .unwrap();
    assert!(matches!(
        up_b,
        PackedExpertBank::LowBit {
            dtype: TensorDType::Mxfp4G32,
            num_experts: 2,
            rows_per_expert: 192,
            cols: 128,
            ..
        }
    ));
    assert!(matches!(
        dn_b,
        PackedExpertBank::W4a16G32Asym {
            num_experts: 2,
            rows_per_expert: 128,
            cols: 192,
            ..
        }
    ));

    // Dense down_proj with K = 192 (not % 128!) Q8_0 promotes losslessly to F16!
    assert_eq!(
        src.probe_linear_dtype("model.layers.3.mixer.down_proj", TensorDType::F16)
            .unwrap(),
        TensorDType::F16
    );
    let dn_lin = src
        .load_linear(
            "model.layers.3.mixer.down_proj",
            TensorDType::F16,
            (128, 128),
        )
        .unwrap();
    assert!(matches!(
        dn_lin,
        PackedLinear::F16 {
            rows: 128,
            cols: 192,
            ..
        }
    ));
}

//! Offline Safetensors, Sniffer, and GGUF contract tests for `openbmb/MiniCPM5-15B-A2.5B`
//! (`minicpm5_moe`: gated GQA-128 + leading dense MLP + sigmoid `noaux_tc` MoE + shared expert).

mod gguf_synth;

use std::collections::BTreeMap;

use bytemuck::cast_slice;
use half::f16;
use serde_json::json;
use xedeek_core::arch::{ChannelMixerSpec, TokenMixerSpec};
use xedeek_core::{AttnGateType, ModelFamily, TensorDType};
use xedeek_model_io::sniffer::ModelSniffer;
use xedeek_model_io::{
    detect_model_family, inspect_gguf, inspect_hf_dir, write_safetensors, CheckpointSource,
    GgmlType, GgufLoader, PackedLinear, SafetensorsOutputTensor,
};

use gguf_synth::GgufBuilder;

fn f16_bytes(vals: &[f32]) -> Vec<u8> {
    let bits: Vec<u16> = vals.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
    cast_slice::<u16, u8>(&bits).to_vec()
}

fn build_interleaved_q_gate_f16(n_heads: usize, head_dim: usize, hidden: usize) -> Vec<u8> {
    let mut vals = Vec::with_capacity(2 * n_heads * head_dim * hidden);
    for h in 0..n_heads {
        vals.resize(vals.len() + head_dim * hidden, (h + 1) as f32);
        vals.resize(vals.len() + head_dim * hidden, -((h + 1) as f32));
    }
    f16_bytes(&vals)
}

fn expect_f16_weights(pk: PackedLinear) -> (usize, usize, Vec<u8>) {
    match pk {
        PackedLinear::F16 {
            rows,
            cols,
            weights,
        } => (rows, cols, weights),
        other => panic!("expected F16 PackedLinear, got {other:?}"),
    }
}

fn minicpm5_test_config() -> serde_json::Value {
    json!({
        "architectures": ["MiniCPM5MoEForCausalLM"],
        "model_type": "minicpm5_moe",
        "num_hidden_layers": 2,
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "vocab_size": 256,
        "max_position_embeddings": 524288,
        "rms_norm_eps": 1e-6,
        "rope_theta": 5000000.0,
        "tie_word_embeddings": false,
        "moe_intermediate_size": 256,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "first_k_dense_replace": 1,
        "routed_scaling_factor": 3.66,
        "use_gated_attention": true
    })
}

fn write_minicpm5_safetensors_dir(cfg: &serde_json::Value) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_vec(cfg).expect("json"),
    )
    .expect("write config");

    let (h, q_dim, kv_dim, dense_i, moe_i, ne, vocab) = (256usize, 512, 256, 512, 256, 4, 256);
    let q_gate = build_interleaved_q_gate_f16(4, 128, h);
    let eb = cast_slice::<f32, u8>(&[0.1f32, -0.2, 0.3, -0.4]).to_vec();
    let z = vec![0u8; dense_i.max(vocab).max(q_dim) * h * 2];

    let mut tensors: BTreeMap<String, SafetensorsOutputTensor<'_>> = BTreeMap::new();
    let mut add_z = |name: String, shape: Vec<usize>| {
        let n: usize = shape.iter().product();
        tensors.insert(
            name,
            SafetensorsOutputTensor {
                dtype: "F16",
                shape,
                data: &z[..n * 2],
            },
        );
    };
    for (name, shape) in [
        ("model.embed_tokens.weight", vec![vocab, h]),
        ("lm_head.weight", vec![vocab, h]),
        ("model.norm.weight", vec![h]),
        ("model.layers.0.mlp.gate_proj.weight", vec![dense_i, h]),
        ("model.layers.0.mlp.up_proj.weight", vec![dense_i, h]),
        ("model.layers.0.mlp.down_proj.weight", vec![h, dense_i]),
        ("model.layers.1.mlp.gate.weight", vec![ne, h]),
        (
            "model.layers.1.mlp.shared_experts.gate_proj.weight",
            vec![moe_i, h],
        ),
        (
            "model.layers.1.mlp.shared_experts.up_proj.weight",
            vec![moe_i, h],
        ),
        (
            "model.layers.1.mlp.shared_experts.down_proj.weight",
            vec![h, moe_i],
        ),
    ] {
        add_z(name.into(), shape);
    }
    for l in 0..2usize {
        for (suffix, shape) in [
            ("input_layernorm.weight", vec![h]),
            ("post_attention_layernorm.weight", vec![h]),
            ("self_attn.k_proj.weight", vec![kv_dim, h]),
            ("self_attn.v_proj.weight", vec![kv_dim, h]),
            ("self_attn.o_proj.weight", vec![h, q_dim]),
        ] {
            add_z(format!("model.layers.{l}.{suffix}"), shape);
        }
    }
    for e in 0..ne {
        for (proj, shape) in [
            ("gate_proj", vec![moe_i, h]),
            ("up_proj", vec![moe_i, h]),
            ("down_proj", vec![h, moe_i]),
        ] {
            add_z(
                format!("model.layers.1.mlp.experts.{e}.{proj}.weight"),
                shape,
            );
        }
    }
    for l in 0..2usize {
        tensors.insert(
            format!("model.layers.{l}.self_attn.q_proj.weight"),
            SafetensorsOutputTensor {
                dtype: "F16",
                shape: vec![2 * q_dim, h],
                data: &q_gate,
            },
        );
    }
    tensors.insert(
        "model.layers.1.mlp.gate.e_score_correction_bias".into(),
        SafetensorsOutputTensor {
            dtype: "F32",
            shape: vec![ne],
            data: &eb,
        },
    );
    write_safetensors(dir.path().join("model.safetensors"), &tensors, None).expect("write st");
    dir
}

fn write_minicpm5_gguf(path: &std::path::Path) {
    let (h, q_dim, kv_dim, dense_i, moe_i, ne, vocab) = (256u64, 512, 256, 512, 256, 4, 256);
    let q_f16 = f16_bytes(&vec![1.5f32; (q_dim * h) as usize]);
    let g_f16 = f16_bytes(&vec![-2.5f32; (q_dim * h) as usize]);
    let eb = cast_slice::<f32, u8>(&[0.25f32, -0.5, 0.75, -1.0]).to_vec();
    let mut b = GgufBuilder::v3()
        .kv_str("general.architecture", "minicpm5_moe")
        .kv_u32("minicpm5_moe.block_count", 2)
        .kv_u32("minicpm5_moe.context_length", 524_288)
        .kv_u32("minicpm5_moe.embedding_length", h as u32)
        .kv_u32("minicpm5_moe.feed_forward_length", dense_i as u32)
        .kv_u32("minicpm5_moe.attention.head_count", 4)
        .kv_u32("minicpm5_moe.attention.head_count_kv", 2)
        .kv_u32("minicpm5_moe.attention.key_length", 128)
        .kv_u32("minicpm5_moe.attention.value_length", 128)
        .kv_u32("minicpm5_moe.rope.dimension_count", 128)
        .kv_f32("minicpm5_moe.rope.freq_base", 5_000_000.0)
        .kv_f32("minicpm5_moe.attention.layer_norm_rms_epsilon", 1e-6)
        .kv_u32("minicpm5_moe.expert_count", ne as u32)
        .kv_u32("minicpm5_moe.expert_used_count", 2)
        .kv_u32("minicpm5_moe.expert_shared_count", 1)
        .kv_u32("minicpm5_moe.expert_feed_forward_length", moe_i as u32)
        .kv_u32("minicpm5_moe.leading_dense_block_count", 1)
        .kv_bool("minicpm5_moe.expert_weights_norm", true)
        .kv_f32("minicpm5_moe.expert_weights_scale", 3.66)
        .kv_u32("minicpm5_moe.expert_gating_func", 2)
        .zero_tensor("token_embd.weight", vec![h, vocab], GgmlType::F16)
        .zero_tensor("output.weight", vec![h, vocab], GgmlType::F16)
        .zero_tensor("output_norm.weight", vec![h], GgmlType::F32);
    for l in 0..2u32 {
        b = b
            .zero_tensor(format!("blk.{l}.attn_norm.weight"), vec![h], GgmlType::F32)
            .zero_tensor(format!("blk.{l}.ffn_norm.weight"), vec![h], GgmlType::F32)
            .tensor(
                format!("blk.{l}.attn_q.weight"),
                vec![h, q_dim],
                GgmlType::F16,
                q_f16.clone(),
            )
            .tensor(
                format!("blk.{l}.attn_gate.weight"),
                vec![h, q_dim],
                GgmlType::F16,
                g_f16.clone(),
            )
            .zero_tensor(
                format!("blk.{l}.attn_k.weight"),
                vec![h, kv_dim],
                GgmlType::F16,
            )
            .zero_tensor(
                format!("blk.{l}.attn_v.weight"),
                vec![h, kv_dim],
                GgmlType::F16,
            )
            .zero_tensor(
                format!("blk.{l}.attn_output.weight"),
                vec![q_dim, h],
                GgmlType::F16,
            );
    }
    b.zero_tensor("blk.0.ffn_gate.weight", vec![h, dense_i], GgmlType::F16)
        .zero_tensor("blk.0.ffn_up.weight", vec![h, dense_i], GgmlType::F16)
        .zero_tensor("blk.0.ffn_down.weight", vec![dense_i, h], GgmlType::F16)
        .zero_tensor("blk.1.ffn_gate_inp.weight", vec![h, ne], GgmlType::F32)
        .tensor("blk.1.exp_probs_b.bias", vec![ne], GgmlType::F32, eb)
        .zero_tensor(
            "blk.1.ffn_gate_exps.weight",
            vec![h, moe_i, ne],
            GgmlType::Q4_K,
        )
        .zero_tensor(
            "blk.1.ffn_up_exps.weight",
            vec![h, moe_i, ne],
            GgmlType::Q4_K,
        )
        .zero_tensor(
            "blk.1.ffn_down_exps.weight",
            vec![moe_i, h, ne],
            GgmlType::Q4_K,
        )
        .zero_tensor("blk.1.ffn_gate_shexp.weight", vec![h, moe_i], GgmlType::F16)
        .zero_tensor("blk.1.ffn_up_shexp.weight", vec![h, moe_i], GgmlType::F16)
        .zero_tensor("blk.1.ffn_down_shexp.weight", vec![moe_i, h], GgmlType::F16)
        .write_to(path);
}

#[test]
fn minicpm5_safetensors_manifest_sniff_and_q_gate_deinterleave() {
    let cfg = minicpm5_test_config();
    assert_eq!(detect_model_family(&cfg).unwrap(), ModelFamily::HybridMoe);

    let dir = write_minicpm5_safetensors_dir(&cfg);
    let m = inspect_hf_dir(dir.path()).expect("inspect minicpm5_moe");
    assert_eq!(m.family, ModelFamily::HybridMoe);
    assert!(!m.config.mixer.has_qk_norm);
    assert_eq!(m.config.mixer.attn_gate_type, AttnGateType::Sigmoid);
    assert_eq!(m.config.rope_theta, 5_000_000.0);
    assert_eq!(m.config.max_position_embeddings, 524_288);
    assert_eq!(
        (
            m.config.intermediate_size,
            m.config.moe.first_k_dense_replace,
            m.config.moe.num_experts,
            m.config.moe.num_experts_per_tok,
            m.config.moe.moe_intermediate_size,
            m.config.moe.num_shared_experts,
            m.config.moe.shared_inter,
            m.config.moe.router_use_sigmoid,
        ),
        (512, 1, 4, 2, 256, 1, 256, true)
    );
    assert!((m.config.moe.routed_scaling_factor - 3.66).abs() < 1e-6);

    let sniffed = ModelSniffer::sniff_dir(dir.path()).expect("sniff minicpm5_moe");
    assert!(!sniffed.plan.dims.norm_add_one);
    assert!(matches!(
        sniffed.plan.layers[0].token_mixer,
        TokenMixerSpec::Gqa {
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 128,
            qk_norm: false,
            output_gate: AttnGateType::Sigmoid,
            interleaved_q_gate: true,
            ..
        }
    ));
    assert_eq!(
        sniffed.plan.layers[0].channel_mixer,
        ChannelMixerSpec::DenseMlp {
            intermediate_size: 512,
            bias: false,
        }
    );
    assert_eq!(
        sniffed.plan.layers[1].channel_mixer,
        ChannelMixerSpec::SparseMoe {
            num_experts: 4,
            top_k: 2,
            moe_intermediate_size: 256,
            gu_dtype: TensorDType::W4A16G128,
            dn_dtype: TensorDType::W4A16G128,
            norm_topk_prob: true,
            route_scale: 1.0,
            router_use_sigmoid: true,
            n_group: 1,
            topk_group: 1,
            routed_scaling_factor: 3.66,
            shared_inter: 256,
            swiglu_gate_cap: 0.0,
            swiglu_up_cap: 0.0,
            tied_expert_layer: None,
        }
    );

    // Verify per-head [Q_h, Gate_h] de-interleaving preserves exact head values.
    let src = CheckpointSource::open(dir.path()).expect("open st");
    let (q_pk, g_pk) = src
        .load_deinterleaved_q_gate(
            "model.layers.0.self_attn.q_proj",
            4,
            128,
            256,
            TensorDType::F16,
            TensorDType::F16,
        )
        .expect("deinterleave q_gate");
    let (qr, qc, qd) = expect_f16_weights(q_pk);
    let (gr, gc, gd) = expect_f16_weights(g_pk);
    let (q_u16, g_u16): (&[u16], &[u16]) = (cast_slice(&qd), cast_slice(&gd));
    assert_eq!((qr, qc, gr, gc), (512, 256, 512, 256));
    assert_eq!(f16::from_bits(q_u16[0]).to_f32(), 1.0);
    assert_eq!(f16::from_bits(q_u16[128 * 256]).to_f32(), 2.0);
    assert_eq!(f16::from_bits(g_u16[0]).to_f32(), -1.0);
    assert_eq!(f16::from_bits(g_u16[128 * 256]).to_f32(), -2.0);

    // Explicitly reject `use_gated_attention = false` matching upstream MiniCPM5MoeConfig.
    let mut bad_cfg = cfg;
    bad_cfg["use_gated_attention"] = json!(false);
    let bad_dir = write_minicpm5_safetensors_dir(&bad_cfg);
    assert!(inspect_hf_dir(bad_dir.path()).is_err());
}

#[test]
fn minicpm5_gguf_manifest_and_presplit_attn_gate_loading() {
    let dir = tempfile::tempdir().expect("tempdir");
    let gguf_path = dir.path().join("minicpm5_test.gguf");
    write_minicpm5_gguf(&gguf_path);

    let loader = GgufLoader::open(&gguf_path).expect("open gguf");
    let man = inspect_gguf(&loader, &gguf_path).expect("inspect minicpm5 gguf");
    assert_eq!(man.family, ModelFamily::HybridMoe);
    assert!(!man.config.mixer.has_qk_norm);
    assert_eq!(man.config.mixer.attn_gate_type, AttnGateType::Sigmoid);
    assert_eq!(
        (
            man.config.intermediate_size,
            man.config.moe.first_k_dense_replace,
            man.config.moe.num_experts,
            man.config.moe.num_experts_per_tok,
            man.config.moe.moe_intermediate_size,
            man.config.moe.num_shared_experts,
            man.config.moe.shared_inter,
            man.config.moe.router_use_sigmoid,
        ),
        (512, 1, 4, 2, 256, 1, 256, true)
    );
    assert!((man.config.moe.routed_scaling_factor - 3.66).abs() < 1e-5);
    assert_eq!(man.gu_dtype, TensorDType::W4A16G32Asym);
    assert_eq!(man.dn_dtype, TensorDType::W4A16G32Asym);

    let src = CheckpointSource::open(&gguf_path).expect("open minicpm5 gguf");
    assert!(src.has("model.layers.0.self_attn.attn_gate.weight"));
    let (q_pk, g_pk) = src
        .load_deinterleaved_q_gate(
            "model.layers.0.self_attn.q_proj",
            4,
            128,
            256,
            TensorDType::Q8_0,
            TensorDType::Q8_0,
        )
        .expect("load presplit gguf q+gate");
    assert_eq!(
        (q_pk.rows(), q_pk.cols(), g_pk.rows(), g_pk.cols()),
        (512, 256, 512, 256)
    );
    let eb = src
        .load_norm_f32("model.layers.1.mlp.gate.e_score_correction_bias", false)
        .expect("load e_score_correction_bias");
    assert_eq!(eb, vec![0.25, -0.5, 0.75, -1.0]);
}

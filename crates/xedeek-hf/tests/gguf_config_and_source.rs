//! Tier-1 integration tests for `gguf::config`, `CheckpointSource`, intra-layer mixed-precision
//! join rules, QKV bias promotion, unsupported bias rejection, RoPE un-permutation, multi-layer
//! MoE `ExpertQuant` scanning, `gpt-oss` non-interleaved `MXFP4` + `K`-padding, and N-padded `lm_head`.

mod gguf_synth;

use gguf_synth::{
    encode_f32_bytes, encode_mxfp4_block, encode_q4_0_block, encode_q4_k_block, encode_q6_k_block,
    GgufBuilder,
};
use half::f16;
use xedeek_core::quant::mxfp4::dequantize_unpack_mxfp4_g32;
use xedeek_core::quant::q8::dequantize_unpack_q8_g128;
use xedeek_core::quant::w4a16_g32_asym::dequantize_unpack_w4a16_g32_asym;
use xedeek_core::{ModelFamily, TensorDType};
use xedeek_hf::{
    dir_has_embedded_mtp, dir_has_vision_weights, estimate_draft_vram_reserve_bytes,
    has_available_draft, inspect_model_path, is_supported_model_path, CheckpointSource, GgmlType,
    HfError, MoeQuantMode, PackedExpertBank, PackedLinear,
};

fn base_dense_gguf(arch: &str, vocab: u64) -> GgufBuilder {
    GgufBuilder::v3()
        .kv_str("general.architecture", arch)
        .kv_u32(format!("{arch}.block_count"), 1)
        .kv_u32(format!("{arch}.embedding_length"), 256)
        .kv_u32(format!("{arch}.feed_forward_length"), 256)
        .kv_u32(format!("{arch}.attention.head_count"), 2)
        .kv_u32(format!("{arch}.attention.head_count_kv"), 2)
        .kv_u32(format!("{arch}.attention.key_length"), 128)
        .kv_u32(format!("{arch}.attention.value_length"), 128)
        .kv_f32(format!("{arch}.rope.freq_base"), 1_000_000.0)
        .kv_f32(format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-6)
        .zero_tensor("token_embd.weight", vec![256, vocab], GgmlType::Q4_K)
        .tensor(
            "output_norm.weight",
            vec![256],
            GgmlType::F32,
            encode_f32_bytes(&[1.0f32; 256]),
        )
        .tensor(
            "blk.0.attn_norm.weight",
            vec![256],
            GgmlType::F32,
            encode_f32_bytes(&[1.25f32; 256]),
        )
        .tensor(
            "blk.0.ffn_norm.weight",
            vec![256],
            GgmlType::F32,
            encode_f32_bytes(&[0.75f32; 256]),
        )
}

#[test]
fn qwen3_mixed_q4k_q6k_joins_to_q8_and_unaligned_vocab_locks_active_lm_head_vocab() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("qwen3_mixed.gguf");

    // `vocab = 65` (unaligned) -> `lm_head` pads N to 128 (multiple of 64) while `active_lm_head_vocab = 65`!
    let mut emb_bytes = Vec::with_capacity(65 * 144);
    let sc = [2u8; 8];
    let mn = [1u8; 8];
    let u256 = [5u8; 256];
    for _ in 0..65 {
        emb_bytes.extend_from_slice(&encode_q4_k_block(
            f16::from_f32(0.5),
            f16::from_f32(0.25),
            sc,
            mn,
            &u256,
        ));
    }

    // Q and K are `Q4_K`, V is `Q6_K` -> fused QKV MUST join to `Q8_0`!
    // Gate is `Q4_K`, Up is `Q6_K` -> fused Gate+Up MUST join to sequential `Q8_0`!
    let mut up_q6 = Vec::with_capacity(256 * 210);
    let q6_blk = encode_q6_k_block(f16::from_f32(0.5), &[2i8; 16], &[4i8; 256]);
    for _ in 0..256 {
        up_q6.extend_from_slice(&q6_blk);
    }

    GgufBuilder::v3()
        .kv_str("general.architecture", "qwen3")
        .kv_u32("qwen3.block_count", 1)
        .kv_u32("qwen3.embedding_length", 256)
        .kv_u32("qwen3.feed_forward_length", 256)
        .kv_u32("qwen3.attention.head_count", 2)
        .kv_u32("qwen3.attention.head_count_kv", 2)
        .kv_u32("qwen3.attention.key_length", 128)
        .kv_u32("qwen3.attention.value_length", 128)
        .tensor(
            "token_embd.weight",
            vec![256, 65],
            GgmlType::Q4_K,
            emb_bytes,
        )
        .tensor(
            "output_norm.weight",
            vec![256],
            GgmlType::F32,
            encode_f32_bytes(&[1.0; 256]),
        )
        .tensor(
            "blk.0.attn_norm.weight",
            vec![256],
            GgmlType::F32,
            encode_f32_bytes(&[1.5; 256]),
        )
        .tensor(
            "blk.0.attn_q_norm.weight",
            vec![128],
            GgmlType::F32,
            encode_f32_bytes(&[1.0; 128]),
        )
        .tensor(
            "blk.0.attn_k_norm.weight",
            vec![128],
            GgmlType::F32,
            encode_f32_bytes(&[1.0; 128]),
        )
        .zero_tensor("blk.0.attn_q.weight", vec![256, 256], GgmlType::Q4_K)
        .zero_tensor("blk.0.attn_k.weight", vec![256, 256], GgmlType::Q4_K)
        .zero_tensor("blk.0.attn_v.weight", vec![256, 256], GgmlType::Q6_K)
        .zero_tensor("blk.0.attn_output.weight", vec![256, 256], GgmlType::Q4_K)
        .tensor(
            "blk.0.ffn_norm.weight",
            vec![256],
            GgmlType::F32,
            encode_f32_bytes(&[1.0; 256]),
        )
        .zero_tensor("blk.0.ffn_gate.weight", vec![256, 256], GgmlType::Q4_K)
        .tensor("blk.0.ffn_up.weight", vec![256, 256], GgmlType::Q6_K, up_q6)
        .zero_tensor("blk.0.ffn_down.weight", vec![256, 256], GgmlType::Q4_K)
        .write_to(&path);

    assert!(is_supported_model_path(&path));
    assert!(is_supported_model_path(dir.path()));
    assert!(!has_available_draft(&path, None));
    assert_eq!(estimate_draft_vram_reserve_bytes(&path, None), 0);
    assert!(!dir_has_vision_weights(&path));
    assert!(!dir_has_embedded_mtp(&path));

    let manifest = inspect_model_path(&path).unwrap();
    assert_eq!(manifest.family, ModelFamily::Qwen3Dense);
    assert!(manifest.config.tie_word_embeddings);
    assert!(manifest.config.mixer.has_qk_norm);
    assert!(!manifest.config.mixer.attn_bias.has_qkv());
    assert_eq!(manifest.config.vocab_size, 65);
    assert_eq!(manifest.config.active_lm_head_vocab, 65);
    assert_eq!(manifest.lm_head_dtype, TensorDType::W4A16G32Asym);

    let src = CheckpointSource::open(&path).unwrap();
    assert!(src.is_gguf());
    // GGUF norms ignore `hf_zero_centered = true` (`+1.0` already folded).
    let anorm = src
        .load_norm_f32("model.layers.0.input_layernorm.weight", true)
        .unwrap();
    assert_eq!(anorm[0], 1.5);

    assert_eq!(
        src.probe_qkv_dtype(
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.self_attn.k_proj",
            "model.layers.0.self_attn.v_proj",
            TensorDType::W4A16G32Asym,
        )
        .unwrap(),
        TensorDType::Q8_0
    );
    let qkv = src
        .load_fused_qkv(
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.self_attn.k_proj",
            "model.layers.0.self_attn.v_proj",
            TensorDType::W4A16G32Asym,
            (128, 128),
        )
        .unwrap();
    assert_eq!(qkv.dtype(), TensorDType::Q8_0);
    assert_eq!((qkv.rows(), qkv.cols()), (768, 256));

    // Sequential `[gate (0..256), up (256..512)]` layout for `Q8_0` `gate_up`.
    let gu = src
        .load_fused_gate_up(
            "model.layers.0.mlp.gate_proj",
            "model.layers.0.mlp.up_proj",
            TensorDType::W4A16G32Asym,
            (128, 128),
        )
        .unwrap();
    let PackedLinear::Q8 {
        rows: gu_r,
        cols: gu_c,
        qw: gu_qw,
        sc: gu_sc,
    } = gu
    else {
        panic!("expected Q8 gate_up");
    };
    assert_eq!((gu_r, gu_c), (512, 256));
    let gu_f32 = dequantize_unpack_q8_g128(&gu_qw, &gu_sc, 512, 256).unwrap();
    assert!(gu_f32[..256 * 256].iter().all(|&v| v == 0.0));
    assert!(gu_f32[256 * 256..].iter().all(|&v| (v - 4.0).abs() < 0.05));

    // Single `Q4_K` projection stays `W4A16G32Asym`.
    let o_proj = src
        .load_linear(
            "model.layers.0.self_attn.o_proj",
            TensorDType::W4A16G32Asym,
            (128, 128),
        )
        .unwrap();
    assert_eq!(o_proj.dtype(), TensorDType::W4A16G32Asym);

    // Tied `lm_head` pads `65 -> 128` rows; rows `0..65` match `token_embd`, rows `65..128` are `0.0`.
    let lm = src
        .load_lm_head(true, manifest.lm_head_dtype, (128, 128), None)
        .unwrap();
    let PackedLinear::W4a16G32Asym {
        rows: lm_r,
        cols: lm_c,
        qw: lm_qw,
        sc: lm_sm,
    } = lm
    else {
        panic!("expected W4a16G32Asym lm_head");
    };
    assert_eq!((lm_r, lm_c), (128, 256));
    let lm_f32 = dequantize_unpack_w4a16_g32_asym(&lm_qw, &lm_sm, 128, 256).unwrap();
    assert!((lm_f32[64 * 256] - 4.75).abs() < 1e-4);
    assert!(lm_f32[65 * 256..].iter().all(|&v| v == 0.0));
}

#[test]
fn qwen2_qkv_bias_promotes_to_q8_and_unsupported_biases_are_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let ok_path = dir.path().join("qwen2_bias.gguf");

    base_dense_gguf("qwen2", 128)
        .zero_tensor("blk.0.attn_q.weight", vec![256, 256], GgmlType::Q4_K)
        .zero_tensor("blk.0.attn_k.weight", vec![256, 256], GgmlType::Q4_K)
        .zero_tensor("blk.0.attn_v.weight", vec![256, 256], GgmlType::Q4_K)
        .tensor(
            "blk.0.attn_q.bias",
            vec![256],
            GgmlType::F32,
            encode_f32_bytes(&[0.5f32; 256]),
        )
        .tensor(
            "blk.0.attn_k.bias",
            vec![256],
            GgmlType::F32,
            encode_f32_bytes(&[-0.25f32; 256]),
        )
        .tensor(
            "blk.0.attn_v.bias",
            vec![256],
            GgmlType::F32,
            encode_f32_bytes(&[1.0f32; 256]),
        )
        .zero_tensor("blk.0.attn_output.weight", vec![256, 256], GgmlType::Q4_K)
        .zero_tensor("blk.0.ffn_gate.weight", vec![256, 256], GgmlType::Q4_K)
        .zero_tensor("blk.0.ffn_up.weight", vec![256, 256], GgmlType::Q4_K)
        .zero_tensor("blk.0.ffn_down.weight", vec![256, 256], GgmlType::Q4_K)
        .write_to(&ok_path);

    let manifest = inspect_model_path(&ok_path).unwrap();
    assert!(manifest.config.mixer.attn_bias.has_qkv());
    let src = CheckpointSource::open(&ok_path).unwrap();
    assert_eq!(
        src.probe_qkv_dtype(
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.self_attn.k_proj",
            "model.layers.0.self_attn.v_proj",
            TensorDType::W4A16G32Asym,
        )
        .unwrap(),
        TensorDType::Q8_0
    );
    let bias_f16 = src
        .load_fused_qkv_bias_f16(
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.self_attn.k_proj",
            "model.layers.0.self_attn.v_proj",
        )
        .unwrap()
        .expect("qkv bias");
    assert_eq!(bias_f16.len(), 768 * 2);

    // Unsupported `attn_output.bias` and `ffn_down.bias` must be rejected explicitly.
    for bad_bias in ["blk.0.attn_output.bias", "blk.0.ffn_down.bias"] {
        let bad_path = dir.path().join(format!("{bad_bias}.gguf"));
        base_dense_gguf("qwen2", 128)
            .zero_tensor("blk.0.attn_q.weight", vec![256, 256], GgmlType::Q4_K)
            .zero_tensor("blk.0.attn_k.weight", vec![256, 256], GgmlType::Q4_K)
            .zero_tensor("blk.0.attn_v.weight", vec![256, 256], GgmlType::Q4_K)
            .zero_tensor("blk.0.attn_output.weight", vec![256, 256], GgmlType::Q4_K)
            .zero_tensor("blk.0.ffn_gate.weight", vec![256, 256], GgmlType::Q4_K)
            .zero_tensor("blk.0.ffn_up.weight", vec![256, 256], GgmlType::Q4_K)
            .zero_tensor("blk.0.ffn_down.weight", vec![256, 256], GgmlType::Q4_K)
            .tensor(
                bad_bias,
                vec![256],
                GgmlType::F32,
                encode_f32_bytes(&[0.1; 256]),
            )
            .write_to(&bad_path);
        let err = inspect_model_path(&bad_path).unwrap_err().to_string();
        assert!(err.contains(bad_bias), "{err}");
    }
}

#[test]
fn llama_rope_unpermute_llama3_scaling_and_qk_norm_conflict_guard() {
    let dir = tempfile::tempdir().unwrap();
    let llama_path = dir.path().join("llama31.gguf");

    // Encode distinct per-row values in Q, K, and V (`Q4_0`) to verify Q & K un-permute while V stays intact.
    let make_row_tagged_q40 = |rows: usize, scale_mult: f32| -> Vec<u8> {
        let mut out = Vec::with_capacity(rows * 8 * 18);
        let mut nibs = [0u8; 32];
        nibs.fill(9); // (9 - 8) = +1 -> weight == d
        for r in 0..rows {
            let d = f16::from_f32(((r + 1) as f32) * scale_mult);
            let blk = encode_q4_0_block(d, &nibs);
            for _ in 0..8 {
                out.extend_from_slice(&blk);
            }
        }
        out
    };

    base_dense_gguf("llama", 128)
        .kv_str("llama.rope.scaling.type", "llama3")
        .kv_f32("llama.rope.scaling.factor", 8.0)
        .kv_f32("llama.rope.scaling.low_freq_factor", 1.0)
        .kv_f32("llama.rope.scaling.high_freq_factor", 4.0)
        .kv_u32("llama.rope.scaling.orig_ctx_len", 8192)
        .tensor(
            "blk.0.attn_q.weight",
            vec![256, 256],
            GgmlType::Q4_0,
            make_row_tagged_q40(256, 0.25),
        )
        .tensor(
            "blk.0.attn_k.weight",
            vec![256, 256],
            GgmlType::Q4_0,
            make_row_tagged_q40(256, 0.5),
        )
        .tensor(
            "blk.0.attn_v.weight",
            vec![256, 256],
            GgmlType::Q4_0,
            make_row_tagged_q40(256, 1.0),
        )
        .zero_tensor("blk.0.attn_output.weight", vec![256, 256], GgmlType::Q4_0)
        .zero_tensor("blk.0.ffn_gate.weight", vec![256, 256], GgmlType::Q4_0)
        .zero_tensor("blk.0.ffn_up.weight", vec![256, 256], GgmlType::Q4_0)
        .zero_tensor("blk.0.ffn_down.weight", vec![256, 256], GgmlType::Q4_0)
        .write_to(&llama_path);

    let manifest = inspect_model_path(&llama_path).unwrap();
    let l3 = manifest.config.mixer.rope_llama3.expect("rope_llama3");
    assert_eq!(l3.factor, 8.0);
    assert_eq!(l3.high_freq_factor, 4.0);
    assert_eq!(l3.original_max_position_embeddings, 8192);

    let src = CheckpointSource::open(&llama_path).unwrap();
    let qkv = src
        .load_fused_qkv(
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.self_attn.k_proj",
            "model.layers.0.self_attn.v_proj",
            TensorDType::W4A16G32Asym,
            (128, 128),
        )
        .unwrap();
    let PackedLinear::W4a16G32Asym { qw, sc, .. } = qkv else {
        panic!("expected W4a16G32Asym QKV");
    };
    let unpacked = dequantize_unpack_w4a16_g32_asym(&qw, &sc, 768, 256).unwrap();
    // Q NeoX row 1 comes from GGUF row 2 (`(2+1)*0.25 = 0.75`); Q NeoX row 64 comes from GGUF row 1 (`(1+1)*0.25 = 0.5`).
    assert_eq!(unpacked[256], 0.75);
    assert_eq!(unpacked[64 * 256], 0.5);
    // K starts at row 256: K NeoX row 1 comes from K GGUF row 2 (`(2+1)*0.5 = 1.5`).
    assert_eq!(unpacked[(256 + 1) * 256], 1.5);
    // V starts at row 512 and is NEVER RoPE-permuted: V row 1 is `(1+1)*1.0 = 2.0`.
    assert_eq!(unpacked[(512 + 1) * 256], 2.0);

    // Combining `llama` interleaved RoPE with `attn_q_norm`/`attn_k_norm` must fail validation.
    let conflict_path = dir.path().join("llama_qknorm_conflict.gguf");
    base_dense_gguf("llama", 128)
        .tensor(
            "blk.0.attn_q_norm.weight",
            vec![128],
            GgmlType::F32,
            encode_f32_bytes(&[1.0; 128]),
        )
        .tensor(
            "blk.0.attn_k_norm.weight",
            vec![128],
            GgmlType::F32,
            encode_f32_bytes(&[1.0; 128]),
        )
        .write_to(&conflict_path);
    assert!(inspect_model_path(&conflict_path).is_err());
}

#[test]
fn qwen3moe_scans_all_layers_for_expert_quant_and_unifies_mixed_experts_to_w4a16_g32_asym() {
    let dir = tempfile::tempdir().unwrap();
    let moe_path = dir.path().join("qwen3moe.gguf");

    let build_moe = |layer1_down_type: GgmlType| {
        GgufBuilder::v3()
            .kv_str("general.architecture", "qwen3moe")
            .kv_u32("qwen3moe.block_count", 2)
            .kv_u32("qwen3moe.embedding_length", 256)
            .kv_u32("qwen3moe.expert_feed_forward_length", 256)
            .kv_u32("qwen3moe.attention.head_count", 2)
            .kv_u32("qwen3moe.attention.head_count_kv", 2)
            .kv_u32("qwen3moe.attention.key_length", 128)
            .kv_u32("qwen3moe.expert_count", 2)
            .kv_u32("qwen3moe.expert_used_count", 2)
            .zero_tensor("token_embd.weight", vec![256, 128], GgmlType::Q8_0)
            .zero_tensor("output_norm.weight", vec![256], GgmlType::F32)
            // Layer 0: Q4_K experts
            .zero_tensor("blk.0.attn_norm.weight", vec![256], GgmlType::F32)
            .zero_tensor("blk.0.attn_q.weight", vec![256, 256], GgmlType::Q4_K)
            .zero_tensor("blk.0.attn_k.weight", vec![256, 256], GgmlType::Q4_K)
            .zero_tensor("blk.0.attn_v.weight", vec![256, 256], GgmlType::Q4_K)
            .zero_tensor("blk.0.attn_output.weight", vec![256, 256], GgmlType::Q4_K)
            .zero_tensor("blk.0.ffn_norm.weight", vec![256], GgmlType::F32)
            .zero_tensor("blk.0.ffn_gate_inp.weight", vec![256, 2], GgmlType::F32)
            .zero_tensor(
                "blk.0.ffn_gate_exps.weight",
                vec![256, 256, 2],
                GgmlType::Q4_K,
            )
            .zero_tensor(
                "blk.0.ffn_up_exps.weight",
                vec![256, 256, 2],
                GgmlType::Q4_K,
            )
            .zero_tensor(
                "blk.0.ffn_down_exps.weight",
                vec![256, 256, 2],
                GgmlType::Q4_K,
            )
            // Layer 1: IQ4_XS fused gate_up + `layer1_down_type` down
            .zero_tensor("blk.1.attn_norm.weight", vec![256], GgmlType::F32)
            .zero_tensor("blk.1.attn_q.weight", vec![256, 256], GgmlType::Q4_K)
            .zero_tensor("blk.1.attn_k.weight", vec![256, 256], GgmlType::Q4_K)
            .zero_tensor("blk.1.attn_v.weight", vec![256, 256], GgmlType::Q4_K)
            .zero_tensor("blk.1.attn_output.weight", vec![256, 256], GgmlType::Q4_K)
            .zero_tensor("blk.1.ffn_norm.weight", vec![256], GgmlType::F32)
            .zero_tensor("blk.1.ffn_gate_inp.weight", vec![256, 2], GgmlType::F32)
            .zero_tensor(
                "blk.1.ffn_gate_up_exps.weight",
                vec![256, 512, 2],
                GgmlType::IQ4_XS,
            )
            .zero_tensor(
                "blk.1.ffn_down_exps.weight",
                vec![256, 256, 2],
                layer1_down_type,
            )
    };

    // Layer 1 `Q6_K` down + `IQ4_XS` gate_up unifies cleanly to `W4A16G32Asym`.
    build_moe(GgmlType::Q6_K).write_to(&moe_path);
    let manifest = inspect_model_path(&moe_path).unwrap();
    assert_eq!(manifest.family, ModelFamily::HybridMoe);
    assert_eq!(manifest.moe_quant, MoeQuantMode::W4a16G32Asym);
    assert_eq!(manifest.gu_dtype, TensorDType::W4A16G32Asym);
    assert_eq!(manifest.dn_dtype, TensorDType::W4A16G32Asym);

    let src = CheckpointSource::open(&moe_path).unwrap();
    let (gu1, dn1) = src
        .load_moe_experts_layer(
            "model.layers.",
            1,
            2,
            256,
            256,
            manifest.moe_quant,
            (128, 128),
        )
        .unwrap();
    assert!(matches!(
        gu1,
        PackedExpertBank::W4a16G32Asym { num_experts: 2, .. }
    ));
    assert!(matches!(
        dn1,
        PackedExpertBank::W4a16G32Asym { num_experts: 2, .. }
    ));

    // Layer 1 `Q2_K` down must be caught during Pass-1 multi-layer scan (even though Layer 0 is `Q4_K`!).
    let bad_moe_path = dir.path().join("qwen3moe_layer1_q2k.gguf");
    build_moe(GgmlType::Q2_K).write_to(&bad_moe_path);
    assert!(matches!(
        inspect_model_path(&bad_moe_path),
        Err(HfError::UnsupportedGgmlType { .. })
    ));
}

#[test]
fn gpt_oss_deinterleaved_mxfp4_experts_k_padding_and_unsupported_arch_guards() {
    let dir = tempfile::tempdir().unwrap();
    let gpt_path = dir.path().join("gpt-oss.gguf");

    // `hidden = 192` (`192 % 64 == 0`, `192 % 128 == 64` -> `pad_k = 256`, exact miniature of `2880 -> 2944`),
    // `head_dim = 64`, `n_heads = 4` (`q_dim = 256`), `n_kv = 2` (`kv_dim = 128`), `inter = 64`, `num_experts = 2`.
    let mut gu_exps = Vec::with_capacity(2 * 128 * (192 / 32) * 17);
    for e in 0..2usize {
        // Gate rows `0..64` have nibble 4 (`2.0`); Up rows `64..128` have nibble 12 (`-2.0`).
        for r in 0..128usize {
            let nib = if r < 64 { 4u8 } else { 12u8 };
            let scale_e = 127 + (e as u8); // e=0 -> 1.0, e=1 -> 2.0
            for _ in 0..(192 / 32) {
                gu_exps.extend_from_slice(&encode_mxfp4_block(scale_e, &[nib; 32]));
            }
        }
    }
    // Non-interleaved `ffn_gate_up_exps.bias`: per expert `[gate(64) = 1.5, up(64) = -0.5]`.
    let mut gu_bias = Vec::with_capacity(2 * 128);
    for _ in 0..2 {
        gu_bias.extend(std::iter::repeat_n(1.5f32, 64));
        gu_bias.extend(std::iter::repeat_n(-0.5f32, 64));
    }

    GgufBuilder::v3()
        .kv_str("general.architecture", "gpt-oss")
        .kv_u32("gpt-oss.block_count", 1)
        .kv_u32("gpt-oss.embedding_length", 192)
        .kv_u32("gpt-oss.expert_feed_forward_length", 64)
        .kv_u32("gpt-oss.attention.head_count", 4)
        .kv_u32("gpt-oss.attention.head_count_kv", 2)
        .kv_u32("gpt-oss.attention.key_length", 64)
        .kv_u32("gpt-oss.expert_count", 2)
        .kv_u32("gpt-oss.expert_used_count", 2)
        .kv_str("gpt-oss.rope.scaling.type", "yarn")
        .kv_f32("gpt-oss.rope.scaling.factor", 32.0)
        .zero_tensor("token_embd.weight", vec![192, 128], GgmlType::Q8_0)
        .zero_tensor("output_norm.weight", vec![192], GgmlType::F32)
        .zero_tensor("blk.0.attn_norm.weight", vec![192], GgmlType::F32)
        .zero_tensor("blk.0.attn_q.weight", vec![192, 256], GgmlType::Q8_0)
        .zero_tensor("blk.0.attn_k.weight", vec![192, 128], GgmlType::Q8_0)
        .zero_tensor("blk.0.attn_v.weight", vec![192, 128], GgmlType::Q8_0)
        .zero_tensor("blk.0.attn_output.weight", vec![256, 192], GgmlType::Q8_0)
        .zero_tensor("blk.0.attn_output.bias", vec![192], GgmlType::F32)
        .zero_tensor("blk.0.attn_sinks.weight", vec![4], GgmlType::F32)
        .zero_tensor("blk.0.ffn_norm.weight", vec![192], GgmlType::F32)
        .zero_tensor("blk.0.ffn_gate_inp.weight", vec![192, 2], GgmlType::F32)
        .zero_tensor("blk.0.ffn_gate_inp.bias", vec![2], GgmlType::F32)
        .tensor(
            "blk.0.ffn_gate_up_exps.weight",
            vec![192, 128, 2],
            GgmlType::MXFP4,
            gu_exps,
        )
        .tensor(
            "blk.0.ffn_gate_up_exps.bias",
            vec![128, 2],
            GgmlType::F32,
            encode_f32_bytes(&gu_bias),
        )
        .zero_tensor(
            "blk.0.ffn_down_exps.weight",
            vec![64, 192, 2],
            GgmlType::MXFP4,
        )
        .zero_tensor("blk.0.ffn_down_exps.bias", vec![192, 2], GgmlType::F32)
        .write_to(&gpt_path);

    let manifest = inspect_model_path(&gpt_path).unwrap();
    assert_eq!(manifest.family, ModelFamily::GptOssMoe);
    assert_eq!(manifest.gu_dtype, TensorDType::Mxfp4G32);
    assert!(manifest.config.mixer.attn_bias.has_o());
    assert_eq!(manifest.config.mixer.rope_yarn.unwrap().factor, 32.0);
    assert!(!manifest.config.mixer.rope_yarn.unwrap().truncate);

    let src = CheckpointSource::open(&gpt_path).unwrap();
    let qkv_pad = src
        .load_fused_qkv_q8_padded_k(
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.self_attn.k_proj",
            "model.layers.0.self_attn.v_proj",
            256,
        )
        .unwrap();
    assert_eq!((qkv_pad.rows(), qkv_pad.cols()), (512, 256));

    let lm_pad = src
        .load_lm_head(true, TensorDType::Q8_0, (1, 1), Some(256))
        .unwrap();
    assert_eq!((lm_pad.rows(), lm_pad.cols()), (128, 256));

    let ex = src
        .load_mxfp4_experts_layer("model.layers.", 0, 2, 64, 192)
        .unwrap();
    let e0_qw_len = ex.gu_qw.len() / 2;
    let e0_sc_len = ex.gu_sc.len() / 2;
    let e0_gu =
        dequantize_unpack_mxfp4_g32(&ex.gu_qw[..e0_qw_len], &ex.gu_sc[..e0_sc_len], 128, 192)
            .unwrap();
    // Tile 0 (rows 0..16) is Gate (`+2.0`), Tile 1 (rows 16..32) is Up (`-2.0`).
    assert_eq!(e0_gu[0], 2.0);
    assert_eq!(e0_gu[16 * 192], -2.0);
    // Tile-interleaved bias: first 16 FP16 values are `1.5` (gate), next 16 are `-0.5` (up).
    let gu_b_bytes = ex.gu_bias_f16.expect("gu_bias_f16");
    let b0 = f16::from_le_bytes([gu_b_bytes[0], gu_b_bytes[1]]).to_f32();
    let b16 = f16::from_le_bytes([gu_b_bytes[32], gu_b_bytes[33]]).to_f32();
    assert_eq!(b0, 1.5);
    assert_eq!(b16, -0.5);

    // `"glm4moe"` (non-MLA) and deferred Milestone-2 architectures must fail cleanly.
    for bad_arch in ["glm4moe", "deepseek2", "qwen35", "qwen3next"] {
        let p = dir.path().join(format!("{bad_arch}.gguf"));
        GgufBuilder::v3()
            .kv_str("general.architecture", bad_arch)
            .write_to(&p);
        assert!(inspect_model_path(&p).is_err(), "{bad_arch} must error");
    }
}

#[test]
fn untrusted_gguf_extreme_block_count_and_expert_count_fail_immediately_without_dos() {
    let dir = tempfile::tempdir().unwrap();

    let zero_blocks = dir.path().join("zero_blocks.gguf");
    GgufBuilder::v3()
        .kv_str("general.architecture", "qwen3")
        .kv_u32("qwen3.block_count", 0)
        .kv_u32("qwen3.embedding_length", 256)
        .kv_u32("qwen3.feed_forward_length", 256)
        .kv_u32("qwen3.attention.head_count", 2)
        .write_to(&zero_blocks);
    let err0 = inspect_model_path(&zero_blocks).unwrap_err().to_string();
    assert!(err0.contains("qwen3.block_count"), "{err0}");

    let max_blocks = dir.path().join("max_blocks.gguf");
    GgufBuilder::v3()
        .kv_str("general.architecture", "qwen3")
        .kv_u32("qwen3.block_count", u32::MAX)
        .kv_u32("qwen3.embedding_length", 256)
        .kv_u32("qwen3.feed_forward_length", 256)
        .kv_u32("qwen3.attention.head_count", 2)
        .zero_tensor("token_embd.weight", vec![256, 128], GgmlType::Q4_K)
        .write_to(&max_blocks);
    let err_blk = inspect_model_path(&max_blocks).unwrap_err().to_string();
    assert!(err_blk.contains("qwen3.block_count"), "{err_blk}");

    let max_experts = dir.path().join("max_experts.gguf");
    GgufBuilder::v3()
        .kv_str("general.architecture", "qwen3moe")
        .kv_u32("qwen3moe.block_count", 1)
        .kv_u32("qwen3moe.embedding_length", 256)
        .kv_u32("qwen3moe.expert_feed_forward_length", 256)
        .kv_u32("qwen3moe.attention.head_count", 2)
        .kv_u32("qwen3moe.attention.head_count_kv", 2)
        .kv_u32("qwen3moe.attention.key_length", 128)
        .kv_u32("qwen3moe.expert_count", u32::MAX)
        .kv_u32("qwen3moe.expert_used_count", 2)
        .zero_tensor("token_embd.weight", vec![256, 128], GgmlType::Q4_K)
        .zero_tensor("blk.0.ffn_gate.0.weight", vec![256, 256], GgmlType::Q4_K)
        .write_to(&max_experts);
    let err_exp = inspect_model_path(&max_experts).unwrap_err().to_string();
    assert!(err_exp.contains("qwen3moe.expert_count"), "{err_exp}");
}

#[test]
fn gpt_oss_post_attention_norm_fallback_bias_guard_and_original_context_length() {
    let dir = tempfile::tempdir().unwrap();
    let gpt_path = dir.path().join("gpt-oss-post-norm.gguf");

    let build_gpt_post_norm = || {
        GgufBuilder::v3()
            .kv_str("general.architecture", "gpt-oss")
            .kv_u32("gpt-oss.block_count", 1)
            .kv_u32("gpt-oss.embedding_length", 192)
            .kv_u32("gpt-oss.expert_feed_forward_length", 64)
            .kv_u32("gpt-oss.attention.head_count", 4)
            .kv_u32("gpt-oss.attention.head_count_kv", 2)
            .kv_u32("gpt-oss.attention.key_length", 64)
            .kv_u32("gpt-oss.expert_count", 2)
            .kv_u32("gpt-oss.expert_used_count", 2)
            .kv_str("gpt-oss.rope.scaling.type", "yarn")
            .kv_f32("gpt-oss.rope.scaling.factor", 32.0)
            .kv_u32("gpt-oss.rope.scaling.original_context_length", 2048)
            .zero_tensor("token_embd.weight", vec![192, 128], GgmlType::Q8_0)
            .zero_tensor("output_norm.weight", vec![192], GgmlType::F32)
            .zero_tensor("blk.0.attn_norm.weight", vec![192], GgmlType::F32)
            .zero_tensor("blk.0.attn_q.weight", vec![192, 256], GgmlType::Q8_0)
            .zero_tensor("blk.0.attn_k.weight", vec![192, 128], GgmlType::Q8_0)
            .zero_tensor("blk.0.attn_v.weight", vec![192, 128], GgmlType::Q8_0)
            .zero_tensor("blk.0.attn_output.weight", vec![256, 192], GgmlType::Q8_0)
            .tensor(
                "blk.0.post_attention_norm.weight",
                vec![192],
                GgmlType::F32,
                encode_f32_bytes(&[1.375f32; 192]),
            )
            .zero_tensor("blk.0.ffn_gate_inp.weight", vec![192, 2], GgmlType::F32)
            .zero_tensor(
                "blk.0.ffn_gate_up_exps.weight",
                vec![192, 128, 2],
                GgmlType::MXFP4,
            )
            .zero_tensor(
                "blk.0.ffn_down_exps.weight",
                vec![64, 192, 2],
                GgmlType::MXFP4,
            )
    };

    build_gpt_post_norm().write_to(&gpt_path);
    let manifest = inspect_model_path(&gpt_path).unwrap();
    assert_eq!(
        manifest.config.mixer.rope_yarn.unwrap().original_max_pos,
        2048
    );

    let src = CheckpointSource::open(&gpt_path).unwrap();
    assert!(src.has("model.layers.0.post_attention_layernorm.weight"));
    let post_ln = src
        .load_norm_f32("model.layers.0.post_attention_layernorm.weight", false)
        .unwrap();
    assert_eq!(post_ln.len(), 192);
    assert_eq!(post_ln[0], 1.375);

    let bad_bias_path = dir.path().join("gpt-oss-post-norm-bias.gguf");
    build_gpt_post_norm()
        .tensor(
            "blk.0.post_attention_norm.bias",
            vec![192],
            GgmlType::F32,
            encode_f32_bytes(&[0.1f32; 192]),
        )
        .write_to(&bad_bias_path);
    let bias_err = inspect_model_path(&bad_bias_path).unwrap_err().to_string();
    assert!(
        bias_err.contains("blk.0.post_attention_norm.bias"),
        "{bias_err}"
    );
}

#[test]
fn llama_prebaked_rope_freqs_weight_loads_without_scaling_metadata_and_validates() {
    let dir = tempfile::tempdir().unwrap();
    let ok_path = dir.path().join("llama32_rope_freqs.gguf");

    let mut freqs = [4.0f32; 64];
    freqs[..8].fill(1.0);
    freqs[56..].fill(32.0);

    base_dense_gguf("llama", 128)
        .tensor(
            "rope_freqs.weight",
            vec![64],
            GgmlType::F32,
            encode_f32_bytes(&freqs),
        )
        .zero_tensor("blk.0.attn_q.weight", vec![256, 256], GgmlType::Q4_0)
        .zero_tensor("blk.0.attn_k.weight", vec![256, 256], GgmlType::Q4_0)
        .zero_tensor("blk.0.attn_v.weight", vec![256, 256], GgmlType::Q4_0)
        .zero_tensor("blk.0.attn_output.weight", vec![256, 256], GgmlType::Q4_0)
        .zero_tensor("blk.0.ffn_gate.weight", vec![256, 256], GgmlType::Q4_0)
        .zero_tensor("blk.0.ffn_up.weight", vec![256, 256], GgmlType::Q4_0)
        .zero_tensor("blk.0.ffn_down.weight", vec![256, 256], GgmlType::Q4_0)
        .write_to(&ok_path);

    let manifest = inspect_model_path(&ok_path).unwrap();
    assert!(manifest.config.mixer.rope_llama3.is_none());
    let loaded_rf = manifest.config.mixer.rope_freqs.expect("rope_freqs loaded");
    assert_eq!(loaded_rf.as_slice(), &freqs);
    let (inv, mscale) = xedeek_core::compute_rope_inv_freq_with_freqs(
        128,
        manifest.config.rope_theta,
        manifest.config.mixer.rope_yarn,
        manifest.config.mixer.rope_llama3,
        manifest.config.mixer.rope_freqs.as_deref(),
    )
    .unwrap();
    assert_eq!(mscale, 1.0);
    assert_eq!(inv[0], 1.0);
    let base_63 = 1.0 / 1_000_000.0_f64.powf(126.0 / 128.0);
    assert!((inv[63] - base_63 / 32.0).abs() < 1e-15);

    let bad_rf_path = dir.path().join("llama32_bad_rope_freqs.gguf");
    let mut bad_freqs = freqs;
    bad_freqs[12] = 0.0;
    base_dense_gguf("llama", 128)
        .tensor(
            "rope_freqs.weight",
            vec![64],
            GgmlType::F32,
            encode_f32_bytes(&bad_freqs),
        )
        .zero_tensor("blk.0.attn_q.weight", vec![256, 256], GgmlType::Q4_0)
        .zero_tensor("blk.0.attn_k.weight", vec![256, 256], GgmlType::Q4_0)
        .zero_tensor("blk.0.attn_v.weight", vec![256, 256], GgmlType::Q4_0)
        .zero_tensor("blk.0.attn_output.weight", vec![256, 256], GgmlType::Q4_0)
        .zero_tensor("blk.0.ffn_gate.weight", vec![256, 256], GgmlType::Q4_0)
        .zero_tensor("blk.0.ffn_up.weight", vec![256, 256], GgmlType::Q4_0)
        .zero_tensor("blk.0.ffn_down.weight", vec![256, 256], GgmlType::Q4_0)
        .write_to(&bad_rf_path);
    assert!(inspect_model_path(&bad_rf_path).is_err());
}

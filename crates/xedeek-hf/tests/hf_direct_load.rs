//! Integration tests for direct HuggingFace Safetensors loading and inspection.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use tempfile::TempDir;
use xedeek_core::quant::nvfp4::quantize_pack_nvfp4_g16;
use xedeek_core::quant::w4a16::dequantize_unpack_w4a16_g128;
use xedeek_core::{ModelFamily, TensorDType};
use xedeek_hf::{
    compute_hf_dir_fingerprint, concat_packed_linears, dequantize_ple_q8_row, dir_has_dspark_mtp,
    dir_has_embedded_mtp, dir_has_vision_weights, inspect_hf_dir, inspect_hf_draft_dir,
    load_deinterleaved_q_gate, load_dspark_mtp_weights, load_dynamic_hc, load_fused_gate_up,
    load_fused_qkv, load_inkling_experts_layer, load_inkling_f32, load_linear,
    load_moe_experts_layer, load_norm_f32, load_ple_meta, load_ple_proj, load_tensor_f16_bytes,
    pack_f32_linear, pack_ple_ram_table, write_safetensors, HfDraftFamily, HfPleDtype, HfPleMeta,
    HfPleShardSpan, MoeQuantMode, PackedExpertBank, PleRamQuant, SafetensorsLoader,
    SafetensorsOutputTensor, EXPECTED_MTP_TENSORS, MTP_TENSORS_FILENAME,
};

type StEntry = (String, &'static str, Vec<usize>, Vec<u8>);

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn make_deterministic_matrix(rows: usize, cols: usize, scale: f32) -> Vec<f32> {
    (0..rows * cols)
        .map(|i| (((i.wrapping_mul(2654435761) >> 20) & 0xFF) as f32 / 128.0 - 1.0) * scale)
        .collect()
}

fn write_st(path: &Path, entries: &[StEntry]) {
    let mut map = BTreeMap::new();
    for (name, dtype, shape, data) in entries {
        map.insert(
            name.clone(),
            SafetensorsOutputTensor {
                dtype,
                shape: shape.clone(),
                data: data.as_slice(),
            },
        );
    }
    write_safetensors(path, &map, None).expect("write_safetensors");
}

fn st_entry(
    name: impl Into<String>,
    dtype: &'static str,
    shape: Vec<usize>,
    data: Vec<u8>,
) -> StEntry {
    (name.into(), dtype, shape, data)
}

fn bf16_vals(name: impl Into<String>, shape: Vec<usize>, vals: &[f32]) -> StEntry {
    st_entry(name, "BF16", shape, f32_to_bf16_bytes(vals))
}

fn bf16_fill(name: impl Into<String>, shape: Vec<usize>, val: f32) -> StEntry {
    let n: usize = shape.iter().product();
    bf16_vals(name, shape, &vec![val; n])
}

fn bf16_zeros(name: impl Into<String>, shape: Vec<usize>) -> StEntry {
    let n: usize = shape.iter().product();
    st_entry(name, "BF16", shape, vec![0u8; n * 2])
}

fn f32_vals(name: impl Into<String>, shape: Vec<usize>, vals: &[f32]) -> StEntry {
    st_entry(name, "F32", shape, f32_to_le_bytes(vals))
}

fn f32_fill(name: impl Into<String>, shape: Vec<usize>, val: f32) -> StEntry {
    let n: usize = shape.iter().product();
    f32_vals(name, shape, &vec![val; n])
}

fn i64_vals(name: impl Into<String>, vals: &[i64]) -> StEntry {
    st_entry(
        name,
        "I64",
        vec![vals.len()],
        vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
    )
}

// IEEE FP8 E4M3FN encoding of +1.0 (sign=0, exp=7, mant=0 -> 0x38).
fn fp8_ones(name: impl Into<String>, shape: Vec<usize>) -> StEntry {
    let n: usize = shape.iter().product();
    st_entry(name, "F8_E4M3", shape, vec![0x38u8; n])
}

fn le_f16_to_f32(bytes: &[u8], idx: usize) -> f32 {
    half::f16::from_bits(u16::from_le_bytes([bytes[idx * 2], bytes[idx * 2 + 1]])).to_f32()
}

fn autoround_sym_w4_entries(
    prefix: &str,
    out_rows: usize,
    in_cols: usize,
    nibble: u32,
    scale_f32: f32,
) -> Vec<StEntry> {
    let (packed_k, num_groups) = (in_cols / 8, in_cols / 128);
    let qw_bytes: Vec<u8> = vec![nibble * 0x1111_1111u32; packed_k * out_rows]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let sc_bytes: Vec<u8> = vec![half::f16::from_f32(scale_f32).to_bits(); num_groups * out_rows]
        .iter()
        .flat_map(|s| s.to_le_bytes())
        .collect();
    let qz_bytes: Vec<u8> = vec![0x7777_7777u32; num_groups * (out_rows / 8)]
        .iter()
        .flat_map(|z| z.to_le_bytes())
        .collect();
    vec![
        st_entry(
            format!("{prefix}.qweight"),
            "I32",
            vec![packed_k, out_rows],
            qw_bytes,
        ),
        st_entry(
            format!("{prefix}.scales"),
            "F16",
            vec![num_groups, out_rows],
            sc_bytes,
        ),
        st_entry(
            format!("{prefix}.qzeros"),
            "I32",
            vec![num_groups, out_rows / 8],
            qz_bytes,
        ),
    ]
}

fn build_dspark_entries() -> Vec<StEntry> {
    let mut entries = vec![
        bf16_fill("fuse_weight", vec![4, 4], 0.25),
        bf16_fill("mask_embed", vec![256], 0.1),
        bf16_fill("norm.weight", vec![256], 1.0),
        bf16_fill("markov_head.dflare_norm.weight", vec![256], 1.0),
        bf16_fill("markov_head.hidden_out.weight", vec![256, 16], 0.01),
        bf16_fill("markov_head.hidden_out.bias", vec![256], 0.0),
        bf16_fill("markov_head.markov_w1.weight", vec![64, 16], 0.02),
        bf16_fill(
            "markov_head.rnn_proj.weight",
            vec![48, 2 * 16 + 2 * 256],
            0.03,
        ),
        bf16_fill("markov_head.rnn_proj.bias", vec![48], 0.0),
    ];
    for l in 0..3 {
        let lp = format!("layers.{l}");
        entries.extend([
            bf16_fill(format!("{lp}.input_layernorm.weight"), vec![256], 1.0),
            bf16_fill(format!("{lp}.dflare_norm.weight"), vec![256], 1.0),
            bf16_fill(
                format!("{lp}.post_attention_layernorm.weight"),
                vec![256],
                1.0,
            ),
            bf16_fill(
                format!("{lp}.self_attn.q_proj.weight"),
                vec![256, 256],
                0.01,
            ),
            bf16_fill(
                format!("{lp}.self_attn.k_proj.weight"),
                vec![128, 256],
                0.01,
            ),
            bf16_fill(
                format!("{lp}.self_attn.v_proj.weight"),
                vec![128, 256],
                0.01,
            ),
            bf16_fill(
                format!("{lp}.self_attn.k_proj_ctx.weight"),
                vec![128, 256],
                0.01,
            ),
            bf16_fill(
                format!("{lp}.self_attn.v_proj_ctx.weight"),
                vec![128, 256],
                0.01,
            ),
            bf16_fill(
                format!("{lp}.self_attn.o_proj.weight"),
                vec![256, 256],
                0.01,
            ),
            bf16_fill(format!("{lp}.self_attn.q_norm.weight"), vec![64], 1.0),
            bf16_fill(format!("{lp}.self_attn.k_norm.weight"), vec![64], 1.0),
            bf16_fill(format!("{lp}.self_attn.k_norm_ctx.weight"), vec![64], 1.0),
            bf16_fill(format!("{lp}.mlp.gate_proj.weight"), vec![128, 256], 0.125),
            bf16_fill(format!("{lp}.mlp.up_proj.weight"), vec![128, 256], 0.5),
            bf16_fill(format!("{lp}.mlp.down_proj.weight"), vec![256, 128], 0.01),
        ]);
    }
    entries
}

fn build_mtp_core_entries() -> Vec<StEntry> {
    let dummy = f32_to_bf16_bytes(&[0.5; 4]);
    EXPECTED_MTP_TENSORS
        .iter()
        .filter(|&&n| {
            n != "mtp.layers.0.mlp.experts.gate_up_proj"
                && n != "mtp.layers.0.mlp.experts.down_proj"
        })
        .map(|&n| st_entry(n, "BF16", vec![4], dummy.clone()))
        .collect()
}

#[test]
fn inspect_hf_dir_detects_qwen38_flash_next_ple_mtp_vision_and_fingerprint() {
    let dir = TempDir::new().expect("tempdir");
    let cfg = r#"{
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 256, "num_hidden_layers": 4,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
            "intermediate_size": 512, "moe_intermediate_size": 128, "shared_expert_intermediate_size": 128,
            "num_experts": 4, "num_experts_per_tok": 2, "vocab_size": 1024,
            "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "full_attention_interval": 4,
            "linear_num_key_heads": 2, "linear_key_head_dim": 32,
            "linear_num_value_heads": 4, "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "hc_count": 4, "hc_lowrank": 32, "ple_layer_ids": [2],
            "ngram_size": 3, "heads_per_ngram": 8, "ple_embed_dim": 256
        }
    }"#;
    fs::write(dir.path().join("config.json"), cfg).unwrap();

    write_st(
        &dir.path().join("model.safetensors"),
        &[
            bf16_fill(
                "model.language_model.embed_tokens.weight",
                vec![1024, 256],
                0.01,
            ),
            bf16_fill("lm_head.weight", vec![1024, 256], 0.01),
            bf16_fill(
                "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
                vec![32, 1024],
                0.01,
            ),
            bf16_fill(
                "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
                vec![1024, 32],
                0.01,
            ),
            bf16_vals(
                "model.language_model.layers.1.ple.key_proj.weight",
                vec![1024, 256],
                &make_deterministic_matrix(1024, 256, 0.1),
            ),
            bf16_vals(
                "model.language_model.layers.1.ple.value_proj.weight",
                vec![256, 256],
                &make_deterministic_matrix(256, 256, 0.1),
            ),
            f32_fill(
                "model.language_model.layers.1.ple.conv1d.weight",
                vec![1024, 1, 4],
                0.1,
            ),
            bf16_vals(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
                vec![32, 16],
                &make_deterministic_matrix(32, 16, 0.5),
            ),
            bf16_fill("model.visual.patch_embed.proj.weight", vec![4, 4], 0.1),
        ],
    );
    write_st(
        &dir.path().join("model_extra_tensors.safetensors"),
        &[bf16_fill(
            "mtp.pre_fc_norm_embedding.weight",
            vec![256],
            0.2,
        )],
    );

    let manifest = inspect_hf_dir(dir.path()).unwrap();
    assert_eq!(
        (
            manifest.family,
            manifest.config.hidden_size,
            manifest.config.num_hidden_layers
        ),
        (ModelFamily::FlashNextMoe, 256, 4)
    );
    assert!(manifest.has_vision && !manifest.has_dspark_mtp);
    assert!(
        dir_has_vision_weights(dir.path())
            && !dir_has_dspark_mtp(dir.path())
            && !dir_has_embedded_mtp(dir.path())
    );

    let ple = manifest.ple_meta.expect("real PLE detected");
    assert_eq!((ple.total_rows, ple.ple_dim, ple.shards.len()), (32, 16, 1));
    assert_eq!(
        (
            ple.shards[0].dtype,
            ple.shards[0].row_count,
            ple.shards[0].byte_len
        ),
        (HfPleDtype::Bf16, 32, 32 * 16 * 2)
    );

    let fhc = manifest.final_dhc.expect("final DHC detected");
    assert_eq!((fhc.lowrank, fhc.up_k_pad), (32, 128));
    assert_eq!(
        compute_hf_dir_fingerprint(dir.path()).unwrap(),
        manifest.fingerprint
    );

    let loader = SafetensorsLoader::open(dir.path()).unwrap();
    assert!(loader.has("mtp.pre_fc_norm_embedding.weight"));
    assert_eq!(
        loader
            .tensor_file_span(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
            )
            .unwrap()
            .byte_len,
        32 * 16 * 2
    );
}

#[test]
fn inspect_hf_dir_detects_inkling_dspark_and_dflash2_draft() {
    let dir = TempDir::new().expect("tempdir");
    let cfg = r#"{
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "text_config": {
            "model_type": "inkling2_loop_text",
            "hidden_size": 256, "num_hidden_layers": 24,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
            "intermediate_size": 128, "n_routed_experts": 4, "num_experts_per_tok": 2,
            "vocab_size": 512, "rms_norm_eps": 1e-6, "sliding_window_size": 1024,
            "loop_config": { "core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 32 }
        }
    }"#;
    fs::write(dir.path().join("config.json"), cfg).unwrap();
    write_st(
        &dir.path().join("model.safetensors"),
        &[
            bf16_fill("model.llm.embed.weight", vec![512, 256], 0.1),
            bf16_fill("model.llm.norm.weight", vec![256], 1.0),
            st_entry(
                "model.llm.layers.0.mlp.experts.w13_weight",
                "U8",
                vec![4, 256, 128],
                vec![0x11; 4 * 256 * 128],
            ),
            fp8_ones(
                "model.llm.layers.0.mlp.experts.w13_weight_scale",
                vec![4, 256, 16],
            ),
            f32_vals(
                "model.llm.layers.0.mlp.experts.w13_weight_amax",
                vec![4],
                &[2.0, 4.0, 6.0, 8.0],
            ),
            f32_vals(
                "model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator",
                vec![1],
                &[2.0],
            ),
            st_entry(
                "model.llm.layers.0.mlp.experts.w2_weight",
                "U8",
                vec![4, 256, 64],
                vec![0x22; 4 * 256 * 64],
            ),
            fp8_ones(
                "model.llm.layers.0.mlp.experts.w2_weight_scale",
                vec![4, 256, 8],
            ),
            f32_vals(
                "model.llm.layers.0.mlp.experts.w2_weight_amax",
                vec![4],
                &[1.0, 2.0, 3.0, 4.0],
            ),
            f32_vals(
                "model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator",
                vec![1],
                &[4.0],
            ),
        ],
    );
    write_st(
        &dir.path().join(MTP_TENSORS_FILENAME),
        &build_dspark_entries(),
    );

    let manifest = inspect_hf_dir(dir.path()).unwrap();
    assert_eq!(manifest.family, ModelFamily::InklingLoopedMoe);
    assert_eq!(
        (
            manifest.config.num_experts,
            manifest.config.loop_start_layer,
            manifest.config.loop_end_layer,
            manifest.config.loop_count,
            manifest.config.controller_rank
        ),
        (4, 6, 18, 3, 32)
    );
    assert_eq!(
        (manifest.gu_dtype, manifest.dn_dtype),
        (TensorDType::Nvfp4G16, TensorDType::Nvfp4G16)
    );
    assert!(manifest.has_dspark_mtp && dir_has_dspark_mtp(dir.path()));

    let main_loader = SafetensorsLoader::open(dir.path()).unwrap();
    assert!(!main_loader.has("layers.0.input_layernorm.weight"));
    let (gu_bank, dn_bank) =
        load_inkling_experts_layer(&main_loader, "model.llm.layers.", 0, 4, 128, 256).unwrap();
    assert_eq!(
        (gu_bank.dtype(), dn_bank.dtype()),
        (TensorDType::Nvfp4G16, TensorDType::Nvfp4G16)
    );
    assert_eq!(
        gu_bank.global_scales(),
        &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0][..]
    );
    assert_eq!(dn_bank.global_scales(), &[0.25, 0.5, 0.75, 1.0][..]);

    let dspark = load_dspark_mtp_weights(dir.path(), &manifest.config).unwrap();
    assert_eq!(
        (
            dspark.layers.len(),
            dspark.rank,
            dspark.fuse_alpha.len(),
            dspark.markov_w1_f16.len(),
            dspark.rnn_w_sp_f16.len()
        ),
        (3, 16, 16, 64 * 16 * 2, 48 * 32 * 2)
    );
    // Regression guard: `launch_inkling_dspark_swiglu` requires contiguous `[gate; up]` rows.
    let gate_ref =
        pack_f32_linear(&vec![0.125; 128 * 256], 128, 256, TensorDType::W4A16G128).unwrap();
    let up_ref = pack_f32_linear(&vec![0.5; 128 * 256], 128, 256, TensorDType::W4A16G128).unwrap();
    let expected_gu = concat_packed_linears(&[gate_ref, up_ref]).unwrap();
    assert_eq!(
        dspark.layers[0].gate_up.qweight_bytes(),
        expected_gu.qweight_bytes()
    );
    assert_eq!(
        dspark.layers[0].gate_up.scale_bytes(),
        expected_gu.scale_bytes()
    );

    let draft_dir = TempDir::new().unwrap();
    let draft_cfg = r#"{
        "architectures": ["DFlashDraftModel"], "model_type": "dflash_qwen3",
        "hidden_size": 256, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 64, "intermediate_size": 512,
        "vocab_size": 1024, "block_size": 16, "mask_token_id": 151669, "target_layer_ids": [1, 3, 5, 7]
    }"#;
    fs::write(draft_dir.path().join("config.json"), draft_cfg).unwrap();
    write_st(
        &draft_dir.path().join("model.safetensors"),
        &[bf16_fill("norm.weight", vec![256], 1.0)],
    );
    let draft_info = inspect_hf_draft_dir(draft_dir.path()).unwrap();
    assert_eq!(draft_info.draft_family, Some(HfDraftFamily::DFlash2));
    let dcfg = draft_info.dflash2.expect("dflash2 config");
    assert_eq!((dcfg.block_size, dcfg.mask_token_id), (16, 151669));
}

#[test]
fn load_linear_fusions_moe_dhc_and_ple_roundtrip_end_to_end() {
    let dir = TempDir::new().unwrap();
    let gate_mat = make_deterministic_matrix(128, 128, 0.4);
    let up_mat = make_deterministic_matrix(128, 128, 0.4);
    let dn_mat = make_deterministic_matrix(128, 128, 0.4);
    let ple_shard = make_deterministic_matrix(16, 16, 0.5);

    let (nv_qw, nv_sc, nv_gs) =
        quantize_pack_nvfp4_g16(&make_deterministic_matrix(32, 128, 0.5), 32, 128).unwrap();
    assert!(!nv_qw.is_empty() && !nv_sc.is_empty() && nv_gs > 0.0);

    write_st(
        &dir.path().join("model.safetensors"),
        &[
            bf16_vals(
                "l0.q_proj.weight",
                vec![128, 128],
                &make_deterministic_matrix(128, 128, 0.4),
            ),
            bf16_vals(
                "l0.k_proj.weight",
                vec![64, 128],
                &make_deterministic_matrix(64, 128, 0.4),
            ),
            bf16_vals(
                "l0.v_proj.weight",
                vec![64, 128],
                &make_deterministic_matrix(64, 128, 0.4),
            ),
            bf16_vals(
                "l0.q_gated.weight",
                vec![256, 128],
                &make_deterministic_matrix(256, 128, 0.3),
            ),
            bf16_vals("l0.gate_proj.weight", vec![128, 128], &gate_mat),
            bf16_vals("l0.up_proj.weight", vec![128, 128], &up_mat),
            bf16_fill("l0.norm.weight", vec![128], 0.5),
            bf16_vals(
                "model.layers.0.mlp.experts.0.gate_proj.weight",
                vec![128, 128],
                &gate_mat,
            ),
            bf16_vals(
                "model.layers.0.mlp.experts.0.up_proj.weight",
                vec![128, 128],
                &up_mat,
            ),
            bf16_vals(
                "model.layers.0.mlp.experts.0.down_proj.weight",
                vec![128, 128],
                &dn_mat,
            ),
            bf16_vals(
                "model.layers.0.mlp.experts.1.gate_proj.weight",
                vec![128, 128],
                &gate_mat,
            ),
            bf16_vals(
                "model.layers.0.mlp.experts.1.up_proj.weight",
                vec![128, 128],
                &up_mat,
            ),
            bf16_vals(
                "model.layers.0.mlp.experts.1.down_proj.weight",
                vec![128, 128],
                &dn_mat,
            ),
            bf16_vals(
                "hc.input_mix_weight_down.weight",
                vec![32, 128],
                &make_deterministic_matrix(32, 128, 0.1),
            ),
            bf16_vals(
                "hc.input_mix_weight_up.weight",
                vec![128, 32],
                &make_deterministic_matrix(128, 32, 0.1),
            ),
            f32_vals(
                "hc.block_inject_weight.weight",
                vec![4, 128],
                &make_deterministic_matrix(4, 128, 0.1),
            ),
            bf16_vals(
                "model.layers.1.ple.key_proj.weight",
                vec![256, 128],
                &make_deterministic_matrix(256, 128, 0.2),
            ),
            bf16_vals(
                "model.layers.1.ple.value_proj.weight",
                vec![128, 128],
                &make_deterministic_matrix(128, 128, 0.2),
            ),
            i64_vals(
                "model.layers.1.ple.ple_embedding.layer_multipliers",
                &[1, 31, 997],
            ),
            i64_vals(
                "model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
                &[17, 19, 23, 29],
            ),
            i64_vals(
                "model.layers.1.ple.ple_embedding.ngram_heads_offsets",
                &[0, 17, 36, 59],
            ),
            f32_fill("model.layers.1.ple.norm_key.weight", vec![256], 0.0),
            f32_fill("model.layers.1.ple.norm_query.weight", vec![256], 0.0),
            f32_fill("model.layers.1.ple.norm_conv.weight", vec![256], 0.0),
            f32_fill("model.layers.1.ple.conv1d.weight", vec![256, 1, 4], 0.25),
            bf16_vals(
                "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
                vec![16, 16],
                &ple_shard,
            ),
        ],
    );
    let loader = SafetensorsLoader::open(dir.path()).unwrap();

    let qkv = load_fused_qkv(
        &loader,
        "l0.q_proj",
        "l0.k_proj",
        "l0.v_proj",
        TensorDType::W4A16G128,
        (128, 128),
    )
    .unwrap();
    assert_eq!(
        (qkv.dtype(), qkv.rows(), qkv.cols()),
        (TensorDType::W4A16G128, 256, 128)
    );
    assert_eq!(
        load_linear(&loader, "l0.q_proj", TensorDType::Q8_0, (128, 128))
            .unwrap()
            .dtype(),
        TensorDType::Q8_0
    );
    let (q_only, gate_only) = load_deinterleaved_q_gate(
        &loader,
        "l0.q_gated",
        2,
        64,
        TensorDType::W4A16G128,
        (128, 128),
    )
    .unwrap();
    assert_eq!(
        (
            q_only.rows(),
            q_only.cols(),
            gate_only.rows(),
            gate_only.cols()
        ),
        (128, 128, 128, 128)
    );
    let gu = load_fused_gate_up(
        &loader,
        "l0.gate_proj",
        "l0.up_proj",
        TensorDType::W4A16G128,
        (128, 128),
    )
    .unwrap();
    assert_eq!((gu.rows(), gu.cols()), (256, 128));
    assert!((load_norm_f32(&loader, "l0.norm.weight", true).unwrap()[0] - 1.5).abs() < 1e-3);

    let (gu_bank, dn_bank) = load_moe_experts_layer(
        &loader,
        "model.layers.",
        0,
        2,
        128,
        128,
        MoeQuantMode::W4a16G128,
        (128, 128),
    )
    .unwrap();
    assert_eq!(
        (gu_bank.dtype(), dn_bank.dtype()),
        (TensorDType::W4A16G128, TensorDType::W4A16G128)
    );
    let PackedExpertBank::W4a16 {
        num_experts,
        rows_per_expert,
        cols,
        qw,
        sc,
    } = dn_bank
    else {
        panic!("expected W4a16 expert bank");
    };
    assert_eq!((num_experts, rows_per_expert, cols), (2, 128, 128));
    assert_eq!(
        dequantize_unpack_w4a16_g128(&qw[..qw.len() / 2], &sc[..sc.len() / 2], 128, 128)
            .unwrap()
            .len(),
        128 * 128
    );

    let dhc = load_dynamic_hc(&loader, "hc", false, true).unwrap();
    assert_eq!((dhc.lowrank, dhc.up_k_pad), (32, 128));
    assert!(dhc.inject_f16.is_some());

    let ple_proj = load_ple_proj(&loader, "model.layers.", 1, false).unwrap();
    assert_eq!((ple_proj.key_rows, ple_proj.val_rows), (256, 128));
    let ple_meta = load_ple_meta(&loader, "model.layers.", 1, 151645).unwrap();
    assert_eq!(
        (ple_meta.ngram_size, ple_meta.n_heads, ple_meta.conv_k),
        (3, 4, 4)
    );

    let span = loader
        .tensor_file_span("model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight")
        .unwrap();
    let hf_ple = HfPleMeta {
        proj_dtype: TensorDType::W4A16G128,
        conv_k: 4,
        ple_dim: 16,
        total_rows: 16,
        shards: vec![HfPleShardSpan {
            shard_index: 0,
            path: span.path,
            byte_offset: span.byte_offset,
            byte_len: span.byte_len,
            row_start: 0,
            row_count: 16,
            dtype: HfPleDtype::Bf16,
        }],
        weight_scale: None,
        eos_token_id: 248_044,
    };
    let q8_bytes = pack_ple_ram_table(&hf_ple, PleRamQuant::Q8_0).unwrap();
    assert_eq!(q8_bytes.len(), 16 * 18);
    let mut row0_out = vec![0.0f32; 16];
    dequantize_ple_q8_row(&q8_bytes[..18], &mut row0_out, 16).unwrap();
    assert!((row0_out[0] - ple_shard[0]).abs() < 0.05);
    assert_eq!(
        pack_ple_ram_table(&hf_ple, PleRamQuant::W4a16)
            .unwrap()
            .len(),
        16 * 10
    );
}

#[test]
fn embedded_mtp_detects_unfused_2d_autoround_experts() {
    let dir = TempDir::new().unwrap();
    let cfg = r#"{
        "architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 256, "num_hidden_layers": 4, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 64, "intermediate_size": 512,
            "moe_intermediate_size": 128, "shared_expert_intermediate_size": 128,
            "num_experts": 4, "num_experts_per_tok": 2, "vocab_size": 1024,
            "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "full_attention_interval": 4,
            "linear_num_key_heads": 2, "linear_key_head_dim": 32,
            "linear_num_value_heads": 4, "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4,
            "hc_count": 4, "hc_lowrank": 32
        }
    }"#;
    fs::write(dir.path().join("config.json"), cfg).unwrap();
    write_st(
        &dir.path().join("model.safetensors"),
        &[bf16_fill("lm_head.weight", vec![1024, 256], 0.01)],
    );

    let mut extra = build_mtp_core_entries();
    write_st(&dir.path().join("model_extra_tensors.safetensors"), &extra);
    assert!(!dir_has_embedded_mtp(dir.path()));

    extra.extend([
        bf16_fill(
            "mtp.layers.0.mlp.experts.0.gate_proj.weight",
            vec![4, 4],
            0.25,
        ),
        bf16_fill(
            "mtp.layers.0.mlp.experts.0.up_proj.weight",
            vec![4, 4],
            0.25,
        ),
        bf16_fill(
            "mtp.layers.0.mlp.experts.0.down_proj.weight",
            vec![4, 4],
            0.25,
        ),
    ]);
    write_st(&dir.path().join("model_extra_tensors.safetensors"), &extra);
    assert!(dir_has_embedded_mtp(dir.path()));
    let manifest = inspect_hf_dir(dir.path()).unwrap();
    assert!(manifest.has_embedded_mtp);
    assert_eq!(manifest.draft_family, Some(HfDraftFamily::Qwen4Mtp));
}

#[test]
fn load_inkling_experts_mxfp8_applies_ue8m0_scales_and_rejects_missing_scale() {
    let dir = TempDir::new().unwrap();
    // FP8 E4M3FN byte 0x38 == +1.0; UE8M0 byte 124 == 0.125, 123 == 0.0625.
    write_st(
        &dir.path().join("model.safetensors"),
        &[
            fp8_ones(
                "model.llm.layers.20.mlp.experts.w13_weight",
                vec![2, 256, 128],
            ),
            st_entry(
                "model.llm.layers.20.mlp.experts.w13_weight_scale",
                "U8",
                vec![2, 256, 4],
                vec![124u8; 2 * 256 * 4],
            ),
            fp8_ones(
                "model.llm.layers.20.mlp.experts.w2_weight",
                vec![2, 128, 128],
            ),
            st_entry(
                "model.llm.layers.20.mlp.experts.w2_weight_scale",
                "U8",
                vec![2, 128, 4],
                vec![123u8; 2 * 128 * 4],
            ),
            fp8_ones(
                "model.llm.layers.21.mlp.experts.w13_weight",
                vec![2, 256, 128],
            ),
        ],
    );
    let loader = SafetensorsLoader::open(dir.path()).unwrap();
    let (sh13, vals13) =
        load_inkling_f32(&loader, "model.llm.layers.20.mlp.experts.w13_weight").unwrap();
    assert_eq!(sh13, vec![2, 256, 128]);
    assert!((vals13[0] - 0.125).abs() < 1e-6);

    let (gu_bank, dn_bank) =
        load_inkling_experts_layer(&loader, "model.llm.layers.", 20, 2, 128, 128).unwrap();
    let PackedExpertBank::W4a16 { qw, sc, .. } = dn_bank else {
        panic!("expected W4a16")
    };
    assert_eq!(gu_bank.dtype(), TensorDType::W4A16G128);
    let e0_recon =
        dequantize_unpack_w4a16_g128(&qw[..qw.len() / 2], &sc[..sc.len() / 2], 128, 128).unwrap();
    assert!((e0_recon[0] - 0.0625).abs() < 0.01);
    assert!(load_inkling_f32(&loader, "model.llm.layers.21.mlp.experts.w13_weight").is_err());
}

#[test]
fn has_available_draft_and_resolve_tokenizer_path_cover_all_tiers() {
    let dir = TempDir::new().unwrap();
    assert!(!xedeek_hf::has_available_draft(dir.path(), None));
    assert!(!xedeek_hf::has_available_draft(
        dir.path(),
        Some(Path::new(""))
    ));
    assert!(xedeek_hf::has_available_draft(
        dir.path(),
        Some(Path::new("/tmp/custom-draft"))
    ));

    write_st(
        &dir.path().join(MTP_TENSORS_FILENAME),
        &[
            f32_fill("markov_head.markov_w1.weight", vec![4], 0.0),
            f32_fill("fuse_weight", vec![4], 0.0),
        ],
    );
    assert!(xedeek_hf::has_available_draft(dir.path(), None));

    assert_eq!(xedeek_hf::resolve_tokenizer_path(dir.path(), None), None);
    let compat_tok = dir.path().join("tokenizer-compat/tokenizer.json");
    fs::create_dir_all(compat_tok.parent().unwrap()).unwrap();
    fs::write(&compat_tok, "{}").unwrap();
    assert_eq!(
        xedeek_hf::resolve_tokenizer_path(dir.path(), None),
        Some(compat_tok)
    );

    let primary_tok = dir.path().join("tokenizer.json");
    fs::write(&primary_tok, "{}").unwrap();
    assert_eq!(
        xedeek_hf::resolve_tokenizer_path(dir.path(), Some(Path::new(""))),
        Some(primary_tok)
    );
    assert_eq!(
        xedeek_hf::resolve_tokenizer_path(dir.path(), Some(Path::new("/custom/tok.json"))),
        Some(std::path::PathBuf::from("/custom/tok.json"))
    );
}

#[test]
fn inspect_dflash2_supports_8_aux_layers_and_rope_parameters_theta() {
    let dir = TempDir::new().unwrap();
    let cfg = r#"{
        "architectures": ["DFlashDraftModel"], "model_type": "qwen3",
        "hidden_size": 256, "intermediate_size": 512, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "vocab_size": 1024,
        "rope_parameters": { "rope_theta": 10000000, "rope_type": "default" },
        "dflash_config": { "block_size": 16, "mask_token_id": 248077, "target_layer_ids": [1, 10, 18, 27, 35, 44, 52, 61] }
    }"#;
    fs::write(dir.path().join("config.json"), cfg).unwrap();
    write_st(
        &dir.path().join("model.safetensors"),
        &[bf16_zeros("fc.weight", vec![256, 2048])],
    );

    let manifest = inspect_hf_draft_dir(dir.path()).unwrap();
    assert_eq!(manifest.config.num_aux_layers, 8);
    assert_eq!(
        manifest.config.aux_layers(),
        &[1, 10, 18, 27, 35, 44, 52, 61]
    );
    assert!((manifest.config.rope_theta - 10_000_000.0).abs() < 1.0);
    assert_eq!(manifest.dflash2.expect("dflash2").mask_token_id, 248_077);

    fs::write(
        dir.path().join("config.json"),
        cfg.replace(
            "[1, 10, 18, 27, 35, 44, 52, 61]",
            "[1, 2, 3, 4, 5, 6, 7, 8, 9]",
        ),
    )
    .unwrap();
    assert!(inspect_hf_draft_dir(dir.path()).is_err());
}

#[test]
fn load_tensor_f16_bytes_applies_fp8_weight_scale_inv_and_scalar_scale() {
    let dir = TempDir::new().unwrap();
    write_st(
        &dir.path().join("model.safetensors"),
        &[
            fp8_ones("model.layers.0.mlp.gate.weight", vec![2, 4]),
            f32_vals(
                "model.layers.0.mlp.gate.weight_scale_inv",
                vec![1, 2],
                &[0.5, 2.0],
            ),
            fp8_ones("model.layers.0.linear_attn.in_proj_a.weight", vec![2, 2]),
            f32_vals(
                "model.layers.0.linear_attn.in_proj_a.weight_scale",
                vec![1],
                &[0.25],
            ),
        ],
    );
    let loader = SafetensorsLoader::open(dir.path()).unwrap();
    let (gate_sh, gate_f16) =
        load_tensor_f16_bytes(&loader, "model.layers.0.mlp.gate.weight").unwrap();
    assert_eq!(gate_sh, vec![2, 4]);
    assert!(
        (le_f16_to_f32(&gate_f16, 0) - 0.5).abs() < 1e-3
            && (le_f16_to_f32(&gate_f16, 1) - 0.5).abs() < 1e-3
    );
    assert!(
        (le_f16_to_f32(&gate_f16, 2) - 2.0).abs() < 1e-3
            && (le_f16_to_f32(&gate_f16, 3) - 2.0).abs() < 1e-3
    );
    assert!(
        (le_f16_to_f32(&gate_f16, 4) - 0.5).abs() < 1e-3
            && (le_f16_to_f32(&gate_f16, 7) - 2.0).abs() < 1e-3
    );

    let (a_sh, a_f16) =
        load_tensor_f16_bytes(&loader, "model.layers.0.linear_attn.in_proj_a.weight").unwrap();
    assert_eq!(a_sh, vec![2, 2]);
    assert!(
        (le_f16_to_f32(&a_f16, 0) - 0.25).abs() < 1e-3
            && (le_f16_to_f32(&a_f16, 3) - 0.25).abs() < 1e-3
    );
}

#[test]
fn dhc_and_ple_support_fp8_scales_and_prequant_autoround() {
    // 1. Blockwise FP8 DHC + FP8 PLE key/value projections.
    let fp8_dir = TempDir::new().unwrap();
    write_st(
        &fp8_dir.path().join("model.safetensors"),
        &[
            fp8_ones("hc.input_mix_weight_down.weight", vec![128, 512]),
            f32_vals(
                "hc.input_mix_weight_down.weight_scale_inv",
                vec![1, 4],
                &[0.5; 4],
            ),
            fp8_ones("hc.input_mix_weight_up.weight", vec![512, 128]),
            f32_vals(
                "hc.input_mix_weight_up.weight_scale_inv",
                vec![4, 1],
                &[0.25; 4],
            ),
            fp8_ones("hc.block_inject_weight.weight", vec![4, 512]),
            f32_vals("hc.block_inject_weight.weight_scale", vec![1], &[0.75]),
            fp8_ones("model.layers.1.ple.key_proj.weight", vec![512, 128]),
            f32_vals(
                "model.layers.1.ple.key_proj.weight_scale_inv",
                vec![4, 1],
                &[0.5; 4],
            ),
            fp8_ones("model.layers.1.ple.value_proj.weight", vec![128, 128]),
            f32_vals(
                "model.layers.1.ple.value_proj.weight_scale_inv",
                vec![1, 1],
                &[0.25],
            ),
        ],
    );
    let fp8_loader = SafetensorsLoader::open(fp8_dir.path()).unwrap();
    let dhc_fp8 = load_dynamic_hc(&fp8_loader, "hc", false, true).unwrap();
    assert_eq!(
        (dhc_fp8.dtype, dhc_fp8.lowrank, dhc_fp8.up_k_pad),
        (TensorDType::W4A16G128, 128, 128)
    );
    let down_deq = dequantize_unpack_w4a16_g128(
        bytemuck::cast_slice(&dhc_fp8.down_qw),
        bytemuck::cast_slice(&dhc_fp8.down_sc),
        128,
        512,
    )
    .unwrap();
    assert!((down_deq[0] - 0.5).abs() < 0.05);
    assert!((le_f16_to_f32(&dhc_fp8.inject_f16.unwrap(), 0) - 0.75).abs() < 1e-3);

    let ple_fp8 = load_ple_proj(&fp8_loader, "model.layers.", 1, false).unwrap();
    let ple_key_deq = dequantize_unpack_w4a16_g128(
        bytemuck::cast_slice(&ple_fp8.key_qw),
        bytemuck::cast_slice(&ple_fp8.key_sc),
        512,
        128,
    )
    .unwrap();
    assert!((ple_key_deq[0] - 0.5).abs() < 0.05);

    // 2. Pre-quantized AutoRound DHC + PLE projections.
    let ar_dir = TempDir::new().unwrap();
    let cfg = r#"{
        "model_type": "qwen3_next", "num_hidden_layers": 2, "hidden_size": 128,
        "num_attention_heads": 1, "num_key_value_heads": 1, "head_dim": 128, "vocab_size": 256,
        "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 128,
        "linear_num_key_heads": 1, "linear_num_value_heads": 2, "linear_value_head_dim": 128,
        "hc_count": 4, "hc_lowrank": 128, "ple_layer_ids": [2],
        "ngram_size": 3, "heads_per_ngram": 8, "ple_embed_dim": 128,
        "quantization_config": { "quant_method": "auto-round", "bits": 4, "group_size": 128, "sym": true }
    }"#;
    fs::write(ar_dir.path().join("config.json"), cfg).unwrap();
    let mut ar_entries = Vec::new();
    ar_entries.extend(autoround_sym_w4_entries(
        "model.layers.0.attn_hyper_connection.input_mix_weight_down",
        128,
        512,
        10,
        0.25,
    ));
    ar_entries.extend(autoround_sym_w4_entries(
        "model.layers.0.attn_hyper_connection.input_mix_weight_up",
        512,
        128,
        12,
        0.25,
    ));
    ar_entries.extend(autoround_sym_w4_entries(
        "model.hyper_connection_mixer.input_mix_weight_down",
        128,
        512,
        10,
        0.25,
    ));
    ar_entries.extend(autoround_sym_w4_entries(
        "model.layers.1.ple.key_proj",
        512,
        128,
        10,
        0.25,
    ));
    ar_entries.extend(autoround_sym_w4_entries(
        "model.layers.1.ple.value_proj",
        128,
        128,
        12,
        0.25,
    ));
    ar_entries.push(bf16_zeros(
        "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
        vec![4, 8],
    ));
    write_st(&ar_dir.path().join("model.safetensors"), &ar_entries);

    let manifest = inspect_hf_dir(ar_dir.path()).unwrap();
    assert_eq!(manifest.family, ModelFamily::FlashNextMoe);
    let l0_dhc = manifest.layer_dhc[0].expect("l0 dhc");
    assert_eq!(
        (l0_dhc.lowrank, l0_dhc.up_k_pad, l0_dhc.dtype),
        (128, 128, TensorDType::W4A16G128)
    );
    assert_eq!(manifest.final_dhc.expect("final dhc").lowrank, 128);
    let ple_meta = manifest.ple_meta.expect("ple");
    assert_eq!(
        (ple_meta.proj_dtype, ple_meta.ple_dim),
        (TensorDType::W4A16G128, 8)
    );

    let ar_loader = SafetensorsLoader::open(ar_dir.path()).unwrap();
    let ar_dhc = load_dynamic_hc(
        &ar_loader,
        "model.layers.0.attn_hyper_connection",
        false,
        false,
    )
    .unwrap();
    let ar_down = dequantize_unpack_w4a16_g128(
        bytemuck::cast_slice(&ar_dhc.down_qw),
        bytemuck::cast_slice(&ar_dhc.down_sc),
        128,
        512,
    )
    .unwrap();
    assert!((ar_down[0] - 0.5).abs() < 1e-4);
    let ar_ple = load_ple_proj(&ar_loader, "model.layers.", 1, false).unwrap();
    let ar_val = dequantize_unpack_w4a16_g128(
        bytemuck::cast_slice(&ar_ple.val_qw),
        bytemuck::cast_slice(&ar_ple.val_sc),
        128,
        128,
    )
    .unwrap();
    assert!((ar_val[0] - 1.0).abs() < 1e-4);
}

#[test]
fn inspect_qwen38_flash_next_180b_manifest_full_geometry() {
    let dir = TempDir::new().unwrap();
    let cfg = r#"{
        "model_type": "qwen3_next", "num_hidden_layers": 48, "hidden_size": 2560,
        "moe_intermediate_size": 640, "shared_expert_intermediate_size": 640,
        "num_attention_heads": 24, "num_key_value_heads": 2, "head_dim": 256,
        "partial_rotary_factor": 0.25, "vocab_size": 248320, "max_position_embeddings": 262144,
        "num_experts": 512, "num_experts_per_tok": 10, "full_attention_interval": 4,
        "linear_num_key_heads": 16, "linear_num_value_heads": 48, "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4, "indexer_n_heads": 4, "indexer_head_dim": 128,
        "indexer_compress_ratio": 4, "indexer_budget": 2048,
        "hc_count": 4, "hc_lowrank": 320, "ple_layer_ids": [2],
        "ngram_size": 3, "heads_per_ngram": 8, "ple_embed_dim": 2560,
        "quantization_config": {
            "quant_method": "auto-round", "bits": 4, "group_size": 128, "sym": true,
            "extra_config": {
                "model.layers.0.mlp.experts.0.gate_proj": {"bits": 3, "group_size": 64, "sym": true},
                "model.layers.0.mlp.experts.0.up_proj": {"bits": 3, "group_size": 64, "sym": true},
                "model.layers.0.mlp.experts.0.down_proj": {"bits": 4, "group_size": 128, "sym": true}
            }
        }
    }"#;
    fs::write(dir.path().join("config.json"), cfg).unwrap();
    write_st(
        &dir.path().join("model.safetensors"),
        &[
            bf16_zeros(
                "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
                vec![320, 4],
            ),
            bf16_zeros(
                "model.layers.0.attn_hyper_connection.block_inject_weight.weight",
                vec![4, 4],
            ),
            bf16_zeros(
                "model.hyper_connection_mixer.input_mix_weight_down.weight",
                vec![320, 4],
            ),
            bf16_zeros("model.layers.1.ple.key_proj.weight", vec![4, 4]),
            st_entry(
                "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
                "F8_E4M3",
                vec![2, 160],
                vec![0u8; 320],
            ),
        ],
    );
    let m = inspect_hf_dir(dir.path()).unwrap();
    assert_eq!(
        (
            m.family,
            m.config.num_hidden_layers,
            m.config.hidden_size,
            m.config.num_experts,
            m.config.num_experts_per_tok
        ),
        (ModelFamily::FlashNextMoe, 48, 2560, 512, 10)
    );
    assert_eq!(
        (
            m.config.moe_intermediate_size,
            m.config.shared_inter,
            m.config.num_attention_heads,
            m.config.num_key_value_heads,
            m.config.head_dim
        ),
        (640, 640, 24, 2, 256)
    );
    assert_eq!(
        (
            m.config.gdn_num_k_heads,
            m.config.gdn_num_v_heads,
            m.config.ple_dim,
            m.gu_dtype,
            m.dn_dtype
        ),
        (16, 48, 160, TensorDType::W3A16G64, TensorDType::W4A16G128)
    );
    let dhc0 = m.layer_dhc[0].expect("l0 dhc");
    assert_eq!(
        (dhc0.lowrank, dhc0.up_k_pad, dhc0.has_inject),
        (320, 384, true)
    );
    let fhc = m.final_dhc.expect("final dhc");
    assert_eq!((fhc.lowrank, fhc.up_k_pad), (320, 384));
    let ple = m.ple_meta.expect("ple");
    assert_eq!(
        (ple.ple_dim, ple.shards[0].dtype),
        (160, HfPleDtype::Fp8E4M3)
    );
}

#[test]
fn inspect_llama3_and_mistral_dense_manifests_and_boundary_rejections() {
    // 1. Llama-3.1-8B-Instruct
    let llama_dir = TempDir::new().unwrap();
    let llama_cfg = r#"{
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "num_hidden_layers": 32, "hidden_size": 4096, "intermediate_size": 14336,
        "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
        "vocab_size": 128256, "max_position_embeddings": 131072, "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0, "attention_bias": false, "mlp_bias": false, "tie_word_embeddings": false,
        "quantization_config": { "quant_method": "auto-round", "bits": 4, "group_size": 128, "sym": true }
    }"#;
    fs::write(llama_dir.path().join("config.json"), llama_cfg).unwrap();
    let mut llama_entries = vec![
        bf16_zeros("model.embed_tokens.weight", vec![16, 128]),
        bf16_fill("model.layers.0.input_layernorm.weight", vec![128], 1.0),
    ];
    llama_entries.extend(autoround_sym_w4_entries(
        "model.layers.0.self_attn.q_proj",
        128,
        128,
        10,
        0.25,
    ));
    llama_entries.extend(autoround_sym_w4_entries(
        "model.layers.0.self_attn.k_proj",
        128,
        128,
        10,
        0.25,
    ));
    llama_entries.extend(autoround_sym_w4_entries(
        "model.layers.0.self_attn.v_proj",
        128,
        128,
        10,
        0.25,
    ));
    write_st(&llama_dir.path().join("model.safetensors"), &llama_entries);

    let llama_m = inspect_hf_dir(llama_dir.path()).unwrap();
    assert_eq!(
        (
            llama_m.family,
            llama_m.config.head_dim,
            llama_m.config.has_qk_norm,
            llama_m.layer_prefix.as_str()
        ),
        (ModelFamily::Qwen3Dense, 128, false, "model.layers.")
    );
    assert!((llama_m.config.rope_theta - 500_000.0).abs() < 1.0);
    let llama_loader = SafetensorsLoader::open(llama_dir.path()).unwrap();
    let fused_qkv = load_fused_qkv(
        &llama_loader,
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
        TensorDType::W4A16G128,
        (128, 128),
    )
    .unwrap();
    assert_eq!(
        (fused_qkv.dtype(), fused_qkv.rows(), fused_qkv.cols()),
        (TensorDType::W4A16G128, 384, 128)
    );

    // 2. Llama-3 FP8 checkpoint
    let llama_fp8_dir = TempDir::new().unwrap();
    fs::write(
        llama_fp8_dir.path().join("config.json"),
        r#"{
        "model_type": "llama", "num_hidden_layers": 2, "hidden_size": 256, "intermediate_size": 512,
        "num_attention_heads": 2, "num_key_value_heads": 2, "vocab_size": 128256,
        "rope_parameters": { "rope_theta": 500000.0 }
    }"#,
    )
    .unwrap();
    write_st(
        &llama_fp8_dir.path().join("model.safetensors"),
        &[
            fp8_ones("model.layers.0.self_attn.q_proj.weight", vec![256, 256]),
            f32_vals(
                "model.layers.0.self_attn.q_proj.weight_scale_inv",
                vec![2, 2],
                &[0.5; 4],
            ),
        ],
    );
    let fp8_m = inspect_hf_dir(llama_fp8_dir.path()).unwrap();
    assert_eq!(
        (fp8_m.family, fp8_m.config.head_dim),
        (ModelFamily::Qwen3Dense, 128)
    );
    assert!((fp8_m.config.rope_theta - 500_000.0).abs() < 1.0);
    let fp8_loader = SafetensorsLoader::open(llama_fp8_dir.path()).unwrap();
    assert_eq!(
        load_linear(
            &fp8_loader,
            "model.layers.0.self_attn.q_proj",
            TensorDType::W4A16G128,
            (128, 128)
        )
        .unwrap()
        .dtype(),
        TensorDType::W4A16G128
    );

    // 3. Mistral-Small-24B
    let mistral_dir = TempDir::new().unwrap();
    let mistral_cfg = r#"{
        "architectures": ["MistralForCausalLM"], "model_type": "mistral",
        "num_hidden_layers": 40, "hidden_size": 5120, "intermediate_size": 32768,
        "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
        "vocab_size": 131072, "max_position_embeddings": 32768, "rms_norm_eps": 1e-5,
        "rope_theta": 100000000.0, "sliding_window": null,
        "quantization_config": { "quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "desc_act": false }
    }"#;
    fs::write(mistral_dir.path().join("config.json"), mistral_cfg).unwrap();
    write_st(
        &mistral_dir.path().join("model.safetensors"),
        &[bf16_zeros("model.embed_tokens.weight", vec![16, 128])],
    );
    let mistral_m = inspect_hf_dir(mistral_dir.path()).unwrap();
    assert_eq!(
        (
            mistral_m.family,
            mistral_m.config.head_dim,
            mistral_m.config.hidden_size,
            mistral_m.config.has_qk_norm
        ),
        (ModelFamily::Qwen3Dense, 128, 5120, false)
    );

    // 4. Explicit boundary rejections
    fs::write(
        mistral_dir.path().join("config.json"),
        mistral_cfg.replace("\"sliding_window\": null", "\"sliding_window\": 4096"),
    )
    .unwrap();
    assert!(inspect_hf_dir(mistral_dir.path())
        .unwrap_err()
        .to_string()
        .contains("sliding_window"));
    fs::write(
        llama_dir.path().join("config.json"),
        llama_cfg.replace("\"head_dim\": 128", "\"head_dim\": 64"),
    )
    .unwrap();
    assert!(inspect_hf_dir(llama_dir.path())
        .unwrap_err()
        .to_string()
        .contains("head_dim=128"));
    fs::write(
        llama_dir.path().join("config.json"),
        llama_cfg.replace("\"attention_bias\": false", "\"attention_bias\": true"),
    )
    .unwrap();
    assert!(inspect_hf_dir(llama_dir.path())
        .unwrap_err()
        .to_string()
        .contains("attention_bias"));
    fs::write(
        llama_dir.path().join("config.json"),
        llama_cfg.replace("\"mlp_bias\": false", "\"mlp_bias\": true"),
    )
    .unwrap();
    assert!(inspect_hf_dir(llama_dir.path())
        .unwrap_err()
        .to_string()
        .contains("mlp_bias"));
    fs::write(
        mistral_dir.path().join("config.json"),
        mistral_cfg.replace("\"model_type\": \"mistral\"", "\"model_type\": \"mixtral\""),
    )
    .unwrap();
    assert!(inspect_hf_dir(mistral_dir.path())
        .unwrap_err()
        .to_string()
        .contains("unsupported"));
}

#[test]
fn inspect_qwen35_35b_a3b_and_qwen3_coder_next_manifests_without_dhc_ple_indexer() {
    // 1. Qwen3.5-35B-A3B
    let q35_dir = TempDir::new().unwrap();
    let q35_cfg = r#"{
        "architectures": ["Qwen3_5MoeForConditionalGeneration"], "model_type": "qwen3_5_moe",
        "text_config": {
            "model_type": "qwen3_5_moe_text", "num_hidden_layers": 8, "hidden_size": 2048,
            "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
            "vocab_size": 248320, "max_position_embeddings": 262144, "rms_norm_eps": 1e-6,
            "rope_parameters": { "rope_theta": 10000000.0, "partial_rotary_factor": 0.25 },
            "num_experts": 256, "num_experts_per_tok": 8, "linear_num_key_heads": 16,
            "linear_num_value_heads": 32, "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
            "layer_types": ["linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention"]
        }
    }"#;
    fs::write(q35_dir.path().join("config.json"), q35_cfg).unwrap();
    write_st(
        &q35_dir.path().join("model.safetensors"),
        &[
            bf16_zeros("model.language_model.embed_tokens.weight", vec![16, 128]),
            bf16_zeros("lm_head.weight", vec![16, 128]),
        ],
    );
    let q35_m = inspect_hf_dir(q35_dir.path()).unwrap();
    assert_eq!(
        (
            q35_m.family,
            q35_m.layer_prefix.as_str(),
            q35_m.config.num_hidden_layers,
            q35_m.config.full_attn_stride
        ),
        (
            ModelFamily::FlashNextMoe,
            "model.language_model.layers.",
            8,
            4
        )
    );
    assert_eq!(
        (
            q35_m.config.num_experts,
            q35_m.config.num_experts_per_tok,
            q35_m.config.moe_intermediate_size,
            q35_m.config.shared_inter
        ),
        (256, 8, 512, 512)
    );
    assert_eq!(
        (
            q35_m.config.partial_rotary_dim,
            q35_m.config.qsa_indexer_heads,
            q35_m.config.ple_heads,
            q35_m.config.ple_dim,
            q35_m.config.hc_count
        ),
        (64, 0, 0, 0, 4)
    );
    assert!(q35_m.ple_meta.is_none() && q35_m.final_dhc.is_none() && q35_m.layer_dhc[0].is_none());

    // 2. Qwen3-Coder-Next
    let coder_dir = TempDir::new().unwrap();
    let coder_cfg = r#"{
        "architectures": ["Qwen3NextForCausalLM"], "model_type": "qwen3_next",
        "num_hidden_layers": 48, "hidden_size": 2048, "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512, "num_attention_heads": 16, "num_key_value_heads": 2,
        "head_dim": 256, "partial_rotary_factor": 0.25, "vocab_size": 151936,
        "max_position_embeddings": 262144, "rms_norm_eps": 1e-6, "rope_theta": 10000000.0,
        "num_experts": 512, "num_experts_per_tok": 10, "full_attention_interval": 4,
        "linear_num_key_heads": 16, "linear_num_value_heads": 32,
        "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4
    }"#;
    fs::write(coder_dir.path().join("config.json"), coder_cfg).unwrap();
    write_st(
        &coder_dir.path().join("model.safetensors"),
        &[bf16_zeros("model.embed_tokens.weight", vec![16, 128])],
    );
    let coder_m = inspect_hf_dir(coder_dir.path()).unwrap();
    assert_eq!(
        (
            coder_m.family,
            coder_m.layer_prefix.as_str(),
            coder_m.config.num_hidden_layers,
            coder_m.config.num_experts,
            coder_m.config.num_experts_per_tok
        ),
        (ModelFamily::FlashNextMoe, "model.layers.", 48, 512, 10)
    );
    assert_eq!(
        (
            coder_m.config.shared_inter,
            coder_m.config.qsa_indexer_heads,
            coder_m.config.ple_heads
        ),
        (512, 0, 0)
    );
    assert!(
        coder_m.ple_meta.is_none() && coder_m.final_dhc.is_none() && coder_m.layer_dhc[0].is_none()
    );

    // 3. Explicit boundary errors
    fs::write(q35_dir.path().join("config.json"), q35_cfg.replace(
        r#"["linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention"]"#,
        r#"["linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention"]"#,
    )).unwrap();
    assert!(inspect_hf_dir(q35_dir.path()).is_err());

    fs::write(
        coder_dir.path().join("config.json"),
        coder_cfg.replace(
            "\"linear_key_head_dim\": 128",
            "\"linear_key_head_dim\": 64",
        ),
    )
    .unwrap();
    assert!(inspect_hf_dir(coder_dir.path()).is_err());
}

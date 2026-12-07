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

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn i64_to_le_bytes(vals: &[i64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn make_deterministic_matrix(rows: usize, cols: usize, scale: f32) -> Vec<f32> {
    (0..rows * cols)
        .map(|i| {
            let x = ((i.wrapping_mul(2654435761) >> 20) & 0xFF) as f32 / 128.0 - 1.0;
            x * scale
        })
        .collect()
}

fn write_st(path: &Path, entries: &[(String, &'static str, Vec<usize>, Vec<u8>)]) {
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
) -> (String, &'static str, Vec<usize>, Vec<u8>) {
    (name.into(), dtype, shape, data)
}

fn build_dspark_entries() -> Vec<(String, &'static str, Vec<usize>, Vec<u8>)> {
    let mut entries = vec![
        st_entry(
            "fuse_weight",
            "BF16",
            vec![4, 4],
            f32_to_bf16_bytes(&[0.25; 16]),
        ),
        st_entry(
            "mask_embed",
            "BF16",
            vec![256],
            f32_to_bf16_bytes(&vec![0.1; 256]),
        ),
        st_entry(
            "norm.weight",
            "BF16",
            vec![256],
            f32_to_bf16_bytes(&vec![1.0; 256]),
        ),
        st_entry(
            "markov_head.dflare_norm.weight",
            "BF16",
            vec![256],
            f32_to_bf16_bytes(&vec![1.0; 256]),
        ),
        st_entry(
            "markov_head.hidden_out.weight",
            "BF16",
            vec![256, 16],
            f32_to_bf16_bytes(&vec![0.01; 256 * 16]),
        ),
        st_entry(
            "markov_head.hidden_out.bias",
            "BF16",
            vec![256],
            f32_to_bf16_bytes(&vec![0.0; 256]),
        ),
        st_entry(
            "markov_head.markov_w1.weight",
            "BF16",
            vec![64, 16],
            f32_to_bf16_bytes(&vec![0.02; 64 * 16]),
        ),
        st_entry(
            "markov_head.rnn_proj.weight",
            "BF16",
            vec![48, 2 * 16 + 2 * 256],
            f32_to_bf16_bytes(&vec![0.03; 48 * (2 * 16 + 2 * 256)]),
        ),
        st_entry(
            "markov_head.rnn_proj.bias",
            "BF16",
            vec![48],
            f32_to_bf16_bytes(&[0.0; 48]),
        ),
    ];
    for l in 0..3 {
        let lp = format!("layers.{l}");
        entries.extend([
            st_entry(
                format!("{lp}.input_layernorm.weight"),
                "BF16",
                vec![256],
                f32_to_bf16_bytes(&vec![1.0; 256]),
            ),
            st_entry(
                format!("{lp}.dflare_norm.weight"),
                "BF16",
                vec![256],
                f32_to_bf16_bytes(&vec![1.0; 256]),
            ),
            st_entry(
                format!("{lp}.post_attention_layernorm.weight"),
                "BF16",
                vec![256],
                f32_to_bf16_bytes(&vec![1.0; 256]),
            ),
            st_entry(
                format!("{lp}.self_attn.q_proj.weight"),
                "BF16",
                vec![256, 256],
                f32_to_bf16_bytes(&vec![0.01; 256 * 256]),
            ),
            st_entry(
                format!("{lp}.self_attn.k_proj.weight"),
                "BF16",
                vec![128, 256],
                f32_to_bf16_bytes(&vec![0.01; 128 * 256]),
            ),
            st_entry(
                format!("{lp}.self_attn.v_proj.weight"),
                "BF16",
                vec![128, 256],
                f32_to_bf16_bytes(&vec![0.01; 128 * 256]),
            ),
            st_entry(
                format!("{lp}.self_attn.k_proj_ctx.weight"),
                "BF16",
                vec![128, 256],
                f32_to_bf16_bytes(&vec![0.01; 128 * 256]),
            ),
            st_entry(
                format!("{lp}.self_attn.v_proj_ctx.weight"),
                "BF16",
                vec![128, 256],
                f32_to_bf16_bytes(&vec![0.01; 128 * 256]),
            ),
            st_entry(
                format!("{lp}.self_attn.o_proj.weight"),
                "BF16",
                vec![256, 256],
                f32_to_bf16_bytes(&vec![0.01; 256 * 256]),
            ),
            st_entry(
                format!("{lp}.self_attn.q_norm.weight"),
                "BF16",
                vec![64],
                f32_to_bf16_bytes(&vec![1.0; 64]),
            ),
            st_entry(
                format!("{lp}.self_attn.k_norm.weight"),
                "BF16",
                vec![64],
                f32_to_bf16_bytes(&vec![1.0; 64]),
            ),
            st_entry(
                format!("{lp}.self_attn.k_norm_ctx.weight"),
                "BF16",
                vec![64],
                f32_to_bf16_bytes(&vec![1.0; 64]),
            ),
            st_entry(
                format!("{lp}.mlp.gate_proj.weight"),
                "BF16",
                vec![128, 256],
                f32_to_bf16_bytes(&vec![0.125; 128 * 256]),
            ),
            st_entry(
                format!("{lp}.mlp.up_proj.weight"),
                "BF16",
                vec![128, 256],
                f32_to_bf16_bytes(&vec![0.5; 128 * 256]),
            ),
            st_entry(
                format!("{lp}.mlp.down_proj.weight"),
                "BF16",
                vec![256, 128],
                f32_to_bf16_bytes(&vec![0.01; 256 * 128]),
            ),
        ]);
    }
    entries
}

#[test]
fn inspect_hf_dir_detects_qwen38_flash_next_ple_mtp_vision_and_fingerprint() {
    let dir = TempDir::new().expect("tempdir");
    let cfg = r#"{
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 256,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "intermediate_size": 512,
            "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 128,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "vocab_size": 1024,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "full_attention_interval": 4,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 32,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "hc_count": 4,
            "hc_lowrank": 32,
            "ple_layer_ids": [2],
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ple_embed_dim": 256
        }
    }"#;
    fs::write(dir.path().join("config.json"), cfg).expect("write config");

    let ple_rows = f32_to_bf16_bytes(&make_deterministic_matrix(32, 16, 0.5));
    let ple_key = f32_to_bf16_bytes(&make_deterministic_matrix(1024, 256, 0.1));
    let ple_val = f32_to_bf16_bytes(&make_deterministic_matrix(256, 256, 0.1));
    let ple_conv = f32_to_le_bytes(&vec![0.1; 1024 * 4]);
    let hc_down = f32_to_bf16_bytes(&vec![0.01; 32 * 1024]);
    let hc_up = f32_to_bf16_bytes(&vec![0.01; 1024 * 32]);
    let vis_w = f32_to_bf16_bytes(&[0.1; 16]);
    let lm_w = f32_to_bf16_bytes(&vec![0.01; 1024 * 256]);

    write_st(
        &dir.path().join("model.safetensors"),
        &[
            st_entry(
                "model.language_model.embed_tokens.weight",
                "BF16",
                vec![1024, 256],
                lm_w.clone(),
            ),
            st_entry("lm_head.weight", "BF16", vec![1024, 256], lm_w),
            st_entry(
                "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
                "BF16",
                vec![32, 1024],
                hc_down,
            ),
            st_entry(
                "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
                "BF16",
                vec![1024, 32],
                hc_up,
            ),
            st_entry(
                "model.language_model.layers.1.ple.key_proj.weight",
                "BF16",
                vec![1024, 256],
                ple_key,
            ),
            st_entry(
                "model.language_model.layers.1.ple.value_proj.weight",
                "BF16",
                vec![256, 256],
                ple_val,
            ),
            st_entry(
                "model.language_model.layers.1.ple.conv1d.weight",
                "F32",
                vec![1024, 1, 4],
                ple_conv,
            ),
            st_entry(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
                "BF16",
                vec![32, 16],
                ple_rows,
            ),
            st_entry(
                "model.visual.patch_embed.proj.weight",
                "BF16",
                vec![4, 4],
                vis_w,
            ),
        ],
    );

    let mtp_w = f32_to_bf16_bytes(&vec![0.2; 256]);
    write_st(
        &dir.path().join("model_extra_tensors.safetensors"),
        &[st_entry(
            "mtp.pre_fc_norm_embedding.weight",
            "BF16",
            vec![256],
            mtp_w,
        )],
    );

    let manifest = inspect_hf_dir(dir.path()).expect("inspect_hf_dir");
    assert_eq!(manifest.family, ModelFamily::FlashNextMoe);
    assert_eq!(manifest.config.hidden_size, 256);
    assert_eq!(manifest.config.num_hidden_layers, 4);
    assert!(manifest.has_vision);
    assert!(!manifest.has_dspark_mtp);
    assert!(dir_has_vision_weights(dir.path()));
    assert!(!dir_has_dspark_mtp(dir.path()));
    // Only 1 of 31 MTP tensors present -> not complete embedded MTP
    assert!(!dir_has_embedded_mtp(dir.path()));

    let ple = manifest.ple_meta.expect("real PLE detected");
    assert_eq!(ple.total_rows, 32);
    assert_eq!(ple.ple_dim, 16);
    assert_eq!(ple.shards.len(), 1);
    assert_eq!(ple.shards[0].dtype, HfPleDtype::Bf16);
    assert_eq!(ple.shards[0].row_count, 32);
    assert_eq!(ple.shards[0].byte_len, 32 * 16 * 2);

    let fhc = manifest.final_dhc.expect("final DHC detected");
    assert_eq!(fhc.lowrank, 32);
    assert_eq!(fhc.up_k_pad, 128);

    let fp1 = compute_hf_dir_fingerprint(dir.path()).expect("fp1");
    assert_eq!(fp1, manifest.fingerprint);

    let loader = SafetensorsLoader::open(dir.path()).expect("open");
    assert!(loader.has("mtp.pre_fc_norm_embedding.weight"));
    let span = loader
        .tensor_file_span(
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
        )
        .expect("span");
    assert_eq!(span.byte_len, 32 * 16 * 2);
}

#[test]
fn inspect_hf_dir_detects_inkling_dspark_and_dflash2_draft() {
    let dir = TempDir::new().expect("tempdir");
    let cfg = r#"{
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "text_config": {
            "model_type": "inkling2_loop_text",
            "hidden_size": 256,
            "num_hidden_layers": 24,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "intermediate_size": 128,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "vocab_size": 512,
            "rms_norm_eps": 1e-6,
            "sliding_window_size": 1024,
            "loop_config": {
                "core_start": 6,
                "core_end": 18,
                "num_passes": 3,
                "gate_rank": 32
            }
        }
    }"#;
    fs::write(dir.path().join("config.json"), cfg).expect("write config");
    write_st(
        &dir.path().join("model.safetensors"),
        &[
            st_entry(
                "model.llm.embed.weight",
                "BF16",
                vec![512, 256],
                f32_to_bf16_bytes(&vec![0.1; 512 * 256]),
            ),
            st_entry(
                "model.llm.norm.weight",
                "BF16",
                vec![256],
                f32_to_bf16_bytes(&vec![1.0; 256]),
            ),
            st_entry(
                "model.llm.layers.0.mlp.experts.w13_weight",
                "U8",
                vec![4, 256, 128],
                vec![0x11; 4 * 256 * 128],
            ),
            st_entry(
                "model.llm.layers.0.mlp.experts.w13_weight_scale",
                "F8_E4M3",
                vec![4, 256, 16],
                vec![0x38; 4 * 256 * 16],
            ),
            st_entry(
                "model.llm.layers.0.mlp.experts.w13_weight_amax",
                "F32",
                vec![4],
                f32_to_le_bytes(&[2.0, 4.0, 6.0, 8.0]),
            ),
            st_entry(
                "model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator",
                "F32",
                vec![1],
                f32_to_le_bytes(&[2.0]),
            ),
            st_entry(
                "model.llm.layers.0.mlp.experts.w2_weight",
                "U8",
                vec![4, 256, 64],
                vec![0x22; 4 * 256 * 64],
            ),
            st_entry(
                "model.llm.layers.0.mlp.experts.w2_weight_scale",
                "F8_E4M3",
                vec![4, 256, 8],
                vec![0x38; 4 * 256 * 8],
            ),
            st_entry(
                "model.llm.layers.0.mlp.experts.w2_weight_amax",
                "F32",
                vec![4],
                f32_to_le_bytes(&[1.0, 2.0, 3.0, 4.0]),
            ),
            st_entry(
                "model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator",
                "F32",
                vec![1],
                f32_to_le_bytes(&[4.0]),
            ),
        ],
    );

    write_st(
        &dir.path().join(MTP_TENSORS_FILENAME),
        &build_dspark_entries(),
    );

    let manifest = inspect_hf_dir(dir.path()).expect("inspect inkling");
    assert_eq!(manifest.family, ModelFamily::InklingLoopedMoe);
    assert_eq!(manifest.config.num_experts, 4);
    assert_eq!(manifest.config.loop_start_layer, 6);
    assert_eq!(manifest.config.loop_end_layer, 18);
    assert_eq!(manifest.config.loop_count, 3);
    assert_eq!(manifest.config.controller_rank, 32);
    assert_eq!(manifest.gu_dtype, TensorDType::Nvfp4G16);
    assert_eq!(manifest.dn_dtype, TensorDType::Nvfp4G16);
    assert!(manifest.has_dspark_mtp);
    assert!(dir_has_dspark_mtp(dir.path()));

    let main_loader = SafetensorsLoader::open(dir.path()).expect("open main");
    assert!(!main_loader.has("layers.0.input_layernorm.weight"));
    let (gu_bank, dn_bank) =
        load_inkling_experts_layer(&main_loader, "model.llm.layers.", 0, 4, 128, 256)
            .expect("load inkling nvfp4 experts via amax/denom");
    assert_eq!(gu_bank.dtype(), TensorDType::Nvfp4G16);
    assert_eq!(dn_bank.dtype(), TensorDType::Nvfp4G16);
    assert_eq!(
        gu_bank.global_scales(),
        &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0][..]
    );
    assert_eq!(dn_bank.global_scales(), &[0.25, 0.5, 0.75, 1.0][..]);

    let dspark = load_dspark_mtp_weights(dir.path(), &manifest.config).expect("load dspark");
    assert_eq!(dspark.layers.len(), 3);
    assert_eq!(dspark.rank, 16);
    assert_eq!(dspark.fuse_alpha.len(), 16);
    assert_eq!(dspark.markov_w1_f16.len(), 64 * 16 * 2);
    assert_eq!(dspark.rnn_w_sp_f16.len(), 48 * 32 * 2);
    // Regression guard: `launch_inkling_dspark_swiglu` requires contiguous `[gate; up]` rows,
    // not TILE_N=16 interleaved `load_fused_gate_up`.
    let gate_ref = pack_f32_linear(&vec![0.125; 128 * 256], 128, 256, TensorDType::W4A16G128)
        .expect("pack gate ref");
    let up_ref = pack_f32_linear(&vec![0.5; 128 * 256], 128, 256, TensorDType::W4A16G128)
        .expect("pack up ref");
    let expected_gu = concat_packed_linears(&[gate_ref, up_ref]).expect("concat gate_up ref");
    assert_eq!(
        dspark.layers[0].gate_up.qweight_bytes(),
        expected_gu.qweight_bytes(),
        "DSpark gate_up qweight must be contiguous [gate; up]"
    );
    assert_eq!(
        dspark.layers[0].gate_up.scale_bytes(),
        expected_gu.scale_bytes(),
        "DSpark gate_up scales must be contiguous [gate; up]"
    );

    let draft_dir = TempDir::new().expect("draft dir");
    let draft_cfg = r#"{
        "architectures": ["DFlashDraftModel"],
        "model_type": "dflash_qwen3",
        "hidden_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "intermediate_size": 512,
        "vocab_size": 1024,
        "block_size": 16,
        "mask_token_id": 151669,
        "target_layer_ids": [1, 3, 5, 7]
    }"#;
    fs::write(draft_dir.path().join("config.json"), draft_cfg).expect("write draft config");
    write_st(
        &draft_dir.path().join("model.safetensors"),
        &[st_entry(
            "norm.weight",
            "BF16",
            vec![256],
            f32_to_bf16_bytes(&vec![1.0; 256]),
        )],
    );
    let draft_info = inspect_hf_draft_dir(draft_dir.path()).expect("inspect draft");
    assert_eq!(draft_info.draft_family, Some(HfDraftFamily::DFlash2));
    let dcfg = draft_info.dflash2.expect("dflash2 config");
    assert_eq!(dcfg.block_size, 16);
    assert_eq!(dcfg.mask_token_id, 151669);
}

#[test]
fn load_linear_fusions_moe_dhc_and_ple_roundtrip_end_to_end() {
    let dir = TempDir::new().expect("tempdir");

    let q_mat = make_deterministic_matrix(128, 128, 0.4);
    let k_mat = make_deterministic_matrix(64, 128, 0.4);
    let v_mat = make_deterministic_matrix(64, 128, 0.4);
    let q_interleaved = make_deterministic_matrix(256, 128, 0.3);
    let gate_mat = make_deterministic_matrix(128, 128, 0.4);
    let up_mat = make_deterministic_matrix(128, 128, 0.4);
    let dn_mat = make_deterministic_matrix(128, 128, 0.4);

    let nv_src = make_deterministic_matrix(32, 128, 0.5);
    let (nv_qw_expected, nv_sc_expected, nv_gs_expected) =
        quantize_pack_nvfp4_g16(&nv_src, 32, 128).expect("quant nvfp4");
    assert!(!nv_qw_expected.is_empty() && !nv_sc_expected.is_empty() && nv_gs_expected > 0.0);

    let hc_down = make_deterministic_matrix(32, 128, 0.1);
    let hc_up = make_deterministic_matrix(128, 32, 0.1);
    let hc_inj = make_deterministic_matrix(4, 128, 0.1);
    let ple_key = make_deterministic_matrix(256, 128, 0.2);
    let ple_val = make_deterministic_matrix(128, 128, 0.2);
    let ple_shard = make_deterministic_matrix(16, 16, 0.5);

    let st_path = dir.path().join("model.safetensors");
    write_st(
        &st_path,
        &[
            st_entry(
                "l0.q_proj.weight",
                "BF16",
                vec![128, 128],
                f32_to_bf16_bytes(&q_mat),
            ),
            st_entry(
                "l0.k_proj.weight",
                "BF16",
                vec![64, 128],
                f32_to_bf16_bytes(&k_mat),
            ),
            st_entry(
                "l0.v_proj.weight",
                "BF16",
                vec![64, 128],
                f32_to_bf16_bytes(&v_mat),
            ),
            st_entry(
                "l0.q_gated.weight",
                "BF16",
                vec![256, 128],
                f32_to_bf16_bytes(&q_interleaved),
            ),
            st_entry(
                "l0.gate_proj.weight",
                "BF16",
                vec![128, 128],
                f32_to_bf16_bytes(&gate_mat),
            ),
            st_entry(
                "l0.up_proj.weight",
                "BF16",
                vec![128, 128],
                f32_to_bf16_bytes(&up_mat),
            ),
            st_entry(
                "l0.norm.weight",
                "BF16",
                vec![128],
                f32_to_bf16_bytes(&vec![0.5; 128]),
            ),
            st_entry(
                "model.layers.0.mlp.experts.0.gate_proj.weight",
                "BF16",
                vec![128, 128],
                f32_to_bf16_bytes(&gate_mat),
            ),
            st_entry(
                "model.layers.0.mlp.experts.0.up_proj.weight",
                "BF16",
                vec![128, 128],
                f32_to_bf16_bytes(&up_mat),
            ),
            st_entry(
                "model.layers.0.mlp.experts.0.down_proj.weight",
                "BF16",
                vec![128, 128],
                f32_to_bf16_bytes(&dn_mat),
            ),
            st_entry(
                "model.layers.0.mlp.experts.1.gate_proj.weight",
                "BF16",
                vec![128, 128],
                f32_to_bf16_bytes(&gate_mat),
            ),
            st_entry(
                "model.layers.0.mlp.experts.1.up_proj.weight",
                "BF16",
                vec![128, 128],
                f32_to_bf16_bytes(&up_mat),
            ),
            st_entry(
                "model.layers.0.mlp.experts.1.down_proj.weight",
                "BF16",
                vec![128, 128],
                f32_to_bf16_bytes(&dn_mat),
            ),
            st_entry(
                "hc.input_mix_weight_down.weight",
                "BF16",
                vec![32, 128],
                f32_to_bf16_bytes(&hc_down),
            ),
            st_entry(
                "hc.input_mix_weight_up.weight",
                "BF16",
                vec![128, 32],
                f32_to_bf16_bytes(&hc_up),
            ),
            st_entry(
                "hc.block_inject_weight.weight",
                "F32",
                vec![4, 128],
                f32_to_le_bytes(&hc_inj),
            ),
            st_entry(
                "model.layers.1.ple.key_proj.weight",
                "BF16",
                vec![256, 128],
                f32_to_bf16_bytes(&ple_key),
            ),
            st_entry(
                "model.layers.1.ple.value_proj.weight",
                "BF16",
                vec![128, 128],
                f32_to_bf16_bytes(&ple_val),
            ),
            st_entry(
                "model.layers.1.ple.ple_embedding.layer_multipliers",
                "I64",
                vec![3],
                i64_to_le_bytes(&[1, 31, 997]),
            ),
            st_entry(
                "model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
                "I64",
                vec![4],
                i64_to_le_bytes(&[17, 19, 23, 29]),
            ),
            st_entry(
                "model.layers.1.ple.ple_embedding.ngram_heads_offsets",
                "I64",
                vec![4],
                i64_to_le_bytes(&[0, 17, 36, 59]),
            ),
            st_entry(
                "model.layers.1.ple.norm_key.weight",
                "F32",
                vec![256],
                f32_to_le_bytes(&vec![0.0; 256]),
            ),
            st_entry(
                "model.layers.1.ple.norm_query.weight",
                "F32",
                vec![256],
                f32_to_le_bytes(&vec![0.0; 256]),
            ),
            st_entry(
                "model.layers.1.ple.norm_conv.weight",
                "F32",
                vec![256],
                f32_to_le_bytes(&vec![0.0; 256]),
            ),
            st_entry(
                "model.layers.1.ple.conv1d.weight",
                "F32",
                vec![256, 1, 4],
                f32_to_le_bytes(&vec![0.25; 256 * 4]),
            ),
            st_entry(
                "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
                "BF16",
                vec![16, 16],
                f32_to_bf16_bytes(&ple_shard),
            ),
        ],
    );
    let loader = SafetensorsLoader::open(dir.path()).expect("open");

    let qkv = load_fused_qkv(
        &loader,
        "l0.q_proj",
        "l0.k_proj",
        "l0.v_proj",
        TensorDType::W4A16G128,
        (128, 128),
    )
    .expect("load_fused_qkv");
    assert_eq!(qkv.dtype(), TensorDType::W4A16G128);
    assert_eq!((qkv.rows(), qkv.cols()), (256, 128));

    let q_q8 = load_linear(&loader, "l0.q_proj", TensorDType::Q8_0, (128, 128)).expect("q8");
    assert_eq!(q_q8.dtype(), TensorDType::Q8_0);

    let (q_only, gate_only) = load_deinterleaved_q_gate(
        &loader,
        "l0.q_gated",
        2,
        64,
        TensorDType::W4A16G128,
        (128, 128),
    )
    .expect("deinterleave");
    assert_eq!((q_only.rows(), q_only.cols()), (128, 128));
    assert_eq!((gate_only.rows(), gate_only.cols()), (128, 128));

    let gu = load_fused_gate_up(
        &loader,
        "l0.gate_proj",
        "l0.up_proj",
        TensorDType::W4A16G128,
        (128, 128),
    )
    .expect("fused gate_up");
    assert_eq!((gu.rows(), gu.cols()), (256, 128));

    let norm = load_norm_f32(&loader, "l0.norm.weight", true).expect("norm");
    assert!((norm[0] - 1.5).abs() < 1e-3);

    // MoE bank loading (W4A16_G128)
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
    .expect("moe");
    assert_eq!(gu_bank.dtype(), TensorDType::W4A16G128);
    assert_eq!(dn_bank.dtype(), TensorDType::W4A16G128);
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
    let e0_qw_len = qw.len() / 2;
    let e0_sc_len = sc.len() / 2;
    let recon = dequantize_unpack_w4a16_g128(&qw[..e0_qw_len], &sc[..e0_sc_len], 128, 128)
        .expect("dequant");
    assert_eq!(recon.len(), 128 * 128);

    // Dynamic HC
    let dhc = load_dynamic_hc(&loader, "hc", false, true).expect("dhc");
    assert_eq!((dhc.lowrank, dhc.up_k_pad), (32, 128));
    assert!(dhc.inject_f16.is_some());

    // PLE proj + meta + RAM compressed Q8_0 / W4A16 packing
    let ple_proj = load_ple_proj(&loader, "model.layers.", 1, false).expect("ple proj");
    assert_eq!((ple_proj.key_rows, ple_proj.val_rows), (256, 128));
    let ple_meta = load_ple_meta(&loader, "model.layers.", 1, 151645).expect("ple meta");
    assert_eq!(
        (ple_meta.ngram_size, ple_meta.n_heads, ple_meta.conv_k),
        (3, 4, 4)
    );

    let span = loader
        .tensor_file_span("model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight")
        .expect("span");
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

    let q8_bytes = pack_ple_ram_table(&hf_ple, PleRamQuant::Q8_0).expect("pack ple q8");
    assert_eq!(q8_bytes.len(), 16 * (16 + 2));
    let mut row0_out = vec![0.0f32; 16];
    dequantize_ple_q8_row(&q8_bytes[..18], &mut row0_out, 16).expect("dequant q8");
    assert!((row0_out[0] - ple_shard[0]).abs() < 0.05);

    let w4_bytes = pack_ple_ram_table(&hf_ple, PleRamQuant::W4a16).expect("pack ple w4");
    assert_eq!(w4_bytes.len(), 16 * (8 + 2));
}

fn build_mtp_core_entries() -> Vec<(String, &'static str, Vec<usize>, Vec<u8>)> {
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
fn embedded_mtp_detects_unfused_2d_autoround_experts() {
    let dir = TempDir::new().expect("tempdir");
    let cfg = r#"{
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 256,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "intermediate_size": 512,
            "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 128,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "vocab_size": 1024,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "full_attention_interval": 4,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 32,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4,
            "hc_count": 4,
            "hc_lowrank": 32
        }
    }"#;
    fs::write(dir.path().join("config.json"), cfg).expect("write config");
    write_st(
        &dir.path().join("model.safetensors"),
        &[st_entry(
            "lm_head.weight",
            "BF16",
            vec![1024, 256],
            f32_to_bf16_bytes(&vec![0.01; 1024 * 256]),
        )],
    );

    // Core 29 tensors alone without experts must NOT report embedded MTP.
    let mut extra = build_mtp_core_entries();
    write_st(&dir.path().join("model_extra_tensors.safetensors"), &extra);
    assert!(!dir_has_embedded_mtp(dir.path()));

    // Adding AutoRound 0.18.0 unfused 2D per-expert weights enables embedded MTP detection.
    let dummy = f32_to_bf16_bytes(&[0.25; 16]);
    extra.extend([
        st_entry(
            "mtp.layers.0.mlp.experts.0.gate_proj.weight",
            "BF16",
            vec![4, 4],
            dummy.clone(),
        ),
        st_entry(
            "mtp.layers.0.mlp.experts.0.up_proj.weight",
            "BF16",
            vec![4, 4],
            dummy.clone(),
        ),
        st_entry(
            "mtp.layers.0.mlp.experts.0.down_proj.weight",
            "BF16",
            vec![4, 4],
            dummy,
        ),
    ]);
    write_st(&dir.path().join("model_extra_tensors.safetensors"), &extra);

    assert!(dir_has_embedded_mtp(dir.path()));
    let manifest = inspect_hf_dir(dir.path()).expect("inspect unfused mtp");
    assert!(manifest.has_embedded_mtp);
    assert_eq!(manifest.draft_family, Some(HfDraftFamily::Qwen4Mtp));
}

#[test]
fn load_inkling_experts_mxfp8_applies_ue8m0_scales_and_rejects_missing_scale() {
    let dir = TempDir::new().expect("tempdir");
    // FP8 E4M3FN byte 0x38 == +1.0; UE8M0 byte 124 == 2^(124 - 127) == 0.125.
    // Raw unscaled F8_E4M3 would decode to 1.0, whereas scaled MXFP8 decodes to 0.125.
    let w13_raw = vec![0x38u8; 2 * 256 * 128];
    let w13_sc = vec![124u8; 2 * 256 * 4];
    let w2_raw = vec![0x38u8; 2 * 128 * 128];
    let w2_sc = vec![123u8; 2 * 128 * 4]; // 2^-4 = 0.0625

    write_st(
        &dir.path().join("model.safetensors"),
        &[
            st_entry(
                "model.llm.layers.20.mlp.experts.w13_weight",
                "F8_E4M3",
                vec![2, 256, 128],
                w13_raw.clone(),
            ),
            st_entry(
                "model.llm.layers.20.mlp.experts.w13_weight_scale",
                "U8",
                vec![2, 256, 4],
                w13_sc,
            ),
            st_entry(
                "model.llm.layers.20.mlp.experts.w2_weight",
                "F8_E4M3",
                vec![2, 128, 128],
                w2_raw,
            ),
            st_entry(
                "model.llm.layers.20.mlp.experts.w2_weight_scale",
                "U8",
                vec![2, 128, 4],
                w2_sc,
            ),
            // Missing scale tensor must error instead of silently decoding unscaled FP8.
            st_entry(
                "model.llm.layers.21.mlp.experts.w13_weight",
                "F8_E4M3",
                vec![2, 256, 128],
                w13_raw,
            ),
        ],
    );

    let loader = SafetensorsLoader::open(dir.path()).expect("open");
    let (sh13, vals13) =
        load_inkling_f32(&loader, "model.llm.layers.20.mlp.experts.w13_weight").expect("mxfp8 w13");
    assert_eq!(sh13, vec![2, 256, 128]);
    assert!((vals13[0] - 0.125).abs() < 1e-6, "got {}", vals13[0]);

    let (gu_bank, dn_bank) =
        load_inkling_experts_layer(&loader, "model.llm.layers.", 20, 2, 128, 128)
            .expect("load inkling mxfp8 layer");
    let PackedExpertBank::W4a16 { qw, sc, .. } = dn_bank else {
        panic!("expected W4a16 down bank from MXFP8");
    };
    assert_eq!(gu_bank.dtype(), TensorDType::W4A16G128);
    let e0_recon = dequantize_unpack_w4a16_g128(&qw[..qw.len() / 2], &sc[..sc.len() / 2], 128, 128)
        .expect("dequant w2");
    assert!(
        (e0_recon[0] - 0.0625).abs() < 0.01,
        "expected ~0.0625 (scaled MXFP8), got {}",
        e0_recon[0]
    );

    assert!(load_inkling_f32(&loader, "model.llm.layers.21.mlp.experts.w13_weight").is_err());
}

#[test]
fn has_available_draft_and_resolve_tokenizer_path_cover_all_tiers() {
    let dir = tempfile::tempdir().expect("tempdir");

    assert!(!xedeek_hf::has_available_draft(dir.path(), None));
    assert!(!xedeek_hf::has_available_draft(
        dir.path(),
        Some(Path::new(""))
    ));
    assert!(xedeek_hf::has_available_draft(
        dir.path(),
        Some(Path::new("/tmp/custom-draft"))
    ));

    // DSpark MTP in model_dir triggers has_available_draft even without explicit draft_model.
    write_st(
        &dir.path().join(xedeek_hf::MTP_TENSORS_FILENAME),
        &[
            st_entry(
                "markov_head.markov_w1.weight",
                "F32",
                vec![4],
                vec![0u8; 16],
            ),
            st_entry("fuse_weight", "F32", vec![4], vec![0u8; 16]),
        ],
    );
    assert!(xedeek_hf::has_available_draft(dir.path(), None));

    // Tokenizer path resolution: empty -> None, compat -> compat, primary -> primary, override -> override.
    assert_eq!(xedeek_hf::resolve_tokenizer_path(dir.path(), None), None);
    let compat_dir = dir.path().join("tokenizer-compat");
    fs::create_dir_all(&compat_dir).expect("mkdir compat");
    let compat_tok = compat_dir.join("tokenizer.json");
    fs::write(&compat_tok, "{}").expect("write compat");
    assert_eq!(
        xedeek_hf::resolve_tokenizer_path(dir.path(), None),
        Some(compat_tok)
    );

    let primary_tok = dir.path().join("tokenizer.json");
    fs::write(&primary_tok, "{}").expect("write primary");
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
    let dir = tempfile::tempdir().expect("tempdir");
    let cfg = r#"{
        "architectures": ["DFlashDraftModel"],
        "model_type": "qwen3",
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "vocab_size": 1024,
        "rope_parameters": { "rope_theta": 10000000, "rope_type": "default" },
        "dflash_config": {
            "block_size": 16,
            "mask_token_id": 248077,
            "target_layer_ids": [1, 10, 18, 27, 35, 44, 52, 61]
        }
    }"#;
    fs::write(dir.path().join("config.json"), cfg).expect("write config");
    write_st(
        &dir.path().join("model.safetensors"),
        &[st_entry(
            "fc.weight",
            "BF16",
            vec![256, 2048],
            vec![0u8; 256 * 2048 * 2],
        )],
    );

    let manifest = xedeek_hf::inspect_hf_draft_dir(dir.path()).expect("inspect 8-layer dflash");
    assert_eq!(manifest.config.num_aux_layers, 8);
    assert_eq!(
        manifest.config.aux_layers(),
        &[1, 10, 18, 27, 35, 44, 52, 61]
    );
    assert!((manifest.config.rope_theta - 10_000_000.0).abs() < 1.0);
    assert_eq!(manifest.dflash2.expect("dflash2").mask_token_id, 248_077);

    // >8 target_layer_ids must return an explicit error instead of silent truncation.
    let bad_cfg = cfg.replace(
        "[1, 10, 18, 27, 35, 44, 52, 61]",
        "[1, 2, 3, 4, 5, 6, 7, 8, 9]",
    );
    fs::write(dir.path().join("config.json"), bad_cfg).expect("write bad config");
    assert!(xedeek_hf::inspect_hf_draft_dir(dir.path()).is_err());
}

fn fp8_one_byte() -> u8 {
    // IEEE FP8 E4M3FN encoding of +1.0 (sign=0, exp=7, mant=0 -> 0x38).
    0x38
}

fn le_f16_to_f32(bytes: &[u8], idx: usize) -> f32 {
    let bits = u16::from_le_bytes([bytes[idx * 2], bytes[idx * 2 + 1]]);
    half::f16::from_bits(bits).to_f32()
}

fn autoround_sym_w4_entries(
    prefix: &str,
    out_rows: usize,
    in_cols: usize,
    nibble: u32,
    scale_f32: f32,
) -> Vec<(String, &'static str, Vec<usize>, Vec<u8>)> {
    let packed_k = in_cols / 8;
    let packed_word = nibble * 0x1111_1111u32;
    let qw_bytes: Vec<u8> = vec![packed_word; packed_k * out_rows]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let num_groups = in_cols / 128;
    let sc_bits = half::f16::from_f32(scale_f32).to_bits();
    let sc_bytes: Vec<u8> = vec![sc_bits; num_groups * out_rows]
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

#[test]
fn load_tensor_f16_bytes_applies_fp8_weight_scale_inv_and_scalar_scale() {
    let dir = TempDir::new().expect("tempdir");
    // 2x4 FP8 matrix of +1.0 with 1x2 block scales [0.5, 2.0] (2x2 blocks),
    // plus a 2x2 FP8 matrix of +1.0 with scalar weight_scale [0.25].
    let entries = vec![
        st_entry(
            "model.layers.0.mlp.gate.weight",
            "F8_E4M3",
            vec![2, 4],
            vec![fp8_one_byte(); 8],
        ),
        st_entry(
            "model.layers.0.mlp.gate.weight_scale_inv",
            "F32",
            vec![1, 2],
            f32_to_le_bytes(&[0.5, 2.0]),
        ),
        st_entry(
            "model.layers.0.linear_attn.in_proj_a.weight",
            "F8_E4M3",
            vec![2, 2],
            vec![fp8_one_byte(); 4],
        ),
        st_entry(
            "model.layers.0.linear_attn.in_proj_a.weight_scale",
            "F32",
            vec![1],
            f32_to_le_bytes(&[0.25]),
        ),
    ];
    write_st(&dir.path().join("model.safetensors"), &entries);
    let loader = SafetensorsLoader::open(dir.path()).expect("open");

    let (gate_sh, gate_f16) =
        load_tensor_f16_bytes(&loader, "model.layers.0.mlp.gate.weight").expect("gate f16");
    assert_eq!(gate_sh, vec![2, 4]);
    assert!((le_f16_to_f32(&gate_f16, 0) - 0.5).abs() < 1e-3);
    assert!((le_f16_to_f32(&gate_f16, 1) - 0.5).abs() < 1e-3);
    assert!((le_f16_to_f32(&gate_f16, 2) - 2.0).abs() < 1e-3);
    assert!((le_f16_to_f32(&gate_f16, 3) - 2.0).abs() < 1e-3);
    assert!((le_f16_to_f32(&gate_f16, 4) - 0.5).abs() < 1e-3);
    assert!((le_f16_to_f32(&gate_f16, 7) - 2.0).abs() < 1e-3);

    let (a_sh, a_f16) =
        load_tensor_f16_bytes(&loader, "model.layers.0.linear_attn.in_proj_a.weight")
            .expect("in_proj_a f16");
    assert_eq!(a_sh, vec![2, 2]);
    assert!((le_f16_to_f32(&a_f16, 0) - 0.25).abs() < 1e-3);
    assert!((le_f16_to_f32(&a_f16, 3) - 0.25).abs() < 1e-3);
}

#[test]
fn dhc_and_ple_support_fp8_scales_and_prequant_autoround() {
    // 1. Blockwise FP8 DHC (lr=128, hc_h=512) + FP8 PLE key/value projections.
    let fp8_dir = TempDir::new().expect("fp8 tempdir");
    let fp8_entries = vec![
        st_entry(
            "hc.input_mix_weight_down.weight",
            "F8_E4M3",
            vec![128, 512],
            vec![fp8_one_byte(); 128 * 512],
        ),
        st_entry(
            "hc.input_mix_weight_down.weight_scale_inv",
            "F32",
            vec![1, 4],
            f32_to_le_bytes(&[0.5, 0.5, 0.5, 0.5]),
        ),
        st_entry(
            "hc.input_mix_weight_up.weight",
            "F8_E4M3",
            vec![512, 128],
            vec![fp8_one_byte(); 512 * 128],
        ),
        st_entry(
            "hc.input_mix_weight_up.weight_scale_inv",
            "F32",
            vec![4, 1],
            f32_to_le_bytes(&[0.25, 0.25, 0.25, 0.25]),
        ),
        st_entry(
            "hc.block_inject_weight.weight",
            "F8_E4M3",
            vec![4, 512],
            vec![fp8_one_byte(); 4 * 512],
        ),
        st_entry(
            "hc.block_inject_weight.weight_scale",
            "F32",
            vec![1],
            f32_to_le_bytes(&[0.75]),
        ),
        st_entry(
            "model.layers.1.ple.key_proj.weight",
            "F8_E4M3",
            vec![512, 128],
            vec![fp8_one_byte(); 512 * 128],
        ),
        st_entry(
            "model.layers.1.ple.key_proj.weight_scale_inv",
            "F32",
            vec![4, 1],
            f32_to_le_bytes(&[0.5, 0.5, 0.5, 0.5]),
        ),
        st_entry(
            "model.layers.1.ple.value_proj.weight",
            "F8_E4M3",
            vec![128, 128],
            vec![fp8_one_byte(); 128 * 128],
        ),
        st_entry(
            "model.layers.1.ple.value_proj.weight_scale_inv",
            "F32",
            vec![1, 1],
            f32_to_le_bytes(&[0.25]),
        ),
    ];
    write_st(&fp8_dir.path().join("model.safetensors"), &fp8_entries);
    let fp8_loader = SafetensorsLoader::open(fp8_dir.path()).expect("open fp8");

    let dhc_fp8 = load_dynamic_hc(&fp8_loader, "hc", false, true).expect("fp8 dhc");
    assert_eq!(dhc_fp8.dtype, TensorDType::W4A16G128);
    assert_eq!(dhc_fp8.lowrank, 128);
    assert_eq!(dhc_fp8.up_k_pad, 128);
    let down_deq = dequantize_unpack_w4a16_g128(
        bytemuck::cast_slice(&dhc_fp8.down_qw),
        bytemuck::cast_slice(&dhc_fp8.down_sc),
        128,
        512,
    )
    .expect("deq dhc down");
    assert!((down_deq[0] - 0.5).abs() < 0.05);
    let inj_bytes = dhc_fp8.inject_f16.expect("inject_f16");
    assert!((le_f16_to_f32(&inj_bytes, 0) - 0.75).abs() < 1e-3);

    let ple_fp8 = load_ple_proj(&fp8_loader, "model.layers.", 1, false).expect("fp8 ple");
    let ple_key_deq = dequantize_unpack_w4a16_g128(
        bytemuck::cast_slice(&ple_fp8.key_qw),
        bytemuck::cast_slice(&ple_fp8.key_sc),
        512,
        128,
    )
    .expect("deq ple key");
    assert!((ple_key_deq[0] - 0.5).abs() < 0.05);

    // 2. Pre-quantized AutoRound DHC + PLE projections: discovery + lossless repack.
    let ar_dir = TempDir::new().expect("ar tempdir");
    let cfg = r#"{
        "model_type": "qwen3_next",
        "num_hidden_layers": 2,
        "hidden_size": 128,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 128,
        "vocab_size": 256,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 128,
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 2,
        "linear_value_head_dim": 128,
        "hc_count": 4,
        "hc_lowrank": 128,
        "ple_layer_ids": [2],
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "ple_embed_dim": 128,
        "quantization_config": {
            "quant_method": "auto-round",
            "bits": 4,
            "group_size": 128,
            "sym": true
        }
    }"#;
    fs::write(ar_dir.path().join("config.json"), cfg).expect("write ar config");
    let mut ar_entries = Vec::new();
    ar_entries.extend(autoround_sym_w4_entries(
        "model.layers.0.attn_hyper_connection.input_mix_weight_down",
        128,
        512,
        10, // (10 - 8) * 0.25 = +0.5
        0.25,
    ));
    ar_entries.extend(autoround_sym_w4_entries(
        "model.layers.0.attn_hyper_connection.input_mix_weight_up",
        512,
        128,
        12, // (12 - 8) * 0.25 = +1.0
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
    ar_entries.push(st_entry(
        "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
        "BF16",
        vec![4, 8],
        vec![0u8; 4 * 8 * 2],
    ));
    write_st(&ar_dir.path().join("model.safetensors"), &ar_entries);

    let manifest = inspect_hf_dir(ar_dir.path()).expect("inspect prequant dhc+ple");
    assert_eq!(manifest.family, ModelFamily::FlashNextMoe);
    let l0_dhc = manifest.layer_dhc[0].expect("l0 dhc discovered from qweight");
    assert_eq!(l0_dhc.lowrank, 128);
    assert_eq!(l0_dhc.up_k_pad, 128);
    assert_eq!(l0_dhc.dtype, TensorDType::W4A16G128);
    assert_eq!(manifest.final_dhc.expect("final dhc").lowrank, 128);
    let ple_meta = manifest.ple_meta.expect("ple discovered from qweight");
    assert_eq!(ple_meta.proj_dtype, TensorDType::W4A16G128);
    assert_eq!(ple_meta.ple_dim, 8);

    let ar_loader = SafetensorsLoader::open(ar_dir.path()).expect("open ar");
    let ar_dhc = load_dynamic_hc(
        &ar_loader,
        "model.layers.0.attn_hyper_connection",
        false,
        false,
    )
    .expect("load prequant dhc");
    let ar_down = dequantize_unpack_w4a16_g128(
        bytemuck::cast_slice(&ar_dhc.down_qw),
        bytemuck::cast_slice(&ar_dhc.down_sc),
        128,
        512,
    )
    .expect("deq ar dhc down");
    assert!((ar_down[0] - 0.5).abs() < 1e-4);

    let ar_ple = load_ple_proj(&ar_loader, "model.layers.", 1, false).expect("load prequant ple");
    let ar_val = dequantize_unpack_w4a16_g128(
        bytemuck::cast_slice(&ar_ple.val_qw),
        bytemuck::cast_slice(&ar_ple.val_sc),
        128,
        128,
    )
    .expect("deq ar ple val");
    assert!((ar_val[0] - 1.0).abs() < 1e-4);
}

#[test]
fn inspect_qwen38_flash_next_180b_manifest_full_geometry() {
    let dir = TempDir::new().expect("180b tempdir");
    let cfg = r#"{
        "model_type": "qwen3_next",
        "num_hidden_layers": 48,
        "hidden_size": 2560,
        "moe_intermediate_size": 640,
        "shared_expert_intermediate_size": 640,
        "num_attention_heads": 24,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "partial_rotary_factor": 0.25,
        "vocab_size": 248320,
        "max_position_embeddings": 262144,
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "indexer_n_heads": 4,
        "indexer_head_dim": 128,
        "indexer_compress_ratio": 4,
        "indexer_budget": 2048,
        "hc_count": 4,
        "hc_lowrank": 320,
        "ple_layer_ids": [2],
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "ple_embed_dim": 2560,
        "quantization_config": {
            "quant_method": "auto-round",
            "bits": 4,
            "group_size": 128,
            "sym": true,
            "extra_config": {
                "model.layers.0.mlp.experts.0.gate_proj": {"bits": 3, "group_size": 64, "sym": true},
                "model.layers.0.mlp.experts.0.up_proj": {"bits": 3, "group_size": 64, "sym": true},
                "model.layers.0.mlp.experts.0.down_proj": {"bits": 4, "group_size": 128, "sym": true}
            }
        }
    }"#;
    fs::write(dir.path().join("config.json"), cfg).expect("write 180b config");
    // Minimal header-only safetensors exercising lr=320->up_k_pad=384 and ple_dim=160 discovery.
    let entries = vec![
        st_entry(
            "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
            "BF16",
            vec![320, 4],
            vec![0u8; 320 * 4 * 2],
        ),
        st_entry(
            "model.layers.0.attn_hyper_connection.block_inject_weight.weight",
            "BF16",
            vec![4, 4],
            vec![0u8; 4 * 4 * 2],
        ),
        st_entry(
            "model.hyper_connection_mixer.input_mix_weight_down.weight",
            "BF16",
            vec![320, 4],
            vec![0u8; 320 * 4 * 2],
        ),
        st_entry(
            "model.layers.1.ple.key_proj.weight",
            "BF16",
            vec![4, 4],
            vec![0u8; 4 * 4 * 2],
        ),
        st_entry(
            "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
            "F8_E4M3",
            vec![2, 160],
            vec![0u8; 2 * 160],
        ),
    ];
    write_st(&dir.path().join("model.safetensors"), &entries);

    let m = inspect_hf_dir(dir.path()).expect("inspect 180b");
    assert_eq!(m.family, ModelFamily::FlashNextMoe);
    assert_eq!(m.config.num_hidden_layers, 48);
    assert_eq!(m.config.hidden_size, 2560);
    assert_eq!(m.config.num_experts, 512);
    assert_eq!(m.config.num_experts_per_tok, 10);
    assert_eq!(m.config.moe_intermediate_size, 640);
    assert_eq!(m.config.shared_inter, 640);
    assert_eq!(m.config.num_attention_heads, 24);
    assert_eq!(m.config.num_key_value_heads, 2);
    assert_eq!(m.config.head_dim, 256);
    assert_eq!(m.config.gdn_num_k_heads, 16);
    assert_eq!(m.config.gdn_num_v_heads, 48);
    assert_eq!(m.config.ple_dim, 160);
    assert_eq!(m.gu_dtype, TensorDType::W3A16G64);
    assert_eq!(m.dn_dtype, TensorDType::W4A16G128);
    let dhc0 = m.layer_dhc[0].expect("l0 dhc");
    assert_eq!(dhc0.lowrank, 320);
    assert_eq!(dhc0.up_k_pad, 384);
    assert!(dhc0.has_inject);
    let final_dhc = m.final_dhc.expect("final dhc");
    assert_eq!(final_dhc.lowrank, 320);
    assert_eq!(final_dhc.up_k_pad, 384);
    let ple = m.ple_meta.expect("ple");
    assert_eq!(ple.ple_dim, 160);
    assert_eq!(ple.shards[0].dtype, HfPleDtype::Fp8E4M3);
}

#[test]
fn inspect_llama3_and_mistral_dense_manifests_and_boundary_rejections() {
    // 1. Llama-3.1-8B-Instruct (AutoRound W4A16, head_dim=128, no qk_norm, rope_theta=500000).
    let llama_dir = TempDir::new().expect("llama tempdir");
    let llama_cfg = r#"{
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": 32,
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 128256,
        "max_position_embeddings": 131072,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "attention_bias": false,
        "mlp_bias": false,
        "tie_word_embeddings": false,
        "quantization_config": {
            "quant_method": "auto-round",
            "bits": 4,
            "group_size": 128,
            "sym": true
        }
    }"#;
    fs::write(llama_dir.path().join("config.json"), llama_cfg).expect("write llama config");
    let mut llama_entries = vec![
        st_entry(
            "model.embed_tokens.weight",
            "BF16",
            vec![16, 128],
            vec![0u8; 16 * 128 * 2],
        ),
        st_entry(
            "model.layers.0.input_layernorm.weight",
            "BF16",
            vec![128],
            f32_to_bf16_bytes(&vec![1.0; 128]),
        ),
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

    let llama_m = inspect_hf_dir(llama_dir.path()).expect("inspect llama3");
    assert_eq!(llama_m.family, ModelFamily::Qwen3Dense);
    assert_eq!(llama_m.config.head_dim, 128);
    assert!(!llama_m.config.has_qk_norm);
    assert!((llama_m.config.rope_theta - 500_000.0).abs() < 1.0);
    assert_eq!(llama_m.layer_prefix, "model.layers.");
    let llama_loader = SafetensorsLoader::open(llama_dir.path()).expect("open llama");
    let fused_qkv = load_fused_qkv(
        &llama_loader,
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
        TensorDType::W4A16G128,
        (128, 128),
    )
    .expect("load llama fused qkv");
    assert_eq!(fused_qkv.dtype(), TensorDType::W4A16G128);
    assert_eq!((fused_qkv.rows(), fused_qkv.cols()), (384, 128));

    // 2. Llama-3 FP8 checkpoint loads linear projections into W4A16G128.
    let llama_fp8_dir = TempDir::new().expect("llama fp8 tempdir");
    let llama_fp8_cfg = r#"{
        "model_type": "llama",
        "num_hidden_layers": 2,
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "vocab_size": 128256,
        "rope_parameters": { "rope_theta": 500000.0 }
    }"#;
    fs::write(llama_fp8_dir.path().join("config.json"), llama_fp8_cfg).expect("write fp8 cfg");
    write_st(
        &llama_fp8_dir.path().join("model.safetensors"),
        &[
            st_entry(
                "model.layers.0.self_attn.q_proj.weight",
                "F8_E4M3",
                vec![256, 256],
                vec![fp8_one_byte(); 256 * 256],
            ),
            st_entry(
                "model.layers.0.self_attn.q_proj.weight_scale_inv",
                "F32",
                vec![2, 2],
                f32_to_le_bytes(&[0.5, 0.5, 0.5, 0.5]),
            ),
        ],
    );
    let fp8_m = inspect_hf_dir(llama_fp8_dir.path()).expect("inspect llama fp8");
    assert_eq!(fp8_m.family, ModelFamily::Qwen3Dense);
    assert_eq!(fp8_m.config.head_dim, 128);
    assert!((fp8_m.config.rope_theta - 500_000.0).abs() < 1.0);
    let fp8_loader = SafetensorsLoader::open(llama_fp8_dir.path()).expect("open fp8 llama");
    let fp8_q = load_linear(
        &fp8_loader,
        "model.layers.0.self_attn.q_proj",
        TensorDType::W4A16G128,
        (128, 128),
    )
    .expect("load fp8 llama q_proj");
    assert_eq!(fp8_q.dtype(), TensorDType::W4A16G128);

    // 3. Mistral-Small-24B (non-SWA `sliding_window: null`, head_dim=128, GPTQ sym=true).
    let mistral_dir = TempDir::new().expect("mistral tempdir");
    let mistral_cfg = r#"{
        "architectures": ["MistralForCausalLM"],
        "model_type": "mistral",
        "num_hidden_layers": 40,
        "hidden_size": 5120,
        "intermediate_size": 32768,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 131072,
        "max_position_embeddings": 32768,
        "rms_norm_eps": 1e-5,
        "rope_theta": 100000000.0,
        "sliding_window": null,
        "quantization_config": {
            "quant_method": "gptq",
            "bits": 4,
            "group_size": 128,
            "sym": true,
            "desc_act": false
        }
    }"#;
    fs::write(mistral_dir.path().join("config.json"), mistral_cfg).expect("write mistral config");
    write_st(
        &mistral_dir.path().join("model.safetensors"),
        &[st_entry(
            "model.embed_tokens.weight",
            "BF16",
            vec![16, 128],
            vec![0u8; 16 * 128 * 2],
        )],
    );
    let mistral_m = inspect_hf_dir(mistral_dir.path()).expect("inspect mistral");
    assert_eq!(mistral_m.family, ModelFamily::Qwen3Dense);
    assert_eq!(mistral_m.config.head_dim, 128);
    assert_eq!(mistral_m.config.hidden_size, 5120);
    assert!(!mistral_m.config.has_qk_norm);

    // 4. Explicit boundary rejections: SWA Mistral v0.1, head_dim!=128 Llama, attention/mlp bias, Mixtral.
    let swa_err = {
        fs::write(
            mistral_dir.path().join("config.json"),
            mistral_cfg.replace("\"sliding_window\": null", "\"sliding_window\": 4096"),
        )
        .expect("write swa");
        inspect_hf_dir(mistral_dir.path()).expect_err("must reject Mistral sliding_window")
    };
    assert!(swa_err.to_string().contains("sliding_window"));

    let hd64_err = {
        fs::write(
            llama_dir.path().join("config.json"),
            llama_cfg.replace("\"head_dim\": 128", "\"head_dim\": 64"),
        )
        .expect("write hd64");
        inspect_hf_dir(llama_dir.path()).expect_err("must reject Llama head_dim=64")
    };
    assert!(hd64_err.to_string().contains("head_dim=128"));

    let attn_bias_err = {
        fs::write(
            llama_dir.path().join("config.json"),
            llama_cfg.replace("\"attention_bias\": false", "\"attention_bias\": true"),
        )
        .expect("write attn_bias");
        inspect_hf_dir(llama_dir.path()).expect_err("must reject attention_bias=true")
    };
    assert!(attn_bias_err.to_string().contains("attention_bias"));

    let mlp_bias_err = {
        fs::write(
            llama_dir.path().join("config.json"),
            llama_cfg.replace("\"mlp_bias\": false", "\"mlp_bias\": true"),
        )
        .expect("write mlp_bias");
        inspect_hf_dir(llama_dir.path()).expect_err("must reject mlp_bias=true")
    };
    assert!(mlp_bias_err.to_string().contains("mlp_bias"));

    let mixtral_err = {
        fs::write(
            mistral_dir.path().join("config.json"),
            mistral_cfg.replace("\"model_type\": \"mistral\"", "\"model_type\": \"mixtral\""),
        )
        .expect("write mixtral");
        inspect_hf_dir(mistral_dir.path()).expect_err("must reject mixtral")
    };
    assert!(mixtral_err.to_string().contains("unsupported"));
}

#[test]
fn inspect_qwen35_35b_a3b_and_qwen3_coder_next_manifests_without_dhc_ple_indexer() {
    // 1. Qwen3.5-35B-A3B (`qwen3_5_moe`, nested `text_config`, `layer_types` stride derivation,
    //    no `indexer_n_heads`, no `ple_layer_ids`, no DHC weights).
    let q35_dir = TempDir::new().expect("qwen35 tempdir");
    let q35_cfg = r#"{
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "num_hidden_layers": 8,
            "hidden_size": 2048,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 248320,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25
            },
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "layer_types": [
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "full_attention"
            ]
        }
    }"#;
    fs::write(q35_dir.path().join("config.json"), q35_cfg).expect("write q35 cfg");
    write_st(
        &q35_dir.path().join("model.safetensors"),
        &[
            st_entry(
                "model.language_model.embed_tokens.weight",
                "BF16",
                vec![16, 128],
                vec![0u8; 16 * 128 * 2],
            ),
            st_entry(
                "lm_head.weight",
                "BF16",
                vec![16, 128],
                vec![0u8; 16 * 128 * 2],
            ),
        ],
    );
    let q35_m = inspect_hf_dir(q35_dir.path()).expect("inspect qwen3.5-35b-a3b");
    assert_eq!(q35_m.family, ModelFamily::FlashNextMoe);
    assert_eq!(q35_m.layer_prefix, "model.language_model.layers.");
    assert_eq!(q35_m.config.num_hidden_layers, 8);
    assert_eq!(q35_m.config.full_attn_stride, 4);
    assert_eq!(q35_m.config.num_experts, 256);
    assert_eq!(q35_m.config.num_experts_per_tok, 8);
    assert_eq!(q35_m.config.moe_intermediate_size, 512);
    assert_eq!(q35_m.config.shared_inter, 512);
    assert_eq!(q35_m.config.partial_rotary_dim, 64);
    assert_eq!(q35_m.config.qsa_indexer_heads, 0);
    assert_eq!(q35_m.config.ple_heads, 0);
    assert_eq!(q35_m.config.ple_dim, 0);
    assert_eq!(q35_m.config.hc_count, 4);
    assert!(q35_m.ple_meta.is_none());
    assert!(q35_m.final_dhc.is_none());
    assert!(q35_m.layer_dhc[0].is_none());

    // 2. Qwen3-Coder-Next (`qwen3_next`, flat config, 512 experts top-10, no DHC/PLE/indexer).
    let coder_dir = TempDir::new().expect("coder tempdir");
    let coder_cfg = r#"{
        "architectures": ["Qwen3NextForCausalLM"],
        "model_type": "qwen3_next",
        "num_hidden_layers": 48,
        "hidden_size": 2048,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "partial_rotary_factor": 0.25,
        "vocab_size": 151936,
        "max_position_embeddings": 262144,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000000.0,
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4
    }"#;
    fs::write(coder_dir.path().join("config.json"), coder_cfg).expect("write coder cfg");
    write_st(
        &coder_dir.path().join("model.safetensors"),
        &[st_entry(
            "model.embed_tokens.weight",
            "BF16",
            vec![16, 128],
            vec![0u8; 16 * 128 * 2],
        )],
    );
    let coder_m = inspect_hf_dir(coder_dir.path()).expect("inspect qwen3-coder-next");
    assert_eq!(coder_m.family, ModelFamily::FlashNextMoe);
    assert_eq!(coder_m.layer_prefix, "model.layers.");
    assert_eq!(coder_m.config.num_hidden_layers, 48);
    assert_eq!(coder_m.config.num_experts, 512);
    assert_eq!(coder_m.config.num_experts_per_tok, 10);
    assert_eq!(coder_m.config.shared_inter, 512);
    assert_eq!(coder_m.config.qsa_indexer_heads, 0);
    assert_eq!(coder_m.config.ple_heads, 0);
    assert!(coder_m.ple_meta.is_none());
    assert!(coder_m.final_dhc.is_none());
    assert!(coder_m.layer_dhc[0].is_none());

    // 3. Explicit boundary errors: non-uniform layer_types & mismatched linear_key_head_dim.
    fs::write(
        q35_dir.path().join("config.json"),
        q35_cfg.replace(
            "\"linear_attention\", \"linear_attention\", \"linear_attention\", \"full_attention\",\n                \"linear_attention\", \"linear_attention\", \"linear_attention\", \"full_attention\"",
            "\"linear_attention\", \"full_attention\", \"linear_attention\", \"linear_attention\",\n                \"linear_attention\", \"full_attention\", \"linear_attention\", \"linear_attention\"",
        ),
    )
    .expect("write non-uniform layer_types");
    assert!(inspect_hf_dir(q35_dir.path()).is_err());

    fs::write(
        coder_dir.path().join("config.json"),
        coder_cfg.replace(
            "\"linear_key_head_dim\": 128",
            "\"linear_key_head_dim\": 64",
        ),
    )
    .expect("write mismatched linear_key_head_dim");
    assert!(inspect_hf_dir(coder_dir.path()).is_err());
}

//! Integration tests for direct HuggingFace Safetensors loading and inspection.

mod common;

use std::fs;
use std::path::{Path, PathBuf};

use common::{det_mat, f32_to_bf16_bytes, write_st, StEntry};
use tempfile::TempDir;
use xedeek_core::quant::nvfp4::quantize_pack_nvfp4_g16;
use xedeek_core::quant::w4a16::dequantize_unpack_w4a16_g128;
use xedeek_core::{ModelFamily, TensorDType};
use xedeek_model_io::{
    compute_hf_dir_fingerprint, dequantize_ple_q8_row, dir_has_embedded_mtp,
    dir_has_vision_weights, has_available_draft, inspect_hf_dir, inspect_hf_draft_dir,
    load_deinterleaved_q_gate, load_dynamic_hc, load_fused_gate_up, load_fused_qkv,
    load_fused_w13_experts_layer, load_linear, load_moe_experts_layer, load_norm_f32,
    load_ple_meta, load_quantized_f32, load_tensor_f16_bytes, pack_ple_ram_table,
    resolve_tokenizer_path, HfDraftFamily, HfPleDtype, HfPleMeta, HfPleShardSpan, MoeQuantMode,
    PackedExpertBank, PleRamQuant, SafetensorsLoader, EXPECTED_MTP_TENSORS,
};

fn write_hf_dir(cfg: Option<&str>, entries: &[StEntry]) -> TempDir {
    let dir = TempDir::new().expect("tempdir");
    if let Some(c) = cfg {
        fs::write(dir.path().join("config.json"), c).unwrap();
    }
    write_st(&dir.path().join("model.safetensors"), entries);
    dir
}

fn st(name: impl Into<String>, dt: &'static str, sh: &[usize], data: Vec<u8>) -> StEntry {
    (name.into(), dt, sh.to_vec(), data)
}

fn bf16_v(name: impl Into<String>, sh: &[usize], vals: &[f32]) -> StEntry {
    st(name, "BF16", sh, f32_to_bf16_bytes(vals))
}

fn bf16_det(name: impl Into<String>, r: usize, c: usize, scale: f32) -> StEntry {
    bf16_v(name, &[r, c], &det_mat(r, c, scale))
}

fn bf16_fill(name: impl Into<String>, sh: &[usize], val: f32) -> StEntry {
    bf16_v(name, sh, &vec![val; sh.iter().product()])
}

fn bf16_0(name: impl Into<String>, sh: &[usize]) -> StEntry {
    st(
        name,
        "BF16",
        sh,
        vec![0u8; sh.iter().product::<usize>() * 2],
    )
}

fn f32_v(name: impl Into<String>, sh: &[usize], vals: &[f32]) -> StEntry {
    st(
        name,
        "F32",
        sh,
        vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
    )
}

fn f32_fill(name: impl Into<String>, sh: &[usize], val: f32) -> StEntry {
    f32_v(name, sh, &vec![val; sh.iter().product()])
}

fn i64_v(name: impl Into<String>, vals: &[i64]) -> StEntry {
    st(
        name,
        "I64",
        &[vals.len()],
        vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
    )
}

// IEEE FP8 E4M3FN encoding of +1.0 (sign=0, exp=7, mant=0 -> 0x38).
fn fp8_1(name: impl Into<String>, sh: &[usize]) -> StEntry {
    st(name, "F8_E4M3", sh, vec![0x38u8; sh.iter().product()])
}

fn fp8_sc(pfx: &str, w_sh: &[usize], sc_sfx: &str, s_sh: &[usize], sc: &[f32]) -> [StEntry; 2] {
    [
        fp8_1(format!("{pfx}.weight"), w_sh),
        f32_v(format!("{pfx}.{sc_sfx}"), s_sh, sc),
    ]
}

type Fp8Spec<'a> = (&'a str, &'a [usize], &'a str, &'a [usize], &'a [f32]);

fn fp8_batch(specs: &[Fp8Spec<'_>]) -> Vec<StEntry> {
    specs
        .iter()
        .flat_map(|&(pfx, w_sh, sc_sfx, s_sh, sc)| fp8_sc(pfx, w_sh, sc_sfx, s_sh, sc))
        .collect()
}

fn assert_approx(got: f32, want: f32, tol: f32) {
    assert!((got - want).abs() < tol, "got {got}, want {want} (±{tol})");
}

fn f16_at(bytes: &[u8], idx: usize) -> f32 {
    half::f16::from_bits(u16::from_le_bytes([bytes[idx * 2], bytes[idx * 2 + 1]])).to_f32()
}

fn unpack_w4(qw: &[u8], sc: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    dequantize_unpack_w4a16_g128(
        bytemuck::cast_slice(qw),
        bytemuck::cast_slice(sc),
        rows,
        cols,
    )
    .unwrap()
}

fn expect_w4_bank(bank: PackedExpertBank) -> (usize, usize, usize, Vec<u32>, Vec<u16>) {
    match bank {
        PackedExpertBank::W4a16 {
            num_experts,
            rows_per_expert,
            cols,
            qw,
            sc,
        } => (num_experts, rows_per_expert, cols, qw, sc),
        other => panic!("expected W4a16 expert bank, got {other:?}"),
    }
}

fn assert_cfg_err(dir: &Path, cfg: &str, needle: &str) {
    fs::write(dir.join("config.json"), cfg).unwrap();
    let msg = inspect_hf_dir(dir).unwrap_err().to_string();
    assert!(msg.contains(needle), "expected {needle:?} in {msg:?}");
}

fn ar_batch(specs: &[(&str, usize, usize, u32, f32)]) -> Vec<StEntry> {
    let mut out = Vec::new();
    for &(pfx, r, c, nib, sc) in specs {
        let (pk, ng) = (c / 8, c / 128);
        out.extend([
            st(
                format!("{pfx}.qweight"),
                "I32",
                &[pk, r],
                (nib * 0x1111_1111u32).to_le_bytes().repeat(pk * r),
            ),
            st(
                format!("{pfx}.scales"),
                "F16",
                &[ng, r],
                half::f16::from_f32(sc)
                    .to_bits()
                    .to_le_bytes()
                    .repeat(ng * r),
            ),
            st(
                format!("{pfx}.qzeros"),
                "I32",
                &[ng, r / 8],
                0x7777_7777u32.to_le_bytes().repeat(ng * (r / 8)),
            ),
        ]);
    }
    out
}

fn build_mtp_core_entries() -> Vec<StEntry> {
    let dummy = f32_to_bf16_bytes(&[0.5; 4]);
    EXPECTED_MTP_TENSORS
        .iter()
        .filter(|&&n| {
            n != "mtp.layers.0.mlp.experts.gate_up_proj"
                && n != "mtp.layers.0.mlp.experts.down_proj"
        })
        .map(|&n| st(n, "BF16", &[4], dummy.clone()))
        .collect()
}

#[test]
fn inspect_hf_dir_detects_qwen38_flash_next_ple_mtp_vision_and_fingerprint() {
    let cfg = r#"{
        "architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text", "hidden_size": 256, "num_hidden_layers": 4,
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
    let lm = "model.language_model";
    let p = "model.language_model.layers.1.ple";
    let shard_key = format!("{p}.ple_embedding.ngram_embedding.shard_0.weight");
    let dir = write_hf_dir(
        Some(cfg),
        &[
            bf16_fill(format!("{lm}.embed_tokens.weight"), &[1024, 256], 0.01),
            bf16_fill("lm_head.weight", &[1024, 256], 0.01),
            bf16_fill(
                format!("{lm}.hyper_connection_mixer.input_mix_weight_down.weight"),
                &[32, 1024],
                0.01,
            ),
            bf16_fill(
                format!("{lm}.hyper_connection_mixer.input_mix_weight_up.weight"),
                &[1024, 32],
                0.01,
            ),
            bf16_det(format!("{p}.key_proj.weight"), 1024, 256, 0.1),
            bf16_det(format!("{p}.value_proj.weight"), 256, 256, 0.1),
            f32_fill(format!("{p}.conv1d.weight"), &[1024, 1, 4], 0.1),
            bf16_det(&shard_key, 32, 16, 0.5),
            bf16_fill("model.visual.patch_embed.proj.weight", &[4, 4], 0.1),
        ],
    );
    write_st(
        &dir.path().join("model_extra_tensors.safetensors"),
        &[bf16_fill("mtp.pre_fc_norm_embedding.weight", &[256], 0.2)],
    );

    let m = inspect_hf_dir(dir.path()).unwrap();
    assert_eq!(m.family, ModelFamily::FlashNextMoe);
    assert_eq!((m.config.hidden_size, m.config.num_hidden_layers), (256, 4));
    assert!(m.has_vision);
    assert!(dir_has_vision_weights(dir.path()) && !dir_has_embedded_mtp(dir.path()));

    let ple = m.ple_meta.expect("real PLE detected");
    assert_eq!((ple.total_rows, ple.ple_dim, ple.shards.len()), (32, 16, 1));
    assert_eq!(ple.shards[0].dtype, HfPleDtype::Bf16);
    assert_eq!(
        (ple.shards[0].row_count, ple.shards[0].byte_len),
        (32, 32 * 16 * 2)
    );
    let fhc = m.final_dhc.expect("final DHC detected");
    assert_eq!((fhc.lowrank, fhc.up_k_pad), (32, 128));
    assert_eq!(
        compute_hf_dir_fingerprint(dir.path()).unwrap(),
        m.fingerprint
    );

    let loader = SafetensorsLoader::open(dir.path()).unwrap();
    assert!(loader.has("mtp.pre_fc_norm_embedding.weight"));
    assert_eq!(
        loader.tensor_file_span(&shard_key).unwrap().byte_len,
        32 * 16 * 2
    );
}

#[test]
fn inspect_hf_dir_detects_inkling_looped_moe_and_nvfp4_experts() {
    let cfg = r#"{
        "architectures": ["Inkling2LoopForConditionalGeneration"], "model_type": "inkling2_loop",
        "text_config": {
            "model_type": "inkling2_loop_text", "hidden_size": 256, "num_hidden_layers": 24,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
            "intermediate_size": 128, "n_routed_experts": 4, "num_experts_per_tok": 2,
            "vocab_size": 512, "rms_norm_eps": 1e-6, "sliding_window_size": 1024,
            "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 32}
        }
    }"#;
    let e = "model.llm.layers.0.mlp.experts";
    let dir = write_hf_dir(
        Some(cfg),
        &[
            bf16_fill("model.llm.embed.weight", &[512, 256], 0.1),
            bf16_fill("model.llm.norm.weight", &[256], 1.0),
            st(
                format!("{e}.w13_weight"),
                "U8",
                &[4, 256, 128],
                vec![0x11; 4 * 256 * 128],
            ),
            fp8_1(format!("{e}.w13_weight_scale"), &[4, 256, 16]),
            f32_v(format!("{e}.w13_weight_amax"), &[4], &[2.0, 4.0, 6.0, 8.0]),
            f32_v(
                format!("{e}.w13_weight_outer_scale_denominator"),
                &[1],
                &[2.0],
            ),
            st(
                format!("{e}.w2_weight"),
                "U8",
                &[4, 256, 64],
                vec![0x22; 4 * 256 * 64],
            ),
            fp8_1(format!("{e}.w2_weight_scale"), &[4, 256, 8]),
            f32_v(format!("{e}.w2_weight_amax"), &[4], &[1.0, 2.0, 3.0, 4.0]),
            f32_v(
                format!("{e}.w2_weight_outer_scale_denominator"),
                &[1],
                &[4.0],
            ),
        ],
    );

    let m = inspect_hf_dir(dir.path()).unwrap();
    let c = &m.config;
    assert_eq!(m.family, ModelFamily::InklingLoopedMoe);
    assert_eq!(
        (
            c.moe.num_experts,
            c.residual.loop_start_layer,
            c.residual.loop_end_layer
        ),
        (4, 6, 18)
    );
    assert_eq!((c.residual.loop_count, c.residual.controller_rank), (3, 32));
    assert_eq!(
        (m.gu_dtype, m.dn_dtype),
        (TensorDType::Nvfp4G16, TensorDType::Nvfp4G16)
    );

    let main_loader = SafetensorsLoader::open(dir.path()).unwrap();
    assert!(!main_loader.has("layers.0.input_layernorm.weight"));
    let (gu_bank, dn_bank) =
        load_fused_w13_experts_layer(&main_loader, "model.llm.layers.", 0, 4, 128, 256).unwrap();
    assert_eq!(
        (gu_bank.dtype(), dn_bank.dtype()),
        (TensorDType::Nvfp4G16, TensorDType::Nvfp4G16)
    );
    assert_eq!(
        gu_bank.global_scales(),
        &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0][..]
    );
    assert_eq!(dn_bank.global_scales(), &[0.25, 0.5, 0.75, 1.0][..]);
}

#[test]
fn inspect_hf_draft_dir_detects_dflash2_and_qwen4_is_causal() {
    let draft_cfg = r#"{
        "architectures": ["DFlashDraftModel"], "model_type": "dflash_qwen3",
        "hidden_size": 256, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 64, "intermediate_size": 512,
        "vocab_size": 1024, "block_size": 16, "mask_token_id": 151669, "target_layer_ids": [1, 3, 5, 7]
    }"#;
    let draft_dir = write_hf_dir(Some(draft_cfg), &[bf16_fill("norm.weight", &[256], 1.0)]);
    let draft_info = inspect_hf_draft_dir(draft_dir.path()).unwrap();
    let dcfg = draft_info.dflash2.expect("dflash2 config");
    assert_eq!(draft_info.draft_family, Some(HfDraftFamily::DFlash2));
    assert_eq!((dcfg.block_size, dcfg.mask_token_id), (16, 151669));
    assert!(!dcfg.causal_block_enabled());

    // Regression guard: `RadixArk/Qwen4-35B-A3B-Dflash2` uses top-level `"is_causal": true`
    // alongside `"draft_vocab_size"` + `"dflash_config"`.
    let q4_df2_cfg = r#"{
        "architectures": ["DFlash2DraftModel"], "model_type": "qwen3",
        "hidden_size": 2048, "num_hidden_layers": 5, "num_attention_heads": 16,
        "num_key_value_heads": 2, "head_dim": 128, "intermediate_size": 6144,
        "vocab_size": 248320, "draft_vocab_size": 248320, "is_causal": true,
        "sliding_window": 2048, "rope_theta": 10000000, "block_size": 8,
        "dflash_config": {
            "block_size": 8, "target_layer_ids": [19, 23, 27, 31, 35],
            "mask_token_id": 248077, "conv_group_size": 16,
            "selector_rank": 256, "selector_top_k": 16
        }
    }"#;
    let q4_df2_dir = write_hf_dir(
        Some(q4_df2_cfg),
        &[
            bf16_fill("norm.weight", &[2048], 1.0),
            bf16_fill("layers.0.attention_conv.base_kernel", &[128, 2], 1.0),
            bf16_fill("candidate_selector.predecessor_codebook", &[16, 256], 1.0),
            bf16_fill("candidate_selector.successor_codebook", &[16, 256], 1.0),
        ],
    );
    let q4_df2 = inspect_hf_draft_dir(q4_df2_dir.path()).unwrap();
    let q4_ext = q4_df2.dflash2.expect("qwen4 dflash2 config");
    assert_eq!(q4_df2.draft_family, Some(HfDraftFamily::DFlash2));
    assert!(q4_ext.causal_block_enabled());
    assert!(q4_ext.gated_conv_enabled() && q4_ext.has_selector);
    assert_eq!(
        (
            q4_ext.block_size,
            q4_ext.mask_token_id,
            q4_ext.selector_rank,
            q4_ext.selector_top_k
        ),
        (8, 248_077, 256, 16)
    );
    assert_eq!(&q4_df2.config.mtp.aux_layer_ids[..5], &[19, 23, 27, 31, 35]);
    assert!((q4_df2.config.rope_theta - 10_000_000.0).abs() < 1.0);
}

#[test]
fn dense_gate_up_uses_planar_q8_and_fp16_but_interleaved_w4_tiles() {
    let dir = write_hf_dir(
        None,
        &[
            bf16_fill("gate.weight", &[32, 128], 127.0),
            f32_fill("up.weight", &[32, 128], -254.0),
        ],
    );
    let loader = SafetensorsLoader::open(dir.path()).unwrap();
    let load = |dt| load_fused_gate_up(&loader, "gate", "up", dt, (128, 128)).unwrap();

    let q8 = load(TensorDType::Q8_0);
    let (gate, up) = q8.qweight_bytes().split_at(32 * 128);
    assert_eq!((gate, up), (&[127u8; 32 * 128][..], &[129u8; 32 * 128][..]));
    assert_approx(f16_at(q8.scale_bytes(), 31), 1.0, 1e-6);
    assert_approx(f16_at(q8.scale_bytes(), 32), 2.0, 1e-6);

    let fp16 = load(TensorDType::F16);
    assert_approx(f16_at(fp16.qweight_bytes(), 32 * 128 - 1), 127.0, 1e-6);
    assert_approx(f16_at(fp16.qweight_bytes(), 32 * 128), -254.0, 1e-6);

    let w4 = load(TensorDType::W4A16G128);
    let vals = unpack_w4(w4.qweight_bytes(), w4.scale_bytes(), 64, 128);
    assert_approx(vals[16 * 128], -254.0, 0.1);
    assert_approx(vals[32 * 128], 127.0, 0.1);
}

#[test]
fn dense_q8_qkv_preserves_unequal_projection_rows_and_scales() {
    let dir = write_hf_dir(
        None,
        &[
            bf16_fill("q.weight", &[32, 128], 127.0),
            bf16_fill("k.weight", &[16, 128], -254.0),
            bf16_fill("v.weight", &[16, 128], 508.0),
        ],
    );
    let loader = SafetensorsLoader::open(dir.path()).unwrap();
    let qkv = load_fused_qkv(&loader, "q", "k", "v", TensorDType::Q8_0, (128, 128)).unwrap();
    let vals = xedeek_core::quant::q8::dequantize_unpack_q8_g128(
        bytemuck::cast_slice(qkv.qweight_bytes()),
        bytemuck::cast_slice(qkv.scale_bytes()),
        qkv.rows(),
        qkv.cols(),
    )
    .unwrap();
    assert_eq!(&vals[..32 * 128], &[127.0; 32 * 128]);
    assert_eq!(&vals[32 * 128..48 * 128], &[-254.0; 16 * 128]);
    assert_eq!(&vals[48 * 128..], &[508.0; 16 * 128]);
}

#[test]
fn native_experts_check_every_projection_and_prefer_fused_sources() {
    let mut entries = ar_batch(&[
        ("model.layers.0.mlp.experts.0.gate_proj", 128, 128, 10, 0.25),
        ("model.layers.0.mlp.experts.0.up_proj", 128, 128, 10, 0.25),
        ("model.layers.0.mlp.experts.0.down_proj", 128, 128, 10, 0.25),
        ("model.layers.0.mlp.experts.1.gate_proj", 128, 128, 10, 0.25),
        ("model.layers.0.mlp.experts.1.up_proj", 128, 128, 10, 0.25),
    ]);
    entries.push(bf16_0(
        "model.layers.0.mlp.experts.1.down_proj.weight",
        &[128, 128],
    ));
    let dir = write_hf_dir(None, &entries);
    let loader = SafetensorsLoader::open(dir.path()).unwrap();
    xedeek_model_io::require_packed_experts(&loader, "model.layers.", 1, 1).unwrap();
    let err = xedeek_model_io::require_packed_experts(&loader, "model.layers.", 1, 2).unwrap_err();
    assert!(err
        .to_string()
        .contains("model.layers.0.mlp.experts.1.down_proj"));

    entries.extend([
        bf16_0("model.layers.0.mlp.experts.gate_up_proj", &[1, 256, 128]),
        bf16_0("model.layers.0.mlp.experts.down_proj", &[1, 128, 128]),
    ]);
    let fused = write_hf_dir(None, &entries);
    let loader = SafetensorsLoader::open(fused.path()).unwrap();
    let err = xedeek_model_io::require_packed_experts(&loader, "model.layers.", 1, 1).unwrap_err();
    assert!(matches!(err, xedeek_model_io::HfError::UnsupportedDtype(_)));
}

fn write_fusions_and_ple_fixture() -> (TempDir, Vec<f32>) {
    let (gate_mat, up_mat, dn_mat) = (
        det_mat(128, 128, 0.4),
        det_mat(128, 128, 0.4),
        det_mat(128, 128, 0.4),
    );
    let ple_shard = det_mat(16, 16, 0.5);
    let p = "model.layers.1.ple";
    let e = "model.layers.0.mlp.experts";
    let dir = write_hf_dir(
        None,
        &[
            bf16_det("l0.q_proj.weight", 128, 128, 0.4),
            bf16_det("l0.k_proj.weight", 64, 128, 0.4),
            bf16_det("l0.v_proj.weight", 64, 128, 0.4),
            bf16_det("l0.q_gated.weight", 256, 128, 0.3),
            bf16_v("l0.gate_proj.weight", &[128, 128], &gate_mat),
            bf16_v("l0.up_proj.weight", &[128, 128], &up_mat),
            bf16_fill("l0.norm.weight", &[128], 0.5),
            bf16_v(format!("{e}.0.gate_proj.weight"), &[128, 128], &gate_mat),
            bf16_v(format!("{e}.0.up_proj.weight"), &[128, 128], &up_mat),
            bf16_v(format!("{e}.0.down_proj.weight"), &[128, 128], &dn_mat),
            bf16_v(format!("{e}.1.gate_proj.weight"), &[128, 128], &gate_mat),
            bf16_v(format!("{e}.1.up_proj.weight"), &[128, 128], &up_mat),
            bf16_v(format!("{e}.1.down_proj.weight"), &[128, 128], &dn_mat),
            bf16_det("hc.input_mix_weight_down.weight", 32, 128, 0.1),
            bf16_det("hc.input_mix_weight_up.weight", 128, 32, 0.1),
            f32_v(
                "hc.block_inject_weight.weight",
                &[4, 128],
                &det_mat(4, 128, 0.1),
            ),
            bf16_det(format!("{p}.key_proj.weight"), 256, 128, 0.2),
            bf16_det(format!("{p}.value_proj.weight"), 128, 128, 0.2),
            i64_v(
                format!("{p}.ple_embedding.layer_multipliers"),
                &[1, 31, 997],
            ),
            i64_v(
                format!("{p}.ple_embedding.ngram_heads_vocab_sizes"),
                &[17, 19, 23, 29],
            ),
            i64_v(
                format!("{p}.ple_embedding.ngram_heads_offsets"),
                &[0, 17, 36, 59],
            ),
            f32_fill(format!("{p}.norm_key.weight"), &[256], 0.0),
            f32_fill(format!("{p}.norm_query.weight"), &[256], 0.0),
            f32_fill(format!("{p}.norm_conv.weight"), &[256], 0.0),
            f32_fill(format!("{p}.conv1d.weight"), &[256, 1, 4], 0.25),
            bf16_v(
                format!("{p}.ple_embedding.ngram_embedding.shard_0.weight"),
                &[16, 16],
                &ple_shard,
            ),
        ],
    );
    (dir, ple_shard)
}

#[test]
fn load_linear_fusions_and_moe_expert_banks_roundtrip() {
    let (nv_qw, nv_sc, nv_gs) = quantize_pack_nvfp4_g16(&det_mat(32, 128, 0.5), 32, 128).unwrap();
    assert!(!nv_qw.is_empty() && !nv_sc.is_empty() && nv_gs > 0.0);

    let (dir, _) = write_fusions_and_ple_fixture();
    let loader = SafetensorsLoader::open(dir.path()).unwrap();
    let w4 = TensorDType::W4A16G128;

    let qkv = load_fused_qkv(
        &loader,
        "l0.q_proj",
        "l0.k_proj",
        "l0.v_proj",
        w4,
        (128, 128),
    )
    .unwrap();
    assert_eq!((qkv.dtype(), qkv.rows(), qkv.cols()), (w4, 256, 128));
    assert_eq!(
        load_linear(&loader, "l0.q_proj", TensorDType::Q8_0, (128, 128))
            .unwrap()
            .dtype(),
        TensorDType::Q8_0
    );
    let (qo, go) = load_deinterleaved_q_gate(&loader, "l0.q_gated", 2, 64, w4, (128, 128)).unwrap();
    assert_eq!(
        (qo.rows(), qo.cols(), go.rows(), go.cols()),
        (128, 128, 128, 128)
    );
    let gu = load_fused_gate_up(&loader, "l0.gate_proj", "l0.up_proj", w4, (128, 128)).unwrap();
    assert_eq!((gu.rows(), gu.cols()), (256, 128));
    assert_approx(
        load_norm_f32(&loader, "l0.norm.weight", true).unwrap()[0],
        1.5,
        1e-3,
    );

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
    assert_eq!((gu_bank.dtype(), dn_bank.dtype()), (w4, w4));
    let (ne, rpe, cols, qw, sc) = expect_w4_bank(dn_bank);
    assert_eq!((ne, rpe, cols), (2, 128, 128));
    assert_eq!(
        dequantize_unpack_w4a16_g128(&qw[..qw.len() / 2], &sc[..sc.len() / 2], 128, 128)
            .unwrap()
            .len(),
        128 * 128
    );
}

#[test]
fn load_dynamic_hc_and_ple_ram_tables_roundtrip() {
    let (dir, ple_shard) = write_fusions_and_ple_fixture();
    let loader = SafetensorsLoader::open(dir.path()).unwrap();

    let dhc = load_dynamic_hc(&loader, "hc", false, true).unwrap();
    assert_eq!(
        (dhc.lowrank, dhc.up_k_pad, dhc.inject_f16.is_some()),
        (32, 128, true)
    );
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
            scale_span: None,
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
    let cfg = r#"{
        "architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text", "hidden_size": 256, "num_hidden_layers": 4,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "intermediate_size": 512,
            "moe_intermediate_size": 128, "shared_expert_intermediate_size": 128,
            "num_experts": 4, "num_experts_per_tok": 2, "vocab_size": 1024,
            "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "full_attention_interval": 4,
            "linear_num_key_heads": 2, "linear_key_head_dim": 32,
            "linear_num_value_heads": 4, "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4,
            "hc_count": 4, "hc_lowrank": 32
        }
    }"#;
    let dir = write_hf_dir(
        Some(cfg),
        &[bf16_fill("lm_head.weight", &[1024, 256], 0.01)],
    );
    let mut extra = build_mtp_core_entries();
    write_st(&dir.path().join("model_extra_tensors.safetensors"), &extra);
    assert!(!dir_has_embedded_mtp(dir.path()));

    let p = "mtp.layers.0.mlp.experts.0";
    extra.extend([
        bf16_fill(format!("{p}.gate_proj.weight"), &[4, 4], 0.25),
        bf16_fill(format!("{p}.up_proj.weight"), &[4, 4], 0.25),
        bf16_fill(format!("{p}.down_proj.weight"), &[4, 4], 0.25),
    ]);
    write_st(&dir.path().join("model_extra_tensors.safetensors"), &extra);
    assert!(dir_has_embedded_mtp(dir.path()));
    let m = inspect_hf_dir(dir.path()).unwrap();
    assert!(m.has_embedded_mtp);
    assert_eq!(m.draft_family, Some(HfDraftFamily::Qwen4Mtp));
}

#[test]
fn load_inkling_experts_mxfp8_applies_ue8m0_scales_and_rejects_missing_scale() {
    // FP8 E4M3FN byte 0x38 == +1.0; UE8M0 byte 124 == 0.125, 123 == 0.0625.
    let l20 = "model.llm.layers.20.mlp.experts";
    let l21 = "model.llm.layers.21.mlp.experts";
    let dir = write_hf_dir(
        None,
        &[
            fp8_1(format!("{l20}.w13_weight"), &[2, 256, 128]),
            st(
                format!("{l20}.w13_weight_scale"),
                "U8",
                &[2, 256, 4],
                vec![124u8; 2 * 256 * 4],
            ),
            fp8_1(format!("{l20}.w2_weight"), &[2, 128, 128]),
            st(
                format!("{l20}.w2_weight_scale"),
                "U8",
                &[2, 128, 4],
                vec![123u8; 2 * 128 * 4],
            ),
            fp8_1(format!("{l21}.w13_weight"), &[2, 256, 128]),
        ],
    );
    let loader = SafetensorsLoader::open(dir.path()).unwrap();
    let (sh13, vals13) = load_quantized_f32(&loader, &format!("{l20}.w13_weight")).unwrap();
    assert_eq!(sh13, vec![2, 256, 128]);
    assert!((vals13[0] - 0.125).abs() < 1e-6);

    let (gu_bank, dn_bank) =
        load_fused_w13_experts_layer(&loader, "model.llm.layers.", 20, 2, 128, 128).unwrap();
    assert_eq!(gu_bank.dtype(), TensorDType::W4A16G128);
    let (_, _, _, qw, sc) = expect_w4_bank(dn_bank);
    let e0 =
        dequantize_unpack_w4a16_g128(&qw[..qw.len() / 2], &sc[..sc.len() / 2], 128, 128).unwrap();
    assert!((e0[0] - 0.0625).abs() < 0.01);
    assert!(load_quantized_f32(&loader, &format!("{l21}.w13_weight")).is_err());
}

#[test]
fn has_available_draft_and_resolve_tokenizer_path_cover_all_tiers() {
    let dir = TempDir::new().unwrap();
    assert!(!has_available_draft(dir.path(), None));
    assert!(!has_available_draft(dir.path(), Some(Path::new(""))));
    assert!(has_available_draft(
        dir.path(),
        Some(Path::new("/tmp/custom-draft"))
    ));

    write_st(
        &dir.path().join("model.safetensors"),
        &[f32_fill("mtp_layers.0.gate.weight", &[4], 0.0)],
    );
    assert!(has_available_draft(dir.path(), None));
    assert_eq!(resolve_tokenizer_path(dir.path(), None), None);

    let compat_tok = dir.path().join("tokenizer-compat/tokenizer.json");
    fs::create_dir_all(compat_tok.parent().unwrap()).unwrap();
    fs::write(&compat_tok, "{}").unwrap();
    assert_eq!(resolve_tokenizer_path(dir.path(), None), Some(compat_tok));

    let primary_tok = dir.path().join("tokenizer.json");
    fs::write(&primary_tok, "{}").unwrap();
    assert_eq!(
        resolve_tokenizer_path(dir.path(), Some(Path::new(""))),
        Some(primary_tok)
    );
    assert_eq!(
        resolve_tokenizer_path(dir.path(), Some(Path::new("/custom/tok.json"))),
        Some(PathBuf::from("/custom/tok.json"))
    );
}

#[test]
fn inspect_dflash2_supports_8_aux_layers_and_rope_parameters_theta() {
    let cfg = r#"{
        "architectures": ["DFlashDraftModel"], "model_type": "qwen3",
        "hidden_size": 256, "intermediate_size": 512, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "vocab_size": 1024,
        "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
        "dflash_config": {"block_size": 16, "mask_token_id": 248077, "target_layer_ids": [1, 10, 18, 27, 35, 44, 52, 61]}
    }"#;
    let dir = write_hf_dir(Some(cfg), &[bf16_0("fc.weight", &[256, 2048])]);

    let m = inspect_hf_draft_dir(dir.path()).unwrap();
    assert_eq!(m.config.mtp.num_aux_layers, 8);
    assert_eq!(m.config.aux_layers(), &[1, 10, 18, 27, 35, 44, 52, 61]);
    assert!((m.config.rope_theta - 10_000_000.0).abs() < 1.0);
    assert_eq!(m.dflash2.expect("dflash2").mask_token_id, 248_077);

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
    let entries = fp8_batch(&[
        (
            "model.layers.0.mlp.gate",
            &[2, 4],
            "weight_scale_inv",
            &[1, 2],
            &[0.5, 2.0],
        ),
        (
            "model.layers.0.linear_attn.in_proj_a",
            &[2, 2],
            "weight_scale",
            &[1],
            &[0.25],
        ),
    ]);
    let dir = write_hf_dir(None, &entries);
    let loader = SafetensorsLoader::open(dir.path()).unwrap();

    let (gate_sh, g) = load_tensor_f16_bytes(&loader, "model.layers.0.mlp.gate.weight").unwrap();
    assert_eq!(gate_sh, vec![2, 4]);
    assert_approx(f16_at(&g, 0), 0.5, 1e-3);
    assert_approx(f16_at(&g, 1), 0.5, 1e-3);
    assert_approx(f16_at(&g, 2), 2.0, 1e-3);
    assert_approx(f16_at(&g, 3), 2.0, 1e-3);
    assert_approx(f16_at(&g, 4), 0.5, 1e-3);
    assert_approx(f16_at(&g, 7), 2.0, 1e-3);

    let (a_sh, a) =
        load_tensor_f16_bytes(&loader, "model.layers.0.linear_attn.in_proj_a.weight").unwrap();
    assert_eq!(a_sh, vec![2, 2]);
    assert_approx(f16_at(&a, 0), 0.25, 1e-3);
    assert_approx(f16_at(&a, 3), 0.25, 1e-3);
}

const DHC_AUTOROUND_CFG: &str = r#"{
    "model_type": "qwen3_next", "num_hidden_layers": 2, "hidden_size": 128,
    "num_attention_heads": 1, "num_key_value_heads": 1, "head_dim": 128, "vocab_size": 256,
    "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 128,
    "linear_num_key_heads": 1, "linear_num_value_heads": 2, "linear_value_head_dim": 128,
    "hc_count": 4, "hc_lowrank": 128, "ple_layer_ids": [2],
    "ngram_size": 3, "heads_per_ngram": 8, "ple_embed_dim": 128,
    "quantization_config": {"quant_method": "auto-round", "bits": 4, "group_size": 128, "sym": true}
}"#;

#[test]
fn dhc_and_ple_support_blockwise_fp8_scales() {
    let fp8_entries = fp8_batch(&[
        (
            "hc.input_mix_weight_down",
            &[128, 512],
            "weight_scale_inv",
            &[1, 4],
            &[0.5; 4],
        ),
        (
            "hc.input_mix_weight_up",
            &[512, 128],
            "weight_scale_inv",
            &[4, 1],
            &[0.25; 4],
        ),
        (
            "hc.block_inject_weight",
            &[4, 512],
            "weight_scale",
            &[1],
            &[0.75],
        ),
        (
            "model.layers.1.ple.key_proj",
            &[512, 128],
            "weight_scale_inv",
            &[4, 1],
            &[0.5; 4],
        ),
        (
            "model.layers.1.ple.value_proj",
            &[128, 128],
            "weight_scale_inv",
            &[1, 1],
            &[0.25],
        ),
    ]);
    let fp8_dir = write_hf_dir(None, &fp8_entries);

    let fp8_loader = SafetensorsLoader::open(fp8_dir.path()).unwrap();
    let dhc_fp8 = load_dynamic_hc(&fp8_loader, "hc", false, true).unwrap();
    assert_eq!(dhc_fp8.dtype, TensorDType::W4A16G128);
    assert_eq!((dhc_fp8.lowrank, dhc_fp8.up_k_pad), (128, 128));
    assert_approx(
        unpack_w4(&dhc_fp8.down_qw, &dhc_fp8.down_sc, 128, 512)[0],
        0.5,
        0.05,
    );
    assert_approx(f16_at(&dhc_fp8.inject_f16.unwrap(), 0), 0.75, 1e-3);
}

#[test]
fn dhc_and_ple_support_prequant_autoround_and_mixed_layers() {
    let hc = "model.layers.0.attn_hyper_connection";
    let mut ar_entries = ar_batch(&[
        (&format!("{hc}.input_mix_weight_down"), 128, 512, 10, 0.25),
        (&format!("{hc}.input_mix_weight_up"), 512, 128, 12, 0.25),
        (
            "model.hyper_connection_mixer.input_mix_weight_down",
            128,
            512,
            10,
            0.25,
        ),
        ("model.layers.1.ple.key_proj", 512, 128, 10, 0.25),
        ("model.layers.1.ple.value_proj", 128, 128, 12, 0.25),
    ]);
    ar_entries.push(bf16_0(
        "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
        &[4, 8],
    ));
    let ar_dir = write_hf_dir(Some(DHC_AUTOROUND_CFG), &ar_entries);

    let m = inspect_hf_dir(ar_dir.path()).unwrap();
    assert_eq!(m.family, ModelFamily::FlashNextMoe);
    let l0 = m.layer_dhc[0].expect("l0 dhc");
    assert_eq!(
        (l0.lowrank, l0.up_k_pad, l0.dtype),
        (128, 128, TensorDType::W4A16G128)
    );
    assert_eq!(m.final_dhc.expect("final dhc").lowrank, 128);
    let ple = m.ple_meta.expect("ple");
    assert_eq!((ple.proj_dtype, ple.ple_dim), (TensorDType::W4A16G128, 8));

    let ar_loader = SafetensorsLoader::open(ar_dir.path()).unwrap();
    let ar_dhc = load_dynamic_hc(&ar_loader, hc, false, false).unwrap();
    assert_approx(
        unpack_w4(&ar_dhc.down_qw, &ar_dhc.down_sc, 128, 512)[0],
        0.5,
        1e-4,
    );

    // Mixed attn/mlp, mixed down/up, and heterogeneous layer-0 W4 vs layer-1 Q8 are all tracked.
    let hc0_a = "model.layers.0.attn_hyper_connection";
    let hc0_m = "model.layers.0.mlp_hyper_connection";
    let hc1_a = "model.layers.1.attn_hyper_connection";
    let hc1_m = "model.layers.1.mlp_hyper_connection";
    let fhc = "model.hyper_connection_mixer";
    let mut mixed = ar_batch(&[
        ("model.layers.0.mlp.experts.0.down_proj", 128, 128, 10, 0.25),
        (
            &format!("{hc0_a}.input_mix_weight_down"),
            128,
            512,
            10,
            0.25,
        ),
        (&format!("{hc0_a}.input_mix_weight_up"), 512, 128, 12, 0.25),
        (
            &format!("{hc0_m}.input_mix_weight_down"),
            128,
            512,
            10,
            0.25,
        ),
        (
            &format!("{hc1_m}.input_mix_weight_down"),
            128,
            512,
            10,
            0.25,
        ),
        (&format!("{hc1_m}.input_mix_weight_up"), 512, 128, 12, 0.25),
    ]);
    mixed.extend([
        bf16_0(format!("{hc0_m}.input_mix_weight_up.weight"), &[512, 128]),
        bf16_0(format!("{hc1_a}.input_mix_weight_down.weight"), &[128, 512]),
        bf16_0(format!("{hc1_a}.input_mix_weight_up.weight"), &[512, 128]),
        bf16_0(format!("{fhc}.input_mix_weight_down.weight"), &[128, 512]),
        bf16_0(format!("{fhc}.input_mix_weight_up.weight"), &[512, 128]),
        bf16_0("model.layers.1.ple.key_proj.weight", &[512, 128]),
        bf16_0("model.layers.1.ple.value_proj.weight", &[128, 128]),
        bf16_0(
            "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
            &[4, 8],
        ),
    ]);
    let mixed_dir = write_hf_dir(Some(DHC_AUTOROUND_CFG), &mixed);
    let mm = inspect_hf_dir(mixed_dir.path()).unwrap();
    assert_eq!(mm.layer_dhc[0].unwrap().dtype, TensorDType::W4A16G128);
    assert_eq!(mm.layer_mlp_dhc[0].unwrap().dtype, TensorDType::Q8_0);
    assert_eq!(mm.layer_dhc[1].unwrap().dtype, TensorDType::Q8_0);
    assert_eq!(mm.layer_mlp_dhc[1].unwrap().dtype, TensorDType::W4A16G128);
    assert_eq!(mm.final_dhc.unwrap().dtype, TensorDType::Q8_0);
    assert_eq!(mm.ple_meta.unwrap().proj_dtype, TensorDType::W4A16G128);
}

#[test]
fn dhc_non_128_lowrank_pads_up_k_to_128() {
    let pad_entries = [
        bf16_fill("hc32.input_mix_weight_down.weight", &[32, 512], 0.5),
        bf16_fill("hc32.input_mix_weight_up.weight", &[512, 32], 0.25),
    ];
    let pad_dir = write_hf_dir(None, &pad_entries);
    let pad_loader = SafetensorsLoader::open(pad_dir.path()).unwrap();
    let pad_dhc = load_dynamic_hc(&pad_loader, "hc32", true, false).unwrap();
    assert_eq!(
        (pad_dhc.dtype, pad_dhc.lowrank, pad_dhc.up_k_pad),
        (TensorDType::Q8_0, 32, 128)
    );
    let up_unpacked = xedeek_model_io::quant_ext::unpack_q8_g128(
        bytemuck::cast_slice(&pad_dhc.up_qw),
        bytemuck::cast_slice(&pad_dhc.up_sc),
        512,
        128,
    )
    .unwrap();
    assert_approx(up_unpacked[0], 0.25, 1e-2);
    assert_approx(up_unpacked[32], 0.0, 1e-6);
}

#[test]
fn inspect_qwen38_flash_next_180b_manifest_full_geometry() {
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
    let hc0 = "model.layers.0.attn_hyper_connection";
    let dir = write_hf_dir(
        Some(cfg),
        &[
            bf16_0(format!("{hc0}.input_mix_weight_down.weight"), &[320, 4]),
            bf16_0(format!("{hc0}.block_inject_weight.weight"), &[4, 4]),
            bf16_0(
                "model.hyper_connection_mixer.input_mix_weight_down.weight",
                &[320, 4],
            ),
            bf16_0("model.layers.1.ple.key_proj.weight", &[4, 4]),
            st(
                "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
                "F8_E4M3",
                &[2, 160],
                vec![0u8; 320],
            ),
        ],
    );
    let m = inspect_hf_dir(dir.path()).unwrap();
    let c = &m.config;
    assert_eq!(m.family, ModelFamily::FlashNextMoe);
    assert_eq!((c.num_hidden_layers, c.hidden_size), (48, 2560));
    assert_eq!((c.moe.num_experts, c.moe.num_experts_per_tok), (512, 10));
    assert_eq!(
        (c.moe.moe_intermediate_size, c.moe.shared_inter, c.head_dim),
        (640, 640, 256)
    );
    assert_eq!((c.num_attention_heads, c.num_key_value_heads), (24, 2));
    assert_eq!(
        (
            c.mixer.gdn_num_k_heads,
            c.mixer.gdn_num_v_heads,
            c.residual.ple_dim
        ),
        (16, 48, 160)
    );
    assert_eq!(
        (m.gu_dtype, m.dn_dtype),
        (TensorDType::W3A16G64, TensorDType::W4A16G128)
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

const LLAMA3_CFG: &str = r#"{
    "architectures": ["LlamaForCausalLM"], "model_type": "llama",
    "num_hidden_layers": 32, "hidden_size": 4096, "intermediate_size": 14336,
    "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
    "vocab_size": 128256, "max_position_embeddings": 131072, "rms_norm_eps": 1e-5,
    "rope_theta": 500000.0, "attention_bias": false, "mlp_bias": false, "tie_word_embeddings": false,
    "quantization_config": {"quant_method": "auto-round", "bits": 4, "group_size": 128, "sym": true}
}"#;

const MISTRAL_CFG: &str = r#"{
    "architectures": ["MistralForCausalLM"], "model_type": "mistral",
    "num_hidden_layers": 40, "hidden_size": 5120, "intermediate_size": 32768,
    "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
    "vocab_size": 131072, "max_position_embeddings": 32768, "rms_norm_eps": 1e-5,
    "rope_theta": 100000000.0, "sliding_window": null,
    "quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "desc_act": false}
}"#;

#[test]
fn inspect_llama3_bf16_fp8_and_mistral_dense_manifests() {
    let mut llama_entries = vec![
        bf16_0("model.embed_tokens.weight", &[16, 128]),
        bf16_fill("model.layers.0.input_layernorm.weight", &[128], 1.0),
    ];
    llama_entries.extend(ar_batch(&[
        ("model.layers.0.self_attn.q_proj", 128, 128, 10, 0.25),
        ("model.layers.0.self_attn.k_proj", 128, 128, 10, 0.25),
        ("model.layers.0.self_attn.v_proj", 128, 128, 10, 0.25),
    ]));
    let llama_dir = write_hf_dir(Some(LLAMA3_CFG), &llama_entries);

    let lm = inspect_hf_dir(llama_dir.path()).unwrap();
    assert_eq!(
        (lm.family, lm.config.head_dim, lm.config.mixer.has_qk_norm),
        (ModelFamily::Qwen3Dense, 128, false)
    );
    assert_eq!(lm.layer_prefix, "model.layers.");
    assert_approx(lm.config.rope_theta, 500_000.0, 1.0);
    let llama_loader = SafetensorsLoader::open(llama_dir.path()).unwrap();
    let a = "model.layers.0.self_attn";
    let qkv = load_fused_qkv(
        &llama_loader,
        &format!("{a}.q_proj"),
        &format!("{a}.k_proj"),
        &format!("{a}.v_proj"),
        TensorDType::W4A16G128,
        (128, 128),
    )
    .unwrap();
    assert_eq!(
        (qkv.dtype(), qkv.rows(), qkv.cols()),
        (TensorDType::W4A16G128, 384, 128)
    );

    let llama_fp8_dir = write_hf_dir(
        Some(
            r#"{"model_type": "llama", "num_hidden_layers": 2, "hidden_size": 256, "intermediate_size": 512, "num_attention_heads": 2, "num_key_value_heads": 2, "vocab_size": 128256, "rope_parameters": {"rope_theta": 500000.0}}"#,
        ),
        &fp8_sc(
            "model.layers.0.self_attn.q_proj",
            &[256, 256],
            "weight_scale_inv",
            &[2, 2],
            &[0.5; 4],
        ),
    );
    let fm = inspect_hf_dir(llama_fp8_dir.path()).unwrap();
    assert_eq!(
        (fm.family, fm.config.head_dim),
        (ModelFamily::Qwen3Dense, 128)
    );
    assert_approx(fm.config.rope_theta, 500_000.0, 1.0);
    let fp8_loader = SafetensorsLoader::open(llama_fp8_dir.path()).unwrap();
    let q_fp8 = load_linear(
        &fp8_loader,
        "model.layers.0.self_attn.q_proj",
        TensorDType::W4A16G128,
        (128, 128),
    )
    .unwrap();
    assert_eq!(q_fp8.dtype(), TensorDType::W4A16G128);

    let mistral_dir = write_hf_dir(
        Some(MISTRAL_CFG),
        &[bf16_0("model.embed_tokens.weight", &[16, 128])],
    );
    let mm = inspect_hf_dir(mistral_dir.path()).unwrap();
    assert_eq!(
        (mm.family, mm.config.head_dim, mm.config.hidden_size),
        (ModelFamily::Qwen3Dense, 128, 5120)
    );
    assert!(!mm.config.mixer.has_qk_norm);
}

#[test]
fn inspect_llama3_and_mistral_reject_unsupported_boundaries() {
    let llama_dir = write_hf_dir(
        Some(LLAMA3_CFG),
        &[bf16_0("model.embed_tokens.weight", &[16, 128])],
    );
    let mistral_dir = write_hf_dir(
        Some(MISTRAL_CFG),
        &[bf16_0("model.embed_tokens.weight", &[16, 128])],
    );
    assert_cfg_err(
        mistral_dir.path(),
        &MISTRAL_CFG.replace("\"sliding_window\": null", "\"sliding_window\": 4096"),
        "sliding_window",
    );
    assert_cfg_err(
        llama_dir.path(),
        &LLAMA3_CFG.replace("\"head_dim\": 128", "\"head_dim\": 64"),
        "head_dim=128",
    );
    assert_cfg_err(
        llama_dir.path(),
        &LLAMA3_CFG.replace("\"attention_bias\": false", "\"attention_bias\": true"),
        "attention_bias",
    );
    assert_cfg_err(
        llama_dir.path(),
        &LLAMA3_CFG.replace("\"mlp_bias\": false", "\"mlp_bias\": true"),
        "mlp_bias",
    );
    assert_cfg_err(
        mistral_dir.path(),
        &MISTRAL_CFG.replace("\"model_type\": \"mistral\"", "\"model_type\": \"mixtral\""),
        "unsupported",
    );
}

#[test]
fn inspect_qwen35_35b_a3b_and_qwen3_coder_next_manifests_without_dhc_ple_indexer() {
    // 1. Qwen3.5-35B-A3B
    let q35_cfg = r#"{
        "architectures": ["Qwen3_5MoeForConditionalGeneration"], "model_type": "qwen3_5_moe",
        "text_config": {
            "model_type": "qwen3_5_moe_text", "num_hidden_layers": 8, "hidden_size": 2048,
            "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
            "vocab_size": 248320, "max_position_embeddings": 262144, "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25},
            "num_experts": 256, "num_experts_per_tok": 8, "linear_num_key_heads": 16,
            "linear_num_value_heads": 32, "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
            "layer_types": ["linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention"]
        }
    }"#;
    let q35_dir = write_hf_dir(
        Some(q35_cfg),
        &[
            bf16_0("model.language_model.embed_tokens.weight", &[16, 128]),
            bf16_0("lm_head.weight", &[16, 128]),
        ],
    );
    let qm = inspect_hf_dir(q35_dir.path()).unwrap();
    let qc = &qm.config;
    assert_eq!(
        (qm.family, qm.layer_prefix.as_str()),
        (ModelFamily::FlashNextMoe, "model.language_model.layers.")
    );
    assert_eq!((qc.num_hidden_layers, qc.mixer.full_attn_stride), (8, 4));
    assert_eq!((qc.moe.num_experts, qc.moe.num_experts_per_tok), (256, 8));
    assert_eq!(
        (
            qc.moe.moe_intermediate_size,
            qc.moe.shared_inter,
            qc.mixer.partial_rotary_dim
        ),
        (512, 512, 64)
    );
    assert_eq!(
        (
            qc.mixer.qsa_indexer_heads,
            qc.residual.ple_heads,
            qc.residual.ple_dim,
            qc.residual.hc_count
        ),
        (0, 0, 0, 4)
    );
    assert!(qm.ple_meta.is_none() && qm.final_dhc.is_none() && qm.layer_dhc[0].is_none());

    // 2. Qwen3-Coder-Next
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
    let coder_dir = write_hf_dir(
        Some(coder_cfg),
        &[bf16_0("model.embed_tokens.weight", &[16, 128])],
    );
    let cm = inspect_hf_dir(coder_dir.path()).unwrap();
    let cc = &cm.config;
    assert_eq!(
        (cm.family, cm.layer_prefix.as_str()),
        (ModelFamily::FlashNextMoe, "model.layers.")
    );
    assert_eq!(
        (
            cc.num_hidden_layers,
            cc.moe.num_experts,
            cc.moe.num_experts_per_tok
        ),
        (48, 512, 10)
    );
    assert_eq!(
        (
            cc.moe.shared_inter,
            cc.mixer.qsa_indexer_heads,
            cc.residual.ple_heads
        ),
        (512, 0, 0)
    );
    assert!(cm.ple_meta.is_none() && cm.final_dhc.is_none() && cm.layer_dhc[0].is_none());

    // 3. Explicit boundary errors
    let bad_lt = r#"["linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention"]"#;
    assert_cfg_err(q35_dir.path(), &q35_cfg.replace(r#"["linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention"]"#, bad_lt), "");
    assert_cfg_err(
        coder_dir.path(),
        &coder_cfg.replace(
            "\"linear_key_head_dim\": 128",
            "\"linear_key_head_dim\": 64",
        ),
        "",
    );
}

#[test]
fn explicit_float_precision_preserves_packed_autoround_matrix() {
    let prefix = "model.layers.0.self_attn.o_proj";
    let mut entries = ar_batch(&[(prefix, 128, 256, 10, 0.25)]);
    entries.push(bf16_0("lm_head.weight", &[128, 256]));
    let dir = write_hf_dir(None, &entries);
    let loader = SafetensorsLoader::open(dir.path()).unwrap();
    let proj = load_linear(&loader, prefix, TensorDType::Q8_0, (128, 128)).unwrap();
    let head = load_linear(&loader, "lm_head", TensorDType::Q8_0, (128, 128)).unwrap();
    assert_eq!(
        (proj.dtype(), head.dtype()),
        (TensorDType::W4A16G128, TensorDType::Q8_0)
    );
    assert_approx(
        unpack_w4(proj.qweight_bytes(), proj.scale_bytes(), 128, 256)[0],
        0.5,
        1e-4,
    );
}

const MODELOPT_MIXED_CFG: &str = r#"{
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "model_type": "qwen4_moe",
    "quantization_config": {
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": {
            "lm_head": {"quant_algo": "MXFP8", "group_size": 32},
            "model.language_model.layers.0.linear_attn.in_proj_a": {"quant_algo": "MXFP8", "group_size": 32},
            "model.language_model.layers.0.mlp.shared_expert.gate_proj": {"quant_algo": "MXFP8", "group_size": 32},
            "model.language_model.layers.0.mlp.shared_expert.up_proj": {"quant_algo": "MXFP8", "group_size": 32},
            "model.language_model.layers.0.mlp.experts": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding": {"quant_algo": "NVFP4", "group_size": 16}
        }
    },
    "text_config": {
        "model_type": "qwen4_moe_text",
        "hidden_size": 128, "num_hidden_layers": 2,
        "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 64,
        "intermediate_size": 128, "moe_intermediate_size": 128,
        "shared_expert_intermediate_size": 128,
        "num_experts": 1, "num_experts_per_tok": 1, "vocab_size": 64,
        "rms_norm_eps": 1e-6, "rope_theta": 10000000.0, "full_attention_interval": 2,
        "linear_num_key_heads": 2, "linear_key_head_dim": 32,
        "linear_num_value_heads": 4, "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4,
        "hc_count": 4, "hc_lowrank": 64, "ple_layer_ids": [2],
        "ngram_size": 3, "heads_per_ngram": 4, "ple_embed_dim": 128
    }
}"#;

fn build_synthetic_modelopt_mixed_dir() -> TempDir {
    let mxfp8 = |pfx: &str, rows: usize, cols: usize, ue8: u8| -> [StEntry; 2] {
        [
            st(
                format!("{pfx}.weight"),
                "F8_E4M3",
                &[rows, cols],
                vec![0x38u8; rows * cols],
            ),
            st(
                format!("{pfx}.weight_scale"),
                "U8",
                &[rows, cols / 32],
                vec![ue8; rows * (cols / 32)],
            ),
        ]
    };
    let nvfp4 = |pfx: &str, rows: usize, cols: usize, gs: f32| -> [StEntry; 3] {
        [
            st(
                format!("{pfx}.weight"),
                "U8",
                &[rows, cols / 2],
                vec![0x22u8; rows * (cols / 2)],
            ),
            st(
                format!("{pfx}.weight_scale"),
                "F8_E4M3",
                &[rows, cols / 16],
                vec![0x40u8; rows * (cols / 16)],
            ),
            st(
                format!("{pfx}.weight_scale_2"),
                "F32",
                &[],
                gs.to_le_bytes().to_vec(),
            ),
        ]
    };
    let lp = "model.language_model.layers.";
    let ple = "model.language_model.layers.1.ple";
    let mut entries: Vec<StEntry> = vec![
        bf16_0("model.language_model.embed_tokens.weight", &[64, 128]),
        bf16_0(format!("{ple}.key_proj.weight"), &[512, 128]),
        bf16_0(format!("{ple}.value_proj.weight"), &[128, 128]),
        f32_fill(format!("{ple}.conv1d.weight"), &[512, 1, 4], 0.1),
        st(
            format!("{ple}.ple_embedding.ngram_embedding.shard_0.weight"),
            "U8",
            &[4, 8],
            vec![0x22u8; 32],
        ),
        st(
            format!("{ple}.ple_embedding.ngram_embedding.shard_0.weight_scale"),
            "F8_E4M3",
            &[4, 1],
            vec![0x40u8; 4],
        ),
        f32_v(
            format!("{ple}.ple_embedding.ngram_embedding.weight_scale_2"),
            &[1],
            &[0.25],
        ),
    ];
    entries.extend(mxfp8("lm_head", 64, 128, 128));
    entries.extend(mxfp8(&format!("{lp}0.linear_attn.in_proj_a"), 4, 128, 126));
    entries.extend(mxfp8(
        &format!("{lp}0.mlp.shared_expert.gate_proj"),
        128,
        128,
        128,
    ));
    entries.extend(mxfp8(
        &format!("{lp}0.mlp.shared_expert.up_proj"),
        128,
        128,
        126,
    ));
    entries.extend(mxfp8(&format!("{lp}1.self_attn.q_proj"), 256, 128, 128));
    entries.extend(mxfp8(&format!("{lp}1.self_attn.k_proj"), 128, 128, 126));
    entries.extend(mxfp8(&format!("{lp}1.self_attn.v_proj"), 128, 128, 128));
    entries.extend(nvfp4(
        &format!("{lp}0.mlp.experts.0.gate_proj"),
        128,
        128,
        0.25,
    ));
    entries.extend(nvfp4(
        &format!("{lp}0.mlp.experts.0.up_proj"),
        128,
        128,
        0.25,
    ));
    entries.extend(nvfp4(
        &format!("{lp}0.mlp.experts.0.down_proj"),
        128,
        128,
        0.25,
    ));
    write_hf_dir(Some(MODELOPT_MIXED_CFG), &entries)
}

#[test]
fn modelopt_mixed_precision_validates_config_and_discovers_nvfp4_ple() {
    use xedeek_model_io::prequant::{detect_prequant_format, PreQuantFormat};
    use xedeek_model_io::{
        loader_has_mxfp8, probe_gate_up_dtype, probe_linear_dtype, probe_qkv_dtype,
    };

    let valid = serde_json::json!({
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "lm_head": {"quant_algo": "MXFP8", "group_size": 32},
                "model.language_model.layers.0.mlp.experts": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding": {"quant_algo": "NVFP4", "group_size": 16}
            }
        }
    });
    assert_eq!(
        detect_prequant_format(&valid).unwrap(),
        PreQuantFormat::None
    );
    assert!(detect_prequant_format(&serde_json::json!({
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"}
    }))
    .is_err());
    assert!(detect_prequant_format(&serde_json::json!({
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {"lm_head": {"quant_algo": "INT2", "group_size": 32}}
        }
    }))
    .is_err());
    assert!(detect_prequant_format(&serde_json::json!({
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {"lm_head": {"quant_algo": "MXFP8", "group_size": 64}}
        }
    }))
    .is_err());

    let dir = build_synthetic_modelopt_mixed_dir();
    let man = inspect_hf_dir(dir.path()).unwrap();
    assert_eq!(man.family, ModelFamily::FlashNextMoe);
    assert_eq!(
        (man.lm_head_dtype, man.gu_dtype, man.dn_dtype),
        (
            TensorDType::Q8_0,
            TensorDType::Nvfp4G16,
            TensorDType::Nvfp4G16
        )
    );
    let ple_meta = man.ple_meta.expect("NVFP4 PLE meta discovered");
    assert_eq!(
        (ple_meta.ple_dim, ple_meta.total_rows, ple_meta.shards.len()),
        (16, 4, 1)
    );
    assert_eq!(ple_meta.shards[0].dtype, HfPleDtype::Nvfp4E2M1);
    assert!(ple_meta.shards[0].scale_span.is_some());
    assert_approx(ple_meta.weight_scale.unwrap(), 0.25, 1e-6);

    let lp = "model.language_model.layers.";
    let loader = SafetensorsLoader::open(dir.path()).unwrap();
    assert!(loader_has_mxfp8(&loader, "lm_head"));
    assert!(!loader_has_mxfp8(
        &loader,
        &format!("{lp}0.mlp.experts.0.gate_proj")
    ));
    assert_eq!(
        probe_linear_dtype(&loader, "lm_head", TensorDType::F16),
        TensorDType::Q8_0
    );
    assert_eq!(
        probe_qkv_dtype(
            &loader,
            &format!("{lp}1.self_attn.q_proj"),
            &format!("{lp}1.self_attn.k_proj"),
            &format!("{lp}1.self_attn.v_proj"),
            TensorDType::F16,
        ),
        TensorDType::Q8_0
    );
    assert_eq!(
        probe_gate_up_dtype(
            &loader,
            &format!("{lp}0.mlp.shared_expert.gate_proj"),
            &format!("{lp}0.mlp.shared_expert.up_proj"),
            TensorDType::F16,
        ),
        TensorDType::Q8_0
    );
}

#[test]
fn modelopt_mixed_precision_loads_mxfp8_q8_nvfp4_experts_and_nvfp4_ple() {
    use xedeek_core::quant::nvfp4::dequantize_unpack_nvfp4_g16;
    use xedeek_core::quant::q8::dequantize_unpack_q8_g128;
    use xedeek_model_io::extract_pruned_lm_head_from_hf;

    let dir = build_synthetic_modelopt_mixed_dir();
    let man = inspect_hf_dir(dir.path()).unwrap();
    let loader = SafetensorsLoader::open(dir.path()).unwrap();
    let lp = "model.language_model.layers.";
    let (f16, q8, pad) = (TensorDType::F16, TensorDType::Q8_0, (128, 128));

    let head = load_linear(&loader, "lm_head", f16, pad).unwrap();
    assert_eq!(head.dtype(), q8);
    assert_approx(
        dequantize_unpack_q8_g128(
            bytemuck::cast_slice(head.qweight_bytes()),
            bytemuck::cast_slice(head.scale_bytes()),
            64,
            128,
        )
        .unwrap()[0],
        2.0,
        0.02,
    );

    let qkv = load_fused_qkv(
        &loader,
        &format!("{lp}1.self_attn.q_proj"),
        &format!("{lp}1.self_attn.k_proj"),
        &format!("{lp}1.self_attn.v_proj"),
        f16,
        pad,
    )
    .unwrap();
    assert_eq!((qkv.dtype(), qkv.rows(), qkv.cols()), (q8, 512, 128));

    let (qp, gp) =
        load_deinterleaved_q_gate(&loader, &format!("{lp}1.self_attn.q_proj"), 2, 64, f16, pad)
            .unwrap();
    assert_eq!((qp.dtype(), gp.dtype()), (q8, q8));
    assert_approx(
        dequantize_unpack_q8_g128(
            bytemuck::cast_slice(qp.qweight_bytes()),
            bytemuck::cast_slice(qp.scale_bytes()),
            128,
            128,
        )
        .unwrap()[0],
        2.0,
        0.02,
    );

    let gu = load_fused_gate_up(
        &loader,
        &format!("{lp}0.mlp.shared_expert.gate_proj"),
        &format!("{lp}0.mlp.shared_expert.up_proj"),
        f16,
        pad,
    )
    .unwrap();
    assert_eq!((gu.dtype(), gu.rows(), gu.cols()), (q8, 256, 128));

    let (a_sh, a_f16) =
        load_tensor_f16_bytes(&loader, &format!("{lp}0.linear_attn.in_proj_a.weight")).unwrap();
    assert_eq!(a_sh, vec![4, 128]);
    assert_approx(f16_at(&a_f16, 0), 0.5, 1e-3);

    let (pqw, psc) =
        extract_pruned_lm_head_from_hf(dir.path(), &(0..16u32).collect::<Vec<_>>(), pad).unwrap();
    assert_approx(
        dequantize_unpack_w4a16_g128(&pqw, &psc, 16, 128).unwrap()[0],
        2.0,
        0.05,
    );

    let (gu_b, dn_b) =
        load_moe_experts_layer(&loader, lp, 0, 1, 128, 128, MoeQuantMode::W4a16G128, pad).unwrap();
    assert_eq!(
        (gu_b.dtype(), dn_b.dtype()),
        (TensorDType::Nvfp4G16, TensorDType::Nvfp4G16)
    );
    assert_approx(
        dequantize_unpack_nvfp4_g16(
            bytemuck::cast_slice(dn_b.qweight_bytes()),
            dn_b.scale_bytes(),
            dn_b.global_scales()[0],
            128,
            128,
        )
        .unwrap()[0],
        0.5,
        1e-4,
    );

    let q8_ple = pack_ple_ram_table(&man.ple_meta.expect("PLE"), PleRamQuant::Q8_0).unwrap();
    let mut ple_row = vec![0.0f32; 16];
    dequantize_ple_q8_row(&q8_ple[..18], &mut ple_row, 16).unwrap();
    assert_approx(ple_row[0], 0.5, 0.01);
}

#[test]
fn nvfp4_ple_rejects_non_2d_shard_without_panic() {
    let ple = "model.language_model.layers.1.ple";
    let dir = write_hf_dir(
        Some(MODELOPT_MIXED_CFG),
        &[
            bf16_0("model.language_model.embed_tokens.weight", &[64, 128]),
            bf16_0(format!("{ple}.key_proj.weight"), &[512, 128]),
            st(
                format!("{ple}.ple_embedding.ngram_embedding.shard_0.weight"),
                "U8",
                &[],
                vec![0u8],
            ),
            st(
                format!("{ple}.ple_embedding.ngram_embedding.shard_0.weight_scale"),
                "F8_E4M3",
                &[1, 1],
                vec![0x40u8],
            ),
        ],
    );
    let err = inspect_hf_dir(dir.path()).unwrap_err();
    assert!(
        matches!(err, xedeek_model_io::HfError::InvalidShape(_)),
        "expected InvalidShape for 0-D U8 PLE shard, got {err:?}"
    );
}

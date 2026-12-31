//! Offline unit tests for `compressed-tensors` mixed-precision (`FP8_E4M3` + `NVFP4`),
//! `modelopt MIXED_PRECISION` (`FP8` + `W4A16_NVFP4`), and model-agnostic `MoNE`
//! (`mone_retained_experts.json` + `experts.novices`) loading and numerical parity.

use std::fs;

use half::bf16;
use serde_json::json;
use xedeek_core::quant::mxfp8::{dequantize_unpack_fp8_e4m3, ref_gemm_fp8_e4m3};
use xedeek_core::quant::nvfp4::dequantize_unpack_nvfp4_g16;
use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};
use xedeek_core::TensorDType;
use xedeek_model_io::mone::MoneLayerMap;
use xedeek_model_io::prequant::{
    detect_prequant_format, load_fp8_per_channel_matrix, load_nvfp4_matrix,
    loader_has_fp8_per_channel, loader_has_nvfp4, loader_has_prequant, PreQuantFormat,
};
use xedeek_model_io::{
    inspect_hf_dir, load_deinterleaved_q_gate, load_fused_gate_up, load_linear,
    load_moe_experts_layer_with_mone, load_mone_novices_f32, load_mone_retained_map,
    probe_linear_dtype, require_packed_experts_with_mone, MoeQuantMode, PackedExpertBank,
    PackedLinear, SafetensorsLoader,
};

fn build_safetensors(tensors: &[(&str, &str, &[usize], &[u8])]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for &(name, dtype, shape, bytes) in tensors {
        let start = payload.len();
        payload.extend_from_slice(bytes);
        header.insert(
            name.to_owned(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, payload.len()],
            }),
        );
    }
    let mut hb = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    while !hb.len().is_multiple_of(8) {
        hb.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + hb.len() + payload.len());
    out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    out.extend_from_slice(&hb);
    out.extend_from_slice(&payload);
    out
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect()
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|&v| v.to_le_bytes()).collect()
}

fn synth_fp8_raw(len: usize, seed: usize) -> Vec<u8> {
    (0..len)
        .map(|i| {
            let mag = (16 + ((i.wrapping_mul(11) + seed) % 72)) as u8;
            let sign = (((i.wrapping_mul(7) + seed) & 1) as u8) << 7;
            sign | mag
        })
        .collect()
}

fn synth_nvfp4_raw(n: usize, k: usize, seed: usize) -> (Vec<u8>, Vec<u8>) {
    let qw: Vec<u8> = (0..(n * (k / 2)))
        .map(|i| {
            let lo = ((i.wrapping_mul(5) + seed) & 0x0F) as u8;
            let hi = ((i.wrapping_mul(13) + seed + 3) & 0x0F) as u8;
            (hi << 4) | lo
        })
        .collect();
    let sc: Vec<u8> = (0..(n * (k / 16)))
        .map(|i| (0x28 + ((i.wrapping_mul(3) + seed) % 24)) as u8)
        .collect();
    (qw, sc)
}

#[test]
fn detect_prequant_accepts_compressed_tensors_mixed_and_modelopt_mixed_precision() {
    let ct_mixed = json!({
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "mixed-precision",
            "ignore": ["lm_head", "re:.*mlp\\.gate$"],
            "config_groups": {
                "group_0": {
                    "format": "float-quantized",
                    "weights": {
                        "num_bits": 8,
                        "type": "float",
                        "strategy": "channel",
                        "symmetric": true
                    }
                },
                "group_1": {
                    "format": "nvfp4-pack-quantized",
                    "weights": {
                        "num_bits": 4,
                        "group_size": 16,
                        "type": "float",
                        "strategy": "tensor_group",
                        "symmetric": true
                    }
                }
            }
        }
    });
    assert_eq!(
        detect_prequant_format(&ct_mixed).unwrap(),
        PreQuantFormat::None
    );

    let modelopt_mixed = json!({
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "config_groups": {
                "group_0": { "format": "float-quantized" },
                "group_1": { "format": "nvfp4-pack-quantized" }
            },
            "quantized_layers": {
                "model.backbone.layers.0.mixer.in_proj": { "quant_algo": "FP8" },
                "model.backbone.layers.1.mixer.experts.0.up_proj": {
                    "quant_algo": "W4A16_NVFP4",
                    "group_size": 16
                }
            }
        }
    });
    assert_eq!(
        detect_prequant_format(&modelopt_mixed).unwrap(),
        PreQuantFormat::None
    );

    let ct_unsupported = json!({
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "mixed-precision",
            "config_groups": {
                "group_0": {
                    "format": "int-quantized",
                    "weights": { "num_bits": 8, "type": "int", "symmetric": true }
                }
            }
        }
    });
    assert!(detect_prequant_format(&ct_unsupported).is_err());
}

#[test]
fn compressed_tensors_nvfp4_reciprocal_scale_matches_modelopt_multiplicative() {
    let dir = tempfile::tempdir().unwrap();
    let (n, k) = (32usize, 64usize);
    let (qw_bytes, sc_bytes) = synth_nvfp4_raw(n, k, 17);
    let weight_global_scale = 4096.0f32;
    let weight_scale_2 = 1.0f32 / weight_global_scale;
    let wgs_b = f32_bytes(&[weight_global_scale]);
    let ws2_b = f32_bytes(&[weight_scale_2]);

    let st_bytes = build_safetensors(&[
        ("ct.weight_packed", "U8", &[n, k / 2], &qw_bytes),
        ("ct.weight_scale", "F8_E4M3", &[n, k / 16], &sc_bytes),
        ("ct.weight_global_scale", "F32", &[1], &wgs_b),
        ("mo.weight", "U8", &[n, k / 2], &qw_bytes),
        ("mo.weight_scale", "F8_E4M3", &[n, k / 16], &sc_bytes),
        ("mo.weight_scale_2", "F32", &[], &ws2_b),
    ]);
    fs::write(dir.path().join("model.safetensors"), &st_bytes).unwrap();
    let loader = SafetensorsLoader::open(dir.path()).unwrap();

    assert!(loader_has_nvfp4(&loader, "ct"));
    assert!(!loader_has_prequant(&loader, "ct"));
    assert!(loader_has_nvfp4(&loader, "mo"));
    assert_eq!(
        probe_linear_dtype(&loader, "ct", TensorDType::F16),
        TensorDType::Nvfp4G16
    );

    let ct = load_nvfp4_matrix(&loader, "ct").unwrap();
    let mo = load_nvfp4_matrix(&loader, "mo").unwrap();
    assert_eq!(ct.qw, mo.qw);
    assert_eq!(ct.sc, mo.sc);
    assert!((ct.global_scale - mo.global_scale).abs() <= 1e-10);

    let deq_ct = dequantize_unpack_nvfp4_g16(&ct.qw, &ct.sc, ct.global_scale, n, k).unwrap();
    let deq_mo = dequantize_unpack_nvfp4_g16(&mo.qw, &mo.sc, mo.global_scale, n, k).unwrap();
    assert_eq!(deq_ct, deq_mo);
}

#[test]
fn fp8_e4m3_per_channel_and_per_tensor_load_qgate_gate_up_and_gemm_parity() {
    let dir = tempfile::tempdir().unwrap();
    let (n, k) = (64usize, 64usize);
    let raw_ch = synth_fp8_raw(n * k, 3);
    let raw_ten = synth_fp8_raw(n * k, 11);
    let raw_up = synth_fp8_raw(n * k, 23);
    let ch_scales: Vec<f32> = (0..n)
        .map(|r| 0.002 * (1.0 + (r % 7) as f32 * 0.25))
        .collect();
    let ch_scales_bf16 = bf16_bytes(&ch_scales);
    let up_scales_bf16 = bf16_bytes(&vec![0.005f32; n]);
    let scalar_scale = 0.001125f32;
    let scalar_scale_b = f32_bytes(&[scalar_scale]);

    let st_bytes = build_safetensors(&[
        ("ch.weight", "F8_E4M3", &[n, k], &raw_ch),
        ("ch.weight_scale", "BF16", &[n, 1], &ch_scales_bf16),
        ("up.weight", "F8_E4M3", &[n, k], &raw_up),
        ("up.weight_scale", "BF16", &[n, 1], &up_scales_bf16),
        ("ten.weight", "F8_E4M3", &[n, k], &raw_ten),
        ("ten.weight_scale", "F32", &[], &scalar_scale_b),
    ]);
    fs::write(dir.path().join("model.safetensors"), &st_bytes).unwrap();
    let loader = SafetensorsLoader::open(dir.path()).unwrap();

    assert!(loader_has_fp8_per_channel(&loader, "ch"));
    assert!(loader_has_fp8_per_channel(&loader, "ten"));
    assert_eq!(
        probe_linear_dtype(&loader, "ch", TensorDType::F16),
        TensorDType::Fp8E4M3
    );
    assert_eq!(
        probe_linear_dtype(&loader, "ten", TensorDType::F16),
        TensorDType::Fp8E4M3
    );

    let pk_ch = load_linear(&loader, "ch", TensorDType::F16, (128, 128)).unwrap();
    let PackedLinear::Fp8E4M3 { qw, sc, .. } = pk_ch else {
        panic!("expected PackedLinear::Fp8E4M3");
    };
    let w_deq = dequantize_unpack_fp8_e4m3(&qw, &sc, n, k).unwrap();
    let x_f16: Vec<u16> = (0..(2 * k))
        .map(|i| f32_to_f16_bits(((i % 13) as f32 - 6.0) * 0.1))
        .collect();
    let y = ref_gemm_fp8_e4m3(&x_f16, &qw, &sc, 2, n, k).unwrap();
    let max_err = (0..(2 * n))
        .map(|idx| {
            let (row, col) = (idx / n, idx % n);
            let ref_v: f64 = (0..k)
                .map(|j| {
                    f64::from(f16_bits_to_f32(x_f16[row * k + j])) * f64::from(w_deq[col * k + j])
                })
                .sum();
            (f64::from(y[idx]) - ref_v).abs()
        })
        .fold(0.0f64, f64::max);
    assert!(max_err <= 1e-4, "per-channel FP8 max_err={max_err}");

    let pk_ten = load_fp8_per_channel_matrix(&loader, "ten").unwrap();
    assert_eq!(pk_ten.sc.len(), n);
    assert!(pk_ten.sc.iter().all(|&s| (s - scalar_scale).abs() <= 1e-9));

    // Deinterleaved Q+Gate (`num_heads=2, head_dim=16 -> 2*16*2 = 64` rows) stays native Fp8E4M3.
    let (q_part, g_part) =
        load_deinterleaved_q_gate(&loader, "ch", 2, 16, TensorDType::F16, (128, 128)).unwrap();
    assert_eq!(q_part.dtype(), TensorDType::Fp8E4M3);
    assert_eq!(g_part.dtype(), TensorDType::Fp8E4M3);
    assert_eq!((q_part.rows(), g_part.rows()), (32, 32));

    // Fused gate_up concatenates two native Fp8E4M3 matrices into `[2*n, k]`.
    let gu = load_fused_gate_up(&loader, "ch", "up", TensorDType::F16, (128, 128)).unwrap();
    assert_eq!(gu.dtype(), TensorDType::Fp8E4M3);
    assert_eq!((gu.rows(), gu.cols()), (2 * n, k));
}

fn build_mone_fixture_safetensors(
    lp: &str,
    h: usize,
    inter: usize,
    novices_vals: &[f32],
) -> Vec<u8> {
    let mut owned: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let f16_dummy = vec![0u8; 64 * h * 2];
    owned.push((
        "model.language_model.embed_tokens.weight".into(),
        "F16",
        vec![64, h],
        f16_dummy.clone(),
    ));
    owned.push(("lm_head.weight".into(), "F16", vec![64, h], f16_dummy));
    let wgs = f32_bytes(&[2048.0]);
    for (layer, eidx, seed) in [(0usize, 0usize, 1usize), (0, 1, 2), (1, 0, 1), (1, 2, 2)] {
        let (gu_w, gu_s) = synth_nvfp4_raw(inter, h, seed);
        let (dn_w, dn_s) = synth_nvfp4_raw(h, inter, seed + 2);
        for (proj, rows, cols, qw, sc) in [
            ("gate_proj", inter, h, gu_w.clone(), gu_s.clone()),
            ("up_proj", inter, h, gu_w, gu_s),
            ("down_proj", h, inter, dn_w, dn_s),
        ] {
            let pfx = format!("{lp}{layer}.mlp.experts.{eidx}.{proj}");
            owned.push((
                format!("{pfx}.weight_packed"),
                "U8",
                vec![rows, cols / 2],
                qw,
            ));
            owned.push((
                format!("{pfx}.weight_scale"),
                "F8_E4M3",
                vec![rows, cols / 16],
                sc,
            ));
            owned.push((
                format!("{pfx}.weight_global_scale"),
                "F32",
                vec![1],
                wgs.clone(),
            ));
        }
    }
    owned.push((
        format!("{lp}0.mlp.experts.novices"),
        "BF16",
        vec![2, h],
        bf16_bytes(novices_vals),
    ));
    let refs: Vec<(&str, &str, &[usize], &[u8])> = owned
        .iter()
        .map(|(k, dt, sh, b)| (k.as_str(), *dt, sh.as_slice(), b.as_slice()))
        .collect();
    build_safetensors(&refs)
}

fn mone_fixture_config_json(h: usize, inter: usize) -> serde_json::Value {
    json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "mixed-precision",
            "config_groups": {
                "group_0": {
                    "format": "float-quantized",
                    "weights": { "num_bits": 8, "type": "float", "strategy": "channel", "symmetric": true }
                },
                "group_1": {
                    "format": "nvfp4-pack-quantized",
                    "weights": { "num_bits": 4, "group_size": 16, "type": "float", "strategy": "tensor_group", "symmetric": true }
                }
            }
        },
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": h, "num_hidden_layers": 2, "num_attention_heads": 2,
            "num_key_value_heads": 2, "head_dim": 64, "intermediate_size": inter,
            "moe_intermediate_size": inter, "shared_expert_intermediate_size": inter,
            "num_experts": 4, "num_experts_per_tok": 2, "vocab_size": 64,
            "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "full_attention_interval": 2,
            "linear_num_key_heads": 2, "linear_key_head_dim": 32,
            "linear_num_value_heads": 4, "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4, "hc_count": 4, "hc_lowrank": 64
        }
    })
}

#[test]
fn mone_compact_and_original_indexed_experts_novices_and_manifest_fingerprint() {
    let dir = tempfile::tempdir().unwrap();
    let (h, inter) = (128usize, 128usize);
    let lp = "model.language_model.layers.";
    let novices_vals: Vec<f32> = (0..(2 * h)).map(|i| (i as f32) * 0.01 - 0.5).collect();
    fs::write(
        dir.path().join("model.safetensors"),
        build_mone_fixture_safetensors(lp, h, inter, &novices_vals),
    )
    .unwrap();
    fs::write(
        dir.path().join("config.json"),
        serde_json::to_vec(&mone_fixture_config_json(h, inter)).unwrap(),
    )
    .unwrap();
    let mone_v1 = json!({
        "model.language_model.layers.0.mlp.experts": [1, 3],
        "model.language_model.layers.1.mlp.experts": [0, 2]
    });
    fs::write(
        dir.path().join("mone_retained_experts.json"),
        serde_json::to_vec(&mone_v1).unwrap(),
    )
    .unwrap();

    let man1 = inspect_hf_dir(dir.path()).unwrap();
    let mone = man1.mone_retained.as_ref().expect("mone_retained parsed");
    assert_eq!(mone.layer(0).unwrap().retained_ids(), &[1, 3]);
    assert_eq!(mone.layer(0).unwrap().pruned_ids(), &[0, 2]);
    assert_eq!(mone.layer(1).unwrap().retained_ids(), &[0, 2]);

    let loader = SafetensorsLoader::open(dir.path()).unwrap();
    require_packed_experts_with_mone(&loader, lp, 0, 2, 4, Some(mone)).unwrap();

    let (gu0, dn0) = load_moe_experts_layer_with_mone(
        &loader,
        lp,
        0,
        4,
        inter,
        h,
        MoeQuantMode::W4a16G128,
        (128, 128),
        mone.layer(0),
    )
    .unwrap();
    assert!(matches!(
        gu0,
        PackedExpertBank::Nvfp4 { num_experts: 2, .. }
    ));
    assert!(matches!(
        dn0,
        PackedExpertBank::Nvfp4 { num_experts: 2, .. }
    ));
    let nov0 = load_mone_novices_f32(&loader, lp, 0, 2, h)
        .unwrap()
        .expect("layer 0 novices present");
    assert_eq!(nov0.len(), 2 * h);
    assert!((nov0[0] - bf16::from_f32(novices_vals[0]).to_f32()).abs() <= 1e-6);

    let (gu1, dn1) = load_moe_experts_layer_with_mone(
        &loader,
        lp,
        1,
        4,
        inter,
        h,
        MoeQuantMode::W4a16G128,
        (128, 128),
        mone.layer(1),
    )
    .unwrap();
    assert_eq!((gu1.num_experts(), dn1.num_experts()), (2, 2));
    assert!(load_mone_novices_f32(&loader, lp, 1, 2, h)
        .unwrap()
        .is_none());

    let mone_v2 = json!({
        "model.language_model.layers.0.mlp.experts": [0, 3],
        "model.language_model.layers.1.mlp.experts": [0, 2]
    });
    fs::write(
        dir.path().join("mone_retained_experts.json"),
        serde_json::to_vec(&mone_v2).unwrap(),
    )
    .unwrap();
    let man2 = inspect_hf_dir(dir.path()).unwrap();
    assert_ne!(man1.fingerprint, man2.fingerprint);

    let reloaded = load_mone_retained_map(dir.path(), lp, 2, 4)
        .unwrap()
        .unwrap();
    assert_eq!(
        reloaded.layer(0).unwrap(),
        &MoneLayerMap::from_retained(4, vec![0, 3]).unwrap()
    );
}

fn build_original_indexed_nvfp4_safetensors(
    lp: &str,
    h: usize,
    inter: usize,
    eids: &[usize],
) -> Vec<u8> {
    let wgs = f32_bytes(&[2048.0]);
    let mut owned: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    for (pos, &eidx) in eids.iter().enumerate() {
        let (gu_w, gu_s) = synth_nvfp4_raw(inter, h, pos + 1);
        let (dn_w, dn_s) = synth_nvfp4_raw(h, inter, pos + 11);
        for (proj, rows, cols, qw, sc) in [
            ("gate_proj", inter, h, gu_w.clone(), gu_s.clone()),
            ("up_proj", inter, h, gu_w, gu_s),
            ("down_proj", h, inter, dn_w, dn_s),
        ] {
            let pfx = format!("{lp}0.mlp.experts.{eidx}.{proj}");
            owned.push((
                format!("{pfx}.weight_packed"),
                "U8",
                vec![rows, cols / 2],
                qw,
            ));
            owned.push((
                format!("{pfx}.weight_scale"),
                "F8_E4M3",
                vec![rows, cols / 16],
                sc,
            ));
            owned.push((
                format!("{pfx}.weight_global_scale"),
                "F32",
                vec![1],
                wgs.clone(),
            ));
        }
    }
    let refs: Vec<(&str, &str, &[usize], &[u8])> = owned
        .iter()
        .map(|(k, dt, sh, b)| (k.as_str(), *dt, sh.as_slice(), b.as_slice()))
        .collect();
    build_safetensors(&refs)
}

#[test]
fn mone_original_indexed_does_not_misclassify_when_r_minus_1_retained_and_r_pruned() {
    // Regression: total=8, retained=[0, 1, 2, 4, 7] (R=5). Original expert 4 (R-1) exists and
    // expert 5 (R) is pruned, yet expert 3 is pruned and expert 7 exists -> must NOT pick 0..5.
    let dir = tempfile::tempdir().unwrap();
    let (h, inter) = (64usize, 64usize);
    let lp = "model.layers.";
    fs::write(
        dir.path().join("model.safetensors"),
        build_original_indexed_nvfp4_safetensors(lp, h, inter, &[0, 1, 2, 4, 7]),
    )
    .unwrap();
    let loader = SafetensorsLoader::open(dir.path()).unwrap();
    let map = xedeek_model_io::mone::parse_mone_retained_experts_json(
        r#"{"model.layers.0.mlp.experts": [0, 1, 2, 4, 7]}"#,
        lp,
        1,
        8,
    )
    .unwrap();
    require_packed_experts_with_mone(&loader, lp, 0, 1, 8, Some(&map)).unwrap();
    let (gu, dn) = load_moe_experts_layer_with_mone(
        &loader,
        lp,
        0,
        8,
        inter,
        h,
        MoeQuantMode::W4a16G128,
        (128, 128),
        map.layer(0),
    )
    .unwrap();
    assert_eq!((gu.num_experts(), dn.num_experts()), (5, 5));
}

type OwnedTensor = (String, &'static str, Vec<usize>, Vec<u8>);

fn push_nvfp4_modelopt(
    owned: &mut Vec<OwnedTensor>,
    pfx: &str,
    rows: usize,
    cols: usize,
    seed: usize,
    s2: f32,
) {
    let (qw, sc) = synth_nvfp4_raw(rows, cols, seed);
    owned.push((format!("{pfx}.weight"), "U8", vec![rows, cols / 2], qw));
    owned.push((
        format!("{pfx}.weight_scale"),
        "F8_E4M3",
        vec![rows, cols / 16],
        sc,
    ));
    owned.push((
        format!("{pfx}.weight_scale_2"),
        "F32",
        vec![],
        s2.to_le_bytes().to_vec(),
    ));
}

fn nemotron_h_modelopt_config_json(
    h: usize,
    moe_i: usize,
    sh_i: usize,
    vocab: usize,
) -> serde_json::Value {
    serde_json::json!({
        "architectures": ["NemotronHForCausalLM"],
        "model_type": "nemotron_h",
        "hidden_size": h,
        "intermediate_size": moe_i,
        "num_hidden_layers": 3,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 128,
        "vocab_size": vocab,
        "layers_block_type": ["mamba", "moe", "attention"],
        "mamba_num_heads": 16,
        "mamba_head_dim": 16,
        "ssm_state_size": 128,
        "n_groups": 1,
        "conv_kernel": 4,
        "use_conv_bias": true,
        "mlp_hidden_act": "relu2",
        "n_routed_experts": 2,
        "num_experts_per_tok": 1,
        "moe_intermediate_size": moe_i,
        "moe_shared_expert_intermediate_size": sh_i,
        "n_shared_experts": 1,
        "routed_scaling_factor": 2.5,
        "norm_topk_prob": true,
        "tie_word_embeddings": false,
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "backbone.layers.0.mixer.in_proj": {"quant_algo": "FP8"},
                "backbone.layers.0.mixer.out_proj": {"quant_algo": "FP8"},
                "backbone.layers.1.mixer.experts.0.up_proj": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
                "backbone.layers.1.mixer.experts.0.down_proj": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
                "backbone.layers.1.mixer.shared_experts.up_proj": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
                "backbone.layers.1.mixer.shared_experts.down_proj": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
                "lm_head": {"quant_algo": "W4A16_NVFP4", "group_size": 16}
            }
        }
    })
}

fn push_nemotron_h_mamba_layer0(
    owned: &mut Vec<OwnedTensor>,
    h: usize,
    d_inner: usize,
    in_dim: usize,
    conv_dim: usize,
) {
    let bf16_ones = |n: usize| [0x80u8, 0x3Fu8].repeat(n);
    let in_w: Vec<u8> = (0..(in_dim * h))
        .map(|k| if k % 2 == 0 { 0x38 } else { 0x40 })
        .collect();
    let out_w: Vec<u8> = (0..(h * d_inner))
        .map(|k| if k % 2 == 0 { 0x38 } else { 0xB8 })
        .collect();
    for (name, rows, cols, w, ws) in [
        ("in_proj", in_dim, h, in_w, 0.125f32),
        ("out_proj", h, d_inner, out_w, 0.25f32),
    ] {
        let p = format!("backbone.layers.0.mixer.{name}");
        owned.push((format!("{p}.weight"), "F8_E4M3", vec![rows, cols], w));
        owned.push((
            format!("{p}.weight_scale"),
            "F32",
            vec![],
            ws.to_le_bytes().to_vec(),
        ));
        owned.push((
            format!("{p}.input_scale"),
            "F32",
            vec![1],
            0.1f32.to_le_bytes().to_vec(),
        ));
    }
    owned.push((
        "backbone.layers.0.mixer.conv1d.weight".into(),
        "BF16",
        vec![conv_dim, 1, 4],
        bf16_ones(conv_dim * 4),
    ));
    owned.push((
        "backbone.layers.0.mixer.conv1d.bias".into(),
        "BF16",
        vec![conv_dim],
        bf16_ones(conv_dim),
    ));
    owned.push((
        "backbone.layers.0.mixer.dt_bias".into(),
        "BF16",
        vec![16],
        bf16_ones(16),
    ));
    owned.push((
        "backbone.layers.0.mixer.A_log".into(),
        "F32",
        vec![16],
        vec![0u8; 64],
    ));
    owned.push((
        "backbone.layers.0.mixer.D".into(),
        "BF16",
        vec![16],
        bf16_ones(16),
    ));
    owned.push((
        "backbone.layers.0.mixer.norm.weight".into(),
        "BF16",
        vec![d_inner],
        bf16_ones(d_inner),
    ));
}

fn push_nemotron_h_moe_layer1(owned: &mut Vec<OwnedTensor>, h: usize, moe_i: usize, sh_i: usize) {
    owned.push((
        "backbone.layers.1.mixer.gate.weight".into(),
        "F32",
        vec![2, h],
        vec![0u8; 2 * h * 4],
    ));
    owned.push((
        "backbone.layers.1.mixer.gate.e_score_correction_bias".into(),
        "F32",
        vec![2],
        vec![0u8; 8],
    ));
    for e in 0..2 {
        push_nvfp4_modelopt(
            owned,
            &format!("backbone.layers.1.mixer.experts.{e}.up_proj"),
            moe_i,
            h,
            10 + e,
            0.001 + e as f32 * 0.0005,
        );
        push_nvfp4_modelopt(
            owned,
            &format!("backbone.layers.1.mixer.experts.{e}.down_proj"),
            h,
            moe_i,
            20 + e,
            0.002 + e as f32 * 0.0005,
        );
    }
    push_nvfp4_modelopt(
        owned,
        "backbone.layers.1.mixer.shared_experts.up_proj",
        sh_i,
        h,
        30,
        0.003,
    );
    push_nvfp4_modelopt(
        owned,
        "backbone.layers.1.mixer.shared_experts.down_proj",
        h,
        sh_i,
        31,
        0.004,
    );
}

fn write_nemotron_h_modelopt_mixed_fixture(dir: &std::path::Path) {
    let (h, d_inner, in_dim, conv_dim, moe_i, sh_i, vocab) = (
        256usize, 256usize, 784usize, 512usize, 192usize, 256usize, 64usize,
    );
    fs::write(
        dir.join("config.json"),
        nemotron_h_modelopt_config_json(h, moe_i, sh_i, vocab).to_string(),
    )
    .unwrap();

    let mut owned: Vec<OwnedTensor> = Vec::new();
    let bf16_ones = |n: usize| [0x80u8, 0x3Fu8].repeat(n);
    owned.push((
        "backbone.embeddings.weight".into(),
        "BF16",
        vec![vocab, h],
        bf16_ones(vocab * h),
    ));
    owned.push((
        "backbone.norm_f.weight".into(),
        "BF16",
        vec![h],
        bf16_ones(h),
    ));
    push_nvfp4_modelopt(&mut owned, "lm_head", vocab, h, 3, 0.0025);
    for l in 0..3 {
        owned.push((
            format!("backbone.layers.{l}.norm.weight"),
            "BF16",
            vec![h],
            bf16_ones(h),
        ));
    }
    push_nemotron_h_mamba_layer0(&mut owned, h, d_inner, in_dim, conv_dim);
    push_nemotron_h_moe_layer1(&mut owned, h, moe_i, sh_i);
    for (proj, rows, cols) in [
        ("q_proj", 256, h),
        ("k_proj", 128, h),
        ("v_proj", 128, h),
        ("o_proj", h, 256),
    ] {
        owned.push((
            format!("backbone.layers.2.mixer.{proj}.weight"),
            "BF16",
            vec![rows, cols],
            bf16_ones(rows * cols),
        ));
    }
    for (k, v) in [
        ("backbone.layers.2.mixer.k_proj.k_scale", 1.0f32),
        ("backbone.layers.2.mixer.v_proj.v_scale", 1.0f32),
    ] {
        owned.push((k.into(), "F32", vec![1], v.to_le_bytes().to_vec()));
    }
    owned.push((
        "mtp.layers.0.norm.weight".into(),
        "BF16",
        vec![h],
        bf16_ones(h),
    ));

    let refs: Vec<(&str, &str, &[usize], &[u8])> = owned
        .iter()
        .map(|(k, dt, sh, b)| (k.as_str(), *dt, sh.as_slice(), b.as_slice()))
        .collect();
    fs::write(dir.join("model.safetensors"), build_safetensors(&refs)).unwrap();
}

#[test]
fn nemotron_h_modelopt_mixed_precision_fp8_mamba_and_nvfp4_relu2_k192_loads_losslessly() {
    let dir = tempfile::tempdir().unwrap();
    write_nemotron_h_modelopt_mixed_fixture(dir.path());

    let man = inspect_hf_dir(dir.path()).expect("inspect nemotron_h modelopt MIXED_PRECISION");
    assert_eq!(man.family, xedeek_core::ModelFamily::NemotronH);
    assert_eq!(man.layer_prefix, "backbone.layers.");
    assert_eq!(man.lm_head_dtype, TensorDType::Nvfp4G16);
    assert_eq!(
        (man.gu_dtype, man.dn_dtype),
        (TensorDType::Nvfp4G16, TensorDType::Nvfp4G16)
    );
    assert!((man.config.moe.routed_scaling_factor - 2.5).abs() < 1e-6);

    let loader = SafetensorsLoader::open(dir.path()).unwrap();
    assert_eq!(
        probe_linear_dtype(&loader, "backbone.layers.0.mixer.in_proj", TensorDType::F16),
        TensorDType::Fp8E4M3
    );
    assert_eq!(
        probe_linear_dtype(
            &loader,
            "backbone.layers.0.mixer.out_proj",
            TensorDType::F16
        ),
        TensorDType::Fp8E4M3
    );
    assert_eq!(
        probe_linear_dtype(&loader, "backbone.layers.2.mixer.q_proj", TensorDType::F16),
        TensorDType::F16
    );
    let in_p = load_linear(
        &loader,
        "backbone.layers.0.mixer.in_proj",
        TensorDType::F16,
        (128, 128),
    )
    .unwrap();
    assert_eq!(in_p.dtype(), TensorDType::Fp8E4M3);
    assert_eq!((in_p.rows(), in_p.cols()), (784, 256));
    let sc: &[f32] = bytemuck::cast_slice(in_p.scale_bytes());
    assert_eq!(sc.len(), 784);
    assert!((sc[0] - 0.125).abs() < 1e-6 && (sc[783] - 0.125).abs() < 1e-6);

    let src = xedeek_model_io::CheckpointSource::open(dir.path()).unwrap();
    let (up_b, dn_b) = src
        .load_relu2_moe_experts_layer(
            &man.layer_prefix,
            1,
            2,
            192,
            256,
            MoeQuantMode::W4a16G128,
            (128, 128),
        )
        .unwrap();
    assert_eq!(
        (up_b.dtype(), dn_b.dtype()),
        (TensorDType::Nvfp4G16, TensorDType::Nvfp4G16)
    );
    assert_eq!(up_b.global_scales().len(), 2);
    assert_eq!(dn_b.global_scales().len(), 2);
    assert!((up_b.global_scales()[0] - 0.001).abs() < 1e-6);
    assert!((dn_b.global_scales()[1] - 0.0025).abs() < 1e-6);

    let lm = load_linear(&loader, "lm_head", TensorDType::F16, (128, 128)).unwrap();
    assert_eq!(lm.dtype(), TensorDType::Nvfp4G16);
    assert!((lm.global_scale() - 0.0025).abs() < 1e-6);
}

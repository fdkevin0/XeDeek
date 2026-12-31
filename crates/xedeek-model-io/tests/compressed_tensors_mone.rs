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

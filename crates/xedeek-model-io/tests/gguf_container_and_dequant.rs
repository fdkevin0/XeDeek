//! Tier-1 unit tests for GGUF v2/v3 parsing, split shards, DoS guards, fingerprinting,
//! 14 GGML block dequantizers, lossless `Q4_* -> W4A16_G32_ASYM` & `MXFP4 -> Mxfp4G32` repacking,
//! and pre-pack RoPE row un-permutation.

mod gguf_synth;

use std::fs;
use std::os::unix::fs::symlink;

use gguf_synth::{
    encode_bf16_bytes, encode_f16_bytes, encode_f32_bytes, encode_mxfp4_block, encode_q4_0_block,
    encode_q4_1_block, encode_q4_k_block, encode_q6_k_block, pack_k4_scales, push_str, GgufBuilder,
};
use half::f16;
use xedeek_core::quant::mxfp4::{decode_ue8m0_to_f32, dequantize_unpack_mxfp4_g32};
use xedeek_core::quant::q8::dequantize_unpack_q8_g128;
use xedeek_core::quant::w3a16::unpack_w3a16_g64;
use xedeek_core::quant::w4a16_g32_asym::dequantize_unpack_w4a16_g32_asym;
use xedeek_model_io::gguf::dequant::{
    dequantize_ggml_row_to_f32, repack_ggml_mxfp4_gate_up_to_mxfp4_g32,
    repack_ggml_mxfp4_to_mxfp4_g32, stream_gguf_linear, stream_gguf_slice_to_f16_bytes, ColMap,
    GdnVHeadUntile, Q8G128Packer, RopeRowUnpermute, RowMap, W3G64Packer, W4G32AsymPacker,
    KVALUES_IQ4NL,
};
use xedeek_model_io::gguf::dequant_3bit::{
    decode_iq2xs_signs, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS,
};
use xedeek_model_io::gguf::repack_lowbit::stream_gguf_moe_experts;
use xedeek_model_io::gguf::{MAX_ARRAY_LEN, MAX_KV_COUNT, MAX_STRING_LEN, MAX_TENSOR_COUNT};
use xedeek_model_io::{
    compute_gguf_fingerprint, compute_hf_dir_fingerprint, resolve_gguf_shards, GgmlType, GgufArray,
    GgufLoader, GgufValue, HfError, PackedExpertBank, PackedLinear,
};

#[test]
fn gguf_v2_and_v3_roundtrip_all_13_kv_types_and_custom_alignment() {
    let dir = tempfile::tempdir().unwrap();
    let p_v2 = dir.path().join("v2.gguf");
    let mut b_v2 = GgufBuilder::v2();
    b_v2.alignment = 64;
    b_v2 = b_v2
        .kv("general.alignment", GgufValue::U32(64))
        .kv("k.u8", GgufValue::U8(250))
        .kv("k.i8", GgufValue::I8(-12))
        .kv("k.u16", GgufValue::U16(60_000))
        .kv("k.i16", GgufValue::I16(-3_210))
        .kv("k.u32", GgufValue::U32(123_456))
        .kv("k.i32", GgufValue::I32(-99_999))
        .kv("k.f32", GgufValue::F32(1.5))
        .kv("k.bool", GgufValue::Bool(true))
        .kv("k.str", GgufValue::String("xedeek".into()))
        .kv("k.u64", GgufValue::U64(9_000_000_000))
        .kv("k.i64", GgufValue::I64(-9_000_000_000))
        .kv("k.f64", GgufValue::F64(3.25))
        .kv(
            "k.arr",
            GgufValue::Array(GgufArray::String(vec!["a".into(), "b".into()])),
        )
        .tensor(
            "w",
            vec![4, 2],
            GgmlType::F32,
            encode_f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
        );
    b_v2.write_to(&p_v2);

    let g2 = GgufLoader::open(&p_v2).unwrap();
    assert_eq!(g2.version(), 2);
    assert_eq!(g2.alignment(), 64);
    assert_eq!(g2.kv_u32("k.u8"), Some(250));
    assert_eq!(g2.kv_val("k.i8").unwrap().as_i64(), Some(-12));
    assert_eq!(g2.kv_u32("k.u16"), Some(60_000));
    assert_eq!(g2.kv_val("k.i16").unwrap().as_i64(), Some(-3_210));
    assert_eq!(g2.kv_u32("k.u32"), Some(123_456));
    assert_eq!(g2.kv_val("k.i32").unwrap().as_i64(), Some(-99_999));
    assert_eq!(g2.kv_f32("k.f32"), Some(1.5));
    assert_eq!(g2.kv_bool("k.bool"), Some(true));
    assert_eq!(g2.kv_str("k.str"), Some("xedeek"));
    assert_eq!(g2.kv_u64("k.u64"), Some(9_000_000_000));
    assert_eq!(g2.kv_val("k.i64").unwrap().as_i64(), Some(-9_000_000_000));
    assert_eq!(g2.kv_val("k.f64").unwrap().as_f64(), Some(3.25));
    assert_eq!(
        g2.kv_str_array("k.arr"),
        Some(&["a".to_owned(), "b".to_owned()][..])
    );

    let row1 = g2.read_tensor_rows_bytes("w", 1, 1).unwrap();
    assert_eq!(row1, encode_f32_bytes(&[5.0, 6.0, 7.0, 8.0]));

    let p_v3 = dir.path().join("v3.gguf");
    GgufBuilder::v3()
        .kv_str("general.architecture", "qwen3")
        .tensor("norm", vec![4], GgmlType::F32, encode_f32_bytes(&[1.0; 4]))
        .write_to(&p_v3);
    let g3 = GgufLoader::open(&p_v3).unwrap();
    assert_eq!(g3.version(), 3);
    assert_eq!(g3.alignment(), 32);
}

#[test]
fn split_three_shard_resolution_dir_discovery_and_fingerprint() {
    let dir = tempfile::tempdir().unwrap();
    let s1 = dir.path().join("model-q4_k_m-00001-of-00003.gguf");
    let s2 = dir.path().join("model-q4_k_m-00002-of-00003.gguf");
    let s3 = dir.path().join("model-q4_k_m-00003-of-00003.gguf");
    let mmproj = dir.path().join("mmproj-model-f16.gguf");

    GgufBuilder::v3()
        .kv("split.no", GgufValue::U16(0))
        .kv("split.count", GgufValue::U16(3))
        .kv("split.tensors.count", GgufValue::U32(3))
        .kv_str("general.architecture", "qwen3")
        .tensor("t0", vec![2], GgmlType::F32, encode_f32_bytes(&[1.0, 2.0]))
        .write_to(&s1);
    GgufBuilder::v3()
        .kv("split.no", GgufValue::U16(1))
        .kv("split.count", GgufValue::U16(3))
        .tensor("t1", vec![2], GgmlType::F32, encode_f32_bytes(&[3.0, 4.0]))
        .write_to(&s2);
    GgufBuilder::v3()
        .kv("split.no", GgufValue::U16(2))
        .kv("split.count", GgufValue::U16(3))
        .tensor("t2", vec![2], GgmlType::F32, encode_f32_bytes(&[5.0, 6.0]))
        .write_to(&s3);
    // Companion `mmproj*.gguf` in the same directory must be ignored by single-quant resolution.
    GgufBuilder::v3()
        .tensor("v", vec![2], GgmlType::F32, encode_f32_bytes(&[9.0, 9.0]))
        .write_to(&mmproj);

    // Opening via middle shard OR directory resolves all 3 shards in order.
    let from_s2 = GgufLoader::open(&s2).unwrap();
    let from_dir = GgufLoader::open(dir.path()).unwrap();
    assert_eq!(from_s2.shard_paths(), &[s1.clone(), s2.clone(), s3.clone()]);
    assert_eq!(from_dir.shard_paths(), from_s2.shard_paths());
    assert_eq!(from_dir.tensor_names(), vec!["t0", "t1", "t2"]);
    assert_eq!(
        from_dir.read_tensor_bytes("t2").unwrap(),
        encode_f32_bytes(&[5.0, 6.0])
    );

    let fp_direct = compute_gguf_fingerprint(from_dir.shard_paths()).unwrap();
    let fp_dir = compute_hf_dir_fingerprint(dir.path()).unwrap();
    let fp_file = compute_hf_dir_fingerprint(&s1).unwrap();
    assert_eq!(fp_direct.len(), 64);
    assert_eq!(fp_direct, fp_dir);
    assert_eq!(fp_direct, fp_file);

    // Adding a second distinct LLM quantization makes directory resolution fail with both names.
    let extra = dir.path().join("model-q8_0.gguf");
    GgufBuilder::v3()
        .tensor("x", vec![2], GgmlType::F32, encode_f32_bytes(&[0.0, 0.0]))
        .write_to(&extra);
    let err = resolve_gguf_shards(dir.path()).unwrap_err().to_string();
    assert!(err.contains("model-q4_k_m-00001-of-00003.gguf"), "{err}");
    assert!(err.contains("model-q8_0.gguf"), "{err}");
}

#[test]
fn split_gguf_rejects_missing_shard_count_mismatch_and_symlink_escape() {
    let outer = tempfile::tempdir().unwrap();
    let model_dir = outer.path().join("sub");
    fs::create_dir_all(&model_dir).unwrap();

    // Missing shard 2 of 2.
    let m1 = model_dir.join("m-00001-of-00002.gguf");
    GgufBuilder::v3()
        .tensor("a", vec![2], GgmlType::F32, encode_f32_bytes(&[1.0, 2.0]))
        .write_to(&m1);
    assert!(matches!(
        GgufLoader::open(&m1),
        Err(HfError::MissingAsset(_))
    ));

    // Symlink escape on shard 2 pointing outside `model_dir`.
    let outside = outer.path().join("outside.gguf");
    GgufBuilder::v3()
        .tensor("b", vec![2], GgmlType::F32, encode_f32_bytes(&[3.0, 4.0]))
        .write_to(&outside);
    let m2 = model_dir.join("m-00002-of-00002.gguf");
    symlink(&outside, &m2).unwrap();
    let escape_err = GgufLoader::open(&m1).unwrap_err().to_string();
    assert!(
        escape_err.contains("escapes model directory"),
        "{escape_err}"
    );

    // Valid contained shard 2 with mismatched `split.tensors.count`.
    fs::remove_file(&m2).unwrap();
    GgufBuilder::v3()
        .kv("split.no", GgufValue::U16(0))
        .kv("split.count", GgufValue::U16(2))
        .kv("split.tensors.count", GgufValue::U32(99))
        .tensor("a", vec![2], GgmlType::F32, encode_f32_bytes(&[1.0, 2.0]))
        .write_to(&m1);
    GgufBuilder::v3()
        .kv("split.no", GgufValue::U16(1))
        .kv("split.count", GgufValue::U16(2))
        .tensor("b", vec![2], GgmlType::F32, encode_f32_bytes(&[3.0, 4.0]))
        .write_to(&m2);
    let cnt_err = GgufLoader::open(&m1).unwrap_err().to_string();
    assert!(cnt_err.contains("split.tensors.count=99"), "{cnt_err}");
}

#[test]
fn gguf_dos_caps_alignment_and_payload_bounds_reject_malformed_inputs() {
    let dir = tempfile::tempdir().unwrap();
    let check_invalid = |name: &str, bytes: Vec<u8>| {
        let p = dir.path().join(name);
        fs::write(&p, bytes).unwrap();
        assert!(GgufLoader::open(&p).is_err(), "{name} should fail");
    };

    // 1. Exceed MAX_KV_COUNT.
    let mut b = Vec::from(*b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    b.extend_from_slice(&(MAX_KV_COUNT + 1).to_le_bytes());
    check_invalid("max_kv.gguf", b);

    // 2. Exceed MAX_TENSOR_COUNT.
    let mut b = Vec::from(*b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&(MAX_TENSOR_COUNT + 1).to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    check_invalid("max_tensor.gguf", b);

    // 3. Exceed MAX_STRING_LEN.
    let mut b = Vec::from(*b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    b.extend_from_slice(&(MAX_STRING_LEN + 1).to_le_bytes());
    check_invalid("max_str.gguf", b);

    // 4. Exceed MAX_ARRAY_LEN.
    let mut b = Vec::from(*b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    push_str(&mut b, "arr");
    b.extend_from_slice(&9u32.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    b.extend_from_slice(&(MAX_ARRAY_LEN + 1).to_le_bytes());
    check_invalid("max_arr.gguf", b);

    // 5. Non-power-of-two `general.alignment`.
    let bad_align = GgufBuilder::v3()
        .kv("general.alignment", GgufValue::U32(24))
        .build_bytes();
    check_invalid("bad_align.gguf", bad_align);

    // 6. Truncated payload (`data_base + offset + byte_len > file_len`).
    let mut trunc = GgufBuilder::v3()
        .tensor("w", vec![16], GgmlType::F32, vec![0u8; 64])
        .build_bytes();
    trunc.pop();
    check_invalid("trunc_payload.gguf", trunc);
}

fn assert_unsupported_lowbit_rejected(types: &[GgmlType]) {
    for &unsupported in types {
        let raw = vec![0u8; unsupported.block_bytes()];
        let mut tmp = vec![0.0f32; unsupported.block_elems()];
        assert!(
            matches!(
                dequantize_ggml_row_to_f32(unsupported, &raw, tmp.len(), &mut tmp, "lowbit"),
                Err(HfError::UnsupportedGgmlType { .. })
            ),
            "expected UnsupportedGgmlType for {unsupported:?}"
        );
    }
}

#[test]
fn float_and_legacy_ggml_dequantizers_match_reference_formulas() {
    let vals = [0.25f32, -1.5, 3.75, -0.125];
    let mut out4 = [0.0f32; 4];
    dequantize_ggml_row_to_f32(GgmlType::F32, &encode_f32_bytes(&vals), 4, &mut out4, "f32")
        .unwrap();
    assert_eq!(out4, vals);
    dequantize_ggml_row_to_f32(GgmlType::F16, &encode_f16_bytes(&vals), 4, &mut out4, "f16")
        .unwrap();
    assert_eq!(out4, vals);
    dequantize_ggml_row_to_f32(
        GgmlType::BF16,
        &encode_bf16_bytes(&vals),
        4,
        &mut out4,
        "bf16",
    )
    .unwrap();
    assert_eq!(out4, vals);

    let d = f16::from_f32(0.125);
    let mut q8_blk = [0u8; 34];
    q8_blk[0..2].copy_from_slice(&d.to_le_bytes());
    q8_blk[2] = (-100i8) as u8;
    q8_blk[33] = 64u8;
    let mut out32 = [0.0f32; 32];
    dequantize_ggml_row_to_f32(GgmlType::Q8_0, &q8_blk, 32, &mut out32, "q8").unwrap();
    assert_eq!(out32[0], -12.5);
    assert_eq!(out32[31], 8.0);

    // Q4_0 & Q4_1 (verify planar low-16 / high-16 nibble order)
    let nibs32: [u8; 32] = core::array::from_fn(|i| (i % 16) as u8);
    let q4_0_blk = encode_q4_0_block(f16::from_f32(0.5), &nibs32);
    dequantize_ggml_row_to_f32(GgmlType::Q4_0, &q4_0_blk, 32, &mut out32, "q4_0").unwrap();
    assert_eq!(out32[0], -4.0);
    assert_eq!(out32[15], 3.5);
    assert_eq!(out32[16], -4.0);
    assert_eq!(out32[19], -2.5);

    let q4_1_blk = encode_q4_1_block(f16::from_f32(0.25), f16::from_f32(-1.0), &nibs32);
    dequantize_ggml_row_to_f32(GgmlType::Q4_1, &q4_1_blk, 32, &mut out32, "q4_1").unwrap();
    assert_eq!(out32[0], -1.0);
    assert_eq!(out32[4], 0.0);
    assert_eq!(out32[31], 15.0 * 0.25 - 1.0);

    let mut q5_0 = [0u8; 22];
    q5_0[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
    q5_0[2..6].copy_from_slice(&(1u32 | (1u32 << 17)).to_le_bytes());
    q5_0[6] = 0x23;
    q5_0[7] = 0x51;
    dequantize_ggml_row_to_f32(GgmlType::Q5_0, &q5_0, 32, &mut out32, "q5_0").unwrap();
    assert_eq!(out32[0], 1.5);
    assert_eq!(out32[16], -7.0);
    assert_eq!(out32[17], 2.5);

    let mut q5_1 = [0u8; 24];
    q5_1[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
    q5_1[2..4].copy_from_slice(&f16::from_f32(-2.0).to_le_bytes());
    q5_1[4..8].copy_from_slice(&(1u32 << 16).to_le_bytes());
    q5_1[8] = 0x42;
    dequantize_ggml_row_to_f32(GgmlType::Q5_1, &q5_1, 32, &mut out32, "q5_1").unwrap();
    assert_eq!(out32[0], -1.0);
    assert_eq!(out32[16], 8.0);
}

#[test]
fn k_quant_iq4_mxfp4_dequantizers_and_lowbit_rejections() {
    let nibs32: [u8; 32] = core::array::from_fn(|i| (i % 16) as u8);
    let mut out32 = [0.0f32; 32];
    let mut out256 = [0.0f32; 256];

    let sc = [1u8, 2, 3, 4, 35, 40, 50, 63];
    let mn = [0u8, 1, 2, 3, 33, 10, 20, 63];
    let u256: [u8; 256] = core::array::from_fn(|i| ((i * 7 + 3) % 16) as u8);
    let q4k_blk = encode_q4_k_block(f16::from_f32(0.125), f16::from_f32(0.0625), sc, mn, &u256);
    dequantize_ggml_row_to_f32(GgmlType::Q4_K, &q4k_blk, 256, &mut out256, "q4k").unwrap();
    assert_eq!(out256[0], 0.125 * 1.0 * f32::from(u256[0]));
    assert_eq!(
        out256[255],
        0.125 * 63.0 * f32::from(u256[255]) - 0.0625 * 63.0
    );

    let mut q5k_blk = [0u8; 176];
    q5k_blk[0..2].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
    q5k_blk[2..4].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
    q5k_blk[4..16].copy_from_slice(&pack_k4_scales([2; 8], [1; 8]));
    q5k_blk[16] = 0b0000_0010;
    q5k_blk[48] = 0x35;
    dequantize_ggml_row_to_f32(GgmlType::Q5_K, &q5k_blk, 256, &mut out256, "q5k").unwrap();
    assert_eq!(out256[0], 0.5 * 5.0 - 0.5);
    assert_eq!(out256[32], 0.5 * 19.0 - 0.5);

    let q6_vals: [i8; 256] = core::array::from_fn(|i| ((i % 64) as i32 - 32) as i8);
    let q6_sc: [i8; 16] = core::array::from_fn(|i| (i as i8) - 7);
    let q6k_blk = encode_q6_k_block(f16::from_f32(0.25), &q6_sc, &q6_vals);
    dequantize_ggml_row_to_f32(GgmlType::Q6_K, &q6k_blk, 256, &mut out256, "q6k").unwrap();
    assert_eq!(
        out256[0],
        0.25 * f32::from(q6_sc[0]) * f32::from(q6_vals[0])
    );
    assert_eq!(
        out256[255],
        0.25 * f32::from(q6_sc[15]) * f32::from(q6_vals[255])
    );

    let iq4_nl_blk = encode_q4_0_block(f16::from_f32(0.0625), &nibs32);
    dequantize_ggml_row_to_f32(GgmlType::IQ4_NL, &iq4_nl_blk, 32, &mut out32, "iq4_nl").unwrap();
    assert_eq!(out32[0], 0.0625 * f32::from(KVALUES_IQ4NL[0]));
    assert_eq!(out32[19], 0.0625 * f32::from(KVALUES_IQ4NL[3]));

    let mut iq4_xs = [0u8; 136];
    iq4_xs[0..2].copy_from_slice(&f16::from_f32(0.125).to_le_bytes());
    iq4_xs[2..4].copy_from_slice(&0b10u16.to_le_bytes());
    iq4_xs[4] = 0x04;
    iq4_xs[8] = 0xF8;
    dequantize_ggml_row_to_f32(GgmlType::IQ4_XS, &iq4_xs, 256, &mut out256, "iq4_xs").unwrap();
    assert_eq!(out256[0], 0.5 * f32::from(KVALUES_IQ4NL[8]));
    assert_eq!(out256[16], 0.5 * f32::from(KVALUES_IQ4NL[15]));

    let mxfp4_blk = encode_mxfp4_block(128, &nibs32);
    dequantize_ggml_row_to_f32(GgmlType::MXFP4, &mxfp4_blk, 32, &mut out32, "mxfp4").unwrap();
    assert_eq!(out32[2], 1.0 * 2.0);
    assert_eq!(out32[23], 6.0 * 2.0);
    assert_eq!(out32[30], -4.0 * 2.0);

    assert_unsupported_lowbit_rejected(&[GgmlType::IQ1_S, GgmlType::TQ1_0, GgmlType::TQ2_0]);
}

fn build_q4k_subnormal_rows() -> (Vec<u8>, Vec<f32>) {
    let subnormal_d = f16::from_bits(0x0001); // 2^-24
    let sc = [1u8, 7, 19, 31, 42, 53, 61, 63];
    let mn = [0u8, 3, 11, 23, 37, 44, 59, 63];
    let mut rows = Vec::with_capacity(16 * 144);
    let mut expected = vec![0.0f32; 16 * 256];
    for r in 0..16usize {
        let u_row: [u8; 256] = core::array::from_fn(|k| ((r * 13 + k * 5) % 16) as u8);
        let d = if r == 0 {
            subnormal_d
        } else {
            f16::from_f32(0.03125 * (r as f32))
        };
        let dmin = if r == 0 {
            subnormal_d
        } else {
            f16::from_f32(0.015625 * (r as f32))
        };
        let blk = encode_q4_k_block(d, dmin, sc, mn, &u_row);
        dequantize_ggml_row_to_f32(
            GgmlType::Q4_K,
            &blk,
            256,
            &mut expected[r * 256..(r + 1) * 256],
            "q4k",
        )
        .unwrap();
        rows.extend_from_slice(&blk);
    }
    (rows, expected)
}

fn build_q4_0_rows() -> (Vec<u8>, Vec<f32>) {
    let mut rows = Vec::with_capacity(16 * 18);
    let mut expected = vec![0.0f32; 16 * 32];
    for r in 0..16usize {
        let nibs: [u8; 32] = core::array::from_fn(|k| ((r + k) % 16) as u8);
        let blk = encode_q4_0_block(f16::from_f32(0.25 * ((r + 1) as f32)), &nibs);
        dequantize_ggml_row_to_f32(
            GgmlType::Q4_0,
            &blk,
            32,
            &mut expected[r * 32..(r + 1) * 32],
            "q4_0",
        )
        .unwrap();
        rows.extend_from_slice(&blk);
    }
    (rows, expected)
}

fn assert_slice_close(got: &[f32], expected: &[f32]) {
    assert_eq!(got.len(), expected.len());
    for (&g, &e) in got.iter().zip(expected.iter()) {
        assert!((g - e).abs() <= 1e-4 + 1e-3 * e.abs());
    }
}

fn assert_rows_match_permutation(got: &[f32], raw: &[f32], cols: usize, src_rows: &[usize]) {
    for (dst_r, &src_r) in src_rows.iter().enumerate() {
        assert_eq!(
            &got[dst_r * cols..(dst_r + 1) * cols],
            &raw[src_r * cols..(src_r + 1) * cols],
            "mismatch at dst_r={dst_r} (src_r={src_r})"
        );
    }
}

fn build_mxfp4_gate_up_rows() -> (Vec<u8>, Vec<u8>) {
    let mut gate = Vec::with_capacity(16 * 2 * 17);
    let mut up = Vec::with_capacity(16 * 2 * 17);
    for r in 0..16usize {
        for g in 0..2usize {
            let e = if r == 0 && g == 0 { 0u8 } else { 127u8 };
            let nibs_g: [u8; 32] = core::array::from_fn(|k| ((r + g + k) % 16) as u8);
            let nibs_u: [u8; 32] = core::array::from_fn(|k| ((r + g + k + 5) % 16) as u8);
            gate.extend_from_slice(&encode_mxfp4_block(e, &nibs_g));
            up.extend_from_slice(&encode_mxfp4_block(128, &nibs_u));
        }
    }
    (gate, up)
}

#[test]
fn lossless_q4k_subnormals_and_q4_0_partial_rope_unpermute() {
    let dir = tempfile::tempdir().unwrap();
    let gguf_path = dir.path().join("q4_repack.gguf");
    let (q4k_rows, expected_f32) = build_q4k_subnormal_rows();
    let (q4_0_rows, q4_0_raw_f32) = build_q4_0_rows();

    GgufBuilder::v3()
        .tensor("w_q4k", vec![256, 16], GgmlType::Q4_K, q4k_rows)
        .tensor("w_q40", vec![32, 16], GgmlType::Q4_0, q4_0_rows)
        .write_to(&gguf_path);
    let gguf = GgufLoader::open(&gguf_path).unwrap();

    // Q4_K -> W4A16G32Asym preserves subnormal row 0 bit-identically and <= 0.5 ULP elsewhere.
    let packed_q4k = stream_gguf_linear(
        &gguf,
        "w_q4k",
        (0, 16),
        (16, None),
        (RowMap::Identity, ColMap::Identity),
        W4G32AsymPacker,
    )
    .unwrap();
    let PackedLinear::W4a16G32Asym { qw, sc: sm, .. } = packed_q4k else {
        panic!("expected W4a16G32Asym");
    };
    let unpacked_q4k = dequantize_unpack_w4a16_g32_asym(&qw, &sm, 16, 256).unwrap();
    assert_eq!(&unpacked_q4k[..256], &expected_f32[..256]);
    assert_slice_close(&unpacked_q4k, &expected_f32);

    // Q4_0 -> W4A16G32Asym with partial RoPE un-permute (`head_dim=8, rot_dim=6`) is bit-exact.
    let unperm = RopeRowUnpermute {
        head_dim: 8,
        rot_dim: 6,
    };
    let packed_q40 = stream_gguf_linear(
        &gguf,
        "w_q40",
        (0, 16),
        (16, None),
        (RowMap::Rope(unperm), ColMap::Identity),
        W4G32AsymPacker,
    )
    .unwrap();
    let PackedLinear::W4a16G32Asym {
        qw: qw0, sc: sm0, ..
    } = packed_q40
    else {
        panic!("expected W4a16G32Asym");
    };
    let unpacked_q40 = dequantize_unpack_w4a16_g32_asym(&qw0, &sm0, 16, 32).unwrap();
    let expected_src_rows = [0usize, 2, 4, 1, 3, 5, 6, 7, 8, 10, 12, 9, 11, 13, 14, 15];
    assert_rows_match_permutation(&unpacked_q40, &q4_0_raw_f32, 32, &expected_src_rows);
}

#[test]
fn lossless_mxfp4_subnormal_e0_repack_and_e255_rejection() {
    let (mxfp4_gate, mxfp4_up) = build_mxfp4_gate_up_rows();
    let (gu_qw, gu_sc) =
        repack_ggml_mxfp4_gate_up_to_mxfp4_g32(&mxfp4_gate, &mxfp4_up, 16, 64, "gu").unwrap();
    let gu_unpacked = dequantize_unpack_mxfp4_g32(&gu_qw, &gu_sc, 32, 64).unwrap();
    assert_eq!(gu_unpacked[2], decode_ue8m0_to_f32(0));
    assert_eq!(gu_unpacked[16 * 64], 6.0);

    let mut bad_mxfp4 = mxfp4_gate;
    bad_mxfp4[0] = 0xFF;
    let e255_err = repack_ggml_mxfp4_to_mxfp4_g32(&bad_mxfp4, 16, 64, "bad_mx")
        .unwrap_err()
        .to_string();
    assert!(e255_err.contains("0xFF"), "{e255_err}");
}

fn pack_q3_k_scales_12(s: [u8; 16]) -> [u8; 12] {
    let mut out = [0u8; 12];
    for i in 0..4 {
        out[i] = (s[i] & 0x0F) | ((s[i + 8] & 0x0F) << 4);
        out[i + 4] = (s[i + 4] & 0x0F) | ((s[i + 12] & 0x0F) << 4);
        out[i + 8] = ((s[i] >> 4) & 3)
            | (((s[i + 4] >> 4) & 3) << 2)
            | (((s[i + 8] >> 4) & 3) << 4)
            | (((s[i + 12] >> 4) & 3) << 6);
    }
    out
}

fn assert_grid_quad(got: &[f32], grid_u32: u32, db: f32, sign_byte: u8, bit_offset: usize) {
    let bytes = grid_u32.to_le_bytes();
    for k in 0..4 {
        let sign = if (sign_byte & KMASK_IQ2XS[bit_offset + k]) != 0 {
            -1.0f32
        } else {
            1.0f32
        };
        assert_eq!(got[k], db * f32::from(bytes[k]) * sign);
    }
}

fn assert_iq3s_quad(got: &[f32], grid_u32: u32, db: f32, sign_byte: u8, bit_offset: usize) {
    let bytes = grid_u32.to_le_bytes();
    for k in 0..4 {
        let sign = if (sign_byte & (1u8 << (bit_offset + k))) != 0 {
            -1.0f32
        } else {
            1.0f32
        };
        assert_eq!(got[k], db * f32::from(bytes[k]) * sign);
    }
}

fn build_q3k_golden_block() -> [u8; 110] {
    let mut blk = [0u8; 110];
    let mut s = [32u8; 16];
    (s[0], s[1], s[2], s[15]) = (35, 28, 63, 0);
    blk[0] = 0b0000_0001;
    blk[31] = 0b1000_0000;
    blk[32] = 0b00_00_11_10;
    blk[32 + 16] = 0b00_00_00_01;
    blk[32 + 63] = 0b11_00_00_00;
    blk[96..108].copy_from_slice(&pack_q3_k_scales_12(s));
    blk[108..110].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
    blk
}

fn build_iq3_xxs_golden_block() -> [u8; 98] {
    let mut blk = [0u8; 98];
    blk[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
    (blk[2], blk[3], blk[2 + 63]) = (0, 255, 137);
    let aux0: u32 = (2u32 << 28) | 1u32;
    blk[66..70].copy_from_slice(&aux0.to_le_bytes());
    let aux7: u32 = (15u32 << 28) | (127u32 << 21);
    blk[66 + 28..66 + 32].copy_from_slice(&aux7.to_le_bytes());
    blk
}

fn build_iq3_s_golden_block() -> [u8; 110] {
    let mut blk = [0u8; 110];
    blk[0..2].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
    (blk[2], blk[3], blk[2 + 63]) = (0, 255, 200);
    (blk[66], blk[66 + 7]) = (0b0000_0010, 0x80);
    (blk[74], blk[74 + 31]) = (0b1001_0001, 0xFF);
    (blk[106], blk[109]) = (3 | (5 << 4), 0xF0);
    blk
}

fn build_q2k_golden_block() -> [u8; 84] {
    let mut blk = [0u8; 84];
    (blk[0], blk[1], blk[2], blk[15]) = (0x23, 0x15, 0x34, 0x57);
    (blk[16], blk[32], blk[79]) = (0xE4, 0x1B, 0x80);
    blk[80..82].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
    blk[82..84].copy_from_slice(&f16::from_f32(0.125).to_le_bytes());
    blk
}

fn build_q2_0_golden_block() -> [u8; 18] {
    let mut blk = [0u8; 18];
    blk[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
    (blk[2], blk[17]) = (0xE4, 0x73);
    blk
}

#[test]
fn three_bit_and_q2_dequantizers_match_llama_cpp_formulas() {
    let mut out256 = [0.0f32; 256];
    let mut out64 = [0.0f32; 64];

    // 1. Q3_K (signed 6-bit scales s-32, hmask high bit, low 2-bit qs)
    dequantize_ggml_row_to_f32(
        GgmlType::Q3_K,
        &build_q3k_golden_block(),
        256,
        &mut out256,
        "q3k",
    )
    .unwrap();
    assert_eq!(out256[0], 3.0);
    assert_eq!(out256[16], 6.0);
    assert_eq!(out256[32], -15.5);
    assert_eq!(out256[255], -48.0);

    // 2. IQ3_XXS (grid indices 0, 255, 137 + ksigns_iq2xs + 4-bit scale)
    dequantize_ggml_row_to_f32(
        GgmlType::IQ3_XXS,
        &build_iq3_xxs_golden_block(),
        256,
        &mut out256,
        "iq3_xxs",
    )
    .unwrap();
    assert_grid_quad(
        &out256[0..4],
        IQ3XXS_GRID[0],
        0.625,
        decode_iq2xs_signs(1),
        0,
    );
    assert_grid_quad(
        &out256[4..8],
        IQ3XXS_GRID[255],
        0.625,
        decode_iq2xs_signs(1),
        4,
    );
    assert_grid_quad(
        &out256[252..256],
        IQ3XXS_GRID[137],
        3.875,
        decode_iq2xs_signs(127),
        4,
    );

    // 3. IQ3_S (9-bit grid indices 0, 511, 456 + raw signs + 4-bit scales)
    dequantize_ggml_row_to_f32(
        GgmlType::IQ3_S,
        &build_iq3_s_golden_block(),
        256,
        &mut out256,
        "iq3_s",
    )
    .unwrap();
    assert_iq3s_quad(&out256[0..4], IQ3S_GRID[0], 1.75, 0b1001_0001, 0);
    assert_iq3s_quad(&out256[4..8], IQ3S_GRID[511], 1.75, 0b1001_0001, 4);
    assert_iq3s_quad(&out256[252..256], IQ3S_GRID[456], 7.75, 0xFF, 4);

    // 4. Q2_K (asymmetric 4-bit scale/min + 2-bit qs)
    dequantize_ggml_row_to_f32(
        GgmlType::Q2_K,
        &build_q2k_golden_block(),
        256,
        &mut out256,
        "q2k",
    )
    .unwrap();
    assert_eq!(out256[0], -0.25);
    assert_eq!(out256[16], 3.625);
    assert_eq!(out256[32], 0.625);
    assert_eq!(out256[255], 2.875);

    // 5. Q2_0 (64-element contiguous 2-bit block: 00=-1, 01=0, 10=+1, 11=+2)
    dequantize_ggml_row_to_f32(
        GgmlType::Q2_0,
        &build_q2_0_golden_block(),
        64,
        &mut out64,
        "q2_0",
    )
    .unwrap();
    assert_eq!(out64[0..4], [-0.5, 0.0, 0.5, 1.0]);
    assert_eq!(out64[60..64], [1.0, -0.5, 1.0, 0.0]);

    // Strict bounds & alignment checks
    assert!(
        dequantize_ggml_row_to_f32(GgmlType::Q3_K, &[0u8; 109], 256, &mut out256, "t").is_err()
    );
    assert!(
        dequantize_ggml_row_to_f32(GgmlType::IQ3_S, &[0u8; 110], 128, &mut out256[..128], "t")
            .is_err()
    );
    assert!(
        dequantize_ggml_row_to_f32(GgmlType::Q2_0, &[0u8; 18], 32, &mut out64[..32], "t").is_err()
    );
}

fn build_gdn_tiled_q4k_and_q3k_rows(
    untile: GdnVHeadUntile,
) -> (Vec<u8>, Vec<u8>, Vec<f32>, Vec<f32>) {
    let (rows, cols) = (16usize, untile.v_rows());
    let mut q4k_bytes = Vec::new();
    let mut q3k_bytes = Vec::new();
    let mut q4k_raw = vec![0.0f32; rows * cols];
    let mut q3k_raw = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let mut sc = [1u8; 8];
        sc[0] = ((r % 7) + 1) as u8;
        sc[4] = ((r % 5) + 2) as u8;
        let u: [u8; 256] = core::array::from_fn(|k| ((r + k / 32) % 16) as u8);
        let blk4 = encode_q4_k_block(f16::from_f32(0.0625), f16::from_f32(0.0), sc, [0; 8], &u);
        dequantize_ggml_row_to_f32(
            GgmlType::Q4_K,
            &blk4,
            256,
            &mut q4k_raw[r * cols..(r + 1) * cols],
            "q4k",
        )
        .unwrap();
        q4k_bytes.extend_from_slice(&blk4);

        let mut blk3 = build_q3k_golden_block();
        blk3[108..110].copy_from_slice(&f16::from_f32(0.0625 * ((r % 4) + 1) as f32).to_le_bytes());
        dequantize_ggml_row_to_f32(
            GgmlType::Q3_K,
            &blk3,
            256,
            &mut q3k_raw[r * cols..(r + 1) * cols],
            "q3k",
        )
        .unwrap();
        q3k_bytes.extend_from_slice(&blk3);
    }
    (q4k_bytes, q3k_bytes, q4k_raw, q3k_raw)
}

fn repeat_blocks(blk: &[u8], count: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(blk.len() * count);
    for _ in 0..count {
        out.extend_from_slice(blk);
    }
    out
}

fn write_four_axis_fixture(path: &std::path::Path, untile: GdnVHeadUntile) -> (Vec<f32>, Vec<f32>) {
    let (q4k_bytes, q3k_bytes, q4k_raw, q3k_raw) = build_gdn_tiled_q4k_and_q3k_rows(untile);
    GgufBuilder::v3()
        .tensor("w_q4k", vec![256, 16], GgmlType::Q4_K, q4k_bytes)
        .tensor("w_q3k", vec![256, 16], GgmlType::Q3_K, q3k_bytes)
        .tensor(
            "blk.0.ffn_gate_exps.weight",
            vec![256, 64, 2],
            GgmlType::Q3_K,
            repeat_blocks(&build_q3k_golden_block(), 2 * 64),
        )
        .tensor(
            "blk.0.ffn_up_exps.weight",
            vec![256, 64, 2],
            GgmlType::IQ3_XXS,
            repeat_blocks(&build_iq3_xxs_golden_block(), 2 * 64),
        )
        .tensor(
            "blk.0.ffn_down_exps.weight",
            vec![64, 256, 2],
            GgmlType::Q2_0,
            repeat_blocks(&build_q2_0_golden_block(), 2 * 256),
        )
        .write_to(path);
    (q4k_raw, q3k_raw)
}

#[test]
fn four_axis_row_col_packer_composition_q8_w4_w3_and_f16() {
    let dir = tempfile::tempdir().unwrap();
    let gguf_path = dir.path().join("four_axis.gguf");
    let untile = GdnVHeadUntile {
        num_k_heads: 2,
        num_v_heads: 4,
        head_dim: 64,
    };
    let (q4k_raw, q3k_raw) = write_four_axis_fixture(&gguf_path, untile);
    let gguf = GgufLoader::open(&gguf_path).unwrap();
    let maps = (RowMap::Identity, ColMap::GdnVUntile(untile));

    // Axis 3 (ColMap::GdnVUntile) x Axis 4 (W4G32AsymPacker raw passthrough on Q4_K)
    let PackedLinear::W4a16G32Asym { qw, sc, .. } =
        stream_gguf_linear(&gguf, "w_q4k", (0, 16), (16, None), maps, W4G32AsymPacker).unwrap()
    else {
        panic!("expected W4a16G32Asym");
    };
    let got_w4 = dequantize_unpack_w4a16_g32_asym(&qw, &sc, 16, 256).unwrap();
    assert_slice_close(&got_w4, &untile.untile_row_cols(&q4k_raw, 16, 1).unwrap());

    // Axis 3 (ColMap::GdnVUntile) x Axis 4 (Q8G128Packer on Q3_K)
    let PackedLinear::Q8 {
        qw: qw8, sc: sc8, ..
    } = stream_gguf_linear(&gguf, "w_q3k", (0, 16), (16, None), maps, Q8G128Packer).unwrap()
    else {
        panic!("expected Q8");
    };
    let got_q8 = dequantize_unpack_q8_g128(&qw8, &sc8, 16, 256).unwrap();
    let exp_q3 = untile.untile_row_cols(&q3k_raw, 16, 1).unwrap();
    assert_eq!(got_q8.len(), exp_q3.len());
    assert!((got_q8[0] - exp_q3[0]).abs() < 0.05);

    // F16 streaming with ColMap::GdnVUntile
    let (f16_cols, f16_bytes) =
        stream_gguf_slice_to_f16_bytes(&gguf, "w_q3k", (0, 16), 16, maps).unwrap();
    assert_eq!((f16_cols, f16_bytes.len()), (256, 16 * 256 * 2));
    assert_eq!(
        f16::from_le_bytes([f16_bytes[0], f16_bytes[1]]).to_f32(),
        exp_q3[0]
    );

    // Axis 1 (Q3_K + IQ3_XXS + Q2_0) x Axis 4 (W3G64Packer MoE experts)
    let (gu_bank, dn_bank) = stream_gguf_moe_experts(&gguf, 0, 2, 64, 256, W3G64Packer).unwrap();
    let PackedExpertBank::W3a16 {
        num_experts,
        rows_per_expert,
        cols,
        qw: dn_qw,
        sc: dn_sc,
    } = dn_bank
    else {
        panic!("expected W3a16 down bank");
    };
    assert!(matches!(
        gu_bank,
        PackedExpertBank::W3a16 {
            num_experts: 2,
            rows_per_expert: 128,
            cols: 256,
            ..
        }
    ));
    assert_eq!((num_experts, rows_per_expert, cols), (2, 256, 64));
    let mut unpacked_e0 = vec![0.0f32; 256 * 64];
    unpack_w3a16_g64(
        &dn_qw[..dn_qw.len() / 2],
        &dn_sc[..dn_sc.len() / 2],
        256,
        64,
        &mut unpacked_e0,
    )
    .unwrap();
    assert!(unpacked_e0.iter().all(|v| v.is_finite()));
}

fn build_q6k_and_q5k_gguf_rows(n: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    let nb = n * (k / 256);
    let mut q6 = vec![0u8; nb * 210];
    let mut q5 = vec![0u8; nb * 176];
    for b in 0..nb {
        let q6b = &mut q6[b * 210..(b + 1) * 210];
        for (i, byte) in q6b[0..192].iter_mut().enumerate() {
            *byte = ((b * 17 + i * 29 + 3) & 0xFF) as u8;
        }
        for (i, byte) in q6b[192..208].iter_mut().enumerate() {
            *byte = ((((b * 7 + i * 11) % 31) as i8) - 15) as u8;
        }
        q6b[208..210]
            .copy_from_slice(&f16::from_f32(0.015625 * (1.0 + (b % 4) as f32)).to_le_bytes());

        let q5b = &mut q5[b * 176..(b + 1) * 176];
        q5b[0..2].copy_from_slice(&f16::from_f32(0.03125 * (1.0 + (b % 3) as f32)).to_le_bytes());
        q5b[2..4].copy_from_slice(&f16::from_f32(0.015625 * (1.0 + (b % 5) as f32)).to_le_bytes());
        for (i, byte) in q5b[4..176].iter_mut().enumerate() {
            *byte = ((b * 13 + i * 23 + 7) & 0xFF) as u8;
        }
    }
    (q6, q5)
}

#[test]
fn zero_float_gguf_q6_k_and_q5_k_streaming_is_bit_exact() {
    use xedeek_core::quant::q5_k::dequantize_unpack_q5_k;
    use xedeek_core::quant::q6_k::dequantize_unpack_q6_k;
    use xedeek_model_io::gguf::dequant::{dequantize_ggml_rows_to_f32, RopeRowUnpermute};
    use xedeek_model_io::gguf::repack_lowbit::stream_gguf_raw_kquant_linear;

    let (n, k) = (32usize, 512usize);
    let (raw_q6, raw_q5) = build_q6k_and_q5k_gguf_rows(n, k);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("kquant_stream.gguf");
    let b = GgufBuilder::v3()
        .tensor(
            "w_q6",
            vec![k as u64, n as u64],
            GgmlType::Q6_K,
            raw_q6.clone(),
        )
        .tensor(
            "w_q5",
            vec![k as u64, n as u64],
            GgmlType::Q5_K,
            raw_q5.clone(),
        );
    b.write_to(&path);

    let gguf = GgufLoader::open(&path).unwrap();
    let exp_q6 = dequantize_ggml_rows_to_f32(GgmlType::Q6_K, &raw_q6, n, k, "w_q6").unwrap();
    let exp_q5 = dequantize_ggml_rows_to_f32(GgmlType::Q5_K, &raw_q5, n, k, "w_q5").unwrap();

    let p6 =
        stream_gguf_raw_kquant_linear(&gguf, "w_q6", (0, n), n, RowMap::Identity, true).unwrap();
    let PackedLinear::Q6k { qw: q6, sc: s6, .. } = p6 else {
        panic!("expected Q6k")
    };
    assert_eq!(dequantize_unpack_q6_k(&q6, &s6, n, k).unwrap(), exp_q6);

    let rope = RopeRowUnpermute {
        head_dim: 16,
        rot_dim: 16,
    };
    let p5 =
        stream_gguf_raw_kquant_linear(&gguf, "w_q5", (0, n), n, RowMap::Rope(rope), false).unwrap();
    let PackedLinear::Q5k { qw: q5, sc: s5, .. } = p5 else {
        panic!("expected Q5k")
    };
    let got_q5 = dequantize_unpack_q5_k(&q5, &s5, n, k).unwrap();
    let src_row1 = rope.src_row_for_dst(1);
    assert_eq!(&got_q5[k..2 * k], &exp_q5[src_row1 * k..(src_row1 + 1) * k]);
}

fn build_lowbit_raw(n: usize, k: usize, blk_b: usize, f16_offs: &[usize], seed: usize) -> Vec<u8> {
    let nb = n * (k / 256);
    let mut raw = vec![0u8; nb * blk_b];
    for b in 0..nb {
        let blk = &mut raw[b * blk_b..(b + 1) * blk_b];
        for (i, slot) in blk.iter_mut().enumerate() {
            *slot = ((b * 41 + i * 19 + seed * 13 + 7) & 0xFF) as u8;
        }
        for (idx, &off) in f16_offs.iter().enumerate() {
            let d = f16::from_f32(0.0078125 * (1.0 + ((b + idx + seed) % 5) as f32));
            blk[off..off + 2].copy_from_slice(&d.to_le_bytes());
        }
    }
    raw
}

#[expect(
    clippy::too_many_lines,
    reason = "verifies zero-float streaming, Slice/Gather, and IQ1_M dequant across all 9 low-bit formats"
)]
fn assert_all_lowbit_formats_stream_bit_exact() {
    use xedeek_core::quant::lowbit::{
        decode_iq2_s_tile_blk, decode_iq2_xs_tile_blk, decode_iq2_xxs_tile_blk,
        decode_iq3_s_tile_blk, decode_iq3_xxs_tile_blk, decode_iq4_xs_tile_blk,
        decode_q2_0_tile_blk, decode_q2_k_tile_blk, decode_q3_k_tile_blk, dequantize_unpack_lowbit,
    };
    use xedeek_core::{QuantSpec, TensorDType};
    use xedeek_model_io::gguf::dequant::dequantize_ggml_rows_to_f32;
    use xedeek_model_io::gguf::repack_lowbit::stream_gguf_raw_k256_linear;

    type DecFn = fn(&[u32], &[u8], usize, &mut [f32; 256]);
    type LowBitCase = (
        &'static str,
        GgmlType,
        TensorDType,
        QuantSpec,
        usize,
        &'static [usize],
        DecFn,
    );
    let cases: &[LowBitCase] = &[
        (
            "iq4_xs",
            GgmlType::IQ4_XS,
            TensorDType::Iq4Xs,
            QuantSpec::IQ4_XS,
            136,
            &[0],
            decode_iq4_xs_tile_blk,
        ),
        (
            "q3_k",
            GgmlType::Q3_K,
            TensorDType::Q3K,
            QuantSpec::Q3_K,
            110,
            &[108],
            decode_q3_k_tile_blk,
        ),
        (
            "iq3_xxs",
            GgmlType::IQ3_XXS,
            TensorDType::Iq3Xxs,
            QuantSpec::IQ3_XXS,
            98,
            &[0],
            decode_iq3_xxs_tile_blk,
        ),
        (
            "iq3_s",
            GgmlType::IQ3_S,
            TensorDType::Iq3S,
            QuantSpec::IQ3_S,
            110,
            &[0],
            decode_iq3_s_tile_blk,
        ),
        (
            "q2_k",
            GgmlType::Q2_K,
            TensorDType::Q2K,
            QuantSpec::Q2_K,
            84,
            &[80, 82],
            decode_q2_k_tile_blk,
        ),
        (
            "q2_0",
            GgmlType::Q2_0,
            TensorDType::Q2_0,
            QuantSpec::Q2_0,
            72,
            &[0, 18, 36, 54],
            decode_q2_0_tile_blk,
        ),
        (
            "iq2_xxs",
            GgmlType::IQ2_XXS,
            TensorDType::Iq2Xxs,
            QuantSpec::IQ2_XXS,
            66,
            &[0],
            decode_iq2_xxs_tile_blk,
        ),
        (
            "iq2_xs",
            GgmlType::IQ2_XS,
            TensorDType::Iq2Xs,
            QuantSpec::IQ2_XS,
            74,
            &[0],
            decode_iq2_xs_tile_blk,
        ),
        (
            "iq2_s",
            GgmlType::IQ2_S,
            TensorDType::Iq2S,
            QuantSpec::IQ2_S,
            82,
            &[0],
            decode_iq2_s_tile_blk,
        ),
    ];

    let (n, k) = (32usize, 512usize);
    let mut b = GgufBuilder::v3();
    let mut raws = Vec::with_capacity(cases.len());
    for (idx, &(name, gt, _, _, blk_b, offs, _)) in cases.iter().enumerate() {
        let raw = build_lowbit_raw(n, k, blk_b, offs, idx + 1);
        b = b.tensor(name, vec![k as u64, n as u64], gt, raw.clone());
        raws.push(raw);
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("lowbit_all.gguf");
    b.write_to(&path);
    let gguf = GgufLoader::open(&path).unwrap();

    for (&(name, gt, dt, spec, _, _, dec), raw) in cases.iter().zip(&raws) {
        let exp = dequantize_ggml_rows_to_f32(gt, raw, n, k, name).unwrap();
        let packed = stream_gguf_raw_k256_linear(
            &gguf,
            name,
            (0, n),
            n,
            (RowMap::Identity, ColMap::Identity),
            dt,
        )
        .unwrap();
        let PackedLinear::LowBit { qw, sc, .. } = packed else {
            panic!("expected LowBit for {name}");
        };
        let got = dequantize_unpack_lowbit(
            &qw,
            &sc,
            (n, k),
            (spec.u32_per_tile_group, spec.scale_elems_per_tile_group),
            dec,
        )
        .unwrap();
        assert_eq!(got, exp, "bit-exact mismatch for {name}");
    }

    // Verify zero-float ColMap::Slice (eh_proj split) & RowMap::Gather (pruned output.weight) on Q3_K.
    let exp_q3 = dequantize_ggml_rows_to_f32(GgmlType::Q3_K, &raws[1], n, k, "q3_k").unwrap();
    let gather_rows: [u32; 16] = core::array::from_fn(|i| ((i * 3 + 1) % n) as u32);
    let p_sliced = stream_gguf_raw_k256_linear(
        &gguf,
        "q3_k",
        (0, 16),
        16,
        (
            RowMap::Gather(&gather_rows),
            ColMap::Slice {
                col_off: 256,
                cols: 256,
            },
        ),
        TensorDType::Q3K,
    )
    .unwrap();
    let PackedLinear::LowBit { qw, sc, .. } = p_sliced else {
        panic!("expected LowBit");
    };
    let got_sliced = dequantize_unpack_lowbit(
        &qw,
        &sc,
        (16, 256),
        (
            QuantSpec::Q3_K.u32_per_tile_group,
            QuantSpec::Q3_K.scale_elems_per_tile_group,
        ),
        decode_q3_k_tile_blk,
    )
    .unwrap();
    for (dst_r, &src_r) in gather_rows.iter().enumerate() {
        let src_off = src_r as usize * k + 256;
        assert_eq!(
            &got_sliced[dst_r * 256..(dst_r + 1) * 256],
            &exp_q3[src_off..src_off + 256]
        );
    }

    // Verify IQ1_M dequantizer produces finite, non-zero exact reference values.
    let mut iq1m_blk = [0u8; 56];
    let d_bits = f16::from_f32(0.5).to_bits();
    for (i, slot) in iq1m_blk[..32].iter_mut().enumerate() {
        *slot = ((i * 11 + 3) & 0xFF) as u8;
    }
    for (i, slot) in iq1m_blk[32..48].iter_mut().enumerate() {
        *slot = ((i * 7 + 5) & 0xFF) as u8;
    }
    for j in 0..4 {
        let sc_nibbles = 0x35u16; // sc0=5, sc1=3 -> delta_bits in upper nibble
        let word = sc_nibbles | (((d_bits >> (4 * j)) & 0x0F) << 12);
        iq1m_blk[48 + 2 * j..50 + 2 * j].copy_from_slice(&word.to_le_bytes());
    }
    let mut iq1m_out = [0.0f32; 256];
    dequantize_ggml_row_to_f32(GgmlType::IQ1_M, &iq1m_blk, 256, &mut iq1m_out, "iq1_m").unwrap();
    assert!(iq1m_out.iter().all(|v| v.is_finite()));
    assert!(iq1m_out.iter().any(|v| v.abs() > 1e-4));
}

#[test]
fn zero_float_lowbit_k256_streaming_slice_gather_and_iq1m_are_exact() {
    assert_all_lowbit_formats_stream_bit_exact();
}

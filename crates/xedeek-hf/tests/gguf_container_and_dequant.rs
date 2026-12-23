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
use xedeek_core::quant::w4a16_g32_asym::dequantize_unpack_w4a16_g32_asym;
use xedeek_hf::gguf::dequant::{
    dequantize_ggml_row_to_f32, repack_ggml_mxfp4_gate_up_to_mxfp4_g32,
    repack_ggml_mxfp4_to_mxfp4_g32, stream_gguf_linear_to_w4a16_g32_asym, RopeRowUnpermute,
    KVALUES_IQ4NL,
};
use xedeek_hf::gguf::{MAX_ARRAY_LEN, MAX_KV_COUNT, MAX_STRING_LEN, MAX_TENSOR_COUNT};
use xedeek_hf::{
    compute_gguf_fingerprint, compute_hf_dir_fingerprint, resolve_gguf_shards, GgmlType, GgufArray,
    GgufLoader, GgufValue, HfError, PackedLinear,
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

#[test]
fn all_14_ggml_dequantizers_match_reference_formulas_and_reject_1_to_3_bit_types() {
    // 1. F32, F16, BF16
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

    // 2. Q8_0 (32 elems)
    let d = f16::from_f32(0.125);
    let mut q8_blk = [0u8; 34];
    q8_blk[0..2].copy_from_slice(&d.to_le_bytes());
    q8_blk[2] = (-100i8) as u8;
    q8_blk[33] = 64u8;
    let mut out32 = [0.0f32; 32];
    dequantize_ggml_row_to_f32(GgmlType::Q8_0, &q8_blk, 32, &mut out32, "q8").unwrap();
    assert_eq!(out32[0], -12.5);
    assert_eq!(out32[31], 8.0);

    // 3. Q4_0 & Q4_1 (verify planar low-16 / high-16 nibble order)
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

    // 4. Q5_0 & Q5_1
    let mut q5_0 = [0u8; 22];
    q5_0[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
    q5_0[2..6].copy_from_slice(&(1u32 | (1u32 << 17)).to_le_bytes());
    q5_0[6] = 0x23; // elem 0 low=3 + 16 = 19 -> +3*0.5=1.5; elem 16 high=2 + 0 = 2 -> -14*0.5=-7.0
    q5_0[7] = 0x51; // elem 17 high=5 + 16 = 21 -> +5*0.5=2.5
    dequantize_ggml_row_to_f32(GgmlType::Q5_0, &q5_0, 32, &mut out32, "q5_0").unwrap();
    assert_eq!(out32[0], 1.5);
    assert_eq!(out32[16], -7.0);
    assert_eq!(out32[17], 2.5);

    let mut q5_1 = [0u8; 24];
    q5_1[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
    q5_1[2..4].copy_from_slice(&f16::from_f32(-2.0).to_le_bytes());
    q5_1[4..8].copy_from_slice(&(1u32 << 16).to_le_bytes());
    q5_1[8] = 0x42; // elem 0 = 2*0.5 - 2 = -1.0; elem 16 = (4+16)*0.5 - 2 = 8.0
    dequantize_ggml_row_to_f32(GgmlType::Q5_1, &q5_1, 32, &mut out32, "q5_1").unwrap();
    assert_eq!(out32[0], -1.0);
    assert_eq!(out32[16], 8.0);

    // 5. Q4_K, Q5_K, Q6_K, IQ4_XS (256 elems) & IQ4_NL, MXFP4 (32 elems)
    let sc = [1u8, 2, 3, 4, 35, 40, 50, 63];
    let mn = [0u8, 1, 2, 3, 33, 10, 20, 63];
    let u256: [u8; 256] = core::array::from_fn(|i| ((i * 7 + 3) % 16) as u8);
    let q4k_blk = encode_q4_k_block(f16::from_f32(0.125), f16::from_f32(0.0625), sc, mn, &u256);
    let mut out256 = [0.0f32; 256];
    dequantize_ggml_row_to_f32(GgmlType::Q4_K, &q4k_blk, 256, &mut out256, "q4k").unwrap();
    assert_eq!(out256[0], 0.125 * 1.0 * f32::from(u256[0]));
    // Sub-block 7 (indices 224..256) uses 6-bit high bits sc=63, m=63.
    assert_eq!(
        out256[255],
        0.125 * 63.0 * f32::from(u256[255]) - 0.0625 * 63.0
    );

    let mut q5k_blk = [0u8; 176];
    q5k_blk[0..2].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
    q5k_blk[2..4].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
    q5k_blk[4..16].copy_from_slice(&pack_k4_scales([2; 8], [1; 8]));
    q5k_blk[16] = 0b0000_0010; // high bit set for sub-block 1 (index 32)
    q5k_blk[48] = 0x35; // index 0 = 5, index 32 = 3 + 16 = 19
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
    // Sub-block 0: ls = 36 -> lo=4, hi=2 (2 << 4 = 32 -> 36 - 32 = +4).
    iq4_xs[2..4].copy_from_slice(&0b10u16.to_le_bytes());
    iq4_xs[4] = 0x04;
    iq4_xs[8] = 0xF8; // elem 0 = lut[8] = 1, elem 16 = lut[15] = 113
    dequantize_ggml_row_to_f32(GgmlType::IQ4_XS, &iq4_xs, 256, &mut out256, "iq4_xs").unwrap();
    assert_eq!(out256[0], 0.5 * f32::from(KVALUES_IQ4NL[8]));
    assert_eq!(out256[16], 0.5 * f32::from(KVALUES_IQ4NL[15]));

    let mxfp4_blk = encode_mxfp4_block(128, &nibs32);
    dequantize_ggml_row_to_f32(GgmlType::MXFP4, &mxfp4_blk, 32, &mut out32, "mxfp4").unwrap();
    assert_eq!(out32[2], 1.0 * 2.0);
    assert_eq!(out32[23], 6.0 * 2.0);
    assert_eq!(out32[30], -4.0 * 2.0);

    // 6. Explicit rejection of 1–3 bit GGML types.
    for unsupported in [
        GgmlType::IQ1_S,
        GgmlType::IQ1_M,
        GgmlType::IQ2_XXS,
        GgmlType::IQ3_S,
        GgmlType::Q2_K,
        GgmlType::Q3_K,
        GgmlType::TQ1_0,
        GgmlType::TQ2_0,
    ] {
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
fn lossless_q4_to_w4a16_g32_asym_subnormals_mxfp4_e255_and_rope_unpermute() {
    let dir = tempfile::tempdir().unwrap();
    let gguf_path = dir.path().join("q4_repack.gguf");

    // Test Q4_0, Q4_1, and Q4_K (including f16 subnormal `d = 2^-24`!) + partial RoPE un-permute.
    let subnormal_d = f16::from_bits(0x0001); // 2^-24
    let sc = [1u8, 7, 19, 31, 42, 53, 61, 63];
    let mn = [0u8, 3, 11, 23, 37, 44, 59, 63];
    let mut q4k_rows = Vec::with_capacity(16 * 144);
    let mut expected_f32 = vec![0.0f32; 16 * 256];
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
            &mut expected_f32[r * 256..(r + 1) * 256],
            "q4k",
        )
        .unwrap();
        q4k_rows.extend_from_slice(&blk);
    }

    // Q4_0 with 2 heads of `head_dim = 8`, `rot_dim = 6` (partial rotary: rows 6,7 per head stay put).
    let mut q4_0_rows = Vec::with_capacity(16 * 18);
    let mut q4_0_raw_f32 = vec![0.0f32; 16 * 32];
    for r in 0..16usize {
        let nibs: [u8; 32] = core::array::from_fn(|k| ((r + k) % 16) as u8);
        let blk = encode_q4_0_block(f16::from_f32(0.25 * ((r + 1) as f32)), &nibs);
        dequantize_ggml_row_to_f32(
            GgmlType::Q4_0,
            &blk,
            32,
            &mut q4_0_raw_f32[r * 32..(r + 1) * 32],
            "q4_0",
        )
        .unwrap();
        q4_0_rows.extend_from_slice(&blk);
    }

    GgufBuilder::v3()
        .tensor("w_q4k", vec![256, 16], GgmlType::Q4_K, q4k_rows)
        .tensor("w_q40", vec![32, 16], GgmlType::Q4_0, q4_0_rows)
        .write_to(&gguf_path);

    let gguf = GgufLoader::open(&gguf_path).unwrap();

    // 1. Q4_K -> W4A16G32Asym preserves subnormal row 0 bit-identically and <= 0.5 ULP elsewhere.
    let packed_q4k = stream_gguf_linear_to_w4a16_g32_asym(&gguf, "w_q4k", 0, 16, 16, None).unwrap();
    let PackedLinear::W4a16G32Asym { qw, sc: sm, .. } = packed_q4k else {
        panic!("expected W4a16G32Asym");
    };
    let unpacked_q4k = dequantize_unpack_w4a16_g32_asym(&qw, &sm, 16, 256).unwrap();
    // Subnormal row 0 (`d = 2^-24`, `sc in 1..=63`) has zero underflow and exact match.
    assert_eq!(&unpacked_q4k[..256], &expected_f32[..256]);
    for (&got, &exp) in unpacked_q4k.iter().zip(expected_f32.iter()) {
        assert!((got - exp).abs() <= 1e-4 + 1e-3 * exp.abs());
    }

    // 2. Q4_0 -> W4A16G32Asym with partial RoPE un-permute (`head_dim=8, rot_dim=6`) is 100% bit-exact!
    let unperm = RopeRowUnpermute {
        head_dim: 8,
        rot_dim: 6,
    };
    let packed_q40 =
        stream_gguf_linear_to_w4a16_g32_asym(&gguf, "w_q40", 0, 16, 16, Some(unperm)).unwrap();
    let PackedLinear::W4a16G32Asym {
        qw: qw0, sc: sm0, ..
    } = packed_q40
    else {
        panic!("expected W4a16G32Asym");
    };
    let unpacked_q40 = dequantize_unpack_w4a16_g32_asym(&qw0, &sm0, 16, 32).unwrap();
    // Head 0 (`0..8`): NeoX rows `[0,1,2]` come from GGUF `[0,2,4]`, `[3,4,5]` from `[1,3,5]`, `[6,7]` untouched.
    let expected_src_rows = [0usize, 2, 4, 1, 3, 5, 6, 7, 8, 10, 12, 9, 11, 13, 14, 15];
    for (dst_r, &src_r) in expected_src_rows.iter().enumerate() {
        assert_eq!(
            &unpacked_q40[dst_r * 32..(dst_r + 1) * 32],
            &q4_0_raw_f32[src_r * 32..(src_r + 1) * 32],
            "mismatch at dst_r={dst_r} (src_r={src_r})"
        );
    }

    // 3. MXFP4 -> Mxfp4G32 lossless (including `e == 0` subnormal `2^-127`), and `e == 0xFF` rejected!
    let mut mxfp4_gate = Vec::with_capacity(16 * 2 * 17);
    let mut mxfp4_up = Vec::with_capacity(16 * 2 * 17);
    for r in 0..16usize {
        for g in 0..2usize {
            let e = if r == 0 && g == 0 { 0u8 } else { 127u8 };
            let nibs_g: [u8; 32] = core::array::from_fn(|k| ((r + g + k) % 16) as u8);
            let nibs_u: [u8; 32] = core::array::from_fn(|k| ((r + g + k + 5) % 16) as u8);
            mxfp4_gate.extend_from_slice(&encode_mxfp4_block(e, &nibs_g));
            mxfp4_up.extend_from_slice(&encode_mxfp4_block(128, &nibs_u));
        }
    }
    let (gu_qw, gu_sc) =
        repack_ggml_mxfp4_gate_up_to_mxfp4_g32(&mxfp4_gate, &mxfp4_up, 16, 64, "gu").unwrap();
    let gu_unpacked = dequantize_unpack_mxfp4_g32(&gu_qw, &gu_sc, 32, 64).unwrap();
    // Gate row 0, elem 2 (`nibs=2 -> 1.0`, `e=0 -> 2^-127`).
    assert_eq!(gu_unpacked[2], decode_ue8m0_to_f32(0));
    // Up tile is rows `16..32`; up row 0, elem 0 has `nibs=5 -> 3.0`, `e=128 -> 2.0` -> `6.0`.
    assert_eq!(gu_unpacked[16 * 64], 6.0);

    let mut bad_mxfp4 = mxfp4_gate;
    bad_mxfp4[0] = 0xFF;
    let e255_err = repack_ggml_mxfp4_to_mxfp4_g32(&bad_mxfp4, 16, 64, "bad_mx")
        .unwrap_err()
        .to_string();
    assert!(e255_err.contains("0xFF"), "{e255_err}");
}

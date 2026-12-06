//! Unit and `proptest` property tests for `W4A16_G128`, `W3A16_G64`, `Q8_0`, and `KV_Q4_G32`.

use std::str::FromStr;

use proptest::prelude::*;
use xedeek_core::quant::kv_q4::{
    dequantize_unpack_kv_q4_g32, quantize_pack_kv_q4_g32, KvQ4G32Spec, KvQuantMode,
};
use xedeek_core::quant::q8::{
    dequantize_gdn_rec_q8_row, gdn_rec_q8_row_bytes, quantize_gdn_rec_q8_row,
    quantize_pack_q8_g128, ref_gemm_q8_g128, Q8G128Spec,
};
use xedeek_core::quant::w3a16::{
    quantize_pack_w3a16_g64, ref_gemv_w3a16_g64_f16, ref_gemv_w3a16_g64_f32, unpack_w3a16_g64,
    W3A16G64Spec,
};
use xedeek_core::quant::w4a16::{
    dequantize_unpack_w4a16_g128, quantize_pack_w4a16_g128, ref_gemm_w4a16_g128, W4A16G128Spec,
};
use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};

#[test]
fn fp16_roundtrip_and_magic_exponent_nibble_unpack() {
    for &v in &[0.0f32, -0.0, 1.0, -1.0, 0.5, -7.5, 8.0, 65504.0] {
        assert_eq!(f16_bits_to_f32(f32_to_f16_bits(v)), v);
    }
    let tiny = f32_to_f16_bits(1.0 / 16384.0);
    assert!((f16_bits_to_f32(tiny) - 1.0 / 16384.0).abs() < 1e-7);

    for u in 0u16..16 {
        let got = f16_bits_to_f32(0x6400 | u) - 1032.0;
        let expected = (i32::from(u) - 8) as f32;
        assert_eq!(got, expected);
    }
}

#[test]
fn w4a16_exact_integer_roundtrip_and_zero_offset_equivalence() {
    const N: usize = 32;
    const K: usize = 256;
    let mut src = vec![0.0f32; N * K];
    for r in 0..N {
        let scale = if r % 2 == 0 { 0.5 } else { 0.25 };
        for c in 0..K {
            let q = ((r * 7 + c * 3) % 15) as i32 - 7;
            src[r * K + c] = (q as f32) * scale;
        }
        src[r * K] = 7.0 * scale;
        src[r * K + 128] = -7.0 * scale;
    }

    let (qw, sc) = quantize_pack_w4a16_g128(&src, N, K).unwrap();
    assert_eq!(qw.len(), W4A16G128Spec::qweight_u32_count(N, K));
    assert_eq!(sc.len(), W4A16G128Spec::scale_f16_count(N, K));
    let dst = dequantize_unpack_w4a16_g128(&qw, &sc, N, K).unwrap();
    let max_err = src
        .iter()
        .zip(dst.iter())
        .fold(0.0f32, |acc, (&a, &b)| acc.max((a - b).abs()));
    assert_eq!(max_err, 0.0);

    let x_bits: Vec<u16> = (0..K)
        .map(|i| f32_to_f16_bits(((i as f32) * 0.13).sin()))
        .collect();
    let y_ref = ref_gemm_w4a16_g128(&x_bits, &qw, &sc, 1, N, K).unwrap();
    let num_kg = K / W4A16G128Spec::GROUP_SIZE;
    let mut max_diff = 0.0f32;
    for (col, &y_expected) in y_ref.iter().enumerate() {
        let mut acc = 0.0f32;
        for kg in 0..num_kg {
            let mut x_sum = 0.0f32;
            let mut grp = 0.0f32;
            for sub in 0..16 {
                let p = qw[W4A16G128Spec::qweight_index(col, kg, sub, num_kg)];
                for j in 0..8 {
                    let xv = f16_bits_to_f32(x_bits[kg * 128 + sub * 8 + j]);
                    let u = ((p >> (4 * j)) & 0xF) as f32;
                    x_sum += xv;
                    grp += u * xv;
                }
            }
            let s = f16_bits_to_f32(sc[W4A16G128Spec::scale_index(col, kg, num_kg)]);
            acc += (grp - 8.0 * x_sum) * s;
        }
        max_diff = max_diff.max((acc - y_expected).abs());
    }
    assert!(max_diff < 1e-4);
    assert!(quantize_pack_w4a16_g128(&vec![0.0; 16 * 64], 16, 64).is_err());
}

#[test]
fn w3a16_flash_next_byte_counts_and_exact_roundtrip() {
    assert_eq!(W3A16G64Spec::qweights_u32_count(1280, 2560), 307_200);
    assert_eq!(W3A16G64Spec::scales_f16_count(1280, 2560), 51_200);
    assert_eq!(W3A16G64Spec::total_weight_bytes(1280, 2560), 1_331_200);
    assert_eq!(W3A16G64Spec::total_weight_bytes(2560, 640), 665_600);
    assert_eq!(
        W3A16G64Spec::total_weight_bytes(1280, 2560) + W3A16G64Spec::total_weight_bytes(2560, 640),
        1_996_800
    );

    const N: usize = 32;
    const K: usize = 128;
    let num_kg = K / W3A16G64Spec::GROUP_SIZE;
    let mut src = vec![0.0f32; N * K];
    for row in 0..N {
        let scale = if row % 2 == 0 { 0.5 } else { 0.25 };
        for kg in 0..num_kg {
            for i in 0..64 {
                let u = ((row * 3 + kg * 5 + i) & 7) as i32;
                src[row * K + kg * 64 + i] = ((u - 4) as f32) * scale;
            }
        }
    }

    let mut qw = vec![0xDEAD_BEEFu32; W3A16G64Spec::qweights_u32_count(N, K)];
    let mut sc = vec![0xFFFFu16; W3A16G64Spec::scales_f16_count(N, K)];
    quantize_pack_w3a16_g64(&src, N, K, &mut qw, &mut sc).unwrap();

    let mut unpacked = vec![-999.0f32; N * K];
    unpack_w3a16_g64(&qw, &sc, N, K, &mut unpacked).unwrap();
    assert_eq!(src, unpacked);

    let x_f32: Vec<f32> = (0..K).map(|i| ((i as f32) * 0.19).cos()).collect();
    let x_f16: Vec<u16> = x_f32.iter().map(|&v| f32_to_f16_bits(v)).collect();
    let mut y_f32 = vec![0.0f32; N];
    let mut y_f16 = vec![0.0f32; N];
    ref_gemv_w3a16_g64_f32(&x_f32, &qw, &sc, N, K, &mut y_f32).unwrap();
    ref_gemv_w3a16_g64_f16(&x_f16, &qw, &sc, N, K, &mut y_f16).unwrap();

    for row in 0..N {
        let dense_f32: f64 = (0..K)
            .map(|c| f64::from(unpacked[row * K + c]) * f64::from(x_f32[c]))
            .sum();
        let dense_f16: f64 = (0..K)
            .map(|c| f64::from(unpacked[row * K + c]) * f64::from(f16_bits_to_f32(x_f16[c])))
            .sum();
        assert!((y_f32[row] - dense_f32 as f32).abs() < 1e-6);
        assert!((y_f16[row] - dense_f16 as f32).abs() < 1e-6);
    }

    assert!(quantize_pack_w3a16_g64(&vec![0.0; 15 * 64], 15, 64, &mut qw, &mut sc).is_err());
    assert!(quantize_pack_w3a16_g64(&vec![0.0; 16 * 32], 16, 32, &mut qw, &mut sc).is_err());
}

#[test]
fn q8_gemm_and_gdn_row_quantization() {
    const M: usize = 2;
    const N: usize = 32;
    const K: usize = 256;
    let w: Vec<f32> = (0..N * K)
        .map(|i| 0.5 * ((i as f32) * 0.073).sin())
        .collect();
    let (qw, sc) = quantize_pack_q8_g128(&w, N, K).unwrap();
    assert_eq!(qw.len(), Q8G128Spec::qweight_u32_count(N, K));
    assert_eq!(sc.len(), Q8G128Spec::scale_f16_count(N, K));

    let x: Vec<u16> = (0..M * K)
        .map(|i| f32_to_f16_bits(0.5 * ((i as f32) * 0.11).cos()))
        .collect();
    let y = ref_gemm_q8_g128(&x, &qw, &sc, M, N, K).unwrap();
    let mut max_err = 0.0f32;
    for m in 0..M {
        for n in 0..N {
            let acc: f64 = (0..K)
                .map(|k| f64::from(f16_bits_to_f32(x[m * K + k])) * f64::from(w[n * K + k]))
                .sum();
            max_err = max_err.max((acc as f32 - y[m * N + n]).abs());
        }
    }
    assert!(max_err < 0.05);

    assert_eq!(gdn_rec_q8_row_bytes(128), 130);
    let src: Vec<f32> = (0..4 * 128).map(|i| ((i as f32) * 0.21).sin()).collect();
    let mut q = vec![0i8; 4 * 128];
    let mut scales = vec![0u16; 4];
    let mut dst = vec![0.0f32; 4 * 128];
    quantize_gdn_rec_q8_row(&src, &mut q, &mut scales, 4, 128).unwrap();
    dequantize_gdn_rec_q8_row(&q, &scales, &mut dst, 4, 128).unwrap();
    let row_err = src
        .iter()
        .zip(dst.iter())
        .fold(0.0f32, |acc, (&a, &b)| acc.max((a - b).abs()));
    assert!(row_err < 0.02);
}

#[test]
fn kv_q4_mode_parsing_and_roundtrip() {
    assert_eq!(KvQuantMode::from_str("q8").unwrap(), KvQuantMode::Q8_0);
    assert_eq!(KvQuantMode::from_str("q4").unwrap(), KvQuantMode::Q4_0);
    assert_eq!(KvQuantMode::Q8_0.as_str(), "q8");
    assert_eq!(KvQuantMode::Q4_0.as_str(), "q4");
    assert!(KvQuantMode::from_str("fp4").is_err());
    assert_eq!(
        KvQ4G32Spec::bytes_per_head_token(KvQuantMode::Q8_0, 128),
        130
    );
    assert_eq!(
        KvQ4G32Spec::bytes_per_head_token(KvQuantMode::Q4_0, 128),
        80
    );

    let mut src = [0.0f32; 128];
    let mut q_vec = [0.0f32; 128];
    for i in 0..128 {
        let g = i / 32;
        let bias = [2.5, -1.75, 0.4, -3.0][g];
        let amp = [1.2, 0.5, 3.0, 0.8][g];
        src[i] = bias + amp * ((i as f32) * 0.37).sin();
        q_vec[i] = 0.25 * ((i as f32) * 0.23).cos();
    }
    let mut packed = [0u8; 64];
    let mut sz = [0u16; 8];
    let mut dst = [0.0f32; 128];
    quantize_pack_kv_q4_g32(&src, &mut packed, &mut sz);
    dequantize_unpack_kv_q4_g32(&packed, &sz, &mut dst);

    let mut sum_sq_err = 0.0f64;
    let mut sum_sq_ref = 0.0f64;
    let mut max_abs = 0.0f64;
    for i in 0..128 {
        let e = (f64::from(dst[i]) - f64::from(src[i])).abs();
        max_abs = max_abs.max(e);
        sum_sq_err += e * e;
        sum_sq_ref += f64::from(src[i]) * f64::from(src[i]);
    }
    assert!((sum_sq_err / sum_sq_ref).sqrt() < 0.03);
    assert!(max_abs < 0.22);

    let zeros = [0.0f32; 128];
    quantize_pack_kv_q4_g32(&zeros, &mut packed, &mut sz);
    dequantize_unpack_kv_q4_g32(&packed, &sz, &mut dst);
    assert_eq!(dst, zeros);

    let const_val = [-3.25f32; 128];
    quantize_pack_kv_q4_g32(&const_val, &mut packed, &mut sz);
    dequantize_unpack_kv_q4_g32(&packed, &sz, &mut dst);
    assert_eq!(dst, const_val);
}

proptest! {
    #[test]
    fn prop_kv_q4_roundtrip_bounded(vals in proptest::collection::vec(-8.0f32..8.0f32, 128)) {
        let src: [f32; 128] = vals.try_into().unwrap();
        let mut packed = [0u8; 64];
        let mut sz = [0u16; 8];
        let mut dst = [0.0f32; 128];
        quantize_pack_kv_q4_g32(&src, &mut packed, &mut sz);
        dequantize_unpack_kv_q4_g32(&packed, &sz, &mut dst);
        for (&a, &b) in src.iter().zip(dst.iter()) {
            prop_assert!(b.is_finite());
            prop_assert!((a - b).abs() <= 1.25);
        }
    }

    #[test]
    fn prop_w4a16_roundtrip_bounded(vals in proptest::collection::vec(-4.0f32..4.0f32, 16 * 128)) {
        let (qw, sc) = quantize_pack_w4a16_g128(&vals, 16, 128).unwrap();
        let dst = dequantize_unpack_w4a16_g128(&qw, &sc, 16, 128).unwrap();
        for (&a, &b) in vals.iter().zip(dst.iter()) {
            prop_assert!(b.is_finite());
            prop_assert!((a - b).abs() <= 0.6);
        }
    }

    #[test]
    fn prop_w3a16_roundtrip_bounded(vals in proptest::collection::vec(-4.0f32..4.0f32, 16 * 64)) {
        let mut qw = vec![0u32; W3A16G64Spec::qweights_u32_count(16, 64)];
        let mut sc = vec![0u16; W3A16G64Spec::scales_f16_count(16, 64)];
        quantize_pack_w3a16_g64(&vals, 16, 64, &mut qw, &mut sc).unwrap();
        let mut dst = vec![0.0f32; 16 * 64];
        unpack_w3a16_g64(&qw, &sc, 16, 64, &mut dst).unwrap();
        for (&a, &b) in vals.iter().zip(dst.iter()) {
            prop_assert!(b.is_finite());
            prop_assert!((a - b).abs() <= 1.5);
        }
    }
}

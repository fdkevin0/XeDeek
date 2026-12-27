//! Unit and `proptest` property tests for `W4A16_G128`, `W3A16_G64`, `Q8_0`, and `KV_Q4_G32`.

use std::str::FromStr;

use proptest::prelude::*;
use xedeek_core::quant::kv_q4::{KvQ4G32Spec, KvQuantMode};
use xedeek_core::quant::q8::{quantize_pack_q8_g128, ref_gemm_q8_g128, Q8G128Spec};
use xedeek_core::quant::w3a16::{
    quantize_pack_w3a16_g64, ref_gemv_w3a16_g64_f16, unpack_w3a16_g64, W3A16G64Spec,
};
use xedeek_core::quant::w4a16::{
    dequantize_unpack_w4a16_g128, quantize_pack_w4a16_g128, ref_gemm_w4a16_g128, W4A16G128Spec,
};
use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .fold(0.0f32, |acc, (&x, &y)| acc.max((x - y).abs()))
}

fn assert_bounded(src: &[f32], dst: &[f32], max_err: f32) -> Result<(), TestCaseError> {
    prop_assert!(dst.iter().all(|v| v.is_finite()) && max_abs_diff(src, dst) <= max_err);
    Ok(())
}

fn dense_matmul(x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    (0..m * n)
        .map(|idx| {
            let (rm, cn) = (idx / n, idx % n);
            (0..k)
                .map(|c| f64::from(x[rm * k + c]) * f64::from(w[cn * k + c]))
                .sum::<f64>() as f32
        })
        .collect()
}

fn f16_to_f32_vec(x: &[u16]) -> Vec<f32> {
    x.iter().map(|&h| f16_bits_to_f32(h)).collect()
}

fn w4a16_zero_offset_diff(x: &[u16], qw: &[u32], sc: &[u16], y_ref: &[f32], k: usize) -> f32 {
    let nkg = k / W4A16G128Spec::GROUP_SIZE;
    let xf = f16_to_f32_vec(x);
    y_ref
        .iter()
        .enumerate()
        .fold(0.0f32, |best, (col, &y_exp)| {
            let acc: f32 = (0..nkg)
                .map(|kg| {
                    let (grp, xs) = (0..16).fold((0.0f32, 0.0f32), |(g, s), sub| {
                        let p = qw[W4A16G128Spec::qweight_index(col, kg, sub, nkg)];
                        (0..8).fold((g, s), |(g2, s2), j| {
                            let xv = xf[kg * 128 + sub * 8 + j];
                            (g2 + ((p >> (4 * j)) & 0xF) as f32 * xv, s2 + xv)
                        })
                    });
                    (grp - 8.0 * xs) * f16_bits_to_f32(sc[W4A16G128Spec::scale_index(col, kg, nkg)])
                })
                .sum();
            best.max((acc - y_exp).abs())
        })
}

#[test]
fn fp16_roundtrip_and_magic_exponent_nibble_unpack() {
    let exact = [0.0f32, -0.0, 1.0, -1.0, 0.5, -7.5, 8.0, 65504.0];
    assert_eq!(exact.map(|v| f16_bits_to_f32(f32_to_f16_bits(v))), exact);
    assert!((f16_bits_to_f32(f32_to_f16_bits(1.0 / 16384.0)) - 1.0 / 16384.0).abs() < 1e-7);
    let got: [f32; 16] = core::array::from_fn(|u| f16_bits_to_f32(0x6400 | u as u16) - 1032.0);
    let want: [f32; 16] = core::array::from_fn(|u| (u as i32 - 8) as f32);
    assert_eq!(got, want);
}

fn w4a16_grid(n: usize, k: usize) -> Vec<f32> {
    (0..n * k)
        .map(|i| {
            let (r, c) = (i / k, i % k);
            let q = match c {
                0 => 7,
                128 => -7,
                _ => ((r * 7 + c * 3) % 15) as i32 - 7,
            };
            q as f32 * if r % 2 == 0 { 0.5 } else { 0.25 }
        })
        .collect()
}

fn w3a16_grid(n: usize, k: usize) -> Vec<f32> {
    (0..n * k)
        .map(|idx| {
            let (r, c) = (idx / k, idx % k);
            let u = ((r * 3 + (c / 64) * 5 + (c % 64)) & 7) as i32;
            (u - 4) as f32 * if r % 2 == 0 { 0.5 } else { 0.25 }
        })
        .collect()
}

#[test]
fn w4a16_exact_integer_roundtrip_and_zero_offset_equivalence() {
    let (n, k) = (32, 256);
    let src = w4a16_grid(n, k);
    let (qw, sc) = quantize_pack_w4a16_g128(&src, n, k).unwrap();
    assert_eq!(qw.len(), W4A16G128Spec::qweight_u32_count(n, k));
    assert_eq!(sc.len(), W4A16G128Spec::scale_f16_count(n, k));
    let dst = dequantize_unpack_w4a16_g128(&qw, &sc, n, k).unwrap();
    assert_eq!(max_abs_diff(&src, &dst), 0.0);

    let x_bits: Vec<u16> = (0..k)
        .map(|i| f32_to_f16_bits((i as f32 * 0.13).sin()))
        .collect();
    let y_ref = ref_gemm_w4a16_g128(&x_bits, &qw, &sc, 1, n, k).unwrap();
    assert!(w4a16_zero_offset_diff(&x_bits, &qw, &sc, &y_ref, k) < 1e-4);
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

    let (n, k) = (32, 128);
    let src = w3a16_grid(n, k);
    let mut qw = vec![0xDEAD_BEEFu32; W3A16G64Spec::qweights_u32_count(n, k)];
    let mut sc = vec![0xFFFFu16; W3A16G64Spec::scales_f16_count(n, k)];
    quantize_pack_w3a16_g64(&src, n, k, &mut qw, &mut sc).unwrap();

    let mut unpacked = vec![-999.0f32; n * k];
    unpack_w3a16_g64(&qw, &sc, n, k, &mut unpacked).unwrap();
    assert_eq!(src, unpacked);

    let x_f16: Vec<u16> = (0..k)
        .map(|i| f32_to_f16_bits((i as f32 * 0.19).cos()))
        .collect();
    let mut y_f16 = vec![0.0f32; n];
    ref_gemv_w3a16_g64_f16(&x_f16, &qw, &sc, n, k, &mut y_f16).unwrap();

    assert!(
        max_abs_diff(
            &y_f16,
            &dense_matmul(&f16_to_f32_vec(&x_f16), &unpacked, 1, n, k)
        ) < 1e-6
    );
    assert!(quantize_pack_w3a16_g64(&vec![0.0; 15 * 64], 15, 64, &mut qw, &mut sc).is_err());
    assert!(quantize_pack_w3a16_g64(&vec![0.0; 16 * 32], 16, 32, &mut qw, &mut sc).is_err());
}

#[test]
fn q8_gemm_roundtrip() {
    let (m, n, k) = (2, 32, 256);
    let w: Vec<f32> = (0..n * k).map(|i| 0.5 * (i as f32 * 0.073).sin()).collect();
    let (qw, sc) = quantize_pack_q8_g128(&w, n, k).unwrap();
    assert_eq!(qw.len(), Q8G128Spec::qweight_u32_count(n, k));
    assert_eq!(sc.len(), Q8G128Spec::scale_f16_count(n, k));

    let x: Vec<u16> = (0..m * k)
        .map(|i| f32_to_f16_bits(0.5 * (i as f32 * 0.11).cos()))
        .collect();
    let y = ref_gemm_q8_g128(&x, &qw, &sc, m, n, k).unwrap();
    assert!(max_abs_diff(&dense_matmul(&f16_to_f32_vec(&x), &w, m, n, k), &y) < 0.05);
}

#[test]
fn kv_q4_mode_parsing_and_sizing() {
    assert_eq!(KvQuantMode::from_str("q8").unwrap(), KvQuantMode::Q8_0);
    assert_eq!(KvQuantMode::from_str("q4").unwrap(), KvQuantMode::Q4_0);
    assert_eq!(KvQuantMode::from_str("k8v4").unwrap(), KvQuantMode::K8V4);
    assert_eq!(KvQuantMode::from_str("k8_v4").unwrap(), KvQuantMode::K8V4);
    assert_eq!(KvQuantMode::K8V4.to_string(), "k8v4");
    assert!(!KvQuantMode::K8V4.k_is_q4() && KvQuantMode::K8V4.v_is_q4());
    assert!(KvQuantMode::Q4_0.k_is_q4() && KvQuantMode::Q4_0.v_is_q4());
    assert!(!KvQuantMode::Q8_0.k_is_q4() && !KvQuantMode::Q8_0.v_is_q4());
    assert!(KvQuantMode::from_str("fp4").is_err());

    assert_eq!(
        KvQ4G32Spec::bytes_per_head_token(KvQuantMode::Q8_0, 128),
        130
    );
    assert_eq!(
        KvQ4G32Spec::bytes_per_head_token(KvQuantMode::Q4_0, 128),
        80
    );
    assert_eq!(
        KvQ4G32Spec::kv_bytes_per_head_token(KvQuantMode::K8V4, 128),
        210
    );
    assert_eq!(
        KvQ4G32Spec::bytes_per_head_token(KvQuantMode::Q8_0, 256),
        258
    );
    assert_eq!(
        KvQ4G32Spec::bytes_per_head_token(KvQuantMode::Q4_0, 256),
        160
    );
    assert_eq!(
        KvQ4G32Spec::kv_bytes_per_head_token(KvQuantMode::K8V4, 256),
        418
    );
}

proptest! {
    #[test]
    fn prop_w4a16_roundtrip_bounded(vals in proptest::collection::vec(-4.0f32..4.0f32, 16 * 128)) {
        let (qw, sc) = quantize_pack_w4a16_g128(&vals, 16, 128).unwrap();
        let dst = dequantize_unpack_w4a16_g128(&qw, &sc, 16, 128).unwrap();
        assert_bounded(&vals, &dst, 0.6)?;
    }

    #[test]
    fn prop_w3a16_roundtrip_bounded(vals in proptest::collection::vec(-4.0f32..4.0f32, 16 * 64)) {
        let mut qw = vec![0u32; W3A16G64Spec::qweights_u32_count(16, 64)];
        let mut sc = vec![0u16; W3A16G64Spec::scales_f16_count(16, 64)];
        quantize_pack_w3a16_g64(&vals, 16, 64, &mut qw, &mut sc).unwrap();
        let mut dst = vec![0.0f32; 16 * 64];
        unpack_w3a16_g64(&qw, &sc, 16, 64, &mut dst).unwrap();
        assert_bounded(&vals, &dst, 1.5)?;
    }
}

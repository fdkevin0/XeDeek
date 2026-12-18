//! Tier 1 parity tests for native `MXFP4_G32` non-gated clamped squared-ReLU CPU MoE kernels
//! across `Scalar`, `AVX2`, and `AVX-512` against [`ref_gemm_mxfp4_g32`].

use xedeek_core::quant::mxfp4::{dequantize_unpack_mxfp4_g32, pack_mxfp4_from_hf_blocks};
use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};
use xedeek_cpu_moe::{CpuMoeEngine, CpuMoeIsa, Mxfp4Relu2ExpertView, Mxfp4Relu2Group};

fn ref_gemm_mxfp4_f32_in(
    x_f32: &[f32],
    qw: &[u32],
    sc: &[u8],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    let w = dequantize_unpack_mxfp4_g32(qw, sc, n, k).unwrap();
    let w_ref = w.as_slice();
    (0..m)
        .flat_map(|row_m| {
            let xr = &x_f32[row_m * k..(row_m + 1) * k];
            (0..n).map(move |row_n| {
                let wr = &w_ref[row_n * k..(row_n + 1) * k];
                xr.iter()
                    .zip(wr.iter())
                    .map(|(&x, &wv)| f64::from(x) * f64::from(wv))
                    .sum::<f64>() as f32
            })
        })
        .collect()
}

fn ref_expert_mxfp4_relu2(
    x_f16: &[u16],
    w1_qw: &[u32],
    w1_sc: &[u8],
    w2_qw: &[u32],
    w2_sc: &[u8],
    m: usize,
    latent: usize,
    inter: usize,
    clamp_scale: f32,
) -> Vec<f32> {
    let x_f32: Vec<f32> = x_f16.iter().map(|&h| f16_bits_to_f32(h)).collect();
    let mid_raw = ref_gemm_mxfp4_f32_in(&x_f32, w1_qw, w1_sc, m, inter, latent);
    let mid_f32: Vec<f32> = mid_raw
        .into_iter()
        .map(|v| {
            let y = (clamp_scale * (v / clamp_scale).tanh()).max(0.0);
            y * y
        })
        .collect();
    ref_gemm_mxfp4_f32_in(&mid_f32, w2_qw, w2_sc, m, latent, inter)
}

fn make_deterministic_expert(
    seed: u64,
    latent: usize,
    inter: usize,
) -> (Vec<u32>, Vec<u8>, Vec<u32>, Vec<u8>) {
    let mut s = seed;
    let mut next_byte = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 33) & 0xFF) as u8
    };
    let w1_b: Vec<u8> = (0..inter * (latent / 2)).map(|_| next_byte()).collect();
    let mut w1_s: Vec<u8> = (0..inter * (latent / 32))
        .map(|_| 123 + (next_byte() % 5))
        .collect();
    w1_s[0] = 0x00; // subnormal 2^-127 edge case
    w1_s[1] = 0xFF; // OCP NaN -> 0.0 edge case
    let w2_b: Vec<u8> = (0..latent * (inter / 2)).map(|_| next_byte()).collect();
    let w2_s: Vec<u8> = (0..latent * (inter / 32))
        .map(|_| 123 + (next_byte() % 5))
        .collect();
    let (w1_qw, w1_sc) = pack_mxfp4_from_hf_blocks(&w1_b, &w1_s, inter, latent).unwrap();
    let (w2_qw, w2_sc) = pack_mxfp4_from_hf_blocks(&w2_b, &w2_s, latent, inter).unwrap();
    (w1_qw, w1_sc, w2_qw, w2_sc)
}

#[test]
fn mxfp4_relu2_m1_and_grouped_match_reference_across_scalar_avx2_avx512() {
    let (latent, inter, clamp_scale) = (64usize, 128usize, 16.0f32);
    let (e0_w1q, e0_w1s, e0_w2q, e0_w2s) = make_deterministic_expert(1, latent, inter);
    let (e1_w1q, e1_w1s, e1_w2q, e1_w2s) = make_deterministic_expert(2, latent, inter);
    let e0 = Mxfp4Relu2ExpertView {
        w1_qw: &e0_w1q,
        w1_sc: &e0_w1s,
        w2_qw: &e0_w2q,
        w2_sc: &e0_w2s,
    };
    let e1 = Mxfp4Relu2ExpertView {
        w1_qw: &e1_w1q,
        w1_sc: &e1_w1s,
        w2_qw: &e1_w2q,
        w2_sc: &e1_w2s,
    };

    let m = 5usize;
    let x_f16: Vec<u16> = (0..m * latent)
        .map(|i| f32_to_f16_bits((((i * 37) % 23) as f32 - 11.0) * 0.08))
        .collect();

    // Reference M=1 on token 0 with experts [e0, e1], weights [0.6, 0.4]
    let ref_e0_m1 = ref_expert_mxfp4_relu2(
        &x_f16[..latent],
        &e0_w1q,
        &e0_w1s,
        &e0_w2q,
        &e0_w2s,
        1,
        latent,
        inter,
        clamp_scale,
    );
    let ref_e1_m1 = ref_expert_mxfp4_relu2(
        &x_f16[..latent],
        &e1_w1q,
        &e1_w1s,
        &e1_w2q,
        &e1_w2s,
        1,
        latent,
        inter,
        clamp_scale,
    );
    let expected_m1: Vec<f32> = ref_e0_m1
        .iter()
        .zip(ref_e1_m1.iter())
        .map(|(&a, &b)| 0.6 * a + 0.4 * b)
        .collect();

    let eng_scalar = CpuMoeEngine::with_isa(2, CpuMoeIsa::Scalar);
    let eng_avx2 = CpuMoeEngine::with_isa(2, CpuMoeIsa::Avx2);
    let eng_avx512 = CpuMoeEngine::with_isa(2, CpuMoeIsa::Avx512);

    let mut y_scalar = vec![0u16; latent];
    let mut y_avx2 = vec![0u16; latent];
    let mut y_avx512 = vec![0u16; latent];
    eng_scalar
        .eval_mxfp4_relu2_experts_f16(
            &x_f16[..latent],
            &[e0, e1],
            &[0.6, 0.4],
            latent,
            inter,
            clamp_scale,
            &mut y_scalar,
        )
        .unwrap();
    eng_avx2
        .eval_mxfp4_relu2_experts_f16(
            &x_f16[..latent],
            &[e0, e1],
            &[0.6, 0.4],
            latent,
            inter,
            clamp_scale,
            &mut y_avx2,
        )
        .unwrap();
    eng_avx512
        .eval_mxfp4_relu2_experts_f16(
            &x_f16[..latent],
            &[e0, e1],
            &[0.6, 0.4],
            latent,
            inter,
            clamp_scale,
            &mut y_avx512,
        )
        .unwrap();

    let max_rel_err = |got: &[u16], want: &[f32]| -> f32 {
        got.iter()
            .zip(want.iter())
            .map(|(&g, &w)| (f16_bits_to_f32(g) - w).abs() / w.abs().max(1.0))
            .fold(0.0f32, f32::max)
    };
    assert!(
        max_rel_err(&y_scalar, &expected_m1) < 1e-3,
        "scalar M=1 rel_err={}",
        max_rel_err(&y_scalar, &expected_m1)
    );
    assert!(
        max_rel_err(&y_avx2, &expected_m1) < 1e-3,
        "avx2 M=1 rel_err={}",
        max_rel_err(&y_avx2, &expected_m1)
    );
    assert!(
        max_rel_err(&y_avx512, &expected_m1) < 1e-3,
        "avx512 M=1 rel_err={}",
        max_rel_err(&y_avx512, &expected_m1)
    );
    assert_eq!(y_scalar, y_avx2, "AVX2 must match Scalar bit-exact in FP16");
    assert_eq!(
        y_scalar, y_avx512,
        "AVX-512 must match Scalar bit-exact in FP16"
    );

    // Multi-token grouped M=5 (exercises CNT=4 + CNT=1 tail)
    let groups = [
        Mxfp4Relu2Group {
            expert: e0,
            token_indices: &[0, 1, 2, 3, 4],
            route_weights: &[0.5, 0.7, 0.3, 0.9, 0.2],
        },
        Mxfp4Relu2Group {
            expert: e1,
            token_indices: &[1, 3, 4],
            route_weights: &[0.3, 0.1, 0.8],
        },
    ];
    let mut yg_scalar = vec![0u16; m * latent];
    let mut yg_avx2 = vec![0u16; m * latent];
    let mut yg_avx512 = vec![0u16; m * latent];
    eng_scalar
        .eval_mxfp4_relu2_grouped_f16(
            &x_f16,
            m,
            &groups,
            latent,
            inter,
            clamp_scale,
            &mut yg_scalar,
        )
        .unwrap();
    eng_avx2
        .eval_mxfp4_relu2_grouped_f16(&x_f16, m, &groups, latent, inter, clamp_scale, &mut yg_avx2)
        .unwrap();
    eng_avx512
        .eval_mxfp4_relu2_grouped_f16(
            &x_f16,
            m,
            &groups,
            latent,
            inter,
            clamp_scale,
            &mut yg_avx512,
        )
        .unwrap();

    let max_ulp = |a: &[u16], b: &[u16]| -> u16 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| x.abs_diff(y))
            .max()
            .unwrap_or(0)
    };
    assert!(
        max_ulp(&yg_scalar, &yg_avx2) <= 1,
        "Grouped AVX2 ULP diff={}",
        max_ulp(&yg_scalar, &yg_avx2)
    );
    assert!(
        max_ulp(&yg_scalar, &yg_avx512) <= 1,
        "Grouped AVX-512 ULP diff={}",
        max_ulp(&yg_scalar, &yg_avx512)
    );
    assert_eq!(
        yg_avx2, yg_avx512,
        "Grouped AVX2 and AVX-512 (both FMA) must match bit-exact"
    );
}

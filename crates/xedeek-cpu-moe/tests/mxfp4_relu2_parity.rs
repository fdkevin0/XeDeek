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
    expert: Mxfp4Relu2ExpertView<'_>,
    m: usize,
    latent: usize,
    inter: usize,
    clamp_scale: f32,
) -> Vec<f32> {
    let x_f32: Vec<f32> = x_f16.iter().map(|&h| f16_bits_to_f32(h)).collect();
    let mid_raw = ref_gemm_mxfp4_f32_in(&x_f32, expert.w1_qw, expert.w1_sc, m, inter, latent);
    let mid_f32: Vec<f32> = mid_raw
        .into_iter()
        .map(|v| {
            let y = (clamp_scale * (v / clamp_scale).tanh()).max(0.0);
            y * y
        })
        .collect();
    ref_gemm_mxfp4_f32_in(&mid_f32, expert.w2_qw, expert.w2_sc, m, latent, inter)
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

fn make_test_inputs(m: usize, latent: usize) -> Vec<u16> {
    (0..m * latent)
        .map(|i| f32_to_f16_bits((((i * 37) % 23) as f32 - 11.0) * 0.08))
        .collect()
}

fn eval_m1_isa(
    isa: CpuMoeIsa,
    x_f16: &[u16],
    experts: &[Mxfp4Relu2ExpertView<'_>],
    weights: &[f32],
    (latent, inter, clamp_scale): (usize, usize, f32),
) -> Vec<u16> {
    let eng = CpuMoeEngine::with_isa(2, isa);
    let mut y = vec![0u16; latent];
    eng.eval_mxfp4_relu2_experts_f16(x_f16, experts, weights, latent, inter, clamp_scale, &mut y)
        .unwrap();
    y
}

fn eval_grouped_isa(
    isa: CpuMoeIsa,
    x_f16: &[u16],
    m: usize,
    groups: &[Mxfp4Relu2Group<'_>],
    (latent, inter, clamp_scale): (usize, usize, f32),
) -> Vec<u16> {
    let eng = CpuMoeEngine::with_isa(2, isa);
    let mut y = vec![0u16; m * latent];
    eng.eval_mxfp4_relu2_grouped_f16(x_f16, m, groups, latent, inter, clamp_scale, &mut y)
        .unwrap();
    y
}

fn max_rel_err(got: &[u16], want: &[f32]) -> f32 {
    got.iter()
        .zip(want.iter())
        .map(|(&g, &w)| (f16_bits_to_f32(g) - w).abs() / w.abs().max(1.0))
        .fold(0.0f32, f32::max)
}

fn max_ulp(a: &[u16], b: &[u16]) -> u16 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| x.abs_diff(y))
        .max()
        .unwrap_or(0)
}

fn l2_rel_err_f16(got: &[u16], want: &[u16]) -> f64 {
    let norm_want = want
        .iter()
        .map(|&w| f64::from(f16_bits_to_f32(w)).powi(2))
        .sum::<f64>()
        .sqrt();
    let norm_diff = got
        .iter()
        .zip(want.iter())
        .map(|(&g, &w)| (f64::from(f16_bits_to_f32(g)) - f64::from(f16_bits_to_f32(w))).powi(2))
        .sum::<f64>()
        .sqrt();
    norm_diff / norm_want.max(1e-12)
}

fn cosine_sim_f16(got: &[u16], want: &[u16]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&g, &w) in got.iter().zip(want.iter()) {
        let a = f64::from(f16_bits_to_f32(g));
        let b = f64::from(f16_bits_to_f32(w));
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn assert_mxfp4_bf16_shape_and_cnt_parity(latent: usize, inter: usize, seed: u64) {
    let clamp_scale = 16.0f32;
    let params = (latent, inter, clamp_scale);
    let (e0_w1q, e0_w1s, e0_w2q, e0_w2s) = make_deterministic_expert(seed, latent, inter);
    let e0 = Mxfp4Relu2ExpertView {
        w1_qw: &e0_w1q,
        w1_sc: &e0_w1s,
        w2_qw: &e0_w2q,
        w2_sc: &e0_w2s,
    };
    let x_all = make_test_inputs(5, latent);
    let wts_all = [0.6f32, 0.4, 0.75, 0.5, 0.85];
    let toks_all = [0usize, 1, 2, 3, 4];

    // M=1 reference per token under Avx512Bf16 to verify CNT=1..4 bit-exact decode-vs-verify parity.
    let single_bf16: Vec<Vec<u16>> = (0..4)
        .map(|t| {
            eval_m1_isa(
                CpuMoeIsa::Avx512Bf16,
                &x_all[t * latent..(t + 1) * latent],
                &[e0],
                &[wts_all[t]],
                params,
            )
        })
        .collect();

    for cnt in [1usize, 2, 3, 4, 5] {
        let groups = [Mxfp4Relu2Group {
            expert: e0,
            token_indices: &toks_all[..cnt],
            route_weights: &wts_all[..cnt],
        }];
        let x_slice = &x_all[..cnt * latent];
        let y_scalar = eval_grouped_isa(CpuMoeIsa::Scalar, x_slice, cnt, &groups, params);
        let y_bf16 = eval_grouped_isa(CpuMoeIsa::Avx512Bf16, x_slice, cnt, &groups, params);
        let l2 = l2_rel_err_f16(&y_bf16, &y_scalar);
        let cos = cosine_sim_f16(&y_bf16, &y_scalar);
        assert!(
            l2 < 1e-2,
            "MXFP4 BF16 ({latent}x{inter}, CNT={cnt}) l2_rel={l2:.4e}"
        );
        assert!(
            cos >= 0.9999,
            "MXFP4 BF16 ({latent}x{inter}, CNT={cnt}) cos={cos:.6}"
        );
        for (t, expected_row) in single_bf16.iter().enumerate().take(cnt.min(4)) {
            let row = &y_bf16[t * latent..(t + 1) * latent];
            if xedeek_cpu_moe::cpu_supports_avx512_bf16_moe() {
                assert_eq!(
                    row,
                    expected_row.as_slice(),
                    "MXFP4 BF16 ({latent}x{inter}, CNT={cnt}) row {t} must match M=1 bit-exact"
                );
            } else {
                let ulp = max_ulp(row, expected_row.as_slice());
                assert!(
                    ulp <= 1,
                    "MXFP4 BF16 fallback ({latent}x{inter}, CNT={cnt}) row {t} ulp={ulp}"
                );
            }
        }
    }
}

#[test]
fn mxfp4_relu2_m1_and_grouped_match_reference_across_scalar_avx2_avx512() {
    let (latent, inter, clamp_scale) = (64usize, 128usize, 16.0f32);
    let params = (latent, inter, clamp_scale);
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
    let x_f16 = make_test_inputs(m, latent);

    // Reference M=1 on token 0 with experts [e0, e1], weights [0.6, 0.4]
    let ref_e0_m1 = ref_expert_mxfp4_relu2(&x_f16[..latent], e0, 1, latent, inter, clamp_scale);
    let ref_e1_m1 = ref_expert_mxfp4_relu2(&x_f16[..latent], e1, 1, latent, inter, clamp_scale);
    let expected_m1: Vec<f32> = ref_e0_m1
        .iter()
        .zip(ref_e1_m1.iter())
        .map(|(&a, &b)| 0.6 * a + 0.4 * b)
        .collect();

    let y_scalar = eval_m1_isa(
        CpuMoeIsa::Scalar,
        &x_f16[..latent],
        &[e0, e1],
        &[0.6, 0.4],
        params,
    );
    let y_avx2 = eval_m1_isa(
        CpuMoeIsa::Avx2,
        &x_f16[..latent],
        &[e0, e1],
        &[0.6, 0.4],
        params,
    );
    let y_avx512 = eval_m1_isa(
        CpuMoeIsa::Avx512,
        &x_f16[..latent],
        &[e0, e1],
        &[0.6, 0.4],
        params,
    );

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
    let yg_scalar = eval_grouped_isa(CpuMoeIsa::Scalar, &x_f16, m, &groups, params);
    let yg_avx2 = eval_grouped_isa(CpuMoeIsa::Avx2, &x_f16, m, &groups, params);
    let yg_avx512 = eval_grouped_isa(CpuMoeIsa::Avx512, &x_f16, m, &groups, params);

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

#[test]
fn mxfp4_relu2_avx512bf16_matches_scalar_across_cnt1_to_5_and_boundary_shapes() {
    assert_mxfp4_bf16_shape_and_cnt_parity(64, 64, 11);
    assert_mxfp4_bf16_shape_and_cnt_parity(128, 64, 22);
    assert_mxfp4_bf16_shape_and_cnt_parity(64, 128, 33);
    assert_mxfp4_bf16_shape_and_cnt_parity(192, 320, 44);
}

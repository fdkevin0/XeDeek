//! Tier 1 numerical parity tests for AVX-512F / AVX2 / Scalar FP32 SGEMM kernels.
//!
//! Verifies all ViT shapes (including non-multiple row/col/reduction tails), accumulation modes,
//! bias/no-bias, fused `GeluTanh` epilogue, packed NT, row-major scaled NT, and row-major NN
//! against exact scalar references (`max_abs_err < 1e-4`).

use xedeek_cpu::kernels::sgemm_avx512::{
    sgemm_nn_rowmajor, sgemm_nn_rowmajor_isa, sgemm_nn_scalar, sgemm_nt_packed,
    sgemm_nt_packed_isa, sgemm_nt_rowmajor, sgemm_nt_rowmajor_isa, sgemm_nt_rowmajor_scalar,
    sgemm_nt_scalar, PackedSgemmWeights, SgemmAccum, SgemmEpilogue,
};
use xedeek_cpu::CpuIsa;

fn deterministic_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 40) as f32) * (1.0 / 16_777_216.0);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn assert_nt_packed_parity(
    m: usize,
    n: usize,
    k: usize,
    with_bias: bool,
    accum: SgemmAccum,
    epilogue: SgemmEpilogue,
) {
    let seed = (m as u64)
        .wrapping_mul(131)
        .wrapping_add((n as u64).wrapping_mul(17))
        .wrapping_add(k as u64)
        .wrapping_add(1);
    let a = deterministic_vec(m * k, seed, 0.35);
    let w = deterministic_vec(n * k, seed.wrapping_add(97), 0.35);
    let packed = PackedSgemmWeights::pack(&w, n, k);
    let bias_vec = deterministic_vec(n, seed.wrapping_add(313), 0.5);
    let bias = with_bias.then_some(bias_vec.as_slice());
    let init = deterministic_vec(m * n, seed.wrapping_add(577), 0.25);

    let mut expected = init.clone();
    sgemm_nt_scalar(&a, &packed, m, bias, accum, epilogue, &mut expected);

    for isa in [CpuIsa::Avx512, CpuIsa::Avx2] {
        let mut got = init.clone();
        sgemm_nt_packed_isa(isa, &a, &packed, m, bias, accum, epilogue, &mut got);
        let err = max_abs_diff(&got, &expected);
        assert!(
            err < 1e-4,
            "sgemm_nt_packed parity failed ({isa:?} m={m} n={n} k={k} bias={with_bias} {accum:?} {epilogue:?}): max_abs_err={err}"
        );
    }

    let mut got_auto = init;
    sgemm_nt_packed(&a, &packed, m, bias, accum, epilogue, &mut got_auto);
    let auto_err = max_abs_diff(&got_auto, &expected);
    assert!(
        auto_err < 1e-4,
        "sgemm_nt_packed auto parity failed (m={m} n={n} k={k}): max_abs_err={auto_err}"
    );
}

fn assert_nt_rowmajor_parity(m: usize, n: usize, k: usize, scale: f32) {
    let seed = (m as u64) * 193 + (n as u64) * 29 + k as u64 + 7;
    let a = deterministic_vec(m * k, seed, 0.4);
    let b_t = deterministic_vec(n * k, seed + 53, 0.4);

    let mut expected = vec![-99.0_f32; m * n];
    sgemm_nt_rowmajor_scalar(&a, &b_t, m, n, k, scale, &mut expected);

    for isa in [CpuIsa::Avx512, CpuIsa::Avx2] {
        let mut got = vec![99.0_f32; m * n];
        sgemm_nt_rowmajor_isa(isa, &a, &b_t, m, n, k, scale, &mut got);
        let err = max_abs_diff(&got, &expected);
        assert!(
            err < 1e-4,
            "sgemm_nt_rowmajor parity failed ({isa:?} m={m} n={n} k={k} scale={scale}): max_abs_err={err}"
        );
    }

    let mut got_auto = vec![42.0_f32; m * n];
    sgemm_nt_rowmajor(&a, &b_t, m, n, k, scale, &mut got_auto);
    let auto_err = max_abs_diff(&got_auto, &expected);
    assert!(
        auto_err < 1e-4,
        "sgemm_nt_rowmajor auto parity failed (m={m} n={n} k={k}): max_abs_err={auto_err}"
    );
}

fn assert_nn_rowmajor_parity(m: usize, n: usize, k: usize) {
    let seed = (m as u64) * 211 + (n as u64) * 41 + k as u64 + 13;
    let a = deterministic_vec(m * k, seed, 0.3);
    let b = deterministic_vec(k * n, seed + 71, 0.3);

    let mut expected = vec![-77.0_f32; m * n];
    sgemm_nn_scalar(&a, &b, m, n, k, &mut expected);

    for isa in [CpuIsa::Avx512, CpuIsa::Avx2] {
        let mut got = vec![77.0_f32; m * n];
        sgemm_nn_rowmajor_isa(isa, &a, &b, m, n, k, &mut got);
        let err = max_abs_diff(&got, &expected);
        assert!(
            err < 1e-4,
            "sgemm_nn_rowmajor parity failed ({isa:?} m={m} n={n} k={k}): max_abs_err={err}"
        );
    }

    let mut got_auto = vec![13.0_f32; m * n];
    sgemm_nn_rowmajor(&a, &b, m, n, k, &mut got_auto);
    let auto_err = max_abs_diff(&got_auto, &expected);
    assert!(
        auto_err < 1e-4,
        "sgemm_nn_rowmajor auto parity failed (m={m} n={n} k={k}): max_abs_err={auto_err}"
    );
}

#[test]
fn sgemm_nt_packed_matches_scalar_across_vit_shapes_and_tails() {
    assert_nt_packed_parity(1, 16, 72, true, SgemmAccum::Replace, SgemmEpilogue::None);
    assert_nt_packed_parity(7, 32, 72, false, SgemmAccum::Replace, SgemmEpilogue::None);
    assert_nt_packed_parity(12, 47, 256, true, SgemmAccum::Replace, SgemmEpilogue::None);
    assert_nt_packed_parity(13, 72, 263, true, SgemmAccum::Replace, SgemmEpilogue::None);
    assert_nt_packed_parity(48, 128, 256, true, SgemmAccum::Replace, SgemmEpilogue::None);
    assert_nt_packed_parity(65, 47, 263, false, SgemmAccum::Replace, SgemmEpilogue::None);
    assert_nt_packed_parity(19, 128, 263, true, SgemmAccum::Replace, SgemmEpilogue::None);
}

#[test]
fn sgemm_nt_packed_add_accum_and_fused_gelu_tanh_match_scalar() {
    assert_nt_packed_parity(1, 32, 72, true, SgemmAccum::Add, SgemmEpilogue::None);
    assert_nt_packed_parity(12, 47, 263, false, SgemmAccum::Add, SgemmEpilogue::None);
    assert_nt_packed_parity(48, 128, 256, true, SgemmAccum::Add, SgemmEpilogue::None);
    assert_nt_packed_parity(65, 72, 263, true, SgemmAccum::Add, SgemmEpilogue::None);

    assert_nt_packed_parity(
        1,
        16,
        72,
        true,
        SgemmAccum::Replace,
        SgemmEpilogue::GeluTanh,
    );
    assert_nt_packed_parity(
        7,
        47,
        256,
        true,
        SgemmAccum::Replace,
        SgemmEpilogue::GeluTanh,
    );
    assert_nt_packed_parity(
        13,
        72,
        263,
        false,
        SgemmAccum::Replace,
        SgemmEpilogue::GeluTanh,
    );
    assert_nt_packed_parity(
        48,
        128,
        263,
        true,
        SgemmAccum::Replace,
        SgemmEpilogue::GeluTanh,
    );
    assert_nt_packed_parity(65, 47, 263, true, SgemmAccum::Add, SgemmEpilogue::GeluTanh);
}

#[test]
fn sgemm_nt_rowmajor_attention_qk_matches_scalar() {
    let attn_scale = 1.0_f32 / 72.0_f32.sqrt();
    assert_nt_rowmajor_parity(1, 1, 72, attn_scale);
    assert_nt_rowmajor_parity(7, 16, 72, attn_scale);
    assert_nt_rowmajor_parity(12, 32, 72, attn_scale);
    assert_nt_rowmajor_parity(13, 47, 72, attn_scale);
    assert_nt_rowmajor_parity(48, 48, 72, attn_scale);
    assert_nt_rowmajor_parity(65, 65, 72, attn_scale);
    assert_nt_rowmajor_parity(19, 128, 263, 0.25);
}

#[test]
fn sgemm_nn_rowmajor_attention_pv_matches_scalar() {
    assert_nn_rowmajor_parity(1, 72, 1);
    assert_nn_rowmajor_parity(7, 72, 7);
    assert_nn_rowmajor_parity(12, 72, 12);
    assert_nn_rowmajor_parity(13, 72, 13);
    assert_nn_rowmajor_parity(48, 72, 48);
    assert_nn_rowmajor_parity(65, 72, 65);
    assert_nn_rowmajor_parity(48, 47, 263);
    assert_nn_rowmajor_parity(65, 128, 263);
}

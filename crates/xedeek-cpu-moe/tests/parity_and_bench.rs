//! Parity, unit, and Ryzen 5 7500F DDR5 bandwidth tests for `xedeek-cpu-moe`.

use std::fs::File;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::RwLock;
use std::time::Instant;

static BENCH_GATE: RwLock<()> = RwLock::new(());

use xedeek_core::quant::w3a16::{quantize_pack_w3a16_g64, ref_gemv_w3a16_g64_f16, W3A16G64Spec};
use xedeek_core::quant::w4a16::{quantize_pack_w4a16_g128, ref_gemm_w4a16_g128, W4A16G128Spec};
use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};
use xedeek_cpu_moe::{
    build_physical_first_cpu_order, detect_cpu_topology, inference_active_count,
    is_prewarm_complete, CpuExpertBatchGroup, CpuExpertPrefillGroup, CpuExpertView, CpuMoeEngine,
    CpuMoeError, CpuMoeIsa, InferenceActiveGuard, MoeWeightFormat, ReadOnlyMmap, SpinPool,
};

struct Rng(u64);

impl Rng {
    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        let u = ((self.0 >> 40) as f32) / ((1u32 << 24) as f32);
        lo + u * (hi - lo)
    }

    fn f16_vec(&mut self, len: usize) -> Vec<u16> {
        (0..len)
            .map(|_| f32_to_f16_bits(self.next_f32(-0.2, 0.2)))
            .collect()
    }
}

struct OwnedExpert {
    gu_qw: Vec<u32>,
    gu_sc: Vec<u16>,
    dn_qw: Vec<u32>,
    dn_sc: Vec<u16>,
}

impl OwnedExpert {
    fn view(&self) -> CpuExpertView<'_> {
        CpuExpertView {
            gate_up_qw: &self.gu_qw,
            gate_up_sc: &self.gu_sc,
            down_qw: &self.dn_qw,
            down_sc: &self.dn_sc,
        }
    }
}

fn interleave_gate_up(gate: &[f32], up: &[f32], inter: usize, hidden: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; 2 * inter * hidden];
    for t in 0..(inter / 16) {
        for r in 0..16 {
            let src = (t * 16 + r) * hidden;
            out[(2 * t * 16 + r) * hidden..][..hidden].copy_from_slice(&gate[src..src + hidden]);
            out[((2 * t + 1) * 16 + r) * hidden..][..hidden]
                .copy_from_slice(&up[src..src + hidden]);
        }
    }
    out
}

fn quantize_matrix(fmt: MoeWeightFormat, w: &[f32], n: usize, k: usize) -> (Vec<u32>, Vec<u16>) {
    match fmt {
        MoeWeightFormat::W3A16G64 => {
            let mut qw = vec![0u32; W3A16G64Spec::qweights_u32_count(n, k)];
            let mut sc = vec![0u16; W3A16G64Spec::scales_f16_count(n, k)];
            quantize_pack_w3a16_g64(w, n, k, &mut qw, &mut sc).unwrap();
            (qw, sc)
        }
        MoeWeightFormat::W4A16G128 => quantize_pack_w4a16_g128(w, n, k).unwrap(),
    }
}

fn make_expert(
    rng: &mut Rng,
    gu_fmt: MoeWeightFormat,
    dn_fmt: MoeWeightFormat,
    hidden: usize,
    inter: usize,
) -> OwnedExpert {
    let w_gate: Vec<f32> = (0..inter * hidden)
        .map(|_| rng.next_f32(-0.2, 0.2))
        .collect();
    let w_up: Vec<f32> = (0..inter * hidden)
        .map(|_| rng.next_f32(-0.2, 0.2))
        .collect();
    let w_dn: Vec<f32> = (0..hidden * inter)
        .map(|_| rng.next_f32(-0.2, 0.2))
        .collect();
    let w_gu = interleave_gate_up(&w_gate, &w_up, inter, hidden);
    let (gu_qw, gu_sc) = quantize_matrix(gu_fmt, &w_gu, 2 * inter, hidden);
    let (dn_qw, dn_sc) = quantize_matrix(dn_fmt, &w_dn, hidden, inter);
    OwnedExpert {
        gu_qw,
        gu_sc,
        dn_qw,
        dn_sc,
    }
}

fn ref_linear_m1(
    fmt: MoeWeightFormat,
    x: &[u16],
    qw: &[u32],
    sc: &[u16],
    n: usize,
    k: usize,
) -> Vec<f32> {
    match fmt {
        MoeWeightFormat::W3A16G64 => {
            let mut out = vec![0.0f32; n];
            ref_gemv_w3a16_g64_f16(x, qw, sc, n, k, &mut out).unwrap();
            out
        }
        MoeWeightFormat::W4A16G128 => ref_gemm_w4a16_g128(x, qw, sc, 1, n, k).unwrap(),
    }
}

fn ref_expert_accum(
    gu_fmt: MoeWeightFormat,
    dn_fmt: MoeWeightFormat,
    x_f16: &[u16],
    ex: &OwnedExpert,
    route_weight: f32,
    hidden: usize,
    inter: usize,
    y_accum: &mut [f64],
) {
    let gu_out = ref_linear_m1(gu_fmt, x_f16, &ex.gu_qw, &ex.gu_sc, 2 * inter, hidden);
    let mut mid_f16 = vec![0u16; inter];
    for t in 0..(inter / 16) {
        for r in 0..16 {
            let (g, u) = (
                f64::from(gu_out[(2 * t) * 16 + r]),
                f64::from(gu_out[(2 * t + 1) * 16 + r]),
            );
            mid_f16[t * 16 + r] = f32_to_f16_bits(((g / (1.0 + (-g).exp())) * u) as f32);
        }
    }
    let dn_out = ref_linear_m1(dn_fmt, &mid_f16, &ex.dn_qw, &ex.dn_sc, hidden, inter);
    for (slot, &dv) in y_accum.iter_mut().zip(dn_out.iter()) {
        *slot += f64::from(route_weight) * f64::from(dv);
    }
}

fn ref_batch_groups(
    gu_fmt: MoeWeightFormat,
    dn_fmt: MoeWeightFormat,
    x_f16: &[u16],
    m: usize,
    experts: &[OwnedExpert],
    groups: &[CpuExpertBatchGroup<'_>],
    hidden: usize,
    inter: usize,
) -> Vec<f64> {
    let mut ref_y = vec![0.0f64; m * hidden];
    for (g_idx, grp) in groups.iter().enumerate() {
        for j in 0..grp.num_tokens {
            let tok = grp.token_indices[j];
            ref_expert_accum(
                gu_fmt,
                dn_fmt,
                &x_f16[tok * hidden..(tok + 1) * hidden],
                &experts[g_idx],
                grp.route_weights[j],
                hidden,
                inter,
                &mut ref_y[tok * hidden..(tok + 1) * hidden],
            );
        }
    }
    ref_y
}

fn eval_direct_m1(
    isa: CpuMoeIsa,
    gu_fmt: MoeWeightFormat,
    dn_fmt: MoeWeightFormat,
    x_f32: &[f32],
    x_b: &[f32],
    ex: &OwnedExpert,
    rw: f32,
    h: usize,
    i: usize,
    y: &mut [f32],
) {
    let (mut mid, mut mb) = (vec![0.0f32; i], vec![0.0f32; i / dn_fmt.group_size()]);
    match gu_fmt {
        MoeWeightFormat::W3A16G64 => {
            xedeek_cpu_moe::w3a16_avx512::moe_gate_up_swiglu_w3a16(
                isa,
                x_f32,
                x_b,
                &ex.gu_qw,
                &ex.gu_sc,
                &mut mid,
                0,
                i / 16,
                h,
            );
        }
        MoeWeightFormat::W4A16G128 => {
            xedeek_cpu_moe::w4a16_avx512::moe_gate_up_swiglu_w4a16(
                isa,
                x_f32,
                x_b,
                &ex.gu_qw,
                &ex.gu_sc,
                &mut mid,
                0,
                i / 16,
                h,
            );
        }
    }
    xedeek_cpu_moe::prepare_x_bias_from_f32(isa, dn_fmt, &mid, &mut mb, i);
    match dn_fmt {
        MoeWeightFormat::W3A16G64 => {
            xedeek_cpu_moe::w3a16_avx512::moe_down_w3a16(
                isa,
                &mid,
                &mb,
                &ex.dn_qw,
                &ex.dn_sc,
                y,
                rw,
                false,
                0,
                h / 16,
                i,
            );
        }
        MoeWeightFormat::W4A16G128 => {
            xedeek_cpu_moe::w4a16_avx512::moe_down_w4a16(
                isa,
                &mid,
                &mb,
                &ex.dn_qw,
                &ex.dn_sc,
                y,
                rw,
                false,
                0,
                h / 16,
                i,
            );
        }
    }
}

fn cosine_sim_f64(a: &[f32], b: &[f64]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        dot += xf * y;
        na += xf * xf;
        nb += y * y;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn max_abs_err_f64(a: &[f32], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (f64::from(x) - y).abs())
        .fold(0.0f64, f64::max)
}

fn cosine_sim_f32(a: &[f32], b: &[f32]) -> f64 {
    let b64: Vec<f64> = b.iter().map(|&v| f64::from(v)).collect();
    cosine_sim_f64(a, &b64)
}

fn f16_vec_to_f32(v: &[u16]) -> Vec<f32> {
    v.iter().map(|&h| f16_bits_to_f32(h)).collect()
}

fn run_parity_suite(gu_fmt: MoeWeightFormat, dn_fmt: MoeWeightFormat, seed: u64) {
    let _gate = BENCH_GATE.read().unwrap();
    const H: usize = 2560;
    const I: usize = 640;
    let mut rng = Rng(seed);
    let x_m1 = rng.f16_vec(H);
    let experts: Vec<OwnedExpert> = (0..3)
        .map(|_| make_expert(&mut rng, gu_fmt, dn_fmt, H, I))
        .collect();
    let views: Vec<CpuExpertView<'_>> = experts.iter().map(OwnedExpert::view).collect();
    let wts = [0.48f32, 0.34, 0.18];

    let mut ref_m1 = vec![0.0f64; H];
    for (ex, &w) in experts.iter().zip(wts.iter()) {
        ref_expert_accum(gu_fmt, dn_fmt, &x_m1, ex, w, H, I, &mut ref_m1);
    }
    let (eng_6t, eng_1t) = (CpuMoeEngine::new(6), CpuMoeEngine::new(1));
    let (mut y_6t, mut y_1t, mut y_f16) = (vec![0.0f32; H], vec![0.0f32; H], vec![0u16; H]);
    eng_6t
        .eval_cold_experts_f32(gu_fmt, dn_fmt, &x_m1, &views, &wts, H, I, &mut y_6t)
        .unwrap();
    eng_1t
        .eval_cold_experts_f32(gu_fmt, dn_fmt, &x_m1, &views, &wts, H, I, &mut y_1t)
        .unwrap();
    eng_6t
        .eval_cold_experts_f16(gu_fmt, dn_fmt, &x_m1, &views, &wts, H, I, &mut y_f16)
        .unwrap();
    assert!(cosine_sim_f64(&y_6t, &ref_m1) >= 0.9999999);
    assert!(cosine_sim_f32(&y_6t, &y_1t) >= 0.99999999);
    assert!(cosine_sim_f64(&f16_vec_to_f32(&y_f16), &ref_m1) >= 0.999999);

    // M=4 batch parity
    let x_m4 = rng.f16_vec(4 * H);
    let groups = [
        CpuExpertBatchGroup {
            expert: views[0],
            num_tokens: 4,
            token_indices: [0, 1, 2, 3, 0, 0, 0, 0],
            route_weights: [0.6, 0.45, 0.5, 0.35, 0., 0., 0., 0.],
        },
        CpuExpertBatchGroup {
            expert: views[1],
            num_tokens: 2,
            token_indices: [1, 3, 0, 0, 0, 0, 0, 0],
            route_weights: [0.55, 0.65, 0., 0., 0., 0., 0., 0.],
        },
        CpuExpertBatchGroup {
            expert: views[2],
            num_tokens: 1,
            token_indices: [2, 0, 0, 0, 0, 0, 0, 0],
            route_weights: [0.5, 0., 0., 0., 0., 0., 0., 0.],
        },
    ];
    let ref_m4 = ref_batch_groups(gu_fmt, dn_fmt, &x_m4, 4, &experts, &groups, H, I);
    let (mut y_b_f32, mut y_b_f16) = (vec![0.0f32; 4 * H], vec![0u16; 4 * H]);
    eng_6t
        .eval_cold_experts_batch_f32(gu_fmt, dn_fmt, &x_m4, 4, &groups, H, I, &mut y_b_f32)
        .unwrap();
    eng_6t
        .eval_cold_experts_batch_f16(gu_fmt, dn_fmt, &x_m4, 4, &groups, H, I, &mut y_b_f16)
        .unwrap();
    assert!(cosine_sim_f64(&y_b_f32, &ref_m4) >= 0.9999999);
    assert!(cosine_sim_f64(&f16_vec_to_f32(&y_b_f16), &ref_m4) >= 0.999999);

    // M=12 prefill (>8 tokens per group) parity
    let m12 = 12usize;
    let x_m12 = rng.f16_vec(m12 * H);
    let toks0: Vec<usize> = (0..m12).collect();
    let wts0 = vec![0.4f32; m12];
    let p_groups = [
        CpuExpertPrefillGroup {
            expert: views[0],
            token_indices: &toks0,
            route_weights: &wts0,
        },
        CpuExpertPrefillGroup {
            expert: views[1],
            token_indices: &[0, 3, 6, 9],
            route_weights: &[0.6; 4],
        },
    ];
    let mut ref_m12 = vec![0.0f64; m12 * H];
    for (g_idx, grp) in p_groups.iter().enumerate() {
        for (&tok, &rw) in grp.token_indices.iter().zip(grp.route_weights.iter()) {
            ref_expert_accum(
                gu_fmt,
                dn_fmt,
                &x_m12[tok * H..(tok + 1) * H],
                &experts[g_idx],
                rw,
                H,
                I,
                &mut ref_m12[tok * H..(tok + 1) * H],
            );
        }
    }
    let mut y_p_f32 = vec![0.0f32; m12 * H];
    eng_6t
        .eval_cold_experts_prefill_f32(gu_fmt, dn_fmt, &x_m12, m12, &p_groups, H, I, &mut y_p_f32)
        .unwrap();
    assert!(cosine_sim_f64(&y_p_f32, &ref_m12) >= 0.9999999);
}

#[test]
fn w3a16_g64_parity_h2560_i640() {
    run_parity_suite(MoeWeightFormat::W3A16G64, MoeWeightFormat::W3A16G64, 202631);
}

#[test]
fn w4a16_g128_parity_h2560_i640() {
    run_parity_suite(
        MoeWeightFormat::W4A16G128,
        MoeWeightFormat::W4A16G128,
        202632,
    );
}

#[test]
fn mixed_w3_gu_w4_dn_parity_h2560_i640() {
    run_parity_suite(
        MoeWeightFormat::W3A16G64,
        MoeWeightFormat::W4A16G128,
        202641,
    );
}

#[test]
fn scalar_vs_avx512_direct_kernels_parity() {
    let _gate = BENCH_GATE.read().unwrap();
    const H: usize = 2560;
    const I: usize = 640;
    let mut rng = Rng(991122);
    let x_f16 = rng.f16_vec(H);
    let ex = make_expert(
        &mut rng,
        MoeWeightFormat::W3A16G64,
        MoeWeightFormat::W4A16G128,
        H,
        I,
    );

    let (mut y_avx, mut y_sca) = (vec![0.0f32; H], vec![0.0f32; H]);
    CpuMoeEngine::new(2)
        .eval_cold_experts_f32(
            MoeWeightFormat::W3A16G64,
            MoeWeightFormat::W4A16G128,
            &x_f16,
            &[ex.view()],
            &[0.75],
            H,
            I,
            &mut y_avx,
        )
        .unwrap();
    let (mut x_f32, mut x_b) = (vec![0.0f32; H], vec![0.0f32; H / 64]);
    xedeek_cpu_moe::prepare_x_f32(
        CpuMoeIsa::Scalar,
        MoeWeightFormat::W3A16G64,
        &x_f16,
        &mut x_f32,
        &mut x_b,
        H,
    );
    eval_direct_m1(
        CpuMoeIsa::Scalar,
        MoeWeightFormat::W3A16G64,
        MoeWeightFormat::W4A16G128,
        &x_f32,
        &x_b,
        &ex,
        0.75,
        H,
        I,
        &mut y_sca,
    );
    assert!(cosine_sim_f32(&y_avx, &y_sca) >= 0.9999999);
}

#[test]
fn avx2_m1_and_batch_kernels_parity() {
    if !xedeek_cpu_moe::cpu_supports_avx2_moe() {
        return;
    }
    let _gate = BENCH_GATE.read().unwrap();
    const H: usize = 2560;
    const I: usize = 640;
    let mut rng = Rng(778899);
    for (gu_fmt, dn_fmt) in [
        (MoeWeightFormat::W3A16G64, MoeWeightFormat::W4A16G128),
        (MoeWeightFormat::W4A16G128, MoeWeightFormat::W3A16G64),
    ] {
        let ex = make_expert(&mut rng, gu_fmt, dn_fmt, H, I);
        let x_f16 = rng.f16_vec(7 * H);
        let xg = H / gu_fmt.group_size();
        let mg = I / dn_fmt.group_size();
        let (mut x_f32, mut x_b) = (vec![0.0f32; 7 * H], vec![0.0f32; 7 * xg]);
        for t in 0..7 {
            xedeek_cpu_moe::prepare_x_f32(
                CpuMoeIsa::Avx2,
                gu_fmt,
                &x_f16[t * H..(t + 1) * H],
                &mut x_f32[t * H..(t + 1) * H],
                &mut x_b[t * xg..(t + 1) * xg],
                H,
            );
        }

        // M=1 check
        let (mut y1, mut ref1) = (vec![0.0f32; H], vec![0.0f64; H]);
        eval_direct_m1(
            CpuMoeIsa::Avx2,
            gu_fmt,
            dn_fmt,
            &x_f32[..H],
            &x_b[..xg],
            &ex,
            0.75,
            H,
            I,
            &mut y1,
        );
        ref_expert_accum(gu_fmt, dn_fmt, &x_f16[..H], &ex, 0.75, H, I, &mut ref1);
        assert!(cosine_sim_f64(&y1, &ref1) >= 0.9999999);
        assert!(max_abs_err_f64(&y1, &ref1) <= 1e-5);

        // M=2, 3, 4, 6 (4+2), 7 (4+3) batched checks vs per-token M=1 AVX2 reference
        let xp: Vec<&[f32]> = (0..7).map(|t| &x_f32[t * H..(t + 1) * H]).collect();
        let xbp: Vec<&[f32]> = (0..7).map(|t| &x_b[t * xg..(t + 1) * xg]).collect();
        let mut y_m1_all = vec![0.0f32; 7 * H];
        for t in 0..7 {
            eval_direct_m1(
                CpuMoeIsa::Avx2,
                gu_fmt,
                dn_fmt,
                xp[t],
                xbp[t],
                &ex,
                0.4,
                H,
                I,
                &mut y_m1_all[t * H..(t + 1) * H],
            );
        }
        for m in [2usize, 3, 4, 6, 7] {
            let (mut mid_m, mut mb_m, mut y_m, mut ref_m) = (
                vec![0.0f32; m * I],
                vec![0.0f32; m * mg],
                vec![0.0f32; m * H],
                vec![0.0f64; m * H],
            );
            match gu_fmt {
                MoeWeightFormat::W3A16G64 => {
                    xedeek_cpu_moe::w3a16_avx512::moe_gate_up_swiglu_batch_w3a16(
                        CpuMoeIsa::Avx2,
                        &xp[..m],
                        &xbp[..m],
                        &ex.gu_qw,
                        &ex.gu_sc,
                        &mut mid_m,
                        I,
                        0,
                        I / 16,
                        H,
                    );
                }
                MoeWeightFormat::W4A16G128 => {
                    xedeek_cpu_moe::w4a16_avx512::moe_gate_up_swiglu_batch_w4a16(
                        CpuMoeIsa::Avx2,
                        &xp[..m],
                        &xbp[..m],
                        &ex.gu_qw,
                        &ex.gu_sc,
                        &mut mid_m,
                        I,
                        0,
                        I / 16,
                        H,
                    );
                }
            }
            for t in 0..m {
                xedeek_cpu_moe::prepare_x_bias_from_f32(
                    CpuMoeIsa::Avx2,
                    dn_fmt,
                    &mid_m[t * I..(t + 1) * I],
                    &mut mb_m[t * mg..(t + 1) * mg],
                    I,
                );
            }
            let mp: Vec<&[f32]> = (0..m).map(|t| &mid_m[t * I..(t + 1) * I]).collect();
            let mbp: Vec<&[f32]> = (0..m).map(|t| &mb_m[t * mg..(t + 1) * mg]).collect();
            let (toks, wts): (Vec<usize>, Vec<f32>) = ((0..m).collect(), vec![0.4f32; m]);
            match dn_fmt {
                MoeWeightFormat::W3A16G64 => xedeek_cpu_moe::w3a16_avx512::moe_down_batch_w3a16(
                    CpuMoeIsa::Avx2,
                    &mp,
                    &mbp,
                    &toks,
                    &wts,
                    &ex.dn_qw,
                    &ex.dn_sc,
                    &mut y_m,
                    H,
                    0,
                    H / 16,
                    I,
                ),
                MoeWeightFormat::W4A16G128 => xedeek_cpu_moe::w4a16_avx512::moe_down_batch_w4a16(
                    CpuMoeIsa::Avx2,
                    &mp,
                    &mbp,
                    &toks,
                    &wts,
                    &ex.dn_qw,
                    &ex.dn_sc,
                    &mut y_m,
                    H,
                    0,
                    H / 16,
                    I,
                ),
            }
            for t in 0..m {
                ref_expert_accum(
                    gu_fmt,
                    dn_fmt,
                    &x_f16[t * H..(t + 1) * H],
                    &ex,
                    0.4,
                    H,
                    I,
                    &mut ref_m[t * H..(t + 1) * H],
                );
            }
            let err_vs_m1 = y_m
                .iter()
                .zip(y_m1_all[..m * H].iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            if m == 2 || m == 3 {
                assert_eq!(err_vs_m1, 0.0, "AVX2 M={m} must be bit-identical to M=1");
            }
            assert!(err_vs_m1 <= 1e-5);
            assert!(cosine_sim_f64(&y_m, &ref_m) >= 0.9999999);
            assert!(max_abs_err_f64(&y_m, &ref_m) <= 2.5e-5);
        }
    }
}

#[test]
fn mmap_read_only_and_madvise_checks() {
    let _gate = BENCH_GATE.read().unwrap();
    let path = std::env::temp_dir().join("xedeek_cpu_moe_mmap_test.bin");
    {
        let mut f = File::create(&path).unwrap();
        let bytes: Vec<u8> = (0..4096u32).flat_map(u32::to_le_bytes).collect();
        f.write_all(&bytes).unwrap();
    }
    let map = ReadOnlyMmap::open(&path).unwrap();
    map.advise_hugepage().unwrap();
    map.advise_nohugepage().unwrap();
    map.advise_random().unwrap();
    map.advise_willneed(0, 4096).unwrap();
    let merged = map.merge_page_ranges(vec![(100, 4100), (4200, 8192), (12288, 16384)]);
    assert_eq!(merged, vec![(0, 8192), (12288, 16384)]);
    map.prewarm_ranges_then_advise_random(merged, 2);
    map.prewarm_background_then_advise_random(1);
    assert!(xedeek_cpu_moe::mmap::host_mem_available_bytes().is_some());
    assert_eq!(map.len(), 16384);
    assert!(!map.is_empty());
    assert_eq!(map.slice_u32(0, 4).unwrap(), &[0, 1, 2, 3]);
    assert_eq!(map.slice_u16(0, 2).unwrap(), &[0, 0]);
    assert!(matches!(
        map.slice_u32(1, 1),
        Err(CpuMoeError::MmapMisaligned { .. })
    ));
    assert!(matches!(
        map.slice_u32(16384, 1),
        Err(CpuMoeError::MmapOutOfBounds { .. })
    ));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn prewarm_readiness_and_inference_guard_yielding() {
    let _gate = BENCH_GATE.write().unwrap();
    assert_eq!(inference_active_count(), 0);
    assert!(is_prewarm_complete());

    let g1 = InferenceActiveGuard::acquire();
    assert_eq!(inference_active_count(), 1);
    let g2 = InferenceActiveGuard::acquire();
    assert_eq!(inference_active_count(), 2);
    drop(g2);
    assert_eq!(inference_active_count(), 1);

    let path = std::env::temp_dir().join("xedeek_cpu_moe_prewarm_yield_test.bin");
    File::create(&path)
        .unwrap()
        .write_all(&vec![0x5Au8; 64 * 1024])
        .unwrap();
    let map = ReadOnlyMmap::open(&path).unwrap();
    map.prewarm_background_then_advise_random(2);
    assert!(!is_prewarm_complete());

    drop(g1);
    assert_eq!(inference_active_count(), 0);
    drop(map);
    assert!(is_prewarm_complete());

    let ex = make_expert(
        &mut Rng(12345),
        MoeWeightFormat::W3A16G64,
        MoeWeightFormat::W4A16G128,
        256,
        128,
    );
    let mut y_f32 = vec![0.0f32; 256];
    CpuMoeEngine::new(2)
        .eval_cold_experts_f32(
            MoeWeightFormat::W3A16G64,
            MoeWeightFormat::W4A16G128,
            &vec![0x3C00u16; 256],
            &[ex.view()],
            &[1.0],
            256,
            128,
            &mut y_f32,
        )
        .unwrap();
    assert_eq!(inference_active_count(), 0);
    let _ = std::fs::remove_file(&path);
}

fn check_fused_parity_for_isa(isa: CpuMoeIsa) {
    const H: usize = 2560;
    const I: usize = 640;
    let (gu_fmt, dn_fmt) = (MoeWeightFormat::W3A16G64, MoeWeightFormat::W4A16G128);
    let mut rng = Rng(2026_1203);
    let experts: Vec<OwnedExpert> = (0..9)
        .map(|_| make_expert(&mut rng, gu_fmt, dn_fmt, H, I))
        .collect();
    let views: Vec<CpuExpertView<'_>> = experts.iter().map(OwnedExpert::view).collect();
    let (eng_6t, eng_1t) = (
        CpuMoeEngine::with_isa(6, isa),
        CpuMoeEngine::with_isa(1, isa),
    );

    // M=1
    let x_m1 = rng.f16_vec(H);
    let wts_m1 = [0.22f32, 0.18, 0.14, 0.12, 0.10, 0.09, 0.08, 0.07];
    let mut ref_m1 = vec![0.0f64; H];
    for (ex, &w) in experts[..8].iter().zip(wts_m1.iter()) {
        ref_expert_accum(gu_fmt, dn_fmt, &x_m1, ex, w, H, I, &mut ref_m1);
    }
    let (mut y_m1, mut y_m1_1t) = (vec![0.0f32; H], vec![0.0f32; H]);
    eng_6t
        .eval_cold_experts_f32(gu_fmt, dn_fmt, &x_m1, &views[..8], &wts_m1, H, I, &mut y_m1)
        .unwrap();
    eng_1t
        .eval_cold_experts_f32(
            gu_fmt,
            dn_fmt,
            &x_m1,
            &views[..8],
            &wts_m1,
            H,
            I,
            &mut y_m1_1t,
        )
        .unwrap();
    assert_eq!(
        y_m1, y_m1_1t,
        "{isa:?} M=1 6T fused must be bit-identical to 1T"
    );
    assert!(cosine_sim_f64(&y_m1, &ref_m1) >= 0.9999999 && max_abs_err_f64(&y_m1, &ref_m1) <= 1e-5);

    // M=6 and M=7 batched fused parity
    for (m, cnts, toks, wts) in [
        (
            6usize,
            [6, 5, 4, 3, 2, 2, 1, 1, 1],
            [0, 1, 2, 3, 4, 5, 0, 0],
            [0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.0, 0.0],
        ),
        (
            7usize,
            [7, 6, 5, 4, 3, 2, 2, 1, 1],
            [0, 1, 2, 3, 4, 5, 6, 0],
            [0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.0],
        ),
    ] {
        let x_m = rng.f16_vec(m * H);
        let groups: Vec<CpuExpertBatchGroup<'_>> = (0..9)
            .map(|i| CpuExpertBatchGroup {
                expert: views[i],
                num_tokens: cnts[i],
                token_indices: toks,
                route_weights: wts,
            })
            .collect();
        let ref_m = ref_batch_groups(gu_fmt, dn_fmt, &x_m, m, &experts, &groups, H, I);
        let (mut y_6t, mut y_1t) = (vec![0.0f32; m * H], vec![0.0f32; m * H]);
        eng_6t
            .eval_cold_experts_batch_f32(gu_fmt, dn_fmt, &x_m, m, &groups, H, I, &mut y_6t)
            .unwrap();
        eng_1t
            .eval_cold_experts_batch_f32(gu_fmt, dn_fmt, &x_m, m, &groups, H, I, &mut y_1t)
            .unwrap();
        assert_eq!(
            y_6t, y_1t,
            "{isa:?} M={m} 6T fused must be bit-identical to 1T"
        );
        assert!(
            cosine_sim_f64(&y_6t, &ref_m) >= 0.9999999 && max_abs_err_f64(&y_6t, &ref_m) <= 1e-5
        );
    }
}

#[test]
fn fused_pass1_pass2_parity_m1_m6_m7_avx512_and_avx2() {
    let _gate = BENCH_GATE.read().unwrap();
    if xedeek_cpu_moe::cpu_supports_avx512_moe() {
        check_fused_parity_for_isa(CpuMoeIsa::Avx512);
    }
    if xedeek_cpu_moe::cpu_supports_avx2_moe() {
        check_fused_parity_for_isa(CpuMoeIsa::Avx2);
    }
}

#[test]
fn spin_pool_topology_and_epochs() {
    let _gate = BENCH_GATE.read().unwrap();
    let topo = detect_cpu_topology();
    assert!(topo.physical_cores >= 1);
    assert_ne!(topo.cpu_order, [] as [usize; 0]);
    assert_eq!(build_physical_first_cpu_order(), topo.cpu_order);

    let mut pool = SpinPool::new(4);
    assert_eq!(pool.num_threads(), 4);
    let sum = AtomicUsize::new(0);
    for _ in 0..64 {
        pool.run(|tid, nt| {
            assert_eq!(nt, 4);
            sum.fetch_add(tid + 1, Ordering::Relaxed);
        });
    }
    assert_eq!(sum.load(Ordering::Relaxed), 640);
}

#[test]
fn engine_edge_cases_and_l3_prefetch() {
    let _gate = BENCH_GATE.read().unwrap();
    let eng = CpuMoeEngine::new(2);
    let mut y_f16 = vec![0xFFFFu16; 128];
    eng.eval_cold_experts_f16(
        MoeWeightFormat::W3A16G64,
        MoeWeightFormat::W4A16G128,
        &vec![0x3C00u16; 128],
        &[],
        &[],
        128,
        64,
        &mut y_f16,
    )
    .unwrap();
    assert_eq!(y_f16[0], 0);

    let ex = make_expert(
        &mut Rng(42),
        MoeWeightFormat::W3A16G64,
        MoeWeightFormat::W4A16G128,
        256,
        128,
    );
    let dummy_grp = [CpuExpertBatchGroup {
        expert: ex.view(),
        num_tokens: 1,
        token_indices: [0; 8],
        route_weights: [1.0; 8],
    }];
    let mut y_bad = vec![0.0f32; 9 * 256];
    let err = eng.eval_cold_experts_batch_f32(
        MoeWeightFormat::W3A16G64,
        MoeWeightFormat::W4A16G128,
        &vec![0u16; 9 * 256],
        9,
        &dummy_grp,
        256,
        128,
        &mut y_bad,
    );
    assert!(matches!(err, Err(CpuMoeError::InvalidArgument(_))));

    eng.prefetch_experts_l3(&[ex.view()], None);
    eng.prefetch_experts_l3(&[ex.view()], Some(&AtomicBool::new(true)));
}

#[test]
fn w3gu_w4dn_grouped_9exp_m6_parity_h2560_i640() {
    let _gate = BENCH_GATE.read().unwrap();
    const H: usize = 2560;
    const I: usize = 640;
    let (gu_fmt, dn_fmt) = (MoeWeightFormat::W3A16G64, MoeWeightFormat::W4A16G128);
    let mut rng = Rng(202699);
    let x_m6 = rng.f16_vec(6 * H);
    let experts: Vec<OwnedExpert> = (0..9)
        .map(|_| make_expert(&mut rng, gu_fmt, dn_fmt, H, I))
        .collect();
    let views: Vec<CpuExpertView<'_>> = experts.iter().map(OwnedExpert::view).collect();
    let cnts = [6usize, 5, 4, 3, 2, 2, 1, 1, 1];
    let groups: Vec<CpuExpertBatchGroup<'_>> = (0..9)
        .map(|i| CpuExpertBatchGroup {
            expert: views[i],
            num_tokens: cnts[i],
            token_indices: [0, 1, 2, 3, 4, 5, 0, 0],
            route_weights: [0.35, 0.25, 0.2, 0.15, 0.3, 0.4, 0.0, 0.0],
        })
        .collect();
    let ref_m6 = ref_batch_groups(gu_fmt, dn_fmt, &x_m6, 6, &experts, &groups, H, I);
    let eng_6t = CpuMoeEngine::new(6);
    let (mut y_f32, mut y_f16) = (vec![0.0f32; 6 * H], vec![0u16; 6 * H]);
    eng_6t
        .eval_cold_experts_batch_f32(gu_fmt, dn_fmt, &x_m6, 6, &groups, H, I, &mut y_f32)
        .unwrap();
    eng_6t
        .eval_cold_experts_batch_f16(gu_fmt, dn_fmt, &x_m6, 6, &groups, H, I, &mut y_f16)
        .unwrap();
    assert!(cosine_sim_f64(&y_f32, &ref_m6) >= 0.9999999);
    assert!(cosine_sim_f64(&f16_vec_to_f32(&y_f16), &ref_m6) >= 0.999999);
}

struct ColdBenchPool {
    gu_qw: Vec<u32>,
    gu_sc: Vec<u16>,
    dn_qw: Vec<u32>,
    dn_sc: Vec<u16>,
    gu_qw_cnt: usize,
    gu_sc_cnt: usize,
    dn_qw_cnt: usize,
    dn_sc_cnt: usize,
    bytes_per_expert: usize,
    count: usize,
}

impl ColdBenchPool {
    fn new(count: usize, h: usize, i: usize) -> Self {
        let gu_qw_cnt = W3A16G64Spec::qweights_u32_count(2 * i, h);
        let gu_sc_cnt = W3A16G64Spec::scales_f16_count(2 * i, h);
        let dn_qw_cnt = W4A16G128Spec::qweight_u32_count(h, i);
        let dn_sc_cnt = W4A16G128Spec::scale_f16_count(h, i);
        Self {
            gu_qw: vec![0x55AA_33CCu32; count * gu_qw_cnt],
            gu_sc: vec![f32_to_f16_bits(0.02); count * gu_sc_cnt],
            dn_qw: vec![0x8888_9999u32; count * dn_qw_cnt],
            dn_sc: vec![f32_to_f16_bits(0.02); count * dn_sc_cnt],
            gu_qw_cnt,
            gu_sc_cnt,
            dn_qw_cnt,
            dn_sc_cnt,
            bytes_per_expert: W3A16G64Spec::total_weight_bytes(2 * i, h)
                + W4A16G128Spec::total_weight_bytes(h, i),
            count,
        }
    }

    fn views(&self) -> Vec<CpuExpertView<'_>> {
        (0..self.count)
            .map(|e| CpuExpertView {
                gate_up_qw: &self.gu_qw[e * self.gu_qw_cnt..(e + 1) * self.gu_qw_cnt],
                gate_up_sc: &self.gu_sc[e * self.gu_sc_cnt..(e + 1) * self.gu_sc_cnt],
                down_qw: &self.dn_qw[e * self.dn_qw_cnt..(e + 1) * self.dn_qw_cnt],
                down_sc: &self.dn_sc[e * self.dn_sc_cnt..(e + 1) * self.dn_sc_cnt],
            })
            .collect()
    }
}

#[test]
#[ignore = "DDR5 bandwidth benchmark; run explicitly with --ignored"]
fn bench_mixed_w3_gu_w4_dn_ddr5_7500f() {
    let _gate = BENCH_GATE.write().unwrap();
    const H: usize = 2560;
    const I: usize = 640;
    const NUM_COLD: usize = 8;
    const POOL_EXPERTS: usize = 64;
    const ITERS: usize = 64;

    let pool = ColdBenchPool::new(POOL_EXPERTS, H, I);
    let all_views = pool.views();
    let x_f16 = vec![f32_to_f16_bits(0.125); H];
    let mut y_f16 = vec![0u16; H];
    let weights = vec![1.0f32 / (NUM_COLD as f32); NUM_COLD];
    let eng = CpuMoeEngine::new(0);

    for w in 0..4 {
        let base = (w * NUM_COLD) % POOL_EXPERTS;
        eng.eval_cold_experts_f16(
            MoeWeightFormat::W3A16G64,
            MoeWeightFormat::W4A16G128,
            &x_f16,
            &all_views[base..base + NUM_COLD],
            &weights,
            H,
            I,
            &mut y_f16,
        )
        .unwrap();
    }
    let t0 = Instant::now();
    for it in 0..ITERS {
        let base = (it * NUM_COLD) % POOL_EXPERTS;
        eng.eval_cold_experts_f16(
            MoeWeightFormat::W3A16G64,
            MoeWeightFormat::W4A16G128,
            &x_f16,
            &all_views[base..base + NUM_COLD],
            &weights,
            H,
            I,
            &mut y_f16,
        )
        .unwrap();
    }
    let sec = t0.elapsed().as_secs_f64();
    let gbps = ((ITERS * NUM_COLD * pool.bytes_per_expert) as f64 / 1e9) / sec;
    eprintln!(
        "[BENCH] Mixed W3_GU/W4_DN M=1 ({}T, {}): {gbps:.2} GB/s",
        eng.num_threads(),
        eng.active_isa().name()
    );
    assert!(
        gbps >= 55.0,
        "expected >= 55.0 GB/s on 7500F, got {gbps:.2} GB/s"
    );
}

#[test]
#[ignore = "DDR5 bandwidth benchmark; run explicitly with --ignored"]
fn bench_grouped_m2_to_6_9exp_ddr5_7500f() {
    let _gate = BENCH_GATE.write().unwrap();
    const H: usize = 2560;
    const I: usize = 640;
    const NUM_COLD: usize = 9;
    const POOL_EXPERTS: usize = 64;
    const ITERS: usize = 65;

    let pool = ColdBenchPool::new(POOL_EXPERTS, H, I);
    let all_views = pool.views();
    let schedules: [(usize, [usize; NUM_COLD]); 5] = [
        (2, [2, 2, 1, 1, 1, 1, 1, 1, 1]),
        (3, [3, 2, 2, 1, 1, 1, 1, 1, 1]),
        (4, [3, 2, 2, 2, 1, 1, 1, 1, 1]),
        (5, [4, 3, 2, 2, 1, 1, 1, 1, 1]),
        (6, [5, 3, 3, 2, 2, 1, 1, 1, 1]),
    ];
    let prebuilt: Vec<(usize, Vec<CpuExpertBatchGroup<'_>>)> = (0..ITERS)
        .map(|it| {
            let (m, cnts) = schedules[it % schedules.len()];
            let base = (it * NUM_COLD) % (POOL_EXPERTS - NUM_COLD);
            let grps = (0..NUM_COLD)
                .map(|k| CpuExpertBatchGroup {
                    expert: all_views[base + k],
                    num_tokens: cnts[k],
                    token_indices: [0, 1 % m, 2 % m, 3 % m, 4 % m, 5 % m, 0, 0],
                    route_weights: [0.2; 8],
                })
                .collect();
            (m, grps)
        })
        .collect();

    let x_f16 = vec![f32_to_f16_bits(0.125); 6 * H];
    let mut y_f16 = vec![0u16; 6 * H];
    let eng = CpuMoeEngine::new(6);
    for (m, grps) in prebuilt.iter().take(16) {
        eng.eval_cold_experts_batch_f16(
            MoeWeightFormat::W3A16G64,
            MoeWeightFormat::W4A16G128,
            &x_f16[..m * H],
            *m,
            grps,
            H,
            I,
            &mut y_f16[..m * H],
        )
        .unwrap();
    }
    let t0 = Instant::now();
    for (m, grps) in &prebuilt {
        eng.eval_cold_experts_batch_f16(
            MoeWeightFormat::W3A16G64,
            MoeWeightFormat::W4A16G128,
            &x_f16[..m * H],
            *m,
            grps,
            H,
            I,
            &mut y_f16[..m * H],
        )
        .unwrap();
    }
    let sec = t0.elapsed().as_secs_f64();
    let gbps = ((ITERS * NUM_COLD * pool.bytes_per_expert) as f64 / 1e9) / sec;
    eprintln!(
        "[BENCH] Mixed W3_GU/W4_DN Grouped M=2..6 ({}T, {}): {gbps:.2} GB/s",
        eng.num_threads(),
        eng.active_isa().name()
    );
    assert!(
        gbps >= 55.0,
        "expected >= 55.0 GB/s on 7500F, got {gbps:.2} GB/s"
    );
}

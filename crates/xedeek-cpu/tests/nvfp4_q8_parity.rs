//! Offline parity and Zen 4 Cold-L3 benchmarks for `NVFP4_G16` (AVX512-VBMI+BF16 / AVX-512F /
//! AVX2 / Scalar) and `Q8_0_G128` zero-transpose CPU kernels.

use std::hint::black_box;
use std::time::Instant;

use xedeek_core::quant::nvfp4::{
    interleave_nvfp4_gate_up, quantize_pack_nvfp4_g16, ref_gemm_nvfp4_g16, Nvfp4G16Spec,
};
use xedeek_core::quant::q8::{quantize_pack_q8_g128, ref_gemm_q8_g128, Q8G128Spec};
use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};
use xedeek_cpu::{
    cpu_supports_avx512_bf16_vbmi_moe, CpuExpertBatchGroup, CpuExpertPrefillGroup, CpuExpertView,
    CpuMoeEngine, CpuMoeIsa, MoeWeightFormat, Nvfp4ExpertGroup, Nvfp4ExpertView,
};

fn splitmix(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    let u = ((z ^ (z >> 31)) >> 40) as f32 / ((1u32 << 24) as f32);
    u * 0.4 - 0.2
}

fn rand_f32(seed: &mut u64, n: usize) -> Vec<f32> {
    (0..n).map(|_| splitmix(seed)).collect()
}

fn rand_f16(seed: &mut u64, n: usize) -> Vec<u16> {
    (0..n).map(|_| f32_to_f16_bits(splitmix(seed))).collect()
}

fn check_cos_and_finite(got_f16: &[u16], ref_f64: &[f64], min_cos: f64, label: &str) {
    assert_eq!(got_f16.len(), ref_f64.len(), "{label}: len mismatch");
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&bits, &r) in got_f16.iter().zip(ref_f64.iter()) {
        let g = f64::from(f16_bits_to_f32(bits));
        assert!(g.is_finite(), "{label}: non-finite output 0x{bits:04X}");
        dot += g * r;
        na += g * g;
        nb += r * r;
    }
    let cos = dot / (na.sqrt() * nb.sqrt());
    assert!(
        cos >= min_cos,
        "{label}: cosine similarity {cos:.8} < {min_cos:.8}"
    );
}

struct OwnedNvfp4Expert {
    gu_qw: Vec<u32>,
    gu_sc: Vec<u8>,
    gate_s2: f32,
    up_s2: f32,
    dn_qw: Vec<u32>,
    dn_sc: Vec<u8>,
    down_s2: f32,
}

impl OwnedNvfp4Expert {
    fn build(seed: &mut u64, hidden: usize, inter: usize, scale_mult: f32) -> Self {
        let g_src: Vec<f32> = rand_f32(seed, inter * hidden)
            .into_iter()
            .map(|v| v * scale_mult)
            .collect();
        let u_src: Vec<f32> = rand_f32(seed, inter * hidden)
            .into_iter()
            .map(|v| v * scale_mult)
            .collect();
        let d_src: Vec<f32> = rand_f32(seed, hidden * inter)
            .into_iter()
            .map(|v| v * scale_mult)
            .collect();
        let (g_qw, g_sc, gate_s2) = quantize_pack_nvfp4_g16(&g_src, inter, hidden).unwrap();
        let (u_qw, u_sc, up_s2) = quantize_pack_nvfp4_g16(&u_src, inter, hidden).unwrap();
        let (gu_qw, gu_sc) =
            interleave_nvfp4_gate_up(&g_qw, &g_sc, &u_qw, &u_sc, inter, hidden).unwrap();
        let (dn_qw, dn_sc, down_s2) = quantize_pack_nvfp4_g16(&d_src, hidden, inter).unwrap();
        Self {
            gu_qw,
            gu_sc,
            gate_s2,
            up_s2,
            dn_qw,
            dn_sc,
            down_s2,
        }
    }

    fn view(&self) -> Nvfp4ExpertView<'_> {
        Nvfp4ExpertView {
            gate_up_qw: &self.gu_qw,
            gate_up_sc: &self.gu_sc,
            gate_s2: self.gate_s2,
            up_s2: self.up_s2,
            down_qw: &self.dn_qw,
            down_sc: &self.dn_sc,
            down_s2: self.down_s2,
        }
    }
}

fn ref_nvfp4_groups(
    x_f16: &[u16],
    m: usize,
    experts: &[OwnedNvfp4Expert],
    toks: &[&[usize]],
    wts: &[&[f32]],
    (hidden, inter, gate_cap, up_cap): (usize, usize, f32, f32),
) -> Vec<f64> {
    let tiles = inter / Nvfp4G16Spec::TILE_N;
    let kblks = hidden / Nvfp4G16Spec::K_BLOCK;
    let t_qw = kblks * Nvfp4G16Spec::SUBS_PER_KBLOCK * Nvfp4G16Spec::TILE_N;
    let t_sc = kblks * Nvfp4G16Spec::GROUPS_PER_KBLOCK * Nvfp4G16Spec::TILE_N;
    let mut y_ref = vec![0.0f64; m * hidden];

    for (e, (&tids, &rwts)) in experts.iter().zip(toks.iter().zip(wts.iter())) {
        let mut g_qw = Vec::with_capacity(tiles * t_qw);
        let mut u_qw = Vec::with_capacity(tiles * t_qw);
        let mut g_sc = Vec::with_capacity(tiles * t_sc);
        let mut u_sc = Vec::with_capacity(tiles * t_sc);
        for t in 0..tiles {
            g_qw.extend_from_slice(&e.gu_qw[(2 * t) * t_qw..(2 * t + 1) * t_qw]);
            u_qw.extend_from_slice(&e.gu_qw[(2 * t + 1) * t_qw..(2 * t + 2) * t_qw]);
            g_sc.extend_from_slice(&e.gu_sc[(2 * t) * t_sc..(2 * t + 1) * t_sc]);
            u_sc.extend_from_slice(&e.gu_sc[(2 * t + 1) * t_sc..(2 * t + 2) * t_sc]);
        }
        for (&tok, &rw) in tids.iter().zip(rwts.iter()) {
            let xr = &x_f16[tok * hidden..(tok + 1) * hidden];
            let g = ref_gemm_nvfp4_g16(xr, &g_qw, &g_sc, e.gate_s2, 1, inter, hidden).unwrap();
            let u = ref_gemm_nvfp4_g16(xr, &u_qw, &u_sc, e.up_s2, 1, inter, hidden).unwrap();
            let mid_f16: Vec<u16> = g
                .iter()
                .zip(u.iter())
                .map(|(&gv, &uv)| {
                    let mut gf = f64::from(gv);
                    let mut uf = f64::from(uv);
                    if gate_cap > 0.0 {
                        let c = f64::from(gate_cap);
                        gf = (gf / c).tanh() * c;
                    }
                    if up_cap > 0.0 {
                        let c = f64::from(up_cap);
                        uf = (uf / c).tanh() * c;
                    }
                    f32_to_f16_bits(((gf / (1.0 + (-gf).exp())) * uf) as f32)
                })
                .collect();
            let dn = ref_gemm_nvfp4_g16(&mid_f16, &e.dn_qw, &e.dn_sc, e.down_s2, 1, hidden, inter)
                .unwrap();
            for h in 0..hidden {
                y_ref[tok * hidden + h] += f64::from(rw) * f64::from(dn[h]);
            }
        }
    }
    y_ref
}

fn verify_nvfp4_parity_all_isas(
    m: usize,
    hidden: usize,
    inter: usize,
    caps: (f32, f32),
    seed_val: u64,
) {
    let mut seed = seed_val;
    let experts = [
        OwnedNvfp4Expert::build(&mut seed, hidden, inter, 1.0),
        OwnedNvfp4Expert::build(&mut seed, hidden, inter, 1.2),
    ];
    let x_f16 = rand_f16(&mut seed, m * hidden);
    let toks0: Vec<usize> = (0..m).collect();
    let toks1: Vec<usize> = (0..m).rev().collect();
    let wts0: Vec<f32> = (0..m).map(|i| 0.35 + 0.05 * (i as f32)).collect();
    let wts1: Vec<f32> = (0..m).map(|i| 0.45 - 0.03 * (i as f32)).collect();
    let y_ref = ref_nvfp4_groups(
        &x_f16,
        m,
        &experts,
        &[&toks0, &toks1],
        &[&wts0, &wts1],
        (hidden, inter, caps.0, caps.1),
    );
    let groups = [
        Nvfp4ExpertGroup {
            expert: experts[0].view(),
            token_indices: &toks0,
            route_weights: &wts0,
        },
        Nvfp4ExpertGroup {
            expert: experts[1].view(),
            token_indices: &toks1,
            route_weights: &wts1,
        },
    ];
    for isa in [
        CpuMoeIsa::Scalar,
        CpuMoeIsa::Avx2,
        CpuMoeIsa::Avx512,
        CpuMoeIsa::Avx512Bf16,
    ] {
        let mut y_1t = vec![0u16; m * hidden];
        let mut y_4t = vec![0u16; m * hidden];
        CpuMoeEngine::with_isa(1, isa)
            .eval_nvfp4_grouped_f16(&x_f16, m, &groups, hidden, inter, caps.0, caps.1, &mut y_1t)
            .unwrap();
        CpuMoeEngine::with_isa(4, isa)
            .eval_nvfp4_grouped_f16(&x_f16, m, &groups, hidden, inter, caps.0, caps.1, &mut y_4t)
            .unwrap();
        check_cos_and_finite(
            &y_1t,
            &y_ref,
            0.9999,
            &format!("nvfp4 M={m} H={hidden} I={inter} {isa:?} 1T"),
        );
        check_cos_and_finite(
            &y_4t,
            &y_ref,
            0.9999,
            &format!("nvfp4 M={m} H={hidden} I={inter} {isa:?} 4T"),
        );
    }
}

fn verify_nvfp4_extreme_scales_all_isas() {
    let (h, i) = (128usize, 64usize);
    let mut seed = 0x55aa_1234_u64;
    let x_f16 = rand_f16(&mut seed, 2 * h);

    // Zero global scale -> exact zero across all ISAs.
    let mut zero_ex = OwnedNvfp4Expert::build(&mut seed, h, i, 1.0);
    zero_ex.down_s2 = 0.0;
    let zero_grp = [Nvfp4ExpertGroup {
        expert: zero_ex.view(),
        token_indices: &[0, 1],
        route_weights: &[0.7, 0.3],
    }];

    // Extreme E4M3FN scale bytes: subnormal (0x01), max (0x7E=448), NaN (0x7F/0xFF -> 0), negative (0xB8=-1).
    let mut ext_ex = OwnedNvfp4Expert::build(&mut seed, h, i, 1.0);
    let pattern = [0x00u8, 0x01, 0x07, 0x38, 0x7E, 0x7F, 0xFF, 0xB8];
    for (idx, b) in ext_ex.gu_sc.iter_mut().enumerate() {
        *b = pattern[idx % pattern.len()];
    }
    ext_ex.gate_s2 = 1e-3;
    ext_ex.up_s2 = 1e-3;
    ext_ex.down_s2 = 0.25;
    let ext_ref = ref_nvfp4_groups(
        &x_f16,
        2,
        &[OwnedNvfp4Expert {
            gu_qw: ext_ex.gu_qw.clone(),
            gu_sc: ext_ex.gu_sc.clone(),
            gate_s2: ext_ex.gate_s2,
            up_s2: ext_ex.up_s2,
            dn_qw: ext_ex.dn_qw.clone(),
            dn_sc: ext_ex.dn_sc.clone(),
            down_s2: ext_ex.down_s2,
        }],
        &[&[0, 1]],
        &[&[0.6, 0.4]],
        (h, i, 0.0, 0.0),
    );
    let ext_grp = [Nvfp4ExpertGroup {
        expert: ext_ex.view(),
        token_indices: &[0, 1],
        route_weights: &[0.6, 0.4],
    }];

    for isa in [
        CpuMoeIsa::Scalar,
        CpuMoeIsa::Avx2,
        CpuMoeIsa::Avx512,
        CpuMoeIsa::Avx512Bf16,
    ] {
        let eng = CpuMoeEngine::with_isa(2, isa);
        let mut y_zero = vec![0x3C00u16; 2 * h];
        eng.eval_nvfp4_grouped_f16(&x_f16, 2, &zero_grp, h, i, 0.0, 0.0, &mut y_zero)
            .unwrap();
        assert!(
            y_zero.iter().all(|&b| f16_bits_to_f32(b) == 0.0),
            "zero global_scale produced non-zero on {isa:?}"
        );

        let mut y_ext = vec![0u16; 2 * h];
        eng.eval_nvfp4_grouped_f16(&x_f16, 2, &ext_grp, h, i, 0.0, 0.0, &mut y_ext)
            .unwrap();
        check_cos_and_finite(&y_ext, &ext_ref, 0.9999, &format!("nvfp4 extreme {isa:?}"));
    }
}

fn interleave_rows_16(gate: &[f32], up: &[f32], inter: usize, hidden: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; 2 * inter * hidden];
    for t in 0..(inter / 16) {
        for r in 0..16 {
            let s = (t * 16 + r) * hidden;
            out[(2 * t * 16 + r) * hidden..][..hidden].copy_from_slice(&gate[s..s + hidden]);
            out[((2 * t + 1) * 16 + r) * hidden..][..hidden].copy_from_slice(&up[s..s + hidden]);
        }
    }
    out
}

struct OwnedQ8Expert {
    gu_qw: Vec<u32>,
    gu_sc: Vec<u16>,
    dn_qw: Vec<u32>,
    dn_sc: Vec<u16>,
}

impl OwnedQ8Expert {
    fn view(&self) -> CpuExpertView<'_> {
        CpuExpertView {
            gate_up_qw: &self.gu_qw,
            gate_up_sc: &self.gu_sc,
            down_qw: &self.dn_qw,
            down_sc: &self.dn_sc,
        }
    }
}

fn ref_q8_expert(
    x_f16: &[u16],
    ex: &OwnedQ8Expert,
    toks: &[usize],
    wts: &[f32],
    (m, hidden, inter): (usize, usize, usize),
) -> Vec<f64> {
    let mut y_ref = vec![0.0f64; m * hidden];
    for (&tok, &rw) in toks.iter().zip(wts.iter()) {
        let gu = ref_gemm_q8_g128(
            &x_f16[tok * hidden..(tok + 1) * hidden],
            &ex.gu_qw,
            &ex.gu_sc,
            1,
            2 * inter,
            hidden,
        )
        .unwrap();
        let mut mid = vec![0u16; inter];
        for t in 0..(inter / 16) {
            for r in 0..16 {
                let g = f64::from(gu[(2 * t) * 16 + r]);
                let u = f64::from(gu[(2 * t + 1) * 16 + r]);
                mid[t * 16 + r] = f32_to_f16_bits(((g / (1.0 + (-g).exp())) * u) as f32);
            }
        }
        let dn = ref_gemm_q8_g128(&mid, &ex.dn_qw, &ex.dn_sc, 1, hidden, inter).unwrap();
        for h in 0..hidden {
            y_ref[tok * hidden + h] += f64::from(rw) * f64::from(dn[h]);
        }
    }
    y_ref
}

fn verify_q8_parity_all_isas(m: usize, hidden: usize, inter: usize, seed_val: u64) {
    let mut seed = seed_val;
    let w_gu = interleave_rows_16(
        &rand_f32(&mut seed, inter * hidden),
        &rand_f32(&mut seed, inter * hidden),
        inter,
        hidden,
    );
    let (gu_qw, gu_sc) = quantize_pack_q8_g128(&w_gu, 2 * inter, hidden).unwrap();
    let (dn_qw, dn_sc) =
        quantize_pack_q8_g128(&rand_f32(&mut seed, hidden * inter), hidden, inter).unwrap();
    let ex = OwnedQ8Expert {
        gu_qw,
        gu_sc,
        dn_qw,
        dn_sc,
    };
    let x_f16 = rand_f16(&mut seed, m * hidden);
    let toks: Vec<usize> = (0..m).collect();
    let wts: Vec<f32> = (0..m).map(|i| 0.4 + 0.05 * (i as f32)).collect();
    let y_ref = ref_q8_expert(&x_f16, &ex, &toks, &wts, (m, hidden, inter));

    let (mut ti, mut rw, batch_len) = ([0usize; 8], [0.0f32; 8], m.min(8));
    ti[..batch_len].copy_from_slice(&toks[..batch_len]);
    rw[..batch_len].copy_from_slice(&wts[..batch_len]);
    let batch_grp = [CpuExpertBatchGroup {
        expert: ex.view(),
        num_tokens: batch_len,
        token_indices: ti,
        route_weights: rw,
    }];
    let prefill_grp = [CpuExpertPrefillGroup {
        expert: ex.view(),
        token_indices: &toks,
        route_weights: &wts,
    }];

    for isa in [
        CpuMoeIsa::Scalar,
        CpuMoeIsa::Avx2,
        CpuMoeIsa::Avx512,
        CpuMoeIsa::Avx512Bf16,
    ] {
        let eng = CpuMoeEngine::with_isa(4, isa);
        let mut y_prefill = vec![0u16; m * hidden];
        eng.eval_cold_experts_prefill_f16(
            MoeWeightFormat::Q8G128,
            MoeWeightFormat::Q8G128,
            &x_f16,
            m,
            &prefill_grp,
            hidden,
            inter,
            &mut y_prefill,
        )
        .unwrap();
        check_cos_and_finite(
            &y_prefill,
            &y_ref,
            0.9999,
            &format!("q8 prefill M={m} H={hidden} I={inter} {isa:?}"),
        );
        if m <= 8 {
            let mut y_batch = vec![0u16; m * hidden];
            eng.eval_cold_experts_batch_f16(
                MoeWeightFormat::Q8G128,
                MoeWeightFormat::Q8G128,
                &x_f16,
                m,
                &batch_grp,
                hidden,
                inter,
                &mut y_batch,
            )
            .unwrap();
            check_cos_and_finite(
                &y_batch,
                &y_ref,
                0.9999,
                &format!("q8 batch M={m} H={hidden} I={inter} {isa:?}"),
            );
        }
    }
}

#[test]
fn nvfp4_g16_parity_across_m1_m2_m4_m8_tails_and_softcaps() {
    verify_nvfp4_parity_all_isas(1, 192, 128, (0.0, 0.0), 101);
    verify_nvfp4_parity_all_isas(2, 192, 128, (0.0, 0.0), 102);
    verify_nvfp4_parity_all_isas(4, 192, 128, (7.0, 7.0), 104);
    verify_nvfp4_parity_all_isas(8, 128, 64, (0.0, 0.0), 108);
    // Non-multiple-of-4 batch tail (M=3, M=5)
    verify_nvfp4_parity_all_isas(3, 64, 128, (0.0, 0.0), 103);
    verify_nvfp4_parity_all_isas(5, 128, 64, (0.0, 0.0), 105);
}

#[test]
fn nvfp4_g16_handles_zero_max_subnormal_nan_and_negative_scales() {
    verify_nvfp4_extreme_scales_all_isas();
}

#[test]
fn q8_g128_parity_across_m1_m2_m4_m8_and_non_power_of_two_tiles() {
    verify_q8_parity_all_isas(1, 384, 128, 201);
    verify_q8_parity_all_isas(2, 256, 256, 202);
    verify_q8_parity_all_isas(4, 384, 128, 204);
    verify_q8_parity_all_isas(8, 256, 128, 208);
    verify_q8_parity_all_isas(5, 256, 128, 205);
}

#[test]
fn u16_scale_moe_api_rejects_nvfp4_cleanly() {
    let eng = CpuMoeEngine::with_isa(1, CpuMoeIsa::Scalar);
    let x = vec![0u16; 128];
    let mut y = vec![0u16; 128];
    let dummy = [CpuExpertView {
        gate_up_qw: &[],
        gate_up_sc: &[],
        down_qw: &[],
        down_sc: &[],
    }];
    let res = eng.eval_cold_experts_f16(
        MoeWeightFormat::Nvfp4G16,
        MoeWeightFormat::Nvfp4G16,
        &x,
        &dummy,
        &[1.0],
        128,
        128,
        &mut y,
    );
    assert!(res.is_err());
    assert_eq!(
        MoeWeightFormat::Nvfp4G16.scale_byte_count(64, 128),
        Nvfp4G16Spec::scale_u8_count(64, 128)
    );
    assert_eq!(
        MoeWeightFormat::Q8G128.scale_byte_count(64, 128),
        Q8G128Spec::scale_f16_count(64, 128) * 2
    );
}

fn measure_nvfp4_us(
    pool: &[OwnedNvfp4Expert],
    x_m4: &[u16],
    toks: &[usize],
    wts: &[f32],
    (threads, isa, m, h, i): (usize, CpuMoeIsa, usize, usize, usize),
) -> f64 {
    std::thread::scope(|s| {
        s.spawn(|| {
            let eng = CpuMoeEngine::with_isa(threads, isa);
            let mut y_loc = vec![0u16; m * h];
            let iters = if isa == CpuMoeIsa::Scalar { 6 } else { 40 };
            for ex in pool.iter().take(2) {
                let g = [Nvfp4ExpertGroup {
                    expert: ex.view(),
                    token_indices: toks,
                    route_weights: wts,
                }];
                eng.eval_nvfp4_grouped_f16(&x_m4[..m * h], m, &g, h, i, 0.0, 0.0, &mut y_loc)
                    .unwrap();
            }
            let t0 = Instant::now();
            for k in 0..iters {
                let g = [Nvfp4ExpertGroup {
                    expert: pool[(k + 2) % pool.len()].view(),
                    token_indices: toks,
                    route_weights: wts,
                }];
                eng.eval_nvfp4_grouped_f16(
                    black_box(&x_m4[..m * h]),
                    m,
                    &g,
                    h,
                    i,
                    0.0,
                    0.0,
                    &mut y_loc,
                )
                .unwrap();
            }
            black_box(&y_loc);
            t0.elapsed().as_secs_f64() * 1e6 / (iters as f64)
        })
        .join()
        .unwrap()
    })
}

fn measure_q8_us(
    pool: &[OwnedQ8Expert],
    x_m4: &[u16],
    toks: &[usize],
    wts: &[f32],
    (threads, isa, m, h, i): (usize, CpuMoeIsa, usize, usize, usize),
) -> f64 {
    std::thread::scope(|s| {
        s.spawn(|| {
            let eng = CpuMoeEngine::with_isa(threads, isa);
            let mut y_loc = vec![0u16; m * h];
            let iters = if isa == CpuMoeIsa::Scalar { 6 } else { 40 };
            let (mut ti, mut rw) = ([0usize; 8], [0.0f32; 8]);
            ti[..m].copy_from_slice(toks);
            rw[..m].copy_from_slice(wts);
            for ex in pool.iter().take(2) {
                let g = [CpuExpertBatchGroup {
                    expert: ex.view(),
                    num_tokens: m,
                    token_indices: ti,
                    route_weights: rw,
                }];
                eng.eval_cold_experts_batch_f16(
                    MoeWeightFormat::Q8G128,
                    MoeWeightFormat::Q8G128,
                    &x_m4[..m * h],
                    m,
                    &g,
                    h,
                    i,
                    &mut y_loc,
                )
                .unwrap();
            }
            let t0 = Instant::now();
            for k in 0..iters {
                let g = [CpuExpertBatchGroup {
                    expert: pool[(k + 2) % pool.len()].view(),
                    num_tokens: m,
                    token_indices: ti,
                    route_weights: rw,
                }];
                eng.eval_cold_experts_batch_f16(
                    MoeWeightFormat::Q8G128,
                    MoeWeightFormat::Q8G128,
                    black_box(&x_m4[..m * h]),
                    m,
                    &g,
                    h,
                    i,
                    &mut y_loc,
                )
                .unwrap();
            }
            black_box(&y_loc);
            t0.elapsed().as_secs_f64() * 1e6 / (iters as f64)
        })
        .join()
        .unwrap()
    })
}

/// Cold-L3 Zen 4 microbenchmark comparing `Scalar`, `AVX2`, `AVX-512F`, and `AVX512-VBMI+BF16`
/// on `NVFP4_G16` and `Q8_0_G128` (`1T` and `6T`, `M=1` and `M=4`).
#[test]
#[ignore = "Zen 4 Cold-L3 microbenchmark"]
fn bench_zen4_nvfp4_and_q8_cold_l3() {
    const H: usize = 2048;
    const I: usize = 1024;
    const TARGET_BYTES: usize = 192 * 1024 * 1024;
    let mut seed = 0xfeed_face_u64;

    let nv_bytes_per_ex =
        Nvfp4G16Spec::total_weight_bytes(2 * I, H) + Nvfp4G16Spec::total_weight_bytes(H, I);
    let nv_pool_len = TARGET_BYTES.div_ceil(nv_bytes_per_ex).max(4);
    let nv_base = OwnedNvfp4Expert::build(&mut seed, H, I, 1.0);
    let nv_pool: Vec<OwnedNvfp4Expert> = (0..nv_pool_len)
        .map(|_| OwnedNvfp4Expert {
            gu_qw: nv_base.gu_qw.clone(),
            gu_sc: nv_base.gu_sc.clone(),
            gate_s2: nv_base.gate_s2,
            up_s2: nv_base.up_s2,
            dn_qw: nv_base.dn_qw.clone(),
            dn_sc: nv_base.dn_sc.clone(),
            down_s2: nv_base.down_s2,
        })
        .collect();

    let q8_bytes_per_ex =
        Q8G128Spec::total_weight_bytes(2 * I, H) + Q8G128Spec::total_weight_bytes(H, I);
    let q8_pool_len = TARGET_BYTES.div_ceil(q8_bytes_per_ex).max(4);
    let (q8_gu_qw, q8_gu_sc) =
        quantize_pack_q8_g128(&rand_f32(&mut seed, 2 * I * H), 2 * I, H).unwrap();
    let (q8_dn_qw, q8_dn_sc) = quantize_pack_q8_g128(&rand_f32(&mut seed, H * I), H, I).unwrap();
    let q8_pool: Vec<OwnedQ8Expert> = (0..q8_pool_len)
        .map(|_| OwnedQ8Expert {
            gu_qw: q8_gu_qw.clone(),
            gu_sc: q8_gu_sc.clone(),
            dn_qw: q8_dn_qw.clone(),
            dn_sc: q8_dn_sc.clone(),
        })
        .collect();

    let x_m4 = rand_f16(&mut seed, 4 * H);
    let (toks_m1, toks_m4, wts_m4) = ([0usize], [0usize, 1, 2, 3], [0.25f32; 4]);
    println!(
        "\n=== Zen 4 Cold-L3 Microbench (H={H}, I={I}, avx512_bf16_vbmi={}) ===",
        cpu_supports_avx512_bf16_vbmi_moe()
    );
    println!(
        "{:<10} {:<14} {:>3} {:>3} {:>10} {:>10} {:>10}",
        "Format", "ISA", "T", "M", "us/ex", "GB/s", "GFLOPS"
    );

    let isas = [
        CpuMoeIsa::Scalar,
        CpuMoeIsa::Avx2,
        CpuMoeIsa::Avx512,
        CpuMoeIsa::Avx512Bf16,
    ];
    for threads in [1usize, 6] {
        for m in [1usize, 4] {
            let flops = 2.0 * (m as f64) * (3.0 * (H as f64) * (I as f64));
            let toks: &[usize] = if m == 1 { &toks_m1 } else { &toks_m4 };
            for &isa in &isas {
                let us =
                    measure_nvfp4_us(&nv_pool, &x_m4, toks, &wts_m4[..m], (threads, isa, m, H, I));
                let label = if isa == CpuMoeIsa::Avx512Bf16 {
                    "AVX512-VBMI+BF"
                } else {
                    isa.name()
                };
                println!(
                    "{:<10} {:<14} {:>3} {:>3} {:>10.1} {:>10.2} {:>10.2}",
                    "NVFP4_G16",
                    label,
                    threads,
                    m,
                    us,
                    (nv_bytes_per_ex as f64) / (us * 1e3),
                    flops / (us * 1e3)
                );
            }
            for &isa in &isas {
                let us =
                    measure_q8_us(&q8_pool, &x_m4, toks, &wts_m4[..m], (threads, isa, m, H, I));
                println!(
                    "{:<10} {:<14} {:>3} {:>3} {:>10.1} {:>10.2} {:>10.2}",
                    "Q8_0_G128",
                    isa.name(),
                    threads,
                    m,
                    us,
                    (q8_bytes_per_ex as f64) / (us * 1e3),
                    flops / (us * 1e3)
                );
            }
        }
    }
}

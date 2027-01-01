//! Parity and unit tests for `xedeek-cpu`.

use std::fs::File;
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::RwLock;

static BENCH_GATE: RwLock<()> = RwLock::new(());

use xedeek_core::quant::q8::{quantize_pack_q8_g128, ref_gemm_q8_g128};
use xedeek_core::quant::w3a16::{quantize_pack_w3a16_g64, ref_gemv_w3a16_g64_f16, W3A16G64Spec};
use xedeek_core::quant::w4a16::{quantize_pack_w4a16_g128, ref_gemm_w4a16_g128};
use xedeek_core::quant::w4a16_g32_asym::{quantize_pack_w4a16_g32_asym, ref_gemm_w4a16_g32_asym};
use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};
use xedeek_cpu::{
    CpuExpertBatchGroup, CpuExpertPrefillGroup, CpuExpertView, CpuIsa, CpuMoeEngine, CpuMoeError,
    MoeWeightFormat,
};
use xedeek_sys::mmap::merge_page_ranges_with_len;
use xedeek_sys::{
    build_physical_first_cpu_order, detect_cpu_topology, inference_active_count,
    is_prewarm_complete, InferenceActiveGuard, ReadOnlyMmap, SpinPool, SysError,
};

struct Rng(u64);

impl Rng {
    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        lo + (((self.0 >> 40) as f32) / ((1u32 << 24) as f32)) * (hi - lo)
    }

    fn f16_vec(&mut self, len: usize) -> Vec<u16> {
        (0..len)
            .map(|_| f32_to_f16_bits(self.next_f32(-0.2, 0.2)))
            .collect()
    }

    fn f32_vec(&mut self, len: usize) -> Vec<f32> {
        (0..len).map(|_| self.next_f32(-0.2, 0.2)).collect()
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
            let (mut qw, mut sc) = (
                vec![0u32; W3A16G64Spec::qweights_u32_count(n, k)],
                vec![0u16; W3A16G64Spec::scales_f16_count(n, k)],
            );
            quantize_pack_w3a16_g64(w, n, k, &mut qw, &mut sc).unwrap();
            (qw, sc)
        }
        MoeWeightFormat::W4A16G128 => quantize_pack_w4a16_g128(w, n, k).unwrap(),
        MoeWeightFormat::W4A16G32Asym => quantize_pack_w4a16_g32_asym(w, n, k).unwrap(),
        MoeWeightFormat::Q8G128 => quantize_pack_q8_g128(w, n, k).unwrap(),
        MoeWeightFormat::Mxfp4G32
        | MoeWeightFormat::Nvfp4G16
        | MoeWeightFormat::Mxfp8G32
        | MoeWeightFormat::Fp8E4M3
        | MoeWeightFormat::Iq4Xs
        | MoeWeightFormat::Q3K
        | MoeWeightFormat::Iq3Xxs
        | MoeWeightFormat::Iq3S
        | MoeWeightFormat::Q2K
        | MoeWeightFormat::Q2_0
        | MoeWeightFormat::Iq2Xxs
        | MoeWeightFormat::Iq2Xs
        | MoeWeightFormat::Iq2S => {
            unreachable!("FP4 and low-bit GGUF formats use u8 scales")
        }
    }
}

fn make_expert(
    rng: &mut Rng,
    gu_fmt: MoeWeightFormat,
    dn_fmt: MoeWeightFormat,
    hidden: usize,
    inter: usize,
) -> OwnedExpert {
    let (w_gate, w_up, w_dn) = (
        rng.f32_vec(inter * hidden),
        rng.f32_vec(inter * hidden),
        rng.f32_vec(hidden * inter),
    );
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
        MoeWeightFormat::W4A16G32Asym => ref_gemm_w4a16_g32_asym(x, qw, sc, 1, n, k).unwrap(),
        MoeWeightFormat::Q8G128 => ref_gemm_q8_g128(x, qw, sc, 1, n, k).unwrap(),
        MoeWeightFormat::Mxfp4G32
        | MoeWeightFormat::Nvfp4G16
        | MoeWeightFormat::Mxfp8G32
        | MoeWeightFormat::Fp8E4M3
        | MoeWeightFormat::Iq4Xs
        | MoeWeightFormat::Q3K
        | MoeWeightFormat::Iq3Xxs
        | MoeWeightFormat::Iq3S
        | MoeWeightFormat::Q2K
        | MoeWeightFormat::Q2_0
        | MoeWeightFormat::Iq2Xxs
        | MoeWeightFormat::Iq2Xs
        | MoeWeightFormat::Iq2S => {
            unreachable!("FP4 and low-bit GGUF formats use u8 scales")
        }
    }
}

fn ref_expert_accum(
    (gu_fmt, dn_fmt): (MoeWeightFormat, MoeWeightFormat),
    x_f16: &[u16],
    ex: &OwnedExpert,
    rw: f32,
    (hidden, inter): (usize, usize),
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
        *slot += f64::from(rw) * f64::from(dv);
    }
}

fn ref_batch_groups(
    fmts: (MoeWeightFormat, MoeWeightFormat),
    x_f16: &[u16],
    m: usize,
    experts: &[OwnedExpert],
    groups: &[CpuExpertBatchGroup<'_>],
    (hidden, inter): (usize, usize),
) -> Vec<f64> {
    let mut ref_y = vec![0.0f64; m * hidden];
    for (g_idx, grp) in groups.iter().enumerate() {
        for j in 0..grp.num_tokens {
            let tok = grp.token_indices[j];
            ref_expert_accum(
                fmts,
                &x_f16[tok * hidden..(tok + 1) * hidden],
                &experts[g_idx],
                grp.route_weights[j],
                (hidden, inter),
                &mut ref_y[tok * hidden..(tok + 1) * hidden],
            );
        }
    }
    ref_y
}

fn make_batch_groups<'a>(
    views: &[CpuExpertView<'a>],
    cnts: &[usize],
    token_indices: [usize; 8],
    route_weights: [f32; 8],
) -> Vec<CpuExpertBatchGroup<'a>> {
    cnts.iter()
        .enumerate()
        .map(|(i, &num_tokens)| CpuExpertBatchGroup {
            expert: views[i],
            num_tokens,
            token_indices,
            route_weights,
        })
        .collect()
}

fn assert_decode_rows(isa: CpuIsa, gu: MoeWeightFormat, dn: MoeWeightFormat, seed: u64) {
    const H: usize = 256;
    const I: usize = 128;
    let mut rng = Rng(seed);
    let experts = std::array::from_fn::<_, 3, _>(|_| make_expert(&mut rng, gu, dn, H, I));
    let views = experts.each_ref().map(OwnedExpert::view);
    let x = rng.f16_vec(4 * H);
    let wts = [0.13, 0.15, 0.17, 0.12, 0.0, 0.0, 0.0, 0.0];
    let eng = CpuMoeEngine::with_isa(2, isa);
    let expected = std::array::from_fn::<_, 4, _>(|row| {
        let mut y = [0u16; H];
        eng.eval_cold_experts_f16(
            gu,
            dn,
            &x[row * H..][..H],
            &views,
            &[wts[row]; 3],
            H,
            I,
            &mut y,
        )
        .unwrap();
        y
    });
    // A discarded suffix can hit just the last expert. Its higher visit
    // count must not move it ahead of the others for the accepted rows.
    let verify = |m: usize, kept: usize| {
        let groups = make_batch_groups(&views, &[kept, kept, m], [0, 1, 2, 3, 0, 0, 0, 0], wts);
        let mut y = vec![0u16; m * H];
        eng.eval_cold_experts_batch_f16(gu, dn, &x[..m * H], m, &groups, H, I, &mut y)
            .unwrap();
        assert!(
            y[..kept * H] == *expected[..kept].as_flattened(),
            "{isa:?} {gu:?}/{dn:?} M={m} kept={kept}"
        );
    };
    verify(2, 2);
    verify(3, 3);
    verify(4, 4);
    verify(2, 1);
    verify(3, 2);
    verify(4, 2);
}

#[test]
fn verify_rows_match_decode_when_drafts_share_experts() {
    use MoeWeightFormat::{W4A16G32Asym as W4G32, W3A16G64 as W3, W4A16G128 as W4};
    let _gate = BENCH_GATE.read().unwrap();
    assert_decode_rows(CpuIsa::Avx512Bf16, W4, W4, 32);
    assert_decode_rows(CpuIsa::Avx512Bf16, W3, W3, 38);
    assert_decode_rows(CpuIsa::Avx512Bf16, W3, W4, 32);
    assert_decode_rows(CpuIsa::Avx512Bf16, W4G32, W4G32, 32);
    assert_decode_rows(CpuIsa::Avx512, W4, W4, 32);
    assert_decode_rows(CpuIsa::Avx512, W3, W3, 38);
    assert_decode_rows(CpuIsa::Avx512, W3, W4, 32);
    assert_decode_rows(CpuIsa::Avx2, W3, W4, 61);
    assert_decode_rows(CpuIsa::Scalar, W3, W4, 42);
    assert_decode_rows(CpuIsa::Avx512, W4G32, W4G32, 32);
    assert_decode_rows(CpuIsa::Avx2, W4G32, W4G32, 61);
    assert_decode_rows(CpuIsa::Scalar, W4G32, W4G32, 42);
}

#[test]
fn prefill_preserves_prompt_rounding_for_shared_experts() {
    use MoeWeightFormat::{W3A16G64 as W3, W4A16G128 as W4};
    let _gate = BENCH_GATE.read().unwrap();
    const H: usize = 256;
    const I: usize = 128;
    let mut rng = Rng(9);
    let expert = make_expert(&mut rng, W3, W4, H, I);
    let x = rng.f16_vec(4 * H);
    let groups = [CpuExpertPrefillGroup {
        expert: expert.view(),
        token_indices: &[0, 1, 2, 3],
        route_weights: &[1.0; 4],
    }];
    let prefill = |isa| {
        let mut y = [0u16; 4 * H];
        CpuMoeEngine::with_isa(1, isa)
            .eval_cold_experts_prefill_f16(W3, W4, &x, 4, &groups, H, I, &mut y)
            .unwrap();
        // The prompt path rounds this lane to 0x253d on all three ISAs.
        // Using the decode reduction for AVX2 or AVX-512 yields 0x253c.
        y[2 * H + 16]
    };
    assert_eq!(prefill(CpuIsa::Avx512), 0x253d);
    assert_eq!(prefill(CpuIsa::Avx2), 0x253d);
}

fn min_cosine_sim_for(isa: CpuIsa) -> f64 {
    if isa == CpuIsa::Avx512Bf16 {
        0.99998
    } else {
        0.999999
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
        ref_expert_accum((gu_fmt, dn_fmt), &x_m1, ex, w, (H, I), &mut ref_m1);
    }
    let (eng_6t, eng_1t) = (CpuMoeEngine::new(6), CpuMoeEngine::new(1));
    let (mut y_6t, mut y_1t) = (vec![0u16; H], vec![0u16; H]);
    eng_6t
        .eval_cold_experts_f16(gu_fmt, dn_fmt, &x_m1, &views, &wts, H, I, &mut y_6t)
        .unwrap();
    eng_1t
        .eval_cold_experts_f16(gu_fmt, dn_fmt, &x_m1, &views, &wts, H, I, &mut y_1t)
        .unwrap();
    let min_cos = min_cosine_sim_for(eng_6t.active_isa());
    assert_eq!(y_6t, y_1t);
    assert!(cosine_sim_f64(&f16_vec_to_f32(&y_6t), &ref_m1) >= min_cos);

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
    let ref_m4 = ref_batch_groups((gu_fmt, dn_fmt), &x_m4, 4, &experts, &groups, (H, I));
    let mut y_b_f16 = vec![0u16; 4 * H];
    eng_6t
        .eval_cold_experts_batch_f16(gu_fmt, dn_fmt, &x_m4, 4, &groups, H, I, &mut y_b_f16)
        .unwrap();
    assert!(cosine_sim_f64(&f16_vec_to_f32(&y_b_f16), &ref_m4) >= min_cos);

    // M=12 prefill (>8 tokens per group) parity
    let m12 = 12usize;
    let x_m12 = rng.f16_vec(m12 * H);
    let (toks0, wts0): (Vec<usize>, Vec<f32>) = ((0..m12).collect(), vec![0.4f32; m12]);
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
                (gu_fmt, dn_fmt),
                &x_m12[tok * H..(tok + 1) * H],
                &experts[g_idx],
                rw,
                (H, I),
                &mut ref_m12[tok * H..(tok + 1) * H],
            );
        }
    }
    let mut y_p_f16 = vec![0u16; m12 * H];
    eng_6t
        .eval_cold_experts_prefill_f16(gu_fmt, dn_fmt, &x_m12, m12, &p_groups, H, I, &mut y_p_f16)
        .unwrap();
    assert!(cosine_sim_f64(&f16_vec_to_f32(&y_p_f16), &ref_m12) >= min_cos);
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

fn rel_err_f64(got: &[f32], want: &[f64]) -> f64 {
    let norm_want = want.iter().map(|&v| v * v).sum::<f64>().sqrt();
    let norm_diff = got
        .iter()
        .zip(want.iter())
        .map(|(&g, &w)| (f64::from(g) - w).powi(2))
        .sum::<f64>()
        .sqrt();
    norm_diff / norm_want
}

fn max_f16_ulp_diff(a: &[u16], b: &[u16]) -> u16 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| x.abs_diff(y))
        .max()
        .unwrap_or(0)
}

fn run_w4a16_g32_asym_isa_equivalence() {
    let fmt = MoeWeightFormat::W4A16G32Asym;
    let _gate = BENCH_GATE.read().unwrap();
    const H: usize = 2880;
    const I: usize = 96;
    let mut rng = Rng(202652);
    let x_m1 = rng.f16_vec(H);
    let experts = [
        make_expert(&mut rng, fmt, fmt, H, I),
        make_expert(&mut rng, fmt, fmt, H, I),
    ];
    let views = experts.each_ref().map(OwnedExpert::view);
    let wts = [0.62f32, 0.38];

    let mut ref_m1 = vec![0.0f64; H];
    ref_expert_accum((fmt, fmt), &x_m1, &experts[0], wts[0], (H, I), &mut ref_m1);
    ref_expert_accum((fmt, fmt), &x_m1, &experts[1], wts[1], (H, I), &mut ref_m1);

    let eval_u16 = |isa: CpuIsa, threads: usize| -> Vec<u16> {
        let mut y_f16 = vec![0u16; H];
        CpuMoeEngine::with_isa(threads, isa)
            .eval_cold_experts_f16(fmt, fmt, &x_m1, &views, &wts, H, I, &mut y_f16)
            .unwrap();
        y_f16
    };
    let y_scalar = eval_u16(CpuIsa::Scalar, 1);
    let y_avx2_1t = eval_u16(CpuIsa::Avx2, 1);
    let y_avx2_4t = eval_u16(CpuIsa::Avx2, 4);
    let y_avx512_1t = eval_u16(CpuIsa::Avx512, 1);
    let y_avx512_6t = eval_u16(CpuIsa::Avx512, 6);

    assert_eq!(y_avx2_4t, y_avx2_1t);
    assert_eq!(y_avx512_6t, y_avx512_1t);
    assert!(max_f16_ulp_diff(&y_scalar, &y_avx2_4t) <= 1);
    assert!(max_f16_ulp_diff(&y_scalar, &y_avx512_6t) <= 1);

    let ref_m1_f16: Vec<u16> = ref_m1.iter().map(|&v| f32_to_f16_bits(v as f32)).collect();
    let ref_m1_f16_f64: Vec<f64> = ref_m1_f16
        .iter()
        .map(|&h| f64::from(f16_bits_to_f32(h)))
        .collect();
    for y in [&y_scalar, &y_avx2_4t, &y_avx512_6t] {
        assert!(max_f16_ulp_diff(y, &ref_m1_f16) <= 1);
        let yf = f16_vec_to_f32(y);
        assert!(rel_err_f64(&yf, &ref_m1_f16_f64) < 1e-4);
        assert!(cosine_sim_f64(&yf, &ref_m1) >= 0.999999);
    }
}

#[test]
fn w4a16_g32_asym_parity_and_isa_equivalence_h2880_i640() {
    run_parity_suite(
        MoeWeightFormat::W4A16G32Asym,
        MoeWeightFormat::W4A16G32Asym,
        202651,
    );
    run_w4a16_g32_asym_isa_equivalence();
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
    let merged =
        merge_page_ranges_with_len(vec![(100, 4100), (4200, 8192), (12288, 16384)], map.len());
    assert_eq!(merged, vec![(0, 8192), (12288, 16384)]);
    map.prewarm_ranges_then_advise_random(merged, 2);
    assert!(xedeek_sys::mmap::host_mem_available_bytes().is_some());
    assert_eq!(map.len(), 16384);
    assert!(!map.is_empty());
    assert_eq!(map.slice_u32(0, 4).unwrap(), &[0, 1, 2, 3]);
    assert!(matches!(
        map.slice_u32(1, 1),
        Err(SysError::MmapMisaligned { .. })
    ));
    assert!(matches!(
        map.slice_u32(16384, 1),
        Err(SysError::MmapOutOfBounds { .. })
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
    map.prewarm_ranges_then_advise_random(vec![(0, map.len())], 2);
    assert!(!is_prewarm_complete());

    drop(g1);
    assert_eq!(inference_active_count(), 0);
    drop(map);
    assert!(is_prewarm_complete());

    let (gu_fmt, dn_fmt) = (MoeWeightFormat::W3A16G64, MoeWeightFormat::W4A16G128);
    let ex = make_expert(&mut Rng(12345), gu_fmt, dn_fmt, 256, 128);
    let mut y_f16 = vec![0u16; 256];
    CpuMoeEngine::new(2)
        .eval_cold_experts_f16(
            gu_fmt,
            dn_fmt,
            &vec![0x3C00u16; 256],
            &[ex.view()],
            &[1.0],
            256,
            128,
            &mut y_f16,
        )
        .unwrap();
    assert_eq!(inference_active_count(), 0);
    let _ = std::fs::remove_file(&path);
}

fn check_fused_parity_for_isa(isa: CpuIsa) {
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

    let x_m1 = rng.f16_vec(H);
    let wts_m1 = [0.22f32, 0.18, 0.14, 0.12, 0.10, 0.09, 0.08, 0.07];
    let mut ref_m1 = vec![0.0f64; H];
    for (ex, &w) in experts[..8].iter().zip(wts_m1.iter()) {
        ref_expert_accum((gu_fmt, dn_fmt), &x_m1, ex, w, (H, I), &mut ref_m1);
    }
    let (mut y_m1, mut y_m1_1t) = (vec![0u16; H], vec![0u16; H]);
    eng_6t
        .eval_cold_experts_f16(gu_fmt, dn_fmt, &x_m1, &views[..8], &wts_m1, H, I, &mut y_m1)
        .unwrap();
    eng_1t
        .eval_cold_experts_f16(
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
    let min_cos = min_cosine_sim_for(isa);
    assert!(cosine_sim_f64(&f16_vec_to_f32(&y_m1), &ref_m1) >= min_cos);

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
        let groups = make_batch_groups(&views, &cnts, toks, wts);
        let ref_m = ref_batch_groups((gu_fmt, dn_fmt), &x_m, m, &experts, &groups, (H, I));
        let (mut y_6t, mut y_1t) = (vec![0u16; m * H], vec![0u16; m * H]);
        eng_6t
            .eval_cold_experts_batch_f16(gu_fmt, dn_fmt, &x_m, m, &groups, H, I, &mut y_6t)
            .unwrap();
        eng_1t
            .eval_cold_experts_batch_f16(gu_fmt, dn_fmt, &x_m, m, &groups, H, I, &mut y_1t)
            .unwrap();
        assert_eq!(
            y_6t, y_1t,
            "{isa:?} M={m} 6T fused must be bit-identical to 1T"
        );
        assert!(cosine_sim_f64(&f16_vec_to_f32(&y_6t), &ref_m) >= min_cos);
    }
}

fn check_fused_parity_all_supported_isas() {
    check_fused_parity_for_isa(CpuIsa::Scalar);
    if CpuIsa::supports_avx512_bf16() {
        check_fused_parity_for_isa(CpuIsa::Avx512Bf16);
    }
    if CpuIsa::supports_avx512() {
        check_fused_parity_for_isa(CpuIsa::Avx512);
    }
    if CpuIsa::supports_avx2() {
        check_fused_parity_for_isa(CpuIsa::Avx2);
    }
}

#[test]
fn fused_pass1_pass2_parity_m1_m6_m7_scalar_avx512_and_avx2() {
    let _gate = BENCH_GATE.read().unwrap();
    check_fused_parity_all_supported_isas();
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
    (0..64).for_each(|_| {
        pool.run(|tid, nt| {
            assert_eq!(nt, 4);
            sum.fetch_add(tid + 1, Ordering::Relaxed);
        });
    });
    assert_eq!(sum.load(Ordering::Relaxed), 640);
}

#[test]
fn engine_edge_cases() {
    let _gate = BENCH_GATE.read().unwrap();
    let (gu_fmt, dn_fmt) = (MoeWeightFormat::W3A16G64, MoeWeightFormat::W4A16G128);
    let eng = CpuMoeEngine::new(2);
    let mut y_f16 = vec![0xFFFFu16; 128];
    eng.eval_cold_experts_f16(
        gu_fmt,
        dn_fmt,
        &vec![0x3C00u16; 128],
        &[],
        &[],
        128,
        64,
        &mut y_f16,
    )
    .unwrap();
    assert_eq!(y_f16[0], 0);

    let ex = make_expert(&mut Rng(42), gu_fmt, dn_fmt, 256, 128);
    let dummy_grp = make_batch_groups(&[ex.view()], &[1], [0; 8], [1.0; 8]);
    let mut y_bad = vec![0u16; 9 * 256];
    let err = eng.eval_cold_experts_batch_f16(
        gu_fmt,
        dn_fmt,
        &vec![0u16; 9 * 256],
        9,
        &dummy_grp,
        256,
        128,
        &mut y_bad,
    );
    assert!(matches!(err, Err(CpuMoeError::InvalidArgument(_))));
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
    let groups = make_batch_groups(
        &views,
        &[6, 5, 4, 3, 2, 2, 1, 1, 1],
        [0, 1, 2, 3, 4, 5, 0, 0],
        [0.35, 0.25, 0.2, 0.15, 0.3, 0.4, 0.0, 0.0],
    );
    let ref_m6 = ref_batch_groups((gu_fmt, dn_fmt), &x_m6, 6, &experts, &groups, (H, I));
    let eng_6t = CpuMoeEngine::new(6);
    let mut y_f16 = vec![0u16; 6 * H];
    eng_6t
        .eval_cold_experts_batch_f16(gu_fmt, dn_fmt, &x_m6, 6, &groups, H, I, &mut y_f16)
        .unwrap();
    assert!(
        cosine_sim_f64(&f16_vec_to_f32(&y_f16), &ref_m6) >= min_cosine_sim_for(eng_6t.active_isa())
    );
}

fn assert_bf16_cnt1_to_4_boundary(fmt: MoeWeightFormat, h: usize, inter: usize, seed: u64) {
    let mut rng = Rng(seed);
    let expert = make_expert(&mut rng, fmt, fmt, h, inter);
    let views = [expert.view()];
    let x_all = rng.f16_vec(4 * h);
    let wts = [0.65, 0.45, 0.55, 0.35, 0.0, 0.0, 0.0, 0.0];
    let eng_scalar = CpuMoeEngine::with_isa(2, CpuIsa::Scalar);
    let eng_bf16 = CpuMoeEngine::with_isa(2, CpuIsa::Avx512Bf16);
    for cnt in 1usize..=4 {
        let groups = make_batch_groups(&views, &[cnt], [0, 1, 2, 3, 0, 0, 0, 0], wts);
        let (mut y_scalar, mut y_bf16) = (vec![0u16; cnt * h], vec![0u16; cnt * h]);
        eng_scalar
            .eval_cold_experts_batch_f16(
                fmt,
                fmt,
                &x_all[..cnt * h],
                cnt,
                &groups,
                h,
                inter,
                &mut y_scalar,
            )
            .unwrap();
        eng_bf16
            .eval_cold_experts_batch_f16(
                fmt,
                fmt,
                &x_all[..cnt * h],
                cnt,
                &groups,
                h,
                inter,
                &mut y_bf16,
            )
            .unwrap();
        let ref_f64: Vec<f64> = y_scalar
            .iter()
            .map(|&v| f64::from(f16_bits_to_f32(v)))
            .collect();
        let got_f32 = f16_vec_to_f32(&y_bf16);
        let rel = rel_err_f64(&got_f32, &ref_f64);
        let cos = cosine_sim_f64(&got_f32, &ref_f64);
        assert!(
            rel < 1e-2,
            "{fmt:?} ({h}x{inter}, CNT={cnt}) rel_err={rel:.4e}"
        );
        assert!(
            cos >= 0.9999,
            "{fmt:?} ({h}x{inter}, CNT={cnt}) cos={cos:.6}"
        );
    }
}

#[test]
fn avx512bf16_cnt1_to_4_and_boundary_shapes_match_scalar() {
    let _gate = BENCH_GATE.read().unwrap();
    assert_bf16_cnt1_to_4_boundary(MoeWeightFormat::W4A16G128, 128, 128, 2_026_701);
    assert_bf16_cnt1_to_4_boundary(MoeWeightFormat::W4A16G128, 384, 256, 2_026_702);
    assert_bf16_cnt1_to_4_boundary(MoeWeightFormat::W4A16G32Asym, 32, 32, 2_026_703);
    assert_bf16_cnt1_to_4_boundary(MoeWeightFormat::W4A16G32Asym, 96, 64, 2_026_704);
    assert_bf16_cnt1_to_4_boundary(MoeWeightFormat::W3A16G64, 64, 64, 2_026_705);
    assert_bf16_cnt1_to_4_boundary(MoeWeightFormat::W3A16G64, 192, 128, 2_026_706);
}

//! Offline parity tests and Zen 4 microbenchmarks for single-matrix Dense CPU offload
//! (`W4A16_G128`, `W4A16_G32_ASYM`, `W3A16_G64`, `Q8_0_G128`, `MXFP4_G32`, `NVFP4_G16`,
//! fused `gate_up_swiglu`, `rms_norm`) and Cold-KV FlashDecoding (`Q8_0`, `Q4_0`, `K8V4`)
//! with numerically stable LogSumExp (`LSE`) merge.

use xedeek_core::quant::kv_q4::{KvQ4G32Spec, KvQuantMode};
use xedeek_core::quant::mxfp4::{
    dequantize_unpack_mxfp4_g32, pack_mxfp4_from_hf_blocks, pack_mxfp4_gate_up_from_hf_blocks,
};
use xedeek_core::quant::nvfp4::{
    interleave_nvfp4_gate_up, quantize_pack_nvfp4_g16, ref_gemm_nvfp4_g16,
};
use xedeek_core::quant::q8::{quantize_pack_q8_g128, ref_gemm_q8_g128};
use xedeek_core::quant::w3a16::{quantize_pack_w3a16_g64, ref_gemv_w3a16_g64_f16, W3A16G64Spec};
use xedeek_core::quant::w4a16::{quantize_pack_w4a16_g128, ref_gemm_w4a16_g128};
use xedeek_core::quant::w4a16_g32_asym::{quantize_pack_w4a16_g32_asym, ref_gemm_w4a16_g32_asym};
use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};
use xedeek_cpu::{
    merge_flash_lse, quantize_kv_head_token, rms_norm_f32, rms_norm_rows_f16, Borrowed, CpuIsa,
    CpuMoeEngine, CpuMoeError, KvPageSelection, MoeWeightFormat, PagedKvPagesView, QuantGateUp,
    QuantMatrix, QuantScales, KV_FLASH_PAGE_TOKENS,
};

struct DetGen(u64);

impl DetGen {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let x = ((self.0 >> 18) ^ self.0) >> 27;
        let rot = (self.0 >> 59) as u32;
        (x as u32).rotate_right(rot)
    }

    fn next_scaled(&mut self, radius: f32) -> f32 {
        let u = (self.next_u32() >> 8) as f32 / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * radius
    }

    fn vec_f32(&mut self, len: usize, radius: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_scaled(radius)).collect()
    }

    fn vec_f16(&mut self, len: usize, radius: f32) -> Vec<u16> {
        (0..len)
            .map(|_| f32_to_f16_bits(self.next_scaled(radius)))
            .collect()
    }

    fn vec_u8(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| (self.next_u32() & 0xFF) as u8).collect()
    }
}

struct Metrics {
    cos_sim: f64,
    max_abs_err: f64,
    non_finite: usize,
}

fn measure_vs_f64(got: &[f32], want: &[f64]) -> Metrics {
    assert_eq!(got.len(), want.len(), "output length mismatch");
    let (mut dot, mut ng, mut nw) = (0.0f64, 0.0f64, 0.0f64);
    let (mut max_abs_err, mut non_finite) = (0.0f64, 0usize);
    for (&g, &w) in got.iter().zip(want.iter()) {
        if !g.is_finite() {
            non_finite += 1;
            continue;
        }
        let gf = f64::from(g);
        dot += gf * w;
        ng += gf * gf;
        nw += w * w;
        max_abs_err = max_abs_err.max((gf - w).abs());
    }
    let cos_sim = if ng > 0.0 && nw > 0.0 {
        dot / (ng.sqrt() * nw.sqrt())
    } else {
        0.0
    };
    Metrics {
        cos_sim,
        max_abs_err,
        non_finite,
    }
}

fn assert_cos_finite(got: &[f32], want: &[f64], min_cos: f64, tag: &str) {
    let m = measure_vs_f64(got, want);
    assert_eq!(m.non_finite, 0, "{tag}: encountered non-finite outputs");
    assert!(
        m.cos_sim >= min_cos,
        "{tag}: cos_sim {:.6} < {:.6} (max_abs_err={:.4e})",
        m.cos_sim,
        min_cos,
        m.max_abs_err
    );
}

fn assert_cos_and_abs(got: &[f32], want: &[f64], min_cos: f64, max_err: f64, tag: &str) {
    let m = measure_vs_f64(got, want);
    assert_eq!(m.non_finite, 0, "{tag}: encountered non-finite outputs");
    assert!(
        m.cos_sim >= min_cos,
        "{tag}: cos_sim {:.6} < {:.6} (max_abs_err={:.4e})",
        m.cos_sim,
        min_cos,
        m.max_abs_err
    );
    assert!(
        m.max_abs_err < max_err,
        "{tag}: max_abs_err {:.4e} >= {:.4e}",
        m.max_abs_err,
        max_err
    );
}

fn decode_f16_slice(src: &[u16]) -> Vec<f32> {
    src.iter().map(|&h| f16_bits_to_f32(h)).collect()
}

// ---------------------------------------------------------------------------
// Dense single-matrix linear & gate_up_swiglu + RMSNorm helpers
// ---------------------------------------------------------------------------

enum DenseMatBuf {
    W4A16G128(Vec<u32>, Vec<u16>),
    W4A16G32Asym(Vec<u32>, Vec<u16>),
    W3A16G64(Vec<u32>, Vec<u16>),
    Q8G128(Vec<u32>, Vec<u16>),
    Mxfp4G32(Vec<u32>, Vec<u8>),
    Nvfp4G16(Vec<u32>, Vec<u8>, f32),
}

impl DenseMatBuf {
    fn view(&self) -> QuantMatrix<Borrowed<'_>> {
        match self {
            Self::W4A16G128(qw, sc) => QuantMatrix::new(
                MoeWeightFormat::W4A16G128,
                qw.as_slice(),
                QuantScales::F16(sc.as_slice()),
                1.0,
            ),
            Self::W4A16G32Asym(qw, sc) => QuantMatrix::new(
                MoeWeightFormat::W4A16G32Asym,
                qw.as_slice(),
                QuantScales::F16(sc.as_slice()),
                1.0,
            ),
            Self::W3A16G64(qw, sc) => QuantMatrix::new(
                MoeWeightFormat::W3A16G64,
                qw.as_slice(),
                QuantScales::F16(sc.as_slice()),
                1.0,
            ),
            Self::Q8G128(qw, sc) => QuantMatrix::new(
                MoeWeightFormat::Q8G128,
                qw.as_slice(),
                QuantScales::F16(sc.as_slice()),
                1.0,
            ),
            Self::Mxfp4G32(qw, sc) => QuantMatrix::new(
                MoeWeightFormat::Mxfp4G32,
                qw.as_slice(),
                QuantScales::U8(sc.as_slice()),
                1.0,
            ),
            Self::Nvfp4G16(qw, sc, gs) => QuantMatrix::new(
                MoeWeightFormat::Nvfp4G16,
                qw.as_slice(),
                QuantScales::U8(sc.as_slice()),
                *gs,
            ),
        }
    }

    fn ref_gemm_f64(&self, x_f16: &[u16], m: usize, n: usize, k: usize) -> Vec<f64> {
        match self {
            Self::W4A16G128(qw, sc) => ref_gemm_w4a16_g128(x_f16, qw, sc, m, n, k)
                .unwrap()
                .into_iter()
                .map(f64::from)
                .collect(),
            Self::W4A16G32Asym(qw, sc) => ref_gemm_w4a16_g32_asym(x_f16, qw, sc, m, n, k)
                .unwrap()
                .into_iter()
                .map(f64::from)
                .collect(),
            Self::W3A16G64(qw, sc) => {
                let mut out = Vec::with_capacity(m * n);
                let mut row_buf = vec![0.0f32; n];
                for r in 0..m {
                    ref_gemv_w3a16_g64_f16(&x_f16[r * k..(r + 1) * k], qw, sc, n, k, &mut row_buf)
                        .unwrap();
                    out.extend(row_buf.iter().map(|&v| f64::from(v)));
                }
                out
            }
            Self::Q8G128(qw, sc) => ref_gemm_q8_g128(x_f16, qw, sc, m, n, k)
                .unwrap()
                .into_iter()
                .map(f64::from)
                .collect(),
            Self::Mxfp4G32(qw, sc) => {
                let w = dequantize_unpack_mxfp4_g32(qw, sc, n, k).unwrap();
                ref_f64_matmul_f16_x(x_f16, &w, m, n, k)
            }
            Self::Nvfp4G16(qw, sc, gs) => ref_gemm_nvfp4_g16(x_f16, qw, sc, *gs, m, n, k)
                .unwrap()
                .into_iter()
                .map(f64::from)
                .collect(),
        }
    }
}

fn ref_f64_matmul_f16_x(x_f16: &[u16], w_f32: &[f32], m: usize, n: usize, k: usize) -> Vec<f64> {
    let mut y = vec![0.0f64; m * n];
    for r in 0..m {
        let xr = &x_f16[r * k..(r + 1) * k];
        for c in 0..n {
            let wr = &w_f32[c * k..(c + 1) * k];
            y[r * n + c] = xr
                .iter()
                .zip(wr.iter())
                .map(|(&xh, &wv)| f64::from(f16_bits_to_f32(xh)) * f64::from(wv))
                .sum();
        }
    }
    y
}

fn build_all_six_dense_mats(gen: &mut DetGen, n: usize, k: usize) -> Vec<DenseMatBuf> {
    let w_src = gen.vec_f32(n * k, 0.35);
    let (w4_qw, w4_sc) = quantize_pack_w4a16_g128(&w_src, n, k).unwrap();
    let (asym_qw, asym_sc) = quantize_pack_w4a16_g32_asym(&w_src, n, k).unwrap();
    let (mut w3_qw, mut w3_sc) = (
        vec![0u32; W3A16G64Spec::qweights_u32_count(n, k)],
        vec![0u16; W3A16G64Spec::scales_f16_count(n, k)],
    );
    quantize_pack_w3a16_g64(&w_src, n, k, &mut w3_qw, &mut w3_sc).unwrap();
    let (q8_qw, q8_sc) = quantize_pack_q8_g128(&w_src, n, k).unwrap();

    let mx_b = gen.vec_u8(n * (k / 2));
    let mut mx_s: Vec<u8> = gen
        .vec_u8(n * (k / 32))
        .into_iter()
        .map(|b| 122 + (b % 5))
        .collect();
    mx_s[0] = 0x00;
    mx_s[1] = 0xFF;
    let (mx_qw, mx_sc) = pack_mxfp4_from_hf_blocks(&mx_b, &mx_s, n, k).unwrap();

    let (nv_qw, nv_sc, nv_gs) = quantize_pack_nvfp4_g16(&w_src, n, k).unwrap();

    vec![
        DenseMatBuf::W4A16G128(w4_qw, w4_sc),
        DenseMatBuf::W4A16G32Asym(asym_qw, asym_sc),
        DenseMatBuf::W3A16G64(w3_qw, w3_sc),
        DenseMatBuf::Q8G128(q8_qw, q8_sc),
        DenseMatBuf::Mxfp4G32(mx_qw, mx_sc),
        DenseMatBuf::Nvfp4G16(nv_qw, nv_sc, nv_gs),
    ]
}

fn verify_dense_linear_all_six(n: usize, k: usize) -> usize {
    let mut gen = DetGen(0x2026_0184_0001);
    let mats = build_all_six_dense_mats(&mut gen, n, k);
    let x_all = gen.vec_f16(4 * k, 0.35);
    let isas = [
        CpuIsa::Scalar,
        CpuIsa::Avx2,
        CpuIsa::Avx512,
        CpuIsa::Avx512Bf16,
    ];
    let mut checked = 0usize;
    for isa in isas {
        std::thread::scope(|s| {
            s.spawn(|| {
                let eng = CpuMoeEngine::with_isa(2, isa);
                for m in [1usize, 2, 4] {
                    let xm = &x_all[..m * k];
                    let mut y_f32 = vec![0.0f32; m * n];
                    let mut y_f16 = vec![0u16; m * n];
                    for mat in &mats {
                        let view = mat.view();
                        let ref_y = mat.ref_gemm_f64(xm, m, n, k);
                        let tag = format!("dense {} {:?} M={m}", view.format_name(), isa);
                        eng.dense_linear_f32(view, xm, m, n, k, &mut y_f32).unwrap();
                        assert_cos_finite(&y_f32, &ref_y, 0.9999, &format!("{tag} f32"));
                        eng.dense_linear_f16(view, xm, m, n, k, &mut y_f16).unwrap();
                        assert_cos_finite(
                            &decode_f16_slice(&y_f16),
                            &ref_y,
                            0.9999,
                            &format!("{tag} f16"),
                        );
                        checked += 1;
                    }
                }
            })
            .join()
            .unwrap();
        });
    }
    checked
}

fn tile_interleave_f32_rows(gate: &[f32], up: &[f32], inter: usize, hidden: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; 2 * inter * hidden];
    for t in 0..(inter / 16) {
        let g_src = &gate[t * 16 * hidden..(t + 1) * 16 * hidden];
        let u_src = &up[t * 16 * hidden..(t + 1) * 16 * hidden];
        out[(2 * t) * 16 * hidden..(2 * t + 1) * 16 * hidden].copy_from_slice(g_src);
        out[(2 * t + 1) * 16 * hidden..(2 * t + 2) * 16 * hidden].copy_from_slice(u_src);
    }
    out
}

fn ref_interleaved_swiglu_f64(
    gu: &[f64],
    m: usize,
    inter: usize,
    gate_cap: f32,
    up_cap: f32,
) -> Vec<f64> {
    let two_inter = 2 * inter;
    let mut out = vec![0.0f64; m * inter];
    for r in 0..m {
        let src = &gu[r * two_inter..(r + 1) * two_inter];
        let dst = &mut out[r * inter..(r + 1) * inter];
        for t in 0..(inter / 16) {
            for lane in 0..16 {
                let mut g = src[(2 * t) * 16 + lane];
                let mut u = src[(2 * t + 1) * 16 + lane];
                if gate_cap > 0.0 {
                    let c = f64::from(gate_cap);
                    g = (g / c).tanh() * c;
                }
                if up_cap > 0.0 {
                    let c = f64::from(up_cap);
                    u = (u / c).tanh() * c;
                }
                dst[t * 16 + lane] = (g / (1.0 + (-g).exp())) * u;
            }
        }
    }
    out
}

enum GateUpBuf {
    Standard(MoeWeightFormat, Vec<u32>, Vec<u16>),
    Mxfp4(Vec<u32>, Vec<u8>),
    Nvfp4(Vec<u32>, Vec<u8>, f32, f32),
}

impl GateUpBuf {
    fn view(&self) -> QuantGateUp<Borrowed<'_>> {
        match self {
            Self::Standard(fmt, qw, sc) => QuantGateUp::new(
                *fmt,
                qw.as_slice(),
                QuantScales::F16(sc.as_slice()),
                1.0,
                1.0,
            ),
            Self::Mxfp4(qw, sc) => QuantGateUp::new(
                MoeWeightFormat::Mxfp4G32,
                qw.as_slice(),
                QuantScales::U8(sc.as_slice()),
                1.0,
                1.0,
            ),
            Self::Nvfp4(qw, sc, gs, us) => QuantGateUp::new(
                MoeWeightFormat::Nvfp4G16,
                qw.as_slice(),
                QuantScales::U8(sc.as_slice()),
                *gs,
                *us,
            ),
        }
    }

    fn label(&self) -> &'static str {
        match self {
            Self::Standard(MoeWeightFormat::W4A16G128, _, _) => "W4A16_G128",
            Self::Standard(MoeWeightFormat::Q8G128, _, _) => "Q8_0_G128",
            Self::Standard(_, _, _) => "Standard",
            Self::Mxfp4(_, _) => "MXFP4_G32",
            Self::Nvfp4(_, _, _, _) => "NVFP4_G16",
        }
    }

    fn ref_swiglu_f64(
        &self,
        x_f16: &[u16],
        m: usize,
        inter: usize,
        hidden: usize,
        caps: (f32, f32),
    ) -> Vec<f64> {
        let two_inter = 2 * inter;
        let gu_f64: Vec<f64> = match self {
            Self::Standard(MoeWeightFormat::W4A16G128, qw, sc) => {
                ref_gemm_w4a16_g128(x_f16, qw, sc, m, two_inter, hidden)
                    .unwrap()
                    .into_iter()
                    .map(f64::from)
                    .collect()
            }
            Self::Standard(MoeWeightFormat::Q8G128, qw, sc) => {
                ref_gemm_q8_g128(x_f16, qw, sc, m, two_inter, hidden)
                    .unwrap()
                    .into_iter()
                    .map(f64::from)
                    .collect()
            }
            Self::Mxfp4(qw, sc) => {
                let w = dequantize_unpack_mxfp4_g32(qw, sc, two_inter, hidden).unwrap();
                ref_f64_matmul_f16_x(x_f16, &w, m, two_inter, hidden)
            }
            Self::Nvfp4(qw, sc, gate_s2, up_s2) => {
                let raw = ref_gemm_nvfp4_g16(x_f16, qw, sc, 1.0, m, two_inter, hidden).unwrap();
                let mut scaled = vec![0.0f64; m * two_inter];
                for r in 0..m {
                    for t in 0..(inter / 16) {
                        for lane in 0..16 {
                            let g_idx = r * two_inter + (2 * t) * 16 + lane;
                            let u_idx = r * two_inter + (2 * t + 1) * 16 + lane;
                            scaled[g_idx] = f64::from(raw[g_idx]) * f64::from(*gate_s2);
                            scaled[u_idx] = f64::from(raw[u_idx]) * f64::from(*up_s2);
                        }
                    }
                }
                scaled
            }
            Self::Standard(_, _, _) => unreachable!("unexpected standard format"),
        };
        ref_interleaved_swiglu_f64(&gu_f64, m, inter, caps.0, caps.1)
    }
}

fn build_gate_up_cases(gen: &mut DetGen, inter: usize, hidden: usize) -> Vec<GateUpBuf> {
    let w_gate = gen.vec_f32(inter * hidden, 0.8);
    let w_up = gen.vec_f32(inter * hidden, 1.9);
    let w_gu = tile_interleave_f32_rows(&w_gate, &w_up, inter, hidden);

    let (w4_qw, w4_sc) = quantize_pack_w4a16_g128(&w_gu, 2 * inter, hidden).unwrap();
    let (q8_qw, q8_sc) = quantize_pack_q8_g128(&w_gu, 2 * inter, hidden).unwrap();

    let mx_b = gen.vec_u8(2 * inter * (hidden / 2));
    let mx_s: Vec<u8> = gen
        .vec_u8(2 * inter * (hidden / 32))
        .into_iter()
        .map(|b| 124 + (b % 3))
        .collect();
    let (mx_qw, mx_sc) = pack_mxfp4_gate_up_from_hf_blocks(&mx_b, &mx_s, inter, hidden).unwrap();

    let (g_qw, g_sc, gate_s2) = quantize_pack_nvfp4_g16(&w_gate, inter, hidden).unwrap();
    let (u_qw, u_sc, up_s2) = quantize_pack_nvfp4_g16(&w_up, inter, hidden).unwrap();
    assert!(
        (gate_s2 - up_s2).abs() > 1e-6,
        "test requires distinct gate_s2 ({gate_s2}) and up_s2 ({up_s2})"
    );
    let (nv_qw, nv_sc) =
        interleave_nvfp4_gate_up(&g_qw, &g_sc, &u_qw, &u_sc, inter, hidden).unwrap();

    vec![
        GateUpBuf::Standard(MoeWeightFormat::W4A16G128, w4_qw, w4_sc),
        GateUpBuf::Standard(MoeWeightFormat::Q8G128, q8_qw, q8_sc),
        GateUpBuf::Mxfp4(mx_qw, mx_sc),
        GateUpBuf::Nvfp4(nv_qw, nv_sc, gate_s2, up_s2),
    ]
}

fn verify_dense_gate_up_swiglu(inter: usize, hidden: usize) -> usize {
    let mut gen = DetGen(0x2026_0184_0002);
    let cases = build_gate_up_cases(&mut gen, inter, hidden);
    let x_all = gen.vec_f16(3 * hidden, 1.4);
    let mut checked = 0usize;
    for isa in [CpuIsa::Scalar, CpuIsa::Avx2, CpuIsa::Avx512] {
        std::thread::scope(|s| {
            s.spawn(|| {
                let eng = CpuMoeEngine::with_isa(2, isa);
                for m in [1usize, 3] {
                    let xm = &x_all[..m * hidden];
                    let mut y_f16 = vec![0u16; m * inter];
                    for caps in [(0.0f32, 0.0f32), (7.0f32, 7.0f32)] {
                        for buf in &cases {
                            let ref_y = buf.ref_swiglu_f64(xm, m, inter, hidden, caps);
                            eng.dense_gate_up_swiglu_f16(
                                buf.view(),
                                xm,
                                m,
                                inter,
                                hidden,
                                caps.0,
                                caps.1,
                                &mut y_f16,
                            )
                            .unwrap();
                            let tag = format!(
                                "gate_up_swiglu {} {:?} M={m} cap={}",
                                buf.label(),
                                isa,
                                caps.0
                            );
                            assert_cos_finite(&decode_f16_slice(&y_f16), &ref_y, 0.9999, &tag);
                            checked += 1;
                        }
                    }
                }
            })
            .join()
            .unwrap();
        });
    }
    checked
}

fn ref_rms_norm_f64(x: &[f32], w: &[f32], eps: f32, weight_offset: f32) -> Vec<f64> {
    let mean_sq: f64 =
        x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / (x.len() as f64);
    let inv = 1.0 / (mean_sq + f64::from(eps)).sqrt();
    x.iter()
        .zip(w.iter())
        .map(|(&xv, &wv)| f64::from(xv) * inv * (f64::from(wv) + f64::from(weight_offset)))
        .collect()
}

fn verify_rms_norm_all_isas() -> usize {
    let mut gen = DetGen(0x2026_0184_0003);
    let eps = 1e-6f32;
    let mut checked = 0usize;
    for dim in [15usize, 64, 137] {
        let w = gen.vec_f32(dim, 0.5);
        let x_rows = gen.vec_f32(3 * dim, 2.0);
        let x_f16: Vec<u16> = x_rows.iter().map(|&v| f32_to_f16_bits(v)).collect();
        let x_f16_dec = decode_f16_slice(&x_f16);
        for offset in [0.0f32, 1.0f32] {
            let ref_row0 = ref_rms_norm_f64(&x_rows[..dim], &w, eps, offset);
            let mut ref_rows_f16 = Vec::with_capacity(3 * dim);
            for r in 0..3 {
                ref_rows_f16.extend(ref_rms_norm_f64(
                    &x_f16_dec[r * dim..(r + 1) * dim],
                    &w,
                    eps,
                    offset,
                ));
            }
            for isa in [CpuIsa::Scalar, CpuIsa::Avx2, CpuIsa::Avx512] {
                let mut out_f32 = vec![0.0f32; dim];
                rms_norm_f32(isa, &x_rows[..dim], &w, eps, offset, &mut out_f32).unwrap();
                assert_cos_and_abs(
                    &out_f32,
                    &ref_row0,
                    0.999_999,
                    1e-5,
                    &format!("rms_norm_f32 dim={dim} off={offset} {isa:?}"),
                );

                let mut out_f16 = vec![0u16; 3 * dim];
                rms_norm_rows_f16(isa, &x_f16, &w, 3, dim, eps, offset, &mut out_f16).unwrap();
                assert_cos_and_abs(
                    &decode_f16_slice(&out_f16),
                    &ref_rows_f16,
                    0.9999,
                    5e-3,
                    &format!("rms_norm_rows_f16 dim={dim} off={offset} {isa:?}"),
                );
                checked += 1;
            }
        }
    }
    checked
}

// ---------------------------------------------------------------------------
// Cold-KV FlashDecoding & LSE merge helpers
// ---------------------------------------------------------------------------

struct OwnedPagedKv {
    kv_quant: KvQuantMode,
    num_kv_heads: usize,
    head_dim: usize,
    num_pages: usize,
    k_data: Vec<u8>,
    k_scales: Vec<u16>,
    v_data: Vec<u8>,
    v_scales: Vec<u16>,
    k_deq: Vec<f64>,
    v_deq: Vec<f64>,
}

impl OwnedPagedKv {
    fn view(&self) -> PagedKvPagesView<'_> {
        PagedKvPagesView {
            kv_quant: self.kv_quant,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            num_pages: self.num_pages,
            k_data: &self.k_data,
            k_scales: &self.k_scales,
            v_data: &self.v_data,
            v_scales: &self.v_scales,
        }
    }
}

fn decode_kv_slot_f64(is_q4: bool, head_dim: usize, data: &[u8], scales: &[u16]) -> Vec<f64> {
    let mut out = vec![0.0f64; head_dim];
    if !is_q4 {
        let s = f64::from(f16_bits_to_f32(scales[0]));
        for d in 0..head_dim {
            out[d] = f64::from(data[d] as i8) * s;
        }
        return out;
    }
    for blk in 0..(head_dim / 128) {
        let bytes = &data[blk * 64..(blk + 1) * 64];
        let sz = &scales[blk * 8..(blk + 1) * 8];
        let s: [f64; 4] = std::array::from_fn(|g| f64::from(f16_bits_to_f32(sz[g])));
        let z: [f64; 4] = std::array::from_fn(|g| f64::from(f16_bits_to_f32(sz[4 + g])));
        let dst = &mut out[blk * 128..(blk + 1) * 128];
        for i in 0..32 {
            let (b0, b1) = (bytes[i], bytes[32 + i]);
            dst[i] = f64::from(b0 & 0x0F) * s[0] + z[0];
            dst[32 + i] = f64::from(b1 & 0x0F) * s[1] + z[1];
            dst[64 + i] = f64::from(b0 >> 4) * s[2] + z[2];
            dst[96 + i] = f64::from(b1 >> 4) * s[3] + z[3];
        }
    }
    out
}

fn build_owned_paged_kv(
    gen: &mut DetGen,
    kv_quant: KvQuantMode,
    num_kv_heads: usize,
    head_dim: usize,
    num_pages: usize,
) -> OwnedPagedKv {
    let total_ht = num_pages * num_kv_heads * KV_FLASH_PAGE_TOKENS;
    let k_d_ht = KvQ4G32Spec::k_data_bytes_per_head_token(kv_quant, head_dim);
    let k_s_ht = KvQ4G32Spec::k_scale_halves_per_head_token(kv_quant, head_dim);
    let v_d_ht = KvQ4G32Spec::v_data_bytes_per_head_token(kv_quant, head_dim);
    let v_s_ht = KvQ4G32Spec::v_scale_halves_per_head_token(kv_quant, head_dim);

    let mut k_data = vec![0u8; total_ht * k_d_ht];
    let mut k_scales = vec![0u16; total_ht * k_s_ht];
    let mut v_data = vec![0u8; total_ht * v_d_ht];
    let mut v_scales = vec![0u16; total_ht * v_s_ht];
    let mut k_deq = Vec::with_capacity(total_ht * head_dim);
    let mut v_deq = Vec::with_capacity(total_ht * head_dim);

    for ht in 0..total_ht {
        let kf = gen.vec_f32(head_dim, 1.5);
        let vf = gen.vec_f32(head_dim, 1.5);
        let kd = &mut k_data[ht * k_d_ht..(ht + 1) * k_d_ht];
        let ks = &mut k_scales[ht * k_s_ht..(ht + 1) * k_s_ht];
        let vd = &mut v_data[ht * v_d_ht..(ht + 1) * v_d_ht];
        let vs = &mut v_scales[ht * v_s_ht..(ht + 1) * v_s_ht];
        quantize_kv_head_token(kv_quant.k_is_q4(), &kf, kd, ks).unwrap();
        quantize_kv_head_token(kv_quant.v_is_q4(), &vf, vd, vs).unwrap();
        k_deq.extend(decode_kv_slot_f64(kv_quant.k_is_q4(), head_dim, kd, ks));
        v_deq.extend(decode_kv_slot_f64(kv_quant.v_is_q4(), head_dim, vd, vs));
    }

    OwnedPagedKv {
        kv_quant,
        num_kv_heads,
        head_dim,
        num_pages,
        k_data,
        k_scales,
        v_data,
        v_scales,
        k_deq,
        v_deq,
    }
}

fn ref_fp64_paged_attention(
    q_f32: &[f32],
    num_q_heads: usize,
    scale: f32,
    kv: &OwnedPagedKv,
    pages: &[KvPageSelection],
) -> (Vec<f64>, Vec<f64>) {
    let d = kv.head_dim;
    let gqa = num_q_heads / kv.num_kv_heads;
    let mut o_ref = vec![0.0f64; num_q_heads * d];
    let mut lse_ref = vec![f64::NEG_INFINITY; num_q_heads];

    for qh in 0..num_q_heads {
        let kv_h = qh / gqa;
        let qr = &q_f32[qh * d..(qh + 1) * d];
        let mut logits = Vec::new();
        let mut ht_list = Vec::new();
        for sel in pages {
            let base = (sel.page_id * kv.num_kv_heads + kv_h) * KV_FLASH_PAGE_TOKENS;
            for slot in 0..sel.valid_tokens {
                let ht = base + slot;
                let kv_k = &kv.k_deq[ht * d..(ht + 1) * d];
                let dot: f64 = qr
                    .iter()
                    .zip(kv_k.iter())
                    .map(|(&a, &b)| f64::from(a) * b)
                    .sum();
                logits.push(dot * f64::from(scale));
                ht_list.push(ht);
            }
        }
        if logits.is_empty() {
            continue;
        }
        let m = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut sum_w = 0.0f64;
        let out_row = &mut o_ref[qh * d..(qh + 1) * d];
        for (&s, &ht) in logits.iter().zip(ht_list.iter()) {
            let w = (s - m).exp();
            sum_w += w;
            let kv_v = &kv.v_deq[ht * d..(ht + 1) * d];
            for j in 0..d {
                out_row[j] += w * kv_v[j];
            }
        }
        for v in out_row.iter_mut() {
            *v /= sum_w;
        }
        lse_ref[qh] = m + sum_w.ln();
    }
    (o_ref, lse_ref)
}

fn verify_cold_kv_flash_case(
    kv_quant: KvQuantMode,
    head_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    seed: u64,
) -> usize {
    let mut gen = DetGen(seed);
    let kv = build_owned_paged_kv(&mut gen, kv_quant, num_kv_heads, head_dim, 9);
    let q_f32 = gen.vec_f32(num_q_heads * head_dim, 1.2);
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let all_pages = [
        KvPageSelection::full(5),
        KvPageSelection::partial(8, 0),
        KvPageSelection::full(1),
        KvPageSelection::full(7),
        KvPageSelection::partial(3, 27),
        KvPageSelection::full(0),
        KvPageSelection::full(6),
        KvPageSelection::partial(2, 19),
    ];
    let (hot_pages, cold_pages) = all_pages.split_at(3);
    let (ref_o, ref_lse) = ref_fp64_paged_attention(&q_f32, num_q_heads, scale, &kv, &all_pages);
    let view = kv.view();
    let mut checked = 0usize;

    for threads in [1usize, 6] {
        for isa in [CpuIsa::Scalar, CpuIsa::Avx2, CpuIsa::Avx512] {
            std::thread::scope(|s| {
                s.spawn(|| {
                    let eng = CpuMoeEngine::with_isa(threads, isa);
                    let full = eng
                        .eval_cold_kv_flash_decode(&q_f32, num_q_heads, scale, &view, &all_pages)
                        .unwrap();
                    let tag = format!(
                        "kv_flash {kv_quant} d={head_dim} gqa={} {threads}T {isa:?}",
                        num_q_heads / num_kv_heads
                    );
                    assert_cos_and_abs(&full.o_partial, &ref_o, 0.9999, 2e-3, &tag);
                    assert_cos_and_abs(&full.lse, &ref_lse, 0.9999, 2e-3, &format!("{tag} lse"));

                    let hot = eng
                        .eval_cold_kv_flash_decode(&q_f32, num_q_heads, scale, &view, hot_pages)
                        .unwrap();
                    let cold = eng
                        .eval_cold_kv_flash_decode(&q_f32, num_q_heads, scale, &view, cold_pages)
                        .unwrap();
                    let mut merged_o = vec![0.0f32; num_q_heads * head_dim];
                    let mut merged_lse = vec![0.0f32; num_q_heads];
                    merge_flash_lse(
                        &hot.o_partial,
                        &hot.lse,
                        &cold.o_partial,
                        &cold.lse,
                        head_dim,
                        &mut merged_o,
                        &mut merged_lse,
                    )
                    .unwrap();
                    let mtag = format!("{tag} merged");
                    assert_cos_and_abs(&merged_o, &ref_o, 0.9999, 2e-3, &mtag);
                    assert_cos_and_abs(&merged_lse, &ref_lse, 0.9999, 2e-3, &format!("{mtag} lse"));
                    checked += 1;
                })
                .join()
                .unwrap();
            });
        }
    }
    checked
}

fn verify_cold_kv_flash_matrix() -> usize {
    let cases = [
        (KvQuantMode::Q8_0, 64usize, 2usize, 2usize, 0xA001u64),
        (KvQuantMode::Q8_0, 128, 8, 2, 0xA002),
        (KvQuantMode::Q8_0, 256, 16, 2, 0xA003),
        (KvQuantMode::Q4_0, 128, 2, 2, 0xA004),
        (KvQuantMode::Q4_0, 128, 8, 2, 0xA005),
        (KvQuantMode::Q4_0, 256, 16, 2, 0xA006),
        (KvQuantMode::K8V4, 128, 8, 2, 0xA007),
        (KvQuantMode::K8V4, 256, 16, 2, 0xA008),
    ];
    cases
        .into_iter()
        .map(|(m, d, qh, kvh, seed)| verify_cold_kv_flash_case(m, d, qh, kvh, seed))
        .sum()
}

fn assert_all_bits_eq(got: &[f32], want: &[f32], tag: &str) {
    assert_eq!(got.len(), want.len(), "{tag}: length mismatch");
    for (idx, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{tag}: bit mismatch at {idx} ({g} vs {w})"
        );
    }
}

fn assert_empty_flash_result(res: &xedeek_cpu::ColdKvFlashResult, o_len: usize, h_len: usize) {
    assert_eq!(res.o_partial.len(), o_len);
    assert_eq!(res.lse.len(), h_len);
    assert!(res.o_partial.iter().all(|&v| v.to_bits() == 0));
    assert!(res
        .lse
        .iter()
        .all(|&v| v.is_infinite() && v.is_sign_negative()));
}

// ---------------------------------------------------------------------------
// Offline Tier-1 integration tests
// ---------------------------------------------------------------------------

#[test]
fn dense_linear_all_six_formats_match_fp64_reference() {
    let checked = verify_dense_linear_all_six(64, 256);
    assert_eq!(checked, 6 * 3 * 4);
}

#[test]
fn dense_gate_up_swiglu_and_rms_norm_match_fp64_reference() {
    let gu_checked = verify_dense_gate_up_swiglu(64, 256);
    let rms_checked = verify_rms_norm_all_isas();
    assert_eq!(gu_checked, 3 * 2 * 2 * 4);
    assert_eq!(rms_checked, 3 * 2 * 3);
}

#[test]
fn cold_kv_flash_decode_and_lse_merge_match_fp64_attention() {
    let checked = verify_cold_kv_flash_matrix();
    assert_eq!(checked, 8 * 2 * 3);
}

#[test]
fn cold_kv_flash_empty_selection_and_error_guards() {
    let mut gen = DetGen(0x2026_0184_0004);
    let kv = build_owned_paged_kv(&mut gen, KvQuantMode::K8V4, 2, 128, 2);
    let view = kv.view();
    let q = gen.vec_f32(4 * 128, 1.0);
    let scale = 1.0f32 / 128.0f32.sqrt();
    let eng = CpuMoeEngine::with_isa(1, CpuIsa::Avx512);

    let empty = eng
        .eval_cold_kv_flash_decode(&q, 4, scale, &view, &[])
        .unwrap();
    assert_empty_flash_result(&empty, 4 * 128, 4);

    let skipped = eng
        .eval_cold_kv_flash_decode(
            &q,
            4,
            scale,
            &view,
            &[
                KvPageSelection::partial(0, 0),
                KvPageSelection::partial(99, 0),
            ],
        )
        .unwrap();
    assert_empty_flash_result(&skipped, 4 * 128, 4);

    let live = eng
        .eval_cold_kv_flash_decode(&q, 4, scale, &view, &[KvPageSelection::partial(1, 17)])
        .unwrap();
    let (mut mo, mut ml) = (vec![0.0f32; 4 * 128], vec![0.0f32; 4]);
    merge_flash_lse(
        &empty.o_partial,
        &empty.lse,
        &live.o_partial,
        &live.lse,
        128,
        &mut mo,
        &mut ml,
    )
    .unwrap();
    assert_all_bits_eq(&mo, &live.o_partial, "empty_a_o");
    assert_all_bits_eq(&ml, &live.lse, "empty_a_lse");

    merge_flash_lse(
        &live.o_partial,
        &live.lse,
        &empty.o_partial,
        &empty.lse,
        128,
        &mut mo,
        &mut ml,
    )
    .unwrap();
    assert_all_bits_eq(&mo, &live.o_partial, "empty_b_o");
    assert_all_bits_eq(&ml, &live.lse, "empty_b_lse");

    let oob_err = eng
        .eval_cold_kv_flash_decode(&q, 4, scale, &view, &[KvPageSelection::partial(2, 1)])
        .unwrap_err();
    assert!(matches!(oob_err, CpuMoeError::InvalidArgument(_)));

    let tok_err = eng
        .eval_cold_kv_flash_decode(&q, 4, scale, &view, &[KvPageSelection::partial(0, 65)])
        .unwrap_err();
    assert!(matches!(tok_err, CpuMoeError::InvalidArgument(_)));

    let mut bad_dim_view = view;
    bad_dim_view.head_dim = 96;
    assert!(matches!(
        eng.eval_cold_kv_flash_decode(&q, 4, scale, &bad_dim_view, &[]),
        Err(CpuMoeError::InvalidShape(_))
    ));

    let mut q4_d64 = view;
    q4_d64.kv_quant = KvQuantMode::Q4_0;
    q4_d64.head_dim = 64;
    assert!(matches!(
        eng.eval_cold_kv_flash_decode(&q, 4, scale, &q4_d64, &[]),
        Err(CpuMoeError::InvalidShape(_))
    ));

    let mut k8v4_d64 = view;
    k8v4_d64.head_dim = 64;
    assert!(matches!(
        eng.eval_cold_kv_flash_decode(&q, 4, scale, &k8v4_d64, &[]),
        Err(CpuMoeError::InvalidShape(_))
    ));

    assert!(matches!(
        eng.eval_cold_kv_flash_decode(&q, 3, scale, &view, &[]),
        Err(CpuMoeError::InvalidShape(_))
    ));
    assert!(matches!(
        eng.eval_cold_kv_flash_decode(&q, 4, f32::NAN, &view, &[]),
        Err(CpuMoeError::InvalidArgument(_))
    ));
}

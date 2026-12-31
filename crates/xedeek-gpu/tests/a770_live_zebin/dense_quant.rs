//! Live Intel Arc A770 parity tests (`cos >= 0.99999`) for native `MXFP8_G32`, `Q6_K`, and
//! `Q5_K` dense linear (GEMV `M=1`, Verify `M=4/8`, Prefill `M=16`), `lm_head` (FP32 logits),
//! and fused Gate+Up+SwiGLU kernels.

use half::f16;
use xedeek_core::quant::f32_to_f16_bits;
use xedeek_core::quant::mxfp8::{
    pack_fp8_e4m3_from_raw, pack_mxfp8_g32_from_raw, ref_gemm_fp8_e4m3, ref_gemm_mxfp8_g32,
};
use xedeek_core::quant::q5_k::{pack_q5_k_from_gguf_rows, ref_gemm_q5_k};
use xedeek_core::quant::q6_k::{pack_q6_k_from_gguf_rows, ref_gemm_q6_k};
use xedeek_gpu::{DenseQuantFormat, DenseQuantGateUpArgs, DenseQuantKernels, DenseQuantLinearArgs};

use crate::harness::{assert_parity, f16_bits, f16_vec, silu, GpuTestCtx};

fn make_mxfp8_weights(n: usize, k: usize, seed: usize) -> (Vec<u32>, Vec<u8>) {
    let mut raw_w: Vec<u8> = (0..(n * k))
        .map(|i| {
            let mag = (((i.wrapping_mul(37) + seed * 13 + 5) % 112) as u8) & 0x7F;
            let sign = (((i.wrapping_mul(7) + seed) & 1) as u8) << 7;
            sign | mag
        })
        .collect();
    // Explicitly exercise FP8 E4M3FN subnormals (0x00..=0x07, 0x80..=0x87) and NaN (0x7F, 0xFF).
    let edge_bytes: [u8; 18] = [
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86,
        0x87, 0x7F, 0xFF,
    ];
    for (dst, &src) in raw_w.iter_mut().zip(edge_bytes.iter()) {
        *dst = src;
    }
    let raw_s: Vec<u8> = (0..(n * (k / 32)))
        .map(|i| 120u8 + ((i.wrapping_mul(11) + seed) % 7) as u8)
        .collect();
    pack_mxfp8_g32_from_raw(&raw_w, &raw_s, n, k).unwrap()
}

fn make_q6_k_weights(n: usize, k: usize, seed: usize) -> (Vec<u32>, Vec<u8>) {
    let nb = n * (k / 256);
    let mut raw = vec![0u8; nb * 210];
    for b in 0..nb {
        let blk = &mut raw[b * 210..(b + 1) * 210];
        for (i, byte) in blk[0..192].iter_mut().enumerate() {
            *byte = ((b * 29 + i * 17 + seed * 7) & 0xFF) as u8;
        }
        for (i, byte) in blk[192..208].iter_mut().enumerate() {
            *byte = ((((b * 13 + i * 5 + seed) % 41) as i8) - 20) as u8;
        }
        let d = f32_to_f16_bits(0.002 * (1.0 + ((b + seed) % 5) as f32));
        blk[208..210].copy_from_slice(&d.to_le_bytes());
    }
    pack_q6_k_from_gguf_rows(&raw, n, k).unwrap()
}

fn make_q5_k_weights(n: usize, k: usize, seed: usize) -> (Vec<u32>, Vec<u8>) {
    let nb = n * (k / 256);
    let mut raw = vec![0u8; nb * 176];
    for b in 0..nb {
        let blk = &mut raw[b * 176..(b + 1) * 176];
        let d = f32_to_f16_bits(0.00075 * (1.0 + ((b + seed) % 4) as f32));
        let dmin = f32_to_f16_bits(0.0005 * (1.0 + ((b + seed) % 3) as f32));
        blk[0..2].copy_from_slice(&d.to_le_bytes());
        blk[2..4].copy_from_slice(&dmin.to_le_bytes());
        for (i, byte) in blk[4..176].iter_mut().enumerate() {
            *byte = ((b * 19 + i * 23 + seed * 11) & 0xFF) as u8;
        }
    }
    pack_q5_k_from_gguf_rows(&raw, n, k).unwrap()
}

fn make_fp8_e4m3_weights(n: usize, k: usize, seed: usize) -> (Vec<u32>, Vec<u8>) {
    let mut raw_w: Vec<u8> = (0..(n * k))
        .map(|i| {
            let mag = (((i.wrapping_mul(37) + seed * 13 + 5) % 112) as u8) & 0x7F;
            let sign = (((i.wrapping_mul(7) + seed) & 1) as u8) << 7;
            sign | mag
        })
        .collect();
    let edge_bytes: [u8; 18] = [
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86,
        0x87, 0x7F, 0xFF,
    ];
    for (dst, &src) in raw_w.iter_mut().zip(edge_bytes.iter()) {
        *dst = src;
    }
    let scales: Vec<f32> = (0..n)
        .map(|r| 0.00125 * (1.0 + ((r.wrapping_mul(5) + seed) % 9) as f32 * 0.25))
        .collect();
    let (qw, sc) = pack_fp8_e4m3_from_raw(&raw_w, &scales, n, k).unwrap();
    let sc_bytes = sc.into_iter().flat_map(f32::to_le_bytes).collect();
    (qw, sc_bytes)
}

fn make_weights(fmt: DenseQuantFormat, n: usize, k: usize, seed: usize) -> (Vec<u32>, Vec<u8>) {
    match fmt {
        DenseQuantFormat::Mxfp8G32 => make_mxfp8_weights(n, k, seed),
        DenseQuantFormat::Fp8E4M3 => make_fp8_e4m3_weights(n, k, seed),
        DenseQuantFormat::Q6K => make_q6_k_weights(n, k, seed),
        DenseQuantFormat::Q5K => make_q5_k_weights(n, k, seed),
    }
}

fn ref_gemm(
    fmt: DenseQuantFormat,
    xb: &[u16],
    qw: &[u32],
    sc: &[u8],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    match fmt {
        DenseQuantFormat::Mxfp8G32 => ref_gemm_mxfp8_g32(xb, qw, sc, m, n, k).unwrap(),
        DenseQuantFormat::Fp8E4M3 => {
            let sc_f32: Vec<f32> = sc
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect();
            ref_gemm_fp8_e4m3(xb, qw, &sc_f32, m, n, k).unwrap()
        }
        DenseQuantFormat::Q6K => ref_gemm_q6_k(xb, qw, sc, m, n, k).unwrap(),
        DenseQuantFormat::Q5K => ref_gemm_q5_k(xb, qw, sc, m, n, k).unwrap(),
    }
}

fn check_dense_quant_linear(
    g: &mut GpuTestCtx,
    fmt: DenseQuantFormat,
    m: usize,
    n: usize,
    k: usize,
    with_bias_res: bool,
    fp32_out: bool,
) {
    let x = f16_vec(m * k, 17 + m, 0.35);
    let bias = f16_vec(n, 71 + n, 0.25);
    let res = f16_vec(m * n, 131 + k, 0.25);
    let (qw, sc) = make_weights(fmt, n, k, m + n);
    let (d_x, d_qw, d_sc, d_bias, d_res) =
        (g.up(&x), g.up(&qw), g.up(&sc), g.up(&bias), g.up(&res));
    let d_y = g.alloc(m * n * if fp32_out { 4 } else { 2 });
    let args = DenseQuantLinearArgs {
        x: d_x,
        qweight: d_qw,
        scales: d_sc,
        bias: with_bias_res.then_some(d_bias),
        residual_add: (with_bias_res && !fp32_out).then_some(d_res),
        y: d_y.addr,
        m: m as i32,
        n: n as i32,
        k: k as i32,
        fp32_out,
    };
    DenseQuantKernels::new(&g.catalog)
        .linear(g.rt.compute().unwrap(), fmt, &args, None, &[])
        .unwrap();
    let raw_exp = ref_gemm(fmt, &f16_bits(&x), &qw, &sc, m, n, k);
    let exp: Vec<f32> = raw_exp
        .into_iter()
        .enumerate()
        .map(|(i, mut v)| {
            if with_bias_res {
                v += bias[i % n].to_f32();
                if !fp32_out {
                    v += res[i].to_f32();
                }
            }
            if fp32_out {
                v
            } else {
                f16::from_f32(v).to_f32()
            }
        })
        .collect();
    let label = format!("{fmt:?} linear M={m} N={n} K={k} br={with_bias_res} f32={fp32_out}");
    if fp32_out {
        g.sync();
        assert_parity(
            &label,
            &g.download::<f32>(d_y, exp.len()),
            &exp,
            0.05,
            0.99999,
        );
    } else {
        g.sync_assert_f16(&label, d_y, &exp, 0.05, 0.99999);
    }
}

fn check_dense_quant_gate_up(
    g: &mut GpuTestCtx,
    fmt: DenseQuantFormat,
    m: usize,
    inter: usize,
    hidden: usize,
) {
    let x = f16_vec(m * hidden, 29 + m, 0.25);
    let (g_qw, g_sc) = make_weights(fmt, inter, hidden, 3);
    let (u_qw, u_sc) = make_weights(fmt, inter, hidden, 19);
    let (d_x, d_gqw, d_gsc, d_uqw, d_usc) =
        (g.up(&x), g.up(&g_qw), g.up(&g_sc), g.up(&u_qw), g.up(&u_sc));
    let d_y = g.alloc(m * inter * 2);
    let args = DenseQuantGateUpArgs {
        x: d_x,
        gate_qw: d_gqw,
        gate_sc: d_gsc,
        up_qw: d_uqw,
        up_sc: d_usc,
        y: d_y.addr,
        m: m as i32,
        inter: inter as i32,
        hidden: hidden as i32,
    };
    DenseQuantKernels::new(&g.catalog)
        .gate_up_silu(g.rt.compute().unwrap(), fmt, &args, None, &[])
        .unwrap();
    let xb = f16_bits(&x);
    let exp: Vec<f32> = ref_gemm(fmt, &xb, &g_qw, &g_sc, m, inter, hidden)
        .into_iter()
        .zip(ref_gemm(fmt, &xb, &u_qw, &u_sc, m, inter, hidden))
        .map(|(gv, uv)| f16::from_f32(silu(gv) * uv).to_f32())
        .collect();
    g.sync_assert_f16(
        &format!("{fmt:?} gate_up M={m} I={inter} H={hidden}"),
        d_y,
        &exp,
        0.05,
        0.99999,
    );
}

fn run_dense_quant_suite(fmt: DenseQuantFormat, k_small: usize, k_large: usize) {
    let mut g = GpuTestCtx::new();
    for &(m, n, k, br, f32_out) in &[
        (1, 64, k_small, true, false),
        (1, 128, k_large, false, false),
        (1, 64, k_large, false, true),
        (4, 128, k_large, true, false),
        (8, 128, k_large, false, true),
        (16, 128, k_large, true, false),
        (130, 144, k_large, true, false),
    ] {
        check_dense_quant_linear(&mut g, fmt, m, n, k, br, f32_out);
    }
    check_dense_quant_gate_up(&mut g, fmt, 1, 64, k_large);
    check_dense_quant_gate_up(&mut g, fmt, 4, 64, k_large);
    check_dense_quant_gate_up(&mut g, fmt, 16, 64, k_large);
    g.finish();
}

#[test]
#[ignore = "requires an A770 and compiled DenseQuant kernel pack"]
fn mxfp8_g32_dense_and_lm_head_live_parity() {
    run_dense_quant_suite(DenseQuantFormat::Mxfp8G32, 64, 512);
}

#[test]
#[ignore = "requires an A770 and compiled DenseQuant kernel pack"]
fn fp8_e4m3_dense_and_lm_head_live_parity() {
    run_dense_quant_suite(DenseQuantFormat::Fp8E4M3, 64, 512);
}

#[test]
#[ignore = "requires an A770 and compiled DenseQuant kernel pack"]
fn q6_k_dense_and_lm_head_live_parity() {
    run_dense_quant_suite(DenseQuantFormat::Q6K, 256, 1024);
}

#[test]
#[ignore = "requires an A770 and compiled DenseQuant kernel pack"]
fn q5_k_dense_and_lm_head_live_parity() {
    run_dense_quant_suite(DenseQuantFormat::Q5K, 256, 1024);
}

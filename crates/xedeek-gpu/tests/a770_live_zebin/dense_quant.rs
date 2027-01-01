//! Live Intel Arc A770 parity tests (`cos >= 0.99999`) for native `MXFP8_G32`, `Q6_K`, and
//! `Q5_K` dense linear (GEMV `M=1`, Verify `M=4/8`, Prefill `M=16`), `lm_head` (FP32 logits),
//! and fused Gate+Up+SwiGLU kernels.

use half::f16;
use xedeek_core::quant::f32_to_f16_bits;
use xedeek_core::quant::mxfp8::{
    pack_fp8_e4m3_from_raw, pack_mxfp8_g32_from_raw, pack_mxfp8_g32_interleaved_w13_from_raw,
    ref_gemm_fp8_e4m3, ref_gemm_mxfp8_g32, Mxfp8G32Spec,
};
use xedeek_core::quant::q5_k::{pack_q5_k_from_gguf_rows, ref_gemm_q5_k};
use xedeek_core::quant::q6_k::{pack_q6_k_from_gguf_rows, ref_gemm_q6_k};
use xedeek_gpu::{
    DenseQuantFormat, DenseQuantGateUpArgs, DenseQuantKernels, DenseQuantLinearArgs,
    MoeDownReduceArgs, MoeGroupedDownStage1Params, MoeGroupedGateUpParams, MoeM1DownAccumParams,
    MoeM1GateUpParams,
};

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

fn softcap_swiglu(g: f32, u: f32, gate_cap: f32, up_cap: f32) -> f32 {
    let g = if gate_cap > 0.0 {
        (g / gate_cap).tanh() * gate_cap
    } else {
        g
    };
    let u = if up_cap > 0.0 {
        (u / up_cap).tanh() * up_cap
    } else {
        u
    };
    f16::from_f32(silu(g) * u).to_f32()
}

fn make_mxfp8_moe_bank(
    num_experts: usize,
    inter: usize,
    hidden: usize,
) -> (Vec<u32>, Vec<u8>, Vec<u32>, Vec<u8>) {
    let (mut gu_qw, mut gu_sc, mut dn_qw, mut dn_sc) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for e in 0..num_experts {
        let raw_w13: Vec<u8> = (0..(2 * inter * hidden))
            .map(|i| {
                let mag = (((i.wrapping_mul(31) + e * 17 + 9) % 96) as u8) & 0x7F;
                let sign = (((i.wrapping_mul(5) + e) & 1) as u8) << 7;
                sign | mag
            })
            .collect();
        let raw_s13: Vec<u8> = (0..(2 * inter * (hidden / 32)))
            .map(|i| 121u8 + ((i.wrapping_mul(7) + e) % 5) as u8)
            .collect();
        let (q13, s13) =
            pack_mxfp8_g32_interleaved_w13_from_raw(&raw_w13, &raw_s13, inter, hidden).unwrap();
        gu_qw.extend_from_slice(&q13);
        gu_sc.extend_from_slice(&s13);
        let (q2, s2) = make_mxfp8_weights(hidden, inter, 100 + e);
        dn_qw.extend_from_slice(&q2);
        dn_sc.extend_from_slice(&s2);
    }
    (gu_qw, gu_sc, dn_qw, dn_sc)
}

fn ref_mxfp8_expert_mlp(
    x_f16: &[u16],
    (gu_qw, gu_sc, dn_qw, dn_sc): (&[u32], &[u8], &[u32], &[u8]),
    (inter, hidden, gate_cap, up_cap): (usize, usize, f32, f32),
) -> Vec<f32> {
    let gu_tiles = inter / Mxfp8G32Spec::TILE_N;
    let t_qw = (hidden / 32) * Mxfp8G32Spec::U32_PER_TILE_GROUP;
    let t_sc = (hidden / 32) * Mxfp8G32Spec::SCALE_U8_PER_TILE_GROUP;
    let (mut g_qw, mut g_sc, mut u_qw, mut u_sc) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for t in 0..gu_tiles {
        g_qw.extend_from_slice(&gu_qw[2 * t * t_qw..(2 * t + 1) * t_qw]);
        u_qw.extend_from_slice(&gu_qw[(2 * t + 1) * t_qw..(2 * t + 2) * t_qw]);
        g_sc.extend_from_slice(&gu_sc[2 * t * t_sc..(2 * t + 1) * t_sc]);
        u_sc.extend_from_slice(&gu_sc[(2 * t + 1) * t_sc..(2 * t + 2) * t_sc]);
    }
    let g_out = ref_gemm_mxfp8_g32(x_f16, &g_qw, &g_sc, 1, inter, hidden).unwrap();
    let u_out = ref_gemm_mxfp8_g32(x_f16, &u_qw, &u_sc, 1, inter, hidden).unwrap();
    let mid_f16: Vec<u16> = g_out
        .into_iter()
        .zip(u_out)
        .map(|(gv, uv)| f32_to_f16_bits(softcap_swiglu(gv, uv, gate_cap, up_cap)))
        .collect();
    ref_gemm_mxfp8_g32(&mid_f16, dn_qw, dn_sc, 1, hidden, inter).unwrap()
}

fn check_mxfp8_moe_m1(g: &mut GpuTestCtx, hidden: usize, inter: usize) {
    let (num_e, active, gate_cap, up_cap) = (4usize, 3usize, 4.0f32, 25.0f32);
    let (gu_qw, gu_sc, dn_qw, dn_sc) = make_mxfp8_moe_bank(num_e, inter, hidden);
    let x = f16_vec(hidden, 31 + hidden, 0.25);
    let ids = [3i32, 0, 2];
    let wts = [0.5f32, 0.3, 0.2];
    let d_x = g.up(&x);
    let (d_gq, d_gs) = (g.up(&gu_qw), g.up(&gu_sc));
    let (d_dq, d_ds) = (g.up(&dn_qw), g.up(&dn_sc));
    let (d_ids, d_wts) = (g.up(&ids), g.up(&wts));
    let d_mid = g.alloc(active * inter * 2);
    let d_y = g.alloc(hidden * 2);
    let dq = DenseQuantKernels::new(&g.catalog);
    let gu_p = MoeM1GateUpParams {
        x: d_x,
        experts_qw: d_gq,
        experts_sc: d_gs,
        active_expert_ids: d_ids,
        out_mid: d_mid.addr,
        inter: inter as i32,
        act_p0: gate_cap,
        act_p1: up_cap,
        ..Default::default()
    };
    let list = g.rt.compute().unwrap();
    dq.moe_mxfp8_gate_up_swiglu(list, &gu_p, (active as i32, hidden as i32), 0, None, &[])
        .unwrap();
    list.barrier(None, &[]).unwrap();
    let dn_p = MoeM1DownAccumParams {
        x_mid: d_mid.addr,
        experts_qw: d_dq,
        experts_sc: d_ds,
        active_expert_ids: d_ids,
        active_expert_weights: d_wts,
        y: d_y.addr,
        num_active: active as i32,
        hidden: hidden as i32,
        inter: inter as i32,
        ..Default::default()
    };
    dq.moe_mxfp8_down_accum(list, &dn_p, 0, None, &[]).unwrap();

    let xb = f16_bits(&x);
    let (gq_e, gs_e) = (gu_qw.len() / num_e, gu_sc.len() / num_e);
    let (dq_e, ds_e) = (dn_qw.len() / num_e, dn_sc.len() / num_e);
    let mut exp = vec![0.0f32; hidden];
    for (&eid, &w) in ids.iter().zip(&wts) {
        let e = eid as usize;
        let out = ref_mxfp8_expert_mlp(
            &xb,
            (
                &gu_qw[e * gq_e..(e + 1) * gq_e],
                &gu_sc[e * gs_e..(e + 1) * gs_e],
                &dn_qw[e * dq_e..(e + 1) * dq_e],
                &dn_sc[e * ds_e..(e + 1) * ds_e],
            ),
            (inter, hidden, gate_cap, up_cap),
        );
        for (d, v) in exp.iter_mut().zip(out) {
            *d += v * w;
        }
    }
    g.sync_assert_f16(
        &format!("MXFP8 MoE M=1 H={hidden} I={inter}"),
        d_y,
        &exp,
        0.05,
        0.99999,
    );
}

struct GroupedMxfp8Routes {
    g_slots: Vec<i32>,
    g_cnt: Vec<i32>,
    g_tids: Vec<i32>,
    g_pids: Vec<i32>,
    g_wts: Vec<f32>,
    tok_cnt: Vec<i32>,
    tok_pids: Vec<i32>,
    total_pairs: usize,
}

fn build_grouped_mxfp8_routes(
    m: usize,
    num_e: usize,
    top_k: usize,
    stride: usize,
) -> GroupedMxfp8Routes {
    let mut buckets: Vec<Vec<(usize, i32, f32)>> = vec![Vec::new(); num_e];
    let (mut tok_cnt, mut tok_pids) = (vec![0i32; m], vec![0i32; m * top_k]);
    let mut pair_id = 0i32;
    for tok in 0..m {
        for (k, (e, w)) in [(tok % num_e, 0.6f32), ((tok + 1) % num_e, 0.4f32)]
            .into_iter()
            .enumerate()
        {
            buckets[e].push((tok, pair_id, w));
            tok_pids[tok * top_k + k] = pair_id;
            tok_cnt[tok] += 1;
            pair_id += 1;
        }
    }
    let (mut g_slots, mut g_cnt, mut g_tids, mut g_pids, mut g_wts) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (e, b) in buckets.iter().enumerate() {
        for chunk in b.chunks(stride) {
            g_slots.push(e as i32);
            g_cnt.push(chunk.len() as i32);
            for i in 0..stride {
                let (t, p, w) = chunk.get(i).copied().unwrap_or((0, 0, 0.0));
                g_tids.push(t as i32);
                g_pids.push(p);
                g_wts.push(w);
            }
        }
    }
    GroupedMxfp8Routes {
        g_slots,
        g_cnt,
        g_tids,
        g_pids,
        g_wts,
        tok_cnt,
        tok_pids,
        total_pairs: pair_id as usize,
    }
}

fn ref_mxfp8_moe_grouped(
    xb: &[u16],
    bank: (&[u32], &[u8], &[u32], &[u8]),
    (m, num_e, hidden, inter, gate_cap, up_cap): (usize, usize, usize, usize, f32, f32),
) -> Vec<f32> {
    let (gu_qw, gu_sc, dn_qw, dn_sc) = bank;
    let (gq_e, gs_e, dq_e, ds_e) = (
        gu_qw.len() / num_e,
        gu_sc.len() / num_e,
        dn_qw.len() / num_e,
        dn_sc.len() / num_e,
    );
    let mut exp = vec![0.0f32; m * hidden];
    for tok in 0..m {
        for (e, w) in [(tok % num_e, 0.6f32), ((tok + 1) % num_e, 0.4f32)] {
            let out = ref_mxfp8_expert_mlp(
                &xb[tok * hidden..(tok + 1) * hidden],
                (
                    &gu_qw[e * gq_e..(e + 1) * gq_e],
                    &gu_sc[e * gs_e..(e + 1) * gs_e],
                    &dn_qw[e * dq_e..(e + 1) * dq_e],
                    &dn_sc[e * ds_e..(e + 1) * ds_e],
                ),
                (inter, hidden, gate_cap, up_cap),
            );
            for (d, v) in exp[tok * hidden..(tok + 1) * hidden].iter_mut().zip(out) {
                *d += v * w;
            }
        }
    }
    exp
}

fn check_mxfp8_moe_grouped(g: &mut GpuTestCtx, m: usize, hidden: usize, inter: usize) {
    let stride = if m <= 8 { 8usize } else { 16usize };
    let (num_e, top_k, gate_cap, up_cap) = (4usize, 2usize, 4.0f32, 25.0f32);
    let (gu_qw, gu_sc, dn_qw, dn_sc) = make_mxfp8_moe_bank(num_e, inter, hidden);
    let x = f16_vec(m * hidden, 53 + m, 0.2);
    let rt = build_grouped_mxfp8_routes(m, num_e, top_k, stride);
    let ng = rt.g_slots.len() as i32;
    let (d_x, d_gq, d_gs, d_dq, d_ds) = (
        g.up(&x),
        g.up(&gu_qw),
        g.up(&gu_sc),
        g.up(&dn_qw),
        g.up(&dn_sc),
    );
    let (d_slots, d_cnt, d_tids, d_pids, d_wts) = (
        g.up(&rt.g_slots),
        g.up(&rt.g_cnt),
        g.up(&rt.g_tids),
        g.up(&rt.g_pids),
        g.up(&rt.g_wts),
    );
    let (d_tcnt, d_tpids) = (g.up(&rt.tok_cnt), g.up(&rt.tok_pids));
    let (d_mid, d_pair, d_y) = (
        g.alloc(rt.total_pairs * inter * 2),
        g.alloc(rt.total_pairs * hidden * 2),
        g.alloc(m * hidden * 2),
    );
    let dq = DenseQuantKernels::new(&g.catalog);
    let gu_p = MoeGroupedGateUpParams {
        x: d_x,
        experts_qw: d_gq,
        experts_sc: d_gs,
        group_slots: d_slots,
        group_tok_cnt: d_cnt,
        group_tok_ids: d_tids,
        group_pair_ids: d_pids,
        out_mid: d_mid.addr,
        num_groups: ng,
        group_stride: stride as i32,
        inter: inter as i32,
        hidden: hidden as i32,
        act_p0: gate_cap,
        act_p1: up_cap,
        ..Default::default()
    };
    let list = g.rt.compute().unwrap();
    dq.moe_mxfp8_gate_up_swiglu_grouped(list, &gu_p, None, &[])
        .unwrap();
    list.barrier(None, &[]).unwrap();
    let s1 = MoeGroupedDownStage1Params {
        x_mid: d_mid.addr,
        experts_qw: d_dq,
        experts_sc: d_ds,
        group_slots: d_slots,
        group_tok_cnt: d_cnt,
        group_pair_ids: d_pids,
        group_tok_wts: d_wts,
        pair_out_half: d_pair.addr,
        num_groups: ng,
        group_stride: stride as i32,
        hidden: hidden as i32,
        inter: inter as i32,
        ..Default::default()
    };
    let s2 = MoeDownReduceArgs {
        pair_out_half: d_pair.addr,
        tok_hot_cnt: d_tcnt,
        tok_hot_pair_ids: d_tpids,
        y: d_y.addr,
        m: m as i32,
        top_k: top_k as i32,
        hidden: hidden as i32,
        residual_add: None,
    };
    dq.moe_mxfp8_down_grouped_accum(list, &s1, &s2, None, &[])
        .unwrap();
    let exp = ref_mxfp8_moe_grouped(
        &f16_bits(&x),
        (&gu_qw, &gu_sc, &dn_qw, &dn_sc),
        (m, num_e, hidden, inter, gate_cap, up_cap),
    );
    g.sync_assert_f16(
        &format!("MXFP8 MoE grouped M={m} H={hidden} I={inter}"),
        d_y,
        &exp,
        0.05,
        0.99999,
    );
}

#[test]
#[ignore = "requires an A770 and compiled DenseQuant + MoeW4a16 kernel packs"]
fn mxfp8_g32_moe_live_parity() {
    let mut g = GpuTestCtx::new();
    // Single-token M=1: both SK=1 (H=64, I=32) and SK=8/2 (H=512, I=256).
    check_mxfp8_moe_m1(&mut g, 64, 32);
    check_mxfp8_moe_m1(&mut g, 512, 256);
    // SmallBatchVerify (M=4) and PrefillXmx (M=16).
    check_mxfp8_moe_grouped(&mut g, 4, 512, 256);
    check_mxfp8_moe_grouped(&mut g, 16, 512, 256);
    g.finish();
}

//! Live Intel Arc A770 parity tests (`cos >= 0.99999`) for native low-bit dense (`IQ4_XS`,
//! `Q3_K`, `IQ3_XXS`, `IQ3_S`) and MoE (`IQ4_XS`, `Q3_K`, `IQ3_XXS`, `IQ3_S`, `Q2_K`, `Q2_0`,
//! `IQ2_XXS`, `IQ2_XS`, `IQ2_S`) ESIMD kernels (GEMV, Verify, Prefill, `lm_head`, Gate+Up+SiLU,
//! MoE `M=1`, and MoE Grouped XMX DPAS).

use half::f16;
use xedeek_core::quant::f32_to_f16_bits;
use xedeek_core::quant::lowbit::{
    decode_iq2_s_tile_blk, decode_iq2_xs_tile_blk, decode_iq2_xxs_tile_blk, decode_iq3_s_tile_blk,
    decode_iq3_xxs_tile_blk, decode_iq4_xs_tile_blk, decode_q2_0_tile_blk, decode_q2_k_tile_blk,
    decode_q3_k_tile_blk, interleave_tiled_gate_up_u8, pack_iq2_s_block_into_tile,
    pack_iq2_xs_block_into_tile, pack_iq2_xxs_block_into_tile, pack_iq3_s_block_into_tile,
    pack_iq3_xxs_block_into_tile, pack_iq4_xs_block_into_tile, pack_lowbit_from_gguf_rows,
    pack_q2_0_block_into_tile, pack_q2_k_block_into_tile, pack_q3_k_block_into_tile,
    ref_gemm_lowbit,
};
use xedeek_core::{ExpertQuant, QuantSpec};
use xedeek_gpu::{DenseQuantGateUpArgs, DenseQuantLinearArgs, LowBitDenseFormat, LowBitKernels};

use crate::harness::{assert_parity, f16_bits, f16_vec, moe_down_reduce_args, silu, GpuTestCtx};
use crate::refs::{ref_moe_m1_swiglu, GroupedMoeMeta};

type PackBlkFn = fn(&[u8], &mut [u32], &mut [u8], usize, usize);
type DecodeBlkFn = fn(&[u32], &[u8], usize, &mut [f32; 256]);

struct LowBitCodec {
    spec: QuantSpec,
    blk_bytes: usize,
    f16_offs: &'static [usize],
    scale_base: f32,
    pack: PackBlkFn,
    decode: DecodeBlkFn,
}

fn codec_for(fmt: ExpertQuant) -> LowBitCodec {
    match fmt {
        ExpertQuant::Iq4Xs => LowBitCodec {
            spec: QuantSpec::IQ4_XS,
            blk_bytes: 136,
            f16_offs: &[0],
            scale_base: 0.00012,
            pack: pack_iq4_xs_block_into_tile,
            decode: decode_iq4_xs_tile_blk,
        },
        ExpertQuant::Q3K => LowBitCodec {
            spec: QuantSpec::Q3_K,
            blk_bytes: 110,
            f16_offs: &[108],
            scale_base: 0.00025,
            pack: pack_q3_k_block_into_tile,
            decode: decode_q3_k_tile_blk,
        },
        ExpertQuant::Iq3Xxs => LowBitCodec {
            spec: QuantSpec::IQ3_XXS,
            blk_bytes: 98,
            f16_offs: &[0],
            scale_base: 0.0005,
            pack: pack_iq3_xxs_block_into_tile,
            decode: decode_iq3_xxs_tile_blk,
        },
        ExpertQuant::Iq3S => LowBitCodec {
            spec: QuantSpec::IQ3_S,
            blk_bytes: 110,
            f16_offs: &[0],
            scale_base: 0.0005,
            pack: pack_iq3_s_block_into_tile,
            decode: decode_iq3_s_tile_blk,
        },
        ExpertQuant::Q2K => LowBitCodec {
            spec: QuantSpec::Q2_K,
            blk_bytes: 84,
            f16_offs: &[80, 82],
            scale_base: 0.0008,
            pack: pack_q2_k_block_into_tile,
            decode: decode_q2_k_tile_blk,
        },
        ExpertQuant::Q2_0 => LowBitCodec {
            spec: QuantSpec::Q2_0,
            blk_bytes: 72,
            f16_offs: &[0, 18, 36, 54],
            scale_base: 0.01,
            pack: pack_q2_0_block_into_tile,
            decode: decode_q2_0_tile_blk,
        },
        ExpertQuant::Iq2Xxs => LowBitCodec {
            spec: QuantSpec::IQ2_XXS,
            blk_bytes: 66,
            f16_offs: &[0],
            scale_base: 0.003,
            pack: pack_iq2_xxs_block_into_tile,
            decode: decode_iq2_xxs_tile_blk,
        },
        ExpertQuant::Iq2Xs => LowBitCodec {
            spec: QuantSpec::IQ2_XS,
            blk_bytes: 74,
            f16_offs: &[0],
            scale_base: 0.003,
            pack: pack_iq2_xs_block_into_tile,
            decode: decode_iq2_xs_tile_blk,
        },
        ExpertQuant::Iq2S => LowBitCodec {
            spec: QuantSpec::IQ2_S,
            blk_bytes: 82,
            f16_offs: &[0],
            scale_base: 0.003,
            pack: pack_iq2_s_block_into_tile,
            decode: decode_iq2_s_tile_blk,
        },
        other => panic!("unexpected non-lowbit ExpertQuant {other:?}"),
    }
}

fn dense_to_moe(fmt: LowBitDenseFormat) -> ExpertQuant {
    match fmt {
        LowBitDenseFormat::Iq4Xs => ExpertQuant::Iq4Xs,
        LowBitDenseFormat::Q3K => ExpertQuant::Q3K,
        LowBitDenseFormat::Iq3Xxs => ExpertQuant::Iq3Xxs,
        LowBitDenseFormat::Iq3S => ExpertQuant::Iq3S,
    }
}

fn synth_lowbit_packed(c: &LowBitCodec, n: usize, k: usize, seed: usize) -> (Vec<u32>, Vec<u8>) {
    let nb = n * (k / 256);
    let mut raw = vec![0u8; nb * c.blk_bytes];
    for b in 0..nb {
        let blk = &mut raw[b * c.blk_bytes..(b + 1) * c.blk_bytes];
        for (i, slot) in blk.iter_mut().enumerate() {
            *slot = ((b * 31 + i * 19 + seed * 17 + 5) & 0xFF) as u8;
        }
        for (idx, &off) in c.f16_offs.iter().enumerate() {
            let d = f32_to_f16_bits(c.scale_base * (1.0 + ((b + idx + seed) % 4) as f32));
            blk[off..off + 2].copy_from_slice(&d.to_le_bytes());
        }
    }
    pack_lowbit_from_gguf_rows(
        &raw,
        (n, k),
        (
            c.blk_bytes,
            c.spec.u32_per_tile_group,
            c.spec.scale_elems_per_tile_group,
        ),
        c.pack,
    )
    .unwrap()
}

fn verify_dense_linear_case(
    g: &mut GpuTestCtx,
    fmt: LowBitDenseFormat,
    (m, n, k): (usize, usize, usize),
    with_br: bool,
    fp32_out: bool,
) {
    let c = codec_for(dense_to_moe(fmt));
    let x = f16_vec(m * k, 23 + m, 0.35);
    let bias = f16_vec(n, 79 + n, 0.2);
    let res = f16_vec(m * n, 137 + k, 0.2);
    let (qw, sc) = synth_lowbit_packed(&c, n, k, m + n + k);
    let (d_x, d_qw, d_sc, d_bias, d_res) =
        (g.up(&x), g.up(&qw), g.up(&sc), g.up(&bias), g.up(&res));
    let d_y = g.alloc(m * n * if fp32_out { 4 } else { 2 });
    let args = DenseQuantLinearArgs {
        x: d_x,
        qweight: d_qw,
        scales: d_sc,
        bias: with_br.then_some(d_bias),
        residual_add: (with_br && !fp32_out).then_some(d_res),
        y: d_y.addr,
        m: m as i32,
        n: n as i32,
        k: k as i32,
        fp32_out,
    };
    LowBitKernels::new(&g.catalog)
        .linear(g.rt.compute().unwrap(), fmt, &args, None, &[])
        .unwrap();
    let strides = (c.spec.u32_per_tile_group, c.spec.scale_elems_per_tile_group);
    let exp: Vec<f32> = ref_gemm_lowbit(&f16_bits(&x), &qw, &sc, (m, n, k), strides, c.decode)
        .unwrap()
        .into_iter()
        .enumerate()
        .map(|(i, mut v)| {
            if with_br {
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
    let tag = format!("lowbit {fmt:?} M={m} N={n} K={k} br={with_br} f32={fp32_out}");
    if fp32_out {
        g.sync();
        assert_parity(
            &tag,
            &g.download::<f32>(d_y, exp.len()),
            &exp,
            0.05,
            0.99999,
        );
    } else {
        g.sync_assert_f16(&tag, d_y, &exp, 0.05, 0.99999);
    }
}

fn verify_dense_gate_up_case(
    g: &mut GpuTestCtx,
    fmt: LowBitDenseFormat,
    (m, inter, hidden): (usize, usize, usize),
) {
    let c = codec_for(dense_to_moe(fmt));
    let x = f16_vec(m * hidden, 41 + m, 0.25);
    let (g_qw, g_sc) = synth_lowbit_packed(&c, inter, hidden, 5);
    let (u_qw, u_sc) = synth_lowbit_packed(&c, inter, hidden, 19);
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
    LowBitKernels::new(&g.catalog)
        .gate_up_silu(g.rt.compute().unwrap(), fmt, &args, None, &[])
        .unwrap();
    let xb = f16_bits(&x);
    let strides = (c.spec.u32_per_tile_group, c.spec.scale_elems_per_tile_group);
    let exp: Vec<f32> = ref_gemm_lowbit(&xb, &g_qw, &g_sc, (m, inter, hidden), strides, c.decode)
        .unwrap()
        .into_iter()
        .zip(ref_gemm_lowbit(&xb, &u_qw, &u_sc, (m, inter, hidden), strides, c.decode).unwrap())
        .map(|(gv, uv)| f16::from_f32(silu(gv) * uv).to_f32())
        .collect();
    g.sync_assert_f16(
        &format!("lowbit {fmt:?} gu M={m} I={inter} H={hidden}"),
        d_y,
        &exp,
        0.05,
        0.99999,
    );
}

fn run_dense_lowbit_suite(fmt: LowBitDenseFormat) {
    let mut g = GpuTestCtx::new();
    for &(m, n, k, br, f32_out) in &[
        (1, 64, 256, true, false),
        (1, 128, 2048, false, false),
        (1, 64, 2048, false, true),
        (4, 128, 2048, true, false),
        (8, 128, 2048, false, true),
        (16, 128, 2048, true, false),
    ] {
        verify_dense_linear_case(&mut g, fmt, (m, n, k), br, f32_out);
    }
    for &(m, inter, hidden) in &[(1, 64, 256), (1, 64, 2048), (4, 64, 2048), (16, 64, 2048)] {
        verify_dense_gate_up_case(&mut g, fmt, (m, inter, hidden));
    }
    g.finish();
}

fn run_moe_lowbit_suite(fmts: &[ExpertQuant]) {
    let mut g = GpuTestCtx::new();
    for &fmt in fmts {
        verify_moe_lowbit_format(&mut g, fmt, 2048, 512);
        verify_moe_lowbit_format(&mut g, fmt, 512, 256);
    }
    g.finish();
}

#[expect(
    clippy::too_many_lines,
    reason = "exercises M=1 softcap and M=12 grouped XMX parity for one format"
)]
fn verify_moe_lowbit_format(g: &mut GpuTestCtx, fmt: ExpertQuant, hidden: usize, inter: usize) {
    const TOP_K: usize = 3;
    const BATCH_M: usize = 12;
    const GRP_K: usize = 2;

    let c = codec_for(fmt);
    let strides = (c.spec.u32_per_tile_group, c.spec.scale_elems_per_tile_group);
    let gu: Vec<(Vec<u32>, Vec<u8>)> = (0..3)
        .map(|e| {
            let (gq, gs) = synth_lowbit_packed(&c, inter, hidden, e * 100 + 3);
            let (uq, us) = synth_lowbit_packed(&c, inter, hidden, e * 100 + 47);
            interleave_tiled_gate_up_u8((&gq, &gs), (&uq, &us), inter, hidden, strides).unwrap()
        })
        .collect();
    let dn: Vec<(Vec<u32>, Vec<u8>)> = (0..3)
        .map(|e| synth_lowbit_packed(&c, hidden, inter, e * 100 + 83))
        .collect();
    let gu_w = g.upload_bank(&gu);
    let dn_w = g.upload_bank(&dn);

    let ref_row = |x: &[f16], slots: &[i32], wts: &[f32], res: &[f16], caps: (f32, f32)| {
        ref_moe_m1_swiglu(
            x,
            slots,
            wts,
            res,
            hidden,
            inter,
            caps,
            |s, xr| {
                ref_gemm_lowbit(
                    &f16_bits(xr),
                    &gu[s].0,
                    &gu[s].1,
                    (1, 2 * inter, hidden),
                    strides,
                    c.decode,
                )
                .unwrap()
            },
            |s, mid| {
                ref_gemm_lowbit(
                    &f16_bits(mid),
                    &dn[s].0,
                    &dn[s].1,
                    (1, hidden, inter),
                    strides,
                    c.decode,
                )
                .unwrap()
            },
        )
    };

    let (x1, res1) = (f16_vec(hidden, 17, 0.12), f16_vec(hidden, 89, 0.1));
    let (slots, wts) = ([2i32, 0, -1], [0.62f32, 0.38, 0.0]);
    let (d_x1, d_res1, d_slots, d_wts) = (g.up(&x1), g.up(&res1), g.up(&slots), g.up(&wts));
    let (d_mid1, d_y1) = (g.alloc_zeroed(TOP_K * inter * 2), g.alloc(hidden * 2));
    for caps in [(0.0f32, 0.0f32), (20.0, 20.0)] {
        {
            let (lb, cmd) = (LowBitKernels::new(&g.catalog), g.rt.compute().unwrap());
            lb.moe_m1_gate_up_swiglu(
                cmd,
                fmt,
                &gu_w.m1_gu(d_x1, d_slots, d_mid1.addr, inter, caps),
                (TOP_K as i32, hidden as i32),
                None,
                &[],
            )
            .unwrap();
            lb.moe_m1_down_accum(
                cmd,
                fmt,
                &dn_w.m1_dn(
                    d_mid1.addr,
                    (d_slots, d_wts),
                    (d_res1, d_y1.addr),
                    (TOP_K, hidden, inter),
                ),
                None,
                &[],
            )
            .unwrap();
        }
        g.sync_assert_f16(
            &format!("moe_lowbit_m1 {fmt:?} H={hidden} I={inter} cap={}", caps.0),
            d_y1,
            &ref_row(&x1, &slots, &wts, &res1, caps),
            0.05,
            0.99999,
        );
    }

    let mut run_grouped_case =
        |label: &str,
         batch_m: usize,
         stride: usize,
         pad_inactive: usize,
         caps: (f32, f32),
         routes: &[(usize, usize, usize, f32)]| {
            let (xm, resm) = (
                f16_vec(batch_m * hidden, 311 + batch_m * 17, 0.12),
                f16_vec(batch_m * hidden, 617 + batch_m * 29, 0.1),
            );
            let mut meta =
                GroupedMoeMeta::from_routes(3, batch_m, GRP_K, stride, routes.iter().copied());
            for _ in 0..pad_inactive {
                meta.slots.push(-1);
                meta.cnt.push(0);
                meta.tok_ids.extend(std::iter::repeat_n(0, stride));
                meta.pair_ids.extend(std::iter::repeat_n(0, stride));
                meta.tok_wts.extend(std::iter::repeat_n(0.0, stride));
            }
            let grp = meta.upload_bufs(g);
            let d_xm = g.up(&xm);
            let d_resm = g.up(&resm);
            let d_tok_cnt = g.up(&meta.tok_hot_cnt);
            let d_tok_pids = g.up(&meta.tok_hot_pair_ids);
            let d_midg = g.alloc_zeroed(batch_m * GRP_K * inter * 2).addr;
            let d_pair = g.alloc_zeroed(batch_m * GRP_K * hidden * 2).addr;
            let d_ym = g.alloc(batch_m * hidden * 2);
            {
                let (lb, cmd) = (LowBitKernels::new(&g.catalog), g.rt.compute().unwrap());
                lb.moe_grouped_gate_up_swiglu(
                    cmd,
                    fmt,
                    &gu_w.grp_gu(d_xm, grp, d_midg, (inter, hidden), caps),
                    None,
                    &[],
                )
                .unwrap();
                let red = moe_down_reduce_args(
                    d_pair,
                    (d_tok_cnt, d_tok_pids),
                    d_ym.addr,
                    (batch_m, GRP_K, hidden),
                    Some(d_resm),
                );
                lb.moe_grouped_down_accum(
                    cmd,
                    fmt,
                    &dn_w.grp_dn(d_midg, grp, d_pair, (hidden, inter)),
                    &red,
                    None,
                    &[],
                )
                .unwrap();
            }
            let exp_m: Vec<f32> = (0..batch_m)
                .flat_map(|t| {
                    let (r0, r1) = (routes[t * 2], routes[t * 2 + 1]);
                    ref_row(
                        &xm[t * hidden..(t + 1) * hidden],
                        &[r0.2 as i32, r1.2 as i32],
                        &[r0.3, r1.3],
                        &resm[t * hidden..(t + 1) * hidden],
                        caps,
                    )
                })
                .collect();
            g.sync_assert_f16(
                &format!(
                    "moe_lowbit_{label} {fmt:?} M={batch_m} H={hidden} I={inter} cap={}",
                    caps.0
                ),
                d_ym,
                &exp_m,
                0.05,
                0.99999,
            );
        };

    // M=2 verify (DeviceHotBatchMeta stride=8 with inactive slot=-1 padding, cnt in {1,2})
    let routes_m2 = [
        (0, 0, 0, 0.65),
        (0, 1, 1, 0.35),
        (1, 0, 0, 0.42),
        (1, 1, 2, 0.58),
    ];
    run_grouped_case("verify_m2", 2, 8, 13, (0.0, 0.0), &routes_m2);
    run_grouped_case("verify_m2_cap", 2, 8, 13, (20.0, 20.0), &routes_m2);

    // M=3 verify (CSR stride=3, cnt in {1,2,3})
    let routes_m3 = [
        (0, 0, 0, 0.60),
        (0, 1, 1, 0.40),
        (1, 0, 0, 0.55),
        (1, 1, 1, 0.45),
        (2, 0, 0, 0.35),
        (2, 1, 2, 0.65),
    ];
    run_grouped_case("verify_m3", 3, 3, 0, (0.0, 0.0), &routes_m3);

    // M=4 verify (stride=8, exercises cnt=4 [both 2-row halves], cnt=3 [odd half], cnt=1 + inactive)
    let routes_m4 = [
        (0, 0, 0, 0.70),
        (0, 1, 1, 0.30),
        (1, 0, 0, 0.52),
        (1, 1, 1, 0.48),
        (2, 0, 0, 0.44),
        (2, 1, 1, 0.56),
        (3, 0, 0, 0.61),
        (3, 1, 2, 0.39),
    ];
    run_grouped_case("verify_m4", 4, 8, 5, (0.0, 0.0), &routes_m4);

    // M=12 grouped (exercises multi-chunk tok_base += 4 on GateUp verify & Prefill Down Stage-1)
    let mut routes_m12 = Vec::with_capacity(BATCH_M * GRP_K);
    for t in 0..BATCH_M {
        let wt0 = 0.45 + 0.03 * (t as f32);
        let (e0, e1) = if t < 10 { (0, 1 + (t % 2)) } else { (1, 2) };
        routes_m12.push((t, 0, e0, wt0));
        routes_m12.push((t, 1, e1, 1.0 - wt0));
    }
    run_grouped_case("grouped", BATCH_M, BATCH_M, 0, (0.0, 0.0), &routes_m12);
}

#[test]
#[ignore = "requires an A770 and compiled LowBitDense kernel pack"]
fn lowbit_dense_iq4_xs_and_q3_k_live_parity() {
    run_dense_lowbit_suite(LowBitDenseFormat::Iq4Xs);
    run_dense_lowbit_suite(LowBitDenseFormat::Q3K);
}

#[test]
#[ignore = "requires an A770 and compiled LowBitDense kernel pack"]
fn lowbit_dense_iq3_xxs_and_iq3_s_live_parity() {
    run_dense_lowbit_suite(LowBitDenseFormat::Iq3Xxs);
    run_dense_lowbit_suite(LowBitDenseFormat::Iq3S);
}

#[test]
#[ignore = "requires an A770 and compiled MoeLowBit kernel pack"]
fn lowbit_moe_iq4_q3_iq3_live_parity() {
    run_moe_lowbit_suite(&[
        ExpertQuant::Iq4Xs,
        ExpertQuant::Q3K,
        ExpertQuant::Iq3Xxs,
        ExpertQuant::Iq3S,
    ]);
}

#[test]
#[ignore = "requires an A770 and compiled MoeLowBit kernel pack"]
fn lowbit_moe_q2_and_iq2_live_parity() {
    run_moe_lowbit_suite(&[
        ExpertQuant::Q2K,
        ExpertQuant::Q2_0,
        ExpertQuant::Iq2Xxs,
        ExpertQuant::Iq2Xs,
        ExpertQuant::Iq2S,
    ]);
}

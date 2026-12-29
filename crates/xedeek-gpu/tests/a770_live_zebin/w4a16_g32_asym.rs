//! Live Intel Arc A770 parity tests for `W4A16_G32_ASYM` (`5.00 bpw`, unsigned INT4 + FP16
//! `(scale, min)` group-32) dense linear, fused gate+up SwiGLU, and MoE kernels.

use half::f16;
use xedeek_core::quant::w4a16_g32_asym::{
    interleave_w4a16_g32_asym_gate_up, quantize_pack_w4a16_g32_asym, ref_gemm_w4a16_g32_asym,
};
use xedeek_gpu::{MoeKernels, W4a16G32AsymKernels};

use crate::harness::{f16_bits, f16_vec, f32_vec, moe_down_reduce_args, silu, GpuTestCtx, MoeBank};
use crate::refs::{ref_moe_m1_swiglu, GroupedMoeMeta};

fn check_linear_case(g: &mut GpuTestCtx, m: usize, n: usize, k: usize, with_res: bool, tol: f32) {
    let (x, res) = (f16_vec(m * k, 19 + m, 0.75), f16_vec(m * n, 211 + k, 0.45));
    let (qw, sm) = quantize_pack_w4a16_g32_asym(&f32_vec(n * k, 43 + n, 0.18, 0.03), n, k).unwrap();
    let (d_x, d_qw, d_sm, d_res, d_y) = (
        g.up(&x),
        g.up(&qw),
        g.up(&sm),
        g.up(&res),
        g.alloc(m * n * 2),
    );
    W4a16G32AsymKernels::new(&g.catalog)
        .w4a16_g32_asym_linear(
            g.rt.compute().unwrap(),
            d_x,
            d_qw,
            d_sm,
            d_y.addr,
            m as i32,
            n as i32,
            k as i32,
            with_res.then_some(d_res),
            None,
            &[],
        )
        .unwrap();
    let exp: Vec<f32> = ref_gemm_w4a16_g32_asym(&f16_bits(&x), &qw, &sm, m, n, k)
        .unwrap()
        .into_iter()
        .enumerate()
        .map(|(i, v)| f16::from_f32(if with_res { v + res[i].to_f32() } else { v }).to_f32())
        .collect();
    g.sync_assert_f16(
        &format!("w4a16_g32_asym_linear M={m} N={n} K={k} res={with_res}"),
        d_y,
        &exp,
        tol,
        0.99999,
    );
}

fn check_fused_gate_up_case(g: &mut GpuTestCtx, m: usize, inter: usize, hidden: usize, tol: f32) {
    let x = f16_vec(m * hidden, 37 + m, 0.7);
    let (g_qw, g_sm) = quantize_pack_w4a16_g32_asym(
        &f32_vec(inter * hidden, 101 + inter, 0.08, 0.0),
        inter,
        hidden,
    )
    .unwrap();
    let (u_qw, u_sm) = quantize_pack_w4a16_g32_asym(
        &f32_vec(inter * hidden, 503 + hidden, 0.08, 0.0),
        inter,
        hidden,
    )
    .unwrap();
    let (qw_int, sm_int) =
        interleave_w4a16_g32_asym_gate_up(&g_qw, &g_sm, &u_qw, &u_sm, inter, hidden).unwrap();
    let (d_x, d_qw, d_sm, d_out) = (
        g.up(&x),
        g.up(&qw_int),
        g.up(&sm_int),
        g.alloc(m * inter * 2),
    );
    W4a16G32AsymKernels::new(&g.catalog)
        .w4a16_g32_asym_fused_gate_up_silu(
            g.rt.compute().unwrap(),
            d_x,
            d_qw,
            d_sm,
            d_out.addr,
            m as i32,
            inter as i32,
            hidden as i32,
            None,
            &[],
        )
        .unwrap();
    let xb = f16_bits(&x);
    let exp: Vec<f32> = ref_gemm_w4a16_g32_asym(&xb, &g_qw, &g_sm, m, inter, hidden)
        .unwrap()
        .into_iter()
        .zip(ref_gemm_w4a16_g32_asym(&xb, &u_qw, &u_sm, m, inter, hidden).unwrap())
        .map(|(gv, uv)| f16::from_f32(silu(gv) * uv).to_f32())
        .collect();
    g.sync_assert_f16(
        &format!("w4a16_g32_asym_gate_up_silu M={m} inter={inter} hidden={hidden}"),
        d_out,
        &exp,
        tol,
        0.9999,
    );
}

#[expect(
    clippy::too_many_lines,
    reason = "existing long integration test function"
)]
fn run_moe_m1_and_grouped_suite(g: &mut GpuTestCtx) {
    const HIDDEN: usize = 256;
    const INTER: usize = 96; // exercises K % 64 == 32 padded stride on down_proj!
    const TOP_K: usize = 3;

    let (x_f16, res_f16) = (f16_vec(HIDDEN, 13, 0.7), f16_vec(HIDDEN, 97, 0.4));
    let gu: Vec<_> = (0..3)
        .map(|s| {
            let (gq, gs) = quantize_pack_w4a16_g32_asym(
                &f32_vec(INTER * HIDDEN, s * 70_000 + 11, 0.06, 0.0),
                INTER,
                HIDDEN,
            )
            .unwrap();
            let (uq, us) = quantize_pack_w4a16_g32_asym(
                &f32_vec(INTER * HIDDEN, s * 70_000 + 35_000, 0.06, 0.0),
                INTER,
                HIDDEN,
            )
            .unwrap();
            interleave_w4a16_g32_asym_gate_up(&gq, &gs, &uq, &us, INTER, HIDDEN).unwrap()
        })
        .collect();
    let dn: Vec<_> = (0..3)
        .map(|s| {
            quantize_pack_w4a16_g32_asym(
                &f32_vec(HIDDEN * INTER, s * 70_000 + 55_000, 0.08, 0.0),
                HIDDEN,
                INTER,
            )
            .unwrap()
        })
        .collect();
    let (d_x, d_res, gu_w, dn_w) = (
        g.up(&x_f16),
        g.up(&res_f16),
        g.upload_bank(&gu),
        g.upload_bank(&dn),
    );
    let ref_row = |x: &[f16], slots: &[i32], wts: &[f32], res: &[f16], caps: (f32, f32)| {
        ref_moe_m1_swiglu(
            x,
            slots,
            wts,
            res,
            HIDDEN,
            INTER,
            caps,
            |s, xr| {
                ref_gemm_w4a16_g32_asym(&f16_bits(xr), &gu[s].0, &gu[s].1, 1, 2 * INTER, HIDDEN)
                    .unwrap()
            },
            |s, mid| {
                ref_gemm_w4a16_g32_asym(&f16_bits(mid), &dn[s].0, &dn[s].1, 1, HIDDEN, INTER)
                    .unwrap()
            },
        )
    };
    let (h_gq, h_gs, h_dq, h_ds) = (
        g.pin(&gu[1].0),
        g.pin(&gu[1].1),
        g.pin(&dn[1].0),
        g.pin(&dn[1].1),
    );
    let [igq, igs, idq, ids] = g.upload_indirect_planes([
        (gu_w.0, &h_gq),
        (gu_w.1, &h_gs),
        (dn_w.0, &h_dq),
        (dn_w.1, &h_ds),
    ]);
    let (slots, wts) = ([1i32, 0, -1], [0.58f32, 0.42, 0.0]);
    let (d_slots, d_ind_slots, d_wts) = (g.up(&slots), g.up(&[0x4001i32, 0x4000, -1]), g.up(&wts));

    let launch_m1 = |g: &mut GpuTestCtx, gw: MoeBank, dw: MoeBank, ids: u64, caps| {
        let (d_mid, d_y) = (g.alloc_zeroed(TOP_K * INTER * 2), g.alloc(HIDDEN * 2));
        let (moe, c) = (MoeKernels::new(&g.catalog), g.rt.compute().unwrap());
        moe.moe_w4a16_g32_asym_gate_up_swiglu(
            c,
            &gw.m1_gu(d_x, ids, d_mid.addr, INTER, caps),
            (TOP_K as i32, HIDDEN as i32),
            0,
            None,
            &[],
        )
        .unwrap();
        moe.moe_w4a16_g32_asym_down_accum(
            c,
            &dw.m1_dn(
                d_mid.addr,
                (ids, d_wts),
                (d_res, d_y.addr),
                (TOP_K, HIDDEN, INTER),
            ),
            0,
            None,
            &[],
        )
        .unwrap();
        d_y
    };
    for caps in [(0.0f32, 0.0f32), (25.0, 25.0)] {
        let d_y = launch_m1(g, gu_w, dn_w, d_slots, caps);
        g.sync_assert_f16(
            &format!("moe_w4a16_g32_asym_m1 cap={}", caps.0),
            d_y,
            &ref_row(&x_f16, &slots, &wts, &res_f16, caps),
            0.03,
            0.9999,
        );
        let d_ind_y = launch_m1(
            g,
            MoeBank(igq, igs, 0),
            MoeBank(idq, ids, 0),
            d_ind_slots,
            caps,
        );
        g.sync();
        g.assert_bit_exact_bytes(
            &format!("indirect_moe_w4a16_g32_asym cap={}", caps.0),
            &[("y", d_ind_y, d_y, HIDDEN * 2)],
        );
    }

    // Grouped multi-token XMX prefill (M = 10, TOP_K = 2; expert 0 gets 9 tokens -> >8 DPAS chunking!)
    const M: usize = 10;
    const GK: usize = 2;
    let (x_m, res_m) = (
        f16_vec(M * HIDDEN, 313, 0.7),
        f16_vec(M * HIDDEN, 719, 0.35),
    );
    let w0s = [
        0.60f32, 0.55, 0.70, 0.50, 0.65, 0.45, 0.80, 0.52, 0.61, 0.57,
    ];
    let routes: Vec<_> = (0..M)
        .flat_map(|t| {
            let (e0, e1) = if t < 9 { (0, 1 + (t & 1)) } else { (1, 2) };
            [(t, 0, e0, w0s[t]), (t, 1, e1, 1.0 - w0s[t])]
        })
        .collect();
    let meta = GroupedMoeMeta::from_routes(3, M, GK, M, routes.iter().copied());
    let grp = meta.upload_bufs(g);
    let (d_xm, d_resm, d_tok_cnt, d_tok_pids) = (
        g.up(&x_m),
        g.up(&res_m),
        g.up(&meta.tok_hot_cnt),
        g.up(&meta.tok_hot_pair_ids),
    );
    let (d_mid_grp, d_pair_out, d_ym) = (
        g.alloc_zeroed(M * GK * INTER * 2).addr,
        g.alloc_zeroed(M * GK * HIDDEN * 2).addr,
        g.alloc(M * HIDDEN * 2),
    );
    for caps in [(0.0f32, 0.0f32), (30.0, 30.0)] {
        {
            let (moe, c) = (MoeKernels::new(&g.catalog), g.rt.compute().unwrap());
            moe.moe_w4a16_g32_asym_gate_up_swiglu_grouped(
                c,
                &gu_w.grp_gu(d_xm, grp, d_mid_grp, (INTER, HIDDEN), caps),
                None,
                &[],
            )
            .unwrap();
            let red = moe_down_reduce_args(
                d_pair_out,
                (d_tok_cnt, d_tok_pids),
                d_ym.addr,
                (M, GK, HIDDEN),
                Some(d_resm),
            );
            moe.moe_w4a16_g32_asym_down_grouped_accum(
                c,
                &dn_w.grp_dn(d_mid_grp, grp, d_pair_out, (HIDDEN, INTER)),
                &red,
                None,
                &[],
            )
            .unwrap();
        }
        let exp_m: Vec<f32> = (0..M)
            .flat_map(|t| {
                let (r0, r1) = (routes[t * 2], routes[t * 2 + 1]);
                ref_row(
                    &x_m[t * HIDDEN..(t + 1) * HIDDEN],
                    &[r0.2 as i32, r1.2 as i32],
                    &[r0.3, r1.3],
                    &res_m[t * HIDDEN..(t + 1) * HIDDEN],
                    caps,
                )
            })
            .collect();
        g.sync_assert_f16(
            &format!("moe_w4a16_g32_asym_grouped_xmx cap={}", caps.0),
            d_ym,
            &exp_m,
            0.05,
            0.9999,
        );
    }
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU and compiled zebin_pack"]
fn live_a770_w4a16_g32_asym_linear_m1_verify_small_and_slm_prefill() {
    let mut g = GpuTestCtx::new();
    for (m, n, k, res, tol) in [
        (1, 272, 512, false, 0.02),
        (1, 64, 96, true, 0.02),
        (4, 272, 512, true, 0.03),
        (7, 64, 96, false, 0.03),
        (12, 272, 256, true, 0.03),
        (15, 64, 96, true, 0.03),
        (64, 272, 384, false, 0.04),
        (64, 64, 96, true, 0.04),
        (133, 272, 256, true, 0.04),
    ] {
        check_linear_case(&mut g, m, n, k, res, tol);
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU and compiled zebin_pack"]
fn live_a770_w4a16_g32_asym_fused_gate_up_silu_all_m_tiers() {
    let mut g = GpuTestCtx::new();
    for (m, inter, hidden, tol) in [
        (1, 256, 512, 0.03),
        (1, 64, 96, 0.03),
        (4, 256, 512, 0.04),
        (5, 64, 96, 0.04),
        (12, 256, 256, 0.04),
        (64, 256, 256, 0.05),
        (71, 64, 96, 0.05),
    ] {
        check_fused_gate_up_case(&mut g, m, inter, hidden, tol);
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU and compiled zebin_pack"]
fn live_a770_moe_w4a16_g32_asym_m1_softcap_indirect_and_grouped_xmx() {
    let mut g = GpuTestCtx::new();
    run_moe_m1_and_grouped_suite(&mut g);
    g.finish();
}

//! Live Intel Arc A770 parity tests for `W4A16_G32_ASYM` (`5.00 bpw`, unsigned INT4 + FP16
//! `(scale, min)` group-32) dense linear, fused gate+up SwiGLU, and MoE kernels.

use half::f16;
use xedeek_core::quant::w4a16_g32_asym::{
    interleave_w4a16_g32_asym_gate_up, quantize_pack_w4a16_g32_asym, ref_gemm_w4a16_g32_asym,
};
use xedeek_l0::{
    MoeDownReduceArgs, MoeGroupedDownStage1Params, MoeGroupedGateUpParams, MoeKernels,
    MoeM1DownAccumParams, MoeM1GateUpParams, PinnedHostBuffer, W4a16G32AsymKernels,
};

use crate::harness::{cpu_softcap, f16_bits, f16_vec, f32_vec, sigmoid, silu, GpuTestCtx};
use crate::refs::GroupedMoeMeta;

fn pack_interleaved_gate_up_w4a16_g32_asym(
    gate_w: &[f32],
    up_w: &[f32],
    inter: usize,
    hidden: usize,
) -> (Vec<u32>, Vec<u16>) {
    let (g_qw, g_sm) = quantize_pack_w4a16_g32_asym(gate_w, inter, hidden).unwrap();
    let (u_qw, u_sm) = quantize_pack_w4a16_g32_asym(up_w, inter, hidden).unwrap();
    interleave_w4a16_g32_asym_gate_up(&g_qw, &g_sm, &u_qw, &u_sm, inter, hidden).unwrap()
}

fn ref_linear_f16(
    x: &[f16],
    qw: &[u32],
    sm: &[u16],
    m: usize,
    n: usize,
    k: usize,
    res: Option<&[f16]>,
) -> Vec<f32> {
    let mut y = ref_gemm_w4a16_g32_asym(&f16_bits(x), qw, sm, m, n, k).unwrap();
    for (idx, dst) in y.iter_mut().enumerate() {
        if let Some(r) = res {
            *dst += r[idx].to_f32();
        }
        *dst = f16::from_f32(*dst).to_f32();
    }
    y
}

fn check_linear_case(g: &mut GpuTestCtx, m: usize, n: usize, k: usize, with_res: bool, tol: f32) {
    let x = f16_vec(m * k, 19 + m, 0.75);
    let w = f32_vec(n * k, 43 + n, 0.18, 0.03);
    let (qw, sm) = quantize_pack_w4a16_g32_asym(&w, n, k).unwrap();
    let res = f16_vec(m * n, 211 + k, 0.45);
    let d_x = g.upload(&x);
    let d_qw = g.upload(&qw);
    let d_sm = g.upload(&sm);
    let d_res = g.upload(&res);
    let d_y = g.alloc(m * n * 2);

    W4a16G32AsymKernels::new(&g.catalog)
        .w4a16_g32_asym_linear(
            g.rt.compute().unwrap(),
            d_x.addr,
            d_qw.addr,
            d_sm.addr,
            d_y.addr,
            m as i32,
            n as i32,
            k as i32,
            with_res.then_some(d_res.addr),
            None,
            &[],
        )
        .unwrap();
    let exp = ref_linear_f16(&x, &qw, &sm, m, n, k, with_res.then_some(&res));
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
    let gate_w = f32_vec(inter * hidden, 101 + inter, 0.08, 0.0);
    let up_w = f32_vec(inter * hidden, 503 + hidden, 0.08, 0.0);
    let (g_qw, g_sm) = quantize_pack_w4a16_g32_asym(&gate_w, inter, hidden).unwrap();
    let (u_qw, u_sm) = quantize_pack_w4a16_g32_asym(&up_w, inter, hidden).unwrap();
    let (qw_int, sm_int) = pack_interleaved_gate_up_w4a16_g32_asym(&gate_w, &up_w, inter, hidden);

    let d_x = g.upload(&x);
    let d_qw = g.upload(&qw_int);
    let d_sm = g.upload(&sm_int);
    let d_out = g.alloc(m * inter * 2);

    W4a16G32AsymKernels::new(&g.catalog)
        .w4a16_g32_asym_fused_gate_up_silu(
            g.rt.compute().unwrap(),
            d_x.addr,
            d_qw.addr,
            d_sm.addr,
            d_out.addr,
            m as i32,
            inter as i32,
            hidden as i32,
            None,
            &[],
        )
        .unwrap();

    let g_ref = ref_gemm_w4a16_g32_asym(&f16_bits(&x), &g_qw, &g_sm, m, inter, hidden).unwrap();
    let u_ref = ref_gemm_w4a16_g32_asym(&f16_bits(&x), &u_qw, &u_sm, m, inter, hidden).unwrap();
    let exp: Vec<f32> = g_ref
        .iter()
        .zip(&u_ref)
        .map(|(&gv, &uv)| f16::from_f32(silu(gv) * uv).to_f32())
        .collect();
    g.sync_assert_f16(
        &format!("w4a16_g32_asym_gate_up_silu M={m} inter={inter} hidden={hidden}"),
        d_out,
        &exp,
        tol,
        0.9999,
    );
}

fn ref_moe_m1(
    x: &[f16],
    slots: &[i32],
    wts: &[f32],
    gu: &[(Vec<u32>, Vec<u16>)],
    dn: &[(Vec<u32>, Vec<u16>)],
    res: &[f16],
    hidden: usize,
    inter: usize,
    gate_cap: f32,
    up_cap: f32,
) -> Vec<f32> {
    let mut acc = vec![0.0f32; hidden];
    for (&slot, &rw) in slots.iter().zip(wts).filter(|(&s, _)| s >= 0) {
        let s = slot as usize;
        let gu_y = ref_gemm_w4a16_g32_asym(&f16_bits(x), &gu[s].0, &gu[s].1, 1, 2 * inter, hidden)
            .unwrap();
        let mut mid = vec![f16::ZERO; inter];
        for t in 0..(inter / 16) {
            for i in 0..16 {
                let g_raw = gu_y[2 * t * 16 + i];
                let u_raw = gu_y[(2 * t + 1) * 16 + i];
                let val = cpu_softcap(g_raw, gate_cap)
                    * sigmoid(g_raw.clamp(-60.0, 60.0))
                    * cpu_softcap(u_raw, up_cap);
                mid[t * 16 + i] = f16::from_f32(val);
            }
        }
        let dn_y =
            ref_gemm_w4a16_g32_asym(&f16_bits(&mid), &dn[s].0, &dn[s].1, 1, hidden, inter).unwrap();
        for (dst, &v) in acc.iter_mut().zip(&dn_y) {
            *dst += v * rw;
        }
    }
    acc.iter()
        .zip(res)
        .map(|(&v, &r)| f16::from_f32(v + r.to_f32()).to_f32())
        .collect()
}

fn run_moe_m1_and_grouped_suite(g: &mut GpuTestCtx) {
    const HIDDEN: usize = 256;
    const INTER: usize = 96; // exercises K % 64 == 32 padded stride on down_proj!
    const TOP_K: usize = 3;

    let (x_f16, res_f16) = (f16_vec(HIDDEN, 13, 0.7), f16_vec(HIDDEN, 97, 0.4));
    let gu: Vec<_> = (0..3)
        .map(|s| {
            pack_interleaved_gate_up_w4a16_g32_asym(
                &f32_vec(INTER * HIDDEN, s * 70_000 + 11, 0.06, 0.0),
                &f32_vec(INTER * HIDDEN, s * 70_000 + 35_000, 0.06, 0.0),
                INTER,
                HIDDEN,
            )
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

    let d_x = g.upload(&x_f16);
    let d_res = g.upload(&res_f16);
    let d_gu_qw = g.upload(&gu.iter().flat_map(|v| &v.0).copied().collect::<Vec<_>>());
    let d_gu_sm = g.upload(&gu.iter().flat_map(|v| &v.1).copied().collect::<Vec<_>>());
    let d_dn_qw = g.upload(&dn.iter().flat_map(|v| &v.0).copied().collect::<Vec<_>>());
    let d_dn_sm = g.upload(&dn.iter().flat_map(|v| &v.1).copied().collect::<Vec<_>>());

    for (gate_cap, up_cap) in [(0.0f32, 0.0f32), (25.0f32, 25.0f32)] {
        let slots = [1i32, 0, -1];
        let wts = [0.58f32, 0.42, 0.0];
        let d_slots = g.upload(&slots);
        let d_wts = g.upload(&wts);
        let d_mid = g.alloc_zeroed(TOP_K * INTER * 2);
        let d_y = g.alloc(HIDDEN * 2);

        let moe = MoeKernels::new(&g.catalog);
        let c = g.rt.compute().unwrap();
        moe.moe_w4a16_g32_asym_gate_up_swiglu(
            c,
            &MoeM1GateUpParams {
                x: d_x.addr,
                experts_qw: d_gu_qw.addr,
                experts_sc: d_gu_sm.addr,
                active_expert_ids: d_slots.addr,
                out_mid: d_mid.addr,
                inter: INTER as i32,
                act_p0: gate_cap,
                act_p1: up_cap,
                ..Default::default()
            },
            (TOP_K as i32, HIDDEN as i32),
            0,
            None,
            &[],
        )
        .unwrap();
        moe.moe_w4a16_g32_asym_down_accum(
            c,
            &MoeM1DownAccumParams {
                x_mid: d_mid.addr,
                experts_qw: d_dn_qw.addr,
                experts_sc: d_dn_sm.addr,
                active_expert_ids: d_slots.addr,
                active_expert_weights: d_wts.addr,
                residual_add: d_res.addr,
                y: d_y.addr,
                num_active: TOP_K as i32,
                hidden: HIDDEN as i32,
                inter: INTER as i32,
                ..Default::default()
            },
            0,
            None,
            &[],
        )
        .unwrap();
        let exp = ref_moe_m1(
            &x_f16, &slots, &wts, &gu, &dn, &res_f16, HIDDEN, INTER, gate_cap, up_cap,
        );
        g.sync_assert_f16(
            &format!("moe_w4a16_g32_asym_m1 cap={gate_cap}"),
            d_y,
            &exp,
            0.03,
            0.9999,
        );

        // Indirect USM pointer table parity (`0x4000 | idx`, slot 1 pinned host USM)
        let (h_gu_qw, h_gu_sm) = (g.pin(&gu[1].0), g.pin(&gu[1].1));
        let (h_dn_qw, h_dn_sm) = (g.pin(&dn[1].0), g.pin(&dn[1].1));
        let mut plane = |dev0: u64, host1: &PinnedHostBuffer| {
            let h1 = host1.as_bytes().as_ptr() as u64;
            g.upload([dev0.to_le_bytes(), h1.to_le_bytes()].as_flattened())
                .addr
        };
        let ind_gu_qw = plane(d_gu_qw.addr, &h_gu_qw);
        let ind_gu_sm = plane(d_gu_sm.addr, &h_gu_sm);
        let ind_dn_qw = plane(d_dn_qw.addr, &h_dn_qw);
        let ind_dn_sm = plane(d_dn_sm.addr, &h_dn_sm);
        let d_ind_slots = g.upload(&[0x4001i32, 0x4000, -1]);
        let d_ind_mid = g.alloc_zeroed(TOP_K * INTER * 2);
        let d_ind_y = g.alloc(HIDDEN * 2);
        let moe = MoeKernels::new(&g.catalog);
        let c = g.rt.compute().unwrap();
        moe.moe_w4a16_g32_asym_gate_up_swiglu(
            c,
            &MoeM1GateUpParams {
                x: d_x.addr,
                experts_qw: ind_gu_qw,
                experts_sc: ind_gu_sm,
                active_expert_ids: d_ind_slots.addr,
                out_mid: d_ind_mid.addr,
                inter: INTER as i32,
                act_p0: gate_cap,
                act_p1: up_cap,
                ..Default::default()
            },
            (TOP_K as i32, HIDDEN as i32),
            0,
            None,
            &[],
        )
        .unwrap();
        moe.moe_w4a16_g32_asym_down_accum(
            c,
            &MoeM1DownAccumParams {
                x_mid: d_ind_mid.addr,
                experts_qw: ind_dn_qw,
                experts_sc: ind_dn_sm,
                active_expert_ids: d_ind_slots.addr,
                active_expert_weights: d_wts.addr,
                residual_add: d_res.addr,
                y: d_ind_y.addr,
                num_active: TOP_K as i32,
                hidden: HIDDEN as i32,
                inter: INTER as i32,
                ..Default::default()
            },
            0,
            None,
            &[],
        )
        .unwrap();
        g.sync();
        assert_eq!(
            g.download::<u16>(d_ind_y, HIDDEN),
            g.download::<u16>(d_y, HIDDEN),
            "indirect USM MoE W4A16_G32_ASYM mismatch (cap={gate_cap})",
        );
    }

    // Grouped multi-token XMX prefill (M = 10, TOP_K = 2; expert 0 gets 9 tokens -> >8 DPAS chunking!)
    const M: usize = 10;
    const GK: usize = 2;
    let x_m = f16_vec(M * HIDDEN, 313, 0.7);
    let res_m = f16_vec(M * HIDDEN, 719, 0.35);
    let routes = [
        (0, 0, 0, 0.60f32),
        (0, 1, 1, 0.40),
        (1, 0, 0, 0.55),
        (1, 1, 2, 0.45),
        (2, 0, 0, 0.70),
        (2, 1, 1, 0.30),
        (3, 0, 0, 0.50),
        (3, 1, 2, 0.50),
        (4, 0, 0, 0.65),
        (4, 1, 1, 0.35),
        (5, 0, 0, 0.45),
        (5, 1, 2, 0.55),
        (6, 0, 0, 0.80),
        (6, 1, 1, 0.20),
        (7, 0, 0, 0.52),
        (7, 1, 2, 0.48),
        (8, 0, 0, 0.61),
        (8, 1, 1, 0.39),
        (9, 0, 1, 0.57),
        (9, 1, 2, 0.43),
    ];
    let meta = GroupedMoeMeta::from_routes(3, M, GK, M, routes);
    let group_bufs = meta.upload_bufs(g);
    let d_xm = g.upload(&x_m);
    let d_resm = g.upload(&res_m);
    let d_tok_cnt = g.upload(&meta.tok_hot_cnt);
    let d_tok_pids = g.upload(&meta.tok_hot_pair_ids);
    let d_mid_grp = g.alloc_zeroed(M * GK * INTER * 2);
    let d_pair_out = g.alloc_zeroed(M * GK * HIDDEN * 2);
    let d_ym = g.alloc(M * HIDDEN * 2);

    for (gate_cap, up_cap) in [(0.0f32, 0.0f32), (30.0f32, 30.0f32)] {
        let moe = MoeKernels::new(&g.catalog);
        let c = g.rt.compute().unwrap();
        moe.moe_w4a16_g32_asym_gate_up_swiglu_grouped(
            c,
            &MoeGroupedGateUpParams {
                x: d_xm.addr,
                experts_qw: d_gu_qw.addr,
                experts_sc: d_gu_sm.addr,
                group_slots: group_bufs.slots,
                group_tok_cnt: group_bufs.tok_cnt,
                group_tok_ids: group_bufs.tok_ids,
                group_pair_ids: group_bufs.pair_ids,
                out_mid: d_mid_grp.addr,
                num_groups: meta.slots.len() as i32,
                group_stride: M as i32,
                inter: INTER as i32,
                hidden: HIDDEN as i32,
                act_p0: gate_cap,
                act_p1: up_cap,
                ..Default::default()
            },
            None,
            &[],
        )
        .unwrap();
        moe.moe_w4a16_g32_asym_down_grouped_accum(
            c,
            &MoeGroupedDownStage1Params {
                x_mid: d_mid_grp.addr,
                experts_qw: d_dn_qw.addr,
                experts_sc: d_dn_sm.addr,
                group_slots: group_bufs.slots,
                group_tok_cnt: group_bufs.tok_cnt,
                group_pair_ids: group_bufs.pair_ids,
                group_tok_wts: group_bufs.tok_wts,
                pair_out_half: d_pair_out.addr,
                num_groups: meta.slots.len() as i32,
                group_stride: M as i32,
                hidden: HIDDEN as i32,
                inter: INTER as i32,
                ..Default::default()
            },
            &MoeDownReduceArgs {
                pair_out_half: d_pair_out.addr,
                tok_hot_cnt: d_tok_cnt.addr,
                tok_hot_pair_ids: d_tok_pids.addr,
                y: d_ym.addr,
                m: M as i32,
                top_k: GK as i32,
                hidden: HIDDEN as i32,
                residual_add: Some(d_resm.addr),
            },
            None,
            &[],
        )
        .unwrap();

        let mut exp_m = Vec::with_capacity(M * HIDDEN);
        for tok in 0..M {
            let r0 = routes[tok * 2];
            let r1 = routes[tok * 2 + 1];
            let row = ref_moe_m1(
                &x_m[tok * HIDDEN..(tok + 1) * HIDDEN],
                &[r0.2 as i32, r1.2 as i32],
                &[r0.3, r1.3],
                &gu,
                &dn,
                &res_m[tok * HIDDEN..(tok + 1) * HIDDEN],
                HIDDEN,
                INTER,
                gate_cap,
                up_cap,
            );
            exp_m.extend_from_slice(&row);
        }
        g.sync_assert_f16(
            &format!("moe_w4a16_g32_asym_grouped_xmx cap={gate_cap}"),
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
    check_linear_case(&mut g, 1, 272, 512, false, 0.02);
    check_linear_case(&mut g, 1, 64, 96, true, 0.02);
    check_linear_case(&mut g, 4, 272, 512, true, 0.03);
    check_linear_case(&mut g, 7, 64, 96, false, 0.03);
    check_linear_case(&mut g, 12, 272, 256, true, 0.03);
    check_linear_case(&mut g, 15, 64, 96, true, 0.03);
    check_linear_case(&mut g, 64, 272, 384, false, 0.04);
    check_linear_case(&mut g, 64, 64, 96, true, 0.04);
    check_linear_case(&mut g, 133, 272, 256, true, 0.04);
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU and compiled zebin_pack"]
fn live_a770_w4a16_g32_asym_fused_gate_up_silu_all_m_tiers() {
    let mut g = GpuTestCtx::new();
    check_fused_gate_up_case(&mut g, 1, 256, 512, 0.03);
    check_fused_gate_up_case(&mut g, 1, 64, 96, 0.03);
    check_fused_gate_up_case(&mut g, 4, 256, 512, 0.04);
    check_fused_gate_up_case(&mut g, 5, 64, 96, 0.04);
    check_fused_gate_up_case(&mut g, 12, 256, 256, 0.04);
    check_fused_gate_up_case(&mut g, 64, 256, 256, 0.05);
    check_fused_gate_up_case(&mut g, 71, 64, 96, 0.05);
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU and compiled zebin_pack"]
fn live_a770_moe_w4a16_g32_asym_m1_softcap_indirect_and_grouped_xmx() {
    let mut g = GpuTestCtx::new();
    run_moe_m1_and_grouped_suite(&mut g);
    g.finish();
}

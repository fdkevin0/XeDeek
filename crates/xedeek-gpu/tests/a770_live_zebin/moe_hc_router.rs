use std::rc::Rc;

use xedeek_core::quant::w3a16::ref_gemv_w3a16_g64_f16;
use xedeek_core::quant::w4a16::ref_gemm_w4a16_g128;
use xedeek_gpu::{
    HotKernel, KernelUnit, LaunchArgs, MiscKernels, MoeDownReduceHcInjectParams, MoeKernels,
    MoeW4a16DownAccumHcInjectParams, MoeW4a16DownMbHcInjectParams, W4a16HcInjectArgs, W4a16Kernels,
};

use crate::harness::{
    assert_parity, assert_rows_match_single, f16_bits, f16_vec, f32_vec, find_esimd, largs,
    max_abs_err_f32, pack_interleaved_gate_up_w3a16, pod, quantize_pack_w4a16_g128,
    ref_w4a16_linear, router_s1_params, router_s2_meta_params, router_s2_params, DevHandle,
    GpuTestCtx, MoeBank, MoeGrp,
};
use crate::refs::{
    build_w4_expert_bank, find_router_s2_base, ref_hc4_post_inject, ref_moe_m1_swiglu,
    GroupedMoeMeta,
};

struct RouterFixture {
    e: usize,
    hidden: usize,
    sh_inter: usize,
    d_x: DevHandle,
    d_rw: DevHandle,
    d_rb: DevHandle,
    d_sh_qw: DevHandle,
    d_sh_sc: DevHandle,
    d_logits: (DevHandle, DevHandle),
    d_mid: (DevHandle, DevHandle),
}

impl RouterFixture {
    fn new(g: &mut GpuTestCtx, max_m: usize, e: usize, hidden: usize, sh_inter: usize) -> Self {
        let (sh_qw, sh_sc) = quantize_pack_w4a16_g128(
            &f32_vec(2 * sh_inter * hidden, 509, 0.35, 0.0),
            2 * sh_inter,
            hidden,
        );
        Self {
            e,
            hidden,
            sh_inter,
            d_x: g.upload(&f16_vec(max_m * hidden, 17, 0.7)),
            d_rw: g.upload(&f16_vec(e * hidden, 101, 0.4)),
            d_rb: g.upload(&f32_vec(e, 303, 0.25, 0.0)),
            d_sh_qw: g.upload(&sh_qw),
            d_sh_sc: g.upload(&sh_sc),
            d_logits: g.alloc_pair(max_m * e * 4),
            d_mid: g.alloc_pair(max_m * sh_inter * 2),
        }
    }

    fn s1_args(&self, logits: DevHandle, mid: DevHandle, wgs: usize) -> LaunchArgs {
        self.s1_args_m(logits, mid, wgs, 1)
    }

    fn s1_args_m(&self, logits: DevHandle, mid: DevHandle, wgs: usize, m: usize) -> LaunchArgs {
        let mut p = router_s1_params(
            (self.d_x.addr, self.d_rw.addr, self.d_rb.addr, logits.addr),
            (self.d_sh_qw.addr, self.d_sh_sc.addr, mid.addr),
            wgs,
            (self.e, self.hidden, self.sh_inter),
        );
        p.m = m as i32;
        LaunchArgs::new().pod_bytes(&p.to_le_bytes())
    }
}

fn down_mb_hc_params(
    x_mid: u64,
    w: MoeBank,
    g: MoeGrp,
    t: (u64, u64, u64),
    sh: (u64, u64, u64, u64),
    d: (usize, usize),
) -> MoeW4a16DownMbHcInjectParams {
    pod!(MoeW4a16DownMbHcInjectParams;
        x_mid = x_mid, experts_qw = w.0, experts_sc = w.1, group_slots = g.0[0], group_tok_cnt = g.0[1],
        tok_hot_cnt = t.0, group_pair_ids = g.0[3], group_tok_wts = g.0[4], x_hc = t.1, mlp_post = t.2,
        sh_post = sh.0, shared_mid = sh.1, shared_dn_qw = sh.2, shared_dn_sc = sh.3, num_groups = g.1,
        inter = d.1 as i32, hidden = d.0 as i32, mlp_post_stride = 4, sh_post_stride = if sh.0 != 0 { 4 } else { 0 })
}

fn down_accum_hc_params(
    x_mid: u64,
    w: MoeBank,
    iw: (u64, u64),
    xm: (u64, u64),
    sh: (u64, u64, u64, u64, u64),
    d: (usize, usize, usize),
) -> MoeW4a16DownAccumHcInjectParams {
    pod!(MoeW4a16DownAccumHcInjectParams;
        x_mid = x_mid, experts_qw = w.0, experts_sc = w.1, active_expert_ids = iw.0,
        active_expert_weights = iw.1, x_hc = xm.0, mlp_post = xm.1, shared_out = sh.0,
        sh_post = sh.1, shared_mid = sh.2, shared_dn_qw = sh.3, shared_dn_sc = sh.4,
        num_active = d.0 as i32, inter = d.2 as i32, hidden = d.1 as i32)
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
#[expect(
    clippy::too_many_lines,
    reason = "existing long integration test function"
)]
fn live_a770_family2_moe_w3a16_gate_up_and_w4a16_down() {
    let mut g = GpuTestCtx::new();
    const HIDDEN: usize = 256;
    const INTER: usize = 128;
    const TOP_K: usize = 3;

    let (x_f16, res_f16) = (f16_vec(HIDDEN, 11, 0.7), f16_vec(HIDDEN, 99, 0.4));
    let gu: Vec<_> = (0..2)
        .map(|s| {
            pack_interleaved_gate_up_w3a16(
                &f32_vec(INTER * HIDDEN, s * 100_000, 0.3, 0.0),
                &f32_vec(INTER * HIDDEN, s * 100_000 + 50_000, 0.3, 0.0),
                INTER,
                HIDDEN,
            )
        })
        .collect();
    let dn: Vec<_> = (0..2)
        .map(|s| {
            quantize_pack_w4a16_g128(
                &f32_vec(HIDDEN * INTER, s * 100_000 + 80_000, 0.25, 0.0),
                HIDDEN,
                INTER,
            )
        })
        .collect();
    let (d_x, d_res, gu_w, dn_w) = (
        g.up(&x_f16),
        g.up(&res_f16),
        g.upload_bank(&gu),
        g.upload_bank(&dn),
    );
    let (d_routed_ids, d_routed_wts) = (g.up(&[2i32, 5, 7]), g.up(&[0.45f32, 0.20, 0.35]));
    let ((d_hot_slots, d_hot_wts), d_hot_cnt) = (g.alloc_pair(TOP_K * 4), g.alloc(4));

    let run = |g: &mut GpuTestCtx, tag: i16, gw: MoeBank, dw: MoeBank| {
        let d_slot_tbl = g.up(&[-1, -1, tag + 1, -1, -1, -1, -1, tag]);
        let (d_out_mid, d_y) = (g.alloc_zeroed(TOP_K * INTER * 2), g.alloc(HIDDEN * 2));
        {
            let (moe, c) = (MoeKernels::new(&g.catalog), g.rt.compute().unwrap());
            moe.moe_build_hot_pack_dev(
                c,
                d_routed_ids,
                d_routed_wts,
                None,
                d_slot_tbl,
                d_hot_slots.addr,
                d_hot_wts.addr,
                Some(d_hot_cnt.addr),
                TOP_K as i32,
                None,
                &[],
            )
            .unwrap();
            moe.moe_w3a16_gate_up_swiglu(
                c,
                &gw.m1_gu(d_x, d_hot_slots.addr, d_out_mid.addr, INTER, (0.0, 0.0)),
                (TOP_K as i32, HIDDEN as i32),
                0,
                None,
                &[],
            )
            .unwrap();
            moe.moe_w4a16_down_accum(
                c,
                &dw.m1_dn(
                    d_out_mid.addr,
                    (d_hot_slots.addr, d_hot_wts.addr),
                    (d_res, d_y.addr),
                    (TOP_K, HIDDEN, INTER),
                ),
                0,
                None,
                &[],
            )
            .unwrap();
        }
        g.sync();
        let t = i32::from(tag);
        assert_eq!(
            (
                g.download::<i32>(d_hot_cnt, 1),
                g.download::<i32>(d_hot_slots, TOP_K),
                g.download::<f32>(d_hot_wts, TOP_K)
            ),
            (vec![2], vec![t + 1, t, -1], vec![0.45, 0.35, 0.0])
        );
        (d_out_mid, d_y)
    };

    let (flat_mid, flat_y) = run(&mut g, 0, gu_w, dn_w);
    let exp = ref_moe_m1_swiglu(
        &x_f16,
        &[1, 0, -1],
        &[0.45, 0.35, 0.0],
        &res_f16,
        HIDDEN,
        INTER,
        (0.0, 0.0),
        |s, x| {
            let mut out = vec![0.0f32; 2 * INTER];
            ref_gemv_w3a16_g64_f16(
                &f16_bits(x),
                &gu[s].0,
                &gu[s].1,
                2 * INTER,
                HIDDEN,
                &mut out,
            )
            .unwrap();
            out
        },
        |s, mid| ref_gemm_w4a16_g128(&f16_bits(mid), &dn[s].0, &dn[s].1, 1, HIDDEN, INTER).unwrap(),
    );
    g.sync_assert_f16("moe_w3a16_gu_w4a16_dn", flat_y, &exp, 0.05, 0.9999);

    g.catalog.require_indirect_moe().unwrap();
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
    let (ind_mid, ind_y) = run(&mut g, 0x4000, MoeBank(igq, igs, 0), MoeBank(idq, ids, 0));
    g.assert_bit_exact_bytes(
        "indirect_w3gu_w4dn",
        &[
            ("mid", ind_mid, flat_mid, TOP_K * INTER * 2),
            ("y", ind_y, flat_y, HIDDEN * 2),
        ],
    );
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_moe_w4a16_down_m2_hc_inject_parity() {
    let mut g = GpuTestCtx::new();
    let (hidden, inter) = (2048usize, 512usize);
    let (all_qw, all_sc) = build_w4_expert_bank(6, hidden, inter, 12000, 90000, 0.04);
    let (sh_qw, sh_sc) =
        quantize_pack_w4a16_g128(&f32_vec(hidden * inter, 990_000, 0.04, 0.0), hidden, inter);
    let (h_x_mid, h_sh_mid, h_xhc_init) = (
        f16_vec(8 * inter, 410_000, 0.25),
        f16_vec(2 * inter, 420_000, 0.25),
        f16_vec(8 * hidden, 510_000, 0.3),
    );
    let (h_mlp_post, h_sh_post) = (f32_vec(8, 710_000, 0.5, 0.5), f32_vec(8, 760_000, 0.4, 0.3));
    let meta = GroupedMoeMeta::from_groups(
        &[
            (0, &[(0, 0, 0.30), (1, 4, 0.28)]),
            (2, &[(0, 1, 0.25), (1, 5, 0.22)]),
            (1, &[(0, 2, 0.25)]),
            (3, &[(0, 3, 0.20)]),
            (4, &[(1, 6, 0.27)]),
            (5, &[(1, 7, 0.23)]),
        ],
        8,
    );
    let (w, grp, d_xhc) = (
        MoeBank(g.up(&all_qw), g.up(&all_sc), 0),
        meta.upload_bufs(&mut g),
        g.upload(&h_xhc_init),
    );
    let p = down_mb_hc_params(
        g.up(&h_x_mid),
        w,
        grp,
        (g.up(&[4i32, 4]), d_xhc.addr, g.up(&h_mlp_post)),
        (
            g.up(&h_sh_post),
            g.up(&h_sh_mid),
            g.up(&sh_qw),
            g.up(&sh_sc),
        ),
        (hidden, inter),
    );
    MoeKernels::new(&g.catalog)
        .moe_w4a16_down_mb_hc_inject(g.rt.compute().unwrap(), &p, 2, 0, None, &[])
        .unwrap();

    let (qw_s, sc_s) = ((hidden * inter) / 8, hidden * (inter / 128));
    let mut moe_ref = vec![0.0f32; 2 * hidden];
    for gi in 0..meta.slots.len() {
        let s = meta.slots[gi] as usize;
        for p in 0..meta.cnt[gi] as usize {
            let (tok, pid, wt) = (
                meta.tok_ids[gi * 8 + p] as usize,
                meta.pair_ids[gi * 8 + p] as usize,
                meta.tok_wts[gi * 8 + p],
            );
            for (h, &v) in ref_w4a16_linear(
                &h_x_mid[pid * inter..(pid + 1) * inter],
                &all_qw[s * qw_s..(s + 1) * qw_s],
                &all_sc[s * sc_s..(s + 1) * sc_s],
                1,
                hidden,
                inter,
                None,
            )
            .iter()
            .enumerate()
            {
                moe_ref[tok * hidden + h] += v * wt;
            }
        }
    }
    let sh_ys: Vec<_> = (0..2)
        .map(|t| {
            ref_w4a16_linear(
                &h_sh_mid[t * inter..(t + 1) * inter],
                &sh_qw,
                &sh_sc,
                1,
                hidden,
                inter,
                None,
            )
        })
        .collect();
    g.sync_assert_f16(
        "moe_w4a16_down_m2_hc_inject",
        d_xhc,
        &ref_hc4_post_inject(
            &h_xhc_init,
            &moe_ref,
            &h_mlp_post,
            &sh_ys,
            &h_sh_post,
            2,
            hidden,
        ),
        0.02,
        0.99999,
    );
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU and compiled .zebin_pack"]
fn live_a770_w4a16_linear_hc_inject_parity() {
    let mut g = GpuTestCtx::new();
    let (n, k, max_m) = (2048usize, 1024usize, 2usize);
    let (h_qw, h_sc) = quantize_pack_w4a16_g128(&f32_vec(n * k, 5000, 0.04, 0.0), n, k);
    let h_x_hc_init = f16_vec(max_m * 4 * n, 200_000, 0.3);
    let (d_x, d_qw, d_sc, d_post) = (
        g.upload(&f16_vec(max_m * k, 1000, 0.2)),
        g.upload(&h_qw),
        g.upload(&h_sc),
        g.up(&f32_vec(max_m * 4, 300_000, 0.6, 0.5)),
    );
    let ((d_xhc_f, d_xhc_u), d_tmp_y) =
        (g.alloc_pair(h_x_hc_init.len() * 2), g.alloc(max_m * n * 2));

    for (m, post_stride) in [(1usize, 0i32), (2, 4), (2, 0)] {
        g.write(d_xhc_f, &h_x_hc_init);
        g.write(d_xhc_u, &h_x_hc_init);
        let p = pod!(exact W4a16HcInjectArgs;
            x = d_x.addr, qweight = d_qw.addr, scales = d_sc.addr, x_hc = d_xhc_f.addr,
            hc_post = d_post, hc_post_stride = post_stride, m = m as i32, n = n as i32, k = k as i32);
        W4a16Kernels::new(&g.catalog)
            .w4a16_linear_hc_inject(g.rt.compute().unwrap(), &p, None, &[])
            .unwrap();
        g.launch_w4a16_linear(d_x, d_qw, d_sc, d_tmp_y, m, n, k);
        let slices: Vec<(u64, u64, i32)> = if post_stride == 4 || m == 1 {
            vec![(d_tmp_y.addr, d_xhc_u.addr, m as i32)]
        } else {
            (0..m)
                .map(|ti| {
                    (
                        d_tmp_y.addr + (ti * n * 2) as u64,
                        d_xhc_u.addr + (ti * 4 * n * 2) as u64,
                        1,
                    )
                })
                .collect()
        };
        let (misc, c) = (MiscKernels::new(&g.catalog), g.rt.compute().unwrap());
        for (bo, xhc, rows) in slices {
            misc.hc_block_inject(c, xhc, bo, d_post, xhc, n as i32, rows, None)
                .unwrap();
        }
        g.sync();
        g.assert_f16_pair(
            &format!("w4a16_linear_hc_inject M={m} stride={post_stride}"),
            d_xhc_f,
            d_xhc_u,
            m * 4 * n,
            1e-3,
            0.99999,
        );
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU and compiled .zebin_pack"]
#[expect(
    clippy::too_many_lines,
    reason = "existing long integration test function"
)]
fn live_a770_moe_w4a16_down_accum_hc_inject_parity() {
    let mut g = GpuTestCtx::new();
    let (hidden, inter, top_k, m2) = (2048usize, 512usize, 4usize, 2usize);
    let (all_qw, all_sc) = build_w4_expert_bank(8, hidden, inter, 10000, 100_000, 0.04);
    let h_xhc_init = f16_vec(8 * hidden, 500_000, 0.3);
    let (sh_qw, sh_sc) =
        quantize_pack_w4a16_g128(&f32_vec(hidden * inter, 900_000, 0.04, 0.0), hidden, inter);

    let dn_w = MoeBank(g.up(&all_qw), g.up(&all_sc), 0);
    let (d_sh_qw, d_sh_sc, d_sh_mid) = (
        g.upload(&sh_qw),
        g.upload(&sh_sc),
        g.upload(&f16_vec(m2 * inter, 950_000, 0.25)),
    );
    let (d_x_mid, d_ids, d_wts) = (
        g.up(&f16_vec(top_k * inter, 400_000, 0.25)),
        g.up(&[1i32, 3, 5, 7]),
        g.up(&[0.35f32, 0.25, 0.22, 0.18]),
    );
    let ((d_xhc_f, d_xhc_u), d_moe_out) =
        (g.alloc_pair(h_xhc_init.len() * 2), g.alloc(2 * hidden * 2));
    let (d_sh_out, d_mlp_post, d_sh_post) = (
        g.upload(&f16_vec(2 * hidden, 600_000, 0.2)),
        g.upload(&f32_vec(8, 700_000, 0.5, 0.5)),
        g.upload(&f32_vec(8, 750_000, 0.4, 0.3)),
    );
    let (d_pair_out, d_tok_cnt, d_tok_pairs) = (
        g.upload(&f16_vec(m2 * top_k * hidden, 800_000, 0.15)),
        g.upload(&[top_k as i32; 2]),
        g.upload(&(0..(m2 * top_k) as i32).collect::<Vec<_>>()),
    );
    let cat = Rc::clone(&g.catalog);
    let k_red2 = cat
        .hot_kernel(HotKernel::MoeW4a16DownReduceStage2 { vec64: true })
        .unwrap();
    let (num_chunks, num_wgs_x) = ((hidden / 64) as i32, (hidden / 64).div_ceil(8) as u32);
    let red_args = largs![i32: num_chunks, buf: g.buf(d_tok_cnt), buf: g.buf(d_tok_pairs), i32: top_k as i32, buf: g.buf(d_pair_out), i32: hidden as i32, null, buf: g.buf(d_moe_out)];

    for (label, m, folded_sh) in [
        ("moe_down_accum_hc_inject M=1", 1usize, false),
        ("moe_down_reduce_stage2_hc_inject M=2", m2, false),
        ("moe_down_accum_hc_inject_shared_dn M=1", 1, true),
        ("moe_down_reduce_stage2_hc_inject_shared_dn M=2", m2, true),
    ] {
        g.write(d_xhc_f, &h_xhc_init);
        g.write(d_xhc_u, &h_xhc_init);
        let (so, sm, sqw, ssc) = if folded_sh {
            (0, d_sh_mid.addr, d_sh_qw.addr, d_sh_sc.addr)
        } else {
            (d_sh_out.addr, 0, 0, 0)
        };
        {
            let (moe, c) = (MoeKernels::new(&g.catalog), g.rt.compute().unwrap());
            if m == 1 {
                let p = down_accum_hc_params(
                    d_x_mid,
                    dn_w,
                    (d_ids, d_wts),
                    (d_xhc_f.addr, d_mlp_post.addr),
                    (so, d_sh_post.addr, sm, sqw, ssc),
                    (top_k, hidden, inter),
                );
                moe.moe_w4a16_down_accum_hc_inject(c, &p, 0, None, &[])
                    .unwrap();
                moe.moe_w4a16_down_accum(
                    c,
                    &dn_w.m1_dn(
                        d_x_mid,
                        (d_ids, d_wts),
                        (0, d_moe_out.addr),
                        (top_k, hidden, inter),
                    ),
                    0,
                    None,
                    &[],
                )
                .unwrap();
            } else {
                let p = pod!(MoeDownReduceHcInjectParams;
                    pair_out_half = d_pair_out.addr, tok_hot_cnt = d_tok_cnt.addr, tok_hot_pair_ids = d_tok_pairs.addr,
                    x_hc = d_xhc_f.addr, mlp_post = d_mlp_post.addr, shared_out = so, sh_post = d_sh_post.addr,
                    shared_mid = sm, shared_dn_qw = sqw, shared_dn_sc = ssc, m = m as i32, top_k = top_k as i32,
                    hidden = hidden as i32, inter = if folded_sh { inter as i32 } else { 0 }, mlp_post_stride = 4, sh_post_stride = 4);
                if folded_sh {
                    moe.moe_w4a16_down_reduce_stage2_hc_inject_shared_dn(c, &p, 0, None, &[])
                        .unwrap();
                } else {
                    moe.moe_w4a16_down_reduce_stage2_hc_inject(c, &p, None, &[])
                        .unwrap();
                }
            }
        }
        if folded_sh {
            g.launch_w4a16_linear(d_sh_mid, d_sh_qw, d_sh_sc, d_sh_out, m, hidden, inter);
        }
        if m > 1 {
            g.launch(k_red2, (8, 1), (num_wgs_x, m as u32), &red_args);
        }
        MiscKernels::new(&cat)
            .hc_dual_block_inject_with_residual(
                g.rt.compute().unwrap(),
                d_xhc_u.addr,
                d_moe_out.addr,
                d_mlp_post.addr,
                Some(d_sh_out.addr),
                Some(d_sh_post.addr),
                d_xhc_u.addr,
                hidden as i32,
                m as i32,
                None,
            )
            .unwrap();
        g.sync();
        g.assert_f16_pair(label, d_xhc_f, d_xhc_u, m * 4 * hidden, 1e-3, 0.99999);
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_moe_router_stage1_with_shared_gu_parity() {
    let mut g = GpuTestCtx::new();
    let fx = RouterFixture::new(&mut g, 2, 256, 2048, 512);
    let num_sh_tiles = fx.sh_inter / 16;
    let cat = Rc::clone(&g.catalog);

    for m in [1usize, 2] {
        let k_fused = find_esimd(
            &cat,
            Some(if m > 1 {
                HotKernel::MoeRouterStage1WithSharedGuM4
            } else {
                HotKernel::MoeRouterStage1SharedGuGateM1
            }),
            KernelUnit::HcQsaPle,
            if m > 1 {
                "launch_moe_router_stage1_with_shared_gu_implILi4EE"
            } else {
                "launch_moe_router_stage1_shared_gu_gate_m1ERN"
            },
        );
        let k_router_u = cat
            .hot_kernel(HotKernel::MoeRouter512TopkStage1)
            .expect("unfused router stage1");
        let rwgs = fx.e.div_ceil(if m > 1 { 4 } else { 8 });
        let fused_args = fx.s1_args_m(fx.d_logits.0, fx.d_mid.0, rwgs, m);
        let router_u_args = largs![i32: m as i32, i32: (fx.hidden / 32) as i32, i32: fx.e as i32, i32: fx.hidden as i32, buf: g.buf(fx.d_rw), buf: g.buf(fx.d_x), buf: g.buf(fx.d_logits.1), buf: g.buf(fx.d_rb)];
        g.launch(
            k_fused,
            (16, 1),
            ((rwgs + num_sh_tiles) as u32, 1),
            &fused_args,
        );
        g.launch(
            k_router_u,
            (16, 1),
            (fx.e.div_ceil(4) as u32, 1),
            &router_u_args,
        );
        W4a16Kernels::new(&cat)
            .fused_w4a16_gate_up_silu(
                g.rt.compute().unwrap(),
                fx.d_x.addr,
                fx.d_sh_qw.addr,
                fx.d_sh_sc.addr,
                fx.d_mid.1.addr,
                m as i32,
                fx.sh_inter as i32,
                fx.hidden as i32,
            )
            .unwrap();
        g.sync();
        assert_parity(
            &format!("router_s1_shared_gu M={m} logits"),
            &g.download::<f32>(fx.d_logits.0, m * fx.e),
            &g.download::<f32>(fx.d_logits.1, m * fx.e),
            1e-4,
            0.9999999,
        );
        g.assert_f16_pair(
            &format!("router_s1_shared_gu M={m} mid"),
            fx.d_mid.0,
            fx.d_mid.1,
            m * fx.sh_inter,
            1e-4,
            0.9999999,
        );
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_rank6_dhc_and_moe_router_v2_parity_and_timing() {
    let mut g = GpuTestCtx::new();
    const E: usize = 256;
    const TOP_K: usize = 8;
    let fx = RouterFixture::new(&mut g, 1, E, 2048, 512);
    let (rsgw, rmp) = (
        g.up(&f16_vec(fx.hidden, 77, 0.3)),
        g.up(&[0.4f32, 0.8, 1.2, 1.6]),
    );
    let rsl = g.up(&(0..E)
        .map(|i| if i % 11 == 0 { -1 } else { i as i16 })
        .collect::<Vec<_>>());
    let [ids_b, ids_n, wts_b, wts_n, hs_b, hs_n, hw_b, hw_n] = [TOP_K * 4; 8].map(|b| g.alloc(b));
    let (sp_b, sp_n) = g.alloc_pair(16);
    let cat = Rc::clone(&g.catalog);
    let k_s1_u = cat
        .hot_kernel(HotKernel::MoeRouter512TopkStage1)
        .expect("unfused router stage1");
    let k_s1_n = find_esimd(
        &cat,
        Some(HotKernel::MoeRouterStage1SharedGuGateM1),
        KernelUnit::HcQsaPle,
        "launch_moe_router_stage1_shared_gu_gate_m1ERN",
    );
    let k_s2 = find_router_s2_base(&cat);
    let s2 =
        |l: DevHandle, id: DevHandle, w: DevHandle, sp: DevHandle, hs: DevHandle, hw: DevHandle| {
            LaunchArgs::new().pod_bytes(
                &router_s2_params(
                    (fx.d_x.addr, l.addr),
                    (id.addr, w.addr, 0),
                    (rsgw, rmp, sp.addr),
                    (rsl, hs.addr, hw.addr),
                    (E, fx.hidden, TOP_K, 0),
                    false,
                )
                .to_le_bytes(),
            )
        };
    let router_u_args = largs![i32: 1, i32: (fx.hidden / 32) as i32, i32: E as i32, i32: fx.hidden as i32, buf: g.buf(fx.d_rw), buf: g.buf(fx.d_x), buf: g.buf(fx.d_logits.0), buf: g.buf(fx.d_rb)];
    g.launch(k_s1_u, (16, 1), ((E / 4) as u32, 1), &router_u_args);
    g.launch(
        k_s2,
        (16, 1),
        (2, 1),
        &s2(fx.d_logits.0, ids_b, wts_b, sp_b, hs_b, hw_b),
    );
    g.launch(
        k_s1_n,
        (16, 1),
        (64, 1),
        &fx.s1_args(fx.d_logits.1, fx.d_mid.1, E / 8),
    );
    g.launch(
        k_s2,
        (16, 1),
        (2, 1),
        &s2(fx.d_logits.1, ids_n, wts_n, sp_n, hs_n, hw_n),
    );
    g.sync();
    assert_eq!(
        g.download::<i32>(ids_b, TOP_K),
        g.download::<i32>(ids_n, TOP_K)
    );
    assert_eq!(
        g.download::<i32>(hs_b, TOP_K),
        g.download::<i32>(hs_n, TOP_K)
    );
    assert!(
        max_abs_err_f32(
            &g.download::<f32>(wts_b, TOP_K),
            &g.download::<f32>(wts_n, TOP_K)
        ) < 1e-5
    );
    assert!(max_abs_err_f32(&g.download::<f32>(sp_b, 4), &g.download::<f32>(sp_n, 4)) < 1e-5);
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_a770_router_m1_512_and_m2_meta_parity() {
    let mut g = GpuTestCtx::new();
    let cat = Rc::clone(&g.catalog);
    let k_s2_base = find_router_s2_base(&cat);
    let k_s2_m2 = find_esimd(
        &cat,
        Some(HotKernel::MoeRouter512TopkMbStage2Meta),
        KernelUnit::HcQsaPle,
        "launch_moe_router_512_topk_mb_stage2_metaERN",
    );

    let (e, h, k) = (512usize, 2560usize, 10usize);
    let (d_x, d_logits, d_sh_w) = (
        g.up(&f16_vec(2 * h, 100, 0.25)),
        g.up(&f32_vec(2 * e, 500, 2.5, 0.0)),
        g.up(&f16_vec(h, 900, 0.1)),
    );
    let (d_mlp_post, d_meta) = (
        g.up(&[0.4f32, 0.6, 0.8, 1.1, 0.3, 0.7, 0.9, 1.2]),
        g.alloc(4096).addr,
    );
    let d_slot_tbl = g.up(&(0..e)
        .map(|i| if i % 4 == 0 { (i / 4) as i16 } else { -1 })
        .collect::<Vec<_>>());
    let [d_ids_r, d_ids_n, d_wts_r, d_wts_n] = [2 * k * 4; 4].map(|b| g.alloc(b));
    let [d_keff_r, d_keff_n, d_sh_r, d_sh_n] = [8, 8, 32, 32].map(|b| g.alloc(b));
    let [d_hs_r, d_hw_r] = [k * 4; 2].map(|b| g.alloc(b));

    for sig in [false, true] {
        for tok in 0..2usize {
            let (xa, la, ma) = (
                d_x + (tok * h * 2) as u64,
                d_logits + (tok * e * 4) as u64,
                d_mlp_post + (tok * 16) as u64,
            );
            let (ko, so) = ((tok * k * 4) as u64, (tok * 16) as u64);
            let args_tok = LaunchArgs::new().pod_bytes(
                &router_s2_params(
                    (xa, la),
                    (d_ids_r.addr + ko, d_wts_r.addr + ko, d_keff_r.addr),
                    (d_sh_w, ma, d_sh_r.addr + so),
                    (d_slot_tbl, d_hs_r.addr, d_hw_r.addr),
                    (e, h, k, k),
                    sig,
                )
                .to_le_bytes(),
            );
            g.launch(k_s2_base, (16, 1), (2, 1), &args_tok);
        }
        g.sync();
        let (ids_ref, wts_ref, sh_ref): (Vec<i32>, Vec<f32>, Vec<f32>) = (
            g.download(d_ids_r, 2 * k),
            g.download(d_wts_r, 2 * k),
            g.download(d_sh_r, 8),
        );
        let check_out = |g: &mut GpuTestCtx, tag: &str| {
            assert_eq!(
                ids_ref,
                g.download::<i32>(d_ids_n, 2 * k),
                "{tag} ids (sigmoid={sig})"
            );
            assert!(
                max_abs_err_f32(&wts_ref, &g.download::<f32>(d_wts_n, 2 * k)) <= 1e-6
                    && max_abs_err_f32(&sh_ref, &g.download::<f32>(d_sh_n, 8)) <= 1e-6
            );
        };
        let mut p_m2 = router_s2_meta_params(
            (d_x, d_logits),
            (d_ids_n.addr, d_wts_n.addr, d_keff_n.addr),
            (d_sh_w, d_mlp_post, d_sh_n.addr),
            (d_slot_tbl, d_meta),
            (e, h, k, k),
            sig,
        );
        p_m2.m = 2;
        let args_m2 = LaunchArgs::new().pod_bytes(&p_m2.to_le_bytes());
        g.launch(k_s2_m2, (64, 1), (2, 1), &args_m2);
        g.sync();
        check_out(&mut g, "m2_stage2_meta");
        g.write(d_ids_n, &vec![-1i32; 2 * k]);
        g.write(d_sh_n, &[0.0f32; 8]);
        g.launch(k_s2_base, (16, 1), (3, 1), &args_m2);
        g.sync();
        check_out(&mut g, "batched_stage2");
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU and compiled .zebin_pack"]
fn live_a770_w4_verify_rows_match_single_token_reductions() {
    for (n, k) in [(2048usize, 2048usize), (8192, 2048)] {
        let mut g = GpuTestCtx::new();
        let (qw, sc) = quantize_pack_w4a16_g128(&f32_vec(n * k, 5000, 0.04, 0.0), n, k);
        let (weights, scales, x, post) = (
            g.upload(&qw),
            g.upload(&sc),
            g.upload(&f16_vec(k, 1000, 0.2).repeat(4)),
            g.up(&f32_vec(4, 300_000, 0.6, 0.5)),
        );
        let (y, hc, initial) = (
            g.alloc(4 * n * 2),
            g.alloc(16 * n * 2),
            f16_vec(4 * n, 200_000, 0.3).repeat(4),
        );
        let mut project = |m: usize| {
            g.write(hc, &initial);
            g.launch_w4a16_linear(x, weights, scales, y, m, n, k);
            let p = pod!(exact W4a16HcInjectArgs;
                x = x.addr, qweight = weights.addr, scales = scales.addr, x_hc = hc.addr,
                hc_post = post, hc_post_stride = 0, m = m as i32, n = n as i32, k = k as i32);
            W4a16Kernels::new(&g.catalog)
                .w4a16_linear_hc_inject(g.rt.compute().unwrap(), &p, None, &[])
                .unwrap();
            g.sync();
            (
                g.download::<u16>(y, m * n),
                g.download::<u16>(hc, m * 4 * n),
            )
        };
        let single = project(1);
        for m in [2usize, 3, 4] {
            let (linear, injected) = project(m);
            assert_rows_match_single(&format!("linear M={m} N={n} K={k}"), &single.0, &linear);
            assert_rows_match_single(
                &format!("HC inject M={m} N={n} K={k}"),
                &single.1,
                &injected,
            );
        }
        g.finish();
    }
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_qwen4_routed_down_matches_decode() {
    const H: usize = 2048;
    const I: usize = 512;
    let mut g = GpuTestCtx::new();
    let (qw, sc) = build_w4_expert_bank(4, H, I, 12000, 90000, 0.04);
    let w = MoeBank(g.up(&qw), g.up(&sc), 0);
    let (x_mid, residual, mlp_post, weights) = (
        g.up(&f16_vec(4 * I, 410_000, 0.25)),
        f16_vec(8 * H, 510_000, 0.3),
        g.up(&f32_vec(8, 710_000, 0.5, 0.5)),
        g.up(&[0.6f32, 0.4, 0.3, 0.7]),
    );
    let x_hc = g.upload(&residual);
    let cat = Rc::clone(&g.catalog);
    let moe = MoeKernels::new(&cat);

    let mut reference = |second: [i32; 2]| {
        let ids = g.up(&[0, 1, second[0], second[1]]);
        g.write(x_hc, &residual);
        for row in 0..2u64 {
            let p = down_accum_hc_params(
                x_mid + row * (I * 4) as u64,
                w,
                (ids + row * 8, weights + row * 8),
                (x_hc.addr + row * (8 * H) as u64, mlp_post + row * 16),
                (0, 0, 0, 0, 0),
                (2, H, I),
            );
            moe.moe_w4a16_down_accum_hc_inject(g.rt.compute().unwrap(), &p, 0, None, &[])
                .unwrap();
        }
        g.sync();
        g.download::<u16>(x_hc, 8 * H)
    };
    let (distinct, reversed, tok_hot_cnt) =
        (reference([2, 3]), reference([1, 0]), g.up(&[2i32, 2]));
    let cases = [
        (
            GroupedMoeMeta::from_routes(
                4,
                2,
                2,
                8,
                [
                    (0, 0, 0, 0.6),
                    (0, 1, 1, 0.4),
                    (1, 0, 2, 0.3),
                    (1, 1, 3, 0.7),
                ],
            ),
            &distinct,
        ),
        (
            GroupedMoeMeta::from_groups(
                &[
                    (1, &[(0, 1, 0.4)]),
                    (0, &[(0, 0, 0.6)]),
                    (2, &[(1, 2, 0.3)]),
                    (3, &[(1, 3, 0.7)]),
                ],
                8,
            ),
            &distinct,
        ),
        (
            GroupedMoeMeta::from_routes(
                4,
                2,
                2,
                8,
                [
                    (0, 0, 0, 0.6),
                    (0, 1, 1, 0.4),
                    (1, 0, 1, 0.3),
                    (1, 1, 0, 0.7),
                ],
            ),
            &reversed,
        ),
    ];
    for (idx, (meta, expected)) in cases.iter().enumerate() {
        g.write(x_hc, &residual);
        let grp = meta.upload_bufs(&mut g);
        let p = down_mb_hc_params(
            x_mid,
            w,
            grp,
            (tok_hot_cnt, x_hc.addr, mlp_post),
            (0, 0, 0, 0),
            (H, I),
        );
        moe.moe_w4a16_down_mb_hc_inject(g.rt.compute().unwrap(), &p, 2, 0, None, &[])
            .unwrap();
        g.sync();
        assert_rows_match_single(
            &format!("routed_down case={idx}"),
            expected,
            &g.download::<u16>(x_hc, 8 * H),
        );
    }
    g.finish();
}

fn cpu_sigmoid_bias_router_ref(
    x: &[half::f16],
    rw: &[half::f16],
    rb: &[f32],
    (m, e, h, top_k): (usize, usize, usize, usize),
    (route_scale, top_p, min_k): (f32, f32, usize),
) -> (Vec<i32>, Vec<f32>, i32) {
    let (mut ids, mut wts, mut keff_sum) = (
        Vec::with_capacity(m * top_k),
        Vec::with_capacity(m * top_k),
        0i32,
    );
    for t in 0..m {
        let mut items: Vec<(usize, f64, f64)> = (0..e)
            .map(|ex| {
                let mut acc = 0.0f64;
                for c in 0..h {
                    acc += f64::from(x[t * h + c].to_f32()) * f64::from(rw[ex * h + c].to_f32());
                }
                let raw = 1.0 / (1.0 + (-acc.clamp(-60.0, 60.0)).exp());
                (ex, raw, raw + f64::from(rb[ex]))
            })
            .collect();
        items.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        let topk_sum: f64 = items[..top_k].iter().map(|v| v.1).sum();
        let use_dyn = top_p > 0.0 && top_p < 1.0 && min_k < top_k;
        let (mut k_eff, mut kept_sum) = (top_k, topk_sum);
        if use_dyn {
            let eff_min = min_k.max(1);
            let thresh = f64::from(top_p) * topk_sum;
            kept_sum = 0.0;
            k_eff = 0;
            for (k, item) in items[..top_k].iter().enumerate() {
                kept_sum += item.1;
                k_eff = k + 1;
                if k_eff >= eff_min && kept_sum >= thresh {
                    break;
                }
            }
        }
        keff_sum += k_eff as i32;
        let inv = if kept_sum > 0.0 {
            f64::from(route_scale) / kept_sum
        } else {
            f64::from(route_scale)
        };
        for (k, item) in items[..top_k].iter().enumerate() {
            if k < k_eff {
                ids.push(item.0 as i32);
                wts.push((item.1 * inv) as f32);
            } else {
                ids.push(-1);
                wts.push(0.0);
            }
        }
    }
    (ids, wts, keff_sum)
}

fn run_inkling_router_2304_parity() {
    use xedeek_gpu::MoeRouter512Stage2Params;
    let mut g = GpuTestCtx::new();
    let cat = Rc::clone(&g.catalog);
    let moe = MoeKernels::new(&cat);
    let cases = [
        (1usize, 128usize, 2304usize, 8usize, 8.0f32, 1.0f32, 8usize),
        (4, 128, 2304, 8, 8.0, 1.0, 8),
        (8, 128, 2304, 8, 8.0, 1.0, 8),
        (17, 128, 2304, 8, 8.0, 1.0, 8),
        (128, 128, 2304, 8, 8.0, 1.0, 8),
        (17, 128, 2304, 8, 8.0, 0.85, 4),
        (17, 192, 2304, 8, 8.0, 1.0, 8),
    ];
    for (ci, (m, e, h, top_k, route_scale, top_p, min_k)) in cases.into_iter().enumerate() {
        let seed = 900 + ci * 37;
        let x = f16_vec(m * h, seed, 0.45);
        let rw = f16_vec(e * h, seed + 11, 0.18);
        let rb = f32_vec(e, seed + 23, 0.6, -0.3);
        let (d_x, d_rw, d_rb) = (g.up(&x), g.up(&rw), g.up(&rb));
        let d_logits = g.alloc(m * e * 4);
        let (d_ids, d_wts) = g.alloc_pair(m * top_k * 4);
        let d_keff = g.upload(&[0i32]);
        let use_dyn = top_p < 1.0 && min_k < top_k;
        let rp = pod!(MoeRouter512Stage2Params;
            x = d_x, logits_scratch = d_logits.addr, score_bias = d_rb,
            out_ids = d_ids.addr, out_wts = d_wts.addr,
            out_k_eff = if use_dyn { d_keff.addr } else { 0 },
            m = m as i32, num_experts = e as i32, hidden = h as i32,
            top_k = top_k as i32, moe_min_k = min_k as i32,
            use_sigmoid = 1, norm_topk_prob = 1, accum_k_eff = 1,
            route_scale = route_scale, moe_top_p = top_p);
        moe.moe_router_512_topk_prefill(g.rt.compute().unwrap(), d_rw, None, &rp)
            .unwrap();
        g.sync();
        let (ref_ids, ref_wts, ref_keff) = cpu_sigmoid_bias_router_ref(
            &x,
            &rw,
            &rb,
            (m, e, h, top_k),
            (route_scale, top_p, min_k),
        );
        let tag = format!("inkling_router m={m} e={e} h={h} tp={top_p}");
        assert_eq!(g.download::<i32>(d_ids, m * top_k), ref_ids, "{tag} ids");
        assert_parity(
            &format!("{tag} wts"),
            &g.download::<f32>(d_wts, m * top_k),
            &ref_wts,
            5e-4,
            0.999999,
        );
        if use_dyn {
            assert_eq!(g.download::<i32>(d_keff, 1)[0], ref_keff, "{tag} k_eff");
        }
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_inkling_router_2304_parity() {
    run_inkling_router_2304_parity();
}

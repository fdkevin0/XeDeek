use std::rc::Rc;

use xedeek_l0::{
    ticks_delta, ticks_to_ns, ComputeSink, DhcWeightFormat, Event, GroupCount, GroupSize,
    HotKernel, KernelUnit, LaunchArgs, MiscKernels, MoeDownReduceHcInjectParams, MoeKernels,
    MoeM1DownAccumParams, MoeM1GateUpParams, MoeW4a16DownAccumHcInjectParams,
    MoeW4a16DownMbHcInjectParams, PinnedHostBuffer, TimestampEventPool, W4a16HcInjectArgs,
    W4a16Kernels,
};

use crate::harness::{
    assert_parity, f16_vec, f32_vec, find_esimd, largs, max_abs_err_f32,
    pack_interleaved_gate_up_w3a16, quantize_pack_w4a16_g128, ref_w4a16_linear, GpuTestCtx,
};
use crate::refs::{
    build_w4_expert_bank, find_router_s2_base, ref_hc4_post_inject, ref_moe_w3gu_w4dn_m1,
    Dhc4Fixture, GroupedMoeMeta,
};

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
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

    let d_x = g.upload(&x_f16);
    let d_res = g.upload(&res_f16);
    let d_gu_qw = g.upload(&gu.iter().flat_map(|v| &v.0).copied().collect::<Vec<_>>());
    let d_gu_sc = g.upload(&gu.iter().flat_map(|v| &v.1).copied().collect::<Vec<_>>());
    let d_dn_qw = g.upload(&dn.iter().flat_map(|v| &v.0).copied().collect::<Vec<_>>());
    let d_dn_sc = g.upload(&dn.iter().flat_map(|v| &v.1).copied().collect::<Vec<_>>());
    let d_routed_ids = g.upload(&[2i32, 5, 7]);
    let d_routed_wts = g.upload(&[0.45f32, 0.20, 0.35]);
    let (d_hot_slots, d_hot_wts) = g.alloc_pair(TOP_K * 4);
    let d_hot_cnt = g.alloc(4);

    let run = |g: &mut GpuTestCtx, tag: i16, [gu_qw, gu_sc, dn_qw, dn_sc]: [u64; 4]| {
        let d_slot_tbl = g.upload(&[-1, -1, tag + 1, -1, -1, -1, -1, tag]);
        // Gate-up skips stores to the padded row.
        let d_out_mid = g.alloc_zeroed(TOP_K * INTER * 2);
        let d_y = g.alloc(HIDDEN * 2);
        let moe = MoeKernels::new(&g.catalog);
        let c = g.rt.compute().unwrap();
        moe.moe_build_hot_pack_dev(
            c,
            d_routed_ids.addr,
            d_routed_wts.addr,
            None,
            d_slot_tbl.addr,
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
            &MoeM1GateUpParams {
                x: d_x.addr,
                experts_qw: gu_qw,
                experts_sc: gu_sc,
                active_expert_ids: d_hot_slots.addr,
                out_mid: d_out_mid.addr,
                inter: INTER as i32,
                ..Default::default()
            },
            (TOP_K as i32, HIDDEN as i32),
            0,
            None,
            &[],
        )
        .unwrap();
        moe.moe_w4a16_down_accum(
            c,
            &MoeM1DownAccumParams {
                x_mid: d_out_mid.addr,
                experts_qw: dn_qw,
                experts_sc: dn_sc,
                active_expert_ids: d_hot_slots.addr,
                active_expert_weights: d_hot_wts.addr,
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
        g.sync();

        assert_eq!(g.download::<i32>(d_hot_cnt, 1), vec![2]);
        let tag = i32::from(tag);
        assert_eq!(g.download::<i32>(d_hot_slots, TOP_K), [tag + 1, tag, -1]);
        assert_eq!(g.download::<f32>(d_hot_wts, TOP_K), vec![0.45, 0.35, 0.0]);
        (d_out_mid, d_y)
    };

    let flat = [d_gu_qw.addr, d_gu_sc.addr, d_dn_qw.addr, d_dn_sc.addr];
    let (flat_mid, flat_y) = run(&mut g, 0, flat);
    let got = g.download_f16(flat_y, HIDDEN);
    let exp = ref_moe_w3gu_w4dn_m1(
        &x_f16,
        &[1, 0, -1],
        &[0.45, 0.35, 0.0],
        &gu,
        &dn,
        &res_f16,
        HIDDEN,
        INTER,
    );
    assert_parity("moe_w3a16_gu_w4a16_dn", &got, &exp, 0.05, 0.9999);

    g.catalog.require_indirect_moe().unwrap();
    // Slot 0 reuses the start of each device bank. Slot 1 lives in pinned host USM.
    let (h_gu_qw, h_gu_sc) = (g.pin(&gu[1].0), g.pin(&gu[1].1));
    let (h_dn_qw, h_dn_sc) = (g.pin(&dn[1].0), g.pin(&dn[1].1));
    let mut plane = |device: u64, host: &PinnedHostBuffer| {
        let host = host.as_bytes().as_ptr() as u64;
        g.upload([device.to_le_bytes(), host.to_le_bytes()].as_flattened())
            .addr
    };
    let indirect = [
        plane(d_gu_qw.addr, &h_gu_qw),
        plane(d_gu_sc.addr, &h_gu_sc),
        plane(d_dn_qw.addr, &h_dn_qw),
        plane(d_dn_sc.addr, &h_dn_sc),
    ];
    let (indirect_mid, indirect_y) = run(&mut g, 0x4000, indirect);
    assert_eq!(
        g.download::<u16>(indirect_mid, TOP_K * INTER),
        g.download::<u16>(flat_mid, TOP_K * INTER),
        "indirect W3 gate-up",
    );
    assert_eq!(
        g.download::<u16>(indirect_y, HIDDEN),
        g.download::<u16>(flat_y, HIDDEN),
        "indirect W4 down",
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
        quantize_pack_w4a16_g128(&f32_vec(hidden * inter, 990000, 0.04, 0.0), hidden, inter);
    let h_x_mid = f16_vec(8 * inter, 410000, 0.25);
    let h_sh_mid = f16_vec(2 * inter, 420000, 0.25);
    let h_xhc_init = f16_vec(2 * 4 * hidden, 510000, 0.3);
    let h_mlp_post = f32_vec(8, 710000, 0.5, 0.5);
    let h_sh_post = f32_vec(8, 760000, 0.4, 0.3);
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

    let (d_qw, d_sc) = (g.upload(&all_qw), g.upload(&all_sc));
    let (d_sh_qw, d_sh_sc) = (g.upload(&sh_qw), g.upload(&sh_sc));
    let (d_x_mid, d_sh_mid) = (g.upload(&h_x_mid), g.upload(&h_sh_mid));
    let tok_hot_cnt = g.upload(&[4i32, 4]).addr;
    let groups = meta.upload_bufs(&mut g);
    let (d_xhc, d_mlp_post, d_sh_post) = (
        g.upload(&h_xhc_init),
        g.upload(&h_mlp_post),
        g.upload(&h_sh_post),
    );

    MoeKernels::new(&g.catalog)
        .moe_w4a16_down_mb_hc_inject(
            g.rt.compute().unwrap(),
            &MoeW4a16DownMbHcInjectParams {
                x_mid: d_x_mid.addr,
                experts_qw: d_qw.addr,
                experts_sc: d_sc.addr,
                group_slots: groups.slots,
                group_tok_cnt: groups.tok_cnt,
                tok_hot_cnt,
                group_pair_ids: groups.pair_ids,
                group_tok_wts: groups.tok_wts,
                x_hc: d_xhc.addr,
                mlp_post: d_mlp_post.addr,
                sh_post: d_sh_post.addr,
                shared_mid: d_sh_mid.addr,
                shared_dn_qw: d_sh_qw.addr,
                shared_dn_sc: d_sh_sc.addr,
                num_groups: meta.slots.len() as i32,
                inter: inter as i32,
                hidden: hidden as i32,
                mlp_post_stride: 4,
                sh_post_stride: 4,
                ..Default::default()
            },
            2,
            0,
            None,
            &[],
        )
        .unwrap();
    g.sync();

    let got = g.download_f16(d_xhc, h_xhc_init.len());
    let (qw_s, sc_s) = ((hidden * inter) / 8, hidden * (inter / 128));
    let mut moe_ref = vec![0.0f32; 2 * hidden];
    for grp in 0..meta.slots.len() {
        let s = meta.slots[grp] as usize;
        for p in 0..meta.cnt[grp] as usize {
            let (tok, pid, wt) = (
                meta.tok_ids[grp * 8 + p] as usize,
                meta.pair_ids[grp * 8 + p] as usize,
                meta.tok_wts[grp * 8 + p],
            );
            let y_e = ref_w4a16_linear(
                &h_x_mid[pid * inter..(pid + 1) * inter],
                &all_qw[s * qw_s..(s + 1) * qw_s],
                &all_sc[s * sc_s..(s + 1) * sc_s],
                1,
                hidden,
                inter,
                None,
            );
            for h in 0..hidden {
                moe_ref[tok * hidden + h] += y_e[h] * wt;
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
    let exp = ref_hc4_post_inject(
        &h_xhc_init,
        &moe_ref,
        &h_mlp_post,
        &sh_ys,
        &h_sh_post,
        2,
        hidden,
    );
    assert_parity("moe_w4a16_down_m2_hc_inject", &got, &exp, 0.02, 0.99999);
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU and compiled .zebin_pack"]
fn live_a770_w4a16_linear_hc_inject_parity() {
    let mut g = GpuTestCtx::new();
    let (n, k, max_m) = (2048usize, 1024usize, 2usize);
    let (h_qw, h_sc) = quantize_pack_w4a16_g128(&f32_vec(n * k, 5000, 0.04, 0.0), n, k);
    let h_x_hc_init = f16_vec(max_m * 4 * n, 200000, 0.3);
    let d_x = g.upload(&f16_vec(max_m * k, 1000, 0.2));
    let (d_qw, d_sc) = (g.upload(&h_qw), g.upload(&h_sc));
    let d_post = g.upload(&f32_vec(max_m * 4, 300000, 0.6, 0.5));
    let (d_xhc_f, d_xhc_u) = g.alloc_pair(h_x_hc_init.len() * 2);
    let d_tmp_y = g.alloc(max_m * n * 2);

    for (m, post_stride) in [(1usize, 0i32), (2, 4), (2, 0)] {
        g.write(d_xhc_f, &h_x_hc_init);
        g.write(d_xhc_u, &h_x_hc_init);
        {
            let (w4, c) = (W4a16Kernels::new(&g.catalog), g.rt.compute().unwrap());
            w4.w4a16_linear_hc_inject(
                c,
                &W4a16HcInjectArgs {
                    x: d_x.addr,
                    qweight: d_qw.addr,
                    scales: d_sc.addr,
                    x_hc: d_xhc_f.addr,
                    hc_post: d_post.addr,
                    hc_post_stride: post_stride,
                    m: m as i32,
                    n: n as i32,
                    k: k as i32,
                },
                None,
                &[],
            )
            .unwrap();
        }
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
        {
            let (misc, c) = (MiscKernels::new(&g.catalog), g.rt.compute().unwrap());
            for (bo, xhc, rows) in slices {
                misc.hc_block_inject(c, xhc, bo, d_post.addr, xhc, n as i32, rows, None)
                    .unwrap();
            }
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
fn live_a770_moe_w4a16_down_accum_hc_inject_parity() {
    let mut g = GpuTestCtx::new();
    let (hidden, inter, top_k, m2) = (2048usize, 512usize, 4usize, 2usize);

    let (all_qw, all_sc) = build_w4_expert_bank(8, hidden, inter, 10000, 100000, 0.04);
    let h_xhc_init = f16_vec(2 * 4 * hidden, 500000, 0.3);
    let (sh_qw, sh_sc) =
        quantize_pack_w4a16_g128(&f32_vec(hidden * inter, 900000, 0.04, 0.0), hidden, inter);

    let (d_qw, d_sc) = (g.upload(&all_qw), g.upload(&all_sc));
    let d_x_mid = g.upload(&f16_vec(top_k * inter, 400000, 0.25));
    let d_ids = g.upload(&[1i32, 3, 5, 7]);
    let d_wts = g.upload(&[0.35f32, 0.25, 0.22, 0.18]);
    let (d_xhc_f, d_xhc_u) = g.alloc_pair(h_xhc_init.len() * 2);
    let d_sh_out = g.upload(&f16_vec(2 * hidden, 600000, 0.2));
    let d_mlp_post = g.upload(&f32_vec(8, 700000, 0.5, 0.5));
    let d_sh_post = g.upload(&f32_vec(8, 750000, 0.4, 0.3));
    let d_moe_out = g.alloc(2 * hidden * 2);
    let d_pair_out = g.upload(&f16_vec(m2 * top_k * hidden, 800000, 0.15));
    let d_tok_cnt = g.upload(&[top_k as i32, top_k as i32]);
    let d_tok_pairs = g.upload(&(0..(m2 * top_k) as i32).collect::<Vec<_>>());
    let (d_sh_qw, d_sh_sc) = (g.upload(&sh_qw), g.upload(&sh_sc));
    let d_sh_mid = g.upload(&f16_vec(m2 * inter, 950000, 0.25));

    let cat = Rc::clone(&g.catalog);
    let k_dual_hc = find_esimd(
        &cat,
        Some(HotKernel::HcDualBlockInject {
            chunk64: true,
            has_res: false,
            has_b: true,
        }),
        KernelUnit::HcQsaPle,
        "launch_hc_dual_block_inject_implILi64ELi8ELb0ELb1EE",
    );
    let k_red2 = cat
        .hot_kernel(HotKernel::MoeW4a16DownReduceStage2 { vec64: true })
        .unwrap();

    let (num_chunks, num_wgs_x) = ((hidden / 64) as i32, (hidden / 64).div_ceil(8) as u32);
    let dual_args = largs![
        i32: num_chunks, i32: hidden as i32, buf: g.buf(d_moe_out), buf: g.buf(d_mlp_post),
        buf: g.buf(d_xhc_u), buf: g.buf(d_xhc_u), buf: g.buf(d_sh_out), buf: g.buf(d_sh_post),
    ];
    let red_args = largs![
        i32: num_chunks, buf: g.buf(d_tok_cnt), buf: g.buf(d_tok_pairs), i32: top_k as i32,
        buf: g.buf(d_pair_out), i32: hidden as i32, null, buf: g.buf(d_moe_out),
    ];

    for (label, m, folded_sh) in [
        ("moe_down_accum_hc_inject M=1", 1usize, false),
        ("moe_down_reduce_stage2_hc_inject M=2", m2, false),
        ("moe_down_accum_hc_inject_shared_dn M=1", 1, true),
        ("moe_down_reduce_stage2_hc_inject_shared_dn M=2", m2, true),
    ] {
        g.write(d_xhc_f, &h_xhc_init);
        g.write(d_xhc_u, &h_xhc_init);
        {
            let (moe, c) = (MoeKernels::new(&g.catalog), g.rt.compute().unwrap());
            if m == 1 {
                let (so, sm, sqw, ssc) = if folded_sh {
                    (0, d_sh_mid.addr, d_sh_qw.addr, d_sh_sc.addr)
                } else {
                    (d_sh_out.addr, 0, 0, 0)
                };
                moe.moe_w4a16_down_accum_hc_inject(
                    c,
                    &MoeW4a16DownAccumHcInjectParams {
                        x_mid: d_x_mid.addr,
                        experts_qw: d_qw.addr,
                        experts_sc: d_sc.addr,
                        active_expert_ids: d_ids.addr,
                        active_expert_weights: d_wts.addr,
                        x_hc: d_xhc_f.addr,
                        mlp_post: d_mlp_post.addr,
                        shared_out: so,
                        sh_post: d_sh_post.addr,
                        shared_mid: sm,
                        shared_dn_qw: sqw,
                        shared_dn_sc: ssc,
                        num_active: top_k as i32,
                        inter: inter as i32,
                        hidden: hidden as i32,
                        ..Default::default()
                    },
                    0,
                    None,
                    &[],
                )
                .unwrap();
                moe.moe_w4a16_down_accum(
                    c,
                    &MoeM1DownAccumParams {
                        x_mid: d_x_mid.addr,
                        experts_qw: d_qw.addr,
                        experts_sc: d_sc.addr,
                        active_expert_ids: d_ids.addr,
                        active_expert_weights: d_wts.addr,
                        y: d_moe_out.addr,
                        num_active: top_k as i32,
                        hidden: hidden as i32,
                        inter: inter as i32,
                        ..Default::default()
                    },
                    0,
                    None,
                    &[],
                )
                .unwrap();
            } else if folded_sh {
                moe.moe_w4a16_down_reduce_stage2_hc_inject_shared_dn(
                    c,
                    &MoeDownReduceHcInjectParams {
                        pair_out_half: d_pair_out.addr,
                        tok_hot_cnt: d_tok_cnt.addr,
                        tok_hot_pair_ids: d_tok_pairs.addr,
                        x_hc: d_xhc_f.addr,
                        mlp_post: d_mlp_post.addr,
                        sh_post: d_sh_post.addr,
                        shared_mid: d_sh_mid.addr,
                        shared_dn_qw: d_sh_qw.addr,
                        shared_dn_sc: d_sh_sc.addr,
                        m: m as i32,
                        top_k: top_k as i32,
                        hidden: hidden as i32,
                        inter: inter as i32,
                        mlp_post_stride: 4,
                        sh_post_stride: 4,
                        ..Default::default()
                    },
                    0,
                    None,
                    &[],
                )
                .unwrap();
            } else {
                moe.moe_w4a16_down_reduce_stage2_hc_inject(
                    c,
                    &MoeDownReduceHcInjectParams {
                        pair_out_half: d_pair_out.addr,
                        tok_hot_cnt: d_tok_cnt.addr,
                        tok_hot_pair_ids: d_tok_pairs.addr,
                        x_hc: d_xhc_f.addr,
                        mlp_post: d_mlp_post.addr,
                        shared_out: d_sh_out.addr,
                        sh_post: d_sh_post.addr,
                        m: m as i32,
                        top_k: top_k as i32,
                        hidden: hidden as i32,
                        mlp_post_stride: 4,
                        sh_post_stride: 4,
                        ..Default::default()
                    },
                    None,
                    &[],
                )
                .unwrap();
            }
        }
        if folded_sh {
            g.launch_w4a16_linear(d_sh_mid, d_sh_qw, d_sh_sc, d_sh_out, m, hidden, inter);
        }
        if m > 1 {
            g.launch(k_red2, (8, 1), (num_wgs_x, m as u32), &red_args);
        }
        g.launch(k_dual_hc, (8, 1), (num_wgs_x, m as u32), &dual_args);
        g.sync();
        g.assert_f16_pair(label, d_xhc_f, d_xhc_u, m * 4 * hidden, 1e-3, 0.99999);
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_moe_router_stage1_with_shared_gu_parity() {
    let mut g = GpuTestCtx::new();
    const E: usize = 256;
    const HIDDEN: usize = 2048;
    const SH_INTER: usize = 512;
    const NUM_SH_TILES: usize = SH_INTER / 16;

    let (sh_qw, sh_sc) = quantize_pack_w4a16_g128(
        &f32_vec(2 * SH_INTER * HIDDEN, 509, 0.35, 0.0),
        2 * SH_INTER,
        HIDDEN,
    );
    let d_x = g.upload(&f16_vec(2 * HIDDEN, 17, 0.7));
    let d_rw = g.upload(&f16_vec(E * HIDDEN, 101, 0.4));
    let d_rb = g.upload(&f32_vec(E, 303, 0.25, 0.0));
    let (d_sh_qw, d_sh_sc) = (g.upload(&sh_qw), g.upload(&sh_sc));
    let (d_logits_f, d_logits_u) = g.alloc_pair(2 * E * 4);
    let (d_mid_f, d_mid_u) = g.alloc_pair(2 * SH_INTER * 2);

    let cat = Rc::clone(&g.catalog);
    for m in [1usize, 2usize] {
        let k_fused = find_esimd(
            &cat,
            Some(HotKernel::MoeRouterStage1WithSharedGu { m_idx: m - 1 }),
            KernelUnit::HcQsaPle,
            &format!("launch_moe_router_stage1_with_shared_gu_implILi{m}EE"),
        );
        let k_router_u = cat
            .hot_kernel(HotKernel::MoeRouter512TopkStage1 { m_idx: m - 1 })
            .expect("unfused router stage1");

        let rwgs = E.div_ceil(4) as i32;
        let fused_args = LaunchArgs::new().pod_bytes(
            &xedeek_l0::MoeRouterStage1SharedGuParams {
                x: d_x.addr,
                router_w: d_rw.addr,
                router_bias: d_rb.addr,
                logits_scratch: d_logits_f.addr,
                shared_gu_qw: d_sh_qw.addr,
                shared_gu_sc: d_sh_sc.addr,
                shared_mid: d_mid_f.addr,
                router_wgs: rwgs,
                num_c32: (HIDDEN / 32) as i32,
                num_experts: E as i32,
                hidden: HIDDEN as i32,
                num_k_groups: (HIDDEN / 128) as i32,
                num_sh_tiles: NUM_SH_TILES as i32,
                sh_inter: SH_INTER as i32,
                pad: 0,
            }
            .to_le_bytes(),
        );
        let router_u_args = largs![
            i32: (HIDDEN / 32) as i32, i32: E as i32, i32: HIDDEN as i32,
            buf: g.buf(d_rw), buf: g.buf(d_x), buf: g.buf(d_logits_u), buf: g.buf(d_rb),
        ];
        let (k_sh_u, sh_args) = if m == 2 {
            (
                find_esimd(
                    &cat,
                    Some(HotKernel::FusedGateUpSiluVerifySk16 { m_idx: 0 }),
                    KernelUnit::W4a16Gemv,
                    "launch_fused_gate_up_silu_verify_slmILi2ELi16EE",
                ),
                largs![i32: (HIDDEN / 128) as i32, i32: NUM_SH_TILES as i32, buf: g.buf(d_sh_qw), buf: g.buf(d_x), i32: HIDDEN as i32, buf: g.buf(d_sh_sc), buf: g.buf(d_mid_u), i32: SH_INTER as i32],
            )
        } else {
            (
                find_esimd(
                    &cat,
                    Some(HotKernel::FusedGateUpSiluM1 {
                        sk_idx: HotKernel::silu_m1_sk_idx(16).unwrap(),
                    }),
                    KernelUnit::W4a16Gemv,
                    "launch_fused_gate_up_silu_m1ILi16EE",
                ),
                largs![i32: (HIDDEN / 128) as i32, i32: NUM_SH_TILES as i32, buf: g.buf(d_x), buf: g.buf(d_sh_qw), buf: g.buf(d_sh_sc), buf: g.buf(d_mid_u)],
            )
        };
        g.launch(
            k_fused,
            (16, 1),
            ((rwgs as usize + NUM_SH_TILES) as u32, 1),
            &fused_args,
        );
        g.launch(
            k_router_u,
            (32, 1),
            (E.div_ceil(8) as u32, 1),
            &router_u_args,
        );
        g.launch(k_sh_u, (16, 1), (NUM_SH_TILES as u32, 1), &sh_args);
        g.sync();

        let (lf, lu): (Vec<f32>, Vec<f32>) =
            (g.download(d_logits_f, m * E), g.download(d_logits_u, m * E));
        assert_parity(
            &format!("router_s1_shared_gu M={m} logits"),
            &lf,
            &lu,
            1e-4,
            0.9999999,
        );
        g.assert_f16_pair(
            &format!("router_s1_shared_gu M={m} mid"),
            d_mid_f,
            d_mid_u,
            m * SH_INTER,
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
    let ts_pool = TimestampEventPool::new(&g.ctx, 16).expect("ts pool");

    // 1. DHC4 M=1 fused_2k parity on Qwen4 shape (H=2048, lr=256, up_k_pad=256)
    const HIDDEN: usize = 2048;
    let dhc = Dhc4Fixture::new(&mut g, DhcWeightFormat::W4A16, 1, HIDDEN, 256, 256, 1e-6);
    dhc.verify_w4(&mut g, 1, "DHC4 M=1 Qwen4 H=2048", 1e-2, 0.99999, 1e-4);

    // 2. MoE Router Stage1 + Stage2Fast256M1 parity + GPU timestamp comparison vs baseline
    const E: usize = 256;
    const TOP_K: usize = 8;
    const SH_INTER: usize = 512;
    let (sh_qw, sh_sc) = quantize_pack_w4a16_g128(
        &f32_vec(2 * SH_INTER * HIDDEN, 509, 0.35, 0.0),
        2 * SH_INTER,
        HIDDEN,
    );
    let (rx, rrw, rrb, rsgw) = (
        g.upload(&f16_vec(HIDDEN, 17, 0.7)),
        g.upload(&f16_vec(E * HIDDEN, 101, 0.4)),
        g.upload(&f32_vec(E, 303, 0.25, 0.0)),
        g.upload(&f16_vec(HIDDEN, 77, 0.3)),
    );
    let rmp = g.upload(&[0.4f32, 0.8, 1.2, 1.6]);
    let (rsh_qw, rsh_sc) = (g.upload(&sh_qw), g.upload(&sh_sc));
    let rsl = g.upload(
        &(0..E)
            .map(|i| if i % 11 == 0 { -1 } else { i as i16 })
            .collect::<Vec<_>>(),
    );
    let (r_logits_b, r_logits_n) = g.alloc_pair(E * 4);
    let (r_mid_b, r_mid_n) = g.alloc_pair(SH_INTER * 2);
    let (r_ids_b, r_ids_n) = g.alloc_pair(TOP_K * 4);
    let (r_wts_b, r_wts_n) = g.alloc_pair(TOP_K * 4);
    let (r_sp_b, r_sp_n) = g.alloc_pair(16);
    let (r_hs_b, r_hs_n) = g.alloc_pair(TOP_K * 4);
    let (r_hw_b, r_hw_n) = g.alloc_pair(TOP_K * 4);

    let cat = Rc::clone(&g.catalog);
    let k_s1_b = find_esimd(
        &cat,
        Some(HotKernel::MoeRouterStage1WithSharedGu { m_idx: 0 }),
        KernelUnit::HcQsaPle,
        "launch_moe_router_stage1_with_shared_gu_implILi1EE",
    );
    let k_s2_b = find_router_s2_base(&cat);
    let k_s1_n = find_esimd(
        &cat,
        Some(HotKernel::MoeRouterStage1SharedGuGateM1),
        KernelUnit::HcQsaPle,
        "launch_moe_router_stage1_shared_gu_gate_m1ERN",
    );
    let k_s2_n = find_esimd(
        &cat,
        Some(HotKernel::MoeRouterStage2Fast256M1),
        KernelUnit::HcQsaPle,
        "launch_moe_router_stage2_fast_256_m1ERN",
    );

    let args_s1_b = LaunchArgs::new().pod_bytes(
        &xedeek_l0::MoeRouterStage1SharedGuParams {
            x: rx.addr,
            router_w: rrw.addr,
            router_bias: rrb.addr,
            logits_scratch: r_logits_b.addr,
            shared_gu_qw: rsh_qw.addr,
            shared_gu_sc: rsh_sc.addr,
            shared_mid: r_mid_b.addr,
            router_wgs: (E / 4) as i32,
            num_c32: (HIDDEN / 32) as i32,
            num_experts: E as i32,
            hidden: HIDDEN as i32,
            num_k_groups: (HIDDEN / 128) as i32,
            num_sh_tiles: (SH_INTER / 16) as i32,
            sh_inter: SH_INTER as i32,
            pad: 0,
        }
        .to_le_bytes(),
    );
    let args_s2_b = LaunchArgs::new().pod_bytes(
        &xedeek_l0::MoeRouter512Stage2Params {
            x: rx.addr,
            logits_scratch: r_logits_b.addr,
            out_ids: r_ids_b.addr,
            out_wts: r_wts_b.addr,
            out_k_eff: 0,
            shared_gate_w: rsgw.addr,
            mlp_hc_post: rmp.addr,
            out_shared_hc_post: r_sp_b.addr,
            slot_table_layer: rsl.addr,
            out_hot_slots: r_hs_b.addr,
            out_hot_wts: r_hw_b.addr,
            num_experts: E as i32,
            hidden: HIDDEN as i32,
            num_c32: (HIDDEN / 32) as i32,
            top_k: TOP_K as i32,
            moe_min_k: 0,
            use_sigmoid: 0,
            norm_topk_prob: 1,
            broadcast_mlp_post: 0,
            route_scale: 1.0,
            moe_top_p: 1.0,
        }
        .to_le_bytes(),
    );
    let args_s1_n = LaunchArgs::new().pod_bytes(
        &xedeek_l0::MoeRouterStage1SharedGuParams {
            x: rx.addr,
            router_w: rrw.addr,
            router_bias: rrb.addr,
            logits_scratch: r_logits_n.addr,
            shared_gu_qw: rsh_qw.addr,
            shared_gu_sc: rsh_sc.addr,
            shared_mid: r_mid_n.addr,
            router_wgs: (E / 8) as i32,
            num_c32: (HIDDEN / 32) as i32,
            num_experts: E as i32,
            hidden: HIDDEN as i32,
            num_k_groups: (HIDDEN / 128) as i32,
            num_sh_tiles: (SH_INTER / 16) as i32,
            sh_inter: SH_INTER as i32,
            pad: 0,
        }
        .to_le_bytes(),
    );
    let args_s2_n = LaunchArgs::new().pod_bytes(
        &xedeek_l0::MoeRouter512Stage2Params {
            x: rx.addr,
            logits_scratch: r_logits_n.addr,
            out_ids: r_ids_n.addr,
            out_wts: r_wts_n.addr,
            out_k_eff: 0,
            shared_gate_w: rsgw.addr,
            mlp_hc_post: rmp.addr,
            out_shared_hc_post: r_sp_n.addr,
            slot_table_layer: rsl.addr,
            out_hot_slots: r_hs_n.addr,
            out_hot_wts: r_hw_n.addr,
            num_experts: E as i32,
            hidden: HIDDEN as i32,
            num_c32: (HIDDEN / 32) as i32,
            top_k: TOP_K as i32,
            moe_min_k: 0,
            use_sigmoid: 0,
            norm_topk_prob: 1,
            broadcast_mlp_post: 0,
            route_scale: 1.0,
            moe_top_p: 1.0,
        }
        .to_le_bytes(),
    );

    let evs = [0, 1, 2, 3].map(|i| ts_pool.event(i).unwrap());
    let dev_info = g.ctx.device_info();
    let ts_us = |ev: &Event| -> f64 {
        let (s, e) = ev.query_kernel_timestamp_ticks().unwrap();
        ticks_to_ns(
            ticks_delta(s, e, dev_info.kernel_timestamp_valid_bits),
            dev_info.timer_resolution,
        ) / 1e3
    };
    let mut sums = [0.0f64; 4];
    for it in 0..35 {
        for ev in evs {
            ev.reset().unwrap();
        }
        let c = g.rt.compute().unwrap();
        for (k, gc, args, ev) in [
            (k_s1_b, 96u32, &args_s1_b, evs[0]),
            (k_s2_b, 2, &args_s2_b, evs[1]),
            (k_s1_n, 64, &args_s1_n, evs[2]),
            (k_s2_n, 2, &args_s2_n, evs[3]),
        ] {
            c.launch_kernel(
                k,
                GroupSize::d1(16),
                GroupCount::d1(gc),
                args,
                Some(ev),
                &[],
            )
            .unwrap();
        }
        c.synchronize().unwrap();
        if it >= 5 {
            for (slot, ev) in sums.iter_mut().zip(evs) {
                *slot += ts_us(ev);
            }
        }
    }
    eprintln!(
        "[Router warm-L2] base=({:.2}+{:.2}={:.2}us) | new=({:.2}+{:.2}={:.2}us)",
        sums[0] / 30.0,
        sums[1] / 30.0,
        (sums[0] + sums[1]) / 30.0,
        sums[2] / 30.0,
        sums[3] / 30.0,
        (sums[2] + sums[3]) / 30.0,
    );
    assert_eq!(
        g.download::<i32>(r_ids_b, TOP_K),
        g.download::<i32>(r_ids_n, TOP_K)
    );
    assert_eq!(
        g.download::<i32>(r_hs_b, TOP_K),
        g.download::<i32>(r_hs_n, TOP_K)
    );
    let (wb, wn): (Vec<f32>, Vec<f32>) = (g.download(r_wts_b, TOP_K), g.download(r_wts_n, TOP_K));
    let (sb, sn): (Vec<f32>, Vec<f32>) = (g.download(r_sp_b, 4), g.download(r_sp_n, 4));
    assert!(max_abs_err_f32(&wb, &wn) < 1e-5 && max_abs_err_f32(&sb, &sn) < 1e-5);
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_a770_router_m1_512_and_m2_meta_parity() {
    let mut g = GpuTestCtx::new();
    let cat = Rc::clone(&g.catalog);
    let k_s2_base = find_router_s2_base(&cat);
    let k_s2_512 = find_esimd(
        &cat,
        Some(HotKernel::MoeRouterStage2Fast512M1),
        KernelUnit::HcQsaPle,
        "launch_moe_router_stage2_fast_512_m1ERN",
    );
    let k_s2_m2 = find_esimd(
        &cat,
        None,
        KernelUnit::HcQsaPle,
        "launch_moe_router_512_topk_m2_stage2_metaERN",
    );

    let (e, h, k) = (512usize, 2560usize, 10usize);
    let (d_x, d_logits, d_sh_w) = (
        g.upload(&f16_vec(2 * h, 100, 0.25)),
        g.upload(&f32_vec(2 * e, 500, 2.5, 0.0)),
        g.upload(&f16_vec(h, 900, 0.1)),
    );
    let d_mlp_post = g.upload(&[0.4f32, 0.6, 0.8, 1.1, 0.3, 0.7, 0.9, 1.2]);
    let d_slot_tbl = g.upload(
        &(0..e)
            .map(|i| if i % 4 == 0 { (i / 4) as i16 } else { -1 })
            .collect::<Vec<_>>(),
    );
    let (d_ids_ref, d_ids_new) = g.alloc_pair(2 * k * 4);
    let (d_wts_ref, d_wts_new) = g.alloc_pair(2 * k * 4);
    let (d_keff_ref, d_keff_new) = g.alloc_pair(8);
    let (d_sh_ref, d_sh_new) = g.alloc_pair(32);
    let (d_hs_ref, d_hs_new) = g.alloc_pair(k * 4);
    let (d_hw_ref, d_hw_new) = g.alloc_pair(k * 4);
    let d_meta = g.alloc(4096);

    for use_sigmoid in [false, true] {
        for tok in 0..2usize {
            let (la, xa, ma, ko, so) = (
                d_logits.addr + (tok * e * 4) as u64,
                d_x.addr + (tok * h * 2) as u64,
                d_mlp_post.addr + (tok * 16) as u64,
                (tok * k * 4) as u64,
                (tok * 16) as u64,
            );
            let args_base = LaunchArgs::new().pod_bytes(
                &xedeek_l0::MoeRouter512Stage2Params {
                    x: xa,
                    logits_scratch: la,
                    out_ids: d_ids_ref.addr + ko,
                    out_wts: d_wts_ref.addr + ko,
                    out_k_eff: d_keff_ref.addr,
                    shared_gate_w: d_sh_w.addr,
                    mlp_hc_post: ma,
                    out_shared_hc_post: d_sh_ref.addr + so,
                    slot_table_layer: d_slot_tbl.addr,
                    out_hot_slots: d_hs_ref.addr,
                    out_hot_wts: d_hw_ref.addr,
                    num_experts: e as i32,
                    hidden: h as i32,
                    num_c32: (h / 32) as i32,
                    top_k: k as i32,
                    moe_min_k: k as i32,
                    use_sigmoid: u32::from(use_sigmoid),
                    norm_topk_prob: 1,
                    broadcast_mlp_post: 0,
                    route_scale: 1.0,
                    moe_top_p: 1.0,
                }
                .to_le_bytes(),
            );
            let args_512 = LaunchArgs::new().pod_bytes(
                &xedeek_l0::MoeRouter512Stage2Params {
                    x: xa,
                    logits_scratch: la,
                    out_ids: d_ids_new.addr + ko,
                    out_wts: d_wts_new.addr + ko,
                    out_k_eff: d_keff_new.addr,
                    shared_gate_w: d_sh_w.addr,
                    mlp_hc_post: ma,
                    out_shared_hc_post: d_sh_new.addr + so,
                    slot_table_layer: d_slot_tbl.addr,
                    out_hot_slots: d_hs_new.addr,
                    out_hot_wts: d_hw_new.addr,
                    num_experts: e as i32,
                    hidden: h as i32,
                    num_c32: (h / 32) as i32,
                    top_k: k as i32,
                    moe_min_k: k as i32,
                    use_sigmoid: u32::from(use_sigmoid),
                    norm_topk_prob: 1,
                    broadcast_mlp_post: 0,
                    route_scale: 1.0,
                    moe_top_p: 1.0,
                }
                .to_le_bytes(),
            );
            g.launch(k_s2_base, (16, 1), (2, 1), &args_base);
            g.launch(k_s2_512, (16, 1), (2, 1), &args_512);
        }
        g.sync();

        let (ids_ref, ids_512): (Vec<i32>, Vec<i32>) =
            (g.download(d_ids_ref, 2 * k), g.download(d_ids_new, 2 * k));
        let (wts_ref, wts_512): (Vec<f32>, Vec<f32>) =
            (g.download(d_wts_ref, 2 * k), g.download(d_wts_new, 2 * k));
        let (sh_ref, sh_512): (Vec<f32>, Vec<f32>) =
            (g.download(d_sh_ref, 8), g.download(d_sh_new, 8));
        assert_eq!(
            ids_ref, ids_512,
            "stage2_fast_512_m1 ids (sigmoid={use_sigmoid})"
        );
        assert!(
            max_abs_err_f32(&wts_ref, &wts_512) <= 1e-6
                && max_abs_err_f32(&sh_ref, &sh_512) <= 1e-6
        );

        let args_m2 = LaunchArgs::new().pod_bytes(
            &xedeek_l0::MoeRouter512Stage2MetaParams {
                x: d_x.addr,
                logits_scratch: d_logits.addr,
                out_ids: d_ids_new.addr,
                out_wts: d_wts_new.addr,
                out_k_eff: d_keff_new.addr,
                shared_gate_w: d_sh_w.addr,
                mlp_hc_post: d_mlp_post.addr,
                out_shared_hc_post: d_sh_new.addr,
                slot_table_layer: d_slot_tbl.addr,
                out_batch_meta: d_meta.addr,
                num_experts: e as i32,
                hidden: h as i32,
                top_k: k as i32,
                moe_min_k: k as i32,
                use_sigmoid: u32::from(use_sigmoid),
                norm_topk_prob: 1,
                broadcast_mlp_post: 0,
                route_scale: 1.0,
                moe_top_p: 1.0,
                pad: 0,
            }
            .to_le_bytes(),
        );
        g.launch(k_s2_m2, (32, 1), (2, 1), &args_m2);
        g.sync();

        let (ids_m2, wts_m2, sh_m2): (Vec<i32>, Vec<f32>, Vec<f32>) = (
            g.download(d_ids_new, 2 * k),
            g.download(d_wts_new, 2 * k),
            g.download(d_sh_new, 8),
        );
        eprintln!(
            "router parity sigmoid={use_sigmoid}: 512_m1={:.2e} m2_meta={:.2e} sh={:.2e}",
            max_abs_err_f32(&wts_ref, &wts_512),
            max_abs_err_f32(&wts_ref, &wts_m2),
            max_abs_err_f32(&sh_ref, &sh_m2),
        );
        assert_eq!(
            ids_ref, ids_m2,
            "m2_stage2_meta ids (sigmoid={use_sigmoid})"
        );
        assert!(
            max_abs_err_f32(&wts_ref, &wts_m2) <= 1e-6 && max_abs_err_f32(&sh_ref, &sh_m2) <= 1e-6
        );
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU and compiled .zebin_pack"]
fn live_a770_w4_verify_rows_match_single_token_reductions() {
    check_w4_verify_rows(2048, 2048);
    check_w4_verify_rows(8192, 2048);
}

fn check_w4_verify_rows(n: usize, k: usize) {
    let mut g = GpuTestCtx::new();
    let (qw, sc) = quantize_pack_w4a16_g128(&f32_vec(n * k, 5000, 0.04, 0.0), n, k);
    let (weights, scales) = (g.upload(&qw), g.upload(&sc));
    let x = g.upload(&f16_vec(k, 1000, 0.2).repeat(4));
    let post = g.upload(&f32_vec(4, 300000, 0.6, 0.5));
    let (y, hc) = (g.alloc(4 * n * 2), g.alloc(4 * 4 * n * 2));
    let initial = f16_vec(4 * n, 200000, 0.3).repeat(4);
    let mut project = |m: usize| {
        g.write(hc, &initial);
        g.launch_w4a16_linear(x, weights, scales, y, m, n, k);
        let (w4, list) = (W4a16Kernels::new(&g.catalog), g.rt.compute().unwrap());
        w4.w4a16_linear_hc_inject(
            list,
            &W4a16HcInjectArgs {
                x: x.addr,
                qweight: weights.addr,
                scales: scales.addr,
                x_hc: hc.addr,
                hc_post: post.addr,
                hc_post_stride: 0,
                m: m as i32,
                n: n as i32,
                k: k as i32,
            },
            None,
            &[],
        )
        .unwrap();
        g.sync();
        (
            g.download::<u16>(y, m * n),
            g.download::<u16>(hc, m * 4 * n),
        )
    };
    let single = project(1);
    let mut check = |m| {
        let (linear, injected) = project(m);
        assert_eq!(
            linear
                .iter()
                .zip(single.0.iter().cycle())
                .position(|(a, b)| a != b),
            None,
            "linear M={m} N={n} K={k}"
        );
        assert_eq!(
            injected
                .iter()
                .zip(single.1.iter().cycle())
                .position(|(a, b)| a != b),
            None,
            "HC inject M={m} N={n} K={k}"
        );
    };
    check(2);
    check(3);
    check(4);
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_qwen4_routed_down_matches_decode() {
    const H: usize = 2048;
    const I: usize = 512;
    let mut g = GpuTestCtx::new();
    let (qw, sc) = build_w4_expert_bank(4, H, I, 12000, 90000, 0.04);
    let experts_qw = g.upload(&qw).addr;
    let experts_sc = g.upload(&sc).addr;
    let x_mid = g.upload(&f16_vec(4 * I, 410000, 0.25)).addr;
    let residual = f16_vec(8 * H, 510000, 0.3);
    let x_hc = g.upload(&residual);
    let mlp_post = g.upload(&f32_vec(8, 710000, 0.5, 0.5)).addr;
    let weights = g.upload(&[0.6f32, 0.4, 0.3, 0.7]);
    let cat = Rc::clone(&g.catalog);
    let moe = MoeKernels::new(&cat);
    let mut reference = |second: [i32; 2]| {
        let ids = g.upload(&[0, 1, second[0], second[1]]);
        g.write(x_hc, &residual);
        let mut step = |row: u64| {
            moe.moe_w4a16_down_accum_hc_inject(
                g.rt.compute().unwrap(),
                &MoeW4a16DownAccumHcInjectParams {
                    x_mid: x_mid + row * (I * 4) as u64,
                    experts_qw,
                    experts_sc,
                    active_expert_ids: ids.addr + row * 8,
                    active_expert_weights: weights.addr + row * 8,
                    x_hc: x_hc.addr + row * (8 * H) as u64,
                    mlp_post: mlp_post + row * 16,
                    num_active: 2,
                    inter: I as i32,
                    hidden: H as i32,
                    ..Default::default()
                },
                0,
                None,
                &[],
            )
            .unwrap();
        };
        step(0);
        step(1);
        g.sync();
        g.download::<u16>(x_hc, 8 * H)
    };
    let distinct = reference([2, 3]);
    let reversed = reference([1, 0]);
    let tok_hot_cnt = g.upload(&[2i32, 2]).addr;
    let mut compare = |meta: GroupedMoeMeta, expected: &[u16]| {
        g.write(x_hc, &residual);
        let groups = meta.upload_bufs(&mut g);
        moe.moe_w4a16_down_mb_hc_inject(
            g.rt.compute().unwrap(),
            &MoeW4a16DownMbHcInjectParams {
                x_mid,
                experts_qw,
                experts_sc,
                group_slots: groups.slots,
                group_tok_cnt: groups.tok_cnt,
                tok_hot_cnt,
                group_pair_ids: groups.pair_ids,
                group_tok_wts: groups.tok_wts,
                x_hc: x_hc.addr,
                mlp_post,
                num_groups: meta.slots.len() as i32,
                inter: I as i32,
                hidden: H as i32,
                mlp_post_stride: 4,
                ..Default::default()
            },
            2,
            0,
            None,
            &[],
        )
        .unwrap();
        g.sync();
        let got = g.download::<u16>(x_hc, 8 * H);
        assert_eq!(
            expected.iter().zip(&got).position(|(x, y)| x != y),
            None,
            "first differing HC lane"
        );
    };
    compare(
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
    );
    compare(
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
    );
    compare(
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
    );
    g.finish();
}

use half::f16;
use xedeek_l0::{
    ticks_delta, ticks_to_ns, ComputeSink, DhcFused2kArgs, DhcWeightFormat, Event, GroupCount,
    GroupSize, HotKernel, KernelUnit, LaunchArgs, MiscKernels, MoeKernels, TimestampEventPool,
    W4a16Kernels,
};

use crate::dhc_gdn_gqa::ref_dhc4_2k;
use crate::harness::{
    assert_parity, det_f16, det_f32, max_abs_err_f32, pack_interleaved_gate_up_w3a16,
    quantize_pack_w4a16_g128, ref_w3a16_gemv_f16, ref_w4a16_linear, GpuTestCtx,
};

fn ref_moe_w3gu_w4dn_m1(
    x: &[f16],
    slots: &[i32],
    wts: &[f32],
    gu_qws: &[Vec<u32>],
    gu_scs: &[Vec<f16>],
    dn_qws: &[Vec<u32>],
    dn_scs: &[Vec<f16>],
    residual: &[f16],
    hidden: usize,
    inter: usize,
) -> Vec<f32> {
    let mut acc = vec![0.0f32; hidden];
    for (&slot, &rw) in slots.iter().zip(wts.iter()) {
        if slot < 0 {
            continue;
        }
        let s = slot as usize;
        let gu = ref_w3a16_gemv_f16(x, &gu_qws[s], &gu_scs[s], 2 * inter, hidden);
        let mut mid = vec![f16::ZERO; inter];
        for t in 0..(inter / 16) {
            for i in 0..16 {
                let g = gu[(2 * t) * 16 + i];
                let u = gu[(2 * t + 1) * 16 + i];
                mid[t * 16 + i] = f16::from_f32((g / (1.0 + (-g).exp())) * u);
            }
        }
        let num_kg = inter / 128;
        for (col, acc_col) in acc.iter_mut().enumerate().take(hidden) {
            let (n_tile, n_in) = (col / 16, col % 16);
            let mut total = 0.0f64;
            for kg in 0..num_kg {
                let sc = f64::from(dn_scs[s][(n_tile * num_kg + kg) * 16 + n_in].to_f32());
                let mut gsum = 0.0f64;
                for sub in 0..16 {
                    let packed = dn_qws[s][((n_tile * num_kg + kg) * 16 + sub) * 16 + n_in];
                    let k_base = kg * 128 + sub * 8;
                    for j in 0..8 {
                        let q = ((packed >> (4 * j)) & 0xF) as i32 - 8;
                        gsum += f64::from(q) * f64::from(mid[k_base + j].to_f32());
                    }
                }
                total += gsum * sc;
            }
            *acc_col += (total as f32) * rw;
        }
    }
    for i in 0..hidden {
        acc[i] = f16::from_f32(acc[i] + residual[i].to_f32()).to_f32();
    }
    acc
}

fn build_w4_expert_bank(
    num_slots: usize,
    n: usize,
    k: usize,
    seed_base: usize,
    seed_step: usize,
    scale: f32,
) -> (Vec<u32>, Vec<f16>) {
    let (mut all_qw, mut all_sc) = (Vec::new(), Vec::new());
    for s in 0..num_slots {
        let w: Vec<f32> = (0..n * k)
            .map(|i| det_f32(seed_base + s * seed_step + i, scale))
            .collect();
        let (qw, sc) = quantize_pack_w4a16_g128(&w, n, k);
        all_qw.extend_from_slice(&qw);
        all_sc.extend_from_slice(&sc);
    }
    (all_qw, all_sc)
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_family2_moe_w3a16_gate_up_and_w4a16_down() {
    let mut g = GpuTestCtx::new();
    const HIDDEN: usize = 256;
    const INTER: usize = 128;
    const NUM_SLOTS: usize = 2;
    const TOP_K: usize = 3;

    let x_f16: Vec<f16> = (0..HIDDEN).map(|i| det_f16(i + 11, 0.7)).collect();
    let res_f16: Vec<f16> = (0..HIDDEN).map(|i| det_f16(i + 99, 0.4)).collect();
    let (mut gu_qws, mut gu_scs, mut dn_qws, mut dn_scs) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for s in 0..NUM_SLOTS {
        let g_w: Vec<f32> = (0..INTER * HIDDEN)
            .map(|i| det_f32(s * 100_000 + i, 0.3))
            .collect();
        let u_w: Vec<f32> = (0..INTER * HIDDEN)
            .map(|i| det_f32(s * 100_000 + 50_000 + i, 0.3))
            .collect();
        let (gu_qw, gu_sc) = pack_interleaved_gate_up_w3a16(&g_w, &u_w, INTER, HIDDEN);
        let d_w: Vec<f32> = (0..HIDDEN * INTER)
            .map(|i| det_f32(s * 100_000 + 80_000 + i, 0.25))
            .collect();
        let (dn_qw, dn_sc) = quantize_pack_w4a16_g128(&d_w, HIDDEN, INTER);
        gu_qws.push(gu_qw);
        gu_scs.push(gu_sc);
        dn_qws.push(dn_qw);
        dn_scs.push(dn_sc);
    }

    let flat_gu_qw: Vec<u32> = gu_qws.iter().flatten().copied().collect();
    let flat_gu_sc: Vec<f16> = gu_scs.iter().flatten().copied().collect();
    let flat_dn_qw: Vec<u32> = dn_qws.iter().flatten().copied().collect();
    let flat_dn_sc: Vec<f16> = dn_scs.iter().flatten().copied().collect();

    let d_x = g.upload(&x_f16);
    let d_res = g.upload(&res_f16);
    let d_gu_qw = g.upload(&flat_gu_qw);
    let d_gu_sc = g.upload(&flat_gu_sc);
    let d_dn_qw = g.upload(&flat_dn_qw);
    let d_dn_sc = g.upload(&flat_dn_sc);
    let d_slot_tbl = g.upload(&[-1i16, -1, 1, -1, -1, -1, -1, 0]);
    let d_routed_ids = g.upload(&[2i32, 5, 7]);
    let d_routed_wts = g.upload(&[0.45f32, 0.20, 0.35]);
    let (d_hot_slots, d_hot_wts, d_hot_cnt) = (g.alloc(TOP_K * 4), g.alloc(TOP_K * 4), g.alloc(4));
    let (d_out_mid, d_y) = (g.alloc(TOP_K * INTER * 2), g.alloc(HIDDEN * 2));

    let moe = MoeKernels::new(&g.catalog);
    let compute = g.rt.compute().unwrap();
    moe.moe_build_hot_pack_dev(
        compute,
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
        compute,
        d_x.addr,
        d_gu_qw.addr,
        d_gu_sc.addr,
        d_hot_slots.addr,
        d_out_mid.addr,
        TOP_K as i32,
        INTER as i32,
        HIDDEN as i32,
        0.0,
        0.0,
        0,
        None,
        &[],
    )
    .unwrap();
    moe.moe_w4a16_down_accum(
        compute,
        d_out_mid.addr,
        d_dn_qw.addr,
        d_dn_sc.addr,
        d_hot_slots.addr,
        d_hot_wts.addr,
        d_y.addr,
        TOP_K as i32,
        HIDDEN as i32,
        INTER as i32,
        Some(d_res.addr),
        0,
        None,
        &[],
    )
    .unwrap();
    g.sync();

    assert_eq!(g.download::<i32>(d_hot_cnt, 1), vec![2]);
    assert_eq!(g.download::<i32>(d_hot_slots, TOP_K), vec![1, 0, -1]);
    assert_eq!(g.download::<f32>(d_hot_wts, TOP_K), vec![0.45, 0.35, 0.0]);

    let got = g.download_f16_as_f32(d_y, HIDDEN);
    let exp = ref_moe_w3gu_w4dn_m1(
        &x_f16,
        &[1, 0, -1],
        &[0.45, 0.35, 0.0],
        &gu_qws,
        &gu_scs,
        &dn_qws,
        &dn_scs,
        &res_f16,
        HIDDEN,
        INTER,
    );
    assert_parity("moe_w3a16_gu_w4a16_dn", &got, &exp, 0.05, 0.9999);
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_moe_w4a16_down_m2_hc_inject_parity() {
    let mut g = GpuTestCtx::new();
    let (hidden, inter, num_slots, num_groups) = (2048usize, 512usize, 6usize, 6usize);

    let (all_qw, all_sc) = build_w4_expert_bank(num_slots, hidden, inter, 12000, 90000, 0.04);
    let sh_w: Vec<f32> = (0..hidden * inter)
        .map(|i| det_f32(990000 + i, 0.04))
        .collect();
    let (sh_qw, sh_sc) = quantize_pack_w4a16_g128(&sh_w, hidden, inter);

    let h_x_mid: Vec<f16> = (0..8 * inter).map(|i| det_f16(410000 + i, 0.25)).collect();
    let h_sh_mid: Vec<f16> = (0..2 * inter).map(|i| det_f16(420000 + i, 0.25)).collect();
    let h_xhc_init: Vec<f16> = (0..2 * 4 * hidden)
        .map(|i| det_f16(510000 + i, 0.3))
        .collect();
    let h_mlp_post: Vec<f32> = (0..2 * 4).map(|i| det_f32(710000 + i, 0.5) + 0.5).collect();
    let h_sh_post: Vec<f32> = (0..2 * 4).map(|i| det_f32(760000 + i, 0.4) + 0.3).collect();

    let h_group_slots = [0i32, 2, 1, 3, 4, 5];
    let h_group_cnt = [2i32, 2, 1, 1, 1, 1];
    let mut h_group_toks = vec![0i32; num_groups * 8];
    let mut h_group_pairs = vec![0i32; num_groups * 8];
    let mut h_group_wts = vec![0.0f32; num_groups * 8];
    for (g_idx, entries) in [
        (0usize, &[(0i32, 0i32, 0.30f32), (1, 4, 0.28)][..]),
        (1, &[(0, 1, 0.25), (1, 5, 0.22)]),
        (2, &[(0, 2, 0.25)]),
        (3, &[(0, 3, 0.20)]),
        (4, &[(1, 6, 0.27)]),
        (5, &[(1, 7, 0.23)]),
    ] {
        for (p, &(tok, pair, wt)) in entries.iter().enumerate() {
            h_group_toks[g_idx * 8 + p] = tok;
            h_group_pairs[g_idx * 8 + p] = pair;
            h_group_wts[g_idx * 8 + p] = wt;
        }
    }

    let (d_qw, d_sc) = (g.upload(&all_qw), g.upload(&all_sc));
    let (d_sh_qw, d_sh_sc) = (g.upload(&sh_qw), g.upload(&sh_sc));
    let (d_x_mid, d_sh_mid) = (g.upload(&h_x_mid), g.upload(&h_sh_mid));
    let (d_g_slots, d_g_cnt) = (g.upload(&h_group_slots), g.upload(&h_group_cnt));
    let (d_g_toks, d_g_pairs, d_g_wts) = (
        g.upload(&h_group_toks),
        g.upload(&h_group_pairs),
        g.upload(&h_group_wts),
    );
    let (d_xhc, d_mlp_post, d_sh_post) = (
        g.upload(&h_xhc_init),
        g.upload(&h_mlp_post),
        g.upload(&h_sh_post),
    );

    MoeKernels::new(&g.catalog)
        .moe_w4a16_down_m2_hc_inject(
            g.rt.compute().unwrap(),
            d_x_mid.addr,
            d_qw.addr,
            d_sc.addr,
            d_g_slots.addr,
            d_g_cnt.addr,
            d_g_toks.addr,
            d_g_pairs.addr,
            d_g_wts.addr,
            d_xhc.addr,
            d_mlp_post.addr,
            4,
            None,
            Some(d_sh_post.addr),
            4,
            Some((d_sh_mid.addr, d_sh_qw.addr, d_sh_sc.addr)),
            num_groups as i32,
            hidden as i32,
            inter as i32,
            0,
            None,
            &[],
        )
        .unwrap();
    g.sync();

    let got = g.download_f16_as_f32(d_xhc, h_xhc_init.len());
    let (qw_stride, sc_stride) = ((hidden * inter) / 8, hidden * (inter / 128));
    let mut moe_ref = vec![0.0f32; 2 * hidden];
    for grp in 0..num_groups {
        let slot = h_group_slots[grp] as usize;
        let slot_qw = &all_qw[slot * qw_stride..(slot + 1) * qw_stride];
        let slot_sc = &all_sc[slot * sc_stride..(slot + 1) * sc_stride];
        for p in 0..h_group_cnt[grp] as usize {
            let (tok, pid, wt) = (
                h_group_toks[grp * 8 + p] as usize,
                h_group_pairs[grp * 8 + p] as usize,
                h_group_wts[grp * 8 + p],
            );
            let y_e = ref_w4a16_linear(
                &h_x_mid[pid * inter..(pid + 1) * inter],
                slot_qw,
                slot_sc,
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
    let mut exp = vec![0.0f32; 2 * 4 * hidden];
    for tok in 0..2 {
        let sh_y = ref_w4a16_linear(
            &h_sh_mid[tok * inter..(tok + 1) * inter],
            &sh_qw,
            &sh_sc,
            1,
            hidden,
            inter,
            None,
        );
        for st in 0..4 {
            let (mp, sp) = (h_mlp_post[tok * 4 + st], h_sh_post[tok * 4 + st]);
            for h in 0..hidden {
                let idx = (tok * 4 + st) * hidden + h;
                exp[idx] = h_xhc_init[idx].to_f32() + mp * moe_ref[tok * hidden + h] + sp * sh_y[h];
            }
        }
    }
    assert_parity("moe_w4a16_down_m2_hc_inject", &got, &exp, 0.02, 0.99999);
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU and compiled .zebin_pack"]
fn live_a770_w4a16_linear_hc_inject_parity() {
    let mut g = GpuTestCtx::new();
    let (n, k, max_m) = (2048usize, 1024usize, 2usize);

    let h_x: Vec<f16> = (0..max_m * k).map(|i| det_f16(1000 + i, 0.2)).collect();
    let h_w: Vec<f32> = (0..n * k).map(|i| det_f32(5000 + i, 0.04)).collect();
    let (h_qw, h_sc) = quantize_pack_w4a16_g128(&h_w, n, k);
    let h_x_hc_init: Vec<f16> = (0..max_m * 4 * n)
        .map(|i| det_f16(200000 + i, 0.3))
        .collect();
    let h_hc_post: Vec<f32> = (0..max_m * 4)
        .map(|i| det_f32(300000 + i, 0.6) + 0.5)
        .collect();

    let (d_x, d_qw, d_sc, d_post) = (
        g.upload(&h_x),
        g.upload(&h_qw),
        g.upload(&h_sc),
        g.upload(&h_hc_post),
    );
    let (d_xhc_f, d_xhc_u, d_tmp_y) = (
        g.alloc(h_x_hc_init.len() * 2),
        g.alloc(h_x_hc_init.len() * 2),
        g.alloc(max_m * n * 2),
    );
    let cat = std::rc::Rc::clone(&g.catalog);
    let k_hc_inj = cat
        .hot_or_find_esimd(Some(HotKernel::HcBlockInject), KernelUnit::HcQsaPle, || {
            "launch_hc_block_inject_implILi32ELi16EE".to_owned()
        })
        .unwrap();

    for (m, post_stride) in [(1usize, 0i32), (2, 4), (2, 0)] {
        g.write(d_xhc_f, &h_x_hc_init);
        g.write(d_xhc_u, &h_x_hc_init);

        let w4 = W4a16Kernels::new(&g.catalog);
        let compute = g.rt.compute().unwrap();
        w4.w4a16_linear_hc_inject(
            compute,
            d_x.addr,
            d_qw.addr,
            d_sc.addr,
            d_xhc_f.addr,
            d_post.addr,
            post_stride,
            m as i32,
            n as i32,
            k as i32,
            None,
            &[],
        )
        .unwrap();
        w4.w4a16_linear(
            compute,
            d_x.addr,
            d_qw.addr,
            d_sc.addr,
            d_tmp_y.addr,
            m as i32,
            n as i32,
            k as i32,
            None,
            None,
            &[],
        )
        .unwrap();
        let num_chunks = (n / 32) as i32;
        let num_wgs_x = ((num_chunks + 15) / 16) as u32;
        let slices: Vec<(u64, u64, u32)> = if post_stride == 4 || m == 1 {
            vec![(d_tmp_y.addr, d_xhc_u.addr, m as u32)]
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
        for (bo, xhc, gy) in slices {
            let args = LaunchArgs::new()
                .scalar_i32(num_chunks)
                .scalar_i32(n as i32)
                .device_addr(bo)
                .device_addr(d_post.addr)
                .device_addr(xhc)
                .device_addr(xhc)
                .scalar_bool(false)
                .device_addr(0);
            compute
                .launch_kernel(
                    k_hc_inj,
                    GroupSize::new(16, 1, 1),
                    GroupCount::new(num_wgs_x, gy, 1),
                    &args,
                    None,
                    &[],
                )
                .unwrap();
        }
        g.sync();

        let got = g.download_f16_as_f32(d_xhc_f, m * 4 * n);
        let expected = g.download_f16_as_f32(d_xhc_u, m * 4 * n);
        assert_parity(
            &format!("w4a16_linear_hc_inject M={m} stride={post_stride}"),
            &got,
            &expected,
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
    let (hidden, inter, num_slots, top_k, m2) = (2048usize, 512usize, 8usize, 4usize, 2usize);

    let (all_qw, all_sc) = build_w4_expert_bank(num_slots, hidden, inter, 10000, 100000, 0.04);
    let h_x_mid: Vec<f16> = (0..top_k * inter)
        .map(|i| det_f16(400000 + i, 0.25))
        .collect();
    let h_xhc_init: Vec<f16> = (0..2 * 4 * hidden)
        .map(|i| det_f16(500000 + i, 0.3))
        .collect();
    let h_sh_out: Vec<f16> = (0..2 * hidden).map(|i| det_f16(600000 + i, 0.2)).collect();
    let h_mlp_post: Vec<f32> = (0..2 * 4).map(|i| det_f32(700000 + i, 0.5) + 0.5).collect();
    let h_sh_post: Vec<f32> = (0..2 * 4).map(|i| det_f32(750000 + i, 0.4) + 0.3).collect();
    let h_pair_out: Vec<f16> = (0..m2 * top_k * hidden)
        .map(|i| det_f16(800000 + i, 0.15))
        .collect();
    let h_tok_pairs: Vec<i32> = (0..(m2 * top_k) as i32).collect();

    let (d_qw, d_sc, d_x_mid) = (g.upload(&all_qw), g.upload(&all_sc), g.upload(&h_x_mid));
    let (d_ids, d_wts) = (
        g.upload(&[1i32, 3, 5, 7]),
        g.upload(&[0.35f32, 0.25, 0.22, 0.18]),
    );
    let (d_xhc_f, d_xhc_u) = (g.alloc(h_xhc_init.len() * 2), g.alloc(h_xhc_init.len() * 2));
    let (d_sh_out, d_mlp_post, d_sh_post) = (
        g.upload(&h_sh_out),
        g.upload(&h_mlp_post),
        g.upload(&h_sh_post),
    );
    let d_moe_out = g.alloc(2 * hidden * 2);
    let (d_pair_out, d_tok_cnt, d_tok_pairs) = (
        g.upload(&h_pair_out),
        g.upload(&[top_k as i32, top_k as i32]),
        g.upload(&h_tok_pairs),
    );

    let sh_w: Vec<f32> = (0..hidden * inter)
        .map(|i| det_f32(900000 + i, 0.04))
        .collect();
    let (sh_qw, sh_sc) = quantize_pack_w4a16_g128(&sh_w, hidden, inter);
    let h_sh_mid: Vec<f16> = (0..m2 * inter).map(|i| det_f16(950000 + i, 0.25)).collect();
    let (d_sh_qw, d_sh_sc, d_sh_mid) = (g.upload(&sh_qw), g.upload(&sh_sc), g.upload(&h_sh_mid));

    let cat = std::rc::Rc::clone(&g.catalog);
    let k_dual_hc = cat
        .hot_or_find_esimd(
            Some(HotKernel::HcDualBlockInject {
                chunk64: true,
                has_res: false,
                has_b: true,
            }),
            KernelUnit::HcQsaPle,
            || "launch_hc_dual_block_inject_implILi64ELi8ELb0ELb1EE".to_owned(),
        )
        .unwrap();
    let k_red2 = cat
        .hot_or_find(
            Some(HotKernel::MoeW4a16DownReduceStage2 { vec64: true }),
            KernelUnit::MoeW4a16,
            |k| {
                k.execution_env().simd_size == 1
                    && k.name().contains("launch_moe_w4a16_down_reduce_stage2ERN")
                    && !k.name().ends_with("0_")
            },
        )
        .unwrap();

    let num_chunks = (hidden / 64) as i32;
    let num_wgs_x = ((num_chunks + 7) / 8) as u32;
    let dual_args = LaunchArgs::new()
        .scalar_i32(num_chunks)
        .scalar_i32(hidden as i32)
        .device_addr(d_moe_out.addr)
        .device_addr(d_mlp_post.addr)
        .device_addr(d_xhc_u.addr)
        .device_addr(d_xhc_u.addr)
        .device_addr(d_sh_out.addr)
        .device_addr(d_sh_post.addr);
    let red_args = LaunchArgs::new()
        .scalar_i32(num_chunks)
        .device_addr(d_tok_cnt.addr)
        .device_addr(d_tok_pairs.addr)
        .scalar_i32(top_k as i32)
        .device_addr(d_pair_out.addr)
        .scalar_i32(hidden as i32)
        .device_addr(0)
        .device_addr(d_moe_out.addr);

    // Part A: M=1 moe_w4a16_down_accum_hc_inject
    g.write(d_xhc_f, &h_xhc_init);
    g.write(d_xhc_u, &h_xhc_init);
    {
        let moe = MoeKernels::new(&g.catalog);
        let c = g.rt.compute().unwrap();
        moe.moe_w4a16_down_accum_hc_inject(
            c,
            d_x_mid.addr,
            d_qw.addr,
            d_sc.addr,
            d_ids.addr,
            d_wts.addr,
            d_xhc_f.addr,
            d_mlp_post.addr,
            Some(d_sh_out.addr),
            Some(d_sh_post.addr),
            None,
            top_k as i32,
            hidden as i32,
            inter as i32,
            0,
            None,
            &[],
        )
        .unwrap();
        moe.moe_w4a16_down_accum(
            c,
            d_x_mid.addr,
            d_qw.addr,
            d_sc.addr,
            d_ids.addr,
            d_wts.addr,
            d_moe_out.addr,
            top_k as i32,
            hidden as i32,
            inter as i32,
            None,
            0,
            None,
            &[],
        )
        .unwrap();
        c.launch_kernel(
            k_dual_hc,
            GroupSize::new(8, 1, 1),
            GroupCount::new(num_wgs_x, 1, 1),
            &dual_args,
            None,
            &[],
        )
        .unwrap();
    }
    g.sync();
    let (got, exp) = (
        g.download_f16_as_f32(d_xhc_f, 4 * hidden),
        g.download_f16_as_f32(d_xhc_u, 4 * hidden),
    );
    assert_parity("moe_down_accum_hc_inject M=1", &got, &exp, 1e-3, 0.99999);

    // Part B: M=2 moe_w4a16_down_reduce_stage2_hc_inject
    g.write(d_xhc_f, &h_xhc_init);
    g.write(d_xhc_u, &h_xhc_init);
    {
        let c = g.rt.compute().unwrap();
        MoeKernels::new(&g.catalog)
            .moe_w4a16_down_reduce_stage2_hc_inject(
                c,
                d_pair_out.addr,
                d_tok_cnt.addr,
                d_tok_pairs.addr,
                d_xhc_f.addr,
                d_mlp_post.addr,
                4,
                Some(d_sh_out.addr),
                Some(d_sh_post.addr),
                4,
                m2 as i32,
                top_k as i32,
                hidden as i32,
                None,
                &[],
            )
            .unwrap();
        c.launch_kernel(
            k_red2,
            GroupSize::new(8, 1, 1),
            GroupCount::new(num_wgs_x, m2 as u32, 1),
            &red_args,
            None,
            &[],
        )
        .unwrap();
        c.launch_kernel(
            k_dual_hc,
            GroupSize::new(8, 1, 1),
            GroupCount::new(num_wgs_x, m2 as u32, 1),
            &dual_args,
            None,
            &[],
        )
        .unwrap();
    }
    g.sync();
    let (got, exp) = (
        g.download_f16_as_f32(d_xhc_f, m2 * 4 * hidden),
        g.download_f16_as_f32(d_xhc_u, m2 * 4 * hidden),
    );
    assert_parity(
        "moe_down_reduce_stage2_hc_inject M=2",
        &got,
        &exp,
        1e-3,
        0.99999,
    );

    // Part C: M=1 folded shared_dn
    g.write(d_xhc_f, &h_xhc_init);
    g.write(d_xhc_u, &h_xhc_init);
    {
        let moe = MoeKernels::new(&g.catalog);
        let w4 = W4a16Kernels::new(&g.catalog);
        let c = g.rt.compute().unwrap();
        moe.moe_w4a16_down_accum_hc_inject(
            c,
            d_x_mid.addr,
            d_qw.addr,
            d_sc.addr,
            d_ids.addr,
            d_wts.addr,
            d_xhc_f.addr,
            d_mlp_post.addr,
            None,
            Some(d_sh_post.addr),
            Some((d_sh_mid.addr, d_sh_qw.addr, d_sh_sc.addr)),
            top_k as i32,
            hidden as i32,
            inter as i32,
            0,
            None,
            &[],
        )
        .unwrap();
        w4.w4a16_linear(
            c,
            d_sh_mid.addr,
            d_sh_qw.addr,
            d_sh_sc.addr,
            d_sh_out.addr,
            1,
            hidden as i32,
            inter as i32,
            None,
            None,
            &[],
        )
        .unwrap();
        moe.moe_w4a16_down_accum(
            c,
            d_x_mid.addr,
            d_qw.addr,
            d_sc.addr,
            d_ids.addr,
            d_wts.addr,
            d_moe_out.addr,
            top_k as i32,
            hidden as i32,
            inter as i32,
            None,
            0,
            None,
            &[],
        )
        .unwrap();
        c.launch_kernel(
            k_dual_hc,
            GroupSize::new(8, 1, 1),
            GroupCount::new(num_wgs_x, 1, 1),
            &dual_args,
            None,
            &[],
        )
        .unwrap();
    }
    g.sync();
    let (got, exp) = (
        g.download_f16_as_f32(d_xhc_f, 4 * hidden),
        g.download_f16_as_f32(d_xhc_u, 4 * hidden),
    );
    assert_parity(
        "moe_down_accum_hc_inject_shared_dn M=1",
        &got,
        &exp,
        1e-3,
        0.99999,
    );

    // Part D: M=2 folded shared_dn
    g.write(d_xhc_f, &h_xhc_init);
    g.write(d_xhc_u, &h_xhc_init);
    {
        let c = g.rt.compute().unwrap();
        MoeKernels::new(&g.catalog)
            .moe_w4a16_down_reduce_stage2_hc_inject_shared_dn(
                c,
                d_pair_out.addr,
                d_tok_cnt.addr,
                d_tok_pairs.addr,
                d_sh_mid.addr,
                d_sh_qw.addr,
                d_sh_sc.addr,
                d_xhc_f.addr,
                d_mlp_post.addr,
                4,
                d_sh_post.addr,
                4,
                m2 as i32,
                top_k as i32,
                hidden as i32,
                inter as i32,
                0,
                None,
                &[],
            )
            .unwrap();
        W4a16Kernels::new(&g.catalog)
            .w4a16_linear(
                c,
                d_sh_mid.addr,
                d_sh_qw.addr,
                d_sh_sc.addr,
                d_sh_out.addr,
                m2 as i32,
                hidden as i32,
                inter as i32,
                None,
                None,
                &[],
            )
            .unwrap();
        c.launch_kernel(
            k_red2,
            GroupSize::new(8, 1, 1),
            GroupCount::new(num_wgs_x, m2 as u32, 1),
            &red_args,
            None,
            &[],
        )
        .unwrap();
        c.launch_kernel(
            k_dual_hc,
            GroupSize::new(8, 1, 1),
            GroupCount::new(num_wgs_x, m2 as u32, 1),
            &dual_args,
            None,
            &[],
        )
        .unwrap();
    }
    g.sync();
    let (got, exp) = (
        g.download_f16_as_f32(d_xhc_f, m2 * 4 * hidden),
        g.download_f16_as_f32(d_xhc_u, m2 * 4 * hidden),
    );
    assert_parity(
        "moe_down_reduce_stage2_hc_inject_shared_dn M=2",
        &got,
        &exp,
        1e-3,
        0.99999,
    );
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_moe_router_stage1_with_shared_gu_parity() {
    let mut g = GpuTestCtx::new();
    const NUM_EXPERTS: usize = 256;
    const HIDDEN: usize = 2048;
    const SH_INTER: usize = 512;
    const NUM_KG: usize = HIDDEN / 128;
    const NUM_SH_TILES: usize = SH_INTER / 16;

    let x_vals: Vec<f16> = (0..2 * HIDDEN).map(|i| det_f16(i + 17, 0.7)).collect();
    let router_w: Vec<f16> = (0..NUM_EXPERTS * HIDDEN)
        .map(|i| det_f16(i + 101, 0.4))
        .collect();
    let router_bias: Vec<f32> = (0..NUM_EXPERTS).map(|i| det_f32(i + 303, 0.25)).collect();
    let sh_gu_f32: Vec<f32> = (0..2 * SH_INTER * HIDDEN)
        .map(|i| det_f32(i + 509, 0.35))
        .collect();
    let (sh_qw, sh_sc) = quantize_pack_w4a16_g128(&sh_gu_f32, 2 * SH_INTER, HIDDEN);

    let (d_x, d_rw, d_rb) = (
        g.upload(&x_vals),
        g.upload(&router_w),
        g.upload(&router_bias),
    );
    let (d_sh_qw, d_sh_sc) = (g.upload(&sh_qw), g.upload(&sh_sc));
    let (d_logits_f, d_logits_u) = (g.alloc(2 * NUM_EXPERTS * 4), g.alloc(2 * NUM_EXPERTS * 4));
    let (d_mid_f, d_mid_u) = (g.alloc(2 * SH_INTER * 2), g.alloc(2 * SH_INTER * 2));

    let cat = std::rc::Rc::clone(&g.catalog);
    for m in [1usize, 2usize] {
        let m2 = m == 2;
        let k_fused = cat
            .hot_or_find_esimd(
                Some(HotKernel::MoeRouterStage1WithSharedGu { m_idx: m - 1 }),
                KernelUnit::HcQsaPle,
                || format!("launch_moe_router_stage1_with_shared_gu_implILi{m}EE"),
            )
            .expect("fused router+shared_gu kernel");
        let k_router_u = cat
            .hot_or_find(
                Some(HotKernel::MoeRouter512TopkStage1 { m_idx: m - 1 }),
                KernelUnit::HcQsaPle,
                |k| {
                    let pat = format!("launch_moe_router_512_topk_implILi{m}EE");
                    k.execution_env().simd_size == 1
                        && k.name().contains(&pat)
                        && k.name().contains("EUlNS3_7nd_item")
                },
            )
            .expect("unfused router stage1 kernel");

        let router_wgs = NUM_EXPERTS.div_ceil(4) as i32;
        let mut fused_args = LaunchArgs::new()
            .scalar_i32(router_wgs)
            .scalar_i32((HIDDEN / 32) as i32)
            .scalar_i32(NUM_EXPERTS as i32)
            .scalar_i32(HIDDEN as i32)
            .device_addr(d_rw.addr)
            .device_addr(d_x.addr)
            .device_addr(d_logits_f.addr)
            .device_addr(d_rb.addr)
            .scalar_i32(NUM_KG as i32)
            .scalar_i32(NUM_SH_TILES as i32)
            .device_addr(d_sh_qw.addr)
            .device_addr(d_sh_sc.addr)
            .device_addr(d_mid_f.addr);
        if m2 {
            fused_args = fused_args.scalar_i32(SH_INTER as i32);
        }
        let router_u_args = LaunchArgs::new()
            .scalar_i32((HIDDEN / 32) as i32)
            .scalar_i32(NUM_EXPERTS as i32)
            .scalar_i32(HIDDEN as i32)
            .device_addr(d_rw.addr)
            .device_addr(d_x.addr)
            .device_addr(d_logits_u.addr)
            .device_addr(d_rb.addr);

        let compute = g.rt.compute().unwrap();
        compute
            .launch_kernel(
                k_fused,
                GroupSize::d1(16),
                GroupCount::d1((router_wgs as usize + NUM_SH_TILES) as u32),
                &fused_args,
                None,
                &[],
            )
            .unwrap();
        compute
            .launch_kernel(
                k_router_u,
                GroupSize::d1(32),
                GroupCount::d1(NUM_EXPERTS.div_ceil(8) as u32),
                &router_u_args,
                None,
                &[],
            )
            .unwrap();
        if m2 {
            let k_sh_u = cat
                .hot_or_find_esimd(
                    Some(HotKernel::FusedGateUpSiluVerifyM2Sk16),
                    KernelUnit::W4a16Gemv,
                    || "launch_fused_gate_up_silu_verify_slmILi2ELi16EE".to_owned(),
                )
                .unwrap();
            let sh_args = LaunchArgs::new()
                .scalar_i32(NUM_KG as i32)
                .scalar_i32(NUM_SH_TILES as i32)
                .device_addr(d_sh_qw.addr)
                .device_addr(d_x.addr)
                .scalar_i32(HIDDEN as i32)
                .device_addr(d_sh_sc.addr)
                .device_addr(d_mid_u.addr)
                .scalar_i32(SH_INTER as i32);
            compute
                .launch_kernel(
                    k_sh_u,
                    GroupSize::d1(16),
                    GroupCount::d1(NUM_SH_TILES as u32),
                    &sh_args,
                    None,
                    &[],
                )
                .unwrap();
        } else {
            let k_sh_u = cat
                .hot_or_find_esimd(
                    Some(HotKernel::FusedGateUpSiluM1 {
                        sk_idx: HotKernel::silu_m1_sk_idx(16).unwrap(),
                    }),
                    KernelUnit::W4a16Gemv,
                    || "launch_fused_gate_up_silu_m1ILi16EE".to_owned(),
                )
                .unwrap();
            let sh_args = LaunchArgs::new()
                .scalar_i32(NUM_KG as i32)
                .scalar_i32(NUM_SH_TILES as i32)
                .device_addr(d_x.addr)
                .device_addr(d_sh_qw.addr)
                .device_addr(d_sh_sc.addr)
                .device_addr(d_mid_u.addr);
            compute
                .launch_kernel(
                    k_sh_u,
                    GroupSize::d1(16),
                    GroupCount::d1(NUM_SH_TILES as u32),
                    &sh_args,
                    None,
                    &[],
                )
                .unwrap();
        }
        g.sync();

        let (logits_f, logits_u): (Vec<f32>, Vec<f32>) = (
            g.download(d_logits_f, m * NUM_EXPERTS),
            g.download(d_logits_u, m * NUM_EXPERTS),
        );
        let (mid_f, mid_u) = (
            g.download_f16_as_f32(d_mid_f, m * SH_INTER),
            g.download_f16_as_f32(d_mid_u, m * SH_INTER),
        );
        assert_parity(
            &format!("router_s1_shared_gu M={m} logits"),
            &logits_f,
            &logits_u,
            1e-4,
            0.9999999,
        );
        assert_parity(
            &format!("router_s1_shared_gu M={m} mid"),
            &mid_f,
            &mid_u,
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
    const LOWRANK: usize = 256;
    const UP_K_PAD: usize = 256;
    const EPS: f32 = 1e-6;

    let x_hc: Vec<f16> = (0..4 * HIDDEN).map(|i| det_f16(i + 5, 1.2)).collect();
    let hc_norm_w: Vec<f32> = (0..4 * HIDDEN)
        .map(|i| 0.8 + det_f32(i + 13, 0.3))
        .collect();
    let inject_w: Vec<f16> = (0..4 * 4 * HIDDEN).map(|i| det_f16(i + 29, 0.05)).collect();
    let down_f32: Vec<f32> = (0..LOWRANK * 4 * HIDDEN)
        .map(|i| det_f32(i + 41, 0.04))
        .collect();
    let up_f32: Vec<f32> = (0..4 * HIDDEN * UP_K_PAD)
        .map(|i| det_f32(i + 71, 0.08))
        .collect();
    let (down_qw, down_sc) = quantize_pack_w4a16_g128(&down_f32, LOWRANK, 4 * HIDDEN);
    let (up_qw, up_sc) = quantize_pack_w4a16_g128(&up_f32, 4 * HIDDEN, UP_K_PAD);

    let d_x_hc = g.upload(&x_hc);
    let d_norm_w = g.upload(&hc_norm_w);
    let d_inj_w = g.upload(&inject_w);
    let (d_dn_qw, d_dn_sc) = (g.upload(&down_qw), g.upload(&down_sc));
    let (d_up_qw, d_up_sc) = (g.upload(&up_qw), g.upload(&up_sc));
    let (d_normed, d_mid_pad) = (g.alloc(4 * HIDDEN * 2), g.alloc(UP_K_PAD * 2));
    let (d_out_mixed, d_out_post) = (g.alloc(HIDDEN * 2), g.alloc(16));

    MiscKernels::new(&g.catalog)
        .dhc4_fused_2k(
            g.rt.compute().unwrap(),
            &DhcFused2kArgs {
                format: DhcWeightFormat::W4A16,
                x_hc: d_x_hc.addr,
                hc_norm_w: d_norm_w.addr,
                inject_w_f16: Some(d_inj_w.addr),
                down_w: d_dn_qw.addr,
                down_s: d_dn_sc.addr,
                up_w: d_up_qw.addr,
                up_s: d_up_sc.addr,
                hc_normed_scratch: d_normed.addr,
                hc_mid_pad_scratch: d_mid_pad.addr,
                out_mixed: d_out_mixed.addr,
                out_post: Some(d_out_post.addr),
                hidden: HIDDEN as i32,
                lowrank: LOWRANK as i32,
                up_k_pad: UP_K_PAD as i32,
                eps: EPS,
                m: 1,
                prev_block_out: None,
                prev_h_post: None,
                x_hc_injected_out: None,
            },
            None,
            &[],
        )
        .unwrap();
    g.sync();

    let out_gpu = g.download_f16_as_f32(d_out_mixed, HIDDEN);
    let post_gpu: Vec<f32> = g.download(d_out_post, 4);
    let (ref_mixed, ref_post) = ref_dhc4_2k(
        &x_hc, &hc_norm_w, &inject_w, &down_qw, &down_sc, &up_qw, &up_sc, 1, HIDDEN, LOWRANK,
        UP_K_PAD, EPS,
    );
    assert_parity("DHC4 M=1 Qwen4 H=2048", &out_gpu, &ref_mixed, 1e-2, 0.99999);
    assert!(max_abs_err_f32(&post_gpu, &ref_post) <= 1e-4);

    // 2. MoE Router Stage1 + Stage2Fast256M1 parity + GPU timestamp comparison vs baseline
    const E: usize = 256;
    const TOP_K: usize = 8;
    const SH_INTER: usize = 512;
    let x_r: Vec<f16> = (0..HIDDEN).map(|i| det_f16(i + 17, 0.7)).collect();
    let rw: Vec<f16> = (0..E * HIDDEN).map(|i| det_f16(i + 101, 0.4)).collect();
    let rb: Vec<f32> = (0..E).map(|i| det_f32(i + 303, 0.25)).collect();
    let sgw: Vec<f16> = (0..HIDDEN).map(|i| det_f16(i + 77, 0.3)).collect();
    let sh_gu_f32: Vec<f32> = (0..2 * SH_INTER * HIDDEN)
        .map(|i| det_f32(i + 509, 0.35))
        .collect();
    let (sh_qw, sh_sc) = quantize_pack_w4a16_g128(&sh_gu_f32, 2 * SH_INTER, HIDDEN);
    let slot_table: Vec<i16> = (0..E)
        .map(|i| if i % 11 == 0 { -1 } else { i as i16 })
        .collect();

    let (rx, rrw, rrb) = (g.upload(&x_r), g.upload(&rw), g.upload(&rb));
    let (rsgw, rmp) = (g.upload(&sgw), g.upload(&[0.4f32, 0.8, 1.2, 1.6]));
    let (rsh_qw, rsh_sc, rsl) = (g.upload(&sh_qw), g.upload(&sh_sc), g.upload(&slot_table));
    let (r_logits_b, r_logits_n) = (g.alloc(E * 4), g.alloc(E * 4));
    let (r_mid_b, r_mid_n) = (g.alloc(SH_INTER * 2), g.alloc(SH_INTER * 2));
    let (r_ids_b, r_ids_n) = (g.alloc(TOP_K * 4), g.alloc(TOP_K * 4));
    let (r_wts_b, r_wts_n) = (g.alloc(TOP_K * 4), g.alloc(TOP_K * 4));
    let (r_sp_b, r_sp_n) = (g.alloc(16), g.alloc(16));
    let (r_hs_b, r_hs_n) = (g.alloc(TOP_K * 4), g.alloc(TOP_K * 4));
    let (r_hw_b, r_hw_n) = (g.alloc(TOP_K * 4), g.alloc(TOP_K * 4));

    let cat = std::rc::Rc::clone(&g.catalog);
    let k_s1_base = cat
        .hot_or_find_esimd(
            Some(HotKernel::MoeRouterStage1WithSharedGu { m_idx: 0 }),
            KernelUnit::HcQsaPle,
            || "launch_moe_router_stage1_with_shared_gu_implILi1EE".to_owned(),
        )
        .unwrap();
    let k_s2_base = cat
        .hot_or_find(
            Some(HotKernel::MoeRouter512TopkStage2 { m_idx: 0 }),
            KernelUnit::HcQsaPle,
            |k| {
                k.execution_env().simd_size == 1
                    && k.name().contains("launch_moe_router_512_topk_implILi1EE")
                    && k.name().ends_with("nd_itemILi1EEEE0_")
            },
        )
        .unwrap();
    let k_s1_new = cat
        .hot_or_find_esimd(
            Some(HotKernel::MoeRouterStage1SharedGuGateM1),
            KernelUnit::HcQsaPle,
            || "launch_moe_router_stage1_shared_gu_gate_m1ERN".to_owned(),
        )
        .unwrap();
    let k_s2_new = cat
        .hot_or_find_esimd(
            Some(HotKernel::MoeRouterStage2Fast256M1),
            KernelUnit::HcQsaPle,
            || "launch_moe_router_stage2_fast_256_m1ERN".to_owned(),
        )
        .unwrap();

    let args_s1_b = LaunchArgs::new()
        .scalar_i32((E / 4) as i32)
        .scalar_i32((HIDDEN / 32) as i32)
        .scalar_i32(E as i32)
        .scalar_i32(HIDDEN as i32)
        .device_addr(rrw.addr)
        .device_addr(rx.addr)
        .device_addr(r_logits_b.addr)
        .device_addr(rrb.addr)
        .scalar_i32((HIDDEN / 128) as i32)
        .scalar_i32((SH_INTER / 16) as i32)
        .device_addr(rsh_qw.addr)
        .device_addr(rsh_sc.addr)
        .device_addr(r_mid_b.addr);
    let args_s2_b = LaunchArgs::new()
        .device_addr(rsgw.addr)
        .scalar_bool(false)
        .device_addr(rmp.addr)
        .device_addr(r_sp_b.addr)
        .scalar_i32((HIDDEN / 32) as i32)
        .scalar_i32(HIDDEN as i32)
        .device_addr(rx.addr)
        .device_addr(r_logits_b.addr)
        .scalar_i32(E as i32)
        .device_addr(r_ids_b.addr)
        .scalar_i32(TOP_K as i32)
        .device_addr(r_wts_b.addr)
        .scalar_bool(false)
        .scalar_f32(1.0)
        .scalar_i32(0)
        .scalar_bool(true)
        .scalar_f32(1.0)
        .device_addr(0)
        .device_addr(rsl.addr)
        .device_addr(r_hs_b.addr)
        .device_addr(r_hw_b.addr);
    let args_s1_n = LaunchArgs::new()
        .scalar_i32((E / 8) as i32)
        .scalar_i32((HIDDEN / 32) as i32)
        .scalar_i32(E as i32)
        .device_addr(rrw.addr)
        .scalar_i32(HIDDEN as i32)
        .device_addr(rx.addr)
        .device_addr(r_logits_n.addr)
        .device_addr(rrb.addr)
        .scalar_i32((HIDDEN / 128) as i32)
        .scalar_i32((SH_INTER / 16) as i32)
        .device_addr(rsh_qw.addr)
        .device_addr(rsh_sc.addr)
        .device_addr(r_mid_n.addr);
    let args_s2_n = LaunchArgs::new()
        .device_addr(rsgw.addr)
        .device_addr(r_sp_n.addr)
        .device_addr(rmp.addr)
        .scalar_i32((HIDDEN / 32) as i32)
        .device_addr(rx.addr)
        .scalar_i32(E as i32)
        .device_addr(r_logits_n.addr)
        .scalar_bool(false)
        .scalar_i32(TOP_K as i32)
        .scalar_f32(1.0)
        .scalar_i32(0)
        .scalar_bool(true)
        .scalar_f32(1.0)
        .device_addr(r_ids_n.addr)
        .device_addr(r_wts_n.addr)
        .device_addr(0)
        .device_addr(rsl.addr)
        .device_addr(r_hs_n.addr)
        .device_addr(r_hw_n.addr);

    let (ev_s1b, ev_s2b, ev_s1n, ev_s2n) = (
        ts_pool.event(0).unwrap(),
        ts_pool.event(1).unwrap(),
        ts_pool.event(2).unwrap(),
        ts_pool.event(3).unwrap(),
    );
    let dev_info = g.ctx.device_info();
    let ts_us = |ev: &Event| -> f64 {
        let (s, e) = ev.query_kernel_timestamp_ticks().unwrap();
        ticks_to_ns(
            ticks_delta(s, e, dev_info.kernel_timestamp_valid_bits),
            dev_info.timer_resolution,
        ) / 1e3
    };
    let mut sums = [0.0f64; 4];
    const ITERS: usize = 30;
    for it in 0..(ITERS + 5) {
        for ev in [ev_s1b, ev_s2b, ev_s1n, ev_s2n] {
            ev.reset().unwrap();
        }
        let c = g.rt.compute().unwrap();
        c.launch_kernel(
            k_s1_base,
            GroupSize::d1(16),
            GroupCount::d1(96),
            &args_s1_b,
            Some(ev_s1b),
            &[],
        )
        .unwrap();
        c.launch_kernel(
            k_s2_base,
            GroupSize::d1(16),
            GroupCount::d1(2),
            &args_s2_b,
            Some(ev_s2b),
            &[],
        )
        .unwrap();
        c.launch_kernel(
            k_s1_new,
            GroupSize::d1(16),
            GroupCount::d1(64),
            &args_s1_n,
            Some(ev_s1n),
            &[],
        )
        .unwrap();
        c.launch_kernel(
            k_s2_new,
            GroupSize::d1(16),
            GroupCount::d1(2),
            &args_s2_n,
            Some(ev_s2n),
            &[],
        )
        .unwrap();
        c.synchronize().unwrap();
        if it >= 5 {
            for (slot, ev) in sums.iter_mut().zip([ev_s1b, ev_s2b, ev_s1n, ev_s2n]) {
                *slot += ts_us(ev);
            }
        }
    }
    eprintln!(
        "[Router warm-L2 timing] base=({:.2}+{:.2}={:.2}us) | new=({:.2}+{:.2}={:.2}us)",
        sums[0] / ITERS as f64,
        sums[1] / ITERS as f64,
        (sums[0] + sums[1]) / ITERS as f64,
        sums[2] / ITERS as f64,
        sums[3] / ITERS as f64,
        (sums[2] + sums[3]) / ITERS as f64,
    );

    assert_eq!(
        g.download::<i32>(r_ids_b, TOP_K),
        g.download::<i32>(r_ids_n, TOP_K),
        "router top-k ids mismatch"
    );
    assert_eq!(
        g.download::<i32>(r_hs_b, TOP_K),
        g.download::<i32>(r_hs_n, TOP_K),
        "router hot slots mismatch"
    );
    let (wts_b, wts_n): (Vec<f32>, Vec<f32>) =
        (g.download(r_wts_b, TOP_K), g.download(r_wts_n, TOP_K));
    let (sp_b, sp_n): (Vec<f32>, Vec<f32>) = (g.download(r_sp_b, 4), g.download(r_sp_n, 4));
    assert!(
        max_abs_err_f32(&wts_b, &wts_n) < 1e-5,
        "router wts mismatch"
    );
    assert!(
        max_abs_err_f32(&sp_b, &sp_n) < 1e-5,
        "router shared_hc_post mismatch"
    );
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_a770_router_m1_512_and_m2_meta_parity() {
    let mut g = GpuTestCtx::new();
    let cat = std::rc::Rc::clone(&g.catalog);
    let k_s2_base = cat
        .hot_or_find(
            Some(HotKernel::MoeRouter512TopkStage2 { m_idx: 0 }),
            KernelUnit::HcQsaPle,
            |k| {
                k.execution_env().simd_size == 1
                    && k.name().contains("launch_moe_router_512_topk_implILi1EE")
                    && k.name().ends_with("nd_itemILi1EEEE0_")
            },
        )
        .expect("base s2");
    let k_s2_512 = cat
        .hot_or_find_esimd(
            Some(HotKernel::MoeRouterStage2Fast512M1),
            KernelUnit::HcQsaPle,
            || "launch_moe_router_stage2_fast_512_m1ERN".to_owned(),
        )
        .expect("fast 512 s2");
    let k_s2_m2 = cat
        .hot_or_find_esimd(None, KernelUnit::HcQsaPle, || {
            "launch_moe_router_512_topk_m2_stage2_metaERN".to_owned()
        })
        .expect("m2 stage2 meta");

    let (num_experts, hidden, top_k) = (512usize, 2560usize, 10usize);
    let h_x: Vec<f16> = (0..2 * hidden).map(|i| det_f16(100 + i, 0.25)).collect();
    let h_logits: Vec<f32> = (0..2 * num_experts)
        .map(|i| det_f32(500 + i, 2.5))
        .collect();
    let h_sh_w: Vec<f16> = (0..hidden).map(|i| det_f16(900 + i, 0.1)).collect();
    let h_slot_tbl: Vec<i16> = (0..num_experts)
        .map(|i| if i % 4 == 0 { (i / 4) as i16 } else { -1 })
        .collect();

    let (d_x, d_logits, d_sh_w) = (g.upload(&h_x), g.upload(&h_logits), g.upload(&h_sh_w));
    let d_mlp_post = g.upload(&[0.4f32, 0.6, 0.8, 1.1, 0.3, 0.7, 0.9, 1.2]);
    let d_slot_tbl = g.upload(&h_slot_tbl);
    let (d_ids_ref, d_ids_new) = (g.alloc(2 * top_k * 4), g.alloc(2 * top_k * 4));
    let (d_wts_ref, d_wts_new) = (g.alloc(2 * top_k * 4), g.alloc(2 * top_k * 4));
    let (d_keff_ref, d_keff_new) = (g.alloc(8), g.alloc(8));
    let (d_sh_ref, d_sh_new) = (g.alloc(2 * 4 * 4), g.alloc(2 * 4 * 4));
    let (d_hs_ref, d_hs_new) = (g.alloc(top_k * 4), g.alloc(top_k * 4));
    let (d_hw_ref, d_hw_new) = (g.alloc(top_k * 4), g.alloc(top_k * 4));
    let d_meta = g.alloc(4096);

    for use_sigmoid in [false, true] {
        {
            let sink = g.rt.compute().unwrap();
            for tok in 0..2usize {
                let logits_addr = d_logits.addr + (tok * num_experts * 4) as u64;
                let x_addr = d_x.addr + (tok * hidden * 2) as u64;
                let mlp_addr = d_mlp_post.addr + (tok * 4 * 4) as u64;
                let ids_ref_addr = d_ids_ref.addr + (tok * top_k * 4) as u64;
                let wts_ref_addr = d_wts_ref.addr + (tok * top_k * 4) as u64;
                let ids_new_addr = d_ids_new.addr + (tok * top_k * 4) as u64;
                let wts_new_addr = d_wts_new.addr + (tok * top_k * 4) as u64;
                let sh_ref_addr = d_sh_ref.addr + (tok * 4 * 4) as u64;
                let sh_new_addr = d_sh_new.addr + (tok * 4 * 4) as u64;

                let args_base = LaunchArgs::new()
                    .device_addr(d_sh_w.addr)
                    .scalar_bool(false)
                    .device_addr(mlp_addr)
                    .device_addr(sh_ref_addr)
                    .scalar_i32((hidden / 32) as i32)
                    .scalar_i32(hidden as i32)
                    .device_addr(x_addr)
                    .device_addr(logits_addr)
                    .scalar_i32(num_experts as i32)
                    .device_addr(ids_ref_addr)
                    .scalar_i32(top_k as i32)
                    .device_addr(wts_ref_addr)
                    .scalar_bool(use_sigmoid)
                    .scalar_f32(1.0)
                    .scalar_i32(top_k as i32)
                    .scalar_bool(true)
                    .scalar_f32(1.0)
                    .device_addr(d_keff_ref.addr)
                    .device_addr(d_slot_tbl.addr)
                    .device_addr(d_hs_ref.addr)
                    .device_addr(d_hw_ref.addr);
                sink.launch_kernel(
                    k_s2_base,
                    GroupSize::d1(16),
                    GroupCount::d1(2),
                    &args_base,
                    None,
                    &[],
                )
                .unwrap();

                let args_512 = LaunchArgs::new()
                    .device_addr(d_sh_w.addr)
                    .device_addr(sh_new_addr)
                    .device_addr(mlp_addr)
                    .scalar_i32((hidden / 32) as i32)
                    .device_addr(x_addr)
                    .scalar_i32(num_experts as i32)
                    .device_addr(logits_addr)
                    .scalar_bool(use_sigmoid)
                    .scalar_i32(top_k as i32)
                    .scalar_f32(1.0)
                    .scalar_i32(top_k as i32)
                    .scalar_bool(true)
                    .scalar_f32(1.0)
                    .device_addr(ids_new_addr)
                    .device_addr(wts_new_addr)
                    .device_addr(d_keff_new.addr)
                    .device_addr(d_slot_tbl.addr)
                    .device_addr(d_hs_new.addr)
                    .device_addr(d_hw_new.addr);
                sink.launch_kernel(
                    k_s2_512,
                    GroupSize::d1(16),
                    GroupCount::d1(2),
                    &args_512,
                    None,
                    &[],
                )
                .unwrap();
            }
        }
        g.sync();

        let (ids_ref, ids_512): (Vec<i32>, Vec<i32>) = (
            g.download(d_ids_ref, 2 * top_k),
            g.download(d_ids_new, 2 * top_k),
        );
        let (wts_ref, wts_512): (Vec<f32>, Vec<f32>) = (
            g.download(d_wts_ref, 2 * top_k),
            g.download(d_wts_new, 2 * top_k),
        );
        let (sh_ref, sh_512): (Vec<f32>, Vec<f32>) =
            (g.download(d_sh_ref, 8), g.download(d_sh_new, 8));
        assert_eq!(
            ids_ref, ids_512,
            "stage2_fast_512_m1 ids mismatch (sigmoid={use_sigmoid})"
        );
        assert!(max_abs_err_f32(&wts_ref, &wts_512) <= 1e-6);
        assert!(max_abs_err_f32(&sh_ref, &sh_512) <= 1e-6);

        let args_m2 = LaunchArgs::new()
            .device_addr(d_sh_w.addr)
            .scalar_bool(false)
            .device_addr(d_mlp_post.addr)
            .device_addr(d_sh_new.addr)
            .scalar_i32(hidden as i32)
            .device_addr(d_x.addr)
            .device_addr(d_logits.addr)
            .scalar_i32(num_experts as i32)
            .device_addr(d_ids_new.addr)
            .scalar_i32(top_k as i32)
            .device_addr(d_wts_new.addr)
            .scalar_bool(use_sigmoid)
            .scalar_f32(1.0)
            .scalar_i32(top_k as i32)
            .scalar_bool(true)
            .scalar_f32(1.0)
            .device_addr(d_keff_new.addr)
            .device_addr(d_slot_tbl.addr)
            .device_addr(d_meta.addr);
        g.rt.compute()
            .unwrap()
            .launch_kernel(
                k_s2_m2,
                GroupSize::d1(32),
                GroupCount::d1(2),
                &args_m2,
                None,
                &[],
            )
            .unwrap();
        g.sync();

        let ids_m2: Vec<i32> = g.download(d_ids_new, 2 * top_k);
        let wts_m2: Vec<f32> = g.download(d_wts_new, 2 * top_k);
        let sh_m2: Vec<f32> = g.download(d_sh_new, 8);
        eprintln!(
            "router parity sigmoid={use_sigmoid}: 512_m1_err={:.2e} m2_meta_err={:.2e} sh_err={:.2e}",
            max_abs_err_f32(&wts_ref, &wts_512),
            max_abs_err_f32(&wts_ref, &wts_m2),
            max_abs_err_f32(&sh_ref, &sh_m2),
        );
        assert_eq!(
            ids_ref, ids_m2,
            "m2_stage2_meta ids mismatch (sigmoid={use_sigmoid})"
        );
        assert!(max_abs_err_f32(&wts_ref, &wts_m2) <= 1e-6);
        assert!(max_abs_err_f32(&sh_ref, &sh_m2) <= 1e-6);
    }
    g.finish();
}

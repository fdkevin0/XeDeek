use half::f16;
use xedeek_core::quant::nvfp4::{ref_gemm_nvfp4_g16, Nvfp4G16Spec};
use xedeek_l0::{
    Gqa64SinkKernels, Gqa64SinkParams, KernelUnit, LoopKernels, MlaAbsorbedDecodeParams,
    MlaFlashPrefillParams, MlaKernels, MlaRouterNoAuxTcParams, MoeDownReduceArgs,
    MoeDownSconvResParams, MoeGroupedDownStage1Params, MoeGroupedGateUpParams,
    MoeM1DownAccumParams, MoeM1GateUpParams, Nvfp4Kernels, SwaAttnDecodeParams,
    SwaAttnVerifyParams,
};

use crate::harness::{cosine_sim_f32, f16_bits, f16_vec, f32_vec, make_nvfp4_matrix, GpuTestCtx};
use crate::refs::{quant_i8_row, softmax_attn_f16, GroupedMoeMeta, Nvfp4MoeBank};

fn bench_nvfp4_cold_l2(
    g: &mut GpuTestCtx,
    bn: usize,
    bk: usize,
    slots: usize,
    warmups: usize,
    iters: usize,
) {
    let (qw_b, sc_b) = (
        Nvfp4G16Spec::qweight_u32_count(bn, bk) * 4,
        Nvfp4G16Spec::scale_u8_count(bn, bk),
    );
    let q_addrs: Vec<u64> = (0..slots).map(|_| g.alloc(qw_b).addr).collect();
    let s_addrs: Vec<u64> = (0..slots).map(|_| g.alloc(sc_b).addr).collect();
    let (x, y) = (g.alloc(bk * 2), g.alloc(bn * 2));
    let (nv, c) = (
        Nvfp4Kernels::new(&g.catalog),
        g.rt.compute().expect("compute"),
    );
    let mut run = |n: usize| {
        for i in 0..n {
            nv.nvfp4_linear(
                c,
                x.addr,
                q_addrs[i % slots],
                s_addrs[i % slots],
                1.0e-4,
                y.addr,
                1,
                bn as i32,
                bk as i32,
                None,
                None,
                &[],
            )
            .expect("nvfp4_linear");
        }
        c.synchronize().expect("sync");
    };
    run(warmups);
    let t0 = std::time::Instant::now();
    run(iters);
    let dt = t0.elapsed().as_secs_f64();
    eprintln!(
        "[NVFP4 M=1 GEMV {bn}x{bk} cold-L2] {:.2} us/call | effective BW = {:.1} GB/s",
        (dt * 1e6) / (iters as f64),
        ((qw_b + sc_b + bk * 2 + bn * 2) as f64 * iters as f64) / dt / 1e9,
    );
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn nvfp4_g16_dense_linear_parity_and_bandwidth_live() {
    let mut g = GpuTestCtx::new();
    assert!(g.catalog.has_unit(KernelUnit::Nvfp4));
    const N: usize = 512;
    const K: usize = 512;
    const MAX_M: usize = 32;
    let gs = 0.000_104_631_7_f32 * 4.0;
    let (qw, sc) = make_nvfp4_matrix(N, K, 17);
    let (x_f16, res_f16) = (f16_vec(MAX_M * K, 13, 0.8), f16_vec(MAX_M * N, 777, 0.25));
    let x_bits = f16_bits(&x_f16);
    let d_qw = g.upload(&qw);
    let d_sc = g.upload(&sc);
    let d_x = g.upload(&x_f16);
    let d_res = g.upload(&res_f16);
    let d_y = g.alloc(MAX_M * N * 2);

    for &(m, use_res) in &[
        (1usize, false),
        (1, true),
        (4, false),
        (4, true),
        (32, true),
    ] {
        let mut ref_y = ref_gemm_nvfp4_g16(&x_bits[..m * K], &qw, &sc, gs, m, N, K).unwrap();
        if use_res {
            for (dst, &r) in ref_y.iter_mut().zip(&res_f16[..m * N]) {
                *dst += r.to_f32();
            }
        }
        Nvfp4Kernels::new(&g.catalog)
            .nvfp4_linear(
                g.rt.compute().unwrap(),
                d_x.addr,
                d_qw.addr,
                d_sc.addr,
                gs,
                d_y.addr,
                m as i32,
                N as i32,
                K as i32,
                use_res.then_some(d_res.addr),
                None,
                &[],
            )
            .unwrap();
        g.sync_assert_f16(
            &format!("NVFP4 dense M={m:2} res={use_res}"),
            d_y,
            &ref_y,
            2e-2,
            0.99999,
        );
    }
    bench_nvfp4_cold_l2(&mut g, 4096, 4096, 4, 8, 40);
    bench_nvfp4_cold_l2(&mut g, 12288, 4096, 2, 4, 30);
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn nvfp4_g16_moe_gate_up_and_down_parity_live() {
    let mut g = GpuTestCtx::new();
    const NUM_EXPERTS: usize = 6;
    const TOP_K: usize = 2;
    const HIDDEN: usize = 256;
    const INTER: usize = 128;
    const MAX_M: usize = 16;

    let bank = Nvfp4MoeBank::build(NUM_EXPERTS, INTER, HIDDEN);
    let (x_f16, res_f16) = (
        f16_vec(MAX_M * HIDDEN, 41, 0.7),
        f16_vec(MAX_M * HIDDEN, 911, 0.2),
    );
    let (active_ids, active_wts) = ([4i32, 1], [0.63f32, 0.37]);

    let (d_gu_qw, d_gu_sc, d_gu_gs) = (
        g.upload(&bank.gu_qw),
        g.upload(&bank.gu_sc),
        g.upload(&bank.gu_gs),
    );
    let (d_dn_qw, d_dn_sc, d_dn_gs) = (
        g.upload(&bank.dn_qw),
        g.upload(&bank.dn_sc),
        g.upload(&bank.dn_gs),
    );
    let (d_x, d_res) = (g.upload(&x_f16), g.upload(&res_f16));
    let (d_act_ids, d_act_wts) = (g.upload(&active_ids), g.upload(&active_wts));
    let (d_mid, d_pair_out, d_y) = (
        g.alloc(MAX_M * TOP_K * INTER * 2),
        g.alloc(MAX_M * TOP_K * HIDDEN * 2),
        g.alloc(MAX_M * HIDDEN * 2),
    );

    // 1. M = 1 Active-Expert Decode (standard & softcapped SwiGLU + DownAccum)
    for &(gate_cap, up_cap) in &[(0.0f32, 0.0f32), (4.0, 25.0)] {
        {
            let (nv, c) = (Nvfp4Kernels::new(&g.catalog), g.rt.compute().unwrap());
            nv.moe_nvfp4_gate_up_swiglu(
                c,
                &MoeM1GateUpParams {
                    x: d_x.addr,
                    experts_qw: d_gu_qw.addr,
                    experts_sc: d_gu_sc.addr,
                    experts_global_scales: d_gu_gs.addr,
                    active_expert_ids: d_act_ids.addr,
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
            nv.moe_nvfp4_down_accum(
                c,
                &MoeM1DownAccumParams {
                    x_mid: d_mid.addr,
                    experts_qw: d_dn_qw.addr,
                    experts_sc: d_dn_sc.addr,
                    experts_global_scales: d_dn_gs.addr,
                    active_expert_ids: d_act_ids.addr,
                    active_expert_weights: d_act_wts.addr,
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
        }
        g.sync();
        let (got_mid, got_y) = (
            g.download_f16(d_mid, TOP_K * INTER),
            g.download_f16(d_y, HIDDEN),
        );
        let mut ref_mid = vec![0.0f32; TOP_K * INTER];
        let mut ref_y: Vec<f32> = res_f16[..HIDDEN].iter().map(|v| v.to_f32()).collect();
        for (a, &slot_i) in active_ids.iter().enumerate() {
            let (mid_e, dn_e) = bank.ref_expert_mid_and_down(
                slot_i as usize,
                &x_f16[..HIDDEN],
                INTER,
                HIDDEN,
                gate_cap,
                up_cap,
            );
            ref_mid[a * INTER..(a + 1) * INTER].copy_from_slice(&mid_e);
            for r in 0..HIDDEN {
                ref_y[r] += dn_e[r] * active_wts[a];
            }
        }
        assert!(
            cosine_sim_f32(&got_mid, &ref_mid) >= 0.99999
                && cosine_sim_f32(&got_y, &ref_y) >= 0.99999
        );
    }

    // 1b. Fused MoE NVFP4_G16 down + 4-tap static sconv + residual across pos = 0..5.
    {
        const INV_SQRT_5: f32 = 0.447_213_6_f32;
        let w_static: Vec<f32> = (0..4 * HIDDEN)
            .map(|i| (((i * 37 + 13) % 101) as f32 - 50.0) * 0.01)
            .collect();
        let d_w_static = g.upload(&w_static);
        let d_ring = g.alloc_zeroed(16 * HIDDEN * 2);
        let d_out = g.alloc(HIDDEN * 2);
        let got_mid = g.download_f16(d_mid, TOP_K * INTER);
        let mut raw_down = vec![0.0f32; HIDDEN];
        for (a, &slot_i) in active_ids.iter().enumerate() {
            let d_w = &bank.cpu_d[slot_i as usize];
            for (r, dst) in raw_down.iter_mut().enumerate() {
                *dst += (0..INTER)
                    .map(|c| f64::from(got_mid[a * INTER + c]) * f64::from(d_w[r * INTER + c]))
                    .sum::<f64>() as f32
                    * active_wts[a];
            }
        }
        let raw_down_f16: Vec<f32> = raw_down
            .iter()
            .map(|&v| f16::from_f32(v).to_f32())
            .collect();
        let mut cpu_ring = vec![0.0f32; 16 * HIDDEN];
        for pos in 0..5i32 {
            Nvfp4Kernels::new(&g.catalog)
                .moe_nvfp4_down_sconv_res(
                    g.rt.compute().unwrap(),
                    &MoeDownSconvResParams {
                        x_mid: d_mid.addr,
                        experts_qw: d_dn_qw.addr,
                        experts_sc: d_dn_sc.addr,
                        experts_global_scales: d_dn_gs.addr,
                        active_expert_ids: d_act_ids.addr,
                        active_expert_weights: d_act_wts.addr,
                        w_static: d_w_static.addr,
                        ring: d_ring.addr,
                        res_in: d_res.addr,
                        out: d_out.addr,
                        num_active: TOP_K as i32,
                        hidden: HIDDEN as i32,
                        inter: INTER as i32,
                        pos_imm: pos,
                        ..Default::default()
                    },
                    0,
                    None,
                    &[],
                )
                .unwrap();
            g.sync();
            let got = g.download_f16(d_out, HIDDEN);
            let ref_out: Vec<f32> = (0..HIDDEN)
                .map(|c| {
                    let cur = raw_down_f16[c];
                    let tap = |d: i32| {
                        if pos >= d {
                            cpu_ring[((pos - d) & 15) as usize * HIDDEN + c]
                        } else {
                            0.0
                        }
                    };
                    let (h1, h2, h3) = (tap(1), tap(2), tap(3));
                    cpu_ring[(pos & 15) as usize * HIDDEN + c] = cur;
                    (w_static[c] * cur
                        + w_static[HIDDEN + c] * h1
                        + w_static[2 * HIDDEN + c] * h2
                        + w_static[3 * HIDDEN + c] * h3
                        + cur)
                        * INV_SQRT_5
                        + res_f16[c].to_f32()
                })
                .collect();
            assert!(
                cosine_sim_f32(&got, &ref_out) >= 0.99999,
                "down_sconv_res pos={pos}"
            );
        }
    }

    // 2. Grouped Multi-Token Verify (M = 4, stride = 8) AND Prefill (M = 16, stride = 16)
    for &(m, stride) in &[(4usize, 8usize), (16, 16)] {
        let meta = GroupedMoeMeta::from_routes(
            NUM_EXPERTS,
            m,
            TOP_K,
            stride,
            (0..m).flat_map(|t| {
                [
                    (t, 0, (t * 2) % NUM_EXPERTS, 0.58f32),
                    (t, 1, (t * 2 + 3) % NUM_EXPERTS, 0.42),
                ]
            }),
        );
        let groups = meta.upload_bufs(&mut g);
        let (d_tok_cnt, d_tok_pids) = (
            g.upload(&meta.tok_hot_cnt),
            g.upload(&meta.tok_hot_pair_ids),
        );
        let (gate_cap, up_cap) = if m == 4 {
            (4.0f32, 25.0f32)
        } else {
            (0.0, 0.0)
        };
        {
            let (nv, c) = (Nvfp4Kernels::new(&g.catalog), g.rt.compute().unwrap());
            nv.moe_nvfp4_gate_up_swiglu_grouped(
                c,
                &MoeGroupedGateUpParams {
                    x: d_x.addr,
                    experts_qw: d_gu_qw.addr,
                    experts_sc: d_gu_sc.addr,
                    experts_global_scales: d_gu_gs.addr,
                    group_slots: groups.slots,
                    group_tok_cnt: groups.tok_cnt,
                    group_tok_ids: groups.tok_ids,
                    group_pair_ids: groups.pair_ids,
                    out_mid: d_mid.addr,
                    num_groups: meta.slots.len() as i32,
                    group_stride: stride as i32,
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
            nv.moe_nvfp4_down_grouped_accum(
                c,
                &MoeGroupedDownStage1Params {
                    x_mid: d_mid.addr,
                    experts_qw: d_dn_qw.addr,
                    experts_sc: d_dn_sc.addr,
                    experts_global_scales: d_dn_gs.addr,
                    group_slots: groups.slots,
                    group_tok_cnt: groups.tok_cnt,
                    group_pair_ids: groups.pair_ids,
                    group_tok_wts: groups.tok_wts,
                    pair_out_half: d_pair_out.addr,
                    num_groups: meta.slots.len() as i32,
                    group_stride: stride as i32,
                    hidden: HIDDEN as i32,
                    inter: INTER as i32,
                    ..Default::default()
                },
                &MoeDownReduceArgs {
                    pair_out_half: d_pair_out.addr,
                    tok_hot_cnt: d_tok_cnt.addr,
                    tok_hot_pair_ids: d_tok_pids.addr,
                    y: d_y.addr,
                    m: m as i32,
                    top_k: TOP_K as i32,
                    hidden: HIDDEN as i32,
                    residual_add: Some(d_res.addr),
                },
                None,
                &[],
            )
            .unwrap();
        }
        let mut ref_y: Vec<f32> = res_f16[..m * HIDDEN].iter().map(|v| v.to_f32()).collect();
        for tok in 0..m {
            for (e, w) in [
                ((tok * 2) % NUM_EXPERTS, 0.58f32),
                ((tok * 2 + 3) % NUM_EXPERTS, 0.42),
            ] {
                let (_, dn_e) = bank.ref_expert_mid_and_down(
                    e,
                    &x_f16[tok * HIDDEN..(tok + 1) * HIDDEN],
                    INTER,
                    HIDDEN,
                    gate_cap,
                    up_cap,
                );
                for r in 0..HIDDEN {
                    ref_y[tok * HIDDEN + r] += f16::from_f32(dn_e[r] * w).to_f32();
                }
            }
        }
        g.sync_assert_f16(
            &format!("NVFP4 MoE grouped M={m}"),
            d_y,
            &ref_y,
            2e-2,
            0.99999,
        );
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_inkling_swa_attn_q8_vs_fp16_parity() {
    let mut g = GpuTestCtx::new();
    const NH: usize = 32;
    const NKV: usize = 4;
    const HD: usize = 128;
    const D_REL: usize = 16;
    const SWA_WIN: usize = 64;
    const KV_LEN: usize = 48;
    const M_VER: usize = 4;

    let kv_elems = SWA_WIN * NKV * HD;
    let (k_fp16, v_fp16) = (f16_vec(kv_elems, 503, 1.3), f16_vec(kv_elems, 607, 1.1));
    let quant_heads = |src: &[f16]| -> (Vec<u8>, Vec<f32>) {
        let (mut q8, mut sc) = (
            Vec::with_capacity(kv_elems),
            Vec::with_capacity(SWA_WIN * NKV),
        );
        for chunk in src.as_chunks::<HD>().0 {
            let row: Vec<f32> = chunk.iter().map(|x| x.to_f32()).collect();
            let (q, s) = quant_i8_row(&row, false);
            q8.extend(q.into_iter().map(|v| v as u8));
            sc.push(s);
        }
        (q8, sc)
    };
    let ((k_q8, k_sc), (v_q8, v_sc)) = (quant_heads(&k_fp16), quant_heads(&v_fp16));

    let d_q = g.upload(&f16_vec(M_VER * NH * HD, 7, 0.8));
    let d_r = g.upload(&f16_vec(M_VER * NH * D_REL, 101, 0.5));
    let d_gate = g.upload(&f16_vec(M_VER * NH * HD, 203, 0.9));
    let d_rel = g.upload(&f16_vec(D_REL * SWA_WIN, 307, 0.25));
    let d_sinks = g.upload(&f16_vec(M_VER * NH, 409, 0.6));
    let (d_k16, d_v16) = (g.upload(&k_fp16), g.upload(&v_fp16));
    let (d_kq8, d_ksc, d_vq8, d_vsc) = (
        g.upload(&k_q8),
        g.upload(&k_sc),
        g.upload(&v_q8),
        g.upload(&v_sc),
    );
    let (d_out16, d_out8) = g.alloc_pair(M_VER * NH * HD * 2);

    for is_global in [false, true] {
        let inv_log_floor = 1.0f32 / 512.0f32.ln();
        let dec16 = SwaAttnDecodeParams {
            q_in: d_q.addr,
            r_in: d_r.addr,
            gate_in: d_gate.addr,
            k_cache: d_k16.addr,
            v_cache: d_v16.addr,
            rel_logits_proj: d_rel.addr,
            sinks: d_sinks.addr,
            out: d_out16.addr,
            pos_imm: (KV_LEN - 1) as i32,
            swa_window: if is_global { 0 } else { SWA_WIN as i32 },
            d_rel: D_REL as i32,
            max_kv_slots: SWA_WIN as i32,
            rel_ext: SWA_WIN as i32,
            is_global: u32::from(is_global),
            inv_log_floor,
            rel_clip: 16.0,
            ..Default::default()
        };
        let dec8 = SwaAttnDecodeParams {
            k_cache: d_kq8.addr,
            v_cache: d_vq8.addr,
            k_scales: d_ksc.addr,
            v_scales: d_vsc.addr,
            out: d_out8.addr,
            ..dec16
        };
        {
            let (lk, c) = (LoopKernels::new(&g.catalog), g.rt.compute().unwrap());
            lk.swa_attn_decode(c, &dec16, (NH as i32, NKV as i32), 0, None, &[])
                .unwrap();
            lk.swa_attn_decode(c, &dec8, (NH as i32, NKV as i32), 0, None, &[])
                .unwrap();
        }
        g.sync();
        let (out16, out8) = g.dl_f16_pair(d_out16, d_out8, NH * HD);
        assert!(
            cosine_sim_f32(&out8, &out16) >= 0.999,
            "SWA decode Q8 global={is_global}"
        );

        {
            let (lk, c, qh, rh) = (
                LoopKernels::new(&g.catalog),
                g.rt.compute().unwrap(),
                (NH * HD) as i32,
                (NH * D_REL) as i32,
            );
            let ver16 = SwaAttnVerifyParams {
                q_in: d_q.addr,
                r_in: d_r.addr,
                gate_in: d_gate.addr,
                k_cache: d_k16.addr,
                v_cache: d_v16.addr,
                rel_logits_proj: d_rel.addr,
                sinks: d_sinks.addr,
                out: d_out16.addr,
                num_heads: NH as i32,
                pos_start: (KV_LEN - M_VER) as i32,
                swa_window: if is_global { 0 } else { SWA_WIN as i32 },
                q_stride: qh,
                r_stride: rh,
                gate_stride: qh,
                sinks_stride: NH as i32,
                d_rel: D_REL as i32,
                max_kv_slots: SWA_WIN as i32,
                rel_ext: SWA_WIN as i32,
                is_global: u32::from(is_global),
                inv_log_floor,
                rel_clip: 16.0,
                ..Default::default()
            };
            let ver8 = SwaAttnVerifyParams {
                k_cache: d_kq8.addr,
                v_cache: d_vq8.addr,
                k_scales: d_ksc.addr,
                v_scales: d_vsc.addr,
                out: d_out8.addr,
                ..ver16
            };
            lk.swa_attn_verify(c, &ver16, (M_VER as i32, NKV as i32), 0, None, &[])
                .unwrap();
            lk.swa_attn_verify(c, &ver8, (M_VER as i32, NKV as i32), 0, None, &[])
                .unwrap();
        }
        g.sync();
        let (v16, v8) = g.dl_f16_pair(d_out16, d_out8, M_VER * NH * HD);
        assert!(
            cosine_sim_f32(&v8, &v16) >= 0.999,
            "SWA verify Q8 global={is_global}"
        );
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_a770_gqa64_sink_xmx_prefill_parity() {
    let mut g = GpuTestCtx::new();
    const NH: usize = 8;
    const NKV: usize = 2;
    const HD: usize = 64;

    for (label, m, pos_start, swa_win, ring_cap) in [
        ("full causal", 75usize, 13usize, 0usize, 0usize),
        ("SWA ring", 90, 200, 128, 256),
    ] {
        let num_pages = if ring_cap > 0 {
            ring_cap / 64
        } else {
            (pos_start + m).div_ceil(64)
        };
        let q_rot = f16_vec(m * NH * HD, 5, 0.8);
        let k_pages: Vec<i8> = (0..num_pages * NKV * 64 * HD)
            .map(|i| (((i.wrapping_mul(37).wrapping_add(11)) % 201) as i32 - 100) as i8)
            .collect();
        let v_pages: Vec<i8> = (0..num_pages * NKV * 64 * HD)
            .map(|i| (((i.wrapping_mul(53).wrapping_add(7)) % 201) as i32 - 100) as i8)
            .collect();
        let k_scales: Vec<f16> = (0..num_pages * NKV * 64)
            .map(|i| f16::from_f32(0.01 + (i % 13) as f32 * 0.002))
            .collect();
        let v_scales: Vec<f16> = (0..num_pages * NKV * 64)
            .map(|i| f16::from_f32(0.01 + (i % 11) as f32 * 0.002))
            .collect();
        let sinks: Vec<f32> = (0..NH).map(|h| -0.5 + h as f32 * 0.25).collect();

        let (d_q, d_kp, d_ks) = (g.upload(&q_rot), g.upload(&k_pages), g.upload(&k_scales));
        let (d_vp, d_vs, d_pt, d_sinks) = (
            g.upload(&v_pages),
            g.upload(&v_scales),
            g.upload(&(0..num_pages as i32).collect::<Vec<_>>()),
            g.upload(&sinks),
        );
        let d_out = g.alloc(q_rot.len() * 2);
        Gqa64SinkKernels::new(&g.catalog)
            .gqa64_sink_prefill(
                g.rt.compute().unwrap(),
                &Gqa64SinkParams {
                    q_rot: d_q.addr,
                    k_pages: d_kp.addr,
                    k_scales: d_ks.addr,
                    v_pages: d_vp.addr,
                    v_scales: d_vs.addr,
                    page_table: d_pt.addr,
                    sinks: d_sinks.addr,
                    out: d_out.addr,
                    m: m as i32,
                    pos_start: pos_start as i32,
                    n_heads: NH as i32,
                    n_kv: NKV as i32,
                    swa_window: swa_win as i32,
                    swa_ring_cap: ring_cap as i32,
                    ..Default::default()
                },
                None,
                &[],
            )
            .unwrap();
        let mut exp = vec![0.0f32; q_rot.len()];
        for qi in 0..m {
            let kv_end = pos_start + qi + 1;
            let kv_begin = if swa_win > 0 && kv_end > swa_win {
                kv_end - swa_win
            } else {
                0
            };
            for (h, &sink_h) in sinks.iter().enumerate() {
                let (kvh, q_base) = (h / (NH / NKV), (qi * NH + h) * HD);
                let mut scores = Vec::with_capacity(kv_end - kv_begin);
                let mut offs = Vec::with_capacity(kv_end - kv_begin);
                for t in kv_begin..kv_end {
                    let eff_t = if ring_cap > 0 { t % ring_cap } else { t };
                    let so = ((eff_t / 64) * NKV + kvh) * 64 + (eff_t % 64);
                    let dot: f32 = (0..HD)
                        .map(|d| q_rot[q_base + d].to_f32() * f32::from(k_pages[so * HD + d]))
                        .sum();
                    scores.push(dot * k_scales[so].to_f32() * 0.125);
                    offs.push(so);
                }
                let out_h = softmax_attn_f16(&scores, Some(sink_h), HD, |i, p, acc| {
                    let (so, vs) = (offs[i], v_scales[offs[i]].to_f32() * p);
                    for (d, a) in acc.iter_mut().enumerate() {
                        *a += f32::from(v_pages[so * HD + d]) * vs;
                    }
                });
                exp[q_base..q_base + HD].copy_from_slice(&out_h);
            }
        }
        g.sync_assert_f16(&format!("GQA64 {label}"), d_out, &exp, 5e-3, 0.9999);
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_a770_mla_unabsorbed_prefill_slab_parity() {
    let mut g = GpuTestCtx::new();
    const ROPE: usize = 64;
    const NH: usize = 4;
    const M: usize = 70;

    for (label, d_nope, d_v, pos_start, slab_kv) in [
        ("GLM single-slab", 192usize, 256usize, 0usize, 70usize),
        ("GLM multi-slab", 192, 256, 40, 48),
        ("DS-V3 multi-slab", 128, 128, 40, 48),
    ] {
        let (d_qk, d_kvb, kv_total) = (d_nope + ROPE, d_nope + d_v, pos_start + M);
        let scale = (d_qk as f32).powf(-0.5);
        let (q_b, kv_b_all, k_pe) = (
            f16_vec(M * NH * d_qk, 13, 0.5),
            f16_vec(kv_total * NH * d_kvb, 29, 0.5),
            f16_vec(kv_total * ROPE, 47, 0.5),
        );
        let (d_qb, d_kpe, a_kvb) = (
            g.upload(&q_b),
            g.upload(&k_pe),
            g.alloc(slab_kv * NH * d_kvb * 2),
        );
        let (d_so, d_oh) = (g.alloc(M * NH * d_v * 4), g.alloc(M * NH * d_v * 2));
        let (d_sm, d_sl) = g.alloc_pair(M * NH * 4);

        let mut kv_start = 0usize;
        while kv_start < kv_total {
            let slab_len = (kv_total - kv_start).min(slab_kv);
            g.write(
                a_kvb,
                &kv_b_all[kv_start * NH * d_kvb..(kv_start + slab_len) * NH * d_kvb],
            );
            MlaKernels::new(&g.catalog)
                .unabsorbed_flash_prefill_slab(
                    g.rt.compute().unwrap(),
                    &MlaFlashPrefillParams {
                        q_b: d_qb.addr,
                        kv_b: a_kvb.addr,
                        k_pe_f16: d_kpe.addr,
                        state_o: d_so.addr,
                        state_m: d_sm.addr,
                        state_l: d_sl.addr,
                        out: d_oh.addr,
                        m: M as i32,
                        pos_start: pos_start as i32,
                        n_heads: NH as i32,
                        d_nope: d_nope as i32,
                        kv_slab_start: kv_start as i32,
                        slab_len: slab_len as i32,
                        is_last_slab: i32::from(kv_start + slab_len >= kv_total),
                        softmax_scale: scale,
                        ..Default::default()
                    },
                    d_v as i32,
                    None,
                    &[],
                )
                .unwrap();
            g.sync();
            kv_start += slab_len;
        }

        let mut exp = vec![0.0f32; M * NH * d_v];
        for qi in 0..M {
            for h in 0..NH {
                let q_off = (qi * NH + h) * d_qk;
                let scores: Vec<f32> = (0..=pos_start + qi)
                    .map(|t| {
                        let kv_off = (t * NH + h) * d_kvb;
                        ((0..d_nope)
                            .map(|d| q_b[q_off + d].to_f32() * kv_b_all[kv_off + d].to_f32())
                            .sum::<f32>()
                            + (0..ROPE)
                                .map(|d| {
                                    q_b[q_off + d_nope + d].to_f32() * k_pe[t * ROPE + d].to_f32()
                                })
                                .sum::<f32>())
                            * scale
                    })
                    .collect();
                let out_h = softmax_attn_f16(&scores, None, d_v, |t, p, acc| {
                    let v_off = (t * NH + h) * d_kvb + d_nope;
                    for (d, a) in acc.iter_mut().enumerate() {
                        *a += p * kv_b_all[v_off + d].to_f32();
                    }
                });
                let o_base = (qi * NH + h) * d_v;
                exp[o_base..o_base + d_v].copy_from_slice(&out_h);
            }
        }
        g.sync_assert_f16(&format!("MLA unabsorbed {label}"), d_oh, &exp, 5e-3, 0.9999);
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_a770_mla_absorbed_decode_split64_parity() {
    let mut g = GpuTestCtx::new();
    const LORA: usize = 512;
    const ROPE: usize = 64;
    const GRPS: usize = 16;

    for (label, nh, d_nope, kv_len, num_splits) in [
        ("SINGLE_SPLIT H=20", 20usize, 192usize, 5usize, 1i32),
        ("S16 H=20", 20, 192, 137, 16),
        ("S64 H=20", 20, 192, 1024, 64),
        ("S32 H=128", 128, 128, 259, 32),
    ] {
        let (d_qk, scale) = (d_nope + ROPE, 1.0f32 / ((d_nope + ROPE) as f32).sqrt());
        let (q_abs, q_b, k_pe) = (
            f16_vec(nh * LORA, 5, 0.25),
            f16_vec(nh * d_qk, 19, 0.25),
            f16_vec(kv_len * ROPE, 41, 0.3),
        );
        let c_kv_i8: Vec<u8> = (0..kv_len * LORA)
            .map(|i| (((i * 37 + 13) % 251) as i32 - 125) as i8 as u8)
            .collect();
        let c_kv_sc: Vec<f16> = (0..kv_len * GRPS)
            .map(|i| f16::from_f32(0.002 + ((i * 11 + 3) % 17) as f32 * 0.0005))
            .collect();

        let (d_qa, d_qb, d_ci, d_cs, d_kp) = (
            g.upload(&q_abs),
            g.upload(&q_b),
            g.upload(&c_kv_i8),
            g.upload(&c_kv_sc),
            g.upload(&k_pe),
        );
        let (d_out, d_po) = (
            g.alloc(nh * LORA * 2),
            g.alloc(nh * (num_splits as usize) * LORA * 4),
        );
        let (d_pm, d_pl) = g.alloc_pair(nh * (num_splits as usize) * 4);

        MlaKernels::new(&g.catalog)
            .absorbed_decode(
                g.rt.compute().unwrap(),
                &MlaAbsorbedDecodeParams {
                    q_abs: d_qa.addr,
                    q_b: d_qb.addr,
                    c_kv_i8: d_ci.addr,
                    c_kv_sc: d_cs.addr,
                    k_pe_f16: d_kp.addr,
                    o_latent: d_out.addr,
                    part_o: d_po.addr,
                    part_m: d_pm.addr,
                    part_l: d_pl.addr,
                    n_heads: nh as i32,
                    pos_start: (kv_len - 1) as i32,
                    num_splits,
                    d_nope: d_nope as i32,
                    softmax_scale: scale,
                    ..Default::default()
                },
                1,
                None,
                &[],
            )
            .unwrap();
        let mut exp = vec![0.0f32; nh * LORA];
        for h in 0..nh {
            let scores: Vec<f32> = (0..kv_len)
                .map(|t| {
                    let rope: f32 = (0..ROPE)
                        .map(|d| q_b[h * d_qk + d_nope + d].to_f32() * k_pe[t * ROPE + d].to_f32())
                        .sum();
                    let latent: f32 = (0..LORA)
                        .map(|d| {
                            q_abs[h * LORA + d].to_f32()
                                * f32::from(c_kv_i8[t * LORA + d] as i8)
                                * c_kv_sc[t * GRPS + d / 32].to_f32()
                        })
                        .sum();
                    (rope + latent) * scale
                })
                .collect();
            let out_h = softmax_attn_f16(&scores, None, LORA, |t, p, acc| {
                for (d, a) in acc.iter_mut().enumerate() {
                    *a += p
                        * f32::from(c_kv_i8[t * LORA + d] as i8)
                        * c_kv_sc[t * GRPS + d / 32].to_f32();
                }
            });
            exp[h * LORA..(h + 1) * LORA].copy_from_slice(&out_h);
        }
        g.sync_assert_f16(
            &format!("MLA absorbed_decode {label}"),
            d_out,
            &exp,
            3e-3,
            0.9999,
        );
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_a770_mla_router_m1_parity() {
    let mut g = GpuTestCtx::new();
    for (label, hidden, num_experts, top_k, n_group, topk_group) in [
        ("GLM64", 2048usize, 64usize, 4usize, 1usize, 1usize),
        ("DSV3_256", 2048, 256, 8, 8, 4),
    ] {
        let (d_x, d_w, d_b) = (
            g.upload(&f16_vec(hidden, 7, 0.9)),
            g.upload(&f16_vec(num_experts * hidden, 29, 0.15)),
            g.upload(&f32_vec(num_experts, 53, 0.25, 0.0)),
        );
        let d_logits = g.alloc(num_experts * 4);
        let (d_ids_ref, d_ids_m1) = g.alloc_pair(top_k * 4);
        let (d_wts_ref, d_wts_m1) = g.alloc_pair(top_k * 4);

        let (mla, c) = (MlaKernels::new(&g.catalog), g.rt.compute().unwrap());
        let base_args = MlaRouterNoAuxTcParams {
            x: d_x.addr,
            gate_w: d_w.addr,
            e_bias: d_b.addr,
            out_ids: d_ids_ref.addr,
            out_wts: d_wts_ref.addr,
            m: 1,
            hidden: hidden as i32,
            num_experts: num_experts as i32,
            top_k: top_k as i32,
            n_group: n_group as i32,
            topk_group: topk_group as i32,
            norm_topk_prob: 1,
            routed_scaling_factor: 1.8,
            ..Default::default()
        };
        mla.router_noaux_tc(c, &base_args, None, &[]).unwrap();
        mla.router_noaux_tc_m1(
            c,
            &MlaRouterNoAuxTcParams {
                out_ids: d_ids_m1.addr,
                out_wts: d_wts_m1.addr,
                ..base_args
            },
            d_logits.addr,
            None,
            &[],
        )
        .unwrap();
        g.sync();

        let (ids_ref, ids_m1): (Vec<i32>, Vec<i32>) =
            (g.download(d_ids_ref, top_k), g.download(d_ids_m1, top_k));
        let (wts_ref, wts_m1): (Vec<f32>, Vec<f32>) =
            (g.download(d_wts_ref, top_k), g.download(d_wts_m1, top_k));
        assert!(
            ids_ref == ids_m1 && cosine_sim_f32(&wts_ref, &wts_m1) >= 0.999999,
            "{label} router M1 mismatch"
        );
    }
    g.finish();
}

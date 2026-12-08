use half::f16;
use xedeek_core::quant::nvfp4::{
    dequantize_unpack_nvfp4_g16, interleave_nvfp4_gate_up, ref_gemm_nvfp4_g16, Nvfp4G16Spec,
};
use xedeek_l0::{
    Gqa64SinkKernels, KernelUnit, LoopKernels, MlaAbsorbedDecodeArgs, MlaKernels, MlaRouterArgs,
    MlaUnabsorbedPrefillSlabArgs, Nvfp4Kernels, SwaAttnParams,
};

use crate::harness::{
    assert_parity, cosine_sim_f32, cpu_softcap, det_f16, det_f32, make_nvfp4_matrix,
    max_abs_err_f32, GpuTestCtx,
};

fn bench_nvfp4_cold_l2(
    g: &mut GpuTestCtx,
    bn: usize,
    bk: usize,
    slots: usize,
    warmups: usize,
    iters: usize,
) {
    let qw_bytes = Nvfp4G16Spec::qweight_u32_count(bn, bk) * 4;
    let sc_bytes = Nvfp4G16Spec::scale_u8_count(bn, bk);
    let q_addrs: Vec<u64> = (0..slots).map(|_| g.alloc(qw_bytes).addr).collect();
    let s_addrs: Vec<u64> = (0..slots).map(|_| g.alloc(sc_bytes).addr).collect();
    let (x, y) = (g.alloc(bk * 2), g.alloc(bn * 2));

    let nv = Nvfp4Kernels::new(&g.catalog);
    let compute = g.rt.compute().expect("compute");
    for i in 0..warmups {
        nv.nvfp4_linear(
            compute,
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
        .expect("warmup");
    }
    compute.synchronize().expect("warmup sync");

    let t0 = std::time::Instant::now();
    for i in 0..iters {
        nv.nvfp4_linear(
            compute,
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
        .expect("bench");
    }
    compute.synchronize().expect("bench sync");
    let elapsed_s = t0.elapsed().as_secs_f64();
    let eff_bytes = (qw_bytes + sc_bytes + bk * 2 + bn * 2) as f64 * (iters as f64);
    eprintln!(
        "[NVFP4 M=1 GEMV {bn}x{bk} cold-L2] {:.2} us/call | effective BW = {:.1} GB/s",
        (elapsed_s * 1e6) / (iters as f64),
        eff_bytes / elapsed_s / 1e9,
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
    let global_scale = 0.000_104_631_7_f32 * 4.0;
    let (qw, sc) = make_nvfp4_matrix(N, K, 17);
    let x_f16: Vec<f16> = (0..(MAX_M * K)).map(|i| det_f16(i + 13, 0.8)).collect();
    let x_bits: Vec<u16> = x_f16.iter().map(|v| v.to_bits()).collect();
    let res_f16: Vec<f16> = (0..(MAX_M * N)).map(|i| det_f16(i + 777, 0.25)).collect();

    let (d_qw, d_sc) = (g.upload(&qw), g.upload(&sc));
    let (d_x, d_res, d_y) = (g.upload(&x_f16), g.upload(&res_f16), g.alloc(MAX_M * N * 2));

    for &(m, use_res) in &[
        (1usize, false),
        (1, true),
        (4, false),
        (4, true),
        (32, true),
    ] {
        let mut ref_y =
            ref_gemm_nvfp4_g16(&x_bits[..m * K], &qw, &sc, global_scale, m, N, K).unwrap();
        if use_res {
            for (dst, &r) in ref_y.iter_mut().zip(res_f16[..m * N].iter()) {
                *dst += r.to_f32();
            }
        }
        Nvfp4Kernels::new(&g.catalog)
            .nvfp4_linear(
                g.rt.compute().unwrap(),
                d_x.addr,
                d_qw.addr,
                d_sc.addr,
                global_scale,
                d_y.addr,
                m as i32,
                N as i32,
                K as i32,
                use_res.then_some(d_res.addr),
                None,
                &[],
            )
            .unwrap();
        g.sync();
        let got = g.download_f16_as_f32(d_y, m * N);
        assert_parity(
            &format!("NVFP4 dense M={m:2} res={use_res}"),
            &got,
            &ref_y,
            2e-2,
            0.99999,
        );
    }

    bench_nvfp4_cold_l2(&mut g, 4096, 4096, 4, 8, 40);
    bench_nvfp4_cold_l2(&mut g, 12288, 4096, 2, 4, 30);
    g.finish();
}

fn ref_nvfp4_expert_mid_and_down(
    x_row: &[f16],
    g_w: &[f32],
    u_w: &[f32],
    d_w: &[f32],
    inter: usize,
    hidden: usize,
    gate_cap: f32,
    up_cap: f32,
) -> (Vec<f32>, Vec<f32>) {
    let mut mid_raw = vec![0.0f32; inter];
    let mut mid_f16 = vec![0.0f32; inter];
    for r in 0..inter {
        let (mut gv, mut uv) = (0.0f64, 0.0f64);
        for c in 0..hidden {
            let xv = f64::from(x_row[c].to_f32());
            gv += xv * f64::from(g_w[r * hidden + c]);
            uv += xv * f64::from(u_w[r * hidden + c]);
        }
        let g_raw = gv as f32;
        let val = (cpu_softcap(g_raw, gate_cap) / (1.0 + (-g_raw.clamp(-60.0, 60.0)).exp()))
            * cpu_softcap(uv as f32, up_cap);
        mid_raw[r] = val;
        mid_f16[r] = f16::from_f32(val).to_f32();
    }
    let mut down = vec![0.0f32; hidden];
    for r in 0..hidden {
        let mut acc = 0.0f64;
        for c in 0..inter {
            acc += f64::from(mid_f16[c]) * f64::from(d_w[r * inter + c]);
        }
        down[r] = acc as f32;
    }
    (mid_raw, down)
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

    let gu_global_scales: Vec<f32> = (0..NUM_EXPERTS)
        .flat_map(|e| [0.000_25 * (e as f32 + 1.0), 0.000_31 * (e as f32 + 1.5)])
        .collect();
    let dn_global_scales: Vec<f32> = (0..NUM_EXPERTS)
        .map(|e| 0.000_29 * (e as f32 + 1.2))
        .collect();

    let (mut all_gu_qw, mut all_gu_sc, mut all_dn_qw, mut all_dn_sc) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut cpu_g_f32, mut cpu_u_f32, mut cpu_d_f32) = (Vec::new(), Vec::new(), Vec::new());
    for e in 0..NUM_EXPERTS {
        let (g_qw, g_sc) = make_nvfp4_matrix(INTER, HIDDEN, 100 + e * 7);
        let (u_qw, u_sc) = make_nvfp4_matrix(INTER, HIDDEN, 200 + e * 11);
        let (gu_qw, gu_sc) =
            interleave_nvfp4_gate_up(&g_qw, &g_sc, &u_qw, &u_sc, INTER, HIDDEN).unwrap();
        let (d_qw, d_sc) = make_nvfp4_matrix(HIDDEN, INTER, 300 + e * 13);
        cpu_g_f32.push(
            dequantize_unpack_nvfp4_g16(&g_qw, &g_sc, gu_global_scales[e * 2], INTER, HIDDEN)
                .unwrap(),
        );
        cpu_u_f32.push(
            dequantize_unpack_nvfp4_g16(&u_qw, &u_sc, gu_global_scales[e * 2 + 1], INTER, HIDDEN)
                .unwrap(),
        );
        cpu_d_f32.push(
            dequantize_unpack_nvfp4_g16(&d_qw, &d_sc, dn_global_scales[e], HIDDEN, INTER).unwrap(),
        );
        all_gu_qw.extend_from_slice(&gu_qw);
        all_gu_sc.extend_from_slice(&gu_sc);
        all_dn_qw.extend_from_slice(&d_qw);
        all_dn_sc.extend_from_slice(&d_sc);
    }

    let x_f16: Vec<f16> = (0..(MAX_M * HIDDEN))
        .map(|i| det_f16(i + 41, 0.7))
        .collect();
    let res_f16: Vec<f16> = (0..(MAX_M * HIDDEN))
        .map(|i| det_f16(i + 911, 0.2))
        .collect();
    let active_ids = [4i32, 1];
    let active_wts = [0.63f32, 0.37];

    let (d_gu_qw, d_gu_sc, d_gu_gs) = (
        g.upload(&all_gu_qw),
        g.upload(&all_gu_sc),
        g.upload(&gu_global_scales),
    );
    let (d_dn_qw, d_dn_sc, d_dn_gs) = (
        g.upload(&all_dn_qw),
        g.upload(&all_dn_sc),
        g.upload(&dn_global_scales),
    );
    let (d_x, d_res) = (g.upload(&x_f16), g.upload(&res_f16));
    let (d_act_ids, d_act_wts) = (g.upload(&active_ids), g.upload(&active_wts));
    let (d_mid, d_pair_out, d_y) = (
        g.alloc(MAX_M * TOP_K * INTER * 2),
        g.alloc(MAX_M * TOP_K * HIDDEN * 2),
        g.alloc(MAX_M * HIDDEN * 2),
    );
    let (d_g_slots, d_g_cnt) = (g.alloc(NUM_EXPERTS * 4), g.alloc(NUM_EXPERTS * 4));
    let (d_g_tok_ids, d_g_pair_ids, d_g_tok_wts) = (
        g.alloc(NUM_EXPERTS * MAX_M * 4),
        g.alloc(NUM_EXPERTS * MAX_M * 4),
        g.alloc(NUM_EXPERTS * MAX_M * 4),
    );
    let (d_tok_cnt, d_tok_pids) = (g.alloc(MAX_M * 4), g.alloc(MAX_M * TOP_K * 4));

    // 1. M = 1 Active-Expert Decode (standard SwiGLU and softcapped SwiGLU + DownAccum)
    for &(gate_cap, up_cap) in &[(0.0f32, 0.0f32), (4.0, 25.0)] {
        {
            let nv = Nvfp4Kernels::new(&g.catalog);
            let c = g.rt.compute().unwrap();
            nv.moe_nvfp4_gate_up_swiglu(
                c,
                d_x.addr,
                d_gu_qw.addr,
                d_gu_sc.addr,
                d_gu_gs.addr,
                d_act_ids.addr,
                d_mid.addr,
                TOP_K as i32,
                INTER as i32,
                HIDDEN as i32,
                gate_cap,
                up_cap,
                0,
                None,
                &[],
            )
            .unwrap();
            nv.moe_nvfp4_down_accum(
                c,
                d_mid.addr,
                d_dn_qw.addr,
                d_dn_sc.addr,
                d_dn_gs.addr,
                d_act_ids.addr,
                d_act_wts.addr,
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
        }
        g.sync();

        let got_mid = g.download_f16_as_f32(d_mid, TOP_K * INTER);
        let got_y = g.download_f16_as_f32(d_y, HIDDEN);
        let mut ref_mid = vec![0.0f32; TOP_K * INTER];
        let mut ref_y: Vec<f32> = res_f16[..HIDDEN].iter().map(|v| v.to_f32()).collect();
        for (a, &slot_i) in active_ids.iter().enumerate() {
            let e = slot_i as usize;
            let (mid_e, down_e) = ref_nvfp4_expert_mid_and_down(
                &x_f16[..HIDDEN],
                &cpu_g_f32[e],
                &cpu_u_f32[e],
                &cpu_d_f32[e],
                INTER,
                HIDDEN,
                gate_cap,
                up_cap,
            );
            ref_mid[a * INTER..(a + 1) * INTER].copy_from_slice(&mid_e);
            for r in 0..HIDDEN {
                ref_y[r] += down_e[r] * active_wts[a];
            }
        }
        assert!(cosine_sim_f32(&got_mid, &ref_mid) >= 0.99999);
        assert!(cosine_sim_f32(&got_y, &ref_y) >= 0.99999);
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

        let mut cpu_ring = vec![0.0f32; 16 * HIDDEN];
        let got_mid = g.download_f16_as_f32(d_mid, TOP_K * INTER);
        let mut raw_down = vec![0.0f32; HIDDEN];
        for (a, &slot_i) in active_ids.iter().enumerate() {
            let e = slot_i as usize;
            for r in 0..HIDDEN {
                let acc: f64 = (0..INTER)
                    .map(|c| {
                        f64::from(got_mid[a * INTER + c]) * f64::from(cpu_d_f32[e][r * INTER + c])
                    })
                    .sum();
                raw_down[r] += (acc as f32) * active_wts[a];
            }
        }
        let raw_down_f16: Vec<f32> = raw_down
            .iter()
            .map(|&v| f16::from_f32(v).to_f32())
            .collect();

        for pos in 0..5i32 {
            Nvfp4Kernels::new(&g.catalog)
                .moe_nvfp4_down_sconv_res(
                    g.rt.compute().unwrap(),
                    d_mid.addr,
                    d_dn_qw.addr,
                    d_dn_sc.addr,
                    d_dn_gs.addr,
                    d_act_ids.addr,
                    d_act_wts.addr,
                    d_w_static.addr,
                    d_ring.addr,
                    Some(d_res.addr),
                    d_out.addr,
                    TOP_K as i32,
                    HIDDEN as i32,
                    INTER as i32,
                    pos,
                    None,
                    0,
                    None,
                    &[],
                )
                .unwrap();
            g.sync();
            let got = g.download_f16_as_f32(d_out, HIDDEN);
            let (s0, s1, s2, s3) = (
                (pos & 15) as usize,
                ((pos - 1) & 15) as usize,
                ((pos - 2) & 15) as usize,
                ((pos - 3) & 15) as usize,
            );
            let mut ref_out = vec![0.0f32; HIDDEN];
            for c in 0..HIDDEN {
                let cur = raw_down_f16[c];
                let h1 = if pos >= 1 {
                    cpu_ring[s1 * HIDDEN + c]
                } else {
                    0.0
                };
                let h2 = if pos >= 2 {
                    cpu_ring[s2 * HIDDEN + c]
                } else {
                    0.0
                };
                let h3 = if pos >= 3 {
                    cpu_ring[s3 * HIDDEN + c]
                } else {
                    0.0
                };
                cpu_ring[s0 * HIDDEN + c] = cur;
                ref_out[c] = (w_static[c] * cur
                    + w_static[HIDDEN + c] * h1
                    + w_static[2 * HIDDEN + c] * h2
                    + w_static[3 * HIDDEN + c] * h3
                    + cur)
                    * INV_SQRT_5
                    + res_f16[c].to_f32();
            }
            assert!(
                cosine_sim_f32(&got, &ref_out) >= 0.99999,
                "down_sconv_res mismatch at pos={pos}"
            );
        }
        eprintln!("[NVFP4 MoE down_sconv_res pos=0..5] PASS");
    }

    // 2. Grouped Multi-Token Verify (M = 4, stride = 8) AND Prefill (M = 16, stride = 16)
    for &(m, stride) in &[(4usize, 8usize), (16, 16)] {
        let mut group_tok_lists: Vec<Vec<(i32, i32, f32)>> = vec![Vec::new(); NUM_EXPERTS];
        let mut tok_hot_cnt = vec![0i32; m];
        let mut tok_hot_pair_ids = vec![0i32; m * TOP_K];
        let mut pair_id = 0i32;
        for tok in 0..m {
            for (k_i, (e, w)) in [
                ((tok * 2) % NUM_EXPERTS, 0.58f32),
                ((tok * 2 + 3) % NUM_EXPERTS, 0.42),
            ]
            .into_iter()
            .enumerate()
            {
                group_tok_lists[e].push((tok as i32, pair_id, w));
                tok_hot_pair_ids[tok * TOP_K + k_i] = pair_id;
                tok_hot_cnt[tok] += 1;
                pair_id += 1;
            }
        }
        let (mut g_slots, mut g_cnt, mut g_tok_ids, mut g_pair_ids, mut g_tok_wts) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (e, list) in group_tok_lists.iter().enumerate() {
            if list.is_empty() {
                continue;
            }
            g_slots.push(e as i32);
            g_cnt.push(list.len() as i32);
            for slot_i in 0..stride {
                let (t, p, w) = list.get(slot_i).copied().unwrap_or((0, 0, 0.0));
                g_tok_ids.push(t);
                g_pair_ids.push(p);
                g_tok_wts.push(w);
            }
        }
        g.write(d_g_slots, &g_slots);
        g.write(d_g_cnt, &g_cnt);
        g.write(d_g_tok_ids, &g_tok_ids);
        g.write(d_g_pair_ids, &g_pair_ids);
        g.write(d_g_tok_wts, &g_tok_wts);
        g.write(d_tok_cnt, &tok_hot_cnt);
        g.write(d_tok_pids, &tok_hot_pair_ids);

        let (gate_cap, up_cap) = if m == 4 {
            (4.0f32, 25.0f32)
        } else {
            (0.0, 0.0)
        };
        {
            let nv = Nvfp4Kernels::new(&g.catalog);
            let c = g.rt.compute().unwrap();
            nv.moe_nvfp4_gate_up_swiglu_grouped(
                c,
                d_x.addr,
                d_gu_qw.addr,
                d_gu_sc.addr,
                d_gu_gs.addr,
                d_g_slots.addr,
                d_g_cnt.addr,
                d_g_tok_ids.addr,
                d_g_pair_ids.addr,
                d_mid.addr,
                g_slots.len() as i32,
                stride as i32,
                INTER as i32,
                HIDDEN as i32,
                gate_cap,
                up_cap,
                None,
                &[],
            )
            .unwrap();
            nv.moe_nvfp4_down_grouped_accum(
                c,
                d_mid.addr,
                d_dn_qw.addr,
                d_dn_sc.addr,
                d_dn_gs.addr,
                d_g_slots.addr,
                d_g_cnt.addr,
                d_g_pair_ids.addr,
                d_g_tok_wts.addr,
                d_tok_cnt.addr,
                d_tok_pids.addr,
                d_pair_out.addr,
                d_y.addr,
                m as i32,
                TOP_K as i32,
                g_slots.len() as i32,
                stride as i32,
                HIDDEN as i32,
                INTER as i32,
                Some(d_res.addr),
                None,
                &[],
            )
            .unwrap();
        }
        g.sync();

        let got_y = g.download_f16_as_f32(d_y, m * HIDDEN);
        let mut ref_y: Vec<f32> = res_f16[..m * HIDDEN].iter().map(|v| v.to_f32()).collect();
        for tok in 0..m {
            for (e, w) in [
                ((tok * 2) % NUM_EXPERTS, 0.58f32),
                ((tok * 2 + 3) % NUM_EXPERTS, 0.42),
            ] {
                let (_, down_e) = ref_nvfp4_expert_mid_and_down(
                    &x_f16[tok * HIDDEN..(tok + 1) * HIDDEN],
                    &cpu_g_f32[e],
                    &cpu_u_f32[e],
                    &cpu_d_f32[e],
                    INTER,
                    HIDDEN,
                    gate_cap,
                    up_cap,
                );
                for r in 0..HIDDEN {
                    ref_y[tok * HIDDEN + r] += f16::from_f32(down_e[r] * w).to_f32();
                }
            }
        }
        assert_parity(
            &format!("NVFP4 MoE grouped M={m}"),
            &got_y,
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
    const NUM_HEADS: usize = 32;
    const NUM_KV_HEADS: usize = 4;
    const HEAD_DIM: usize = 128;
    const D_REL: usize = 16;
    const SWA_WIN: usize = 64;
    const KV_LEN: usize = 48;
    const M_VER: usize = 4;

    let q_f16: Vec<f16> = (0..M_VER * NUM_HEADS * HEAD_DIM)
        .map(|i| det_f16(i + 7, 0.8))
        .collect();
    let r_f16: Vec<f16> = (0..M_VER * NUM_HEADS * D_REL)
        .map(|i| det_f16(i + 101, 0.5))
        .collect();
    let gate_f16: Vec<f16> = (0..M_VER * NUM_HEADS * HEAD_DIM)
        .map(|i| det_f16(i + 203, 0.9))
        .collect();
    let rel_proj_f16: Vec<f16> = (0..D_REL * SWA_WIN)
        .map(|i| det_f16(i + 307, 0.25))
        .collect();
    let sinks_f16: Vec<f16> = (0..M_VER * NUM_HEADS)
        .map(|i| det_f16(i + 409, 0.6))
        .collect();

    let kv_elems = SWA_WIN * NUM_KV_HEADS * HEAD_DIM;
    let k_fp16: Vec<f16> = (0..kv_elems).map(|i| det_f16(i + 503, 1.3)).collect();
    let v_fp16: Vec<f16> = (0..kv_elems).map(|i| det_f16(i + 607, 1.1)).collect();

    let quant_per_head = |src: &[f16]| -> (Vec<u8>, Vec<f32>) {
        let mut q8 = vec![0u8; kv_elems];
        let mut sc = vec![0.0f32; SWA_WIN * NUM_KV_HEADS];
        for (idx, sc_slot) in sc.iter_mut().enumerate() {
            let base = idx * HEAD_DIM;
            let max_abs = (0..HEAD_DIM).fold(0.0f32, |m, d| m.max(src[base + d].to_f32().abs()));
            let sf = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
            let inv = if sf > 0.0 { 1.0 / sf } else { 0.0 };
            *sc_slot = sf;
            for d in 0..HEAD_DIM {
                q8[base + d] =
                    (src[base + d].to_f32() * inv).round().clamp(-127.0, 127.0) as i8 as u8;
            }
        }
        (q8, sc)
    };
    let (k_q8, k_sc) = quant_per_head(&k_fp16);
    let (v_q8, v_sc) = quant_per_head(&v_fp16);

    let (d_q, d_r, d_gate) = (g.upload(&q_f16), g.upload(&r_f16), g.upload(&gate_f16));
    let (d_rel_proj, d_sinks) = (g.upload(&rel_proj_f16), g.upload(&sinks_f16));
    let (d_k16, d_v16) = (g.upload(&k_fp16), g.upload(&v_fp16));
    let (d_kq8, d_ksc, d_vq8, d_vsc) = (
        g.upload(&k_q8),
        g.upload(&k_sc),
        g.upload(&v_q8),
        g.upload(&v_sc),
    );
    let (d_out16, d_out8) = (
        g.alloc(M_VER * NUM_HEADS * HEAD_DIM * 2),
        g.alloc(M_VER * NUM_HEADS * HEAD_DIM * 2),
    );

    for is_global in [false, true] {
        let p = SwaAttnParams {
            num_heads: NUM_HEADS as i32,
            num_kv_heads: NUM_KV_HEADS as i32,
            head_dim: HEAD_DIM as i32,
            d_rel: D_REL as i32,
            swa_window: if is_global { 0 } else { SWA_WIN as i32 },
            max_kv_slots: SWA_WIN as i32,
            kv_len: KV_LEN as i32,
            pos: (KV_LEN - 1) as i32,
            qk_clip: 0.0,
            rel_clip: 16.0,
            log_scale_floor: 512.0,
            log_scale_alpha: 1.0,
            is_global,
            rel_extent: SWA_WIN as i32,
        };
        {
            let lk = LoopKernels::new(&g.catalog);
            let c = g.rt.compute().unwrap();
            lk.swa_attn_decode(
                c,
                d_q.addr,
                Some(d_r.addr),
                Some(d_gate.addr),
                d_k16.addr,
                d_v16.addr,
                None,
                Some(d_rel_proj.addr),
                None,
                Some(d_sinks.addr),
                d_out16.addr,
                &p,
                None,
                0,
                None,
                &[],
            )
            .unwrap();
            lk.swa_attn_decode_q8(
                c,
                d_q.addr,
                Some(d_r.addr),
                Some(d_gate.addr),
                d_kq8.addr,
                d_ksc.addr,
                d_vq8.addr,
                d_vsc.addr,
                None,
                Some(d_rel_proj.addr),
                None,
                Some(d_sinks.addr),
                d_out8.addr,
                &p,
                None,
                0,
                None,
                &[],
            )
            .unwrap();
        }
        g.sync();
        let (out16, out8) = (
            g.download_f16_as_f32(d_out16, NUM_HEADS * HEAD_DIM),
            g.download_f16_as_f32(d_out8, NUM_HEADS * HEAD_DIM),
        );
        assert!(
            cosine_sim_f32(&out8, &out16) >= 0.999,
            "SWA decode Q8 global={is_global} mismatch"
        );

        let pv = SwaAttnParams {
            pos: (KV_LEN - M_VER) as i32,
            ..p
        };
        {
            let lk = LoopKernels::new(&g.catalog);
            let c = g.rt.compute().unwrap();
            lk.swa_attn_verify(
                c,
                d_q.addr,
                Some(d_r.addr),
                Some(d_gate.addr),
                d_k16.addr,
                d_v16.addr,
                None,
                Some(d_rel_proj.addr),
                None,
                Some(d_sinks.addr),
                d_out16.addr,
                &pv,
                M_VER as i32,
                (NUM_HEADS * HEAD_DIM) as i32,
                (NUM_HEADS * D_REL) as i32,
                (NUM_HEADS * HEAD_DIM) as i32,
                NUM_HEADS as i32,
                0,
                None,
                &[],
            )
            .unwrap();
            lk.swa_attn_verify_q8(
                c,
                d_q.addr,
                Some(d_r.addr),
                Some(d_gate.addr),
                d_kq8.addr,
                d_ksc.addr,
                d_vq8.addr,
                d_vsc.addr,
                None,
                Some(d_rel_proj.addr),
                None,
                Some(d_sinks.addr),
                d_out8.addr,
                &pv,
                M_VER as i32,
                (NUM_HEADS * HEAD_DIM) as i32,
                (NUM_HEADS * D_REL) as i32,
                (NUM_HEADS * HEAD_DIM) as i32,
                NUM_HEADS as i32,
                0,
                None,
                &[],
            )
            .unwrap();
        }
        g.sync();
        let (v16, v8) = (
            g.download_f16_as_f32(d_out16, M_VER * NUM_HEADS * HEAD_DIM),
            g.download_f16_as_f32(d_out8, M_VER * NUM_HEADS * HEAD_DIM),
        );
        assert!(
            cosine_sim_f32(&v8, &v16) >= 0.999,
            "SWA verify Q8 global={is_global} mismatch"
        );
    }
    g.finish();
}

fn check_gqa64_prefill_case(
    g: &mut GpuTestCtx,
    m: usize,
    pos_start: usize,
    swa_window: usize,
    swa_ring_cap: usize,
) -> (f64, f32) {
    const N_HEADS: usize = 8;
    const N_KV: usize = 2;
    const HD: usize = 64;
    const PAGE_TOK: usize = 64;

    let num_pages = if swa_ring_cap > 0 {
        swa_ring_cap / PAGE_TOK
    } else {
        (pos_start + m).div_ceil(PAGE_TOK)
    };
    let q_rot: Vec<f16> = (0..m * N_HEADS * HD).map(|i| det_f16(i + 5, 0.8)).collect();
    let k_pages: Vec<i8> = (0..num_pages * N_KV * PAGE_TOK * HD)
        .map(|i| (((i.wrapping_mul(37).wrapping_add(11)) % 201) as i32 - 100) as i8)
        .collect();
    let v_pages: Vec<i8> = (0..num_pages * N_KV * PAGE_TOK * HD)
        .map(|i| (((i.wrapping_mul(53).wrapping_add(7)) % 201) as i32 - 100) as i8)
        .collect();
    let k_scales: Vec<f16> = (0..num_pages * N_KV * PAGE_TOK)
        .map(|i| f16::from_f32(0.01 + (i % 13) as f32 * 0.002))
        .collect();
    let v_scales: Vec<f16> = (0..num_pages * N_KV * PAGE_TOK)
        .map(|i| f16::from_f32(0.01 + (i % 11) as f32 * 0.002))
        .collect();
    let page_table: Vec<i32> = (0..num_pages as i32).collect();
    let sinks: Vec<f32> = (0..N_HEADS).map(|h| -0.5 + h as f32 * 0.25).collect();

    let (d_q, d_kp, d_ks) = (g.upload(&q_rot), g.upload(&k_pages), g.upload(&k_scales));
    let (d_vp, d_vs, d_pt, d_sinks) = (
        g.upload(&v_pages),
        g.upload(&v_scales),
        g.upload(&page_table),
        g.upload(&sinks),
    );
    let d_out = g.alloc(q_rot.len() * 2);

    Gqa64SinkKernels::new(&g.catalog)
        .gqa64_sink_prefill(
            g.rt.compute().unwrap(),
            d_q.addr,
            d_kp.addr,
            d_ks.addr,
            d_vp.addr,
            d_vs.addr,
            d_pt.addr,
            Some(d_sinks.addr),
            d_out.addr,
            m as i32,
            pos_start as i32,
            N_HEADS as i32,
            N_KV as i32,
            swa_window as i32,
            swa_ring_cap as i32,
            None,
            &[],
        )
        .unwrap();
    g.sync();

    let got = g.download_f16_as_f32(d_out, q_rot.len());
    let mut expected = vec![0.0f32; q_rot.len()];
    let gqa = N_HEADS / N_KV;
    for qi in 0..m {
        let kv_end = pos_start + qi + 1;
        let kv_begin = if swa_window > 0 && kv_end > swa_window {
            kv_end - swa_window
        } else {
            0
        };
        for (h, &sink_h) in sinks.iter().enumerate().take(N_HEADS) {
            let kvh = h / gqa;
            let q_base = (qi * N_HEADS + h) * HD;
            let mut scores = Vec::with_capacity(kv_end - kv_begin);
            let mut max_s = sink_h;
            for t in kv_begin..kv_end {
                let eff_t = if swa_ring_cap > 0 {
                    t % swa_ring_cap
                } else {
                    t
                };
                let sc_off = ((eff_t / PAGE_TOK) * N_KV + kvh) * PAGE_TOK + (eff_t % PAGE_TOK);
                let dot: f32 = (0..HD)
                    .map(|d| q_rot[q_base + d].to_f32() * f32::from(k_pages[sc_off * HD + d]))
                    .sum();
                let s = dot * k_scales[sc_off].to_f32() * 0.125;
                max_s = max_s.max(s);
                scores.push((s, sc_off));
            }
            let mut denom = (sink_h - max_s).exp();
            let mut acc = [0.0f32; HD];
            for &(s, sc_off) in &scores {
                let p = (s - max_s).exp();
                denom += p;
                let vs = v_scales[sc_off].to_f32() * p;
                for d in 0..HD {
                    acc[d] += f32::from(v_pages[sc_off * HD + d]) * vs;
                }
            }
            let inv = 1.0 / denom;
            for d in 0..HD {
                expected[q_base + d] = f16::from_f32(acc[d] * inv).to_f32();
            }
        }
    }
    (
        cosine_sim_f32(&got, &expected),
        max_abs_err_f32(&got, &expected),
    )
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_a770_gqa64_sink_xmx_prefill_parity() {
    let mut g = GpuTestCtx::new();
    let (cf, ef) = check_gqa64_prefill_case(&mut g, 75, 13, 0, 0);
    assert!(
        cf >= 0.9999 && ef <= 5e-3,
        "full causal GQA64 failed: cos={cf}, err={ef}"
    );
    let (cs, es) = check_gqa64_prefill_case(&mut g, 90, 200, 128, 256);
    assert!(
        cs >= 0.9999 && es <= 5e-3,
        "SWA ring GQA64 failed: cos={cs}, err={es}"
    );
    eprintln!(
        "GQA64 XMX FlashPrefill PASS: full=({cf:.7}, {ef:.2e}), swa_ring=({cs:.7}, {es:.2e})"
    );
    g.finish();
}

fn check_mla_unabsorbed_case(
    g: &mut GpuTestCtx,
    n_heads: usize,
    d_nope: usize,
    d_v: usize,
    m: usize,
    pos_start: usize,
    slab_kv: usize,
) -> (f64, f32) {
    const ROPE: usize = 64;
    let (d_qk, d_kvb, kv_total) = (d_nope + ROPE, d_nope + d_v, pos_start + m);
    let scale = (d_qk as f32).powf(-0.5);

    let q_b: Vec<f16> = (0..m * n_heads * d_qk)
        .map(|i| det_f16(i + 13, 0.5))
        .collect();
    let kv_b_all: Vec<f16> = (0..kv_total * n_heads * d_kvb)
        .map(|i| det_f16(i + 29, 0.5))
        .collect();
    let k_pe: Vec<f16> = (0..kv_total * ROPE).map(|i| det_f16(i + 47, 0.5)).collect();

    let (d_qb, d_kpe) = (g.upload(&q_b), g.upload(&k_pe));
    let a_kvb = g.alloc(slab_kv * n_heads * d_kvb * 2);
    let (d_so, d_sm, d_sl, d_oh) = (
        g.alloc(m * n_heads * d_v * 4),
        g.alloc(m * n_heads * 4),
        g.alloc(m * n_heads * 4),
        g.alloc(m * n_heads * d_v * 2),
    );

    let mut kv_start = 0usize;
    while kv_start < kv_total {
        let slab_len = (kv_total - kv_start).min(slab_kv);
        g.write(
            a_kvb,
            &kv_b_all[kv_start * n_heads * d_kvb..(kv_start + slab_len) * n_heads * d_kvb],
        );
        MlaKernels::new(&g.catalog)
            .unabsorbed_flash_prefill_slab(
                g.rt.compute().unwrap(),
                &MlaUnabsorbedPrefillSlabArgs {
                    q_b: d_qb.addr,
                    kv_b: a_kvb.addr,
                    k_pe_f16: d_kpe.addr,
                    state_o: d_so.addr,
                    state_m: d_sm.addr,
                    state_l: d_sl.addr,
                    o_h: d_oh.addr,
                    m: m as i32,
                    pos_start: pos_start as i32,
                    kv_slab_start: kv_start as i32,
                    slab_len: slab_len as i32,
                    n_heads: n_heads as i32,
                    d_nope: d_nope as i32,
                    d_v: d_v as i32,
                    softmax_scale: scale,
                    is_last_slab: kv_start + slab_len >= kv_total,
                },
                None,
                &[],
            )
            .unwrap();
        g.sync();
        kv_start += slab_len;
    }

    let got = g.download_f16_as_f32(d_oh, m * n_heads * d_v);
    let mut expected = vec![0.0f32; m * n_heads * d_v];
    for qi in 0..m {
        let q_pos = pos_start + qi;
        for h in 0..n_heads {
            let q_off = (qi * n_heads + h) * d_qk;
            let mut scores = Vec::with_capacity(q_pos + 1);
            let mut max_s = -1e30f32;
            for t in 0..=q_pos {
                let kv_off = (t * n_heads + h) * d_kvb;
                let dot: f32 = (0..d_nope)
                    .map(|d| q_b[q_off + d].to_f32() * kv_b_all[kv_off + d].to_f32())
                    .sum::<f32>()
                    + (0..ROPE)
                        .map(|d| q_b[q_off + d_nope + d].to_f32() * k_pe[t * ROPE + d].to_f32())
                        .sum::<f32>();
                let s = dot * scale;
                max_s = max_s.max(s);
                scores.push(s);
            }
            let mut sum_p = 0.0f32;
            let mut acc = vec![0.0f32; d_v];
            for (t, &s) in scores.iter().enumerate() {
                let p = (s - max_s).exp();
                sum_p += p;
                let v_off = (t * n_heads + h) * d_kvb + d_nope;
                for d in 0..d_v {
                    acc[d] += p * kv_b_all[v_off + d].to_f32();
                }
            }
            let o_off = (qi * n_heads + h) * d_v;
            for d in 0..d_v {
                expected[o_off + d] = f16::from_f32(acc[d] / sum_p).to_f32();
            }
        }
    }
    (
        cosine_sim_f32(&got, &expected),
        max_abs_err_f32(&got, &expected),
    )
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_a770_mla_unabsorbed_prefill_slab_parity() {
    let mut g = GpuTestCtx::new();
    for (label, d_nope, d_v, pos_start, slab) in [
        ("GLM single-slab", 192, 256, 0, 70),
        ("GLM multi-slab", 192, 256, 40, 48),
        ("DS-V3 multi-slab", 128, 128, 40, 48),
    ] {
        let (c, e) = check_mla_unabsorbed_case(&mut g, 4, d_nope, d_v, 70, pos_start, slab);
        eprintln!("MLA unabsorbed {label}: cos={c:.7}, err={e:.2e}");
        assert!(c >= 0.9999 && e <= 5e-3, "{label} failed: cos={c}, err={e}");
    }
    g.finish();
}

fn check_mla_absorbed_decode_case(
    g: &mut GpuTestCtx,
    n_heads: usize,
    d_nope: usize,
    kv_len: usize,
    num_splits: i32,
) -> (f64, f32) {
    const LORA: usize = 512;
    const ROPE: usize = 64;
    const GRPS: usize = 16;
    let d_qk = d_nope + ROPE;
    let scale = 1.0f32 / (d_qk as f32).sqrt();

    let q_abs: Vec<f16> = (0..n_heads * LORA).map(|i| det_f16(i + 5, 0.25)).collect();
    let q_b: Vec<f16> = (0..n_heads * d_qk).map(|i| det_f16(i + 19, 0.25)).collect();
    let c_kv_i8: Vec<u8> = (0..kv_len * LORA)
        .map(|i| (((i * 37 + 13) % 251) as i32 - 125) as i8 as u8)
        .collect();
    let c_kv_sc: Vec<f16> = (0..kv_len * GRPS)
        .map(|i| f16::from_f32(0.002 + ((i * 11 + 3) % 17) as f32 * 0.0005))
        .collect();
    let k_pe: Vec<f16> = (0..kv_len * ROPE).map(|i| det_f16(i + 41, 0.3)).collect();

    let (d_qa, d_qb, d_ci, d_cs, d_kp) = (
        g.upload(&q_abs),
        g.upload(&q_b),
        g.upload(&c_kv_i8),
        g.upload(&c_kv_sc),
        g.upload(&k_pe),
    );
    let (d_out, d_po, d_pm, d_pl) = (
        g.alloc(n_heads * LORA * 2),
        g.alloc(n_heads * (num_splits as usize) * LORA * 4),
        g.alloc(n_heads * (num_splits as usize) * 4),
        g.alloc(n_heads * (num_splits as usize) * 4),
    );

    MlaKernels::new(&g.catalog)
        .absorbed_decode(
            g.rt.compute().unwrap(),
            &MlaAbsorbedDecodeArgs {
                q_abs: d_qa.addr,
                q_b: d_qb.addr,
                c_kv_i8: d_ci.addr,
                c_kv_sc: d_cs.addr,
                k_pe_f16: d_kp.addr,
                o_latent: d_out.addr,
                part_o: d_po.addr,
                part_m: d_pm.addr,
                part_l: d_pl.addr,
                m: 1,
                pos_start: (kv_len - 1) as i32,
                n_heads: n_heads as i32,
                d_nope: d_nope as i32,
                softmax_scale: scale,
                num_splits,
            },
            None,
            &[],
        )
        .unwrap();
    g.sync();

    let got = g.download_f16_as_f32(d_out, n_heads * LORA);
    let mut exp = vec![0.0f32; n_heads * LORA];
    for h in 0..n_heads {
        let mut scores = Vec::with_capacity(kv_len);
        let mut max_s = -1e30f32;
        for t in 0..kv_len {
            let mut dot: f32 = (0..ROPE)
                .map(|d| q_b[h * d_qk + d_nope + d].to_f32() * k_pe[t * ROPE + d].to_f32())
                .sum();
            for grp in 0..GRPS {
                let sc = c_kv_sc[t * GRPS + grp].to_f32();
                for j in 0..32 {
                    let dim = grp * 32 + j;
                    dot += q_abs[h * LORA + dim].to_f32()
                        * f32::from(c_kv_i8[t * LORA + dim] as i8)
                        * sc;
                }
            }
            let s = dot * scale;
            max_s = max_s.max(s);
            scores.push(s);
        }
        let mut sum_p = 0.0f32;
        let mut acc = vec![0.0f32; LORA];
        for (t, &s) in scores.iter().enumerate() {
            let p = (s - max_s).exp();
            sum_p += p;
            for grp in 0..GRPS {
                let sc = c_kv_sc[t * GRPS + grp].to_f32();
                for j in 0..32 {
                    let dim = grp * 32 + j;
                    acc[dim] += p * f32::from(c_kv_i8[t * LORA + dim] as i8) * sc;
                }
            }
        }
        for d in 0..LORA {
            exp[h * LORA + d] = f16::from_f32(acc[d] / sum_p).to_f32();
        }
    }
    (cosine_sim_f32(&got, &exp), max_abs_err_f32(&got, &exp))
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_a770_mla_absorbed_decode_split64_parity() {
    let mut g = GpuTestCtx::new();
    for (label, n_heads, d_nope, kv_len, splits) in [
        ("SINGLE_SPLIT H=20", 20, 192, 5, 1),
        ("S16 H=20", 20, 192, 137, 16),
        ("S64 H=20", 20, 192, 1024, 64),
        ("S32 H=128", 128, 128, 259, 32),
    ] {
        let (c, e) = check_mla_absorbed_decode_case(&mut g, n_heads, d_nope, kv_len, splits);
        eprintln!("MLA absorbed_decode {label}: cos={c:.7}, err={e:.2e}");
        assert!(c >= 0.9999 && e <= 3e-3, "{label} failed: cos={c}, err={e}");
    }
    g.finish();
}

fn check_mla_router_m1_case(
    g: &mut GpuTestCtx,
    hidden: usize,
    num_experts: usize,
    top_k: usize,
    n_group: usize,
    topk_group: usize,
) -> (bool, f64) {
    let x: Vec<f16> = (0..hidden).map(|i| det_f16(i + 7, 0.9)).collect();
    let gate_w: Vec<f16> = (0..num_experts * hidden)
        .map(|i| det_f16(i + 29, 0.15))
        .collect();
    let e_bias: Vec<f32> = (0..num_experts).map(|i| det_f32(i + 53, 0.25)).collect();

    let (d_x, d_w, d_b) = (g.upload(&x), g.upload(&gate_w), g.upload(&e_bias));
    let d_logits = g.alloc(num_experts * 4);
    let (d_ids_ref, d_wts_ref) = (g.alloc(top_k * 4), g.alloc(top_k * 4));
    let (d_ids_m1, d_wts_m1) = (g.alloc(top_k * 4), g.alloc(top_k * 4));

    let mla = MlaKernels::new(&g.catalog);
    let base_args = MlaRouterArgs {
        x: d_x.addr,
        gate_w: d_w.addr,
        e_bias: Some(d_b.addr),
        out_ids: d_ids_ref.addr,
        out_wts: d_wts_ref.addr,
        out_keff: None,
        m: 1,
        hidden: hidden as i32,
        num_experts: num_experts as i32,
        top_k: top_k as i32,
        n_group: n_group as i32,
        topk_group: topk_group as i32,
        norm_topk_prob: true,
        routed_scaling_factor: 1.8,
    };
    let c = g.rt.compute().unwrap();
    mla.router_noaux_tc(c, &base_args, None, &[]).unwrap();
    mla.router_noaux_tc_m1(
        c,
        &MlaRouterArgs {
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
    (ids_ref == ids_m1, cosine_sim_f32(&wts_ref, &wts_m1))
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_a770_mla_router_m1_parity() {
    let mut g = GpuTestCtx::new();
    let (id_glm, cos_glm) = check_mla_router_m1_case(&mut g, 2048, 64, 4, 1, 1);
    assert!(
        id_glm && cos_glm >= 0.999999,
        "GLM router M1 mismatch: id={id_glm}, cos={cos_glm}"
    );
    let (id_ds, cos_ds) = check_mla_router_m1_case(&mut g, 2048, 256, 8, 8, 4);
    assert!(
        id_ds && cos_ds >= 0.999999,
        "DS-V3 router M1 mismatch: id={id_ds}, cos={cos_ds}"
    );
    eprintln!(
        "MLA 2-stage M1 router PASS: GLM64=(exact, {cos_glm:.8}), DSV3_256=(exact, {cos_ds:.8})"
    );
    g.finish();
}

use half::f16;
use xedeek_core::quant::nvfp4::ref_gemm_nvfp4_g16;
use xedeek_gpu::{
    AttnKernels, GqaFlashDecodeParams, GqaXmxPrefill128Params, KernelUnit, KvQuantMode,
    LoopKernels, MlaAbsorbedDecodeParams, MlaFlashPrefillParams, MlaKernels,
    MlaRouterNoAuxTcParams, MoeDownSconvResParams, Nvfp4Kernels, SwaAttnDecodeParams,
    SwaAttnVerifyParams,
};

use crate::harness::{
    cosine_sim_f32, f16_bits, f16_vec, f32_vec, make_nvfp4_matrix, moe_down_reduce_args, pod,
    DevHandle, GpuTestCtx, MoeBank,
};
use crate::refs::{quant_i8_row, softmax_attn_f16, GroupedMoeMeta, Nvfp4MoeBank};

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn nvfp4_g16_dense_linear_parity_and_bandwidth_live() {
    let mut g = GpuTestCtx::new();
    assert!(g.catalog.has_unit(KernelUnit::Nvfp4));
    const N: usize = 512;
    const K: usize = 512;
    const MAX_M: usize = 32;
    let gs = 0.000_104_631_7_f32 * 4.0;
    let ((qw, sc), x_f16, res_f16) = (
        make_nvfp4_matrix(N, K, 17),
        f16_vec(MAX_M * K, 13, 0.8),
        f16_vec(MAX_M * N, 777, 0.25),
    );
    let (x_bits, d_qw, d_sc, d_x, d_res, d_y) = (
        f16_bits(&x_f16),
        g.up(&qw),
        g.up(&sc),
        g.up(&x_f16),
        g.up(&res_f16),
        g.alloc(MAX_M * N * 2),
    );
    for (m, use_res) in [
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
                d_x,
                d_qw,
                d_sc,
                gs,
                d_y.addr,
                m as i32,
                N as i32,
                K as i32,
                use_res.then_some(d_res),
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
    g.finish();
}

#[expect(
    clippy::too_many_lines,
    reason = "shared live NVFP4 MoE M=1 + sconv parity helper"
)]
fn check_nvfp4_moe_m1_and_sconv(
    g: &mut GpuTestCtx,
    bank: &Nvfp4MoeBank,
    (gu_w, dn_w): (MoeBank, MoeBank),
    (x_f16, res_f16): (&[f16], &[f16]),
    (d_x, d_res, d_mid, d_y): (u64, u64, DevHandle, DevHandle),
) {
    const TOP_K: usize = 2;
    const HIDDEN: usize = 256;
    const INTER: usize = 128;
    let (active_ids, active_wts) = ([4i32, 1], [0.63f32, 0.37]);
    let (d_act_ids, d_act_wts) = (g.up(&active_ids), g.up(&active_wts));

    // 1. M = 1 Active-Expert Decode (standard & softcapped SwiGLU + DownAccum)
    for caps in [(0.0f32, 0.0f32), (4.0, 25.0)] {
        {
            let (nv, c) = (Nvfp4Kernels::new(&g.catalog), g.rt.compute().unwrap());
            nv.moe_nvfp4_gate_up_swiglu(
                c,
                &gu_w.m1_gu(d_x, d_act_ids, d_mid.addr, INTER, caps),
                (TOP_K as i32, HIDDEN as i32),
                0,
                None,
                &[],
            )
            .unwrap();
            nv.moe_nvfp4_down_accum(
                c,
                &dn_w.m1_dn(
                    d_mid.addr,
                    (d_act_ids, d_act_wts),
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
        let (mut ref_mid, mut ref_y): (Vec<f32>, Vec<f32>) = (
            vec![0.0; TOP_K * INTER],
            res_f16[..HIDDEN].iter().map(|v| v.to_f32()).collect(),
        );
        for (a, &slot_i) in active_ids.iter().enumerate() {
            let (mid_e, dn_e) = bank.ref_expert_mid_and_down(
                slot_i as usize,
                &x_f16[..HIDDEN],
                INTER,
                HIDDEN,
                caps,
            );
            ref_mid[a * INTER..(a + 1) * INTER].copy_from_slice(&mid_e);
            for (r, dst) in ref_y.iter_mut().enumerate() {
                *dst += dn_e[r] * active_wts[a];
            }
        }
        assert!(
            cosine_sim_f32(&g.download_f16(d_mid, TOP_K * INTER), &ref_mid) >= 0.99999
                && cosine_sim_f32(&g.download_f16(d_y, HIDDEN), &ref_y) >= 0.99999
        );
    }

    // 1b. Fused MoE NVFP4_G16 down + 4-tap static sconv + residual across pos = 0..5.
    {
        let w_static: Vec<f32> = (0..4 * HIDDEN)
            .map(|i| (((i * 37 + 13) % 101) as f32 - 50.0) * 0.01)
            .collect();
        let (d_w_static, d_ring, d_out, got_mid) = (
            g.up(&w_static),
            g.alloc_zeroed(16 * HIDDEN * 2).addr,
            g.alloc(HIDDEN * 2),
            g.download_f16(d_mid, TOP_K * INTER),
        );
        let mut raw_down = vec![0.0f32; HIDDEN];
        for (a, &slot_i) in active_ids.iter().enumerate() {
            for (r, dst) in raw_down.iter_mut().enumerate() {
                *dst += (0..INTER)
                    .map(|c| {
                        f64::from(got_mid[a * INTER + c])
                            * f64::from(bank.cpu_d[slot_i as usize][r * INTER + c])
                    })
                    .sum::<f64>() as f32
                    * active_wts[a];
            }
        }
        let raw_f16: Vec<f32> = raw_down
            .into_iter()
            .map(|v| f16::from_f32(v).to_f32())
            .collect();
        let mut cpu_ring = vec![0.0f32; 16 * HIDDEN];
        for pos in 0..5i32 {
            let p = pod!(MoeDownSconvResParams;
                x_mid = d_mid.addr, experts_qw = dn_w.0, experts_sc = dn_w.1, experts_global_scales = dn_w.2,
                active_expert_ids = d_act_ids, active_expert_weights = d_act_wts, w_static = d_w_static,
                ring = d_ring, res_in = d_res, out = d_out.addr, num_active = TOP_K as i32,
                hidden = HIDDEN as i32, inter = INTER as i32, pos_imm = pos);
            Nvfp4Kernels::new(&g.catalog)
                .moe_nvfp4_down_sconv_res(g.rt.compute().unwrap(), &p, 0, None, &[])
                .unwrap();
            g.sync();
            let ref_out: Vec<f32> = (0..HIDDEN)
                .map(|c| {
                    let cur = raw_f16[c];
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
                        * 0.447_213_6
                        + res_f16[c].to_f32()
                })
                .collect();
            assert!(
                cosine_sim_f32(&g.download_f16(d_out, HIDDEN), &ref_out) >= 0.99999,
                "down_sconv_res pos={pos}"
            );
        }
    }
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
    let gu_w = MoeBank(g.up(&bank.gu_qw), g.up(&bank.gu_sc), g.up(&bank.gu_gs));
    let dn_w = MoeBank(g.up(&bank.dn_qw), g.up(&bank.dn_sc), g.up(&bank.dn_gs));
    let (d_x, d_res) = (g.up(&x_f16), g.up(&res_f16));
    let (d_mid, d_pair_out, d_y) = (
        g.alloc(MAX_M * TOP_K * INTER * 2),
        g.alloc(MAX_M * TOP_K * HIDDEN * 2).addr,
        g.alloc(MAX_M * HIDDEN * 2),
    );
    check_nvfp4_moe_m1_and_sconv(
        &mut g,
        &bank,
        (gu_w, dn_w),
        (&x_f16, &res_f16),
        (d_x, d_res, d_mid, d_y),
    );

    // 2. Grouped Multi-Token Verify (M = 4, stride = 8) AND Prefill (M = 16, stride = 16)
    for (m, stride, caps) in [(4usize, 8usize, (4.0f32, 25.0f32)), (16, 16, (0.0, 0.0))] {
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
        let (grp, d_tok_cnt, d_tok_pids) = (
            meta.upload_bufs(&mut g),
            g.up(&meta.tok_hot_cnt),
            g.up(&meta.tok_hot_pair_ids),
        );
        {
            let (nv, c) = (Nvfp4Kernels::new(&g.catalog), g.rt.compute().unwrap());
            nv.moe_nvfp4_gate_up_swiglu_grouped(
                c,
                &gu_w.grp_gu(d_x, grp, d_mid.addr, (INTER, HIDDEN), caps),
                None,
                &[],
            )
            .unwrap();
            let red = moe_down_reduce_args(
                d_pair_out,
                (d_tok_cnt, d_tok_pids),
                d_y.addr,
                (m, TOP_K, HIDDEN),
                Some(d_res),
            );
            nv.moe_nvfp4_down_grouped_accum(
                c,
                &dn_w.grp_dn(d_mid.addr, grp, d_pair_out, (HIDDEN, INTER)),
                &red,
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
                    caps,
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

    let (k_fp16, v_fp16) = (
        f16_vec(SWA_WIN * NKV * HD, 503, 1.3),
        f16_vec(SWA_WIN * NKV * HD, 607, 1.1),
    );
    let quant_heads = |src: &[f16]| -> (Vec<u8>, Vec<f32>) {
        let (mut q8, mut sc) = (
            Vec::with_capacity(src.len()),
            Vec::with_capacity(SWA_WIN * NKV),
        );
        for chunk in src.as_chunks::<HD>().0 {
            let (q, s) = quant_i8_row(&chunk.iter().map(|x| x.to_f32()).collect::<Vec<_>>(), false);
            q8.extend(q.into_iter().map(|v| v as u8));
            sc.push(s);
        }
        (q8, sc)
    };
    let ((k_q8, k_sc), (v_q8, v_sc)) = (quant_heads(&k_fp16), quant_heads(&v_fp16));
    let (d_q, d_r, d_gate) = (
        g.up(&f16_vec(M_VER * NH * HD, 7, 0.8)),
        g.up(&f16_vec(M_VER * NH * D_REL, 101, 0.5)),
        g.up(&f16_vec(M_VER * NH * HD, 203, 0.9)),
    );
    let (d_rel, d_sinks) = (
        g.up(&f16_vec(D_REL * SWA_WIN, 307, 0.25)),
        g.up(&f16_vec(M_VER * NH, 409, 0.6)),
    );
    let (d_k16, d_v16, d_kq8, d_ksc, d_vq8, d_vsc) = (
        g.up(&k_fp16),
        g.up(&v_fp16),
        g.up(&k_q8),
        g.up(&k_sc),
        g.up(&v_q8),
        g.up(&v_sc),
    );
    let (d_out16, d_out8) = g.alloc_pair(M_VER * NH * HD * 2);
    let inv_log_floor = 512.0f32.ln().recip();

    for is_global in [false, true] {
        let swa_window = if is_global { 0 } else { SWA_WIN as i32 };
        let dec16 = pod!(SwaAttnDecodeParams;
            q_in = d_q, r_in = d_r, gate_in = d_gate, k_cache = d_k16, v_cache = d_v16, rel_logits_proj = d_rel,
            sinks = d_sinks, out = d_out16.addr, pos_imm = (KV_LEN - 1) as i32, swa_window = swa_window,
            d_rel = D_REL as i32, max_kv_slots = SWA_WIN as i32, rel_ext = SWA_WIN as i32,
            is_global = u32::from(is_global), inv_log_floor = inv_log_floor, rel_clip = 16.0);
        let dec8 = pod!(SwaAttnDecodeParams; ..dec16; k_cache = d_kq8, v_cache = d_vq8, k_scales = d_ksc, v_scales = d_vsc, out = d_out8.addr);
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

        let ver16 = pod!(SwaAttnVerifyParams;
            q_in = d_q, r_in = d_r, gate_in = d_gate, k_cache = d_k16, v_cache = d_v16, rel_logits_proj = d_rel,
            sinks = d_sinks, out = d_out16.addr, num_heads = NH as i32, pos_start = (KV_LEN - M_VER) as i32,
            swa_window = swa_window, q_stride = (NH * HD) as i32, r_stride = (NH * D_REL) as i32,
            gate_stride = (NH * HD) as i32, sinks_stride = NH as i32, d_rel = D_REL as i32,
            max_kv_slots = SWA_WIN as i32, rel_ext = SWA_WIN as i32, is_global = u32::from(is_global),
            inv_log_floor = inv_log_floor, rel_clip = 16.0);
        let ver8 = pod!(SwaAttnVerifyParams; ..ver16; k_cache = d_kq8, v_cache = d_vq8, k_scales = d_ksc, v_scales = d_vsc, out = d_out8.addr);
        {
            let (lk, c) = (LoopKernels::new(&g.catalog), g.rt.compute().unwrap());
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

struct GqaSinkRefInput<'a> {
    q_rot: &'a [f16],
    k_pages: &'a [i8],
    v_pages: &'a [i8],
    k_scales: &'a [f16],
    v_scales: &'a [f16],
    sinks: &'a [f32],
    dims: [usize; 7], // [nh, nkv, hd, m, pos_start, swa_win, ring_cap]
}

fn ref_gqa_sink_expected(inp: &GqaSinkRefInput<'_>) -> Vec<f32> {
    let [nh, nkv, hd, m, pos_start, swa_win, ring_cap] = inp.dims;
    let scale = (hd as f32).sqrt().recip();
    let mut exp = vec![0.0f32; inp.q_rot.len()];
    for qi in 0..m {
        let kv_end = pos_start + qi + 1;
        let kv_begin = if swa_win > 0 {
            kv_end.saturating_sub(swa_win)
        } else {
            0
        };
        for (h, &sink_h) in inp.sinks.iter().enumerate() {
            let (kvh, q_base) = (h / (nh / nkv), (qi * nh + h) * hd);
            let offs: Vec<usize> = (kv_begin..kv_end)
                .map(|t| {
                    let e = if ring_cap > 0 { t % ring_cap } else { t };
                    ((e / 64) * nkv + kvh) * 64 + (e % 64)
                })
                .collect();
            let scores: Vec<f32> = offs
                .iter()
                .map(|&so| {
                    (0..hd)
                        .map(|d| {
                            inp.q_rot[q_base + d].to_f32() * f32::from(inp.k_pages[so * hd + d])
                        })
                        .sum::<f32>()
                        * inp.k_scales[so].to_f32()
                        * scale
                })
                .collect();
            let out_h = softmax_attn_f16(&scores, Some(sink_h), hd, |i, p, acc| {
                let (so, vs) = (offs[i], inp.v_scales[offs[i]].to_f32() * p);
                for (d, a) in acc.iter_mut().enumerate() {
                    *a += f32::from(inp.v_pages[so * hd + d]) * vs;
                }
            });
            exp[q_base..q_base + hd].copy_from_slice(&out_h);
        }
    }
    exp
}

fn run_gqa_learned_sink_case(
    g: &mut GpuTestCtx,
    label: &str,
    (hd, m, pos_start): (usize, usize, usize),
    (swa_win, ring_cap, use_split128): (usize, usize, bool),
) {
    const NH: usize = 8;
    const NKV: usize = 2;
    let num_pages = if ring_cap > 0 {
        ring_cap / 64
    } else {
        (pos_start + m).div_ceil(64)
    };
    let q_rot = f16_vec(m * NH * hd, 5, 0.8);
    let mk_kv = |mul, add| -> Vec<i8> {
        (0..num_pages * NKV * 64 * hd)
            .map(|i| (((i.wrapping_mul(mul).wrapping_add(add)) % 201) as i32 - 100) as i8)
            .collect()
    };
    let mk_sc = |md| -> Vec<f16> {
        (0..num_pages * NKV * 64)
            .map(|i| f16::from_f32(0.01 + (i % md) as f32 * 0.002))
            .collect()
    };
    let ((k_pages, v_pages), (k_scales, v_scales)) =
        ((mk_kv(37, 11), mk_kv(53, 7)), (mk_sc(13), mk_sc(11)));
    let sinks: Vec<f32> = (0..NH).map(|h| -0.5 + h as f32 * 0.25).collect();
    let d_out = g.alloc(q_rot.len() * 2);
    let (d_q, d_kp, d_ks, d_vp, d_vs, d_pt, d_sk) = (
        g.up(&q_rot),
        g.up(&k_pages),
        g.up(&k_scales),
        g.up(&v_pages),
        g.up(&v_scales),
        g.up(&(0..num_pages as i32).collect::<Vec<_>>()),
        g.up(&sinks),
    );
    let d_sc = use_split128.then(|| {
        g.alloc(AttnKernels::gqa_decode_128_split_scratch_bytes(1, NH))
            .addr
    });
    let attn = AttnKernels::new(&g.catalog);
    if m > 1 {
        let p = pod!(GqaXmxPrefill128Params;
            q_rot = d_q, k_pages = d_kp, k_scales = d_ks, v_pages = d_vp, v_scales = d_vs,
            page_table = d_pt, sinks = d_sk, attn_out = d_out.addr, m = m as i32,
            pos_start = pos_start as i32, n_heads = NH as i32, n_kv_heads = NKV as i32,
            q_dim = (NH * hd) as i32, swa_window = swa_win as i32, swa_ring_cap = ring_cap as i32);
        attn.gqa_xmx_prefill_128(g.rt.compute().unwrap(), &p, KvQuantMode::Q8_0, None, &[])
            .unwrap();
    } else {
        let p = pod!(GqaFlashDecodeParams;
            q_rot = d_q, k_pages = d_kp, k_scales = d_ks, v_pages = d_vp, v_scales = d_vs,
            page_table = d_pt, sinks = d_sk, attn_out = d_out.addr, m = 1,
            pos_start_imm = pos_start as i32, n_heads = NH as i32, n_kv_heads = NKV as i32,
            q_dim = (NH * hd) as i32, swa_window = swa_win as i32, swa_ring_cap = ring_cap as i32);
        if let Some(sc_addr) = d_sc {
            attn.gqa_decode_128_split(
                g.rt.compute().unwrap(),
                &p,
                sc_addr,
                KvQuantMode::Q8_0,
                None,
                &[],
            )
            .unwrap();
        } else {
            attn.gqa_flash_decoding(g.rt.compute().unwrap(), &p, KvQuantMode::Q8_0, None, &[])
                .unwrap();
        }
    }
    let exp = ref_gqa_sink_expected(&GqaSinkRefInput {
        q_rot: &q_rot,
        k_pages: &k_pages,
        v_pages: &v_pages,
        k_scales: &k_scales,
        v_scales: &v_scales,
        sinks: &sinks,
        dims: [NH, NKV, hd, m, pos_start, swa_win, ring_cap],
    });
    g.sync_assert_f16(&format!("GQA{hd} {label}"), d_out, &exp, 5e-3, 0.9999);
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_a770_gqa64_sink_xmx_prefill_parity() {
    let mut g = GpuTestCtx::new();
    run_gqa_learned_sink_case(&mut g, "prefill full causal", (64, 75, 13), (0, 0, false));
    run_gqa_learned_sink_case(&mut g, "prefill SWA ring", (64, 90, 200), (128, 256, false));
    run_gqa_learned_sink_case(&mut g, "decode split1", (64, 1, 19), (0, 0, false));
    run_gqa_learned_sink_case(
        &mut g,
        "decode split16 SWA ring",
        (64, 1, 300),
        (128, 256, false),
    );
    run_gqa_learned_sink_case(
        &mut g,
        "decode split32 sink parity",
        (128, 1, 512),
        (0, 0, true),
    );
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
        let (d_qk, d_kvb, kv_total, scale) = (
            d_nope + ROPE,
            d_nope + d_v,
            pos_start + M,
            ((d_nope + ROPE) as f32).sqrt().recip(),
        );
        let (q_b, kv_b_all, k_pe) = (
            f16_vec(M * NH * d_qk, 13, 0.5),
            f16_vec(kv_total * NH * d_kvb, 29, 0.5),
            f16_vec(kv_total * ROPE, 47, 0.5),
        );
        let (d_qb, d_kpe, a_kvb) = (g.up(&q_b), g.up(&k_pe), g.alloc(slab_kv * NH * d_kvb * 2));
        let (d_so, d_oh, (d_sm, d_sl)) = (
            g.alloc(M * NH * d_v * 4).addr,
            g.alloc(M * NH * d_v * 2),
            g.alloc_pair(M * NH * 4),
        );

        let mut kv_start = 0usize;
        while kv_start < kv_total {
            let slab_len = (kv_total - kv_start).min(slab_kv);
            g.write(
                a_kvb,
                &kv_b_all[kv_start * NH * d_kvb..(kv_start + slab_len) * NH * d_kvb],
            );
            let p = pod!(MlaFlashPrefillParams;
                q_b = d_qb, kv_b = a_kvb.addr, k_pe_f16 = d_kpe, state_o = d_so, state_m = d_sm.addr,
                state_l = d_sl.addr, out = d_oh.addr, m = M as i32, pos_start = pos_start as i32,
                n_heads = NH as i32, d_nope = d_nope as i32, kv_slab_start = kv_start as i32,
                slab_len = slab_len as i32, is_last_slab = i32::from(kv_start + slab_len >= kv_total), softmax_scale = scale);
            MlaKernels::new(&g.catalog)
                .unabsorbed_flash_prefill_slab(g.rt.compute().unwrap(), &p, d_v as i32, None, &[])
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
                exp[(qi * NH + h) * d_v..(qi * NH + h + 1) * d_v].copy_from_slice(&out_h);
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
        let (d_qk, scale) = (d_nope + ROPE, ((d_nope + ROPE) as f32).sqrt().recip());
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
        let (d_out, d_po, (d_pm, d_pl)) = (
            g.alloc(nh * LORA * 2),
            g.alloc(nh * (num_splits as usize) * LORA * 4).addr,
            g.alloc_pair(nh * (num_splits as usize) * 4),
        );
        let p = pod!(MlaAbsorbedDecodeParams;
            q_abs = g.up(&q_abs), q_b = g.up(&q_b), c_kv_i8 = g.up(&c_kv_i8), c_kv_sc = g.up(&c_kv_sc),
            k_pe_f16 = g.up(&k_pe), o_latent = d_out.addr, part_o = d_po, part_m = d_pm.addr,
            part_l = d_pl.addr, n_heads = nh as i32, pos_start = (kv_len - 1) as i32,
            num_splits = num_splits, d_nope = d_nope as i32, softmax_scale = scale);
        MlaKernels::new(&g.catalog)
            .absorbed_decode(g.rt.compute().unwrap(), &p, 1, None, &[])
            .unwrap();
        let mut exp = vec![0.0f32; nh * LORA];
        for h in 0..nh {
            let scores: Vec<f32> = (0..kv_len)
                .map(|t| {
                    let rope: f32 = (0..ROPE)
                        .map(|d| q_b[h * d_qk + d_nope + d].to_f32() * k_pe[t * ROPE + d].to_f32())
                        .sum();
                    let lat: f32 = (0..LORA)
                        .map(|d| {
                            q_abs[h * LORA + d].to_f32()
                                * f32::from(c_kv_i8[t * LORA + d] as i8)
                                * c_kv_sc[t * GRPS + d / 32].to_f32()
                        })
                        .sum();
                    (rope + lat) * scale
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
        let (d_logits, (d_ids_r, d_ids_m1), (d_wts_r, d_wts_m1)) = (
            g.alloc(num_experts * 4).addr,
            g.alloc_pair(top_k * 4),
            g.alloc_pair(top_k * 4),
        );
        let base = pod!(MlaRouterNoAuxTcParams;
            x = g.up(&f16_vec(hidden, 7, 0.9)), gate_w = g.up(&f16_vec(num_experts * hidden, 29, 0.15)),
            e_bias = g.up(&f32_vec(num_experts, 53, 0.25, 0.0)), out_ids = d_ids_r.addr, out_wts = d_wts_r.addr,
            m = 1, hidden = hidden as i32, num_experts = num_experts as i32, top_k = top_k as i32,
            n_group = n_group as i32, topk_group = topk_group as i32, norm_topk_prob = 1, routed_scaling_factor = 1.8);
        let m1_args =
            pod!(MlaRouterNoAuxTcParams; ..base; out_ids = d_ids_m1.addr, out_wts = d_wts_m1.addr);
        {
            let (mla, c) = (MlaKernels::new(&g.catalog), g.rt.compute().unwrap());
            mla.router_noaux_tc(c, &base, None, &[]).unwrap();
            mla.router_noaux_tc_m1(c, &m1_args, d_logits, None, &[])
                .unwrap();
        }
        g.sync();
        assert!(
            g.download::<i32>(d_ids_r, top_k) == g.download::<i32>(d_ids_m1, top_k)
                && cosine_sim_f32(
                    &g.download::<f32>(d_wts_r, top_k),
                    &g.download::<f32>(d_wts_m1, top_k)
                ) >= 0.999999,
            "{label} router M1 mismatch"
        );
    }
    g.finish();
}

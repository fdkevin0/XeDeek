//! Live Intel Arc A770 schema, launch smoke, and bit-exact parity tests for `xedeek-gpu` kernels.

#[path = "../../xedeek-gpu/tests/a770_live_zebin/harness.rs"]
mod harness;

use std::time::Instant;

use half::f16;
use harness::{
    assert_rows_match_single, f16_vec, f32_vec, interleave_w4_gate_up_tiles, moe_down_reduce_args,
    paged_kv, pod, quantize_pack_q8_g128, quantize_pack_w4a16_g128, router_s1_params,
    router_s2_meta_params, router_s2_params, silu, GpuTestCtx, MoeBank, MoeGrp, SparseKvFixture,
};
use xedeek_core::arch::{EngineRoute, ModelPlan};
use xedeek_core::quant::w4a16::ref_gemm_w4a16_g128;
use xedeek_core::rope::build_rope_cos_sin_f16;
use xedeek_core::{ModelConfig, ModelFamily};
use xedeek_engine::compiled::{CompiledProgram, FusedOp, LowerConfig, WsSlot};
use xedeek_engine::state::StateLayout;
use xedeek_gpu::{
    AttnGateType, AttnKernels, CommandListGraph, CommandQueue, ComputeSink, DeviceBuffer,
    GdnChunkedPrefillParams, GdnKernels, Gqa256Params, Gqa64SinkKernels, Gqa64SinkParams,
    KvQuantMode, MiscKernels, MoeKernels, MutableKernelArgUpdate, PinnedHostBuffer,
    QkvBiasRopeKvwrite64Params, QsaIndexerPrepQkParams, QsaIndexerScoreTopkParams,
    RealPleGateConvAddParams, TypedQ8LinearArgs, TypedResidual, W4a16Kernels,
};

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn kernels_ext_a770_smoke() {
    // Launch-smoke only the 6 wrappers not already exercised by dedicated live parity tests.
    let mut g = GpuTestCtx::new();
    let [pa, pb, pc] = [16 << 20, 16 << 20, 4 << 20].map(|n| g.alloc_zeroed(n).addr);
    let (misc, gdn, attn, moe, sink) = (
        MiscKernels::new(&g.catalog),
        GdnKernels::new(&g.catalog),
        AttnKernels::new(&g.catalog),
        MoeKernels::new(&g.catalog),
        g.rt.compute().unwrap(),
    );
    misc.hc_input_mix(sink, pa, pb, pc, 2560, 1, Some(pb), Some(pa))
        .unwrap();
    misc.hc_dual_block_inject_with_residual(
        sink,
        pa,
        pb,
        pc,
        Some(pb),
        Some(pc),
        pa,
        2560,
        1,
        Some(pb),
    )
    .unwrap();
    let ple = pod!(RealPleGateConvAddParams;
        ple_key = pa, ple_val = pb, x_hc_inout = pb, norm_key_w = pc, norm_query_w = pc,
        norm_conv_w = pc, conv_w = pc, conv_hist = pc, hidden = 2560, eps = 1e-6);
    misc.real_ple_gate_conv_add(sink, &ple, 0).unwrap();
    let gdn_p = pod!(GdnChunkedPrefillParams;
        qkv_conv = pa, z = pb, a = pc, b = pc, a_log = pb, dt_bias = pb, norm_w = pb,
        rec_state = pb, out = pb, m = 32, num_v_heads = 32, eps = 1e-6, q_scale = 128.0_f32.sqrt().recip());
    gdn.gdn_chunked_prefill(sink, &gdn_p, 16, AttnGateType::Sigmoid)
        .unwrap();
    let gqa_p = pod!(Gqa256Params;
        q_rot = pa, attn_gate = pb, k_pages = pb, k_scales = pc, v_pages = pb, v_scales = pc,
        page_table = pc, out = pc, m = 16, n_heads = 24, n_kv_heads = 2);
    attn.gqa_prefill_256(sink, &gqa_p, AttnGateType::Sigmoid, KvQuantMode::Q8_0)
        .unwrap();
    for (w3, m, k, ng, h, inter) in [
        (true, 4, 10, 4, 2560, 640),
        (true, 32, 10, 160, 2560, 640),
        (false, 4, 4, 4, 256, 128),
        (false, 32, 4, 160, 256, 128),
    ] {
        let p = MoeBank(pb, pc, 0).grp_dn(pa, MoeGrp([pc; 5], ng, 0), pc, (h, inter));
        moe.moe_down_grouped_accum(
            sink,
            w3,
            &p,
            &moe_down_reduce_args(pc, (pc, pb), pc, (m, k, h), None),
        )
        .unwrap();
    }
    g.sync();
    g.finish();
}

#[expect(
    clippy::too_many_lines,
    reason = "existing long integration test function"
)]
fn check_sparse_decode_zero_ulp(
    g: &mut GpuTestCtx,
    counts: &[i32],
    usm_cap: Option<usize>,
    gate: AttnGateType,
) {
    const NH: usize = 24;
    const NKV: usize = 2;
    const Q_DIM: usize = NH * 256;
    const MAX_P: usize = 80;
    const DENSE_P: usize = 32;
    const STRIDE: usize = 2048;
    const PB: usize = NKV * 64 * 256;
    const SB: usize = NKV * 64 * 2;

    let m = counts.len();
    let pt = (0..MAX_P)
        .map(|i| {
            if i < 32 {
                i as i32
            } else {
                (32 + ((i - 32) * 13 + 5) % (MAX_P - 32)) as i32
            }
        })
        .collect();
    let kv = SparseKvFixture::build(MAX_P, NKV, pt);
    let (q, g_in) = SparseKvFixture::mk_q_gate(m, NH);
    let mut slots = vec![0i32; m * STRIDE];
    for (r, &cnt) in counts.iter().enumerate() {
        for j in 0..(cnt as usize) {
            slots[r * STRIDE + j] = match usm_cap {
                None => (2048 + ((r * 73 + j * 11) % 3000)) as i32,
                Some(cap) => match (j, cap > 0) {
                    (0, true) => (cap - 1) as i32,
                    (1, _) => cap as i32,
                    (_, true) if j % 2 == 0 => ((r * 73 + j * 11) % cap) as i32,
                    _ => (2048 + ((r * 73 + j * 11) % 3000)) as i32,
                },
            };
        }
    }
    let mut cnts = [0i32; 16];
    cnts[..m].copy_from_slice(counts);
    let (d_q, d_gate, d_slots, d_cnts) = (g.up(&q), g.up(&g_in), g.up(&slots), g.up(&cnts));
    let (d_out_sp, d_out_ref) = g.alloc_pair(m * Q_DIM * 2);
    let ga = if gate == AttnGateType::None {
        0
    } else {
        d_gate
    };
    let dims = (m, NH, NKV, STRIDE);

    let (kv_ref, pt_ref) = if let Some(cap) = usm_cap {
        let ([kk, kvb, ks, vs], pt_v) = kv.upload_vram(g, Some((cap / 64).max(1)));
        let pt_h = g.up(&kv.pt);
        // Poison [0..cap) in Host USM so accidental Host USM reads for VRAM slots fail.
        let (_hk, _hpt, mut pkv_h) = kv.pin_host(g, cap / 64);
        pkv_h.page_table = pt_h;
        let pkv_v = paged_kv(kk.addr, ks.addr, kvb.addr, vs.addr, pt_v.addr);
        let p = SparseKvFixture::usm_params(
            pkv_v,
            pkv_h,
            (d_q, ga, d_out_sp.addr),
            (d_slots, d_cnts),
            dims,
            cap,
        );
        AttnKernels::new(&g.catalog)
            .gqa_usm_sparse_decode_256(
                g.rt.compute().unwrap(),
                &p,
                gate,
                KvQuantMode::Q8_0,
                None,
                &[],
            )
            .unwrap();
        g.sync();
        (
            [DENSE_P * PB, DENSE_P * PB, DENSE_P * SB, DENSE_P * SB].map(|b| g.alloc(b)),
            g.up(&(0..DENSE_P as i32).collect::<Vec<_>>()),
        )
    } else {
        let (bufs, pt_d) = kv.upload_vram(g, None);
        let pkv = paged_kv(
            bufs[0].addr,
            bufs[2].addr,
            bufs[1].addr,
            bufs[3].addr,
            pt_d.addr,
        );
        let p =
            SparseKvFixture::sparse_params(pkv, (d_q, ga, d_out_sp.addr), (d_slots, d_cnts), dims);
        AttnKernels::new(&g.catalog)
            .gqa_sparse_decode_256(
                g.rt.compute().unwrap(),
                &p,
                gate,
                KvQuantMode::Q8_0,
                None,
                &[],
            )
            .unwrap();
        g.sync();
        (bufs, pt_d.addr)
    };

    let mut h_dense = [DENSE_P * PB, DENSE_P * PB, DENSE_P * SB, DENSE_P * SB]
        .map(|b| PinnedHostBuffer::alloc_aligned(&g.ctx, b).unwrap());
    for (r, &cnt) in counts.iter().enumerate() {
        kv.pack_dense_row(
            &slots[r * STRIDE..r * STRIDE + (cnt as usize)],
            &mut h_dense,
        );
        let np = (cnt as usize).div_ceil(64);
        for ((&dst, src), len) in
            kv_ref
                .iter()
                .zip(&h_dense)
                .zip([np * PB, np * PB, np * SB, np * SB])
        {
            g.copy_h2d_pinned(dst, src, len);
        }
        let off = (r * Q_DIM * 2) as u64;
        let p = pod!(Gqa256Params;
            q_rot = d_q + off, attn_gate = if gate == AttnGateType::None { 0 } else { d_gate + off },
            k_pages = kv_ref[0].addr, k_scales = kv_ref[2].addr, v_pages = kv_ref[1].addr,
            v_scales = kv_ref[3].addr, page_table = pt_ref, out = d_out_ref.addr + off,
            m = 1, pos_start_imm = cnt - 1, n_heads = NH as i32, n_kv_heads = NKV as i32);
        AttnKernels::new(&g.catalog)
            .gqa_decode_256(
                g.rt.compute().unwrap(),
                &p,
                gate,
                KvQuantMode::Q8_0,
                None,
                &[],
            )
            .unwrap();
        g.sync();
    }
    g.assert_bit_exact_bytes(
        &format!("sparse m={m} cap={usm_cap:?} gate={gate:?}"),
        &[("out", d_out_sp, d_out_ref, m * Q_DIM * 2)],
    );
}

fn run_sparse_cases(cases: &[(&[i32], Option<usize>, AttnGateType)]) {
    let mut g = GpuTestCtx::new();
    for &(counts, cap, gate) in cases {
        check_sparse_decode_zero_ulp(&mut g, counts, cap, gate);
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn gqa_sparse_decode_256_zero_ulp_parity() {
    run_sparse_cases(&[
        (&[211], None, AttnGateType::Sigmoid),
        (&[212], None, AttnGateType::Swish),
        (&[213], None, AttnGateType::None),
        (&[201, 204, 211, 213, 214, 217], None, AttnGateType::Sigmoid),
        (
            &[2019, 2027, 2033, 2041, 2045, 2048],
            None,
            AttnGateType::Sigmoid,
        ),
        (&[199, 200, 205, 212, 218, 223], None, AttnGateType::Swish),
        (&[196, 197, 198, 199, 200, 203], None, AttnGateType::None),
    ]);
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn gqa_usm_sparse_decode_256_zero_ulp_parity() {
    run_sparse_cases(&[
        (&[211], Some(2048), AttnGateType::Sigmoid),
        (&[212], Some(2048), AttnGateType::Swish),
        (&[213], Some(2048), AttnGateType::None),
        (
            &[201, 204, 211, 213, 214, 217],
            Some(2048),
            AttnGateType::Sigmoid,
        ),
        (
            &[2019, 2027, 2033, 2041, 2045, 2048],
            Some(2048),
            AttnGateType::Sigmoid,
        ),
        (
            &[199, 200, 205, 212, 218, 223],
            Some(2048),
            AttnGateType::Swish,
        ),
        (&[196, 197, 198, 199, 200, 203], Some(0), AttnGateType::None),
    ]);
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn batched_qsa_indexer_matches_single_row_bit_exact() {
    let mut g = GpuTestCtx::new();
    const COMPRESS: usize = 4;
    const QK_DIM: usize = 5 * 128;
    let scale = 128.0_f32.sqrt().recip();
    for (pos_start, m, budget) in [
        (2049usize, 6usize, 2048usize),
        (2543, 8, 2048),
        (257, 6, 64),
    ] {
        let max_blocks = ((pos_start + m).div_ceil(COMPRESS) + 16).max(8192);
        let hw_vals = [0.7f32, 1.2, 0.9, 1.4];
        let k_init = f32_vec(max_blocks * 128, 5, 1.15, 0.0);
        let (d_qk, d_qn, d_kn) = (
            g.up(&f16_vec(m * QK_DIM, 3, 3.25)),
            g.up(&f32_vec(128, 17, 0.3, 0.9)),
            g.up(&f32_vec(128, 31, 0.2, 1.0)),
        );
        let (d_hw, d_k_ref, d_k_bat) = (g.upload(&hw_vals), g.upload(&k_init), g.upload(&k_init));
        let [d_k_causal, d_q_ref, d_q_bat, d_sc_ref, d_sc_bat, d_idx_ref, d_idx_bat] = [
            m * 512,
            2048,
            m * 2048,
            max_blocks * 4,
            m * max_blocks * 4,
            budget * 4,
            m * budget * 4,
        ]
        .map(|b| g.alloc(b));
        let (d_cnt_ref, d_cnt_bat) = g.alloc_pair(64);
        let bat_prep = pod!(QsaIndexerPrepQkParams;
            qk_f16 = d_qk, q_norm = d_qn, k_norm = d_kn, q_idx_out = d_q_bat.addr, k_idx_cache = d_k_bat.addr,
            k_idx_causal_out = d_k_causal.addr, m = m as i32, pos_start_imm = pos_start as i32, compress = COMPRESS as i32, eps = 1e-6);
        let bat_score = pod!(QsaIndexerScoreTopkParams;
            q_idx = d_q_bat.addr, k_idx = d_k_bat.addr, k_idx_causal = d_k_causal.addr, head_weights = d_hw.addr,
            scores_scratch = d_sc_bat.addr, out_indices = d_idx_bat.addr, out_count = d_cnt_bat.addr,
            m = m as i32, pos_start_imm = pos_start as i32, compress = COMPRESS as i32, budget = budget as i32,
            score_stride = max_blocks as i32, out_stride = budget as i32, use_relu = 1, scale = scale);
        {
            let (attn, sink) = (AttnKernels::new(&g.catalog), g.rt.compute().unwrap());
            attn.qsa_indexer_prep_qk_batched(sink, &bat_prep).unwrap();
            attn.qsa_indexer_score_topk_batched(sink, &bat_score, 0)
                .unwrap();
        }
        g.sync();
        assert_eq!(g.download::<f32>(d_hw, 4), hw_vals, "d_hw overwritten!");
        let (bat_idx, bat_cnts, bat_sc): (Vec<i32>, Vec<i32>, Vec<f32>) = (
            g.download(d_idx_bat, m * budget),
            g.download(d_cnt_bat, m),
            g.download(d_sc_bat, m * max_blocks),
        );
        for r in 0..m {
            let pos_r = pos_start + r;
            let p1 = pod!(QsaIndexerPrepQkParams; ..bat_prep;
                qk_f16 = d_qk + (r * QK_DIM * 2) as u64, q_idx_out = d_q_ref.addr,
                k_idx_cache = d_k_ref.addr, k_idx_causal_out = 0, m = 1, pos_start_imm = pos_r as i32);
            let s1 = pod!(QsaIndexerScoreTopkParams; ..bat_score;
                q_idx = d_q_ref.addr, k_idx = d_k_ref.addr, k_idx_causal = 0, scores_scratch = d_sc_ref.addr,
                out_indices = d_idx_ref.addr, out_count = d_cnt_ref.addr, kv_len_imm = (pos_r + 1) as i32,
                m = 0, pos_start_imm = 0, score_stride = 0, out_stride = 0);
            {
                let (attn, sink) = (AttnKernels::new(&g.catalog), g.rt.compute().unwrap());
                attn.qsa_indexer_prep_qk(sink, &p1).unwrap();
                attn.qsa_indexer_score_topk(sink, &s1, 0).unwrap();
            }
            g.sync();
            let n_bid_r = (pos_r + 1).div_ceil(COMPRESS);
            assert_eq!(
                &bat_sc[r * max_blocks..r * max_blocks + n_bid_r],
                g.download::<f32>(d_sc_ref, n_bid_r).as_slice(),
                "score row {r}"
            );
            let raw_n = g.download::<i32>(d_cnt_ref, 1)[0].clamp(0, budget as i32) as usize;
            let mut exp: Vec<i32> = g.download::<i32>(d_idx_ref, budget)[..raw_n]
                .iter()
                .copied()
                .filter(|&x| x >= 0 && (x as usize) < pos_r)
                .take(budget - 1)
                .collect();
            exp.push(pos_r as i32);
            assert_eq!(
                &bat_idx[r * budget..r * budget + (bat_cnts[r] as usize)],
                exp.as_slice(),
                "idx row {r}"
            );
        }
        g.assert_bit_exact_bytes(
            "qsa_indexer",
            &[("k_idx_cache", d_k_bat, d_k_ref, max_blocks * 128 * 4)],
        );
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn inkling_w4_grouped_and_xmx_use_raw_gate_for_sigmoid() {
    let mut g = GpuTestCtx::new();
    const HIDDEN: usize = 256;
    const INTER: usize = 64;
    // Signed W4 -1 and +1 with scale 1/32 and all-ones input give gate=-8 and up=8.
    let sc0 = [f16::from_f32(1.0 / 32.0).to_bits(); INTER * HIDDEN / 128];
    let (qw, sc) = interleave_w4_gate_up_tiles(
        &[0x7777_7777; INTER * HIDDEN / 8],
        &sc0,
        &[0x9999_9999; INTER * HIDDEN / 8],
        &sc0,
        INTER,
        HIDDEN,
    );
    let (x, w) = (
        g.up(&[f16::ONE; 2 * HIDDEN]),
        MoeBank(g.up(&qw), g.up(&sc), 0),
    );
    let mut counts = [0i32; 129];
    counts[0] = 2;
    let (slots, counts, ids) = (
        g.up(&[0i32; 129]),
        g.up(&counts),
        g.up(&[0i32, 1, 0, 0, 0, 0, 0, 0]),
    );
    for groups in [1i32, 129] {
        let out = g.upload(&[f16::NAN; 2 * INTER]);
        let p = w.grp_gu(
            x,
            MoeGrp([slots, counts, ids, ids, 0], groups, 0),
            out.addr,
            (INTER, HIDDEN),
            (4.0, 25.0),
        );
        MoeKernels::new(&g.catalog)
            .moe_gate_up_swiglu_grouped(g.rt.compute().unwrap(), false, &p)
            .unwrap();
        g.sync();
        let vals = g.download_f16(out, 2 * INTER);
        // Inkling's cap(g) * sigmoid(g) * cap(u) rounds to -0.01001 in FP16.
        assert!(
            vals.iter().all(|&v| (v + 0.010_006).abs() < 0.000_02),
            "groups={groups}, first={}",
            vals[0]
        );
    }
    g.finish();
}

/// Regression test for the oneAPI 2026.2.1 IGC PHI-copy WAR clobber in
/// `launch_moe_gate_up_swiglu_grouped_impl<1, false>` (`SPLIT_K=1, BN=4`).
#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn moe_w4a16_gate_up_swiglu_grouped_splitk1_bn4_matches_scalar_ref() {
    let mut g = GpuTestCtx::new();
    const HIDDEN: usize = 256; // num_kg = 2 -> SPLIT_K = 1
    const INTER: usize = 128;
    const M: usize = 5;
    let (tok_ids, pair_ids) = ([1i32, 4, 0, 3], [2i32, 0, 3, 1]);
    let x_f16: Vec<u16> = (0..M * HIDDEN)
        .map(|i| f16::from_f32((((i * 37 + 11) % 61) as f32 - 30.0) * 0.04).to_bits())
        .collect();
    // Negatively- vs positively-biased gate/up weights expose any gate/up register clobber.
    let w_gate: Vec<f32> = (0..INTER * HIDDEN)
        .map(|i| (((i * 29 + 7) % 43) as f32 - 25.0) * 0.008)
        .collect();
    let w_up: Vec<f32> = (0..INTER * HIDDEN)
        .map(|i| (((i * 53 + 19) % 47) as f32 - 19.0) * 0.008)
        .collect();
    let (g_qw, g_sc) = quantize_pack_w4a16_g128(&w_gate, INTER, HIDDEN);
    let (u_qw, u_sc) = quantize_pack_w4a16_g128(&w_up, INTER, HIDDEN);
    let (gu_qw, gu_sc) = interleave_w4_gate_up_tiles(&g_qw, &g_sc, &u_qw, &u_sc, INTER, HIDDEN);
    let ref_gate = ref_gemm_w4a16_g128(&x_f16, &g_qw, &g_sc, M, INTER, HIDDEN).unwrap();
    let ref_up = ref_gemm_w4a16_g128(&x_f16, &u_qw, &u_sc, M, INTER, HIDDEN).unwrap();

    let (x, w) = (g.up(&x_f16), MoeBank(g.up(&gu_qw), g.up(&gu_sc), 0));
    let grp = MoeGrp(
        [
            g.up(&[0i32]),
            g.up(&[4i32]),
            g.up(&[1i32, 4, 0, 3, 0, 0, 0, 0]),
            g.up(&[2i32, 0, 3, 1, 0, 0, 0, 0]),
            0,
        ],
        1,
        0,
    );
    let d_out = g.upload(&vec![f16::NAN; 4 * INTER]);
    let p = w.grp_gu(x, grp, d_out.addr, (INTER, HIDDEN), (0.0, 0.0));
    MoeKernels::new(&g.catalog)
        .moe_gate_up_swiglu_grouped(g.rt.compute().unwrap(), false, &p)
        .unwrap();
    g.sync();
    let out_f32 = g.download_f16(d_out, 4 * INTER);
    for r in 0..4 {
        let (pid, tid) = (pair_ids[r] as usize, tok_ids[r] as usize);
        let err = out_f32[pid * INTER..(pid + 1) * INTER]
            .iter()
            .zip(
                ref_gate[tid * INTER..(tid + 1) * INTER]
                    .iter()
                    .zip(&ref_up[tid * INTER..(tid + 1) * INTER]),
            )
            .map(|(&got, (&gv, &uv))| (got - silu(gv) * uv).abs())
            .fold(0.0f32, f32::max);
        assert!(
            err < 0.01,
            "W4A16 grouped SPLIT_K=1 BN=4 r={r} mismatch: {err}"
        );
    }
    g.finish();
}

/// Regression test proving FP32 `q8_lm_head` + `gpu_argmax_f32_{single,2stage}` preserves a
/// sub-FP16-ULP logit margin where FP16 logits tie and flip argmax to the lower token ID.
#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn q8_lm_head_fp32_breaks_sub_fp16_ulp_margin_without_lower_id_tie() {
    let mut g = GpuTestCtx::new();
    const VOCAB: usize = 256;
    const HIDDEN: usize = 128;
    const SCALE: f32 = 1.0 / 2048.0;
    const LARGE_VOCAB: usize = 32_781;

    let mut w_f32 = vec![0.0f32; VOCAB * HIDDEN];
    for (row, tail) in [(49usize, 57.0f32), (185, 59.0)] {
        w_f32[row * HIDDEN..row * HIDDEN + 67].fill(127.0 * SCALE);
        w_f32[row * HIDDEN + 67] = tail * SCALE;
    }
    let mut large = vec![-1.0f32; LARGE_VOCAB];
    (large[49], large[32_775]) = (8566.0 * SCALE, 8568.0 * SCALE);
    let mut tiny = vec![-2.0f32; 17];
    (tiny[3], tiny[15]) = (8568.0 * SCALE, 8568.0 * SCALE);

    let (qw, sc) = quantize_pack_q8_g128(&w_f32, VOCAB, HIDDEN);
    let (d_x, d_qw, d_sc) = (g.upload(&[f16::ONE; HIDDEN]), g.upload(&qw), g.upload(&sc));
    let (d_large, d_tiny) = (g.up(&large), g.up(&tiny));
    let (d_log16, d_log32) = (g.alloc(VOCAB * 2), g.alloc(VOCAB * 4));
    let [d_t16, d_t32, d_t2s, d_ttiny] = [64; 4].map(|b| g.alloc(b));
    let (d_sv, d_si) = g.alloc_pair(2048);

    g.launch_q8_linear(d_x, d_qw, d_sc, d_log16, None, false, 1, VOCAB, HIDDEN);
    g.launch_argmax_f16_single(d_log16, d_t16, VOCAB);
    {
        let (sink, misc) = (g.rt.compute().unwrap(), MiscKernels::new(&g.catalog));
        W4a16Kernels::new(&g.catalog)
            .q8_lm_head(
                sink,
                d_x.addr,
                d_qw.addr,
                d_sc.addr,
                d_log32.addr,
                1,
                VOCAB as i32,
                HIDDEN as i32,
            )
            .unwrap();
        misc.gpu_argmax_f32_single(
            sink,
            d_log32.addr,
            d_t32.addr,
            None,
            1,
            VOCAB as i32,
            None,
            &[],
        )
        .unwrap();
        misc.gpu_argmax_f32_2stage(
            sink,
            d_large,
            d_t2s.addr,
            None,
            d_sv.addr,
            d_si.addr,
            1,
            LARGE_VOCAB as i32,
            None,
            &[],
        )
        .unwrap();
        misc.gpu_argmax_f32_single(sink, d_tiny, d_ttiny.addr, None, 1, 17, None, &[])
            .unwrap();
    }
    g.sync();
    let (f16_log, f32_log): (Vec<u16>, Vec<f32>) =
        (g.download(d_log16, VOCAB), g.download(d_log32, VOCAB));
    let tied = f16::from_f32(8568.0 * SCALE).to_bits();
    assert_eq!(
        (f16_log[49], f16_log[185], g.download::<i32>(d_t16, 1)[0]),
        (tied, tied, 49)
    );
    assert_eq!(
        (f32_log[49], f32_log[185]),
        (8566.0 * SCALE, 8568.0 * SCALE)
    );
    assert_eq!(
        (
            g.download::<i32>(d_t32, 1)[0],
            g.download::<i32>(d_t2s, 1)[0],
            g.download::<i32>(d_ttiny, 1)[0]
        ),
        (185, 32_775, 3)
    );
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn qwen4_verify_router_matches_the_single_token_kernel() {
    let mut g = GpuTestCtx::new();
    const H: usize = 2048;
    const E: usize = 256;
    const I: usize = 512;
    let (x, router) = (
        g.up(&f16_vec(H, 17, 1.0).repeat(4)),
        g.up(&f16_vec(E * H, 101, 0.002)),
    );
    let (gate, post) = (
        g.up(&f16_vec(H, 67, 0.1)),
        g.up(&[0.2f32, 0.6, 0.8, 0.5].repeat(4)),
    );
    let (qw, sc) = quantize_pack_w4a16_g128(&f32_vec(2 * I * H, 509, 0.35, 0.0), 2 * I, H);
    let (d_qw, d_sc, slots, meta) = (
        g.up(&qw),
        g.up(&sc),
        g.up(&[-1i16; E]),
        g.alloc(16 * 1024).addr,
    );
    let [logits, ids, wts, shared, mid] = [4 * E, 32, 32, 16, 2 * I].map(|row| g.alloc(4 * row));
    let gu = router_s1_params((0, 0, 0, 0), (d_qw, d_sc, mid.addr), 0, (0, 0, I));
    let s2 = router_s2_params(
        (x, logits.addr),
        (ids.addr, wts.addr, 0),
        (gate, post, shared.addr),
        (0, 0, 0),
        (E, H, 8, 0),
        false,
    );
    let s2m = router_s2_meta_params(
        (x, logits.addr),
        (ids.addr, wts.addr, 0),
        (gate, post, shared.addr),
        (slots, meta),
        (E, H, 8, 0),
        false,
    );
    let run_hot = |g: &mut GpuTestCtx, m: i32| {
        MoeKernels::new(&g.catalog)
            .moe_router_512_topk_with_hot_pack(
                g.rt.compute().unwrap(),
                router,
                None,
                &s2,
                m,
                Some(&gu),
            )
            .unwrap();
        g.sync();
    };
    run_hot(&mut g, 1);
    let outs = [
        (mid, 2 * I, "shared GU"),
        (logits, 4 * E, "router logits"),
        (shared, 16, "shared post"),
        (ids, 32, "expert IDs"),
        (wts, 32, "routing weights"),
    ];
    let refs = outs.map(|(buf, len, _)| g.download_bytes(buf, len));
    let verify = |g: &mut GpuTestCtx, m: usize| {
        for (i, &(buf, len, label)) in outs.iter().enumerate() {
            assert_rows_match_single(
                &format!("{label} M={m}"),
                &refs[i],
                &g.download_bytes(buf, m * len),
            );
        }
    };
    for m in [2usize, 3, 4] {
        MoeKernels::new(&g.catalog)
            .moe_router_512_topk_mb_with_batch_meta(
                g.rt.compute().unwrap(),
                router,
                None,
                &s2m,
                m as i32,
                Some(&gu),
            )
            .unwrap();
        g.sync();
        verify(&mut g, m);
        run_hot(&mut g, m as i32);
        verify(&mut g, m);
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn qwen4_shared_gu_preserves_small_terms_across_verify_rows() {
    let mut g = GpuTestCtx::new();
    const H: usize = 2048;
    const I: usize = 16;
    // Adjacent groups would round -128 + 2^-19 to -128 before cancellation.
    let mut row = vec![f16::ZERO; H];
    (row[0], row[256], row[384]) = (
        f16::from_f32(128.0),
        f16::from_f32(-128.0),
        f16::from_f32(2f32.powi(-19)),
    );
    let mut up = vec![0.0f32; H];
    up[..2].copy_from_slice(&[1.0, 7.0]);
    let mut gate = up.clone();
    gate[256..258].copy_from_slice(&[1.0, 7.0]);
    gate[384..386].copy_from_slice(&[1.0, 7.0]);
    let (qw, sc) = quantize_pack_w4a16_g128(&[gate.repeat(I), up.repeat(I)].concat(), 2 * I, H);
    let (d_qw, d_sc, d_x, d_out) = (
        g.up(&qw),
        g.up(&sc),
        g.up(&row.repeat(4)),
        g.alloc(4 * I * 2),
    );
    for m in 1..=4usize {
        W4a16Kernels::new(&g.catalog)
            .fused_w4a16_gate_up_silu(
                g.rt.compute().unwrap(),
                d_x,
                d_qw,
                d_sc,
                d_out.addr,
                m as i32,
                I as i32,
                H as i32,
            )
            .unwrap();
        g.sync();
        assert_eq!(
            g.download::<u16>(d_out, m * I),
            [0x0800u16; I].repeat(m),
            "M={m}"
        );
    }
    g.finish();
}

struct GraphBenchBufs {
    d_in_a: DeviceBuffer,
    d_in_b: DeviceBuffer,
    d_res: DeviceBuffer,
    d_norm: DeviceBuffer,
    d_qkv: DeviceBuffer,
    d_q_rot: DeviceBuffer,
    d_attn_out: DeviceBuffer,
    d_mlp_out: DeviceBuffer,
    d_norm_w: DeviceBuffer,
    d_qkv_qw: DeviceBuffer,
    d_qkv_sc: DeviceBuffer,
    d_o_qw: DeviceBuffer,
    d_o_sc: DeviceBuffer,
    d_sinks: DeviceBuffer,
    d_rope_cos: DeviceBuffer,
    d_rope_sin: DeviceBuffer,
    d_pt: DeviceBuffer,
    d_k_pages: DeviceBuffer,
    d_k_scales: DeviceBuffer,
    d_v_pages: DeviceBuffer,
    d_v_scales: DeviceBuffer,
    h_stage: PinnedHostBuffer,
}

fn upload_dev_bytes(
    ctx: &xedeek_gpu::L0Context,
    list: &mut xedeek_gpu::ImmediateList,
    bytes: &[u8],
) -> DeviceBuffer {
    let mut d = DeviceBuffer::alloc_aligned(ctx, bytes.len().max(64)).unwrap();
    let mut h = PinnedHostBuffer::alloc_aligned(ctx, bytes.len().max(64)).unwrap();
    h.write_bytes(bytes).unwrap();
    list.copy_h2d(&mut d, &h, bytes.len(), None, &[]).unwrap();
    list.synchronize().unwrap();
    d
}

fn build_graph_bench_program() -> (ModelConfig, ModelPlan, CompiledProgram) {
    let mut cfg = ModelConfig {
        family: ModelFamily::GptOssMoe,
        num_hidden_layers: 24,
        hidden_size: 256,
        intermediate_size: 256,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 64,
        vocab_size: 1024,
        active_lm_head_vocab: 1024,
        max_position_embeddings: 128,
        rms_norm_eps: 1e-5,
        ..Default::default()
    };
    cfg.mixer.swa_window_size = 64;
    cfg.mixer.global_attn_stride = 2;
    cfg.mixer.attn_sinks = true;
    cfg.moe.num_experts = 8;
    cfg.moe.num_experts_per_tok = 2;
    cfg.moe.moe_intermediate_size = 256;
    cfg.moe.swiglu_limit = 7.0;
    let plan = ModelPlan::from_config(&cfg).unwrap();
    assert_eq!(plan.route(), EngineRoute::Compiled);
    let program = CompiledProgram::compile(
        &plan,
        &LowerConfig {
            pad_k: 256,
            swa_ring_cap: 64,
            kv_quant: KvQuantMode::Q8_0,
            use_gpt_oss_swiglu: true,
        },
    )
    .unwrap();
    (cfg, plan, program)
}

fn alloc_graph_bench_bufs(g: &mut GpuTestCtx, cfg: &ModelConfig) -> GraphBenchBufs {
    const H: usize = 256;
    const Q_DIM: usize = 256;
    const QKV_DIM: usize = 512;
    const MAX_CTX: usize = 128;
    let ctx = &g.ctx;
    let list = g.rt.compute().unwrap();
    let in_a = f16_vec(H, 11, 0.25);
    let in_b = f16_vec(H, 29, 0.35);
    let norm_w = vec![1.0f32; H];
    let (qkv_qw, qkv_sc) = quantize_pack_q8_g128(&f32_vec(QKV_DIM * H, 101, 0.05, 0.0), QKV_DIM, H);
    let (o_qw, o_sc) = quantize_pack_q8_g128(&f32_vec(H * Q_DIM, 202, 0.05, 0.0), H, Q_DIM);
    let (rc, rs) = build_rope_cos_sin_f16(MAX_CTX, 64, cfg.rope_theta, None);
    let pt: Vec<i32> = (0..2).collect();
    let sinks = vec![0.0f32; 4];
    let alloc = |n: usize| DeviceBuffer::alloc_aligned(ctx, n).unwrap();
    let mut b = GraphBenchBufs {
        d_in_a: upload_dev_bytes(ctx, list, bytemuck::cast_slice(&in_a)),
        d_in_b: upload_dev_bytes(ctx, list, bytemuck::cast_slice(&in_b)),
        d_res: alloc(H * 2),
        d_norm: alloc(H * 2),
        d_qkv: alloc(QKV_DIM * 2),
        d_q_rot: alloc(Q_DIM * 2),
        d_attn_out: alloc(Q_DIM * 2),
        d_mlp_out: alloc(H * 2),
        d_norm_w: upload_dev_bytes(ctx, list, bytemuck::cast_slice(&norm_w)),
        d_qkv_qw: upload_dev_bytes(ctx, list, bytemuck::cast_slice(&qkv_qw)),
        d_qkv_sc: upload_dev_bytes(ctx, list, bytemuck::cast_slice(&qkv_sc)),
        d_o_qw: upload_dev_bytes(ctx, list, bytemuck::cast_slice(&o_qw)),
        d_o_sc: upload_dev_bytes(ctx, list, bytemuck::cast_slice(&o_sc)),
        d_sinks: upload_dev_bytes(ctx, list, bytemuck::cast_slice(&sinks)),
        d_rope_cos: upload_dev_bytes(ctx, list, bytemuck::cast_slice(&rc)),
        d_rope_sin: upload_dev_bytes(ctx, list, bytemuck::cast_slice(&rs)),
        d_pt: upload_dev_bytes(ctx, list, bytemuck::cast_slice(&pt)),
        d_k_pages: alloc(MAX_CTX * 128),
        d_k_scales: alloc(MAX_CTX * 4),
        d_v_pages: alloc(MAX_CTX * 128),
        d_v_scales: alloc(MAX_CTX * 4),
        h_stage: PinnedHostBuffer::alloc_aligned(ctx, H * 2).unwrap(),
    };
    for kv in [
        &mut b.d_k_pages,
        &mut b.d_k_scales,
        &mut b.d_v_pages,
        &mut b.d_v_scales,
    ] {
        list.fill_zero(kv, None, &[]).unwrap();
    }
    list.synchronize().unwrap();
    b
}

#[derive(Clone, Copy)]
enum SpikeDynKind {
    KvWrite { swa_ring_cap: i32 },
    GqaDecode { swa_window: i32, swa_ring_cap: i32 },
}

#[expect(
    clippy::too_many_lines,
    reason = "existing long integration test function"
)]
fn emit_compiled_decode_step_tracked<S: ComputeSink + ?Sized>(
    catalog: &xedeek_gpu::KernelCatalog,
    ops: &[FusedOp],
    b: &mut GraphBenchBufs,
    use_b_input: bool,
    pos: i32,
    sink: &mut S,
    mut dyn_cmds: Option<&mut Vec<(u64, SpikeDynKind)>>,
) {
    let (misc, w4, gqa) = (
        MiscKernels::new(catalog),
        W4a16Kernels::new(catalog),
        Gqa64SinkKernels::new(catalog),
    );
    let src_in = if use_b_input { &b.d_in_b } else { &b.d_in_a };
    let mut first_norm = true;
    for &op in ops {
        match op {
            FusedOp::RmsNorm { dst, .. } => {
                let x_in = if first_norm {
                    first_norm = false;
                    src_in.as_typed_ref::<u16>().unwrap()
                } else {
                    b.d_res.as_typed_ref::<u16>().unwrap()
                };
                let y_out = if dst == WsSlot::Norm {
                    b.d_norm.as_typed_mut::<u16>().unwrap()
                } else {
                    b.d_mlp_out.as_typed_mut::<u16>().unwrap()
                };
                misc.rmsnorm(
                    sink,
                    x_in,
                    b.d_norm_w.as_typed_ref().unwrap(),
                    y_out,
                    1,
                    256,
                    1e-5,
                    None,
                    &[],
                )
                .unwrap();
            }
            FusedOp::FusedQkvRopeKvWrite { swa_ring_cap, .. } => {
                w4.q8_g128_linear_f16(
                    sink,
                    TypedQ8LinearArgs {
                        x: b.d_norm.as_typed_ref().unwrap(),
                        qweight: b.d_qkv_qw.as_typed_ref().unwrap(),
                        scales: b.d_qkv_sc.as_typed_ref().unwrap(),
                        out: b.d_qkv.as_typed_mut().unwrap(),
                        bias: None,
                        residual: TypedResidual::None,
                        m: 1,
                        out_features: 512,
                        in_features: 256,
                    },
                    None,
                    &[],
                )
                .unwrap();
                if let Some(cmds) = dyn_cmds.as_deref_mut() {
                    if let Some(cid) = sink.reserve_mutable_arg_cmd_id().unwrap() {
                        cmds.push((cid, SpikeDynKind::KvWrite { swa_ring_cap }));
                    }
                }
                let p = pod!(QkvBiasRopeKvwrite64Params;
                    qkv = b.d_qkv.device_addr(), rope_cos = b.d_rope_cos.device_addr(),
                    rope_sin = b.d_rope_sin.device_addr(), q_out = b.d_q_rot.device_addr(),
                    k_pages = b.d_k_pages.device_addr(), k_scales = b.d_k_scales.device_addr(),
                    v_pages = b.d_v_pages.device_addr(), v_scales = b.d_v_scales.device_addr(),
                    page_table = b.d_pt.device_addr(), pos_start = pos, n_heads = 4, n_kv = 2,
                    swa_ring_cap = swa_ring_cap);
                gqa.qkv_bias_rope_kvwrite_64(sink, &p, 1, None, &[])
                    .unwrap();
            }
            FusedOp::GqaAttention {
                swa_window,
                swa_ring_cap,
                ..
            } => {
                if let Some(cmds) = dyn_cmds.as_deref_mut() {
                    if let Some(cid) = sink.reserve_mutable_arg_cmd_id().unwrap() {
                        cmds.push((
                            cid,
                            SpikeDynKind::GqaDecode {
                                swa_window,
                                swa_ring_cap,
                            },
                        ));
                    }
                }
                let p = pod!(Gqa64SinkParams;
                    q_rot = b.d_q_rot.device_addr(), k_pages = b.d_k_pages.device_addr(),
                    k_scales = b.d_k_scales.device_addr(), v_pages = b.d_v_pages.device_addr(),
                    v_scales = b.d_v_scales.device_addr(), page_table = b.d_pt.device_addr(),
                    sinks = b.d_sinks.device_addr(), out = b.d_attn_out.device_addr(), m = 1,
                    pos_start = pos, n_heads = 4, n_kv = 2, swa_window = swa_window,
                    swa_ring_cap = swa_ring_cap);
                gqa.gqa64_sink_decode(sink, &p, None, &[]).unwrap();
            }
            FusedOp::OProjAddResidual { .. } => {
                w4.q8_g128_linear_f16(
                    sink,
                    TypedQ8LinearArgs {
                        x: b.d_attn_out.as_typed_ref().unwrap(),
                        qweight: b.d_o_qw.as_typed_ref().unwrap(),
                        scales: b.d_o_sc.as_typed_ref().unwrap(),
                        out: b.d_mlp_out.as_typed_mut().unwrap(),
                        bias: None,
                        residual: TypedResidual::None,
                        m: 1,
                        out_features: 256,
                        in_features: 256,
                    },
                    None,
                    &[],
                )
                .unwrap();
                misc.residual_add_f16_inplace(
                    sink,
                    b.d_res.as_typed_mut().unwrap(),
                    b.d_mlp_out.as_typed_ref().unwrap(),
                    1,
                    256,
                    None,
                    &[],
                )
                .unwrap();
            }
            FusedOp::MoeBlock { .. } => {
                w4.q8_g128_linear_f16(
                    sink,
                    TypedQ8LinearArgs {
                        x: b.d_norm.as_typed_ref().unwrap(),
                        qweight: b.d_o_qw.as_typed_ref().unwrap(),
                        scales: b.d_o_sc.as_typed_ref().unwrap(),
                        out: b.d_mlp_out.as_typed_mut().unwrap(),
                        bias: None,
                        residual: TypedResidual::None,
                        m: 1,
                        out_features: 256,
                        in_features: 256,
                    },
                    None,
                    &[],
                )
                .unwrap();
                misc.residual_add_f16_inplace(
                    sink,
                    b.d_res.as_typed_mut().unwrap(),
                    b.d_mlp_out.as_typed_ref().unwrap(),
                    1,
                    256,
                    None,
                    &[],
                )
                .unwrap();
            }
            FusedOp::FusedFinalNormLmHead { .. } => {
                misc.rmsnorm(
                    sink,
                    b.d_res.as_typed_ref().unwrap(),
                    b.d_norm_w.as_typed_ref().unwrap(),
                    b.d_norm.as_typed_mut().unwrap(),
                    1,
                    256,
                    1e-5,
                    None,
                    &[],
                )
                .unwrap();
            }
            _ => {}
        }
    }
}

fn emit_compiled_decode_step<S: ComputeSink + ?Sized>(
    catalog: &xedeek_gpu::KernelCatalog,
    ops: &[FusedOp],
    b: &mut GraphBenchBufs,
    use_b_input: bool,
    pos: i32,
    sink: &mut S,
) {
    emit_compiled_decode_step_tracked(catalog, ops, b, use_b_input, pos, sink, None);
}

fn read_norm_u16(list: &mut xedeek_gpu::ImmediateList, b: &mut GraphBenchBufs) -> Vec<u16> {
    list.copy_d2h(&mut b.h_stage, &b.d_norm, 256 * 2, None, &[])
        .unwrap();
    list.synchronize().unwrap();
    bytemuck::cast_slice(&b.h_stage.as_bytes()[..256 * 2]).to_vec()
}

#[expect(
    clippy::too_many_lines,
    reason = "existing long integration test function"
)]
fn run_compiled_graph_replay_benchmark() {
    let mut g = GpuTestCtx::new();
    let (cfg, plan, program) = build_graph_bench_program();
    let state_arena = StateLayout::from_model_plan(&plan, 128, 1)
        .unwrap()
        .materialize(&g.ctx)
        .unwrap();
    let mut b = alloc_graph_bench_bufs(&mut g, &cfg);
    let ops = program.decode_ops();
    let caps = g.ctx.graph_capabilities().unwrap();

    // Direct ImmediateList reference outputs for Step A and Step B.
    let run_direct = |g: &mut GpuTestCtx, b: &mut GraphBenchBufs, use_b: bool| -> Vec<u16> {
        let list = g.rt.compute().unwrap();
        list.fill_zero(&mut b.d_res, None, &[]).unwrap();
        emit_compiled_decode_step(&g.catalog, ops, b, use_b, 8, list);
        list.synchronize().unwrap();
        read_norm_u16(list, b)
    };
    let out_direct_a = run_direct(&mut g, &mut b, false);
    let out_direct_b = run_direct(&mut g, &mut b, true);
    assert_ne!(
        out_direct_a, out_direct_b,
        "Step A and Step B inputs must diverge"
    );

    // Record regular IN_ORDER CommandListGraph for Step A.
    let mut graph = CommandListGraph::new_in_order(&g.ctx).unwrap();
    graph.fill_zero(&mut b.d_res, None, &[]).unwrap();
    emit_compiled_decode_step(&g.catalog, ops, &mut b, false, 8, &mut graph);
    graph.bind_arena_id(state_arena.arena_id());
    graph.bind_arena_id(b.d_res.arena_id());
    graph.close().unwrap();
    let launches = graph.launch_count();
    assert!(
        launches >= 120,
        "expected full 24L decode step launches, got {launches}"
    );
    graph
        .verify_arena_ids(&[state_arena.arena_id(), b.d_res.arena_id()])
        .unwrap();

    let mut fallback_q = CommandQueue::new_compute(&g.ctx).unwrap();
    let replay_once =
        |g: &mut GpuTestCtx, q: &mut CommandQueue, gr: &CommandListGraph| -> (f64, f64) {
            let t0 = Instant::now();
            if gr.supports_immediate_replay() {
                let list = g.rt.compute().unwrap();
                gr.replay_on_immediate(list, None, &[]).unwrap();
                let sub = t0.elapsed().as_secs_f64() * 1e6;
                list.synchronize().unwrap();
                (sub, t0.elapsed().as_secs_f64() * 1e6)
            } else {
                gr.replay_on_queue(q).unwrap();
                let sub = t0.elapsed().as_secs_f64() * 1e6;
                q.synchronize().unwrap();
                (sub, t0.elapsed().as_secs_f64() * 1e6)
            }
        };

    // Parity check: regular graph replay Step A == direct Step A.
    let _ = replay_once(&mut g, &mut fallback_q, &graph);
    let out_graph_a = read_norm_u16(g.rt.compute().unwrap(), &mut b);
    assert_eq!(
        out_graph_a, out_direct_a,
        "CommandListGraph Step A parity mismatch"
    );

    // Benchmark 20 measured steps after 5 warmups.
    let mut base_sub = Vec::with_capacity(20);
    let mut base_tot = Vec::with_capacity(20);
    let mut gr_sub = Vec::with_capacity(20);
    let mut gr_tot = Vec::with_capacity(20);
    for iter in 0..25 {
        let t0 = Instant::now();
        let list = g.rt.compute().unwrap();
        list.fill_zero(&mut b.d_res, None, &[]).unwrap();
        emit_compiled_decode_step(&g.catalog, ops, &mut b, false, 8, list);
        let sub = t0.elapsed().as_secs_f64() * 1e6;
        list.synchronize().unwrap();
        let tot = t0.elapsed().as_secs_f64() * 1e6;
        let (gs, gt) = replay_once(&mut g, &mut fallback_q, &graph);
        if iter >= 5 {
            base_sub.push(sub);
            base_tot.push(tot);
            gr_sub.push(gs);
            gr_tot.push(gt);
        }
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_unstable_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let (baseline_us, graph_replay_us) = (med(&mut base_sub), med(&mut gr_sub));
    let (baseline_e2e_us, graph_e2e_us) = (med(&mut base_tot), med(&mut gr_tot));
    let saved_us = baseline_us - graph_replay_us;
    let speedup_x = baseline_us / graph_replay_us.max(1e-3);
    let imm_exp = graph.supports_immediate_replay();
    eprintln!(
        "[CompiledEngine L0 Graph Replay 24L ({launches} launches, imm_exp={imm_exp})] \
         baseline_us={baseline_us:.1} graph_replay_us={graph_replay_us:.1} \
         saved_us={saved_us:.1} speedup_x={speedup_x:.2}x \
         (e2e: direct={baseline_e2e_us:.1}us graph={graph_e2e_us:.1}us)"
    );

    // MutableCmdListExp patching: patch arg 0 of first RmsNorm (d_in_a -> d_in_b) without re-recording!
    if caps.supports_mutable_command_list_exp() {
        let mut mgraph = CommandListGraph::new_mutable_in_order(&g.ctx).unwrap();
        mgraph.fill_zero(&mut b.d_res, None, &[]).unwrap();
        let first_cmd = mgraph.next_mutable_arg_command_id().unwrap();
        emit_compiled_decode_step(&g.catalog, ops, &mut b, false, 8, &mut mgraph);
        mgraph.close().unwrap();

        let _ = replay_once(&mut g, &mut fallback_q, &mgraph);
        let out_mut_a = read_norm_u16(g.rt.compute().unwrap(), &mut b);
        assert_eq!(
            out_mut_a, out_direct_a,
            "MutableCmdListExp Step A parity mismatch"
        );

        let addr_b = b.d_in_b.device_addr();
        let upd = MutableKernelArgUpdate {
            command_id: first_cmd,
            arg_index: 0,
            value_bytes: &addr_b.to_ne_bytes(),
        };
        mgraph.update_mutable_kernel_args(&[upd]).unwrap();

        let _ = replay_once(&mut g, &mut fallback_q, &mgraph);
        let out_mut_b = read_norm_u16(g.rt.compute().unwrap(), &mut b);
        assert_eq!(
            out_mut_b, out_direct_b,
            "MutableCmdListExp patched Step B parity mismatch"
        );
        eprintln!("[CompiledEngine L0 Graph Replay] MutableCmdListExp arg patch parity: PASS");
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn compiled_engine_l0_graph_replay_latency_live() {
    run_compiled_graph_replay_benchmark();
}

fn spike_reset_kv(list: &mut xedeek_gpu::ImmediateList, b: &mut GraphBenchBufs) {
    for kv in [
        &mut b.d_k_pages,
        &mut b.d_k_scales,
        &mut b.d_v_pages,
        &mut b.d_v_scales,
    ] {
        list.fill_zero(kv, None, &[]).unwrap();
    }
    list.synchronize().unwrap();
}

fn spike_stage_input(list: &mut xedeek_gpu::ImmediateList, b: &mut GraphBenchBufs, vals: &[u16]) {
    let bytes = bytemuck::cast_slice(vals);
    b.h_stage.as_bytes_mut()[..bytes.len()].copy_from_slice(bytes);
    list.copy_h2d(&mut b.d_in_a, &b.h_stage, bytes.len(), None, &[])
        .unwrap();
    list.synchronize().unwrap();
}

fn spike_build_pod_updates(
    b: &GraphBenchBufs,
    dyn_cmds: &[(u64, SpikeDynKind)],
    pos: i32,
) -> Vec<[u8; 112]> {
    dyn_cmds
        .iter()
        .map(|&(_, kind)| match kind {
            SpikeDynKind::KvWrite { swa_ring_cap } => pod!(QkvBiasRopeKvwrite64Params;
                qkv = b.d_qkv.device_addr(), rope_cos = b.d_rope_cos.device_addr(),
                rope_sin = b.d_rope_sin.device_addr(), q_out = b.d_q_rot.device_addr(),
                k_pages = b.d_k_pages.device_addr(), k_scales = b.d_k_scales.device_addr(),
                v_pages = b.d_v_pages.device_addr(), v_scales = b.d_v_scales.device_addr(),
                page_table = b.d_pt.device_addr(), pos_start = pos, n_heads = 4, n_kv = 2,
                swa_ring_cap = swa_ring_cap)
            .finalized_at_pos(pos)
            .to_le_bytes(),
            SpikeDynKind::GqaDecode {
                swa_window,
                swa_ring_cap,
            } => pod!(Gqa64SinkParams;
                q_rot = b.d_q_rot.device_addr(), k_pages = b.d_k_pages.device_addr(),
                k_scales = b.d_k_scales.device_addr(), v_pages = b.d_v_pages.device_addr(),
                v_scales = b.d_v_scales.device_addr(), page_table = b.d_pt.device_addr(),
                sinks = b.d_sinks.device_addr(), out = b.d_attn_out.device_addr(), m = 1,
                pos_start = pos, n_heads = 4, n_kv = 2, swa_window = swa_window,
                swa_ring_cap = swa_ring_cap)
            .finalized_decode_at_pos(pos)
            .0
            .to_le_bytes(),
        })
        .collect()
}

fn spike_med_mean(v: &mut [f64]) -> (f64, f64) {
    v.sort_unstable_by(f64::total_cmp);
    let mean = v.iter().sum::<f64>() / (v.len() as f64);
    (v[v.len() / 2], mean)
}

fn spike_verify_scalar_i32_patch(
    g: &mut GpuTestCtx,
    b: &mut GraphBenchBufs,
    queue: &mut CommandQueue,
) {
    let mut sg = CommandListGraph::new_mutable_in_order(&g.ctx).unwrap();
    let cid = sg.next_mutable_arg_command_id().unwrap();
    // residual_add_f16_inplace arg 0 = chunks: i32 (elems / 32). Record with 128 elems (chunks=4).
    MiscKernels::new(&g.catalog)
        .residual_add_f16_inplace(
            &mut sg,
            b.d_norm.as_typed_mut::<u16>().unwrap(),
            b.d_in_a.as_typed_ref::<u16>().unwrap(),
            1,
            128,
            None,
            &[],
        )
        .unwrap();
    sg.close().unwrap();

    // Patch chunks: i32 from 4 -> 8 (256 elems) and verify tail [128..256] is updated!
    let list = g.rt.compute().unwrap();
    list.fill_zero(&mut b.d_norm, None, &[]).unwrap();
    list.synchronize().unwrap();
    let chunks_8 = 8_i32.to_le_bytes();
    let upd = MutableKernelArgUpdate {
        command_id: cid,
        arg_index: 0,
        value_bytes: &chunks_8,
    };
    let patch_res = sg.update_mutable_kernel_args(&[upd]);
    match patch_res {
        Ok(()) => {
            sg.replay_on_queue(queue).unwrap();
            queue.synchronize().unwrap();
            let got = read_norm_u16(g.rt.compute().unwrap(), b);
            assert!(
                got[128..256].iter().any(|&x| x != 0),
                "scalar i32 mutable patch did not extend active range to [128..256]"
            );
            eprintln!("[A770 mutable spike] 4-byte scalar i32 arg patch: PASS");
        }
        Err(e) => eprintln!("[A770 mutable spike] 4-byte scalar i32 arg patch: ERR ({e})"),
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "3-mode A770 dynamic-pos mutable graph spike"
)]
fn run_mutable_graph_dynamic_pos_spike() {
    const STEPS: usize = 16;
    const WARMUP_PASSES: usize = 2;
    const MEAS_PASSES: usize = 3;

    let mut g = GpuTestCtx::new();
    let caps = g.ctx.graph_capabilities().unwrap();
    if !caps.supports_mutable_command_list_exp() {
        eprintln!(
            "[A770 mutable spike] skipped on {:?} backend (mutable graphs are XeDirect-only)",
            g.ctx.active_backend()
        );
        return;
    }
    let (cfg, _plan, program) = build_graph_bench_program();
    let mut b = alloc_graph_bench_bufs(&mut g, &cfg);
    let ops = program.decode_ops();
    let mut queue = CommandQueue::new_compute(&g.ctx).unwrap();
    let step_inputs: Vec<Vec<u16>> = (0..STEPS)
        .map(|s| harness::f16_bits(&f16_vec(256, 31 + s * 17, 0.25)))
        .collect();

    spike_stage_input(g.rt.compute().unwrap(), &mut b, &step_inputs[0]);
    spike_verify_scalar_i32_patch(&mut g, &mut b, &mut queue);

    // Mode C: Direct ImmediateList reference across 16 dynamic steps (pos = 0..15).
    let mut ref_outputs = Vec::with_capacity(STEPS);
    spike_reset_kv(g.rt.compute().unwrap(), &mut b);
    for (pos, inp) in step_inputs.iter().enumerate() {
        let list = g.rt.compute().unwrap();
        spike_stage_input(list, &mut b, inp);
        list.fill_zero(&mut b.d_res, None, &[]).unwrap();
        emit_compiled_decode_step(&g.catalog, ops, &mut b, false, pos as i32, list);
        list.synchronize().unwrap();
        ref_outputs.push(read_norm_u16(list, &mut b));
    }
    assert_ne!(ref_outputs[0], ref_outputs[1], "pos 0 vs 1 must diverge");
    assert_ne!(ref_outputs[1], ref_outputs[15], "pos 1 vs 15 must diverge");

    let mut dir_sub = Vec::with_capacity(STEPS * MEAS_PASSES);
    let mut dir_e2e = Vec::with_capacity(STEPS * MEAS_PASSES);
    for pass in 0..(WARMUP_PASSES + MEAS_PASSES) {
        spike_reset_kv(g.rt.compute().unwrap(), &mut b);
        for (pos, inp) in step_inputs.iter().enumerate() {
            let list = g.rt.compute().unwrap();
            spike_stage_input(list, &mut b, inp);
            let t0 = Instant::now();
            list.fill_zero(&mut b.d_res, None, &[]).unwrap();
            emit_compiled_decode_step(&g.catalog, ops, &mut b, false, pos as i32, list);
            let sub = t0.elapsed().as_secs_f64() * 1e6;
            list.synchronize().unwrap();
            let e2e = t0.elapsed().as_secs_f64() * 1e6;
            if pass >= WARMUP_PASSES {
                dir_sub.push(sub);
                dir_e2e.push(e2e);
            }
        }
    }

    // Record mutable IN_ORDER graph ONCE at pos = 0, reserving cmd IDs for all 48 dynamic POD ops.
    let mut mgraph = CommandListGraph::new_mutable_in_order(&g.ctx).unwrap();
    let mut dyn_cmds = Vec::with_capacity(48);
    let t_rec = Instant::now();
    mgraph.fill_zero(&mut b.d_res, None, &[]).unwrap();
    emit_compiled_decode_step_tracked(
        &g.catalog,
        ops,
        &mut b,
        false,
        0,
        &mut mgraph,
        Some(&mut dyn_cmds),
    );
    mgraph.close().unwrap();
    let record_us = t_rec.elapsed().as_secs_f64() * 1e6;
    assert_eq!(dyn_cmds.len(), 48, "expected 24L * 2 dynamic POD launches");
    let total_launches = mgraph.launch_count();

    // Helper to patch all 48 112-byte POD structs for `pos`.
    let apply_patch = |mg: &mut CommandListGraph, b: &GraphBenchBufs, pos: i32| {
        let blobs = spike_build_pod_updates(b, &dyn_cmds, pos);
        let upds: Vec<MutableKernelArgUpdate<'_>> = dyn_cmds
            .iter()
            .zip(blobs.iter())
            .map(|(&(command_id, _), bytes)| MutableKernelArgUpdate {
                command_id,
                arg_index: 0,
                value_bytes: bytes.as_slice(),
            })
            .collect();
        mg.update_mutable_kernel_args(&upds)
    };

    // Mode A: MutableCmdListExp + replay_on_immediate (ImmediateAppendExp).
    let mut imm_supported = false;
    let mut imm_patch = Vec::with_capacity(STEPS * MEAS_PASSES);
    let mut imm_sub = Vec::with_capacity(STEPS * MEAS_PASSES);
    let mut imm_e2e = Vec::with_capacity(STEPS * MEAS_PASSES);
    if mgraph.supports_immediate_replay() {
        spike_reset_kv(g.rt.compute().unwrap(), &mut b);
        spike_stage_input(g.rt.compute().unwrap(), &mut b, &step_inputs[0]);
        match apply_patch(&mut mgraph, &b, 0)
            .and_then(|()| mgraph.replay_on_immediate(g.rt.compute().unwrap(), None, &[]))
        {
            Ok(()) => {
                g.rt.compute().unwrap().synchronize().unwrap();
                let got0 = read_norm_u16(g.rt.compute().unwrap(), &mut b);
                assert_eq!(got0, ref_outputs[0], "Mode A pos=0 parity mismatch");
                for (pos, inp) in step_inputs.iter().enumerate().skip(1) {
                    let list = g.rt.compute().unwrap();
                    spike_stage_input(list, &mut b, inp);
                    apply_patch(&mut mgraph, &b, pos as i32).unwrap();
                    mgraph.replay_on_immediate(list, None, &[]).unwrap();
                    list.synchronize().unwrap();
                    let got = read_norm_u16(list, &mut b);
                    assert_eq!(got, ref_outputs[pos], "Mode A pos={pos} parity mismatch");
                }
                imm_supported = true;
                for pass in 0..(WARMUP_PASSES + MEAS_PASSES) {
                    spike_reset_kv(g.rt.compute().unwrap(), &mut b);
                    for (pos, inp) in step_inputs.iter().enumerate() {
                        let list = g.rt.compute().unwrap();
                        spike_stage_input(list, &mut b, inp);
                        let t0 = Instant::now();
                        apply_patch(&mut mgraph, &b, pos as i32).unwrap();
                        let p_us = t0.elapsed().as_secs_f64() * 1e6;
                        mgraph.replay_on_immediate(list, None, &[]).unwrap();
                        let s_us = t0.elapsed().as_secs_f64() * 1e6;
                        list.synchronize().unwrap();
                        let e_us = t0.elapsed().as_secs_f64() * 1e6;
                        if pass >= WARMUP_PASSES {
                            imm_patch.push(p_us);
                            imm_sub.push(s_us);
                            imm_e2e.push(e_us);
                        }
                    }
                }
            }
            Err(e) => {
                eprintln!("[A770 mutable spike] Mode A (replay_on_immediate) ERR: {e}");
            }
        }
    } else {
        eprintln!("[A770 mutable spike] Mode A skipped (immediate_append_exp unavailable)");
    }

    // Mode B: MutableCmdListExp + replay_on_queue (CommandQueue).
    spike_reset_kv(g.rt.compute().unwrap(), &mut b);
    for (pos, inp) in step_inputs.iter().enumerate() {
        spike_stage_input(g.rt.compute().unwrap(), &mut b, inp);
        apply_patch(&mut mgraph, &b, pos as i32).unwrap();
        mgraph.replay_on_queue(&mut queue).unwrap();
        queue.synchronize().unwrap();
        let got = read_norm_u16(g.rt.compute().unwrap(), &mut b);
        assert_eq!(got, ref_outputs[pos], "Mode B pos={pos} parity mismatch");
    }
    let mut q_patch = Vec::with_capacity(STEPS * MEAS_PASSES);
    let mut q_sub = Vec::with_capacity(STEPS * MEAS_PASSES);
    let mut q_e2e = Vec::with_capacity(STEPS * MEAS_PASSES);
    for pass in 0..(WARMUP_PASSES + MEAS_PASSES) {
        spike_reset_kv(g.rt.compute().unwrap(), &mut b);
        for (pos, inp) in step_inputs.iter().enumerate() {
            spike_stage_input(g.rt.compute().unwrap(), &mut b, inp);
            let t0 = Instant::now();
            apply_patch(&mut mgraph, &b, pos as i32).unwrap();
            let p_us = t0.elapsed().as_secs_f64() * 1e6;
            mgraph.replay_on_queue(&mut queue).unwrap();
            let s_us = t0.elapsed().as_secs_f64() * 1e6;
            queue.synchronize().unwrap();
            let e_us = t0.elapsed().as_secs_f64() * 1e6;
            if pass >= WARMUP_PASSES {
                q_patch.push(p_us);
                q_sub.push(s_us);
                q_e2e.push(e_us);
            }
        }
    }

    let (ds_med, ds_mean) = spike_med_mean(&mut dir_sub);
    let (de_med, de_mean) = spike_med_mean(&mut dir_e2e);
    let (qp_med, _) = spike_med_mean(&mut q_patch);
    let (qs_med, qs_mean) = spike_med_mean(&mut q_sub);
    let (qe_med, qe_mean) = spike_med_mean(&mut q_e2e);
    eprintln!(
        "=== Arc A770 Mutable Graph Dynamic-Pos Spike (24L, {total_launches} launches, 48x112B POD patches, 16 steps pos=0..15) ==="
    );
    eprintln!("  One-time mutable record+close: {record_us:.1} us");
    eprintln!(
        "  Mode C (Direct ImmediateList):            host_submit={ds_med:.1} us (mean {ds_mean:.1}), e2e={de_med:.1} us (mean {de_mean:.1}) [REF]"
    );
    if imm_supported {
        let (ip_med, _) = spike_med_mean(&mut imm_patch);
        let (is_med, is_mean) = spike_med_mean(&mut imm_sub);
        let (ie_med, ie_mean) = spike_med_mean(&mut imm_e2e);
        eprintln!(
            "  Mode A (Mutable + replay_on_immediate):   patch={ip_med:.1} us, host_submit={is_med:.1} us (mean {is_mean:.1}, {:.2}x), e2e={ie_med:.1} us (mean {ie_mean:.1}, {:.2}x) [16/16 BIT-EXACT]",
            ds_med / is_med.max(1e-3),
            de_med / ie_med.max(1e-3)
        );
    }
    eprintln!(
        "  Mode B (Mutable + replay_on_queue):       patch={qp_med:.1} us, host_submit={qs_med:.1} us (mean {qs_mean:.1}, {:.2}x), e2e={qe_med:.1} us (mean {qe_mean:.1}, {:.2}x) [16/16 BIT-EXACT]",
        ds_med / qs_med.max(1e-3),
        de_med / qe_med.max(1e-3)
    );
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn a770_mutable_graph_dynamic_pos_replay_spike() {
    run_mutable_graph_dynamic_pos_spike();
}

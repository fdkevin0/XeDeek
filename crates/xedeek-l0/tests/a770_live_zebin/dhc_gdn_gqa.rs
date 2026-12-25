use std::rc::Rc;

use half::f16;
use xedeek_l0::{
    AttnGateType, AttnKernels, DhcWeightFormat, GdnAbConv1dSiluParams, GdnConv1dArgs, GdnKernels,
    GdnRecurrentBatchedParams, GdnRestoreReplay36lParams, Gqa256Params, GqaSparseDecode256Params,
    GqaUsmSparseDecode256Params, MiscKernels, QknormPropeKvwriteParams,
    QknormPropeKvwriteWithIdxParams, QsaIndexerPrepQkParams,
};

use crate::harness::{
    assert_parity, cosine_sim_f32, f16_vec, f32_vec, max_abs_err_f32, paged_kv, GpuTestCtx,
};
use crate::refs::{
    ref_gdn_conv1d_and_recurrent, ref_qwen38_qknorm_prope_and_gqa_decode, Dhc4Fixture,
};

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_family3_dhc4_fused_2k() {
    let mut g = GpuTestCtx::new();
    const HIDDEN: usize = 2560;
    const M: usize = 3;
    let dhc = Dhc4Fixture::new(&mut g, DhcWeightFormat::W4A16, M, HIDDEN, 320, 384, 1e-6);

    for m in [1usize, M] {
        dhc.verify_w4(
            &mut g,
            m,
            &format!("dhc4_fused_2k M={m} mixed"),
            0.02,
            0.9999,
            0.01,
        );
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_family4_gdn_conv1d_and_recurrent() {
    let mut g = GpuTestCtx::new();
    const NK: usize = 4;
    const NV: usize = 12;
    const HD: usize = 128;
    const V_DIM: usize = NV * HD;
    const CHANNELS: usize = (2 * NK + NV) * HD;
    const EPS: f32 = 1e-6;
    const Q_SCALE: f32 = 0.088_388_35;

    let conv_w = f32_vec(4 * CHANNELS, 3, 0.4, 0.0);
    let conv_bias = f32_vec(CHANNELS, 17, 0.2, 0.0);
    let mut conv_state_ref = f16_vec(4 * CHANNELS, 31, 0.5);
    let a_log = f32_vec(NV, 0, 0.3, -0.5);
    let dt_bias = f32_vec(NV, 7, 0.5, 0.0);
    let norm_w = f32_vec(HD, 19, 0.2, 0.9);
    let mut rec_state_ref = f32_vec(NV * HD * HD, 43, 0.05, 0.0);

    let (d_qkv_in, d_qkv_conv) = g.alloc_pair(4 * CHANNELS * 2);
    let (d_z, d_out) = g.alloc_pair(4 * V_DIM * 2);
    let (d_a, d_b) = g.alloc_pair(4 * NV * 2);
    let d_conv_w = g.upload(&conv_w);
    let d_conv_b = g.upload(&conv_bias);
    let d_conv_st = g.upload(&conv_state_ref);
    let d_a_log = g.upload(&a_log);
    let d_dt_bias = g.upload(&dt_bias);
    let d_norm_w = g.upload(&norm_w);
    let d_rec_st = g.upload(&rec_state_ref);

    let mut ring_pos = 2i32;
    for m in [1usize, 3usize] {
        let qkv_in = f16_vec(m * CHANNELS, ring_pos as usize * 1000, 0.8);
        let (z, a, b) = (
            f16_vec(m * V_DIM, 200, 1.0),
            f16_vec(m * NV, 300, 0.6),
            f16_vec(m * NV, 400, 0.6),
        );
        g.write(d_qkv_in, &qkv_in);
        g.write(d_z, &z);
        g.write(d_a, &a);
        g.write(d_b, &b);

        let (gdn, c) = (GdnKernels::new(&g.catalog), g.rt.compute().unwrap());
        gdn.gdn_conv1d_silu(
            c,
            &GdnConv1dArgs {
                qkv_in: d_qkv_in.addr,
                conv_w: d_conv_w.addr,
                conv_bias: Some(d_conv_b.addr),
                conv_state: d_conv_st.addr,
                qkv_out: d_qkv_conv.addr,
                m: m as i32,
                channels: CHANNELS as i32,
                ring_pos_imm: ring_pos,
                ring_pos_dev: None,
            },
            None,
            &[],
        )
        .unwrap();
        gdn.gdn_recurrent_step(
            c,
            &GdnRecurrentBatchedParams {
                qkv_conv: d_qkv_conv.addr,
                z: d_z.addr,
                a: d_a.addr,
                b: d_b.addr,
                a_log: d_a_log.addr,
                dt_bias: d_dt_bias.addr,
                norm_w: d_norm_w.addr,
                rec_src: d_rec_st.addr,
                rec_dst: d_rec_st.addr,
                out: d_out.addr,
                m: m as i32,
                num_v_heads: NV as i32,
                eps: EPS,
                q_scale: Q_SCALE,
                ..Default::default()
            },
            NK as i32,
            AttnGateType::Sigmoid,
            None,
            &[],
        )
        .unwrap();
        g.sync();

        let (got_conv, got_out) = (
            g.download_f16(d_qkv_conv, m * CHANNELS),
            g.download_f16(d_out, m * V_DIM),
        );
        let (exp_conv, exp_out) = ref_gdn_conv1d_and_recurrent(
            &qkv_in,
            &conv_w,
            &conv_bias,
            &mut conv_state_ref,
            &z,
            &a,
            &b,
            &a_log,
            &dt_bias,
            &norm_w,
            &mut rec_state_ref,
            m,
            NK,
            NV,
            ring_pos,
            EPS,
            Q_SCALE,
        );
        assert!(cosine_sim_f32(&got_conv, &exp_conv) >= 0.99999);
        assert_parity(
            &format!("GDN recurrent M={m}"),
            &got_out,
            &exp_out,
            0.01,
            0.9999,
        );
        ring_pos = (ring_pos + m as i32) & 3;
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_family5_qwen38_qknorm_prope_and_gqa_decode() {
    let mut g = GpuTestCtx::new();
    const N_HEADS: usize = 24;
    const N_KV: usize = 2;
    const HD: usize = 256;
    const PREFILL_M: usize = 5;
    const SEQ_LEN: usize = PREFILL_M + 1;
    const Q_DIM: usize = N_HEADS * HD;
    const QKV_DIM: usize = (N_HEADS + 2 * N_KV) * HD;
    const EPS: f32 = 1e-6;

    let qkv_seq = f16_vec(SEQ_LEN * QKV_DIM, 9, 1.1);
    let attn_gate = f16_vec(Q_DIM, 777, 1.5);
    let (q_norm, k_norm) = (f32_vec(HD, 0, 0.3, 0.8), f32_vec(HD, 50, 0.3, 0.9));
    let rope_cos: Vec<f32> = (0..SEQ_LEN * 32).map(|i| (i as f32 * 0.07).cos()).collect();
    let rope_sin: Vec<f32> = (0..SEQ_LEN * 32).map(|i| (i as f32 * 0.07).sin()).collect();

    let d_qkv = g.upload(&qkv_seq);
    let d_gate = g.upload(&attn_gate);
    let d_qn = g.upload(&q_norm);
    let d_kn = g.upload(&k_norm);
    let d_cos = g.upload(&rope_cos);
    let d_sin = g.upload(&rope_sin);
    let d_pt = g.upload(&[1i32, 0]);
    let (d_q_rot, d_attn_out) = (g.alloc(PREFILL_M * Q_DIM * 2), g.alloc(Q_DIM * 2));
    let (d_kp, d_vp) = g.alloc_pair(2 * N_KV * 64 * HD);
    let (d_ks, d_vs) = g.alloc_pair(2 * N_KV * 64 * 2);

    let kv = paged_kv(d_kp.addr, d_ks.addr, d_vp.addr, d_vs.addr, d_pt.addr);
    let (attn, c) = (AttnKernels::new(&g.catalog), g.rt.compute().unwrap());
    for (pos_start, m) in [(0usize, PREFILL_M), (PREFILL_M, 1)] {
        attn.qknorm_prope_kvwrite(
            c,
            &QknormPropeKvwriteParams {
                qkv: d_qkv.addr + (pos_start * QKV_DIM * 2) as u64,
                q_norm: d_qn.addr,
                k_norm: d_kn.addr,
                rope_cos: d_cos.addr,
                rope_sin: d_sin.addr,
                q_out: d_q_rot.addr,
                k_pages: d_kp.addr,
                k_scales: d_ks.addr,
                v_pages: d_vp.addr,
                v_scales: d_vs.addr,
                page_table: d_pt.addr,
                pos_start_imm: pos_start as i32,
                n_heads: N_HEADS as i32,
                n_kv_heads: N_KV as i32,
                eps: EPS,
                ..Default::default()
            },
            m as i32,
            None,
            &[],
        )
        .unwrap();
    }
    attn.gqa_decode_256(
        c,
        &Gqa256Params {
            q_rot: d_q_rot.addr,
            attn_gate: d_gate.addr,
            k_pages: kv.k_pages,
            k_scales: kv.k_scales,
            v_pages: kv.v_pages,
            v_scales: kv.v_scales,
            page_table: kv.page_table,
            out: d_attn_out.addr,
            m: 1,
            pos_start_imm: PREFILL_M as i32,
            n_heads: N_HEADS as i32,
            n_kv_heads: N_KV as i32,
            ..Default::default()
        },
        AttnGateType::Sigmoid,
        None,
        &[],
    )
    .unwrap();
    let exp = ref_qwen38_qknorm_prope_and_gqa_decode(
        &qkv_seq, &attn_gate, &q_norm, &k_norm, &rope_cos, &rope_sin, SEQ_LEN, N_HEADS, N_KV, EPS,
    );
    g.sync_assert_f16(
        "qwen38_qknorm_prope_gqa_decode",
        d_attn_out,
        &exp,
        0.02,
        0.9999,
    );
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_family3_dhc4_q8_fused_2k() {
    let mut g = GpuTestCtx::new();
    const EPS: f32 = 1e-6;
    for (h, lr, ukp) in [(2048usize, 256usize, 256usize), (2560, 320, 384)] {
        let dhc = Dhc4Fixture::new(&mut g, DhcWeightFormat::Q8_0, 3, h, lr, ukp, EPS);
        let (d_normed_u, d_gate_u) = g.alloc_pair(3 * 4 * h * 2);
        let (d_mid_u, d_mid_pad_u) = (g.alloc(3 * lr * 2), g.alloc(3 * ukp * 2));
        let (d_out_mixed_u, d_out_post_u) = (g.alloc(3 * h * 2), g.alloc(3 * 16));

        for m in [1usize, 2, 3] {
            {
                let (misc, c) = (MiscKernels::new(&g.catalog), g.rt.compute().unwrap());
                misc.dhc4_fused_2k(c, &dhc.args(m), None, &[]).unwrap();
                misc.dhc_4stream_rmsnorm_inject_post(
                    c,
                    dhc.d_x_hc.addr,
                    dhc.d_norm_w.addr,
                    Some(dhc.d_inj_w.addr),
                    d_normed_u.addr,
                    Some(d_out_post_u.addr),
                    h as i32,
                    EPS,
                    m as i32,
                )
                .unwrap();
            }
            g.launch_q8_linear(
                d_normed_u,
                dhc.d_dn_qw,
                dhc.d_dn_sc,
                d_mid_u,
                None,
                false,
                m,
                lr,
                4 * h,
            );
            MiscKernels::new(&g.catalog)
                .dhc_silu_pad(
                    g.rt.compute().unwrap(),
                    d_mid_u.addr,
                    d_mid_pad_u.addr,
                    lr as i32,
                    ukp as i32,
                    m as i32,
                )
                .unwrap();
            g.launch_q8_linear(
                d_mid_pad_u,
                dhc.d_up_qw,
                dhc.d_up_sc,
                d_gate_u,
                None,
                false,
                m,
                4 * h,
                ukp,
            );
            MiscKernels::new(&g.catalog)
                .dhc_gated_mix(
                    g.rt.compute().unwrap(),
                    d_gate_u.addr,
                    d_normed_u.addr,
                    d_out_mixed_u.addr,
                    h as i32,
                    m as i32,
                )
                .unwrap();
            g.sync();
            g.assert_f16_pair(
                &format!("dhc4_q8_fused_2k H={h} M={m}"),
                dhc.d_out_mixed,
                d_out_mixed_u,
                m * h,
                1e-2,
                0.9999,
            );
            let (got_p, ref_p): (Vec<f32>, Vec<f32>) = (
                g.download(dhc.d_out_post, m * 4),
                g.download(d_out_post_u, m * 4),
            );
            assert!(max_abs_err_f32(&got_p, &ref_p) <= 1e-2);
        }
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU and compiled .zebin_pack"]
fn live_a770_gdn_ab_conv1d_silu_fused_parity() {
    let mut g = GpuTestCtx::new();
    let (nv, hidden, channels, ring_pos) = (32usize, 2048usize, 8192usize, 5i32);
    let h_st_init = f16_vec(4 * channels, 310000, 0.2);
    let d_x = g.upload(&f16_vec(2 * hidden, 100, 0.25));
    let d_wa = g.upload(&f16_vec(nv * hidden, 2000, 0.05));
    let d_wb = g.upload(&f16_vec(nv * hidden, 90000, 0.05));
    let d_qkv_in = g.upload(&f16_vec(2 * channels, 180000, 0.2));
    let d_conv_w = g.upload(&f32_vec(4 * channels, 250000, 0.15, 0.0));
    let (d_a_f, d_a_u) = g.alloc_pair(2 * nv * 2);
    let (d_b_f, d_b_u) = g.alloc_pair(2 * nv * 2);
    let (d_st_f, d_st_u) = g.alloc_pair(4 * channels * 2);
    let (d_qkv_f, d_qkv_u) = g.alloc_pair(2 * channels * 2);

    for m in [1usize, 2] {
        g.write(d_st_f, &h_st_init);
        g.write(d_st_u, &h_st_init);
        let conv_f = GdnConv1dArgs {
            qkv_in: d_qkv_in.addr,
            conv_w: d_conv_w.addr,
            conv_bias: None,
            conv_state: d_st_f.addr,
            qkv_out: d_qkv_f.addr,
            m: m as i32,
            channels: channels as i32,
            ring_pos_imm: ring_pos,
            ring_pos_dev: None,
        };
        let gdn = GdnKernels::new(&g.catalog);
        let c = g.rt.compute().unwrap();
        gdn.gdn_ab_conv1d_silu_fused(
            c,
            &GdnAbConv1dSiluParams {
                x: d_x.addr,
                wa: d_wa.addr,
                wb: d_wb.addr,
                out_a: d_a_f.addr,
                out_b: d_b_f.addr,
                qkv_in: d_qkv_in.addr,
                conv_w: d_conv_w.addr,
                conv_state: d_st_f.addr,
                qkv_out: d_qkv_f.addr,
                num_v_heads: nv as i32,
                hidden: hidden as i32,
                channels: channels as i32,
                ring_pos_imm: ring_pos,
                ..Default::default()
            },
            m as i32,
            None,
            &[],
        )
        .unwrap();
        gdn.gdn_ab_proj_f16(
            c,
            d_x.addr,
            d_wa.addr,
            d_wb.addr,
            d_a_u.addr,
            d_b_u.addr,
            nv as i32,
            hidden as i32,
            m as i32,
        )
        .unwrap();
        gdn.gdn_conv1d_silu(
            c,
            &GdnConv1dArgs {
                conv_state: d_st_u.addr,
                qkv_out: d_qkv_u.addr,
                ..conv_f
            },
            None,
            &[],
        )
        .unwrap();
        g.sync();

        for (tag, hf, hu, n) in [
            ("a", d_a_f, d_a_u, m * nv),
            ("b", d_b_f, d_b_u, m * nv),
            ("qkv", d_qkv_f, d_qkv_u, m * channels),
        ] {
            g.assert_f16_pair(
                &format!("gdn_ab_conv1d M={m} {tag}"),
                hf,
                hu,
                n,
                1e-3,
                0.99999,
            );
        }
        let (got_st, ref_st) = g.dl_f16_pair(d_st_f, d_st_u, 4 * channels);
        assert_eq!(max_abs_err_f32(&got_st, &ref_st), 0.0);
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_qwen38_qknorm_prope_kvwrite_with_idx_parity() {
    let mut g = GpuTestCtx::new();
    const N_HEADS: usize = 16;
    const N_KV: usize = 2;
    const HD: usize = 256;
    const Q_DIM: usize = N_HEADS * HD;
    const QKV_DIM: usize = (N_HEADS + 2 * N_KV) * HD;
    const IDX_HD: usize = 128;
    const IDX_ROW: usize = 5 * IDX_HD;
    const COMPRESS: i32 = 4;
    const EPS: f32 = 1e-6;

    let mut rng = 0x51a7_9021_u64;
    let mut next_f = |scale: f32| -> f32 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((rng >> 33) as u32) as f32 / (u32::MAX as f32) * 2.0 - 1.0) * scale
    };
    let qkv_f16: Vec<f16> = (0..2 * QKV_DIM)
        .map(|_| f16::from_f32(next_f(1.2)))
        .collect();
    let q_norm: Vec<f32> = (0..HD).map(|_| 0.8 + next_f(0.25)).collect();
    let k_norm: Vec<f32> = (0..HD).map(|_| 0.8 + next_f(0.25)).collect();
    let idx_qk_f16: Vec<f16> = (0..2 * IDX_ROW)
        .map(|_| f16::from_f32(next_f(1.2)))
        .collect();
    let idx_qn: Vec<f32> = (0..IDX_HD).map(|_| 0.9 + next_f(0.2)).collect();
    let idx_kn: Vec<f32> = (0..IDX_HD).map(|_| 0.9 + next_f(0.2)).collect();
    let k_idx_init: Vec<f32> = (0..4 * IDX_HD).map(|_| next_f(0.5)).collect();
    let (mut rope_cos, mut rope_sin) = (vec![0.0f32; 16 * 32], vec![0.0f32; 16 * 32]);
    for pos in 0..16 {
        for i in 0..32 {
            let (s, c) = ((pos as f32) / 10000.0f32.powf((2 * i) as f32 / 64.0)).sin_cos();
            (rope_cos[pos * 32 + i], rope_sin[pos * 32 + i]) = (c, s);
        }
    }

    let (kv_page_b, kv_scale_b, q_idx_b, k_idx_b) = (
        2 * N_KV * 64 * HD,
        2 * N_KV * 64 * 2,
        4 * IDX_HD * 4,
        4 * IDX_HD * 4,
    );
    let d_qkv = g.upload(&qkv_f16);
    let d_qn = g.upload(&q_norm);
    let d_kn = g.upload(&k_norm);
    let d_cos = g.upload(&rope_cos);
    let d_sin = g.upload(&rope_sin);
    let d_pt = g.upload(&[0i32, 1]);
    let d_idx_qk = g.upload(&idx_qk_f16);
    let d_idx_qn = g.upload(&idx_qn);
    let d_idx_kn = g.upload(&idx_kn);
    let (d_qr_f, d_qr_u) = g.alloc_pair(2 * Q_DIM * 2);
    let (d_kp_f, d_kp_u) = g.alloc_pair(kv_page_b);
    let (d_ks_f, d_ks_u) = g.alloc_pair(kv_scale_b);
    let (d_vp_f, d_vp_u) = g.alloc_pair(kv_page_b);
    let (d_vs_f, d_vs_u) = g.alloc_pair(kv_scale_b);
    let (d_qi_f, d_qi_u) = g.alloc_pair(q_idx_b);
    let (d_ki_f, d_ki_u) = g.alloc_pair(k_idx_b);

    for (label, m, pos_start, has_qk_norm, write_q_idx) in [
        (
            "M=1 pos=3 (accum, qknorm=true, q_idx=None)",
            1,
            3,
            true,
            false,
        ),
        (
            "M=2 pos=3 (straddle 3->4, qknorm=true, q_idx=Some)",
            2,
            3,
            true,
            true,
        ),
        (
            "M=2 pos=4 (overwrite+accum, qknorm=false, q_idx=None)",
            2,
            4,
            false,
            false,
        ),
    ] {
        for h in [
            d_kp_f, d_kp_u, d_vp_f, d_vp_u, d_ks_f, d_ks_u, d_vs_f, d_vs_u, d_qi_f, d_qi_u,
        ] {
            g.zero(h);
        }
        g.write(d_ki_f, &k_idx_init);
        g.write(d_ki_u, &k_idx_init);
        let (qn_addr, kn_addr) = if has_qk_norm {
            (d_qn.addr, d_kn.addr)
        } else {
            (0, 0)
        };
        {
            let (attn, c) = (AttnKernels::new(&g.catalog), g.rt.compute().unwrap());
            attn.qknorm_prope_kvwrite_with_idx(
                c,
                &QknormPropeKvwriteWithIdxParams {
                    qkv: d_qkv.addr,
                    q_norm: qn_addr,
                    k_norm: kn_addr,
                    rope_cos: d_cos.addr,
                    rope_sin: d_sin.addr,
                    q_out: d_qr_f.addr,
                    k_pages: d_kp_f.addr,
                    k_scales: d_ks_f.addr,
                    v_pages: d_vp_f.addr,
                    v_scales: d_vs_f.addr,
                    page_table: d_pt.addr,
                    idx_qk_f16: d_idx_qk.addr,
                    idx_q_norm: d_idx_qn.addr,
                    idx_k_norm: d_idx_kn.addr,
                    q_idx_out: if write_q_idx { d_qi_f.addr } else { 0 },
                    k_idx_cache: d_ki_f.addr,
                    pos_start_imm: pos_start,
                    n_heads: N_HEADS as i32,
                    n_kv_heads: N_KV as i32,
                    m,
                    idx_compress: COMPRESS,
                    eps: EPS,
                    ..Default::default()
                },
                None,
                &[],
            )
            .unwrap();
            attn.qknorm_prope_kvwrite(
                c,
                &QknormPropeKvwriteParams {
                    qkv: d_qkv.addr,
                    q_norm: qn_addr,
                    k_norm: kn_addr,
                    rope_cos: d_cos.addr,
                    rope_sin: d_sin.addr,
                    q_out: d_qr_u.addr,
                    k_pages: d_kp_u.addr,
                    k_scales: d_ks_u.addr,
                    v_pages: d_vp_u.addr,
                    v_scales: d_vs_u.addr,
                    page_table: d_pt.addr,
                    pos_start_imm: pos_start,
                    n_heads: N_HEADS as i32,
                    n_kv_heads: N_KV as i32,
                    eps: EPS,
                    ..Default::default()
                },
                m,
                None,
                &[],
            )
            .unwrap();
            attn.qsa_indexer_prep_qk(
                c,
                &QsaIndexerPrepQkParams {
                    qk_f16: d_idx_qk.addr,
                    q_norm: d_idx_qn.addr,
                    k_norm: d_idx_kn.addr,
                    q_idx_out: if write_q_idx { d_qi_u.addr } else { 0 },
                    k_idx_cache: d_ki_u.addr,
                    m,
                    pos_start_imm: pos_start,
                    compress: COMPRESS,
                    eps: EPS,
                    ..Default::default()
                },
            )
            .unwrap();
        }
        g.sync();

        for (name, hf, hu, len) in [
            ("q_rot", d_qr_f, d_qr_u, (m as usize) * Q_DIM * 2),
            ("k_pages", d_kp_f, d_kp_u, kv_page_b),
            ("k_scales", d_ks_f, d_ks_u, kv_scale_b),
            ("v_pages", d_vp_f, d_vp_u, kv_page_b),
            ("v_scales", d_vs_f, d_vs_u, kv_scale_b),
            ("k_idx_cache", d_ki_f, d_ki_u, k_idx_b),
            ("q_idx_out", d_qi_f, d_qi_u, q_idx_b),
        ] {
            assert_eq!(
                g.download_bytes(hf, len),
                g.download_bytes(hu, len),
                "{label}: {name} mismatch"
            );
        }
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_a770_gqa_sparse_split_parity() {
    let mut g = GpuTestCtx::new();
    const M: usize = 2;
    const N_KV: usize = 2;
    const MAX_PAGES: usize = 64;
    const STRIDE: usize = 2048;

    let pt: Vec<i32> = (0..MAX_PAGES)
        .map(|i| ((i * 17 + 3) % MAX_PAGES) as i32)
        .collect();
    let k_bytes: Vec<u8> = (0..MAX_PAGES * N_KV * 64 * 256)
        .map(|i| (((i * 37 + 11) % 241) as i32 - 120) as i8 as u8)
        .collect();
    let v_bytes: Vec<u8> = (0..MAX_PAGES * N_KV * 64 * 256)
        .map(|i| (((i * 29 + 7) % 241) as i32 - 120) as i8 as u8)
        .collect();
    let ks_f16: Vec<f16> = (0..MAX_PAGES * N_KV * 64)
        .map(|i| f16::from_f32(0.02 + ((i % 19) as f32) * 0.005))
        .collect();
    let vs_f16: Vec<f16> = (0..MAX_PAGES * N_KV * 64)
        .map(|i| f16::from_f32(0.015 + ((i % 23) as f32) * 0.004))
        .collect();

    let (d_k, d_v, d_ks, d_vs, d_pt) = (
        g.upload(&k_bytes),
        g.upload(&v_bytes),
        g.upload(&ks_f16),
        g.upload(&vs_f16),
        g.upload(&pt),
    );
    let (h_k, h_v, h_ks, h_vs, h_pt) = (
        g.pin(&k_bytes),
        g.pin(&v_bytes),
        g.pin(&ks_f16),
        g.pin(&vs_f16),
        g.pin(&pt),
    );
    let [hk_a, hks_a, hv_a, hvs_a, hpt_a] =
        [&h_k, &h_ks, &h_v, &h_vs, &h_pt].map(|b| b.as_bytes().as_ptr() as u64);

    for (label, n_heads, counts, contig4, gate) in [
        (
            "16Q/2KV contig4",
            16usize,
            [2045i32, 2048],
            true,
            AttnGateType::Sigmoid,
        ),
        (
            "24Q/2KV contig4",
            24,
            [2043, 2048],
            true,
            AttnGateType::Swish,
        ),
        (
            "24Q/2KV scattered",
            24,
            [2041, 2047],
            false,
            AttnGateType::None,
        ),
    ] {
        let q_dim = n_heads * 256;
        let q_f16: Vec<f16> = (0..M * q_dim)
            .map(|i| f16::from_f32((((i * 17) % 41) as f32 - 20.0) * 0.05))
            .collect();
        let g_f16: Vec<f16> = (0..M * q_dim)
            .map(|i| f16::from_f32((((i * 13) % 31) as f32 - 15.0) * 0.1))
            .collect();
        let mut slots = vec![0i32; M * STRIDE];
        for (r, &cnt) in counts.iter().enumerate() {
            for j in 0..(cnt as usize) {
                slots[r * STRIDE + j] = if contig4 {
                    ((((j / 4) * 2 + (r & 1)) * 4 + (j % 4)) % (MAX_PAGES * 64)) as i32
                } else {
                    ((100 + r * 73 + j * 7) % (MAX_PAGES * 64)) as i32
                };
            }
        }
        let mut cnt_buf = [0i32; 16];
        cnt_buf[..M].copy_from_slice(&counts);
        let (d_q, d_gate, d_slots, d_counts) = (
            g.upload(&q_f16),
            g.upload(&g_f16),
            g.upload(&slots),
            g.upload(&cnt_buf),
        );
        let d_scratch = g.alloc(AttnKernels::gqa_decode_256_split_scratch_bytes(M, n_heads));
        let (d_out_ref, d_out_spl) = g.alloc_pair(M * q_dim * 2);
        let (d_u_ref, d_u_spl) = g.alloc_pair(M * q_dim * 2);
        let gate_addr = if gate == AttnGateType::None {
            0
        } else {
            d_gate.addr
        };

        let sp = GqaSparseDecode256Params {
            q_rot: d_q.addr,
            attn_gate: gate_addr,
            k_pages: d_k.addr,
            k_scales: d_ks.addr,
            v_pages: d_v.addr,
            v_scales: d_vs.addr,
            page_table: d_pt.addr,
            row_slots: d_slots.addr,
            row_counts: d_counts.addr,
            out: d_out_ref.addr,
            m: M as i32,
            n_heads: n_heads as i32,
            n_kv_heads: N_KV as i32,
            row_slot_stride: STRIDE as i32,
            ..Default::default()
        };
        let usm = GqaUsmSparseDecode256Params {
            q_rot: d_q.addr,
            attn_gate: gate_addr,
            k_pages_v: d_k.addr,
            k_scales_v: d_ks.addr,
            v_pages_v: d_v.addr,
            v_scales_v: d_vs.addr,
            page_table_v: d_pt.addr,
            k_pages_h: hk_a,
            k_scales_h: hks_a,
            v_pages_h: hv_a,
            v_scales_h: hvs_a,
            page_table_h: hpt_a,
            row_slots: d_slots.addr,
            row_counts: d_counts.addr,
            out: d_u_ref.addr,
            m: M as i32,
            n_heads: n_heads as i32,
            n_kv_heads: N_KV as i32,
            row_slot_stride: STRIDE as i32,
            vram_cap_tokens: 2048,
            ..Default::default()
        };
        let (attn, s) = (AttnKernels::new(&g.catalog), g.rt.compute().unwrap());
        attn.gqa_sparse_decode_256(s, &sp, gate, None, &[]).unwrap();
        attn.gqa_sparse_decode_256_split(
            s,
            &GqaSparseDecode256Params {
                out: d_out_spl.addr,
                ..sp
            },
            gate,
            d_scratch.addr,
            None,
            &[],
        )
        .unwrap();
        attn.gqa_usm_sparse_decode_256(s, &usm, gate, None, &[])
            .unwrap();
        attn.gqa_usm_sparse_decode_256_split(
            s,
            &GqaUsmSparseDecode256Params {
                out: d_u_spl.addr,
                ..usm
            },
            gate,
            d_scratch.addr,
            None,
            &[],
        )
        .unwrap();
        g.sync();

        let (ref_v, spl_v) = g.dl_f16_pair(d_out_ref, d_out_spl, M * q_dim);
        let (uref_v, uspl_v) = g.dl_f16_pair(d_u_ref, d_u_spl, M * q_dim);
        let (c, e, uc, ue) = (
            cosine_sim_f32(&ref_v, &spl_v),
            max_abs_err_f32(&ref_v, &spl_v),
            cosine_sim_f32(&uref_v, &uspl_v),
            max_abs_err_f32(&uref_v, &uspl_v),
        );
        eprintln!("sparse_split {label}: vram=({c:.8}, {e:.4e}) usm=({uc:.8}, {ue:.4e})");
        assert!(c >= 0.999999 && e <= 1e-3 && uc >= 0.999999 && ue <= 1e-3);
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_gdn_ping_pong_and_replay_match_sequential_state() {
    let mut g = GpuTestCtx::new();
    const NK: usize = 4;
    const NV: usize = 12;
    const V: usize = NV * 128;
    const C: usize = (2 * NK + NV) * 128;
    const S: usize = V * 128;
    let conv_w = g.upload(&f32_vec(4 * C, 3, 0.4, 0.0));
    let snap = g.upload(&f16_vec(4 * C, 31, 0.5));
    let ring = g.upload(&f16_vec(4 * C, 31, 0.5));
    let a_log = g.upload(&f32_vec(NV, 0, 0.3, -0.5));
    let dt = g.upload(&f32_vec(NV, 4, 0.1, 0.0));
    let norm = g.upload(&f32_vec(128, 5, 0.3, 0.9));
    let s0 = f32_vec(S, 7, 0.7, 0.0);

    let state = g.upload(&s0);
    let temp = g.alloc(4 * S);
    let inp = g.upload(&f16_vec(4 * C, 2000, 0.8));
    let q = g.alloc(4 * C * 2);
    let z = g.upload(&f16_vec(4 * V, 200, 1.0));
    let a = g.upload(&f16_vec(4 * NV, 300, 0.6));
    let b = g.upload(&f16_vec(4 * NV, 400, 0.6));
    let out = g.alloc(4 * V * 2);
    let ptrs = g.upload(
        &[
            conv_w.addr.to_le_bytes(),
            a_log.addr.to_le_bytes(),
            dt.addr.to_le_bytes(),
        ]
        .concat(),
    );
    let params = |t: usize, m: i32, rec_dst: u64| GdnRecurrentBatchedParams {
        qkv_conv: q.addr + (t * C * 2) as u64,
        z: z.addr + (t * V * 2) as u64,
        a: a.addr + (t * NV * 2) as u64,
        b: b.addr + (t * NV * 2) as u64,
        a_log: a_log.addr,
        dt_bias: dt.addr,
        norm_w: norm.addr,
        rec_src: state.addr,
        rec_dst,
        out: out.addr + (t * V * 2) as u64,
        m,
        num_v_heads: NV as i32,
        eps: 1e-6,
        q_scale: 0.088_388_35,
        ..Default::default()
    };
    let cat = Rc::clone(&g.catalog);
    let gdn = GdnKernels::new(&cat);
    gdn.gdn_conv1d_silu(
        g.rt.compute().unwrap(),
        &GdnConv1dArgs {
            qkv_in: inp.addr,
            conv_w: conv_w.addr,
            conv_bias: None,
            conv_state: ring.addr,
            qkv_out: q.addr,
            m: 4,
            channels: C as i32,
            ring_pos_imm: 2,
            ring_pos_dev: None,
        },
        None,
        &[],
    )
    .unwrap();
    let mut step = |t| {
        gdn.gdn_recurrent_step(
            g.rt.compute().unwrap(),
            &params(t, 1, state.addr),
            NK as i32,
            AttnGateType::Sigmoid,
            None,
            &[],
        )
        .unwrap();
        g.sync();
        g.download::<f32>(state, S)
    };
    let s1 = step(0);
    let s2 = step(1);
    let s3 = step(2);
    let s4 = step(3);
    let sequential = g.download::<u16>(out, 4 * V);
    let check_output = |actual: Vec<u16>| {
        let first = actual.iter().zip(&sequential).position(|(a, b)| a != b);
        assert_eq!(first, None, "M={} first output mismatch", actual.len() / V);
    };
    let check = |label: &str, expected: &[f32], got: Vec<f32>| {
        let first = got
            .iter()
            .zip(expected)
            .position(|(x, y)| x.to_bits() != y.to_bits());
        assert_eq!(first, None, "{label} first state mismatch");
    };
    g.write(state, &s0);
    gdn.gdn_recurrent_m2_pingpong(
        g.rt.compute().unwrap(),
        &params(0, 2, temp.addr),
        NK as i32,
        AttnGateType::Sigmoid,
        None,
        &[],
    )
    .unwrap();
    g.sync();
    check("M2 S1", &s1, g.download(state, S));
    check("M2 S2", &s2, g.download(temp, S));
    check_output(g.download(out, 2 * V));

    let mut batch = |m: usize, expected: &[f32]| {
        g.write(state, &s0);
        gdn.gdn_recurrent_batched_pingpong(
            g.rt.compute().unwrap(),
            &params(0, m as i32, temp.addr),
            NK as i32,
            AttnGateType::Sigmoid,
            None,
            &[],
        )
        .unwrap();
        g.sync();
        check(&format!("M{m} S{m}"), expected, g.download(temp, S));
        check(&format!("M{m} source"), &s0, g.download(state, S));
        check_output(g.download(out, m * V));
    };
    batch(3, &s3);
    batch(4, &s4);

    // Start two slots before the ring wraps, then reject the last one to three rows.
    let mut replay = |n, expected: &[f32]| {
        gdn.gdn_restore_and_replay_36l(
            g.rt.compute().unwrap(),
            &GdnRestoreReplay36lParams {
                conv_snap: snap.addr,
                rec_snap: state.addr,
                conv_base: ring.addr,
                rec_base: temp.addr,
                replay_qkv: inp.addr,
                replay_a: a.addr,
                replay_b: b.addr,
                d_layer_weights: ptrs.addr,
                n_valid: n,
                replay_max_m: 4,
                pos_start: 2,
                num_v_heads: NV as i32,
                eps: 1e-6,
                ..Default::default()
            },
            1,
            NK as i32,
            None,
            &[],
        )
        .unwrap();
        g.sync();
        check(&format!("replay S{n}"), expected, g.download(temp, S));
    };
    replay(1, &s1);
    replay(2, &s2);
    replay(3, &s3);

    // Use a batch width different from the V/K head ratio.
    g.write(state, &s0);
    gdn.gdn_recurrent_step(
        g.rt.compute().unwrap(),
        &params(0, 4, state.addr),
        NK as i32,
        AttnGateType::Sigmoid,
        None,
        &[],
    )
    .unwrap();
    g.sync();
    check("in-place M4 S4", &s4, g.download(state, S));
    check_output(g.download(out, 4 * V));

    let ungated = |row, width| GdnRecurrentBatchedParams {
        z: 0,
        ..params(row, width, state.addr)
    };
    g.write(state, &s0);
    gdn.gdn_recurrent_step(
        g.rt.compute().unwrap(),
        &ungated(0, 3),
        NK as i32,
        AttnGateType::None,
        None,
        &[],
    )
    .unwrap();
    g.sync();
    check("ungated M3 S3", &s3, g.download(state, S));
    let batch_output = g.download::<u16>(out, 3 * V);
    g.write(state, &s0);
    let mut ungated_step = |row| {
        gdn.gdn_recurrent_step(
            g.rt.compute().unwrap(),
            &ungated(row, 1),
            NK as i32,
            AttnGateType::None,
            None,
            &[],
        )
        .unwrap();
    };
    ungated_step(0);
    ungated_step(1);
    ungated_step(2);
    g.sync();
    assert_eq!(batch_output, g.download::<u16>(out, 3 * V));
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_qwen4_dhc_verify_rows_match_decode() {
    let mut g = GpuTestCtx::new();
    const H: usize = 2048;
    let dhc = Dhc4Fixture::new(&mut g, DhcWeightFormat::W4A16, 4, H, 256, 256, 1e-6);
    let input = f16_vec(4 * H, 8951, 0.7);
    g.write(dhc.d_x_hc, &input.repeat(4));
    let mut run = |m: usize| {
        MiscKernels::new(&g.catalog)
            .dhc4_fused_2k(g.rt.compute().unwrap(), &dhc.args(m), None, &[])
            .unwrap();
        g.sync();
        [
            g.download::<u16>(dhc.d_normed, m * 4 * H),
            g.download::<u16>(dhc.d_out_post, m * 8),
            g.download::<u16>(dhc.d_mid_pad, m * 256),
            g.download::<u16>(dhc.d_out_mixed, m * H),
        ]
    };
    let single = run(1);
    let mut compare = |m| {
        let results = run(m);
        let check = |i: usize, name: &str| {
            let n = results[i]
                .iter()
                .zip(single[i].iter().cycle())
                .filter(|(x, y)| x != y)
                .count();
            assert_eq!(n, 0, "DHC M={m}, {name}");
        };
        check(0, "RMSNorm");
        check(1, "inject weights");
        check(2, "down");
        check(3, "mixed");
    };
    compare(2);
    compare(3);
    compare(4);
    g.finish();
}

use std::rc::Rc;

use half::f16;
use xedeek_gpu::{
    AttnGateType, AttnKernels, DhcWeightFormat, FusedQknormRopeKvwriteParams,
    GdnAbConv1dSiluParams, GdnConv1dArgs, GdnKernels, GdnRestoreReplay36lParams, Gqa256Params,
    GqaSparseDecode256Params, GqaUsmSparseDecode256Params, KvQuantMode, MiscKernels, PagedKvBufs,
    QknormPropeKvwriteWithIdxParams, QsaIndexerPrepQkParams,
};

use crate::harness::{
    assert_parity, assert_rows_match_single, cosine_sim_f32, f16_vec, f32_vec, max_abs_err_f32,
    paged_kv, pod, GpuTestCtx, SparseKvFixture,
};
use crate::refs::{ref_qwen38_qknorm_prope_and_gqa_decode, Dhc4Fixture, GdnFixture};

fn qknorm_prope_params(
    qkv: u64,
    norms: (u64, u64),
    rope: (u64, u64),
    q_out: u64,
    kv: PagedKvBufs,
    d: (i32, usize, usize),
) -> FusedQknormRopeKvwriteParams {
    pod!(FusedQknormRopeKvwriteParams;
        qkv = qkv, q_norm = norms.0, k_norm = norms.1, rope_cos = rope.0, rope_sin = rope.1,
        q_out = q_out, k_pages = kv.k_pages, k_scales = kv.k_scales, v_pages = kv.v_pages,
        v_scales = kv.v_scales, page_table = kv.page_table, pos_start_imm = d.0,
        n_heads = d.1 as i32, n_kv_heads = d.2 as i32, eps = 1e-6)
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_family3_dhc4_fused_2k() {
    let mut g = GpuTestCtx::new();
    for (hidden, lr, ukp, ms, tol, cos, post_tol) in [
        (
            2560usize,
            320usize,
            384usize,
            &[1usize, 3][..],
            0.02f32,
            0.9999f64,
            0.01f32,
        ),
        (2048, 256, 256, &[1][..], 1e-2, 0.99999, 1e-4),
    ] {
        let dhc = Dhc4Fixture::new(&mut g, DhcWeightFormat::W4A16, 3, hidden, lr, ukp, 1e-6);
        for &m in ms {
            dhc.verify_w4(
                &mut g,
                m,
                &format!("dhc4_fused_2k H={hidden} M={m}"),
                tol,
                cos,
                post_tol,
            );
        }
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_family4_gdn_conv1d_and_recurrent() {
    let mut g = GpuTestCtx::new();
    let mut fx = GdnFixture::new(&mut g, 4, 12, 4);
    let mut ring_pos = 2i32;
    for m in [1usize, 3] {
        let qkv_in = f16_vec(m * fx.channels, ring_pos as usize * 1000, 0.8);
        let (z, a, b) = (
            f16_vec(m * fx.v_dim, 200, 1.0),
            f16_vec(m * fx.nv, 300, 0.6),
            f16_vec(m * fx.nv, 400, 0.6),
        );
        g.write(fx.io[0], &qkv_in);
        g.write(fx.io[2], &z);
        g.write(fx.io[4], &a);
        g.write(fx.io[5], &b);
        GdnKernels::new(&g.catalog)
            .gdn_conv1d_silu(
                g.rt.compute().unwrap(),
                &fx.conv_args(m, ring_pos, true),
                None,
                &[],
            )
            .unwrap();
        fx.run_step(&mut g, 0, m as i32, fx.st[6].addr, AttnGateType::Sigmoid);
        g.sync();
        let (exp_conv, exp_out) = fx.ref_step(&qkv_in, &z, &a, &b, m, ring_pos);
        assert!(cosine_sim_f32(&g.download_f16(fx.io[1], m * fx.channels), &exp_conv) >= 0.99999);
        assert_parity(
            &format!("GDN recurrent M={m}"),
            &g.download_f16(fx.io[3], m * fx.v_dim),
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
    const NH: usize = 24;
    const NKV: usize = 2;
    const HD: usize = 256;
    const PREFILL_M: usize = 5;
    const SEQ_LEN: usize = PREFILL_M + 1;
    const Q_DIM: usize = NH * HD;
    const QKV_DIM: usize = (NH + 2 * NKV) * HD;

    let (qkv_seq, attn_gate) = (f16_vec(SEQ_LEN * QKV_DIM, 9, 1.1), f16_vec(Q_DIM, 777, 1.5));
    let (q_norm, k_norm) = (f32_vec(HD, 0, 0.3, 0.8), f32_vec(HD, 50, 0.3, 0.9));
    let rope_cos: Vec<f32> = (0..SEQ_LEN * 32).map(|i| (i as f32 * 0.07).cos()).collect();
    let rope_sin: Vec<f32> = (0..SEQ_LEN * 32).map(|i| (i as f32 * 0.07).sin()).collect();
    let (d_qkv, d_gate, d_qn, d_kn) = (
        g.up(&qkv_seq),
        g.up(&attn_gate),
        g.up(&q_norm),
        g.up(&k_norm),
    );
    let (d_cos, d_sin, d_pt) = (g.up(&rope_cos), g.up(&rope_sin), g.up(&[1i32, 0]));
    let (d_q_rot, d_attn_out) = (g.alloc(PREFILL_M * Q_DIM * 2).addr, g.alloc(Q_DIM * 2));
    let ((d_kp, d_vp), (d_ks, d_vs)) = (
        g.alloc_pair(2 * NKV * 64 * HD),
        g.alloc_pair(2 * NKV * 64 * 2),
    );
    let kv = paged_kv(d_kp.addr, d_ks.addr, d_vp.addr, d_vs.addr, d_pt);
    {
        let (attn, c) = (AttnKernels::new(&g.catalog), g.rt.compute().unwrap());
        for (pos, m) in [(0usize, PREFILL_M), (PREFILL_M, 1)] {
            let p = qknorm_prope_params(
                d_qkv + (pos * QKV_DIM * 2) as u64,
                (d_qn, d_kn),
                (d_cos, d_sin),
                d_q_rot,
                kv,
                (pos as i32, NH, NKV),
            );
            attn.qknorm_prope_kvwrite(c, &p, m as i32, KvQuantMode::Q8_0, None, &[])
                .unwrap();
        }
        let gqa = pod!(Gqa256Params;
            q_rot = d_q_rot, attn_gate = d_gate, k_pages = kv.k_pages, k_scales = kv.k_scales,
            v_pages = kv.v_pages, v_scales = kv.v_scales, page_table = kv.page_table, out = d_attn_out.addr,
            m = 1, pos_start_imm = PREFILL_M as i32, n_heads = NH as i32, n_kv_heads = NKV as i32);
        attn.gqa_decode_256(c, &gqa, AttnGateType::Sigmoid, KvQuantMode::Q8_0, None, &[])
            .unwrap();
    }
    let exp = ref_qwen38_qknorm_prope_and_gqa_decode(
        &qkv_seq, &attn_gate, &q_norm, &k_norm, &rope_cos, &rope_sin, SEQ_LEN, NH, NKV, 1e-6,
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
    for (h, lr, ukp) in [(2048usize, 256usize, 256usize), (2560, 320, 384)] {
        let dhc = Dhc4Fixture::new(&mut g, DhcWeightFormat::Q8_0, 3, h, lr, ukp, 1e-6);
        let (d_normed_u, d_gate_u) = g.alloc_pair(3 * 4 * h * 2);
        let [d_mid_u, d_mid_pad_u, d_out_u, d_post_u] =
            [3 * lr * 2, 3 * ukp * 2, 3 * h * 2, 3 * 16].map(|b| g.alloc(b));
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
                    Some(d_post_u.addr),
                    h as i32,
                    1e-6,
                    m as i32,
                )
                .unwrap();
            }
            g.launch_q8_linear(
                d_normed_u,
                dhc.d_w[0],
                dhc.d_w[1],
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
                dhc.d_w[2],
                dhc.d_w[3],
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
                    d_out_u.addr,
                    h as i32,
                    m as i32,
                )
                .unwrap();
            g.sync();
            g.assert_f16_pair(
                &format!("dhc4_q8_fused_2k H={h} M={m}"),
                dhc.d_out[2],
                d_out_u,
                m * h,
                1e-2,
                0.9999,
            );
            assert!(
                max_abs_err_f32(
                    &g.download::<f32>(dhc.d_out[3], m * 4),
                    &g.download::<f32>(d_post_u, m * 4)
                ) <= 1e-2
            );
        }
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU and compiled .zebin_pack"]
fn live_a770_gdn_ab_conv1d_silu_fused_parity() {
    let mut g = GpuTestCtx::new();
    let (nv, hidden, channels, ring_pos) = (32usize, 2048usize, 8192usize, 5i32);
    let h_st_init = f16_vec(4 * channels, 310_000, 0.2);
    let (d_x, d_wa, d_wb) = (
        g.up(&f16_vec(2 * hidden, 100, 0.25)),
        g.up(&f16_vec(nv * hidden, 2000, 0.05)),
        g.up(&f16_vec(nv * hidden, 90_000, 0.05)),
    );
    let (d_qkv_in, d_conv_w) = (
        g.up(&f16_vec(2 * channels, 180_000, 0.2)),
        g.up(&f32_vec(4 * channels, 250_000, 0.15, 0.0)),
    );
    let ((d_a_f, d_a_u), (d_b_f, d_b_u)) = (g.alloc_pair(2 * nv * 2), g.alloc_pair(2 * nv * 2));
    let ((d_st_f, d_st_u), (d_qkv_f, d_qkv_u)) = (
        g.alloc_pair(4 * channels * 2),
        g.alloc_pair(2 * channels * 2),
    );
    for m in [1usize, 2] {
        g.write(d_st_f, &h_st_init);
        g.write(d_st_u, &h_st_init);
        let ab = pod!(GdnAbConv1dSiluParams;
            x = d_x, wa = d_wa, wb = d_wb, out_a = d_a_f.addr, out_b = d_b_f.addr, qkv_in = d_qkv_in,
            conv_w = d_conv_w, conv_state = d_st_f.addr, qkv_out = d_qkv_f.addr, num_v_heads = nv as i32,
            hidden = hidden as i32, channels = channels as i32, ring_pos_imm = ring_pos);
        let conv = pod!(exact GdnConv1dArgs;
            qkv_in = d_qkv_in, conv_w = d_conv_w, conv_bias = None, conv_state = d_st_u.addr,
            qkv_out = d_qkv_u.addr, m = m as i32, channels = channels as i32, ring_pos_imm = ring_pos, ring_pos_dev = None);
        {
            let (gdn, c) = (GdnKernels::new(&g.catalog), g.rt.compute().unwrap());
            gdn.gdn_ab_conv1d_silu_fused(c, &ab, m as i32, None, &[])
                .unwrap();
            gdn.gdn_ab_proj_f16(
                c,
                d_x,
                d_wa,
                d_wb,
                d_a_u.addr,
                d_b_u.addr,
                nv as i32,
                hidden as i32,
                m as i32,
            )
            .unwrap();
            gdn.gdn_conv1d_silu(c, &conv, None, &[]).unwrap();
        }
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
        g.assert_bit_exact_bytes(
            &format!("gdn_ab_conv1d M={m}"),
            &[("conv_state", d_st_f, d_st_u, 4 * channels * 2)],
        );
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "existing long integration test function"
)]
fn live_qwen38_qknorm_prope_kvwrite_with_idx_parity() {
    let mut g = GpuTestCtx::new();
    const NH: usize = 16;
    const NKV: usize = 2;
    const HD: usize = 256;
    const Q_DIM: usize = NH * HD;
    const QKV_DIM: usize = (NH + 2 * NKV) * HD;
    const IDX_HD: usize = 128;

    let k_idx_init = f32_vec(4 * IDX_HD, 501, 0.5, 0.0);
    let (mut rope_cos, mut rope_sin) = (vec![0.0f32; 16 * 32], vec![0.0f32; 16 * 32]);
    for pos in 0..16 {
        for i in 0..32 {
            let (s, c) = ((pos as f32) / 10000.0f32.powf((2 * i) as f32 / 64.0)).sin_cos();
            (rope_cos[pos * 32 + i], rope_sin[pos * 32 + i]) = (c, s);
        }
    }
    let (kv_page_b, kv_scale_b, idx_b) = (2 * NKV * 64 * HD, 2 * NKV * 64 * 2, 4 * IDX_HD * 4);
    let (d_qkv, d_qn, d_kn) = (
        g.up(&f16_vec(2 * QKV_DIM, 11, 1.2)),
        g.up(&f32_vec(HD, 37, 0.25, 0.8)),
        g.up(&f32_vec(HD, 71, 0.25, 0.8)),
    );
    let (d_cos, d_sin, d_pt) = (g.up(&rope_cos), g.up(&rope_sin), g.up(&[0i32, 1]));
    let (d_iqk, d_iqn, d_ikn) = (
        g.up(&f16_vec(2 * 5 * IDX_HD, 113, 1.2)),
        g.up(&f32_vec(IDX_HD, 151, 0.2, 0.9)),
        g.up(&f32_vec(IDX_HD, 193, 0.2, 0.9)),
    );
    let ((d_qr_f, d_qr_u), (d_kp_f, d_kp_u), (d_ks_f, d_ks_u)) = (
        g.alloc_pair(2 * Q_DIM * 2),
        g.alloc_pair(kv_page_b),
        g.alloc_pair(kv_scale_b),
    );
    let ((d_vp_f, d_vp_u), (d_vs_f, d_vs_u)) = (g.alloc_pair(kv_page_b), g.alloc_pair(kv_scale_b));
    let ((d_qi_f, d_qi_u), (d_ki_f, d_ki_u)) = (g.alloc_pair(idx_b), g.alloc_pair(idx_b));
    let kv_u = paged_kv(d_kp_u.addr, d_ks_u.addr, d_vp_u.addr, d_vs_u.addr, d_pt);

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
        let norms = if has_qk_norm { (d_qn, d_kn) } else { (0, 0) };
        let fused = pod!(QknormPropeKvwriteWithIdxParams;
            qkv = d_qkv, q_norm = norms.0, k_norm = norms.1, rope_cos = d_cos, rope_sin = d_sin,
            q_out = d_qr_f.addr, k_pages = d_kp_f.addr, k_scales = d_ks_f.addr, v_pages = d_vp_f.addr,
            v_scales = d_vs_f.addr, page_table = d_pt, idx_qk_f16 = d_iqk, idx_q_norm = d_iqn,
            idx_k_norm = d_ikn, q_idx_out = if write_q_idx { d_qi_f.addr } else { 0 },
            k_idx_cache = d_ki_f.addr, pos_start_imm = pos_start, n_heads = NH as i32,
            n_kv_heads = NKV as i32, m = m, idx_compress = 4, eps = 1e-6);
        let idx_p = pod!(QsaIndexerPrepQkParams;
            qk_f16 = d_iqk, q_norm = d_iqn, k_norm = d_ikn,
            q_idx_out = if write_q_idx { d_qi_u.addr } else { 0 },
            k_idx_cache = d_ki_u.addr, m = m, pos_start_imm = pos_start, compress = 4, eps = 1e-6);
        {
            let (attn, c) = (AttnKernels::new(&g.catalog), g.rt.compute().unwrap());
            attn.qknorm_prope_kvwrite_with_idx(c, &fused, KvQuantMode::Q8_0, None, &[])
                .unwrap();
            attn.qknorm_prope_kvwrite(
                c,
                &qknorm_prope_params(
                    d_qkv,
                    norms,
                    (d_cos, d_sin),
                    d_qr_u.addr,
                    kv_u,
                    (pos_start, NH, NKV),
                ),
                m,
                KvQuantMode::Q8_0,
                None,
                &[],
            )
            .unwrap();
            attn.qsa_indexer_prep_qk(c, &idx_p).unwrap();
        }
        g.sync();
        g.assert_bit_exact_bytes(
            label,
            &[
                ("q_rot", d_qr_f, d_qr_u, (m as usize) * Q_DIM * 2),
                ("k_pages", d_kp_f, d_kp_u, kv_page_b),
                ("k_scales", d_ks_f, d_ks_u, kv_scale_b),
                ("v_pages", d_vp_f, d_vp_u, kv_page_b),
                ("v_scales", d_vs_f, d_vs_u, kv_scale_b),
                ("k_idx_cache", d_ki_f, d_ki_u, idx_b),
                ("q_idx_out", d_qi_f, d_qi_u, idx_b),
            ],
        );
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "existing long integration test function"
)]
fn live_a770_gqa_sparse_split_parity() {
    let mut g = GpuTestCtx::new();
    const M: usize = 2;
    const NKV: usize = 2;
    const MAX_P: usize = 64;
    const STRIDE: usize = 2048;

    let pt = (0..MAX_P).map(|i| ((i * 17 + 3) % MAX_P) as i32).collect();
    let fx = SparseKvFixture::build(MAX_P, NKV, pt);
    let ([dk, dv, dks, dvs], dpt) = fx.upload_vram(&mut g, None);
    let (_h_keep, _hpt, kv_h) = fx.pin_host(&mut g, 0);
    let kv_v = paged_kv(dk.addr, dks.addr, dv.addr, dvs.addr, dpt.addr);

    for (label, nh, counts, contig4, gate) in [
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
        let q_dim = nh * 256;
        let (q_f16, g_f16) = SparseKvFixture::mk_q_gate(M, nh);
        let mut slots = vec![0i32; M * STRIDE];
        for (r, &cnt) in counts.iter().enumerate() {
            for j in 0..(cnt as usize) {
                slots[r * STRIDE + j] = if contig4 {
                    ((((j / 4) * 2 + (r & 1)) * 4 + (j % 4)) % (MAX_P * 64)) as i32
                } else {
                    ((100 + r * 73 + j * 7) % (MAX_P * 64)) as i32
                };
            }
        }
        let mut cnt_buf = [0i32; 16];
        cnt_buf[..M].copy_from_slice(&counts);
        let (d_q, d_gate, d_slots, d_counts) =
            (g.up(&q_f16), g.up(&g_f16), g.up(&slots), g.up(&cnt_buf));
        let d_scratch = g
            .alloc(AttnKernels::gqa_decode_256_split_scratch_bytes(M, nh))
            .addr;
        let ((d_out_ref, d_out_spl), (d_u_ref, d_u_spl)) =
            (g.alloc_pair(M * q_dim * 2), g.alloc_pair(M * q_dim * 2));
        let ga = if gate == AttnGateType::None {
            0
        } else {
            d_gate
        };
        let sp = SparseKvFixture::sparse_params(
            kv_v,
            (d_q, ga, d_out_ref.addr),
            (d_slots, d_counts),
            (M, nh, NKV, STRIDE),
        );
        let usm = SparseKvFixture::usm_params(
            kv_v,
            kv_h,
            (d_q, ga, d_u_ref.addr),
            (d_slots, d_counts),
            (M, nh, NKV, STRIDE),
            2048,
        );
        {
            let (attn, s) = (AttnKernels::new(&g.catalog), g.rt.compute().unwrap());
            attn.gqa_sparse_decode_256(s, &sp, gate, KvQuantMode::Q8_0, None, &[])
                .unwrap();
            attn.gqa_sparse_decode_256_split(
                s,
                &pod!(GqaSparseDecode256Params; ..sp; out = d_out_spl.addr),
                gate,
                KvQuantMode::Q8_0,
                d_scratch,
                None,
                &[],
            )
            .unwrap();
            attn.gqa_usm_sparse_decode_256(s, &usm, gate, KvQuantMode::Q8_0, None, &[])
                .unwrap();
            attn.gqa_usm_sparse_decode_256_split(
                s,
                &pod!(GqaUsmSparseDecode256Params; ..usm; out = d_u_spl.addr),
                gate,
                KvQuantMode::Q8_0,
                d_scratch,
                None,
                &[],
            )
            .unwrap();
        }
        g.sync();
        g.assert_f16_pair(
            &format!("sparse_split_vram {label}"),
            d_out_ref,
            d_out_spl,
            M * q_dim,
            1e-3,
            0.999999,
        );
        g.assert_f16_pair(
            &format!("sparse_split_usm {label}"),
            d_u_ref,
            d_u_spl,
            M * q_dim,
            1e-3,
            0.999999,
        );
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
#[expect(
    clippy::too_many_lines,
    reason = "existing long integration test function"
)]
fn live_a770_gdn_ping_pong_and_replay_match_sequential_state() {
    let mut g = GpuTestCtx::new();
    let fx = GdnFixture::new(&mut g, 4, 12, 4);
    let s0 = f32_vec(fx.state_elems, 7, 0.7, 0.0);
    g.write(fx.st[6], &s0);
    let (snap, temp) = (g.up(&fx.conv_state), g.alloc(4 * fx.state_elems));
    g.write(fx.io[0], &f16_vec(4 * fx.channels, 2000, 0.8));
    g.write(fx.io[2], &f16_vec(4 * fx.v_dim, 200, 1.0));
    g.write(fx.io[4], &f16_vec(4 * fx.nv, 300, 0.6));
    g.write(fx.io[5], &f16_vec(4 * fx.nv, 400, 0.6));
    let ptrs = g.up(&[
        fx.st[0].addr.to_le_bytes(),
        fx.st[3].addr.to_le_bytes(),
        fx.st[4].addr.to_le_bytes(),
    ]
    .concat());
    let cat = Rc::clone(&g.catalog);
    let gdn = GdnKernels::new(&cat);
    gdn.gdn_conv1d_silu(
        g.rt.compute().unwrap(),
        &fx.conv_args(4, 2, false),
        None,
        &[],
    )
    .unwrap();

    let [s1, s2, s3, s4] = [0, 1, 2, 3].map(|t| {
        fx.run_step(&mut g, t, 1, fx.st[6].addr, AttnGateType::Sigmoid);
        g.sync();
        g.download::<f32>(fx.st[6], fx.state_elems)
    });
    let sequential = g.download::<u16>(fx.io[3], 4 * fx.v_dim);
    let chk_out = |actual: Vec<u16>| {
        assert_eq!(
            actual.iter().zip(&sequential).position(|(a, b)| a != b),
            None,
            "M={} out mismatch",
            actual.len() / fx.v_dim
        );
    };
    let chk_st = |lbl: &str, exp: &[f32], got: Vec<f32>| {
        assert_eq!(
            got.iter()
                .zip(exp)
                .position(|(x, y)| x.to_bits() != y.to_bits()),
            None,
            "{lbl} state mismatch"
        );
    };

    g.write(fx.st[6], &s0);
    gdn.gdn_recurrent_m2_pingpong(
        g.rt.compute().unwrap(),
        &fx.rec_params(0, 2, temp.addr, true),
        fx.nk as i32,
        AttnGateType::Sigmoid,
        None,
        &[],
    )
    .unwrap();
    g.sync();
    chk_st("M2 S1", &s1, g.download(fx.st[6], fx.state_elems));
    chk_st("M2 S2", &s2, g.download(temp, fx.state_elems));
    chk_out(g.download(fx.io[3], 2 * fx.v_dim));

    for (m, expected) in [(3usize, &s3), (4, &s4)] {
        g.write(fx.st[6], &s0);
        gdn.gdn_recurrent_batched_pingpong(
            g.rt.compute().unwrap(),
            &fx.rec_params(0, m as i32, temp.addr, true),
            fx.nk as i32,
            AttnGateType::Sigmoid,
            None,
            &[],
        )
        .unwrap();
        g.sync();
        chk_st(
            &format!("M{m} S{m}"),
            expected,
            g.download(temp, fx.state_elems),
        );
        chk_st(
            &format!("M{m} src"),
            &s0,
            g.download(fx.st[6], fx.state_elems),
        );
        chk_out(g.download(fx.io[3], m * fx.v_dim));
    }

    // Start two slots before ring wrap, then reject the last one to three rows.
    for (n, expected) in [(1i32, &s1), (2, &s2), (3, &s3)] {
        let rp = pod!(GdnRestoreReplay36lParams;
            conv_snap = snap, rec_snap = fx.st[6].addr, conv_base = fx.st[2].addr, rec_base = temp.addr,
            replay_qkv = fx.io[0].addr, replay_a = fx.io[4].addr, replay_b = fx.io[5].addr,
            d_layer_weights = ptrs, n_valid = n, replay_max_m = 4, pos_start = 2,
            num_v_heads = fx.nv as i32, eps = GdnFixture::EPS);
        gdn.gdn_restore_and_replay_36l(g.rt.compute().unwrap(), &rp, 1, fx.nk as i32, None, &[])
            .unwrap();
        g.sync();
        chk_st(
            &format!("replay S{n}"),
            expected,
            g.download(temp, fx.state_elems),
        );
    }

    // In-place M=4 + ungated M=3 parity.
    g.write(fx.st[6], &s0);
    fx.run_step(&mut g, 0, 4, fx.st[6].addr, AttnGateType::Sigmoid);
    g.sync();
    chk_st("in-place M4 S4", &s4, g.download(fx.st[6], fx.state_elems));
    chk_out(g.download(fx.io[3], 4 * fx.v_dim));

    g.write(fx.st[6], &s0);
    fx.run_step(&mut g, 0, 3, fx.st[6].addr, AttnGateType::None);
    g.sync();
    chk_st("ungated M3 S3", &s3, g.download(fx.st[6], fx.state_elems));
    let batch_output = g.download::<u16>(fx.io[3], 3 * fx.v_dim);
    g.write(fx.st[6], &s0);
    for row in 0..3 {
        fx.run_step(&mut g, row, 1, fx.st[6].addr, AttnGateType::None);
    }
    g.sync();
    assert_eq!(batch_output, g.download::<u16>(fx.io[3], 3 * fx.v_dim));
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_qwen4_dhc_verify_rows_match_decode() {
    let mut g = GpuTestCtx::new();
    const H: usize = 2048;
    let dhc = Dhc4Fixture::new(&mut g, DhcWeightFormat::W4A16, 4, H, 256, 256, 1e-6);
    g.write(dhc.d_x_hc, &f16_vec(4 * H, 8951, 0.7).repeat(4));
    let mut run = |m: usize| {
        MiscKernels::new(&g.catalog)
            .dhc4_fused_2k(g.rt.compute().unwrap(), &dhc.args(m), None, &[])
            .unwrap();
        g.sync();
        [
            g.download::<u16>(dhc.d_out[0], m * 4 * H),
            g.download::<u16>(dhc.d_out[3], m * 8),
            g.download::<u16>(dhc.d_out[1], m * 256),
            g.download::<u16>(dhc.d_out[2], m * H),
        ]
    };
    let single = run(1);
    for m in [2usize, 3, 4] {
        let results = run(m);
        for (i, name) in ["RMSNorm", "inject weights", "down", "mixed"]
            .iter()
            .enumerate()
        {
            assert_rows_match_single(&format!("DHC M={m}, {name}"), &single[i], &results[i]);
        }
    }
    g.finish();
}

fn dequant_kv_slot256(
    pages_u8: &[u8],
    scales_f16: &[f16],
    slot_off: usize,
    is_q4: bool,
) -> Vec<f32> {
    if !is_q4 {
        let sc = scales_f16[slot_off].to_f32();
        return pages_u8[slot_off * 256..(slot_off + 1) * 256]
            .iter()
            .map(|&q| f32::from(q as i8) * sc)
            .collect();
    }
    let sz: Vec<f32> = scales_f16[slot_off * 16..(slot_off + 1) * 16]
        .iter()
        .map(|h| h.to_f32())
        .collect();
    let p = &pages_u8[slot_off * 128..(slot_off + 1) * 128];
    let mut out = vec![0.0f32; 256];
    for blk in 0..2 {
        let (pb, sb, db) = (blk * 64, blk * 8, blk * 128);
        for i in 0..32 {
            out[db + i] = f32::from(p[pb + i] & 0x0F) * sz[sb] + sz[sb + 4];
            out[db + 32 + i] = f32::from(p[pb + 32 + i] & 0x0F) * sz[sb + 1] + sz[sb + 5];
            out[db + 64 + i] = f32::from((p[pb + i] >> 4) & 0x0F) * sz[sb + 2] + sz[sb + 6];
            out[db + 96 + i] = f32::from((p[pb + 32 + i] >> 4) & 0x0F) * sz[sb + 3] + sz[sb + 7];
        }
    }
    out
}

#[expect(
    clippy::too_many_lines,
    reason = "existing long integration test function"
)]
fn check_gqa256_lowbit_mode(g: &mut GpuTestCtx, kv_quant: KvQuantMode) {
    const NH: usize = 16;
    const NKV: usize = 2;
    const HD: usize = 256;
    const PREFILL_M: usize = 16;
    const SEQ_LEN: usize = PREFILL_M + 1;
    const Q_DIM: usize = NH * HD;
    const QKV_DIM: usize = (NH + 2 * NKV) * HD;
    const GUARD_PAGES: usize = 3; // physical page 0 is zero-guarded; page_table = [2, 1]

    let (k_q4, v_q4) = (kv_quant.k_is_q4(), kv_quant.v_is_q4());
    let (qkv_seq, gate_seq) = (
        f16_vec(SEQ_LEN * QKV_DIM, 13, 0.9),
        f16_vec(SEQ_LEN * Q_DIM, 733, 1.2),
    );
    let (q_norm, k_norm) = (f32_vec(HD, 5, 0.25, 0.9), f32_vec(HD, 61, 0.25, 0.9));
    let cos: Vec<f32> = (0..SEQ_LEN * 32).map(|i| (i as f32 * 0.05).cos()).collect();
    let sin: Vec<f32> = (0..SEQ_LEN * 32).map(|i| (i as f32 * 0.05).sin()).collect();
    let pt = [2i32, 1];
    let (k_pb, k_sb) = (
        GUARD_PAGES * NKV * 64 * if k_q4 { 128 } else { 256 },
        GUARD_PAGES * NKV * 64 * if k_q4 { 32 } else { 2 },
    );
    let (v_pb, v_sb) = (
        GUARD_PAGES * NKV * 64 * if v_q4 { 128 } else { 256 },
        GUARD_PAGES * NKV * 64 * if v_q4 { 32 } else { 2 },
    );

    let (d_qkv, d_gate, d_qn, d_kn) = (
        g.up(&qkv_seq),
        g.up(&gate_seq),
        g.up(&q_norm),
        g.up(&k_norm),
    );
    let (d_cos, d_sin, d_pt) = (g.up(&cos), g.up(&sin), g.upload(&pt));
    let (d_q_rot, d_pf_out) = (
        g.alloc_zeroed(SEQ_LEN * Q_DIM * 2),
        g.alloc_zeroed(PREFILL_M * Q_DIM * 2),
    );
    let [d_dec_out, d_split_out, d_sp_out, d_sp_split_out, d_pf_chk] =
        [Q_DIM * 2; 5].map(|b| g.alloc_zeroed(b));
    let (d_kp, d_ks, d_vp, d_vs) = (
        g.alloc_zeroed(k_pb),
        g.alloc_zeroed(k_sb),
        g.alloc_zeroed(v_pb),
        g.alloc_zeroed(v_sb),
    );
    let d_scratch = g
        .alloc_zeroed(AttnKernels::gqa_decode_256_split_scratch_bytes(1, NH))
        .addr;
    let slots: Vec<i32> = (0..SEQ_LEN as i32).collect();
    let (d_slots, d_counts) = (g.up(&slots), g.up(&[SEQ_LEN as i32]));
    let kv = paged_kv(d_kp.addr, d_ks.addr, d_vp.addr, d_vs.addr, d_pt.addr);
    let last_off = (PREFILL_M * Q_DIM * 2) as u64;
    let pf_last_off = ((PREFILL_M - 1) * Q_DIM * 2) as u64;
    {
        let (attn, c) = (AttnKernels::new(&g.catalog), g.rt.compute().unwrap());
        let wr_pf = qknorm_prope_params(
            d_qkv,
            (d_qn, d_kn),
            (d_cos, d_sin),
            d_q_rot.addr,
            kv,
            (0, NH, NKV),
        );
        attn.qknorm_prope_kvwrite(c, &wr_pf, PREFILL_M as i32, kv_quant, None, &[])
            .unwrap();
        let pf = pod!(Gqa256Params;
            q_rot = d_q_rot.addr, attn_gate = d_gate, k_pages = kv.k_pages, k_scales = kv.k_scales,
            v_pages = kv.v_pages, v_scales = kv.v_scales, page_table = kv.page_table, out = d_pf_out.addr,
            m = PREFILL_M as i32, pos_start_imm = 0, n_heads = NH as i32, n_kv_heads = NKV as i32);
        attn.gqa_prefill_256(c, &pf, AttnGateType::Sigmoid, kv_quant)
            .unwrap();
        let pf_dec = pod!(Gqa256Params; ..pf;
            q_rot = d_q_rot.addr + pf_last_off, attn_gate = d_gate + pf_last_off,
            out = d_pf_chk.addr, m = 1, pos_start_imm = (PREFILL_M - 1) as i32);
        attn.gqa_decode_256(c, &pf_dec, AttnGateType::Sigmoid, kv_quant, None, &[])
            .unwrap();
        let wr_dec = qknorm_prope_params(
            d_qkv + (PREFILL_M * QKV_DIM * 2) as u64,
            (d_qn, d_kn),
            (d_cos, d_sin),
            d_q_rot.addr + last_off,
            kv,
            (PREFILL_M as i32, NH, NKV),
        );
        attn.qknorm_prope_kvwrite(c, &wr_dec, 1, kv_quant, None, &[])
            .unwrap();
        let dec = pod!(Gqa256Params; ..pf;
            q_rot = d_q_rot.addr + last_off, attn_gate = d_gate + last_off,
            out = d_dec_out.addr, m = 1, pos_start_imm = PREFILL_M as i32);
        attn.gqa_decode_256(c, &dec, AttnGateType::Sigmoid, kv_quant, None, &[])
            .unwrap();
        attn.gqa_decode_256_split(
            c,
            &pod!(Gqa256Params; ..dec; out = d_split_out.addr),
            AttnGateType::Sigmoid,
            kv_quant,
            d_scratch,
            None,
            None,
            &[],
        )
        .unwrap();
        let sp = SparseKvFixture::sparse_params(
            kv,
            (d_q_rot.addr + last_off, d_gate + last_off, d_sp_out.addr),
            (d_slots, d_counts),
            (1, NH, NKV, SEQ_LEN),
        );
        attn.gqa_sparse_decode_256(c, &sp, AttnGateType::Sigmoid, kv_quant, None, &[])
            .unwrap();
        attn.gqa_sparse_decode_256_split(
            c,
            &pod!(GqaSparseDecode256Params; ..sp; out = d_sp_split_out.addr),
            AttnGateType::Sigmoid,
            kv_quant,
            d_scratch,
            None,
            &[],
        )
        .unwrap();
    }
    g.sync();

    // Verify page_table integrity and zero OOB corruption on unmapped physical page 0.
    assert_eq!(
        g.download::<i32>(d_pt, 2),
        pt,
        "{kv_quant} page_table corrupted"
    );
    let (k_pg, v_pg) = (g.download_bytes(d_kp, k_pb), g.download_bytes(d_vp, v_pb));
    let (k_sc, v_sc) = (
        g.download::<f16>(d_ks, k_sb / 2),
        g.download::<f16>(d_vs, v_sb / 2),
    );
    assert!(k_pg[..k_pb / GUARD_PAGES].iter().all(|&b| b == 0));
    assert!(v_pg[..v_pb / GUARD_PAGES].iter().all(|&b| b == 0));
    assert!(k_sc[..k_sc.len() / GUARD_PAGES]
        .iter()
        .all(|h| h.to_bits() == 0));
    assert!(v_sc[..v_sc.len() / GUARD_PAGES]
        .iter()
        .all(|h| h.to_bits() == 0));

    // Verify dequantized V slot on physical page 2 (`pt[0] == 2`, token `PREFILL_M`) matches input V.
    let v_ref: Vec<f32> = qkv_seq
        [PREFILL_M * QKV_DIM + (NH + NKV) * HD..PREFILL_M * QKV_DIM + (NH + NKV + 1) * HD]
        .iter()
        .map(|h| h.to_f32())
        .collect();
    let v_slot = (2 * NKV) * 64 + PREFILL_M;
    assert_parity(
        &format!("gqa256_{kv_quant}_v_dequant"),
        &dequant_kv_slot256(&v_pg, &v_sc, v_slot, v_q4),
        &v_ref,
        0.22,
        0.995,
    );

    // Compare decode output against FP32 CPU reference and cross-check split/sparse/prefill paths.
    let exp = ref_qwen38_qknorm_prope_and_gqa_decode(
        &qkv_seq,
        &gate_seq[PREFILL_M * Q_DIM..(PREFILL_M + 1) * Q_DIM],
        &q_norm,
        &k_norm,
        &cos,
        &sin,
        SEQ_LEN,
        NH,
        NKV,
        1e-6,
    );
    let (tol, min_cos) = if kv_quant == KvQuantMode::K8V4 {
        (0.08, 0.996)
    } else {
        (0.14, 0.992)
    };
    g.sync_assert_f16(
        &format!("gqa256_{kv_quant}_decode"),
        d_dec_out,
        &exp,
        tol,
        min_cos,
    );
    g.assert_f16_pair(
        &format!("gqa256_{kv_quant}_split"),
        d_split_out,
        d_dec_out,
        Q_DIM,
        3e-3,
        0.99999,
    );
    g.assert_f16_pair(
        &format!("gqa256_{kv_quant}_sparse"),
        d_sp_out,
        d_dec_out,
        Q_DIM,
        3e-3,
        0.99999,
    );
    g.assert_f16_pair(
        &format!("gqa256_{kv_quant}_sparse_split"),
        d_sp_split_out,
        d_dec_out,
        Q_DIM,
        3e-3,
        0.99999,
    );
    let pf_all = g.download_f16(d_pf_out, PREFILL_M * Q_DIM);
    let pf_chk = g.download_f16(d_pf_chk, Q_DIM);
    assert_parity(
        &format!("gqa256_{kv_quant}_prefill_last"),
        &pf_all[(PREFILL_M - 1) * Q_DIM..],
        &pf_chk,
        3e-3,
        0.99999,
    );
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_a770_gqa256_q4_and_k8v4_kvwrite_decode_split_prefill_parity() {
    let mut g = GpuTestCtx::new();
    check_gqa256_lowbit_mode(&mut g, KvQuantMode::Q4_0);
    check_gqa256_lowbit_mode(&mut g, KvQuantMode::K8V4);
    g.finish();
}

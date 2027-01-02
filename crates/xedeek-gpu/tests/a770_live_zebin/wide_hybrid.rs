//! Live Intel Arc A770 differential parity tests for Mistral 5 (`NemoChonk`) ESIMD kernels
//! and non-gated `MXFP4_G32` `clamped_relu2` MoE kernels.

use half::f16;
use xedeek_core::quant::mxfp4::{dequantize_unpack_mxfp4_g32, pack_mxfp4_from_hf_blocks};
use xedeek_gpu::{
    ArgmaxTop1ProbResult, DsaIndexerScoresArgs, DsaKvScatterArgs, DsaMqa256FwdParams,
    GpuArgmaxTop1ProbParams, KernelUnit, LayerNormF16Args, MiscKernels, MoeKernels,
    MoeRouter512Stage2Params, Mxfp4Kernels, NemoChonkGdpStepParams, NemoChonkKernels,
    WideResReadRmsNormArgs, WideResWriteArgs,
};

use crate::harness::{
    assert_parity, cpu_softcap, f16_vec, f32_vec, pod, sigmoid, silu, GpuTestCtx, MoeBank,
};
use crate::refs::{rmsnorm_f16_to_f32, softmax_attn_f16, GroupedMoeMeta};

fn ref_clamped_relu2(x: f32, scale: f32) -> f32 {
    cpu_softcap(x, scale).max(0.0).powi(2)
}

fn ref_mxfp4_relu2_rows(
    x: &[f16],
    deq_w: &[Vec<f32>],
    pairs: &[(usize, usize, usize)],
    inter: usize,
    latent: usize,
    scale: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; pairs.len() * inter];
    for &(pid, tok, eid) in pairs {
        for r in 0..inter {
            let dot: f32 = (0..latent)
                .map(|c| x[tok * latent + c].to_f32() * deq_w[eid][r * latent + c])
                .sum();
            out[pid * inter + r] = ref_clamped_relu2(dot, scale);
        }
    }
    out
}

#[expect(
    clippy::too_many_arguments,
    reason = "direct reference for GDP Householder=3 recurrence"
)]
fn ref_gdp_step(
    qkv: &[f16],
    dbg: &[f16],
    a_log: &[f32],
    dt_bias: &[f32],
    o_norm_w: &[f32],
    state: &mut [f32],
    m: usize,
    n_heads: usize,
    norm_eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n_heads * 64];
    for t in 0..m {
        let (qt, dt) = (
            &qkv[t * n_heads * 704..(t + 1) * n_heads * 704],
            &dbg[t * n_heads * 68..(t + 1) * n_heads * 68],
        );
        for h in 0..n_heads {
            let st = &mut state[h * 64 * 128..(h + 1) * 64 * 128];
            let l2 = |s: &[f16], scale: f32| -> [f32; 128] {
                let inv = ((1e-6 + s.iter().map(|v| f64::from(v.to_f32()).powi(2)).sum::<f64>())
                    .sqrt()
                    .recip() as f32)
                    * scale;
                std::array::from_fn(|i| s[i].to_f32() * inv)
            };
            let qv = l2(&qt[h * 128..(h + 1) * 128], 128.0f32.sqrt().recip());
            let (k_base, v_base, raw_d) = (
                n_heads * 128 + h * 384,
                n_heads * 512 + h * 192,
                dt[h].to_f32() + dt_bias[h],
            );
            let g = (-a_log[h].exp()
                * if raw_d > 20.0 {
                    raw_d
                } else {
                    raw_d.exp().ln_1p()
                })
            .exp();
            for s in st.iter_mut() {
                *s *= g;
            }
            for r in 0..3 {
                let (kr, br) = (
                    l2(&qt[k_base + r * 128..k_base + (r + 1) * 128], 1.0),
                    sigmoid(dt[n_heads + h * 3 + r].to_f32()),
                );
                for vi in 0..64 {
                    let row = &mut st[vi * 128..(vi + 1) * 128];
                    let delta = (qt[v_base + r * 64 + vi].to_f32()
                        - row.iter().zip(&kr).map(|(a, b)| a * b).sum::<f32>())
                        * br;
                    for (dst, &k) in row.iter_mut().zip(&kr) {
                        *dst += delta * k;
                    }
                }
            }
            let gated: Vec<f16> = (0..64)
                .map(|vi| {
                    f16::from_f32(
                        st[vi * 128..(vi + 1) * 128]
                            .iter()
                            .zip(&qv)
                            .map(|(a, b)| a * b)
                            .sum::<f32>()
                            * silu(dt[n_heads * 4 + h * 64 + vi].to_f32()),
                    )
                })
                .collect();
            out[(t * n_heads + h) * 64..(t * n_heads + h + 1) * 64].copy_from_slice(
                &rmsnorm_f16_to_f32(&gated, &o_norm_w[h * 64..(h + 1) * 64], norm_eps),
            );
        }
    }
    out
}

fn check_wide_res_and_relu2(g: &mut GpuTestCtx, nc: NemoChonkKernels<'_>, misc: MiscKernels<'_>) {
    // 1. Clamped squared-ReLU in-place
    let x_relu = f16_vec(256, 11, 20.0);
    let d_relu = g.upload(&x_relu);
    misc.clamped_relu2_inplace(g.rt.compute().unwrap(), d_relu.addr, 256, 16.0, None, &[])
        .unwrap();
    g.sync_assert_f16(
        "clamped_relu2_inplace",
        d_relu,
        &x_relu
            .iter()
            .map(|v| ref_clamped_relu2(v.to_f32(), 16.0))
            .collect::<Vec<_>>(),
        0.25,
        0.9999,
    );

    // 2. Wide Residual init + write + read_rmsnorm
    let (m, dim) = (3usize, 3072usize);
    let (emb, u, extra) = (
        f16_vec(m * dim, 23, 2.0),
        f16_vec(m * dim, 29, 3.0),
        f16_vec(m * dim, 31, 1.5),
    );
    let (read_w, ret_w, write_w, norm_w) = (
        [0.62f32, 0.41, 0.77],
        [0.95f32, 0.99, 0.92],
        [1.2f32, 1.8, 0.85],
        f32_vec(dim, 37, 0.3, 1.0),
    );
    let (d_streams, d_out) = (g.alloc(m * 3 * dim * 4).addr, g.alloc(m * dim * 2));
    let (d_emb, wr_w, wr_r) = (
        g.up(&emb),
        pod!(exact WideResWriteArgs; streams = d_streams, u = g.up(&u), extra = Some(g.up(&extra)), ret_w = g.up(&ret_w), write_w = g.up(&write_w), m = m as i32, dim = dim as i32),
        pod!(exact WideResReadRmsNormArgs; streams = d_streams, read_w = g.up(&read_w), norm_w = g.up(&norm_w), out = d_out.addr, m = m as i32, dim = dim as i32, eps = 1e-5),
    );
    {
        let list = g.rt.compute().unwrap();
        nc.wide_res_init(list, d_emb, d_streams, m as i32, dim as i32, 3, None, &[])
            .unwrap();
        nc.wide_res_write(list, &wr_w, None, &[]).unwrap();
        nc.wide_res_read_rmsnorm(list, &wr_r, None, &[]).unwrap();
    }
    let ref_out: Vec<f32> = (0..m)
        .flat_map(|t| {
            let mixed: Vec<f32> = (0..dim)
                .map(|d| {
                    let (e, dl) = (
                        emb[t * dim + d].to_f32(),
                        u[t * dim + d].to_f32() + extra[t * dim + d].to_f32(),
                    );
                    (0..3)
                        .map(|s| read_w[s] * (ret_w[s] * e + write_w[s] * dl))
                        .sum()
                })
                .collect();
            let inv = (mixed.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / (dim as f64)
                + 1e-5)
                .sqrt()
                .recip() as f32;
            mixed
                .into_iter()
                .zip(&norm_w)
                .map(move |(v, &w)| v * inv * w)
        })
        .collect();
    g.sync_assert_f16("wide_res_pipeline", d_out, &ref_out, 5e-3, 0.99999);
}

fn check_layernorm_and_router(g: &mut GpuTestCtx, misc: MiscKernels<'_>, moe: MoeKernels<'_>) {
    // 3. LayerNorm FP16
    let (ln_x, ln_w, ln_b) = (
        f16_vec(2 * 128, 41, 2.0),
        f32_vec(128, 43, 0.3, 1.0),
        f32_vec(128, 47, 0.5, 0.0),
    );
    let d_ln_out = g.alloc(2 * 128 * 2);
    let ln_args = pod!(exact LayerNormF16Args; x = g.up(&ln_x), w = g.up(&ln_w), b = g.up(&ln_b), out = d_ln_out.addr, m = 2, dim = 128, eps = 1e-6);
    misc.layernorm_f16(g.rt.compute().unwrap(), &ln_args, None, &[])
        .unwrap();
    let (lw, lb) = (ln_w.as_slice(), ln_b.as_slice());
    let ref_ln: Vec<f32> = (0..2)
        .flat_map(|t| {
            let row = &ln_x[t * 128..(t + 1) * 128];
            let mean = row.iter().map(|v| f64::from(v.to_f32())).sum::<f64>() / 128.0;
            let inv = (row
                .iter()
                .map(|v| (f64::from(v.to_f32()) - mean).powi(2))
                .sum::<f64>()
                / 128.0
                + 1e-6)
                .sqrt()
                .recip();
            (0..128).map(move |d| {
                ((f64::from(row[d].to_f32()) - mean) * inv * f64::from(lw[d]) + f64::from(lb[d]))
                    as f32
            })
        })
        .collect();
    g.sync_assert_f16("layernorm_f16_128", d_ln_out, &ref_ln, 5e-3, 0.99999);

    // 4. 512-expert sigmoid + score-space bias router top-10
    let (r_m, r_e, r_h, r_k) = (2usize, 512usize, 128usize, 10usize);
    let (rx, rw, rb) = (
        f16_vec(r_m * r_h, 53, 0.5),
        f16_vec(r_e * r_h, 59, 0.2),
        f32_vec(r_e, 61, 0.1, 0.0),
    );
    let (d_ids, d_wts) = g.alloc_pair(r_m * r_k * 4);
    let (d_logits, d_rw) = (g.alloc(r_m * r_e * 4), g.up(&rw));
    let rp = pod!(MoeRouter512Stage2Params;
        x = g.up(&rx), logits_scratch = d_logits.addr, score_bias = g.up(&rb),
        out_ids = d_ids.addr, out_wts = d_wts.addr, m = r_m as i32,
        num_experts = r_e as i32, hidden = r_h as i32, top_k = r_k as i32, moe_min_k = r_k as i32,
        use_sigmoid = 1, norm_topk_prob = 1, route_scale = 3.16, moe_top_p = 1.0);
    moe.moe_router_512_topk_prefill(g.rt.compute().unwrap(), d_rw, None, &rp)
        .unwrap();
    g.sync();
    let (mut ref_ids, mut ref_wts) = (Vec::with_capacity(r_m * r_k), Vec::with_capacity(r_m * r_k));
    for t in 0..r_m {
        let mut items: Vec<(usize, f32, f32)> = (0..r_e)
            .map(|e| {
                let sc = sigmoid(
                    (0..r_h)
                        .map(|c| rx[t * r_h + c].to_f32() * rw[e * r_h + c].to_f32())
                        .sum(),
                );
                (e, sc, sc + rb[e])
            })
            .collect();
        items.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        let sum_sc: f32 = items[..r_k].iter().map(|x| x.1).sum();
        for &(e, sc, _) in &items[..r_k] {
            ref_ids.push(e as i32);
            ref_wts.push(sc / sum_sc * 3.16);
        }
    }
    assert_eq!(
        g.download::<i32>(d_ids, r_m * r_k),
        ref_ids,
        "router top-10 ids mismatch"
    );
    assert_parity(
        "router_topk_wts",
        &g.download::<f32>(d_wts, r_m * r_k),
        &ref_wts,
        1e-4,
        0.999999,
    );
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn nemochonk_wide_res_layernorm_relu2_router_live() {
    let mut g = GpuTestCtx::new();
    let cat = g.catalog.clone();
    assert!(cat.has_unit(KernelUnit::NemoChonk));
    let (nc, misc, moe) = (
        NemoChonkKernels::new(&cat),
        MiscKernels::new(&cat),
        MoeKernels::new(&cat),
    );
    check_wide_res_and_relu2(&mut g, nc, misc);
    check_layernorm_and_router(&mut g, misc, moe);
    g.finish();
}

fn check_gdp_step(g: &mut GpuTestCtx, nc: NemoChonkKernels<'_>) {
    // 1. GDP Householder=3 recurrence (M=4 prefill + M=1 decode continuity)
    let (h, m_pre) = (4usize, 4usize);
    let ((qkv_pre, dbg_pre), (qkv_dec, dbg_dec)) = (
        (
            f16_vec(m_pre * h * 704, 71, 0.6),
            f16_vec(m_pre * h * 68, 73, 0.6),
        ),
        (f16_vec(h * 704, 79, 0.6), f16_vec(h * 68, 83, 0.6)),
    );
    let (a_log, dt_bias, o_norm_w) = (
        f32_vec(h, 89, 0.5, 0.0),
        f32_vec(h, 97, 0.3, 0.0),
        f32_vec(h * 64, 101, 0.3, 1.0),
    );
    let (d_gdp_pre, d_gdp_dec) = (g.alloc(m_pre * h * 64 * 2), g.alloc(h * 64 * 2));
    let gdp_base = pod!(NemoChonkGdpStepParams;
        qkv_in = g.up(&qkv_pre), dbg_in = g.up(&dbg_pre), a_log = g.up(&a_log), dt_bias = g.up(&dt_bias),
        o_norm_w = g.up(&o_norm_w), state = g.alloc_zeroed(h * 64 * 128 * 4).addr, out = d_gdp_pre.addr,
        m = m_pre as i32, n_heads = h as i32, norm_eps = 1e-5, decay_lb = -1e30);
    let gdp_dec = pod!(NemoChonkGdpStepParams; ..gdp_base; qkv_in = g.up(&qkv_dec), dbg_in = g.up(&dbg_dec), out = d_gdp_dec.addr, m = 1);
    {
        let list = g.rt.compute().unwrap();
        nc.gdp_step(list, &gdp_base, None, &[]).unwrap();
        nc.gdp_step(list, &gdp_dec, None, &[]).unwrap();
    }
    let mut ref_state = vec![0.0f32; h * 64 * 128];
    let ref_pre = ref_gdp_step(
        &qkv_pre,
        &dbg_pre,
        &a_log,
        &dt_bias,
        &o_norm_w,
        &mut ref_state,
        m_pre,
        h,
        1e-5,
    );
    let ref_dec = ref_gdp_step(
        &qkv_dec,
        &dbg_dec,
        &a_log,
        &dt_bias,
        &o_norm_w,
        &mut ref_state,
        1,
        h,
        1e-5,
    );
    g.sync_assert_f16("gdp_prefill", d_gdp_pre, &ref_pre, 5e-3, 0.99999);
    g.sync_assert_f16("gdp_decode", d_gdp_dec, &ref_dec, 5e-3, 0.99999);
}

fn check_dsa_sparse_mqa(g: &mut GpuTestCtx, nc: NemoChonkKernels<'_>) {
    // 2. DSA KV scatter + Indexer scores + Radix Top-K + MQA-1 (sparse single + split-KV)
    let (nh, kv_len, topk) = (16usize, 40usize, 12usize);
    let qkv_stride = nh * 256 + 512;
    let qkv_all = f16_vec(kv_len * qkv_stride, 107, 0.4);
    let ((d_k, d_v), d_scores, d_topk) = (
        g.alloc_pair(kv_len * 256 * 2),
        g.alloc(2 * kv_len * 4).addr,
        g.alloc(2 * topk * 4),
    );
    let scatter = pod!(exact DsaKvScatterArgs; qkv_in = g.up(&qkv_all), k_cache = d_k.addr, v_cache = d_v.addr, m = kv_len as i32, q_dim = (nh * 256) as i32, head_dim = 256, qkv_stride = qkv_stride as i32, start_pos = 0);
    let idx_args = pod!(exact DsaIndexerScoresArgs;
        iq = g.up(&f16_vec(2 * 4 * 128, 109, 0.5)), ik_cache = g.up(&f16_vec(kv_len * 128, 113, 0.5)),
        iw = g.up(&f16_vec(32, 127, 0.5)), scores_out = d_scores, q_len = 2, kv_len = kv_len as i32,
        start_pos = (kv_len - 2) as i32, score_stride = kv_len as i32, iw_stride = 16, inv_sqrt_hd = 512.0f32.sqrt().recip());
    {
        let list = g.rt.compute().unwrap();
        nc.dsa_kv_scatter(list, &scatter, None, &[]).unwrap();
        nc.dsa_indexer_scores(list, &idx_args, None, &[]).unwrap();
        nc.dsa_radix_topk(
            list,
            d_scores,
            d_topk.addr,
            2,
            (kv_len - 2) as i32,
            kv_len as i32,
            topk as i32,
            None,
            &[],
        )
        .unwrap();
    }
    g.sync();
    let (got_topk, got_k, got_v): (Vec<i32>, Vec<f16>, Vec<f16>) = (
        g.download(d_topk, 2 * topk),
        g.download(d_k, kv_len * 256),
        g.download(d_v, kv_len * 256),
    );
    let ((d_mqa1, d_mqa4), d_part_o, d_part_ml) = (
        g.alloc_pair(2 * nh * 256 * 2),
        g.alloc(8 * nh * 256 * 4).addr,
        g.alloc(8 * nh * 8).addr,
    );
    let mqa_base = pod!(DsaMqa256FwdParams;
        q_in = g.up(&qkv_all[(kv_len - 2) * qkv_stride..]), k_cache = d_k.addr, v_cache = d_v.addr,
        topk_ids = d_topk.addr, out = d_mqa1.addr, q_len = 2, start_pos = (kv_len - 2) as i32,
        topk = topk as i32, q_stride = qkv_stride as i32, n_heads = nh as i32, num_splits = 1, scale = 1.0 / 16.0);
    {
        let list = g.rt.compute().unwrap();
        nc.dsa_mqa256_fwd(list, &mqa_base, None, &[]).unwrap();
        nc.dsa_mqa256_fwd(list, &pod!(DsaMqa256FwdParams; ..mqa_base; out = 0, partial_o = d_part_o, partial_ml = d_part_ml, num_splits = 4), None, &[]).unwrap();
        nc.dsa_mqa256_split_reduce(
            list,
            d_part_o,
            d_part_ml,
            d_mqa4.addr,
            2,
            nh as i32,
            4,
            None,
            &[],
        )
        .unwrap();
    }
    let mut ref_mqa = vec![0.0f32; 2 * nh * 256];
    let q_tail = &qkv_all[(kv_len - 2) * qkv_stride..];
    for qi in 0..2 {
        let ids: Vec<usize> = got_topk[qi * topk..(qi + 1) * topk]
            .iter()
            .filter_map(|&v| (v >= 0 && (v as usize) < kv_len - 1 + qi).then_some(v as usize))
            .collect();
        for hi in 0..nh {
            let qh = &q_tail[qi * qkv_stride + hi * 256..qi * qkv_stride + (hi + 1) * 256];
            let scores: Vec<f32> = ids
                .iter()
                .map(|&ki| {
                    qh.iter()
                        .zip(&got_k[ki * 256..(ki + 1) * 256])
                        .map(|(a, b)| a.to_f32() * b.to_f32())
                        .sum::<f32>()
                        / 16.0
                })
                .collect();
            let o_h = softmax_attn_f16(&scores, None, 256, |i, p, acc| {
                for (a, v) in acc.iter_mut().zip(&got_v[ids[i] * 256..(ids[i] + 1) * 256]) {
                    *a += p * v.to_f32();
                }
            });
            ref_mqa[(qi * nh + hi) * 256..(qi * nh + hi + 1) * 256].copy_from_slice(&o_h);
        }
    }
    g.sync_assert_f16("dsa_mqa256_sparse_s1", d_mqa1, &ref_mqa, 5e-3, 0.99999);
    g.sync_assert_f16("dsa_mqa256_sparse_s4", d_mqa4, &ref_mqa, 5e-3, 0.99999);
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn nemochonk_gdp_dsa_and_mxfp4_relu2_live() {
    let mut g = GpuTestCtx::new();
    let cat = g.catalog.clone();
    let (nc, mxfp4) = (NemoChonkKernels::new(&cat), Mxfp4Kernels::new(&cat));
    check_gdp_step(&mut g, nc);
    check_dsa_sparse_mqa(&mut g, nc);

    // 3. Non-gated MXFP4_G32 up_relu2 (M=1 and grouped M=3 XMX)
    let (e_cnt, inter, latent) = (2usize, 128usize, 256usize);
    let raw_b: Vec<u8> = (0..e_cnt * inter * (latent / 2))
        .map(|i| ((i * 37 + 13) & 0xFF) as u8)
        .collect();
    let raw_s: Vec<u8> = (0..e_cnt * inter * (latent / 32))
        .map(|i| 124 + ((i * 7) % 5) as u8)
        .collect();
    let (mut all_qw, mut all_sc, mut deq_w) = (Vec::new(), Vec::new(), Vec::new());
    for e in 0..e_cnt {
        let (qw, sc) = pack_mxfp4_from_hf_blocks(
            &raw_b[e * inter * (latent / 2)..(e + 1) * inter * (latent / 2)],
            &raw_s[e * inter * (latent / 32)..(e + 1) * inter * (latent / 32)],
            inter,
            latent,
        )
        .unwrap();
        deq_w.push(dequantize_unpack_mxfp4_g32(&qw, &sc, inter, latent).unwrap());
        all_qw.extend_from_slice(&qw);
        all_sc.extend_from_slice(&sc);
    }
    let (x_m3, w) = (
        f16_vec(3 * latent, 131, 0.5),
        MoeBank(g.up(&all_qw), g.up(&all_sc), 0),
    );
    let (d_x, d_out_m1, d_out_grp, act_ids) = (
        g.up(&x_m3),
        g.alloc(2 * inter * 2),
        g.alloc(3 * inter * 2),
        g.up(&[1i32, 0]),
    );
    mxfp4
        .moe_mxfp4_up_relu2(
            g.rt.compute().unwrap(),
            &w.m1_gu(d_x, act_ids, d_out_m1.addr, inter, (16.0, 0.0)),
            2,
            latent as i32,
            None,
            &[],
        )
        .unwrap();
    g.sync_assert_f16(
        "moe_mxfp4_up_relu2_m1",
        d_out_m1,
        &ref_mxfp4_relu2_rows(&x_m3, &deq_w, &[(0, 0, 1), (1, 0, 0)], inter, latent, 16.0),
        0.25,
        0.99999,
    );

    let grp =
        GroupedMoeMeta::from_groups(&[(0, &[(0, 0, 1.0), (2, 1, 1.0)]), (1, &[(1, 2, 1.0)])], 2)
            .upload_bufs(&mut g);
    mxfp4
        .moe_mxfp4_up_relu2_grouped(
            g.rt.compute().unwrap(),
            &w.grp_gu(d_x, grp, d_out_grp.addr, (inter, latent), (16.0, 0.0)),
            None,
            &[],
        )
        .unwrap();
    g.sync_assert_f16(
        "moe_mxfp4_up_relu2_grouped",
        d_out_grp,
        &ref_mxfp4_relu2_rows(
            &x_m3,
            &deq_w,
            &[(0, 0, 0), (1, 2, 0), (2, 1, 1)],
            inter,
            latent,
            16.0,
        ),
        0.25,
        0.99999,
    );
    g.finish();
}

fn ref_argmax_top1_prob_f64(row: &[f32]) -> (u32, f32, f32) {
    let mut best_val = f32::NEG_INFINITY;
    let mut best_idx = 0u32;
    for (i, &v) in row.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i as u32;
        }
    }
    if !best_val.is_finite() {
        return (0, 0.0, best_val);
    }
    let sum: f64 = row
        .iter()
        .filter(|v| v.is_finite())
        .map(|&v| (f64::from(v) - f64::from(best_val)).exp())
        .sum();
    (best_idx, (1.0 / sum) as f32, best_val)
}

fn build_262k_readout_cases() -> Vec<(&'static str, Vec<f32>)> {
    const V: usize = 262_144;
    let mut peaked = f32_vec(V, 151, 2.5, 90.0);
    peaked[198_765] = 104.5;

    let flat = vec![-100.0f32; V];

    let mut multi_wg_tie = f32_vec(V, 157, 1.5, -104.0);
    for idx in [13_000usize, 131_072, 262_143] {
        multi_wg_tie[idx] = -100.0;
    }

    let mut intra_wg_tie = f32_vec(V, 163, 1.5, 95.0);
    for idx in [33usize, 63, 97] {
        intra_wg_tie[idx] = 100.25;
    }

    let mut skewed_padded = f32_vec(V, 167, 4.0, 96.0);
    skewed_padded[250_000] = 106.25;
    skewed_padded[V - 128..].fill(f32::NEG_INFINITY);

    vec![
        ("peaked_plus100", peaked),
        ("flat_minus100", flat),
        ("multi_wg_tie_minus100", multi_wg_tie),
        ("intra_wg_tie_plus100", intra_wg_tie),
        ("skewed_padded_neg_inf", skewed_padded),
    ]
}

fn decode_argmax_top1_records(words: &[u32]) -> Vec<(u32, f32, f32)> {
    words
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| (w[0], f32::from_bits(w[1]), f32::from_bits(w[2])))
        .collect()
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn nemochonk_argmax_top1_prob_262k_live() {
    const VOCAB: usize = 262_144;
    let mut g = GpuTestCtx::new();
    let cat = g.catalog.clone();
    assert!(cat.has_unit(KernelUnit::EmbedSample));
    let misc = MiscKernels::new(&cat);

    let cases = build_262k_readout_cases();
    let d_logits = g.alloc(4 * VOCAB * 4);
    let (d_sv, d_si) = g.alloc_pair(4 * 32 * 4);
    let d_ss = g.alloc(4 * 32 * 4);
    let d_out = g.alloc(4 * ArgmaxTop1ProbResult::BYTE_SIZE);
    let (d_tk_v, d_tk_i) = g.alloc_pair(64 * 4);
    let p1 = pod!(exact GpuArgmaxTop1ProbParams;
        logits = d_logits.addr, scratch_vals = d_sv.addr, scratch_idxs = d_si.addr,
        scratch_sums = d_ss.addr, out_results = d_out.addr, m = 1, vocab = VOCAB as i32);

    for (name, row) in &cases {
        g.write(d_logits, row);
        {
            let list = g.rt.compute().unwrap();
            misc.gpu_argmax_top1_prob_f32(list, &p1, None, &[]).unwrap();
            misc.gpu_topk64_logits_f32(
                list,
                d_logits.addr,
                d_tk_v.addr,
                d_tk_i.addr,
                1,
                VOCAB as i32,
                None,
                None,
                &[],
            )
            .unwrap();
        }
        g.sync();
        let (ref_id, ref_prob, ref_max) = ref_argmax_top1_prob_f64(row);
        let topk_id = g.download::<i32>(d_tk_i, 1)[0] as u32;
        let (got_id, got_prob, got_max) =
            decode_argmax_top1_records(&g.download::<u32>(d_out, 4))[0];
        let prob_err = (got_prob - ref_prob).abs();
        println!(
            "[262k_readout:{name}] id={got_id} (ref={ref_id}, topk64={topk_id}) prob={got_prob:.7} (ref={ref_prob:.7}, err={prob_err:.2e}) max={got_max}"
        );
        assert_eq!(got_id, ref_id, "{name}: argmax_id != FP64 ref");
        assert_eq!(got_id, topk_id, "{name}: argmax_id != 1-WG topk64 ref");
        assert!(prob_err <= 1e-5, "{name}: top1_prob err {prob_err} > 1e-5");
        assert_eq!(got_max, ref_max, "{name}: max_logit mismatch");
    }

    // Batched m=4 parity check across 4 distinct 262,144-vocab rows.
    let mut batch_logits = Vec::with_capacity(4 * VOCAB);
    for (_, row) in &cases[..4] {
        batch_logits.extend_from_slice(row);
    }
    g.write(d_logits, &batch_logits);
    let p4 = pod!(GpuArgmaxTop1ProbParams; ..p1; m = 4);
    misc.gpu_argmax_top1_prob_f32(g.rt.compute().unwrap(), &p4, None, &[])
        .unwrap();
    g.sync();
    let got_batch = decode_argmax_top1_records(&g.download::<u32>(d_out, 16));
    for (r, (name, row)) in cases[..4].iter().enumerate() {
        let (ref_id, ref_prob, ref_max) = ref_argmax_top1_prob_f64(row);
        let (got_id, got_prob, got_max) = got_batch[r];
        assert_eq!(got_id, ref_id, "m4[{r}:{name}]: argmax_id mismatch");
        assert!(
            (got_prob - ref_prob).abs() <= 1e-5,
            "m4[{r}:{name}]: top1_prob mismatch"
        );
        assert_eq!(got_max, ref_max, "m4[{r}:{name}]: max_logit mismatch");
    }
    g.finish();
}

fn ref_masked_topk64(logits: &[f32], mask_row: &[u32]) -> (Vec<f32>, Vec<i32>) {
    let mut allowed: Vec<(f32, i32)> = logits
        .iter()
        .enumerate()
        .filter(|&(idx, _)| ((mask_row[idx >> 5] >> (idx & 31)) & 1) != 0)
        .map(|(idx, &v)| (v, idx as i32))
        .collect();
    allowed.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut vals = vec![f32::NEG_INFINITY; 64];
    let mut ids = vec![-1i32; 64];
    for (k, &(v, id)) in allowed.iter().take(64).enumerate() {
        vals[k] = v;
        ids[k] = id;
    }
    (vals, ids)
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn gpu_topk64_masked_f16_and_f32_match_cpu_reference() {
    const M: usize = 4;
    const VOCAB_F16: usize = 4096;
    const VOCAB_F32: usize = 4109;
    const STRIDE_F16: usize = VOCAB_F16.div_ceil(32);
    const STRIDE_F32: usize = VOCAB_F32.div_ceil(32);
    let mut g = GpuTestCtx::new();
    let cat = g.catalog.clone();
    let misc = MiscKernels::new(&cat);

    let d_log_f32 = g.alloc(M * VOCAB_F32 * 4);
    let d_log_f16 = g.alloc(M * VOCAB_F16 * 2);
    let d_mask = g.alloc(M * STRIDE_F32 * 4);
    let (d_vals, d_ids) = g.alloc_pair(M * 64 * 4);

    // Build 4 rows: (0) popcount=1, (1) popcount=17 < 64, (2) popcount=0, (3) dense all-1s.
    let mut logits_f32 = vec![0.0f32; M * VOCAB_F32];
    let mut logits_f16 = vec![0u16; M * VOCAB_F16];
    let mut mask_f32 = vec![0u32; M * STRIDE_F32];
    let mut mask_f16 = vec![0u32; M * STRIDE_F16];
    for r in 0..M {
        for i in 0..VOCAB_F32 {
            let v = (((i.wrapping_mul(37 + r * 13) % 997) as f32) * 0.03) - 12.0;
            logits_f32[r * VOCAB_F32 + i] = v;
            if i < VOCAB_F16 {
                logits_f16[r * VOCAB_F16 + i] = half::f16::from_f32(v).to_bits();
            }
        }
    }
    let set_bit = |buf: &mut [u32], stride: usize, row: usize, id: usize| {
        buf[row * stride + (id >> 5)] |= 1u32 << (id & 31);
    };
    set_bit(&mut mask_f32, STRIDE_F32, 0, 4107);
    set_bit(&mut mask_f16, STRIDE_F16, 0, 3071);
    for k in 0..17 {
        let id = 13 + k * 211;
        set_bit(&mut mask_f32, STRIDE_F32, 1, id);
        set_bit(&mut mask_f16, STRIDE_F16, 1, id);
    }
    mask_f32[3 * STRIDE_F32..4 * STRIDE_F32].fill(u32::MAX);
    mask_f16[3 * STRIDE_F16..4 * STRIDE_F16].fill(u32::MAX);

    // FP32 masked Top-64 (non-multiple-of-64 vocab with tail bits).
    g.write(d_log_f32, &logits_f32);
    g.write(d_mask, &mask_f32);
    misc.gpu_topk64_logits_f32(
        g.rt.compute().unwrap(),
        d_log_f32.addr,
        d_vals.addr,
        d_ids.addr,
        M as i32,
        VOCAB_F32 as i32,
        Some((d_mask.addr, STRIDE_F32 as i32)),
        None,
        &[],
    )
    .unwrap();
    g.sync();
    let got_v32 = g.download::<f32>(d_vals, M * 64);
    let got_i32 = g.download::<i32>(d_ids, M * 64);
    for r in 0..M {
        let (rv, ri) = ref_masked_topk64(
            &logits_f32[r * VOCAB_F32..(r + 1) * VOCAB_F32],
            &mask_f32[r * STRIDE_F32..(r + 1) * STRIDE_F32],
        );
        assert_eq!(&got_i32[r * 64..(r + 1) * 64], &ri[..], "f32 row {r} ids");
        assert_eq!(&got_v32[r * 64..(r + 1) * 64], &rv[..], "f32 row {r} vals");
    }

    // FP16 masked Top-64.
    g.write(d_log_f16, &logits_f16);
    g.write(d_mask, &mask_f16);
    misc.gpu_topk64_logits_f16(
        g.rt.compute().unwrap(),
        d_log_f16.addr,
        d_vals.addr,
        d_ids.addr,
        M as i32,
        VOCAB_F16 as i32,
        Some((d_mask.addr, STRIDE_F16 as i32)),
        None,
        &[],
    )
    .unwrap();
    g.sync();
    let got_v16 = g.download::<f32>(d_vals, M * 64);
    let got_i16 = g.download::<i32>(d_ids, M * 64);
    for r in 0..M {
        let row_f16_as_f32: Vec<f32> = logits_f16[r * VOCAB_F16..(r + 1) * VOCAB_F16]
            .iter()
            .map(|&bits| half::f16::from_bits(bits).to_f32())
            .collect();
        let (rv, ri) = ref_masked_topk64(
            &row_f16_as_f32,
            &mask_f16[r * STRIDE_F16..(r + 1) * STRIDE_F16],
        );
        assert_eq!(&got_i16[r * 64..(r + 1) * 64], &ri[..], "f16 row {r} ids");
        assert_eq!(&got_v16[r * 64..(r + 1) * 64], &rv[..], "f16 row {r} vals");
    }
    g.finish();
}

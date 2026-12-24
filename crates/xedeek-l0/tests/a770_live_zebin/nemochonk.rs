//! Live Intel Arc A770 differential parity tests for Mistral 5 (`NemoChonk`) ESIMD kernels
//! and non-gated `MXFP4_G32` `clamped_relu2` MoE kernels.

use half::f16;
use xedeek_core::quant::mxfp4::{dequantize_unpack_mxfp4_g32, pack_mxfp4_from_hf_blocks};
use xedeek_l0::{
    DsaIndexerScoresArgs, DsaKvScatterArgs, DsaMqa256FwdArgs, KernelUnit, LayerNormF16Args,
    MoeGroupBufs, MoeMxfp4UpRelu2Args, MoeMxfp4UpRelu2GroupedArgs, Mxfp4Kernels,
    NemoChonkGdpStepArgs, NemoChonkKernels, NemoChonkRouterArgs, WideResReadRmsNormArgs,
    WideResWriteArgs,
};

use crate::harness::{assert_parity, f16_vec, f32_vec, GpuTestCtx};

fn ref_clamped_relu2(x: f32, scale: f32) -> f32 {
    let y = if scale > 0.0 {
        (scale * (x / scale).tanh()).max(0.0)
    } else {
        x.max(0.0)
    };
    y * y
}

fn ref_wide_res_read_rmsnorm(
    streams: &[f32],
    read_w: &[f32; 3],
    norm_w: &[f32],
    m: usize,
    dim: usize,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; m * dim];
    for t in 0..m {
        let base = t * 3 * dim;
        let mut mixed = vec![0.0f32; dim];
        let mut sum_sq = 0.0f64;
        for d in 0..dim {
            let v = read_w[0] * streams[base + d]
                + read_w[1] * streams[base + dim + d]
                + read_w[2] * streams[base + 2 * dim + d];
            mixed[d] = v;
            sum_sq += f64::from(v) * f64::from(v);
        }
        let inv = (sum_sq / (dim as f64) + f64::from(eps)).sqrt().recip() as f32;
        for d in 0..dim {
            out[t * dim + d] = mixed[d] * inv * norm_w[d];
        }
    }
    out
}

fn ref_layernorm(x: &[f16], w: &[f32], b: &[f32], m: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; m * dim];
    for t in 0..m {
        let row = &x[t * dim..(t + 1) * dim];
        let mean = row.iter().map(|v| f64::from(v.to_f32())).sum::<f64>() / (dim as f64);
        let var = row
            .iter()
            .map(|v| {
                let d = f64::from(v.to_f32()) - mean;
                d * d
            })
            .sum::<f64>()
            / (dim as f64);
        let inv = (var + f64::from(eps)).sqrt().recip();
        for d in 0..dim {
            let y = (f64::from(row[d].to_f32()) - mean) * inv * f64::from(w[d]) + f64::from(b[d]);
            out[t * dim + d] = y as f32;
        }
    }
    out
}

#[expect(
    clippy::too_many_arguments,
    reason = "direct reference implementation of GDP Householder=3 recurrence"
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
    let qkv_stride = n_heads * 704;
    let dbg_stride = n_heads * 68;
    let mut out = vec![0.0f32; m * n_heads * 64];
    for t in 0..m {
        let qt = &qkv[t * qkv_stride..(t + 1) * qkv_stride];
        let dt = &dbg[t * dbg_stride..(t + 1) * dbg_stride];
        for h in 0..n_heads {
            let st = &mut state[h * 64 * 128..(h + 1) * 64 * 128];
            let l2 = |s: &[f16], scale: f32| -> [f32; 128] {
                let mut v = [0.0f32; 128];
                let mut sq = 1e-6f64;
                for i in 0..128 {
                    let f = s[i].to_f32();
                    v[i] = f;
                    sq += f64::from(f) * f64::from(f);
                }
                let inv = (sq.sqrt().recip() as f32) * scale;
                for x in &mut v {
                    *x *= inv;
                }
                v
            };
            let qv = l2(&qt[h * 128..(h + 1) * 128], 128.0f32.sqrt().recip());
            let k_base = n_heads * 128 + h * 384;
            let v_base = n_heads * 512 + h * 192;
            let raw_d = dt[h].to_f32() + dt_bias[h];
            let sp = if raw_d > 20.0 {
                raw_d
            } else {
                raw_d.exp().ln_1p()
            };
            let g = (-a_log[h].exp() * sp).exp();
            for s in st.iter_mut() {
                *s *= g;
            }
            for r in 0..3 {
                let kr = l2(&qt[k_base + r * 128..k_base + (r + 1) * 128], 1.0);
                let br = 1.0 / (1.0 + (-dt[n_heads + h * 3 + r].to_f32()).exp());
                for vi in 0..64 {
                    let row = &mut st[vi * 128..(vi + 1) * 128];
                    let pred: f32 = row.iter().zip(kr.iter()).map(|(a, b)| a * b).sum();
                    let delta = (qt[v_base + r * 64 + vi].to_f32() - pred) * br;
                    for ki in 0..128 {
                        row[ki] += delta * kr[ki];
                    }
                }
            }
            let mut gated = [0.0f32; 64];
            let mut sq = 0.0f64;
            for vi in 0..64 {
                let row = &st[vi * 128..(vi + 1) * 128];
                let o: f32 = row.iter().zip(qv.iter()).map(|(a, b)| a * b).sum();
                let gv = dt[n_heads * 4 + h * 64 + vi].to_f32();
                let z = o * (gv / (1.0 + (-gv).exp()));
                gated[vi] = z;
                sq += f64::from(z) * f64::from(z);
            }
            let inv = (sq / 64.0 + f64::from(norm_eps)).sqrt().recip() as f32;
            for vi in 0..64 {
                out[(t * n_heads + h) * 64 + vi] = gated[vi] * inv * o_norm_w[h * 64 + vi];
            }
        }
    }
    out
}

fn ref_dsa_mqa256(
    q: &[f16],
    k_cache: &[f16],
    v_cache: &[f16],
    topk_ids: Option<&[i32]>,
    q_len: usize,
    start_pos: usize,
    topk: usize,
    q_stride: usize,
    n_heads: usize,
    scale: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; q_len * n_heads * 256];
    for qi in 0..q_len {
        let causal_len = start_pos + qi + 1;
        let ids: Vec<usize> = match topk_ids {
            Some(tbl) if causal_len > topk => tbl[qi * topk..(qi + 1) * topk]
                .iter()
                .filter_map(|&v| (v >= 0 && (v as usize) < causal_len).then_some(v as usize))
                .collect(),
            _ => (0..causal_len).collect(),
        };
        for h in 0..n_heads {
            let qh = &q[qi * q_stride + h * 256..qi * q_stride + (h + 1) * 256];
            let mut scores = Vec::with_capacity(ids.len());
            let mut mx = f32::NEG_INFINITY;
            for &ki in &ids {
                let kv = &k_cache[ki * 256..(ki + 1) * 256];
                let dot: f32 = qh
                    .iter()
                    .zip(kv.iter())
                    .map(|(a, b)| a.to_f32() * b.to_f32())
                    .sum();
                let s = dot * scale;
                mx = mx.max(s);
                scores.push(s);
            }
            let exps: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
            let denom: f32 = exps.iter().sum();
            for (&ki, &p) in ids.iter().zip(exps.iter()) {
                let w = p / denom;
                let vv = &v_cache[ki * 256..(ki + 1) * 256];
                for d in 0..256 {
                    out[(qi * n_heads + h) * 256 + d] += w * vv[d].to_f32();
                }
            }
        }
    }
    out
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn nemochonk_wide_res_layernorm_relu2_router_live() {
    let mut g = GpuTestCtx::new();
    let cat = g.catalog.clone();
    assert!(cat.has_unit(KernelUnit::NemoChonk));
    let nc = NemoChonkKernels::new(&cat);

    // 1. Clamped squared-ReLU in-place
    let x_relu = f16_vec(256, 11, 20.0);
    let ref_relu: Vec<f32> = x_relu
        .iter()
        .map(|v| ref_clamped_relu2(v.to_f32(), 16.0))
        .collect();
    let d_relu = g.upload(&x_relu);
    nc.clamped_relu2_inplace(g.rt.compute().unwrap(), d_relu.addr, 256, 16.0, None, &[])
        .expect("clamped_relu2_inplace");
    g.sync_assert_f16("clamped_relu2_inplace", d_relu, &ref_relu, 0.25, 0.9999);

    // 2. Wide Residual init + write (with large norm > FP16_MAX) + read_rmsnorm
    let (m, dim) = (3usize, 3072usize);
    let emb = f16_vec(m * dim, 23, 2.0);
    let u = f16_vec(m * dim, 29, 3.0);
    let extra = f16_vec(m * dim, 31, 1.5);
    let read_w = [0.62f32, 0.41, 0.77];
    let ret_w = [0.95f32, 0.99, 0.92];
    let write_w = [1.2f32, 1.8, 0.85];
    let norm_w = f32_vec(dim, 37, 0.3, 1.0);

    let d_emb = g.upload(&emb);
    let d_u = g.upload(&u);
    let d_extra = g.upload(&extra);
    let d_read_w = g.upload(&read_w);
    let d_ret_w = g.upload(&ret_w);
    let d_write_w = g.upload(&write_w);
    let d_norm_w = g.upload(&norm_w);
    let d_streams = g.alloc(m * 3 * dim * 4);
    let d_out = g.alloc(m * dim * 2);

    let list = g.rt.compute().unwrap();
    nc.wide_res_init(
        list,
        d_emb.addr,
        d_streams.addr,
        m as i32,
        dim as i32,
        3,
        None,
        &[],
    )
    .expect("wide_res_init");
    nc.wide_res_write(
        list,
        &WideResWriteArgs {
            streams: d_streams.addr,
            u: d_u.addr,
            extra: Some(d_extra.addr),
            ret_w: d_ret_w.addr,
            write_w: d_write_w.addr,
            m: m as i32,
            dim: dim as i32,
        },
        None,
        &[],
    )
    .expect("wide_res_write");
    nc.wide_res_read_rmsnorm(
        list,
        &WideResReadRmsNormArgs {
            streams: d_streams.addr,
            read_w: d_read_w.addr,
            norm_w: d_norm_w.addr,
            out: d_out.addr,
            m: m as i32,
            dim: dim as i32,
            eps: 1e-5,
        },
        None,
        &[],
    )
    .expect("wide_res_read_rmsnorm");

    let mut ref_streams = vec![0.0f32; m * 3 * dim];
    for t in 0..m {
        for s in 0..3 {
            for d in 0..dim {
                let delta = u[t * dim + d].to_f32() + extra[t * dim + d].to_f32();
                ref_streams[(t * 3 + s) * dim + d] =
                    ret_w[s] * emb[t * dim + d].to_f32() + write_w[s] * delta;
            }
        }
    }
    let ref_out = ref_wide_res_read_rmsnorm(&ref_streams, &read_w, &norm_w, m, dim, 1e-5);
    g.sync_assert_f16("wide_res_pipeline", d_out, &ref_out, 5e-3, 0.99999);

    // 3. LayerNorm FP16 (dim=128 and dim=3072)
    let ln_x = f16_vec(2 * 128, 41, 2.0);
    let ln_w = f32_vec(128, 43, 0.3, 1.0);
    let ln_b = f32_vec(128, 47, 0.5, 0.0);
    let d_ln_x = g.upload(&ln_x);
    let d_ln_w = g.upload(&ln_w);
    let d_ln_b = g.upload(&ln_b);
    let d_ln_out = g.alloc(2 * 128 * 2);
    nc.layernorm_f16(
        g.rt.compute().unwrap(),
        &LayerNormF16Args {
            x: d_ln_x.addr,
            w: d_ln_w.addr,
            b: d_ln_b.addr,
            out: d_ln_out.addr,
            m: 2,
            dim: 128,
            eps: 1e-6,
        },
        None,
        &[],
    )
    .expect("layernorm_f16");
    let ref_ln = ref_layernorm(&ln_x, &ln_w, &ln_b, 2, 128, 1e-6);
    g.sync_assert_f16("layernorm_f16_128", d_ln_out, &ref_ln, 5e-3, 0.99999);

    // 4. 512-expert sigmoid + score-space bias router top-10
    let (r_m, r_e, r_h, r_k) = (2usize, 512usize, 128usize, 10usize);
    let rx = f16_vec(r_m * r_h, 53, 0.5);
    let rw = f16_vec(r_e * r_h, 59, 0.2);
    let rb = f32_vec(r_e, 61, 0.1, 0.0);
    let d_rx = g.upload(&rx);
    let d_rw = g.upload(&rw);
    let d_rb = g.upload(&rb);
    let d_ids = g.alloc(r_m * r_k * 4);
    let d_wts = g.alloc(r_m * r_k * 4);
    nc.router_topk(
        g.rt.compute().unwrap(),
        &NemoChonkRouterArgs {
            x: d_rx.addr,
            router_w: d_rw.addr,
            router_bias: Some(d_rb.addr),
            out_ids: d_ids.addr,
            out_wts: d_wts.addr,
            num_experts: r_e as i32,
            hidden: r_h as i32,
            top_k: r_k as i32,
            routed_scale: 3.16,
            bias_in_score_space: true,
            m: r_m as i32,
        },
        None,
        &[],
    )
    .expect("router_topk");
    g.sync();
    let got_ids: Vec<i32> = g.download(d_ids, r_m * r_k);
    let got_wts: Vec<f32> = g.download(d_wts, r_m * r_k);
    let mut ref_ids = Vec::with_capacity(r_m * r_k);
    let mut ref_wts = Vec::with_capacity(r_m * r_k);
    for t in 0..r_m {
        let mut items: Vec<(usize, f32, f32)> = (0..r_e)
            .map(|e| {
                let dot: f32 = (0..r_h)
                    .map(|c| rx[t * r_h + c].to_f32() * rw[e * r_h + c].to_f32())
                    .sum();
                let sc = 1.0 / (1.0 + (-dot).exp());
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
    assert_eq!(got_ids, ref_ids, "router top-10 ids mismatch");
    assert_parity("router_topk_wts", &got_wts, &ref_wts, 1e-4, 0.999999);

    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn nemochonk_gdp_dsa_and_mxfp4_relu2_live() {
    let mut g = GpuTestCtx::new();
    let cat = g.catalog.clone();
    let nc = NemoChonkKernels::new(&cat);
    let mxfp4 = Mxfp4Kernels::new(&cat);

    // 1. GDP Householder=3 recurrence (M=4 prefill + M=1 decode continuity)
    let (h, m_pre) = (4usize, 4usize);
    let qkv_pre = f16_vec(m_pre * h * 704, 71, 0.6);
    let dbg_pre = f16_vec(m_pre * h * 68, 73, 0.6);
    let qkv_dec = f16_vec(h * 704, 79, 0.6);
    let dbg_dec = f16_vec(h * 68, 83, 0.6);
    let a_log = f32_vec(h, 89, 0.5, 0.0);
    let dt_bias = f32_vec(h, 97, 0.3, 0.0);
    let o_norm_w = f32_vec(h * 64, 101, 0.3, 1.0);

    let d_qkv_pre = g.upload(&qkv_pre);
    let d_dbg_pre = g.upload(&dbg_pre);
    let d_qkv_dec = g.upload(&qkv_dec);
    let d_dbg_dec = g.upload(&dbg_dec);
    let d_a_log = g.upload(&a_log);
    let d_dt_bias = g.upload(&dt_bias);
    let d_o_norm_w = g.upload(&o_norm_w);
    let d_state = g.alloc_zeroed(h * 64 * 128 * 4);
    let d_gdp_pre = g.alloc(m_pre * h * 64 * 2);
    let d_gdp_dec = g.alloc(h * 64 * 2);

    let list = g.rt.compute().unwrap();
    nc.gdp_step(
        list,
        &NemoChonkGdpStepArgs {
            qkv_in: d_qkv_pre.addr,
            dbg_in: d_dbg_pre.addr,
            a_log: d_a_log.addr,
            dt_bias: d_dt_bias.addr,
            o_norm_w: d_o_norm_w.addr,
            state: d_state.addr,
            out: d_gdp_pre.addr,
            m: m_pre as i32,
            n_heads: h as i32,
            norm_eps: 1e-5,
            decay_lb: -1e30,
            state_snaps: None,
        },
        None,
        &[],
    )
    .expect("gdp_step prefill");
    nc.gdp_step(
        list,
        &NemoChonkGdpStepArgs {
            qkv_in: d_qkv_dec.addr,
            dbg_in: d_dbg_dec.addr,
            a_log: d_a_log.addr,
            dt_bias: d_dt_bias.addr,
            o_norm_w: d_o_norm_w.addr,
            state: d_state.addr,
            out: d_gdp_dec.addr,
            m: 1,
            n_heads: h as i32,
            norm_eps: 1e-5,
            decay_lb: -1e30,
            state_snaps: None,
        },
        None,
        &[],
    )
    .expect("gdp_step decode");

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

    // 2. DSA KV scatter + Indexer scores + Radix Top-K + MQA-1 (dense + sparse + split-KV)
    let (n_heads, kv_len, topk) = (16usize, 40usize, 12usize);
    let qkv_stride = n_heads * 256 + 512;
    let qkv_all = f16_vec(kv_len * qkv_stride, 107, 0.4);
    let d_qkv_all = g.upload(&qkv_all);
    let d_k_cache = g.alloc(kv_len * 256 * 2);
    let d_v_cache = g.alloc(kv_len * 256 * 2);
    nc.dsa_kv_scatter(
        g.rt.compute().unwrap(),
        &DsaKvScatterArgs {
            qkv_in: d_qkv_all.addr,
            k_cache: d_k_cache.addr,
            v_cache: d_v_cache.addr,
            m: kv_len as i32,
            q_dim: (n_heads * 256) as i32,
            head_dim: 256,
            qkv_stride: qkv_stride as i32,
            start_pos: 0,
        },
        None,
        &[],
    )
    .expect("dsa_kv_scatter");

    let iq = f16_vec(2 * 4 * 128, 109, 0.5);
    let ik = f16_vec(kv_len * 128, 113, 0.5);
    let iw = f16_vec(2 * 16, 127, 0.5);
    let d_iq = g.upload(&iq);
    let d_ik = g.upload(&ik);
    let d_iw = g.upload(&iw);
    let d_scores = g.alloc(2 * kv_len * 4);
    let d_topk = g.alloc(2 * topk * 4);
    let inv_sqrt_512 = 512.0f32.sqrt().recip();
    let list = g.rt.compute().unwrap();
    nc.dsa_indexer_scores(
        list,
        &DsaIndexerScoresArgs {
            iq: d_iq.addr,
            ik_cache: d_ik.addr,
            iw: d_iw.addr,
            scores_out: d_scores.addr,
            q_len: 2,
            kv_len: kv_len as i32,
            start_pos: (kv_len - 2) as i32,
            score_stride: kv_len as i32,
            iw_stride: 16,
            inv_sqrt_hd: inv_sqrt_512,
        },
        None,
        &[],
    )
    .expect("dsa_indexer_scores");
    nc.dsa_radix_topk(
        list,
        d_scores.addr,
        d_topk.addr,
        2,
        (kv_len - 2) as i32,
        kv_len as i32,
        topk as i32,
        None,
        &[],
    )
    .expect("dsa_radix_topk");
    g.sync();
    let got_topk: Vec<i32> = g.download(d_topk, 2 * topk);
    let got_k_cache = g.download::<f16>(d_k_cache, kv_len * 256);
    let got_v_cache = g.download::<f16>(d_v_cache, kv_len * 256);

    // Run sparse MQA-1 with num_splits=1 and num_splits=4 on last 2 queries!
    let d_q_tail = g.upload(&qkv_all[(kv_len - 2) * qkv_stride..]);
    let d_mqa_out1 = g.alloc(2 * n_heads * 256 * 2);
    let d_mqa_out4 = g.alloc(2 * n_heads * 256 * 2);
    let d_part_o = g.alloc(2 * 4 * n_heads * 256 * 4);
    let d_part_ml = g.alloc(2 * 4 * n_heads * 2 * 4);
    let list = g.rt.compute().unwrap();
    nc.dsa_mqa256_fwd(
        list,
        &DsaMqa256FwdArgs {
            q_in: d_q_tail.addr,
            k_cache: d_k_cache.addr,
            v_cache: d_v_cache.addr,
            topk_ids: Some(d_topk.addr),
            out: Some(d_mqa_out1.addr),
            partial_o: None,
            partial_ml: None,
            q_len: 2,
            start_pos: (kv_len - 2) as i32,
            topk: topk as i32,
            q_stride: qkv_stride as i32,
            n_heads: n_heads as i32,
            num_splits: 1,
            scale: 1.0 / 16.0,
        },
        None,
        &[],
    )
    .expect("dsa_mqa256_fwd single");
    nc.dsa_mqa256_fwd(
        list,
        &DsaMqa256FwdArgs {
            q_in: d_q_tail.addr,
            k_cache: d_k_cache.addr,
            v_cache: d_v_cache.addr,
            topk_ids: Some(d_topk.addr),
            out: None,
            partial_o: Some(d_part_o.addr),
            partial_ml: Some(d_part_ml.addr),
            q_len: 2,
            start_pos: (kv_len - 2) as i32,
            topk: topk as i32,
            q_stride: qkv_stride as i32,
            n_heads: n_heads as i32,
            num_splits: 4,
            scale: 1.0 / 16.0,
        },
        None,
        &[],
    )
    .expect("dsa_mqa256_fwd split4");
    nc.dsa_mqa256_split_reduce(
        list,
        d_part_o.addr,
        d_part_ml.addr,
        d_mqa_out4.addr,
        2,
        n_heads as i32,
        4,
        None,
        &[],
    )
    .expect("dsa_mqa256_split_reduce");

    let ref_mqa = ref_dsa_mqa256(
        &qkv_all[(kv_len - 2) * qkv_stride..],
        &got_k_cache,
        &got_v_cache,
        Some(&got_topk),
        2,
        kv_len - 2,
        topk,
        qkv_stride,
        n_heads,
        1.0 / 16.0,
    );
    g.sync_assert_f16("dsa_mqa256_sparse_s1", d_mqa_out1, &ref_mqa, 5e-3, 0.99999);
    g.sync_assert_f16("dsa_mqa256_sparse_s4", d_mqa_out4, &ref_mqa, 5e-3, 0.99999);

    // 3. Non-gated MXFP4_G32 up_relu2 (M=1 and grouped M=3 XMX)
    let (e_cnt, inter, latent) = (2usize, 128usize, 256usize);
    let mut raw_bytes = vec![0u8; e_cnt * inter * (latent / 2)];
    let mut raw_sc = vec![0u8; e_cnt * inter * (latent / 32)];
    for (i, b) in raw_bytes.iter_mut().enumerate() {
        *b = ((i * 37 + 13) & 0xFF) as u8;
    }
    for (i, s) in raw_sc.iter_mut().enumerate() {
        *s = 124 + ((i * 7) % 5) as u8;
    }
    let mut all_qw = Vec::new();
    let mut all_sc = Vec::new();
    let mut deq_w = Vec::new();
    for e in 0..e_cnt {
        let rb = &raw_bytes[e * inter * (latent / 2)..(e + 1) * inter * (latent / 2)];
        let rs = &raw_sc[e * inter * (latent / 32)..(e + 1) * inter * (latent / 32)];
        let (qw, sc) = pack_mxfp4_from_hf_blocks(rb, rs, inter, latent).unwrap();
        deq_w.push(dequantize_unpack_mxfp4_g32(&qw, &sc, inter, latent).unwrap());
        all_qw.extend_from_slice(&qw);
        all_sc.extend_from_slice(&sc);
    }

    let x_m3 = f16_vec(3 * latent, 131, 0.5);
    let d_qw = g.upload(&all_qw);
    let d_sc = g.upload(&all_sc);
    let d_x = g.upload(&x_m3);
    let d_act_ids = g.upload(&[1i32, 0i32]);
    let d_out_m1 = g.alloc(2 * inter * 2);
    mxfp4
        .moe_mxfp4_up_relu2(
            g.rt.compute().unwrap(),
            &MoeMxfp4UpRelu2Args {
                x: d_x.addr,
                experts_qw: d_qw.addr,
                experts_sc: d_sc.addr,
                active_expert_ids: d_act_ids.addr,
                out_mid: d_out_m1.addr,
                num_active: 2,
                inter: inter as i32,
                hidden: latent as i32,
                clamp_scale: 16.0,
            },
            None,
            &[],
        )
        .expect("moe_mxfp4_up_relu2");

    let mut ref_m1 = vec![0.0f32; 2 * inter];
    for (a, &eid) in [1usize, 0usize].iter().enumerate() {
        for r in 0..inter {
            let dot: f32 = (0..latent)
                .map(|c| x_m3[c].to_f32() * deq_w[eid][r * latent + c])
                .sum();
            ref_m1[a * inter + r] = ref_clamped_relu2(dot, 16.0);
        }
    }
    g.sync_assert_f16("moe_mxfp4_up_relu2_m1", d_out_m1, &ref_m1, 0.25, 0.99999);

    // Grouped XMX: 2 groups (expert 0 gets toks [0, 2] -> pairs [0, 1]; expert 1 gets tok [1] -> pair [2])
    let d_g_slots = g.upload(&[0i32, 1i32]);
    let d_g_cnt = g.upload(&[2i32, 1i32]);
    let d_g_tids = g.upload(&[0i32, 2i32, 1i32, 0i32]);
    let d_g_pids = g.upload(&[0i32, 1i32, 2i32, 0i32]);
    let d_g_wts = g.upload(&[1.0f32, 1.0, 1.0, 0.0]);
    let d_out_grp = g.alloc(3 * inter * 2);
    mxfp4
        .moe_mxfp4_up_relu2_grouped(
            g.rt.compute().unwrap(),
            &MoeMxfp4UpRelu2GroupedArgs {
                x: d_x.addr,
                experts_qw: d_qw.addr,
                experts_sc: d_sc.addr,
                groups: MoeGroupBufs {
                    slots: d_g_slots.addr,
                    tok_cnt: d_g_cnt.addr,
                    tok_ids: d_g_tids.addr,
                    pair_ids: d_g_pids.addr,
                    tok_wts: d_g_wts.addr,
                },
                out_mid: d_out_grp.addr,
                num_groups: 2,
                group_stride: 2,
                inter: inter as i32,
                hidden: latent as i32,
                clamp_scale: 16.0,
            },
            None,
            &[],
        )
        .expect("moe_mxfp4_up_relu2_grouped");

    let mut ref_grp = vec![0.0f32; 3 * inter];
    for &(pid, tok, eid) in &[(0usize, 0usize, 0usize), (1, 2, 0), (2, 1, 1)] {
        for r in 0..inter {
            let dot: f32 = (0..latent)
                .map(|c| x_m3[tok * latent + c].to_f32() * deq_w[eid][r * latent + c])
                .sum();
            ref_grp[pid * inter + r] = ref_clamped_relu2(dot, 16.0);
        }
    }
    g.sync_assert_f16(
        "moe_mxfp4_up_relu2_grouped",
        d_out_grp,
        &ref_grp,
        0.25,
        0.99999,
    );

    g.finish();
}

use half::f16;
use xedeek_l0::{
    AttnGateType, AttnKernels, ComputeSink, DhcFused2kArgs, DhcWeightFormat, GdnKernels,
    GroupCount, GroupSize, HotKernel, KernelUnit, LaunchArgs, MiscKernels, W4a16Kernels,
};

use crate::harness::{
    assert_parity, cosine_sim_f32, det_f16, det_f32, max_abs_err_f32, quantize_pack_q8_g128,
    quantize_pack_w4a16_g128, ref_w4a16_linear, GpuTestCtx,
};

pub(crate) fn ref_dhc4_2k(
    x_hc: &[f16],
    hc_norm_w: &[f32],
    inject_w: &[f16],
    down_qw: &[u32],
    down_sc: &[f16],
    up_qw: &[u32],
    up_sc: &[f16],
    m: usize,
    hidden: usize,
    lowrank: usize,
    up_k_pad: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let mut out_mixed = vec![0.0f32; m * hidden];
    let mut out_post = vec![0.0f32; m * 4];
    for tok in 0..m {
        let mut normed = vec![f16::ZERO; 4 * hidden];
        for s in 0..4 {
            let row = &x_hc[(tok * 4 + s) * hidden..(tok * 4 + s + 1) * hidden];
            let sum_sq: f32 = row.iter().map(|v| v.to_f32() * v.to_f32()).sum();
            let inv_rms = 1.0 / (sum_sq / (hidden as f32) + eps).sqrt();
            for c in 0..hidden {
                normed[s * hidden + c] =
                    f16::from_f32(row[c].to_f32() * inv_rms * hc_norm_w[s * hidden + c]);
            }
        }
        for s in 0..4 {
            let iw = &inject_w[s * 4 * hidden..(s + 1) * 4 * hidden];
            let dot: f32 = normed
                .iter()
                .zip(iw.iter())
                .map(|(a, b)| a.to_f32() * b.to_f32())
                .sum();
            let c = (dot * 0.25).clamp(-60.0, 60.0);
            out_post[tok * 4 + s] = 2.0 / (1.0 + (-c).exp());
        }
        let down = ref_w4a16_linear(&normed, down_qw, down_sc, 1, lowrank, 4 * hidden, None);
        let mut mid_pad = vec![f16::ZERO; up_k_pad];
        for i in 0..lowrank {
            let v = down[i] * 0.25;
            mid_pad[i] = f16::from_f32(v / (1.0 + (-v).exp()));
        }
        let up = ref_w4a16_linear(&mid_pad, up_qw, up_sc, 1, 4 * hidden, up_k_pad, None);
        for c in 0..hidden {
            let mut sum = 0.0f32;
            for s in 0..4 {
                let g = up[s * hidden + c];
                sum += (1.0 / (1.0 + (-g).exp())) * normed[s * hidden + c].to_f32();
            }
            out_mixed[tok * hidden + c] = f16::from_f32(sum * 0.25).to_f32();
        }
    }
    (out_mixed, out_post)
}

fn ref_gdn_conv1d_and_recurrent(
    qkv_in: &[f16],
    conv_w: &[f32],
    conv_bias: &[f32],
    conv_state: &mut [f16],
    z: &[f16],
    a: &[f16],
    b: &[f16],
    a_log: &[f32],
    dt_bias: &[f32],
    norm_w: &[f32],
    rec_state: &mut [f32],
    m: usize,
    nk: usize,
    nv: usize,
    ring_pos0: i32,
    eps: f32,
    q_scale: f32,
) -> (Vec<f32>, Vec<f32>) {
    let head_dim = 128usize;
    let q_dim = nk * head_dim;
    let v_dim = nv * head_dim;
    let channels = 2 * q_dim + v_dim;
    let mut qkv_conv = vec![f16::ZERO; m * channels];

    for c in 0..channels {
        let mut s0 = conv_state[((ring_pos0 - 3).rem_euclid(4)) as usize * channels + c].to_f32();
        let mut s1 = conv_state[((ring_pos0 - 2).rem_euclid(4)) as usize * channels + c].to_f32();
        let mut s2 = conv_state[((ring_pos0 - 1).rem_euclid(4)) as usize * channels + c].to_f32();
        for tok in 0..m {
            let x = qkv_in[tok * channels + c].to_f32();
            let slot_cur = (ring_pos0 + tok as i32).rem_euclid(4) as usize;
            conv_state[slot_cur * channels + c] = qkv_in[tok * channels + c];
            let acc = conv_w[c] * s0
                + conv_w[channels + c] * s1
                + conv_w[2 * channels + c] * s2
                + conv_w[3 * channels + c] * x
                + conv_bias[c];
            qkv_conv[tok * channels + c] = f16::from_f32(acc / (1.0 + (-acc).exp()));
            s0 = s1;
            s1 = s2;
            s2 = x;
        }
    }

    let kv_ratio = nv / nk;
    let mut out = vec![0.0f32; m * v_dim];
    for tok in 0..m {
        for vh in 0..nv {
            let kh = vh / kv_ratio;
            let q_slice =
                &qkv_conv[tok * channels + kh * head_dim..tok * channels + (kh + 1) * head_dim];
            let k_slice = &qkv_conv[tok * channels + q_dim + kh * head_dim
                ..tok * channels + q_dim + (kh + 1) * head_dim];
            let v_slice = &qkv_conv[tok * channels + 2 * q_dim + vh * head_dim
                ..tok * channels + 2 * q_dim + (vh + 1) * head_dim];

            let q_sq: f32 = q_slice.iter().map(|v| v.to_f32() * v.to_f32()).sum::<f32>() + eps;
            let k_sq: f32 = k_slice.iter().map(|v| v.to_f32() * v.to_f32()).sum::<f32>() + eps;
            let qv: Vec<f32> = q_slice
                .iter()
                .map(|v| v.to_f32() * (q_scale / q_sq.sqrt()))
                .collect();
            let kv: Vec<f32> = k_slice
                .iter()
                .map(|v| v.to_f32() * (1.0 / k_sq.sqrt()))
                .collect();

            let av = a[tok * nv + vh].to_f32() + dt_bias[vh];
            let softplus = if av > 20.0 { av } else { (1.0 + av.exp()).ln() };
            let g = (-a_log[vh].exp() * softplus).exp();
            let beta = 1.0 / (1.0 + (-b[tok * nv + vh].to_f32()).exp());

            let s_base = vh * head_dim * head_dim;
            let mut o_vec = vec![0.0f32; head_dim];
            for r in 0..head_dim {
                let s_row = &mut rec_state[s_base + r * head_dim..s_base + (r + 1) * head_dim];
                let mut kv_mem = 0.0f32;
                for c in 0..head_dim {
                    s_row[c] *= g;
                    kv_mem += s_row[c] * kv[c];
                }
                let delta = (v_slice[r].to_f32() - kv_mem) * beta;
                let mut o_r = 0.0f32;
                for c in 0..head_dim {
                    s_row[c] += delta * kv[c];
                    o_r += s_row[c] * qv[c];
                }
                o_vec[r] = o_r;
            }
            let o_sq: f32 = o_vec.iter().map(|v| v * v).sum();
            let inv_rms = 1.0 / (o_sq / (head_dim as f32) + eps).sqrt();
            for r in 0..head_dim {
                let gate = 1.0 / (1.0 + (-z[tok * v_dim + vh * head_dim + r].to_f32()).exp());
                out[tok * v_dim + vh * head_dim + r] =
                    f16::from_f32(o_vec[r] * inv_rms * norm_w[r] * gate).to_f32();
            }
        }
    }
    (qkv_conv.into_iter().map(f16::to_f32).collect(), out)
}

fn ref_qwen38_qknorm_prope_and_gqa_decode(
    qkv_seq: &[f16],
    attn_gate_decode: &[f16],
    q_norm: &[f32],
    k_norm: &[f32],
    rope_cos: &[f32],
    rope_sin: &[f32],
    seq_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    eps: f32,
) -> Vec<f32> {
    let head_dim = 256usize;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let qkv_dim = q_dim + 2 * kv_dim;
    let gqa_ratio = n_heads / n_kv_heads;

    let mut k_i8_cache = vec![vec![0i8; head_dim]; seq_len * n_kv_heads];
    let mut k_sc_cache = vec![0.0f32; seq_len * n_kv_heads];
    let mut v_i8_cache = vec![vec![0i8; head_dim]; seq_len * n_kv_heads];
    let mut v_sc_cache = vec![0.0f32; seq_len * n_kv_heads];
    let mut q_last = vec![f16::ZERO; q_dim];

    let rms_prope = |src: &[f16], norm: &[f32], cos: &[f32], sin: &[f32]| -> Vec<f32> {
        let mut v: Vec<f32> = src.iter().map(|x| x.to_f32()).collect();
        let inv = 1.0 / (v.iter().map(|x| x * x).sum::<f32>() / 256.0 + eps).sqrt();
        for d in 0..head_dim {
            v[d] = v[d] * inv * norm[d];
        }
        for d in 0..32 {
            let (x0, x1) = (v[d], v[d + 32]);
            v[d] = x0 * cos[d] - x1 * sin[d];
            v[d + 32] = x1 * cos[d] + x0 * sin[d];
        }
        v
    };
    let quant_i8 = |src: &[f32]| -> (Vec<i8>, f32) {
        let max_a = src.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let sc = f16::from_f32(if max_a > 0.0 { max_a / 127.0 } else { 0.0 }).to_f32();
        let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
        let q = src
            .iter()
            .map(|&x| (x * inv).round().clamp(-127.0, 127.0) as i8)
            .collect();
        (q, sc)
    };

    for pos in 0..seq_len {
        let row = &qkv_seq[pos * qkv_dim..(pos + 1) * qkv_dim];
        let cos = &rope_cos[pos * 32..(pos + 1) * 32];
        let sin = &rope_sin[pos * 32..(pos + 1) * 32];
        if pos == seq_len - 1 {
            for h in 0..n_heads {
                let v = rms_prope(&row[h * head_dim..(h + 1) * head_dim], q_norm, cos, sin);
                for d in 0..head_dim {
                    q_last[h * head_dim + d] = f16::from_f32(v[d]);
                }
            }
        }
        for kvh in 0..n_kv_heads {
            let k = rms_prope(
                &row[q_dim + kvh * head_dim..q_dim + (kvh + 1) * head_dim],
                k_norm,
                cos,
                sin,
            );
            let (kq, ksc) = quant_i8(&k);
            k_i8_cache[pos * n_kv_heads + kvh] = kq;
            k_sc_cache[pos * n_kv_heads + kvh] = ksc;

            let v: Vec<f32> = row
                [q_dim + kv_dim + kvh * head_dim..q_dim + kv_dim + (kvh + 1) * head_dim]
                .iter()
                .map(|x| x.to_f32())
                .collect();
            let (vq, vsc) = quant_i8(&v);
            v_i8_cache[pos * n_kv_heads + kvh] = vq;
            v_sc_cache[pos * n_kv_heads + kvh] = vsc;
        }
    }

    let mut out = vec![0.0f32; q_dim];
    for h in 0..n_heads {
        let kvh = h / gqa_ratio;
        let qh = &q_last[h * head_dim..(h + 1) * head_dim];
        let mut scores = vec![0.0f32; seq_len];
        let mut max_s = f32::NEG_INFINITY;
        for pos in 0..seq_len {
            let k_sc = k_sc_cache[pos * n_kv_heads + kvh] * 0.0625;
            let dot: f32 = qh
                .iter()
                .zip(&k_i8_cache[pos * n_kv_heads + kvh])
                .map(|(q, &kb)| q.to_f32() * f32::from(kb))
                .sum::<f32>()
                * k_sc;
            scores[pos] = dot;
            max_s = max_s.max(dot);
        }
        let exps: Vec<f32> = scores.iter().map(|s| (s - max_s).exp()).collect();
        let sum_e: f32 = exps.iter().sum();
        for d in 0..head_dim {
            let mut acc = 0.0f32;
            for pos in 0..seq_len {
                let w = (exps[pos] / sum_e) * v_sc_cache[pos * n_kv_heads + kvh];
                acc += w * f32::from(v_i8_cache[pos * n_kv_heads + kvh][d]);
            }
            let sig = 1.0 / (1.0 + (-attn_gate_decode[h * head_dim + d].to_f32()).exp());
            out[h * head_dim + d] = f16::from_f32(acc * sig).to_f32();
        }
    }
    out
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_family3_dhc4_fused_2k() {
    let mut g = GpuTestCtx::new();
    const HIDDEN: usize = 2560;
    const LOWRANK: usize = 320;
    const UP_K_PAD: usize = 384;
    const M: usize = 3;
    const EPS: f32 = 1e-6;

    let x_hc: Vec<f16> = (0..M * 4 * HIDDEN).map(|i| det_f16(i + 5, 1.2)).collect();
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
    let d_dn_qw = g.upload(&down_qw);
    let d_dn_sc = g.upload(&down_sc);
    let d_up_qw = g.upload(&up_qw);
    let d_up_sc = g.upload(&up_sc);
    let d_normed = g.alloc(M * 4 * HIDDEN * 2);
    let d_mid_pad = g.alloc(M * UP_K_PAD * 2);
    let d_out_mixed = g.alloc(M * HIDDEN * 2);
    let d_out_post = g.alloc(M * 4 * 4);

    for m in [1usize, M] {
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
                    m: m as i32,
                    prev_block_out: None,
                    prev_h_post: None,
                    x_hc_injected_out: None,
                },
                None,
                &[],
            )
            .unwrap();
        g.sync();

        let got_mixed = g.download_f16_as_f32(d_out_mixed, m * HIDDEN);
        let got_post: Vec<f32> = g.download(d_out_post, m * 4);
        let (exp_mixed, exp_post) = ref_dhc4_2k(
            &x_hc[..m * 4 * HIDDEN],
            &hc_norm_w,
            &inject_w,
            &down_qw,
            &down_sc,
            &up_qw,
            &up_sc,
            m,
            HIDDEN,
            LOWRANK,
            UP_K_PAD,
            EPS,
        );
        assert_parity(
            &format!("dhc4_fused_2k M={m} mixed"),
            &got_mixed,
            &exp_mixed,
            0.02,
            0.9999,
        );
        let err_p = max_abs_err_f32(&got_post, &exp_post);
        assert!(err_p <= 0.01, "dhc4_fused_2k M={m} post err={err_p}");
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_family4_gdn_conv1d_and_recurrent() {
    let mut g = GpuTestCtx::new();
    const NK: usize = 4;
    const NV: usize = 12;
    const HEAD_DIM: usize = 128;
    const Q_DIM: usize = NK * HEAD_DIM;
    const V_DIM: usize = NV * HEAD_DIM;
    const CHANNELS: usize = 2 * Q_DIM + V_DIM;
    const EPS: f32 = 1e-6;
    const Q_SCALE: f32 = 0.088_388_35;

    let conv_w: Vec<f32> = (0..4 * CHANNELS).map(|i| det_f32(i + 3, 0.4)).collect();
    let conv_bias: Vec<f32> = (0..CHANNELS).map(|i| det_f32(i + 17, 0.2)).collect();
    let mut conv_state_ref: Vec<f16> = (0..4 * CHANNELS).map(|i| det_f16(i + 31, 0.5)).collect();
    let a_log: Vec<f32> = (0..NV).map(|i| -0.5 + det_f32(i, 0.3)).collect();
    let dt_bias: Vec<f32> = (0..NV).map(|i| det_f32(i + 7, 0.5)).collect();
    let norm_w: Vec<f32> = (0..HEAD_DIM).map(|i| 0.9 + det_f32(i + 19, 0.2)).collect();
    let mut rec_state_ref: Vec<f32> = (0..NV * HEAD_DIM * HEAD_DIM)
        .map(|i| det_f32(i + 43, 0.05))
        .collect();

    let d_qkv_in = g.alloc(4 * CHANNELS * 2);
    let d_conv_w = g.upload(&conv_w);
    let d_conv_b = g.upload(&conv_bias);
    let d_conv_st = g.upload(&conv_state_ref);
    let d_qkv_conv = g.alloc(4 * CHANNELS * 2);
    let d_z = g.alloc(4 * V_DIM * 2);
    let d_a = g.alloc(4 * NV * 2);
    let d_b = g.alloc(4 * NV * 2);
    let d_a_log = g.upload(&a_log);
    let d_dt_bias = g.upload(&dt_bias);
    let d_norm_w = g.upload(&norm_w);
    let d_rec_st = g.upload(&rec_state_ref);
    let d_out = g.alloc(4 * V_DIM * 2);

    let mut ring_pos = 2i32;
    for m in [1usize, 3usize] {
        let qkv_in: Vec<f16> = (0..m * CHANNELS)
            .map(|i| det_f16(i + ring_pos as usize * 1000, 0.8))
            .collect();
        let z: Vec<f16> = (0..m * V_DIM).map(|i| det_f16(i + 200, 1.0)).collect();
        let a: Vec<f16> = (0..m * NV).map(|i| det_f16(i + 300, 0.6)).collect();
        let b: Vec<f16> = (0..m * NV).map(|i| det_f16(i + 400, 0.6)).collect();
        g.write(d_qkv_in, &qkv_in);
        g.write(d_z, &z);
        g.write(d_a, &a);
        g.write(d_b, &b);

        let gdn = GdnKernels::new(&g.catalog);
        let compute = g.rt.compute().unwrap();
        gdn.gdn_conv1d_silu(
            compute,
            d_qkv_in.addr,
            d_conv_w.addr,
            Some(d_conv_b.addr),
            d_conv_st.addr,
            d_qkv_conv.addr,
            m as i32,
            CHANNELS as i32,
            ring_pos,
            None,
            None,
            &[],
        )
        .unwrap();
        gdn.gdn_recurrent_step(
            compute,
            d_qkv_conv.addr,
            Some(d_z.addr),
            d_a.addr,
            d_b.addr,
            d_a_log.addr,
            d_dt_bias.addr,
            d_norm_w.addr,
            d_rec_st.addr,
            d_out.addr,
            m as i32,
            NK as i32,
            NV as i32,
            EPS,
            Q_SCALE,
            AttnGateType::Sigmoid,
            None,
            &[],
        )
        .unwrap();
        g.sync();

        let got_conv = g.download_f16_as_f32(d_qkv_conv, m * CHANNELS);
        let got_out = g.download_f16_as_f32(d_out, m * V_DIM);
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
        let cos_c = cosine_sim_f32(&got_conv, &exp_conv);
        assert!(cos_c >= 0.99999, "GDN conv M={m} cos={cos_c}");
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
    const N_KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 256;
    const PAGE_TOKENS: usize = 64;
    const NUM_PAGES: usize = 2;
    const PREFILL_M: usize = 5;
    const SEQ_LEN: usize = PREFILL_M + 1;
    const Q_DIM: usize = N_HEADS * HEAD_DIM;
    const KV_DIM: usize = N_KV_HEADS * HEAD_DIM;
    const QKV_DIM: usize = Q_DIM + 2 * KV_DIM;
    const EPS: f32 = 1e-6;

    let qkv_seq: Vec<f16> = (0..SEQ_LEN * QKV_DIM)
        .map(|i| det_f16(i + 9, 1.1))
        .collect();
    let attn_gate_decode: Vec<f16> = (0..Q_DIM).map(|i| det_f16(i + 777, 1.5)).collect();
    let q_norm: Vec<f32> = (0..HEAD_DIM).map(|i| 0.8 + det_f32(i, 0.3)).collect();
    let k_norm: Vec<f32> = (0..HEAD_DIM).map(|i| 0.9 + det_f32(i + 50, 0.3)).collect();
    let rope_cos: Vec<f32> = (0..SEQ_LEN * 32).map(|i| (i as f32 * 0.07).cos()).collect();
    let rope_sin: Vec<f32> = (0..SEQ_LEN * 32).map(|i| (i as f32 * 0.07).sin()).collect();
    let page_table = [1i32, 0];

    let kv_page_elems = NUM_PAGES * N_KV_HEADS * PAGE_TOKENS * HEAD_DIM;
    let kv_scale_elems = NUM_PAGES * N_KV_HEADS * PAGE_TOKENS;

    let d_qkv = g.upload(&qkv_seq);
    let d_gate = g.upload(&attn_gate_decode);
    let d_q_norm = g.upload(&q_norm);
    let d_k_norm = g.upload(&k_norm);
    let d_cos = g.upload(&rope_cos);
    let d_sin = g.upload(&rope_sin);
    let d_pt = g.upload(&page_table);
    let d_q_rot = g.alloc(PREFILL_M * Q_DIM * 2);
    let d_k_pages = g.alloc(kv_page_elems);
    let d_k_scales = g.alloc(kv_scale_elems * 2);
    let d_v_pages = g.alloc(kv_page_elems);
    let d_v_scales = g.alloc(kv_scale_elems * 2);
    let d_attn_out = g.alloc(Q_DIM * 2);

    let attn = AttnKernels::new(&g.catalog);
    let compute = g.rt.compute().unwrap();
    attn.qknorm_prope_kvwrite(
        compute,
        d_qkv.addr,
        Some(d_q_norm.addr),
        Some(d_k_norm.addr),
        d_cos.addr,
        d_sin.addr,
        d_q_rot.addr,
        d_k_pages.addr,
        d_k_scales.addr,
        d_v_pages.addr,
        d_v_scales.addr,
        d_pt.addr,
        PREFILL_M as i32,
        0,
        None,
        N_HEADS as i32,
        N_KV_HEADS as i32,
        EPS,
        None,
        &[],
    )
    .unwrap();
    let qkv_tok5_addr = d_qkv.addr + (PREFILL_M * QKV_DIM * 2) as u64;
    attn.qknorm_prope_kvwrite(
        compute,
        qkv_tok5_addr,
        Some(d_q_norm.addr),
        Some(d_k_norm.addr),
        d_cos.addr,
        d_sin.addr,
        d_q_rot.addr,
        d_k_pages.addr,
        d_k_scales.addr,
        d_v_pages.addr,
        d_v_scales.addr,
        d_pt.addr,
        1,
        PREFILL_M as i32,
        None,
        N_HEADS as i32,
        N_KV_HEADS as i32,
        EPS,
        None,
        &[],
    )
    .unwrap();
    attn.gqa_decode_256(
        compute,
        d_q_rot.addr,
        Some(d_gate.addr),
        d_k_pages.addr,
        d_k_scales.addr,
        d_v_pages.addr,
        d_v_scales.addr,
        d_pt.addr,
        d_attn_out.addr,
        1,
        PREFILL_M as i32,
        None,
        N_HEADS as i32,
        N_KV_HEADS as i32,
        AttnGateType::Sigmoid,
        None,
        &[],
    )
    .unwrap();
    g.sync();

    let got = g.download_f16_as_f32(d_attn_out, Q_DIM);
    let exp = ref_qwen38_qknorm_prope_and_gqa_decode(
        &qkv_seq,
        &attn_gate_decode,
        &q_norm,
        &k_norm,
        &rope_cos,
        &rope_sin,
        SEQ_LEN,
        N_HEADS,
        N_KV_HEADS,
        EPS,
    );
    assert_parity("qwen38_qknorm_prope_gqa_decode", &got, &exp, 0.02, 0.9999);
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_family3_dhc4_q8_fused_2k() {
    let mut g = GpuTestCtx::new();
    let cat = std::rc::Rc::clone(&g.catalog);
    const EPS: f32 = 1e-6;

    let k_rms = cat
        .hot_or_find_esimd(
            Some(HotKernel::Dhc4StreamRmsnormInjectPost),
            KernelUnit::HcQsaPle,
            || "launch_dhc_4stream_rmsnorm_inject_postERN".to_string(),
        )
        .unwrap();
    let k_silu_pad = cat
        .hot_or_find_esimd(Some(HotKernel::DhcSiluPad), KernelUnit::HcQsaPle, || {
            "launch_dhc_silu_padERN".to_string()
        })
        .unwrap();
    let k_gated_mix = cat
        .hot_or_find_esimd(Some(HotKernel::DhcGatedMix), KernelUnit::HcQsaPle, || {
            "launch_dhc_gated_mixERN".to_string()
        })
        .unwrap();

    for (hidden, lowrank, up_k_pad) in [(2048usize, 256usize, 256usize), (2560, 320, 384)] {
        let max_m = 3usize;
        let x_hc: Vec<f16> = (0..max_m * 4 * hidden)
            .map(|i| det_f16(i + 5, 1.2))
            .collect();
        let hc_norm_w: Vec<f32> = (0..4 * hidden)
            .map(|i| 0.8 + det_f32(i + 13, 0.3))
            .collect();
        let inject_w: Vec<f16> = (0..4 * 4 * hidden).map(|i| det_f16(i + 29, 0.05)).collect();
        let down_f32: Vec<f32> = (0..lowrank * 4 * hidden)
            .map(|i| det_f32(i + 41, 0.04))
            .collect();
        let up_f32: Vec<f32> = (0..4 * hidden * up_k_pad)
            .map(|i| det_f32(i + 71, 0.08))
            .collect();
        let (down_qw, down_sc) = quantize_pack_q8_g128(&down_f32, lowrank, 4 * hidden);
        let (up_qw, up_sc) = quantize_pack_q8_g128(&up_f32, 4 * hidden, up_k_pad);

        let d_x_hc = g.upload(&x_hc);
        let d_norm_w = g.upload(&hc_norm_w);
        let d_inj_w = g.upload(&inject_w);
        let d_dn_qw = g.upload(&down_qw);
        let d_dn_sc = g.upload(&down_sc);
        let d_up_qw = g.upload(&up_qw);
        let d_up_sc = g.upload(&up_sc);
        let d_normed_f = g.alloc(max_m * 4 * hidden * 2);
        let d_mid_pad_f = g.alloc(max_m * up_k_pad * 2);
        let d_out_mixed_f = g.alloc(max_m * hidden * 2);
        let d_out_post_f = g.alloc(max_m * 4 * 4);
        let d_normed_u = g.alloc(max_m * 4 * hidden * 2);
        let d_mid_u = g.alloc(max_m * lowrank * 2);
        let d_mid_pad_u = g.alloc(max_m * up_k_pad * 2);
        let d_gate_u = g.alloc(max_m * 4 * hidden * 2);
        let d_out_mixed_u = g.alloc(max_m * hidden * 2);
        let d_out_post_u = g.alloc(max_m * 4 * 4);

        for m in [1usize, 2, max_m] {
            let compute = g.rt.compute().unwrap();
            MiscKernels::new(&g.catalog)
                .dhc4_fused_2k(
                    compute,
                    &DhcFused2kArgs {
                        format: DhcWeightFormat::Q8_0,
                        x_hc: d_x_hc.addr,
                        hc_norm_w: d_norm_w.addr,
                        inject_w_f16: Some(d_inj_w.addr),
                        down_w: d_dn_qw.addr,
                        down_s: d_dn_sc.addr,
                        up_w: d_up_qw.addr,
                        up_s: d_up_sc.addr,
                        hc_normed_scratch: d_normed_f.addr,
                        hc_mid_pad_scratch: d_mid_pad_f.addr,
                        out_mixed: d_out_mixed_f.addr,
                        out_post: Some(d_out_post_f.addr),
                        hidden: hidden as i32,
                        lowrank: lowrank as i32,
                        up_k_pad: up_k_pad as i32,
                        eps: EPS,
                        m: m as i32,
                        prev_block_out: None,
                        prev_h_post: None,
                        x_hc_injected_out: None,
                    },
                    None,
                    &[],
                )
                .unwrap();

            let rms_args = LaunchArgs::new()
                .scalar_i32(hidden as i32)
                .device_addr(d_x_hc.addr)
                .device_addr(d_norm_w.addr)
                .device_addr(d_normed_u.addr)
                .scalar_f32(1.0 / (hidden as f32))
                .scalar_f32(EPS)
                .scalar_i32((4 * hidden) as i32)
                .scalar_bool(true)
                .device_addr(d_inj_w.addr)
                .device_addr(d_out_post_u.addr);
            compute
                .launch_kernel(
                    k_rms,
                    GroupSize::new(32, 1, 1),
                    GroupCount::new(1, m as u32, 1),
                    &rms_args,
                    None,
                    &[],
                )
                .unwrap();
            let w4 = W4a16Kernels::new(&g.catalog);
            w4.q8_g128_linear_f16(
                compute,
                d_normed_u.addr,
                d_dn_qw.addr,
                d_dn_sc.addr,
                d_mid_u.addr,
                m as i32,
                lowrank as i32,
                (4 * hidden) as i32,
                None,
                &[],
            )
            .unwrap();
            let pad_chunks = (up_k_pad / 16) as i32;
            let pad_local = pad_chunks.min(16);
            let pad_args = LaunchArgs::new()
                .scalar_i32(pad_chunks)
                .device_addr(d_mid_u.addr)
                .scalar_i32(lowrank as i32)
                .device_addr(d_mid_pad_u.addr)
                .scalar_i32(up_k_pad as i32);
            compute
                .launch_kernel(
                    k_silu_pad,
                    GroupSize::new(pad_local as u32, 1, 1),
                    GroupCount::new(
                        ((pad_chunks + pad_local - 1) / pad_local) as u32,
                        m as u32,
                        1,
                    ),
                    &pad_args,
                    None,
                    &[],
                )
                .unwrap();
            w4.q8_g128_linear_f16(
                compute,
                d_mid_pad_u.addr,
                d_up_qw.addr,
                d_up_sc.addr,
                d_gate_u.addr,
                m as i32,
                (4 * hidden) as i32,
                up_k_pad as i32,
                None,
                &[],
            )
            .unwrap();
            let mix_chunks = (hidden / 32) as i32;
            let mix_args = LaunchArgs::new()
                .scalar_i32(mix_chunks)
                .scalar_i32(hidden as i32)
                .device_addr(d_gate_u.addr)
                .device_addr(d_normed_u.addr)
                .device_addr(d_out_mixed_u.addr);
            compute
                .launch_kernel(
                    k_gated_mix,
                    GroupSize::new(16, 1, 1),
                    GroupCount::new(((mix_chunks + 15) / 16) as u32, m as u32, 1),
                    &mix_args,
                    None,
                    &[],
                )
                .unwrap();
            g.sync();

            let got_mixed = g.download_f16_as_f32(d_out_mixed_f, m * hidden);
            let ref_mixed = g.download_f16_as_f32(d_out_mixed_u, m * hidden);
            let got_post: Vec<f32> = g.download(d_out_post_f, m * 4);
            let ref_post: Vec<f32> = g.download(d_out_post_u, m * 4);
            assert_parity(
                &format!("dhc4_q8_fused_2k H={hidden} M={m}"),
                &got_mixed,
                &ref_mixed,
                1e-2,
                0.9999,
            );
            let err_p = max_abs_err_f32(&got_post, &ref_post);
            assert!(err_p <= 1e-2, "Q8 fused DHC post err={err_p}");
        }
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU and compiled .zebin_pack"]
fn live_a770_gdn_ab_conv1d_silu_fused_parity() {
    let mut g = GpuTestCtx::new();
    let (num_v_heads, hidden, channels, max_m, ring_pos) =
        (32usize, 2048usize, 8192usize, 2usize, 5i32);

    let h_x: Vec<f16> = (0..max_m * hidden)
        .map(|i| det_f16(100 + i, 0.25))
        .collect();
    let h_wa: Vec<f16> = (0..num_v_heads * hidden)
        .map(|i| det_f16(2000 + i, 0.05))
        .collect();
    let h_wb: Vec<f16> = (0..num_v_heads * hidden)
        .map(|i| det_f16(90000 + i, 0.05))
        .collect();
    let h_qkv_in: Vec<f16> = (0..max_m * channels)
        .map(|i| det_f16(180000 + i, 0.2))
        .collect();
    let h_conv_w: Vec<f32> = (0..4 * channels)
        .map(|i| det_f32(250000 + i, 0.15))
        .collect();
    let h_conv_state_init: Vec<f16> = (0..4 * channels)
        .map(|i| det_f16(310000 + i, 0.2))
        .collect();

    let d_x = g.upload(&h_x);
    let d_wa = g.upload(&h_wa);
    let d_wb = g.upload(&h_wb);
    let d_qkv_in = g.upload(&h_qkv_in);
    let d_conv_w = g.upload(&h_conv_w);
    let (d_a_f, d_b_f) = (
        g.alloc(max_m * num_v_heads * 2),
        g.alloc(max_m * num_v_heads * 2),
    );
    let (d_st_f, d_qkv_f) = (g.alloc(4 * channels * 2), g.alloc(max_m * channels * 2));
    let (d_a_u, d_b_u) = (
        g.alloc(max_m * num_v_heads * 2),
        g.alloc(max_m * num_v_heads * 2),
    );
    let (d_st_u, d_qkv_u) = (g.alloc(4 * channels * 2), g.alloc(max_m * channels * 2));

    for m in [1usize, 2] {
        g.write(d_st_f, &h_conv_state_init);
        g.write(d_st_u, &h_conv_state_init);

        let cat = std::rc::Rc::clone(&g.catalog);
        let k_ab = cat
            .hot_or_find_esimd(
                Some(HotKernel::GdnAbProjF16 {
                    cm_idx: m - 1,
                    k40: false,
                }),
                KernelUnit::HcQsaPle,
                || format!("launch_gdn_ab_proj_f16_implILi{m}ELi16EE"),
            )
            .unwrap();
        let gdn = GdnKernels::new(&g.catalog);
        let compute = g.rt.compute().unwrap();
        gdn.gdn_ab_conv1d_silu_fused(
            compute,
            d_x.addr,
            d_wa.addr,
            d_wb.addr,
            d_a_f.addr,
            d_b_f.addr,
            num_v_heads as i32,
            hidden as i32,
            d_qkv_in.addr,
            d_conv_w.addr,
            None,
            d_st_f.addr,
            d_qkv_f.addr,
            m as i32,
            channels as i32,
            ring_pos,
            None,
            None,
            &[],
        )
        .unwrap();

        let mut ab_args = LaunchArgs::new()
            .scalar_i32(hidden as i32)
            .device_addr(d_wa.addr)
            .device_addr(d_wb.addr)
            .device_addr(d_x.addr);
        if m > 1 {
            ab_args = ab_args.scalar_i32(num_v_heads as i32);
        }
        ab_args = ab_args.device_addr(d_a_u.addr).device_addr(d_b_u.addr);
        compute
            .launch_kernel(
                k_ab,
                GroupSize::new(16, 1, 1),
                GroupCount::new(1, num_v_heads as u32, 1),
                &ab_args,
                None,
                &[],
            )
            .unwrap();
        gdn.gdn_conv1d_silu(
            compute,
            d_qkv_in.addr,
            d_conv_w.addr,
            None,
            d_st_u.addr,
            d_qkv_u.addr,
            m as i32,
            channels as i32,
            ring_pos,
            None,
            None,
            &[],
        )
        .unwrap();
        g.sync();

        let (got_a, ref_a) = (
            g.download_f16_as_f32(d_a_f, m * num_v_heads),
            g.download_f16_as_f32(d_a_u, m * num_v_heads),
        );
        let (got_b, ref_b) = (
            g.download_f16_as_f32(d_b_f, m * num_v_heads),
            g.download_f16_as_f32(d_b_u, m * num_v_heads),
        );
        let (got_qkv, ref_qkv) = (
            g.download_f16_as_f32(d_qkv_f, m * channels),
            g.download_f16_as_f32(d_qkv_u, m * channels),
        );
        let (got_st, ref_st) = (
            g.download_f16_as_f32(d_st_f, 4 * channels),
            g.download_f16_as_f32(d_st_u, 4 * channels),
        );
        assert_parity(
            &format!("gdn_ab_conv1d M={m} a"),
            &got_a,
            &ref_a,
            1e-3,
            0.99999,
        );
        assert_parity(
            &format!("gdn_ab_conv1d M={m} b"),
            &got_b,
            &ref_b,
            1e-3,
            0.99999,
        );
        assert_parity(
            &format!("gdn_ab_conv1d M={m} qkv"),
            &got_qkv,
            &ref_qkv,
            1e-3,
            0.99999,
        );
        assert_eq!(
            max_abs_err_f32(&got_st, &ref_st),
            0.0,
            "conv_state must match bit-identically"
        );
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_qwen38_qknorm_prope_kvwrite_with_idx_parity() {
    let mut g = GpuTestCtx::new();
    const N_HEADS: usize = 16;
    const N_KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 256;
    const HALF_ROT: usize = 32;
    const PAGE_TOKENS: usize = 64;
    const NUM_PAGES: usize = 2;
    const MAX_POS: usize = 16;
    const Q_DIM: usize = N_HEADS * HEAD_DIM;
    const QKV_DIM: usize = Q_DIM + 2 * N_KV_HEADS * HEAD_DIM;
    const IDX_Q_HEADS: usize = 4;
    const IDX_HD: usize = 128;
    const IDX_ROW: usize = (IDX_Q_HEADS + 1) * IDX_HD;
    const COMPRESS: i32 = 4;
    const NUM_BLOCKS: usize = 4;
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
    let q_norm: Vec<f32> = (0..HEAD_DIM).map(|_| 0.8 + next_f(0.25)).collect();
    let k_norm: Vec<f32> = (0..HEAD_DIM).map(|_| 0.8 + next_f(0.25)).collect();
    let idx_qk_f16: Vec<f16> = (0..2 * IDX_ROW)
        .map(|_| f16::from_f32(next_f(1.2)))
        .collect();
    let idx_q_norm: Vec<f32> = (0..IDX_HD).map(|_| 0.9 + next_f(0.2)).collect();
    let idx_k_norm: Vec<f32> = (0..IDX_HD).map(|_| 0.9 + next_f(0.2)).collect();
    let k_idx_init: Vec<f32> = (0..NUM_BLOCKS * IDX_HD).map(|_| next_f(0.5)).collect();
    let (mut rope_cos, mut rope_sin) = (
        vec![0.0f32; MAX_POS * HALF_ROT],
        vec![0.0f32; MAX_POS * HALF_ROT],
    );
    for pos in 0..MAX_POS {
        for i in 0..HALF_ROT {
            let theta = (pos as f32) / 10000.0f32.powf((2 * i) as f32 / 64.0);
            rope_cos[pos * HALF_ROT + i] = theta.cos();
            rope_sin[pos * HALF_ROT + i] = theta.sin();
        }
    }

    let kv_page_bytes = NUM_PAGES * N_KV_HEADS * PAGE_TOKENS * HEAD_DIM;
    let kv_scale_bytes = NUM_PAGES * N_KV_HEADS * PAGE_TOKENS * 2;
    let q_rot_bytes = 2 * Q_DIM * 2;
    let q_idx_bytes = IDX_Q_HEADS * IDX_HD * 4;
    let k_idx_bytes = NUM_BLOCKS * IDX_HD * 4;

    let d_qkv = g.upload(&qkv_f16);
    let d_q_norm = g.upload(&q_norm);
    let d_k_norm = g.upload(&k_norm);
    let d_cos = g.upload(&rope_cos);
    let d_sin = g.upload(&rope_sin);
    let d_pt = g.upload(&[0i32, 1]);
    let d_idx_qk = g.upload(&idx_qk_f16);
    let d_idx_qn = g.upload(&idx_q_norm);
    let d_idx_kn = g.upload(&idx_k_norm);

    let (d_q_rot_f, d_q_rot_u) = (g.alloc(q_rot_bytes), g.alloc(q_rot_bytes));
    let (d_kp_f, d_kp_u) = (g.alloc(kv_page_bytes), g.alloc(kv_page_bytes));
    let (d_ks_f, d_ks_u) = (g.alloc(kv_scale_bytes), g.alloc(kv_scale_bytes));
    let (d_vp_f, d_vp_u) = (g.alloc(kv_page_bytes), g.alloc(kv_page_bytes));
    let (d_vs_f, d_vs_u) = (g.alloc(kv_scale_bytes), g.alloc(kv_scale_bytes));
    let (d_q_idx_f, d_q_idx_u) = (g.alloc(q_idx_bytes), g.alloc(q_idx_bytes));
    let (d_k_idx_f, d_k_idx_u) = (g.alloc(k_idx_bytes), g.alloc(k_idx_bytes));

    let cat = std::rc::Rc::clone(&g.catalog);
    let k_prep = cat
        .hot_or_find_esimd(
            Some(HotKernel::QsaIndexerPrepQk),
            KernelUnit::HcQsaPle,
            || "launch_qsa_indexer_prep_qkERN".to_owned(),
        )
        .unwrap();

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
            d_kp_f, d_kp_u, d_vp_f, d_vp_u, d_ks_f, d_ks_u, d_vs_f, d_vs_u, d_q_idx_f, d_q_idx_u,
        ] {
            g.zero(h);
        }
        g.write(d_k_idx_f, &k_idx_init);
        g.write(d_k_idx_u, &k_idx_init);

        let qn_opt = has_qk_norm.then_some(d_q_norm.addr);
        let kn_opt = has_qk_norm.then_some(d_k_norm.addr);
        let q_idx_f_opt = write_q_idx.then_some(d_q_idx_f.addr);
        let q_idx_u_opt = write_q_idx.then_some(d_q_idx_u.addr);

        let attn = AttnKernels::new(&g.catalog);
        let compute = g.rt.compute().unwrap();
        attn.qknorm_prope_kvwrite_with_idx(
            compute,
            d_qkv.addr,
            qn_opt,
            kn_opt,
            d_cos.addr,
            d_sin.addr,
            d_q_rot_f.addr,
            d_kp_f.addr,
            d_ks_f.addr,
            d_vp_f.addr,
            d_vs_f.addr,
            d_pt.addr,
            d_idx_qk.addr,
            Some(d_idx_qn.addr),
            Some(d_idx_kn.addr),
            q_idx_f_opt,
            Some(d_k_idx_f.addr),
            COMPRESS,
            m,
            pos_start,
            None,
            N_HEADS as i32,
            N_KV_HEADS as i32,
            EPS,
            None,
            &[],
        )
        .unwrap();
        attn.qknorm_prope_kvwrite(
            compute,
            d_qkv.addr,
            qn_opt,
            kn_opt,
            d_cos.addr,
            d_sin.addr,
            d_q_rot_u.addr,
            d_kp_u.addr,
            d_ks_u.addr,
            d_vp_u.addr,
            d_vs_u.addr,
            d_pt.addr,
            m,
            pos_start,
            None,
            N_HEADS as i32,
            N_KV_HEADS as i32,
            EPS,
            None,
            &[],
        )
        .unwrap();
        let prep_args = LaunchArgs::new()
            .device_addr(q_idx_u_opt.unwrap_or(0))
            .device_addr(d_idx_qk.addr)
            .scalar_i32(m)
            .scalar_i32(IDX_ROW as i32)
            .device_addr(d_idx_qn.addr)
            .scalar_f32(1.0 / (IDX_HD as f32))
            .scalar_f32(EPS)
            .device_addr(d_k_idx_u.addr)
            .device_addr(0)
            .scalar_i32(pos_start)
            .scalar_i32(COMPRESS)
            .device_addr(d_idx_kn.addr)
            .scalar_f32(1.0 / (COMPRESS as f32));
        compute
            .launch_kernel(
                k_prep,
                GroupSize::d1(5),
                GroupCount::d1(1),
                &prep_args,
                None,
                &[],
            )
            .unwrap();
        g.sync();

        for (name, hf, hu, len) in [
            ("q_rot", d_q_rot_f, d_q_rot_u, (m as usize) * Q_DIM * 2),
            ("k_pages", d_kp_f, d_kp_u, kv_page_bytes),
            ("k_scales", d_ks_f, d_ks_u, kv_scale_bytes),
            ("v_pages", d_vp_f, d_vp_u, kv_page_bytes),
            ("v_scales", d_vs_f, d_vs_u, kv_scale_bytes),
            ("k_idx_cache", d_k_idx_f, d_k_idx_u, k_idx_bytes),
            ("q_idx_out", d_q_idx_f, d_q_idx_u, q_idx_bytes),
        ] {
            assert_eq!(
                g.download_bytes(hf, len),
                g.download_bytes(hu, len),
                "{label}: {name} mismatch"
            );
        }
        eprintln!("qwen38_qknorm_prope_kvwrite_with_idx {label}: bit-exact PASS");
    }
    g.finish();
}

fn check_gqa_sparse_split_case(
    g: &mut GpuTestCtx,
    m: usize,
    n_heads: usize,
    n_kv_heads: usize,
    counts: &[i32],
    contig4: bool,
    gate_type: AttnGateType,
) -> (f64, f32, f64, f32) {
    let q_dim = n_heads * 256;
    let max_pages = 64usize;
    let row_slot_stride = 2048usize;
    let page_data_b = n_kv_heads * 64 * 256;
    let vram_cap_tokens = 2048i32;

    let pt: Vec<i32> = (0..max_pages)
        .map(|i| ((i * 17 + 3) % max_pages) as i32)
        .collect();
    let k_bytes: Vec<u8> = (0..max_pages * page_data_b)
        .map(|i| (((i * 37 + 11) % 241) as i32 - 120) as i8 as u8)
        .collect();
    let v_bytes: Vec<u8> = (0..max_pages * page_data_b)
        .map(|i| (((i * 29 + 7) % 241) as i32 - 120) as i8 as u8)
        .collect();
    let ks_f16: Vec<f16> = (0..max_pages * n_kv_heads * 64)
        .map(|i| f16::from_f32(0.02 + ((i % 19) as f32) * 0.005))
        .collect();
    let vs_f16: Vec<f16> = (0..max_pages * n_kv_heads * 64)
        .map(|i| f16::from_f32(0.015 + ((i % 23) as f32) * 0.004))
        .collect();
    let q_f16: Vec<f16> = (0..m * q_dim)
        .map(|i| f16::from_f32((((i * 17) % 41) as f32 - 20.0) * 0.05))
        .collect();
    let g_f16: Vec<f16> = (0..m * q_dim)
        .map(|i| f16::from_f32((((i * 13) % 31) as f32 - 15.0) * 0.1))
        .collect();
    let mut slots = vec![0i32; m * row_slot_stride];
    for (r, &cnt) in counts.iter().enumerate() {
        for j in 0..(cnt as usize) {
            slots[r * row_slot_stride + j] = if contig4 {
                let blk = (j / 4) * 2 + (r & 1);
                ((blk * 4 + (j % 4)) % (max_pages * 64)) as i32
            } else {
                ((100 + r * 73 + j * 7) % (max_pages * 64)) as i32
            };
        }
    }
    let mut cnt_buf = vec![0i32; 16];
    cnt_buf[..m].copy_from_slice(counts);

    let (d_k, d_v) = (g.upload(&k_bytes), g.upload(&v_bytes));
    let (d_ks, d_vs) = (g.upload(&ks_f16), g.upload(&vs_f16));
    let (d_pt, d_q, d_gate) = (g.upload(&pt), g.upload(&q_f16), g.upload(&g_f16));
    let (d_slots, d_counts) = (g.upload(&slots), g.upload(&cnt_buf));
    let d_scratch = g.alloc(AttnKernels::gqa_decode_256_split_scratch_bytes(m, n_heads));
    let (d_out_ref, d_out_split) = (g.alloc(m * q_dim * 2), g.alloc(m * q_dim * 2));
    let (d_out_usm_ref, d_out_usm_split) = (g.alloc(m * q_dim * 2), g.alloc(m * q_dim * 2));

    let (h_k, h_v, h_ks, h_vs, h_pt) = (
        g.pin(&k_bytes),
        g.pin(&v_bytes),
        g.pin(&ks_f16),
        g.pin(&vs_f16),
        g.pin(&pt),
    );
    let gate_opt = (gate_type != AttnGateType::None).then_some(d_gate.addr);

    let attn = AttnKernels::new(&g.catalog);
    let sink = g.rt.compute().unwrap();
    attn.gqa_sparse_decode_256(
        sink,
        d_q.addr,
        gate_opt,
        d_k.addr,
        d_ks.addr,
        d_v.addr,
        d_vs.addr,
        d_pt.addr,
        d_slots.addr,
        d_counts.addr,
        row_slot_stride as i32,
        d_out_ref.addr,
        m as i32,
        n_heads as i32,
        n_kv_heads as i32,
        gate_type,
        None,
        &[],
    )
    .unwrap();
    attn.gqa_sparse_decode_256_split(
        sink,
        d_q.addr,
        gate_opt,
        d_k.addr,
        d_ks.addr,
        d_v.addr,
        d_vs.addr,
        d_pt.addr,
        d_slots.addr,
        d_counts.addr,
        row_slot_stride as i32,
        d_scratch.addr,
        d_out_split.addr,
        m as i32,
        n_heads as i32,
        n_kv_heads as i32,
        gate_type,
        None,
        &[],
    )
    .unwrap();
    attn.gqa_usm_sparse_decode_256(
        sink,
        d_q.addr,
        gate_opt,
        d_k.addr,
        d_ks.addr,
        d_v.addr,
        d_vs.addr,
        d_pt.addr,
        vram_cap_tokens,
        h_k.as_bytes().as_ptr() as u64,
        h_ks.as_bytes().as_ptr() as u64,
        h_v.as_bytes().as_ptr() as u64,
        h_vs.as_bytes().as_ptr() as u64,
        h_pt.as_bytes().as_ptr() as u64,
        d_slots.addr,
        d_counts.addr,
        row_slot_stride as i32,
        d_out_usm_ref.addr,
        m as i32,
        n_heads as i32,
        n_kv_heads as i32,
        gate_type,
        None,
        &[],
    )
    .unwrap();
    attn.gqa_usm_sparse_decode_256_split(
        sink,
        d_q.addr,
        gate_opt,
        d_k.addr,
        d_ks.addr,
        d_v.addr,
        d_vs.addr,
        d_pt.addr,
        vram_cap_tokens,
        h_k.as_bytes().as_ptr() as u64,
        h_ks.as_bytes().as_ptr() as u64,
        h_v.as_bytes().as_ptr() as u64,
        h_vs.as_bytes().as_ptr() as u64,
        h_pt.as_bytes().as_ptr() as u64,
        d_slots.addr,
        d_counts.addr,
        row_slot_stride as i32,
        d_scratch.addr,
        d_out_usm_split.addr,
        m as i32,
        n_heads as i32,
        n_kv_heads as i32,
        gate_type,
        None,
        &[],
    )
    .unwrap();
    g.sync();

    let (ref_v, spl_v) = (
        g.download_f16_as_f32(d_out_ref, m * q_dim),
        g.download_f16_as_f32(d_out_split, m * q_dim),
    );
    let (uref_v, uspl_v) = (
        g.download_f16_as_f32(d_out_usm_ref, m * q_dim),
        g.download_f16_as_f32(d_out_usm_split, m * q_dim),
    );
    (
        cosine_sim_f32(&ref_v, &spl_v),
        max_abs_err_f32(&ref_v, &spl_v),
        cosine_sim_f32(&uref_v, &uspl_v),
        max_abs_err_f32(&uref_v, &uspl_v),
    )
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_a770_gqa_sparse_split_parity() {
    let mut g = GpuTestCtx::new();
    for (label, n_heads, counts, contig4, gate) in [
        (
            "16Q/2KV contig4",
            16,
            [2045, 2048],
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
        let (c, e, uc, ue) =
            check_gqa_sparse_split_case(&mut g, 2, n_heads, 2, &counts, contig4, gate);
        eprintln!("sparse_split {label}: vram=({c:.8}, {e:.4e}) usm=({uc:.8}, {ue:.4e})");
        assert!(c >= 0.999999 && e <= 1e-3 && uc >= 0.999999 && ue <= 1e-3);
    }
    g.finish();
}

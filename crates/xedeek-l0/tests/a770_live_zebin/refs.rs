//! Shared CPU reference models, expert banks, grouped MoE metadata, and DHC4 fixtures.

use half::f16;
use xedeek_core::quant::nvfp4::{dequantize_unpack_nvfp4_g16, interleave_nvfp4_gate_up};
use xedeek_core::quant::w4a16::ref_gemm_w4a16_g128;
use xedeek_l0::{DhcFused2kArgs, DhcWeightFormat, HotKernel, Kernel, KernelCatalog, MiscKernels};

use crate::harness::{
    assert_parity, cpu_softcap, f16_bits, f16_vec, f32_vec, make_nvfp4_matrix, max_abs_err_f32,
    quantize_pack_q8_g128, quantize_pack_w4a16_g128, ref_w3a16_gemv_f16, ref_w4a16_linear, sigmoid,
    silu, DevHandle, GpuTestCtx,
};

pub(crate) type GroupEntry = (i32, i32, f32);
pub(crate) type ExpertGroup<'a> = (i32, &'a [GroupEntry]);

pub(crate) fn build_w4_expert_bank(
    num_slots: usize,
    n: usize,
    k: usize,
    seed_base: usize,
    seed_step: usize,
    scale: f32,
) -> (Vec<u32>, Vec<u16>) {
    let (mut all_qw, mut all_sc) = (Vec::new(), Vec::new());
    for s in 0..num_slots {
        let (qw, sc) =
            quantize_pack_w4a16_g128(&f32_vec(n * k, seed_base + s * seed_step, scale, 0.0), n, k);
        all_qw.extend_from_slice(&qw);
        all_sc.extend_from_slice(&sc);
    }
    (all_qw, all_sc)
}

pub(crate) struct GroupedMoeMeta {
    pub(crate) slots: Vec<i32>,
    pub(crate) cnt: Vec<i32>,
    pub(crate) tok_ids: Vec<i32>,
    pub(crate) pair_ids: Vec<i32>,
    pub(crate) tok_wts: Vec<f32>,
    pub(crate) tok_hot_cnt: Vec<i32>,
    pub(crate) tok_hot_pair_ids: Vec<i32>,
}

#[derive(Clone, Copy)]
pub(crate) struct UploadedGroupBufs {
    pub(crate) slots: u64,
    pub(crate) tok_cnt: u64,
    pub(crate) tok_ids: u64,
    pub(crate) pair_ids: u64,
    pub(crate) tok_wts: u64,
}

impl GroupedMoeMeta {
    pub(crate) fn from_groups(groups: &[ExpertGroup<'_>], stride: usize) -> Self {
        let mut meta = Self {
            slots: Vec::with_capacity(groups.len()),
            cnt: Vec::with_capacity(groups.len()),
            tok_ids: Vec::with_capacity(groups.len() * stride),
            pair_ids: Vec::with_capacity(groups.len() * stride),
            tok_wts: Vec::with_capacity(groups.len() * stride),
            tok_hot_cnt: Vec::new(),
            tok_hot_pair_ids: Vec::new(),
        };
        for &(slot, entries) in groups {
            meta.slots.push(slot);
            meta.cnt.push(entries.len() as i32);
            for p in 0..stride {
                let (t, pid, w) = entries.get(p).copied().unwrap_or((0, 0, 0.0));
                meta.tok_ids.push(t);
                meta.pair_ids.push(pid);
                meta.tok_wts.push(w);
            }
        }
        meta
    }

    pub(crate) fn from_routes(
        num_experts: usize,
        m: usize,
        top_k: usize,
        stride: usize,
        routes: impl IntoIterator<Item = (usize, usize, usize, f32)>,
    ) -> Self {
        let mut lists: Vec<Vec<GroupEntry>> = vec![Vec::new(); num_experts];
        let (mut tok_hot_cnt, mut tok_hot_pair_ids) = (vec![0i32; m], vec![0i32; m * top_k]);
        for (pair_id, (tok, k_i, expert, wt)) in routes.into_iter().enumerate() {
            lists[expert].push((tok as i32, pair_id as i32, wt));
            tok_hot_pair_ids[tok * top_k + k_i] = pair_id as i32;
            tok_hot_cnt[tok] += 1;
        }
        let non_empty: Vec<ExpertGroup<'_>> = lists
            .iter()
            .enumerate()
            .filter(|(_, l)| !l.is_empty())
            .map(|(e, l)| (e as i32, l.as_slice()))
            .collect();
        let mut meta = Self::from_groups(&non_empty, stride);
        meta.tok_hot_cnt = tok_hot_cnt;
        meta.tok_hot_pair_ids = tok_hot_pair_ids;
        meta
    }

    pub(crate) fn upload_bufs(&self, g: &mut GpuTestCtx) -> UploadedGroupBufs {
        UploadedGroupBufs {
            slots: g.upload(&self.slots).addr,
            tok_cnt: g.upload(&self.cnt).addr,
            tok_ids: g.upload(&self.tok_ids).addr,
            pair_ids: g.upload(&self.pair_ids).addr,
            tok_wts: g.upload(&self.tok_wts).addr,
        }
    }
}

pub(crate) fn ref_moe_w3gu_w4dn_m1(
    x: &[f16],
    slots: &[i32],
    wts: &[f32],
    gu: &[(Vec<u32>, Vec<u16>)],
    dn: &[(Vec<u32>, Vec<u16>)],
    res: &[f16],
    hidden: usize,
    inter: usize,
) -> Vec<f32> {
    let mut acc = vec![0.0f32; hidden];
    for (&slot, &rw) in slots.iter().zip(wts).filter(|(&s, _)| s >= 0) {
        let s = slot as usize;
        let gu_y = ref_w3a16_gemv_f16(x, &gu[s].0, &gu[s].1, 2 * inter, hidden);
        let mut mid = vec![f16::ZERO; inter];
        for t in 0..(inter / 16) {
            for i in 0..16 {
                mid[t * 16 + i] =
                    f16::from_f32(silu(gu_y[2 * t * 16 + i]) * gu_y[(2 * t + 1) * 16 + i]);
            }
        }
        let dn_y =
            ref_gemm_w4a16_g128(&f16_bits(&mid), &dn[s].0, &dn[s].1, 1, hidden, inter).unwrap();
        for (dst, &v) in acc.iter_mut().zip(&dn_y) {
            *dst += v * rw;
        }
    }
    acc.iter()
        .zip(res)
        .map(|(&v, &r)| f16::from_f32(v + r.to_f32()).to_f32())
        .collect()
}

pub(crate) fn ref_hc4_post_inject(
    xhc_init: &[f16],
    moe_ref: &[f32],
    mlp_post: &[f32],
    sh_y: &[Vec<f32>],
    sh_post: &[f32],
    m: usize,
    hidden: usize,
) -> Vec<f32> {
    let mut exp = vec![0.0f32; m * 4 * hidden];
    for tok in 0..m {
        for st in 0..4 {
            let (mp, sp) = (mlp_post[tok * 4 + st], sh_post[tok * 4 + st]);
            for h in 0..hidden {
                let idx = (tok * 4 + st) * hidden + h;
                exp[idx] =
                    xhc_init[idx].to_f32() + mp * moe_ref[tok * hidden + h] + sp * sh_y[tok][h];
            }
        }
    }
    exp
}

pub(crate) fn softmax_attn_f16(
    scores: &[f32],
    sink: Option<f32>,
    d_v: usize,
    mut accum_v: impl FnMut(usize, f32, &mut [f32]),
) -> Vec<f32> {
    let max_s = scores
        .iter()
        .copied()
        .fold(sink.unwrap_or(-1e30f32), f32::max);
    let mut denom = sink.map_or(0.0f32, |s| (s - max_s).exp());
    let mut acc = vec![0.0f32; d_v];
    for (t, &s) in scores.iter().enumerate() {
        let p = (s - max_s).exp();
        denom += p;
        accum_v(t, p, &mut acc);
    }
    acc.into_iter()
        .map(|v| f16::from_f32(v / denom).to_f32())
        .collect()
}

pub(crate) fn rmsnorm_f16_to_f32(src: &[f16], norm: &[f32], eps: f32) -> Vec<f32> {
    let inv = 1.0
        / (src.iter().map(|v| v.to_f32().powi(2)).sum::<f32>() / (src.len() as f32) + eps).sqrt();
    src.iter()
        .zip(norm)
        .map(|(x, &w)| x.to_f32() * inv * w)
        .collect()
}

pub(crate) fn quant_i8_row(src: &[f32], round_f16: bool) -> (Vec<i8>, f32) {
    let max_a = src.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    let raw_sc = if max_a > 0.0 { max_a / 127.0 } else { 0.0 };
    let sc = if round_f16 {
        f16::from_f32(raw_sc).to_f32()
    } else {
        raw_sc
    };
    let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
    (
        src.iter()
            .map(|&x| (x * inv).round().clamp(-127.0, 127.0) as i8)
            .collect(),
        sc,
    )
}

pub(crate) fn find_router_s2_base(cat: &KernelCatalog) -> &Kernel {
    cat.hot_kernel(HotKernel::MoeRouter512TopkStage2 { m_idx: 0 })
        .expect("base router stage2")
}

pub(crate) struct Dhc4Fixture {
    pub(crate) format: DhcWeightFormat,
    pub(crate) hidden: usize,
    pub(crate) lowrank: usize,
    pub(crate) up_k_pad: usize,
    pub(crate) eps: f32,
    x_hc: Vec<f16>,
    hc_norm_w: Vec<f32>,
    inject_w: Vec<f16>,
    down_qw: Vec<u32>,
    down_sc: Vec<u16>,
    up_qw: Vec<u32>,
    up_sc: Vec<u16>,
    pub(crate) d_x_hc: DevHandle,
    pub(crate) d_norm_w: DevHandle,
    pub(crate) d_inj_w: DevHandle,
    pub(crate) d_dn_qw: DevHandle,
    pub(crate) d_dn_sc: DevHandle,
    pub(crate) d_up_qw: DevHandle,
    pub(crate) d_up_sc: DevHandle,
    pub(crate) d_normed: DevHandle,
    pub(crate) d_mid_pad: DevHandle,
    pub(crate) d_out_mixed: DevHandle,
    pub(crate) d_out_post: DevHandle,
}

impl Dhc4Fixture {
    pub(crate) fn new(
        g: &mut GpuTestCtx,
        format: DhcWeightFormat,
        max_m: usize,
        hidden: usize,
        lowrank: usize,
        up_k_pad: usize,
        eps: f32,
    ) -> Self {
        let x_hc = f16_vec(max_m * 4 * hidden, 5, 1.2);
        let hc_norm_w = f32_vec(4 * hidden, 13, 0.3, 0.8);
        let inject_w = f16_vec(4 * 4 * hidden, 29, 0.05);
        let (dn_f, up_f) = (
            f32_vec(lowrank * 4 * hidden, 41, 0.04, 0.0),
            f32_vec(4 * hidden * up_k_pad, 71, 0.08, 0.0),
        );
        let ((down_qw, down_sc), (up_qw, up_sc)) = match format {
            DhcWeightFormat::W4A16 => (
                quantize_pack_w4a16_g128(&dn_f, lowrank, 4 * hidden),
                quantize_pack_w4a16_g128(&up_f, 4 * hidden, up_k_pad),
            ),
            DhcWeightFormat::Q8_0 => (
                quantize_pack_q8_g128(&dn_f, lowrank, 4 * hidden),
                quantize_pack_q8_g128(&up_f, 4 * hidden, up_k_pad),
            ),
        };
        let d_x_hc = g.upload(&x_hc);
        let d_norm_w = g.upload(&hc_norm_w);
        let d_inj_w = g.upload(&inject_w);
        let d_dn_qw = g.upload(&down_qw);
        let d_dn_sc = g.upload(&down_sc);
        let d_up_qw = g.upload(&up_qw);
        let d_up_sc = g.upload(&up_sc);
        let d_normed = g.alloc(max_m * 4 * hidden * 2);
        let d_mid_pad = g.alloc(max_m * up_k_pad * 2);
        let d_out_mixed = g.alloc(max_m * hidden * 2);
        let d_out_post = g.alloc(max_m * 4 * 4);
        Self {
            format,
            hidden,
            lowrank,
            up_k_pad,
            eps,
            x_hc,
            hc_norm_w,
            inject_w,
            down_qw,
            down_sc,
            up_qw,
            up_sc,
            d_x_hc,
            d_norm_w,
            d_inj_w,
            d_dn_qw,
            d_dn_sc,
            d_up_qw,
            d_up_sc,
            d_normed,
            d_mid_pad,
            d_out_mixed,
            d_out_post,
        }
    }

    pub(crate) fn args(&self, m: usize) -> DhcFused2kArgs {
        DhcFused2kArgs {
            format: self.format,
            x_hc: self.d_x_hc.addr,
            hc_norm_w: self.d_norm_w.addr,
            inject_w_f16: Some(self.d_inj_w.addr),
            down_w: self.d_dn_qw.addr,
            down_s: self.d_dn_sc.addr,
            up_w: self.d_up_qw.addr,
            up_s: self.d_up_sc.addr,
            hc_normed_scratch: self.d_normed.addr,
            hc_mid_pad_scratch: self.d_mid_pad.addr,
            out_mixed: self.d_out_mixed.addr,
            out_post: Some(self.d_out_post.addr),
            hidden: self.hidden as i32,
            lowrank: self.lowrank as i32,
            up_k_pad: self.up_k_pad as i32,
            eps: self.eps,
            m: m as i32,
            prev_block_out: None,
            prev_h_post: None,
            x_hc_injected_out: None,
        }
    }

    pub(crate) fn ref_w4(&self, m: usize) -> (Vec<f32>, Vec<f32>) {
        let (h, lr, ukp) = (self.hidden, self.lowrank, self.up_k_pad);
        let (mut out_mixed, mut out_post) = (vec![0.0f32; m * h], vec![0.0f32; m * 4]);
        for tok in 0..m {
            let mut normed = vec![f16::ZERO; 4 * h];
            for s in 0..4 {
                let row = &self.x_hc[(tok * 4 + s) * h..(tok * 4 + s + 1) * h];
                let nr = rmsnorm_f16_to_f32(row, &self.hc_norm_w[s * h..(s + 1) * h], self.eps);
                for (dst, v) in normed[s * h..(s + 1) * h].iter_mut().zip(nr) {
                    *dst = f16::from_f32(v);
                }
            }
            for s in 0..4 {
                let dot: f32 = normed
                    .iter()
                    .zip(&self.inject_w[s * 4 * h..(s + 1) * 4 * h])
                    .map(|(a, b)| a.to_f32() * b.to_f32())
                    .sum();
                out_post[tok * 4 + s] = 2.0 * sigmoid((dot * 0.25).clamp(-60.0, 60.0));
            }
            let down = ref_w4a16_linear(&normed, &self.down_qw, &self.down_sc, 1, lr, 4 * h, None);
            let mut mid_pad = vec![f16::ZERO; ukp];
            for i in 0..lr {
                mid_pad[i] = f16::from_f32(silu(down[i] * 0.25));
            }
            let up = ref_w4a16_linear(&mid_pad, &self.up_qw, &self.up_sc, 1, 4 * h, ukp, None);
            for c in 0..h {
                let sum: f32 = (0..4)
                    .map(|s| sigmoid(up[s * h + c]) * normed[s * h + c].to_f32())
                    .sum();
                out_mixed[tok * h + c] = f16::from_f32(sum * 0.25).to_f32();
            }
        }
        (out_mixed, out_post)
    }

    pub(crate) fn verify_w4(
        &self,
        g: &mut GpuTestCtx,
        m: usize,
        label: &str,
        tol: f32,
        cos: f64,
        post_tol: f32,
    ) {
        MiscKernels::new(&g.catalog)
            .dhc4_fused_2k(g.rt.compute().unwrap(), &self.args(m), None, &[])
            .unwrap();
        g.sync();
        let (got_mixed, got_post): (Vec<f32>, Vec<f32>) = (
            g.download_f16(self.d_out_mixed, m * self.hidden),
            g.download(self.d_out_post, m * 4),
        );
        let (exp_mixed, exp_post) = self.ref_w4(m);
        assert_parity(label, &got_mixed, &exp_mixed, tol, cos);
        assert!(max_abs_err_f32(&got_post, &exp_post) <= post_tol);
    }
}

pub(crate) fn ref_gdn_conv1d_and_recurrent(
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
    const HD: usize = 128;
    let (q_dim, v_dim, channels) = (nk * HD, nv * HD, (2 * nk + nv) * HD);
    let mut qkv_conv = vec![f16::ZERO; m * channels];
    for c in 0..channels {
        let [mut s0, mut s1, mut s2] = [-3, -2, -1]
            .map(|d| conv_state[(ring_pos0 + d).rem_euclid(4) as usize * channels + c].to_f32());
        for tok in 0..m {
            let x = qkv_in[tok * channels + c].to_f32();
            conv_state[(ring_pos0 + tok as i32).rem_euclid(4) as usize * channels + c] =
                qkv_in[tok * channels + c];
            let acc = conv_w[c] * s0
                + conv_w[channels + c] * s1
                + conv_w[2 * channels + c] * s2
                + conv_w[3 * channels + c] * x
                + conv_bias[c];
            qkv_conv[tok * channels + c] = f16::from_f32(silu(acc));
            (s0, s1, s2) = (s1, s2, x);
        }
    }
    let mut out = vec![0.0f32; m * v_dim];
    for tok in 0..m {
        let row = &qkv_conv[tok * channels..];
        for vh in 0..nv {
            let kh = vh / (nv / nk);
            let (q_sl, k_sl, v_sl) = (
                &row[kh * HD..(kh + 1) * HD],
                &row[q_dim + kh * HD..q_dim + (kh + 1) * HD],
                &row[2 * q_dim + vh * HD..2 * q_dim + (vh + 1) * HD],
            );
            let q_inv =
                q_scale / (q_sl.iter().map(|v| v.to_f32().powi(2)).sum::<f32>() + eps).sqrt();
            let k_inv = 1.0 / (k_sl.iter().map(|v| v.to_f32().powi(2)).sum::<f32>() + eps).sqrt();
            let qv: Vec<f32> = q_sl.iter().map(|v| v.to_f32() * q_inv).collect();
            let kv: Vec<f32> = k_sl.iter().map(|v| v.to_f32() * k_inv).collect();
            let av = a[tok * nv + vh].to_f32() + dt_bias[vh];
            let g = (-a_log[vh].exp() * if av > 20.0 { av } else { (1.0 + av.exp()).ln() }).exp();
            let beta = sigmoid(b[tok * nv + vh].to_f32());
            let mut o_vec = [0.0f32; HD];
            for (r, o_r) in o_vec.iter_mut().enumerate() {
                let s_row = &mut rec_state[vh * HD * HD + r * HD..vh * HD * HD + (r + 1) * HD];
                let mut kv_mem = 0.0f32;
                for (sr, &kc) in s_row.iter_mut().zip(&kv) {
                    *sr *= g;
                    kv_mem += *sr * kc;
                }
                let delta = (v_sl[r].to_f32() - kv_mem) * beta;
                for ((sr, &kc), &qc) in s_row.iter_mut().zip(&kv).zip(&qv) {
                    *sr += delta * kc;
                    *o_r += *sr * qc;
                }
            }
            let inv_rms =
                1.0 / (o_vec.iter().map(|v| v * v).sum::<f32>() / (HD as f32) + eps).sqrt();
            for r in 0..HD {
                let idx = tok * v_dim + vh * HD + r;
                out[idx] = f16::from_f32(o_vec[r] * inv_rms * norm_w[r] * sigmoid(z[idx].to_f32()))
                    .to_f32();
            }
        }
    }
    (qkv_conv.into_iter().map(f16::to_f32).collect(), out)
}

pub(crate) fn ref_qwen38_qknorm_prope_and_gqa_decode(
    qkv_seq: &[f16],
    attn_gate: &[f16],
    q_norm: &[f32],
    k_norm: &[f32],
    rope_cos: &[f32],
    rope_sin: &[f32],
    seq_len: usize,
    n_heads: usize,
    n_kv: usize,
    eps: f32,
) -> Vec<f32> {
    const HD: usize = 256;
    let (q_dim, kv_dim, qkv_dim) = (n_heads * HD, n_kv * HD, (n_heads + 2 * n_kv) * HD);
    let (mut k_i8, mut v_i8) = (
        vec![vec![0i8; HD]; seq_len * n_kv],
        vec![vec![0i8; HD]; seq_len * n_kv],
    );
    let (mut k_sc, mut v_sc) = (vec![0.0f32; seq_len * n_kv], vec![0.0f32; seq_len * n_kv]);
    let mut q_last = vec![f16::ZERO; q_dim];

    let rms_prope = |src: &[f16], norm: &[f32], cos: &[f32], sin: &[f32]| -> Vec<f32> {
        let mut v = rmsnorm_f16_to_f32(src, norm, eps);
        for d in 0..32 {
            (v[d], v[d + 32]) = (
                v[d] * cos[d] - v[d + 32] * sin[d],
                v[d + 32] * cos[d] + v[d] * sin[d],
            );
        }
        v
    };
    for pos in 0..seq_len {
        let (row, cos, sin) = (
            &qkv_seq[pos * qkv_dim..(pos + 1) * qkv_dim],
            &rope_cos[pos * 32..(pos + 1) * 32],
            &rope_sin[pos * 32..(pos + 1) * 32],
        );
        if pos == seq_len - 1 {
            for h in 0..n_heads {
                for (dst, x) in q_last[h * HD..(h + 1) * HD].iter_mut().zip(rms_prope(
                    &row[h * HD..(h + 1) * HD],
                    q_norm,
                    cos,
                    sin,
                )) {
                    *dst = f16::from_f32(x);
                }
            }
        }
        for kvh in 0..n_kv {
            let slot = pos * n_kv + kvh;
            (k_i8[slot], k_sc[slot]) = quant_i8_row(
                &rms_prope(
                    &row[q_dim + kvh * HD..q_dim + (kvh + 1) * HD],
                    k_norm,
                    cos,
                    sin,
                ),
                true,
            );
            let v: Vec<f32> = row[q_dim + kv_dim + kvh * HD..q_dim + kv_dim + (kvh + 1) * HD]
                .iter()
                .map(|x| x.to_f32())
                .collect();
            (v_i8[slot], v_sc[slot]) = quant_i8_row(&v, true);
        }
    }

    let mut out = vec![0.0f32; q_dim];
    for h in 0..n_heads {
        let (kvh, qh) = (h / (n_heads / n_kv), &q_last[h * HD..(h + 1) * HD]);
        let scores: Vec<f32> = (0..seq_len)
            .map(|pos| {
                let s = pos * n_kv + kvh;
                qh.iter()
                    .zip(&k_i8[s])
                    .map(|(q, &kb)| q.to_f32() * f32::from(kb))
                    .sum::<f32>()
                    * k_sc[s]
                    * 0.0625
            })
            .collect();
        let attn_h = softmax_attn_f16(&scores, None, HD, |pos, p, acc| {
            let s = pos * n_kv + kvh;
            let vs = p * v_sc[s];
            for (d, a) in acc.iter_mut().enumerate() {
                *a += vs * f32::from(v_i8[s][d]);
            }
        });
        for d in 0..HD {
            out[h * HD + d] =
                f16::from_f32(attn_h[d] * sigmoid(attn_gate[h * HD + d].to_f32())).to_f32();
        }
    }
    out
}

pub(crate) struct Nvfp4MoeBank {
    pub(crate) gu_qw: Vec<u32>,
    pub(crate) gu_sc: Vec<u8>,
    pub(crate) gu_gs: Vec<f32>,
    pub(crate) dn_qw: Vec<u32>,
    pub(crate) dn_sc: Vec<u8>,
    pub(crate) dn_gs: Vec<f32>,
    pub(crate) cpu_g: Vec<Vec<f32>>,
    pub(crate) cpu_u: Vec<Vec<f32>>,
    pub(crate) cpu_d: Vec<Vec<f32>>,
}

impl Nvfp4MoeBank {
    pub(crate) fn build(num_experts: usize, inter: usize, hidden: usize) -> Self {
        let gu_gs: Vec<f32> = (0..num_experts)
            .flat_map(|e| [0.000_25 * (e as f32 + 1.0), 0.000_31 * (e as f32 + 1.5)])
            .collect();
        let dn_gs: Vec<f32> = (0..num_experts)
            .map(|e| 0.000_29 * (e as f32 + 1.2))
            .collect();
        let (mut gu_qw, mut gu_sc, mut dn_qw, mut dn_sc) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut cpu_g, mut cpu_u, mut cpu_d) = (Vec::new(), Vec::new(), Vec::new());
        for e in 0..num_experts {
            let ((g_qw, g_sc), (u_qw, u_sc)) = (
                make_nvfp4_matrix(inter, hidden, 100 + e * 7),
                make_nvfp4_matrix(inter, hidden, 200 + e * 11),
            );
            let (igw, igs) =
                interleave_nvfp4_gate_up(&g_qw, &g_sc, &u_qw, &u_sc, inter, hidden).unwrap();
            let (d_qw, d_sc) = make_nvfp4_matrix(hidden, inter, 300 + e * 13);
            cpu_g.push(
                dequantize_unpack_nvfp4_g16(&g_qw, &g_sc, gu_gs[e * 2], inter, hidden).unwrap(),
            );
            cpu_u.push(
                dequantize_unpack_nvfp4_g16(&u_qw, &u_sc, gu_gs[e * 2 + 1], inter, hidden).unwrap(),
            );
            cpu_d.push(dequantize_unpack_nvfp4_g16(&d_qw, &d_sc, dn_gs[e], hidden, inter).unwrap());
            gu_qw.extend_from_slice(&igw);
            gu_sc.extend_from_slice(&igs);
            dn_qw.extend_from_slice(&d_qw);
            dn_sc.extend_from_slice(&d_sc);
        }
        Self {
            gu_qw,
            gu_sc,
            gu_gs,
            dn_qw,
            dn_sc,
            dn_gs,
            cpu_g,
            cpu_u,
            cpu_d,
        }
    }

    pub(crate) fn ref_expert_mid_and_down(
        &self,
        e: usize,
        x_row: &[f16],
        inter: usize,
        hidden: usize,
        gate_cap: f32,
        up_cap: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let (g_w, u_w, d_w) = (&self.cpu_g[e], &self.cpu_u[e], &self.cpu_d[e]);
        let (mut mid_raw, mut mid_f16) = (vec![0.0f32; inter], vec![0.0f32; inter]);
        for r in 0..inter {
            let (gv, uv) = (0..hidden).fold((0.0f64, 0.0f64), |(ga, ua), c| {
                let xv = f64::from(x_row[c].to_f32());
                (
                    ga + xv * f64::from(g_w[r * hidden + c]),
                    ua + xv * f64::from(u_w[r * hidden + c]),
                )
            });
            let g_raw = gv as f32;
            let val = cpu_softcap(g_raw, gate_cap)
                * sigmoid(g_raw.clamp(-60.0, 60.0))
                * cpu_softcap(uv as f32, up_cap);
            mid_raw[r] = val;
            mid_f16[r] = f16::from_f32(val).to_f32();
        }
        let down: Vec<f32> = (0..hidden)
            .map(|r| {
                (0..inter)
                    .map(|c| f64::from(mid_f16[c]) * f64::from(d_w[r * inter + c]))
                    .sum::<f64>() as f32
            })
            .collect();
        (mid_raw, down)
    }
}

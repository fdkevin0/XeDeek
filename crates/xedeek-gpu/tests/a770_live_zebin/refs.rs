//! Shared CPU reference models, expert banks, grouped MoE metadata, DHC4 and GDN fixtures.

use half::f16;
use xedeek_core::quant::nvfp4::{dequantize_unpack_nvfp4_g16, interleave_nvfp4_gate_up};
use xedeek_gpu::{
    AttnGateType, DhcFused2kArgs, DhcWeightFormat, GdnConv1dArgs, GdnKernels,
    GdnRecurrentBatchedParams, HotKernel, Kernel, KernelCatalog, MiscKernels,
};

use crate::harness::{
    assert_parity, cpu_softcap, f16_vec, f32_vec, make_nvfp4_matrix, max_abs_err_f32, pod,
    quantize_pack_q8_g128, quantize_pack_w4a16_g128, ref_w4a16_linear, sigmoid, silu, DevHandle,
    GpuTestCtx, MoeGrp,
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
    pub(crate) stride: usize,
}

impl GroupedMoeMeta {
    pub(crate) fn from_groups(groups: &[ExpertGroup<'_>], stride: usize) -> Self {
        let (mut slots, mut cnt, mut tok_ids, mut pair_ids, mut tok_wts) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for &(slot, entries) in groups {
            slots.push(slot);
            cnt.push(entries.len() as i32);
            for p in 0..stride {
                let (t, pid, w) = entries.get(p).copied().unwrap_or((0, 0, 0.0));
                tok_ids.push(t);
                pair_ids.push(pid);
                tok_wts.push(w);
            }
        }
        Self {
            slots,
            cnt,
            tok_ids,
            pair_ids,
            tok_wts,
            tok_hot_cnt: Vec::new(),
            tok_hot_pair_ids: Vec::new(),
            stride,
        }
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
        for (pid, (tok, ki, e, wt)) in routes.into_iter().enumerate() {
            lists[e].push((tok as i32, pid as i32, wt));
            tok_hot_pair_ids[tok * top_k + ki] = pid as i32;
            tok_hot_cnt[tok] += 1;
        }
        let non_empty: Vec<ExpertGroup<'_>> = lists
            .iter()
            .enumerate()
            .filter(|(_, l)| !l.is_empty())
            .map(|(e, l)| (e as i32, l.as_slice()))
            .collect();
        let mut meta = Self::from_groups(&non_empty, stride);
        (meta.tok_hot_cnt, meta.tok_hot_pair_ids) = (tok_hot_cnt, tok_hot_pair_ids);
        meta
    }

    pub(crate) fn upload_bufs(&self, g: &mut GpuTestCtx) -> MoeGrp {
        let a = [
            g.up(&self.slots),
            g.up(&self.cnt),
            g.up(&self.tok_ids),
            g.up(&self.pair_ids),
            g.up(&self.tok_wts),
        ];
        MoeGrp(a, self.slots.len() as i32, self.stride as i32)
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared M=1 MoE SwiGLU reference across quantizers"
)]
pub(crate) fn ref_moe_m1_swiglu(
    x: &[f16],
    slots: &[i32],
    wts: &[f32],
    res: &[f16],
    hidden: usize,
    inter: usize,
    caps: (f32, f32),
    mut gemv_gu: impl FnMut(usize, &[f16]) -> Vec<f32>,
    mut gemv_dn: impl FnMut(usize, &[f16]) -> Vec<f32>,
) -> Vec<f32> {
    let mut acc = vec![0.0f32; hidden];
    for (&slot, &rw) in slots.iter().zip(wts).filter(|(&s, _)| s >= 0) {
        let gu_y = gemv_gu(slot as usize, x);
        let mut mid = vec![f16::ZERO; inter];
        for t in 0..(inter / 16) {
            for i in 0..16 {
                let (gv, uv) = (gu_y[2 * t * 16 + i], gu_y[(2 * t + 1) * 16 + i]);
                mid[t * 16 + i] = f16::from_f32(
                    cpu_softcap(gv, caps.0)
                        * sigmoid(gv.clamp(-60.0, 60.0))
                        * cpu_softcap(uv, caps.1),
                );
            }
        }
        for (dst, &v) in acc.iter_mut().zip(&gemv_dn(slot as usize, &mid)) {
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
    (0..m)
        .flat_map(|tok| {
            (0..4).flat_map(move |st| {
                let (mp, sp) = (mlp_post[tok * 4 + st], sh_post[tok * 4 + st]);
                (0..hidden).map(move |h| {
                    xhc_init[(tok * 4 + st) * hidden + h].to_f32()
                        + mp * moe_ref[tok * hidden + h]
                        + sp * sh_y[tok][h]
                })
            })
        })
        .collect()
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
    let raw = if max_a > 0.0 { max_a / 127.0 } else { 0.0 };
    let sc = if round_f16 {
        f16::from_f32(raw).to_f32()
    } else {
        raw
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

struct DhcHost {
    x_hc: Vec<f16>,
    norm_w: Vec<f32>,
    inj_w: Vec<f16>,
    dq: Vec<u32>,
    ds: Vec<u16>,
    uq: Vec<u32>,
    us: Vec<u16>,
}

pub(crate) struct Dhc4Fixture {
    pub(crate) format: DhcWeightFormat,
    pub(crate) dims: (usize, usize, usize),
    pub(crate) eps: f32,
    host: DhcHost,
    pub(crate) d_x_hc: DevHandle,
    pub(crate) d_norm_w: DevHandle,
    pub(crate) d_inj_w: DevHandle,
    pub(crate) d_w: [DevHandle; 4],   // [dn_qw, dn_sc, up_qw, up_sc]
    pub(crate) d_out: [DevHandle; 4], // [normed, mid_pad, out_mixed, out_post]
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
        let (x_hc, norm_w, inj_w) = (
            f16_vec(max_m * 4 * hidden, 5, 1.2),
            f32_vec(4 * hidden, 13, 0.3, 0.8),
            f16_vec(16 * hidden, 29, 0.05),
        );
        let q = match format {
            DhcWeightFormat::W4A16 => quantize_pack_w4a16_g128,
            DhcWeightFormat::Q8_0 => quantize_pack_q8_g128,
        };
        let ((dq, ds), (uq, us)) = (
            q(
                &f32_vec(lowrank * 4 * hidden, 41, 0.04, 0.0),
                lowrank,
                4 * hidden,
            ),
            q(
                &f32_vec(4 * hidden * up_k_pad, 71, 0.08, 0.0),
                4 * hidden,
                up_k_pad,
            ),
        );
        let (d_x_hc, d_norm_w, d_inj_w) = (g.upload(&x_hc), g.upload(&norm_w), g.upload(&inj_w));
        let d_w = [g.upload(&dq), g.upload(&ds), g.upload(&uq), g.upload(&us)];
        let d_out = [
            max_m * 4 * hidden * 2,
            max_m * up_k_pad * 2,
            max_m * hidden * 2,
            max_m * 16,
        ]
        .map(|b| g.alloc(b));
        Self {
            format,
            dims: (hidden, lowrank, up_k_pad),
            eps,
            host: DhcHost {
                x_hc,
                norm_w,
                inj_w,
                dq,
                ds,
                uq,
                us,
            },
            d_x_hc,
            d_norm_w,
            d_inj_w,
            d_w,
            d_out,
        }
    }

    pub(crate) fn args(&self, m: usize) -> DhcFused2kArgs {
        let (h, lr, ukp) = self.dims;
        pod!(exact DhcFused2kArgs;
            format = self.format, x_hc = self.d_x_hc.addr, hc_norm_w = self.d_norm_w.addr,
            inject_w_f16 = Some(self.d_inj_w.addr), down_w = self.d_w[0].addr, down_s = self.d_w[1].addr,
            up_w = self.d_w[2].addr, up_s = self.d_w[3].addr, hc_normed_scratch = self.d_out[0].addr,
            hc_mid_pad_scratch = self.d_out[1].addr, out_mixed = self.d_out[2].addr, out_post = Some(self.d_out[3].addr),
            hidden = h as i32, lowrank = lr as i32, up_k_pad = ukp as i32, eps = self.eps, m = m as i32,
            prev_block_out = None, prev_h_post = None, x_hc_injected_out = None)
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
        let (h, lr, ukp) = self.dims;
        let DhcHost {
            x_hc,
            norm_w,
            inj_w,
            dq,
            ds,
            uq,
            us,
        } = &self.host;
        let (mut exp_mixed, mut exp_post) = (vec![0.0f32; m * h], vec![0.0f32; m * 4]);
        for tok in 0..m {
            let normed: Vec<f16> = (0..4)
                .flat_map(|s| {
                    rmsnorm_f16_to_f32(
                        &x_hc[(tok * 4 + s) * h..(tok * 4 + s + 1) * h],
                        &norm_w[s * h..(s + 1) * h],
                        self.eps,
                    )
                })
                .map(f16::from_f32)
                .collect();
            for s in 0..4 {
                let dot: f32 = normed
                    .iter()
                    .zip(&inj_w[s * 4 * h..(s + 1) * 4 * h])
                    .map(|(a, b)| a.to_f32() * b.to_f32())
                    .sum();
                exp_post[tok * 4 + s] = 2.0 * sigmoid((dot * 0.25).clamp(-60.0, 60.0));
            }
            let down = ref_w4a16_linear(&normed, dq, ds, 1, lr, 4 * h, None);
            let mut mid_pad = vec![f16::ZERO; ukp];
            for i in 0..lr {
                mid_pad[i] = f16::from_f32(silu(down[i] * 0.25));
            }
            let up = ref_w4a16_linear(&mid_pad, uq, us, 1, 4 * h, ukp, None);
            for c in 0..h {
                exp_mixed[tok * h + c] = f16::from_f32(
                    (0..4)
                        .map(|s| sigmoid(up[s * h + c]) * normed[s * h + c].to_f32())
                        .sum::<f32>()
                        * 0.25,
                )
                .to_f32();
            }
        }
        assert_parity(
            label,
            &g.download_f16(self.d_out[2], m * h),
            &exp_mixed,
            tol,
            cos,
        );
        assert!(max_abs_err_f32(&g.download::<f32>(self.d_out[3], m * 4), &exp_post) <= post_tol);
    }
}

pub(crate) struct GdnFixture {
    pub(crate) nk: usize,
    pub(crate) nv: usize,
    pub(crate) v_dim: usize,
    pub(crate) channels: usize,
    pub(crate) state_elems: usize,
    pub(crate) conv_state: Vec<f16>,
    pub(crate) rec_state: Vec<f32>,
    host_w: [Vec<f32>; 5],
    pub(crate) io: [DevHandle; 6], // [qkv_in, qkv_conv, z, out, a, b]
    pub(crate) st: [DevHandle; 7], // [conv_w, conv_b, conv_st, a_log, dt_bias, norm_w, rec_st]
}

impl GdnFixture {
    pub(crate) const EPS: f32 = 1e-6;
    pub(crate) const Q_SCALE: f32 = 0.088_388_35;

    pub(crate) fn new(g: &mut GpuTestCtx, nk: usize, nv: usize, max_m: usize) -> Self {
        let (v_dim, channels, state_elems) = (nv * 128, (2 * nk + nv) * 128, nv * 128 * 128);
        let (cw, cb, al, dt, nw) = (
            f32_vec(4 * channels, 3, 0.4, 0.0),
            f32_vec(channels, 17, 0.2, 0.0),
            f32_vec(nv, 0, 0.3, -0.5),
            f32_vec(nv, 7, 0.5, 0.0),
            f32_vec(128, 19, 0.2, 0.9),
        );
        let (conv_state, rec_state) = (
            f16_vec(4 * channels, 31, 0.5),
            f32_vec(state_elems, 43, 0.05, 0.0),
        );
        let io = [
            max_m * channels * 2,
            max_m * channels * 2,
            max_m * v_dim * 2,
            max_m * v_dim * 2,
            max_m * nv * 2,
            max_m * nv * 2,
        ]
        .map(|b| g.alloc(b));
        let st = [
            g.upload(&cw),
            g.upload(&cb),
            g.upload(&conv_state),
            g.upload(&al),
            g.upload(&dt),
            g.upload(&nw),
            g.upload(&rec_state),
        ];
        Self {
            nk,
            nv,
            v_dim,
            channels,
            state_elems,
            conv_state,
            rec_state,
            host_w: [cw, cb, al, dt, nw],
            io,
            st,
        }
    }

    pub(crate) fn conv_args(&self, m: usize, ring_pos: i32, with_bias: bool) -> GdnConv1dArgs {
        pod!(exact GdnConv1dArgs;
            qkv_in = self.io[0].addr, conv_w = self.st[0].addr, conv_bias = with_bias.then_some(self.st[1].addr),
            conv_state = self.st[2].addr, qkv_out = self.io[1].addr, m = m as i32, channels = self.channels as i32,
            ring_pos_imm = ring_pos, ring_pos_dev = None)
    }

    pub(crate) fn rec_params(
        &self,
        row: usize,
        m: i32,
        rec_dst: u64,
        gated: bool,
    ) -> GdnRecurrentBatchedParams {
        pod!(GdnRecurrentBatchedParams;
            qkv_conv = self.io[1].addr + (row * self.channels * 2) as u64,
            z = if gated { self.io[2].addr + (row * self.v_dim * 2) as u64 } else { 0 },
            a = self.io[4].addr + (row * self.nv * 2) as u64, b = self.io[5].addr + (row * self.nv * 2) as u64,
            a_log = self.st[3].addr, dt_bias = self.st[4].addr, norm_w = self.st[5].addr,
            rec_src = self.st[6].addr, rec_dst = rec_dst, out = self.io[3].addr + (row * self.v_dim * 2) as u64,
            m = m, num_v_heads = self.nv as i32, eps = Self::EPS, q_scale = Self::Q_SCALE)
    }

    pub(crate) fn run_step(
        &self,
        g: &mut GpuTestCtx,
        row: usize,
        m: i32,
        dst: u64,
        gate: AttnGateType,
    ) {
        let p = self.rec_params(row, m, dst, gate != AttnGateType::None);
        GdnKernels::new(&g.catalog)
            .gdn_recurrent_step(g.rt.compute().unwrap(), &p, self.nk as i32, gate, None, &[])
            .unwrap();
    }

    pub(crate) fn ref_step(
        &mut self,
        qkv_in: &[f16],
        z: &[f16],
        a: &[f16],
        b: &[f16],
        m: usize,
        ring_pos0: i32,
    ) -> (Vec<f32>, Vec<f32>) {
        const HD: usize = 128;
        let (q_dim, v_dim, channels) = (self.nk * HD, self.v_dim, self.channels);
        let [cw, cb, al, dt, nw] = &self.host_w;
        let mut qkv_conv = vec![f16::ZERO; m * channels];
        for c in 0..channels {
            let [mut s0, mut s1, mut s2] = [-3, -2, -1].map(|d| {
                self.conv_state[(ring_pos0 + d).rem_euclid(4) as usize * channels + c].to_f32()
            });
            for tok in 0..m {
                let x = qkv_in[tok * channels + c].to_f32();
                self.conv_state[(ring_pos0 + tok as i32).rem_euclid(4) as usize * channels + c] =
                    qkv_in[tok * channels + c];
                qkv_conv[tok * channels + c] = f16::from_f32(silu(
                    cw[c] * s0
                        + cw[channels + c] * s1
                        + cw[2 * channels + c] * s2
                        + cw[3 * channels + c] * x
                        + cb[c],
                ));
                (s0, s1, s2) = (s1, s2, x);
            }
        }
        let mut out = vec![0.0f32; m * v_dim];
        for tok in 0..m {
            let row = &qkv_conv[tok * channels..];
            for vh in 0..self.nv {
                let kh = vh / (self.nv / self.nk);
                let l2 = |sl: &[f16], sc: f32| -> Vec<f32> {
                    let inv = sc
                        / (sl.iter().map(|v| v.to_f32().powi(2)).sum::<f32>() + Self::EPS).sqrt();
                    sl.iter().map(|v| v.to_f32() * inv).collect()
                };
                let (qv, kv, v_sl) = (
                    l2(&row[kh * HD..(kh + 1) * HD], Self::Q_SCALE),
                    l2(&row[q_dim + kh * HD..q_dim + (kh + 1) * HD], 1.0),
                    &row[2 * q_dim + vh * HD..2 * q_dim + (vh + 1) * HD],
                );
                let av = a[tok * self.nv + vh].to_f32() + dt[vh];
                let g = (-al[vh].exp() * if av > 20.0 { av } else { av.exp().ln_1p() }).exp();
                let beta = sigmoid(b[tok * self.nv + vh].to_f32());
                let mut o_vec = [0.0f32; HD];
                for (r, o_r) in o_vec.iter_mut().enumerate() {
                    let s_row =
                        &mut self.rec_state[vh * HD * HD + r * HD..vh * HD * HD + (r + 1) * HD];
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
                let inv_rms = 1.0
                    / (o_vec.iter().map(|v| v * v).sum::<f32>() / (HD as f32) + Self::EPS).sqrt();
                for r in 0..HD {
                    let idx = tok * v_dim + vh * HD + r;
                    out[idx] = f16::from_f32(o_vec[r] * inv_rms * nw[r] * sigmoid(z[idx].to_f32()))
                        .to_f32();
                }
            }
        }
        (qkv_conv.into_iter().map(f16::to_f32).collect(), out)
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "CPU reference for Qwen3.8 QK-norm + pRoPE + GQA256"
)]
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
    let (mut k_sc, mut v_sc, mut q_last) = (
        vec![0.0f32; seq_len * n_kv],
        vec![0.0f32; seq_len * n_kv],
        vec![f16::ZERO; q_dim],
    );
    let rms_prope = |src: &[f16], norm: &[f32], cos: &[f32], sin: &[f32]| {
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
            let s = pos * n_kv + kvh;
            (k_i8[s], k_sc[s]) = quant_i8_row(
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
            (v_i8[s], v_sc[s]) = quant_i8_row(&v, true);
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
            for (d, a) in acc.iter_mut().enumerate() {
                *a += p * v_sc[s] * f32::from(v_i8[s][d]);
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
            let ((gq, gs), (uq, us), (dq, ds)) = (
                make_nvfp4_matrix(inter, hidden, 100 + e * 7),
                make_nvfp4_matrix(inter, hidden, 200 + e * 11),
                make_nvfp4_matrix(hidden, inter, 300 + e * 13),
            );
            let (igw, igs) = interleave_nvfp4_gate_up(&gq, &gs, &uq, &us, inter, hidden).unwrap();
            cpu_g.push(dequantize_unpack_nvfp4_g16(&gq, &gs, gu_gs[e * 2], inter, hidden).unwrap());
            cpu_u.push(
                dequantize_unpack_nvfp4_g16(&uq, &us, gu_gs[e * 2 + 1], inter, hidden).unwrap(),
            );
            cpu_d.push(dequantize_unpack_nvfp4_g16(&dq, &ds, dn_gs[e], hidden, inter).unwrap());
            gu_qw.extend_from_slice(&igw);
            gu_sc.extend_from_slice(&igs);
            dn_qw.extend_from_slice(&dq);
            dn_sc.extend_from_slice(&ds);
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
        caps: (f32, f32),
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
            let val = cpu_softcap(gv as f32, caps.0)
                * sigmoid((gv as f32).clamp(-60.0, 60.0))
                * cpu_softcap(uv as f32, caps.1);
            (mid_raw[r], mid_f16[r]) = (val, f16::from_f32(val).to_f32());
        }
        let down = (0..hidden)
            .map(|r| {
                (0..inter)
                    .map(|c| f64::from(mid_f16[c]) * f64::from(d_w[r * inter + c]))
                    .sum::<f64>() as f32
            })
            .collect();
        (mid_raw, down)
    }
}

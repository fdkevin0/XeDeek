//! Mistral 5 (`NemoChonk`) ESIMD kernel launchers (`esimd_nemochonk.cpp`):
//! Wide Residual (FP32 3-stream), GDP Householder=3 recurrence, DSA indexer/MQA-1,
//! clamped squared-ReLU, LayerNorm, and 512-expert sigmoid router.

use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::event::Event;
use crate::hazard::{bytes_2d_i32, bytes_i32};
use crate::hot_kernels::HotKernel;
use crate::ops_common::ceil_div;
use crate::pack::pod_abi::{DsaMqa256FwdParams, NemoChonkGdpStepParams, NemoChonkRouterParams};
use crate::{define_args, define_kernel_facade, dispatch_kernel, dispatch_pod, ensure_l0_arg};

define_args! {
    /// Typed arguments for [`NemoChonkKernels::wide_res_read_rmsnorm`].
    pub struct WideResReadRmsNormArgs {
        "FP32 3-stream residual state `[m, 3, dim]`." streams: u64,
        "Precomputed static read weights `[3]` FP32 (`sigmoid(read_logit)`)." read_w: u64,
        "RMSNorm weights `[dim]` FP32." norm_w: u64,
        "Normalized output `[m, dim]` FP16." out: u64,
        "Batch token count (`m > 0`)." m: i32,
        "Model hidden width (`> 0`, `% 64 == 0`, `<= 4096`)." dim: i32,
        "RMSNorm epsilon (`1e-5`)." eps: f32,
    }

    /// Typed arguments for [`NemoChonkKernels::wide_res_write`].
    pub struct WideResWriteArgs {
        "In-place FP32 3-stream residual state `[m, 3, dim]`." streams: u64,
        "Primary sublayer output `[m, dim]` FP16." u: u64,
        "Optional secondary output `[m, dim]` FP16 (e.g. shared expert output summed with routed)." extra: Option<u64>,
        "Precomputed retention weights `[3]` FP32 (`1 - max_forget * sigmoid(-ret_logit)`)." ret_w: u64,
        "Precomputed write weights `[3]` FP32 (`2 * sigmoid(write_logit)`)." write_w: u64,
        "Batch token count (`m > 0`)." m: i32,
        "Model hidden width (`> 0`, `% 64 == 0`)." dim: i32,
    }

    /// Typed arguments for [`NemoChonkKernels::layernorm_f16`].
    pub struct LayerNormF16Args {
        "Input activations `[m, dim]` FP16." x: u64,
        "Scale weights `[dim]` FP32." w: u64,
        "Bias weights `[dim]` FP32." b: u64,
        "Normalized output `[m, dim]` FP16." out: u64,
        "Batch token count (`m > 0`)." m: i32,
        "Hidden width (`> 0`, `% 64 == 0`, `<= 4096`)." dim: i32,
        "LayerNorm epsilon (`1e-6`)." eps: f32,
    }

    /// Typed arguments for [`NemoChonkKernels::dsa_kv_scatter`].
    pub struct DsaKvScatterArgs {
        "Fused `qkv` buffer `[m, qkv_stride]` FP16." qkv_in: u64,
        "Planar MQA-1 K cache `[max_kv, head_dim]` FP16." k_cache: u64,
        "Planar MQA-1 V cache `[max_kv, head_dim]` FP16." v_cache: u64,
        "Token count (`m > 0`)." m: i32,
        "Query slice width (`n_heads * head_dim`, `% 16 == 0`)." q_dim: i32,
        "Head dimension (`256`)." head_dim: i32,
        "Row stride of `qkv_in` (`>= q_dim + 2 * head_dim`, `% 16 == 0`)." qkv_stride: i32,
        "Starting sequence position (`>= 0`)." start_pos: i32,
    }

    /// Typed arguments for [`NemoChonkKernels::dsa_indexer_scores`].
    pub struct DsaIndexerScoresArgs {
        "Indexer queries `[q_len, 4, 128]` FP16." iq: u64,
        "Cached indexer keys `[kv_len, 128]` FP16." ik_cache: u64,
        "Indexer head weights `[q_len, iw_stride]` FP16 (first 4 elements active)." iw: u64,
        "Output causal scores `[q_len, score_stride]` FP32." scores_out: u64,
        "Query token count (`> 0`)." q_len: i32,
        "Total cached KV length (`>= start_pos + q_len`)." kv_len: i32,
        "Starting position of query tokens (`>= 0`)." start_pos: i32,
        "Row stride of `scores_out` (`>= kv_len`)." score_stride: i32,
        "Row stride of `iw` (`>= 4`, `% 4 == 0`)." iw_stride: i32,
        "Weight scale `1 / sqrt(idx_heads * idx_dim)` (`1 / sqrt(512)`)." inv_sqrt_hd: f32,
    }
}

define_kernel_facade!(
    /// Zero-cost borrowed facade for Mistral 5 (`NemoChonk`) ESIMD kernels (`esimd_nemochonk.cpp`).
    NemoChonkKernels
);

impl NemoChonkKernels<'_> {
    /// In-place clamped squared-ReLU: `relu(clamp_scale * tanh(x / clamp_scale))^2`.
    pub fn clamped_relu2_inplace<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x: u64,
        n: i32,
        clamp_scale: f32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            n > 0 && (n % 64) == 0,
            "clamped_relu2_inplace invalid n={n}"
        );
        let n_chunks = n / 64;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::NemoChonkClampedRelu2Inplace,
            1d(16, ceil_div(n_chunks, 16) as u32),
            [i32: n_chunks, rw_ptr: (x, bytes_i32(n, 2)), f32: clamp_scale],
            signal, wait
        )
    }

    /// Broadcast FP16 token embeddings `[m, dim]` into FP32 wide residual streams `[m, num_streams, dim]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "compact 5-param broadcast primitive with event sync"
    )]
    pub fn wide_res_init<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        emb: u64,
        streams: u64,
        m: i32,
        dim: i32,
        num_streams: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && dim > 0 && (dim % 64) == 0 && num_streams > 0,
            "wide_res_init invalid dims: m={m}, dim={dim}, num_streams={num_streams}"
        );
        let dim_chunks = dim / 64;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::NemoChonkWideResInit,
            2d((16, 1), (ceil_div(dim_chunks, 16) as u32, m as u32)),
            [i32: dim_chunks, i32: dim, i32: num_streams,
             r_ptr: (emb, bytes_2d_i32(m, dim, 2)),
             w_ptr: (streams, bytes_2d_i32(m, num_streams * dim, 4))],
            signal, wait
        )
    }

    /// Fused FP32 3-stream Wide Residual read + FP32 RMSNorm -> FP16 `[m, dim]`.
    pub fn wide_res_read_rmsnorm<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &WideResReadRmsNormArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            p.m > 0 && p.dim > 0 && (p.dim % 64) == 0 && p.dim <= 4096,
            "wide_res_read_rmsnorm invalid dims: m={}, dim={}",
            p.m,
            p.dim
        );
        let chunks = p.dim / 64;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::NemoChonkWideResReadRmsnorm,
            1d(64, p.m as u32),
            [
                r_ptr: (p.streams, bytes_2d_i32(p.m, 3 * p.dim, 4)), r_ptr: (p.read_w, 12),
                r_ptr: (p.norm_w, bytes_i32(p.dim, 4)), w_ptr: (p.out, bytes_2d_i32(p.m, p.dim, 2)),
                i32: p.dim, i32: chunks, f32: 1.0f32 / (p.dim as f32), f32: p.eps,
            ],
            signal, wait
        )
    }

    /// In-place FP32 3-stream Wide Residual write (`streams[s] = ret[s] * streams[s] + write[s] * (u + extra?)`).
    pub fn wide_res_write<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &WideResWriteArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            p.m > 0 && p.dim > 0 && (p.dim % 64) == 0,
            "wide_res_write invalid dims: m={}, dim={}",
            p.m,
            p.dim
        );
        let dim_chunks = p.dim / 64;
        let ub = bytes_2d_i32(p.m, p.dim, 2);
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::NemoChonkWideResWrite,
            2d((16, 1), (ceil_div(dim_chunks, 16) as u32, p.m as u32)),
            [
                i32: dim_chunks, i32: p.dim, rw_ptr: (p.streams, bytes_2d_i32(p.m, 3 * p.dim, 4)),
                r_ptr: (p.u, ub), r_opt: (p.extra, ub), r_ptr: (p.ret_w, 12), r_ptr: (p.write_w, 12),
            ],
            signal, wait
        )
    }

    /// NemoChonk 512-expert sigmoid + bias router with top-K selection and `routed_scale` renorm.
    pub fn router_topk<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &NemoChonkRouterParams,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            p.m > 0
                && (1..=512).contains(&p.num_experts)
                && (1..=16).contains(&p.top_k)
                && p.top_k <= p.num_experts
                && p.hidden > 0
                && (p.hidden % 32) == 0,
            "nemochonk_router_topk invalid dims: m={}, num_experts={}, top_k={}, hidden={}",
            p.m,
            p.num_experts,
            p.top_k,
            p.hidden
        );
        let params = NemoChonkRouterParams {
            num_c32: p.hidden / 32,
            bias_in_score_space: u32::from(p.bias_in_score_space != 0),
            pad: 0,
            ..*p
        };
        dispatch_pod!(self.0, sink, hot: HotKernel::NemoChonkRouterTopk, 1d(32, p.m as u32), &params, signal, wait)
    }

    /// NemoChonk GDP Householder=3 recurrence (`d_k=128, d_v=64, R=3`) + gated per-head RMSNorm.
    pub fn gdp_step<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &NemoChonkGdpStepParams,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            p.m > 0 && p.n_heads > 0,
            "nemochonk_gdp_step invalid dims: m={}, n_heads={}",
            p.m,
            p.n_heads
        );
        let params = NemoChonkGdpStepParams {
            qkv_stride: p.n_heads * 704,
            dbg_stride: p.n_heads * 68,
            ..*p
        };
        dispatch_pod!(self.0, sink, hot: HotKernel::NemoChonkGdpStep, 1d(32, p.n_heads as u32), &params, signal, wait)
    }

    /// Exact FP32-accum LayerNorm with weight + bias (`dim % 64 == 0`, `dim <= 4096`).
    pub fn layernorm_f16<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &LayerNormF16Args,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            p.m > 0 && p.dim > 0 && (p.dim % 64) == 0 && p.dim <= 4096,
            "layernorm_f16 invalid dims: m={}, dim={}",
            p.m,
            p.dim
        );
        let (chunks, ab, wb) = (p.dim / 64, bytes_2d_i32(p.m, p.dim, 2), bytes_i32(p.dim, 4));
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::NemoChonkLayerNormF16,
            1d(64, p.m as u32),
            [
                r_ptr: (p.x, ab), r_ptr: (p.w, wb), r_ptr: (p.b, wb), w_ptr: (p.out, ab),
                i32: p.dim, i32: chunks, f32: 1.0f32 / (p.dim as f32), f32: p.eps,
            ],
            signal, wait
        )
    }

    /// Scatter MQA-1 K and V slices (`head_dim = 256`) from fused `qkv_in` into planar FP16 caches.
    pub fn dsa_kv_scatter<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &DsaKvScatterArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            p.m > 0
                && p.head_dim == 256
                && p.q_dim > 0
                && (p.q_dim % 16) == 0
                && p.qkv_stride >= p.q_dim + 2 * p.head_dim
                && (p.qkv_stride % 16) == 0
                && p.start_pos >= 0,
            "dsa_kv_scatter invalid dims: m={}, q_dim={}, head_dim={}, stride={}, start_pos={}",
            p.m,
            p.q_dim,
            p.head_dim,
            p.qkv_stride,
            p.start_pos
        );
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::NemoChonkDsaKvScatter,
            1d(16, p.m as u32),
            [
                r_ptr: (p.qkv_in, bytes_2d_i32(p.m, p.qkv_stride, 2)), w_ptr: p.k_cache, w_ptr: p.v_cache,
                i32: p.q_dim, i32: p.head_dim, i32: p.qkv_stride, i32: p.start_pos,
            ],
            signal, wait
        )
    }

    /// Compute exact causal DSA Lightning Indexer scores (`n_heads=4, head_dim=128`).
    ///
    /// Supports tiled KV windows `[tile_start .. tile_start + kv_len)` by offsetting `ik_cache`
    /// by `tile_start * 128` FP16 elements and passing `start_pos = global_start_pos - tile_start`
    /// (which may be negative on trailing prefill tiles or `>= kv_len` on earlier full tiles).
    pub fn dsa_indexer_scores<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &DsaIndexerScoresArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            p.q_len > 0
                && p.kv_len > 0
                && p.score_stride >= p.kv_len
                && p.iw_stride >= 4
                && (p.iw_stride % 4) == 0,
            "dsa_indexer_scores invalid dims: q_len={}, kv_len={}, start_pos={}, score_stride={}, iw_stride={}",
            p.q_len,
            p.kv_len,
            p.start_pos,
            p.score_stride,
            p.iw_stride
        );
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::NemoChonkDsaIndexerScores,
            2d((16, 1), (ceil_div(p.kv_len, 16) as u32, p.q_len as u32)),
            [
                r_ptr: (p.iq, bytes_2d_i32(p.q_len, 512, 2)), r_ptr: p.ik_cache,
                r_ptr: (p.iw, bytes_2d_i32(p.q_len, p.iw_stride, 2)),
                w_ptr: (p.scores_out, bytes_2d_i32(p.q_len, p.score_stride, 4)),
                i32: p.kv_len, i32: p.start_pos, i32: p.score_stride,
                i32: p.iw_stride, f32: p.inv_sqrt_hd,
            ],
            signal, wait
        )
    }

    /// Select top-K causal indices per query token using 4-pass 8-bit FP32 radix select.
    #[expect(
        clippy::too_many_arguments,
        reason = "compact 6-param radix top-k primitive with event sync"
    )]
    pub fn dsa_radix_topk<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        scores: u64,
        out_ids: u64,
        q_len: i32,
        start_pos: i32,
        score_stride: i32,
        topk: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            q_len > 0 && start_pos >= 0 && topk > 0 && score_stride >= start_pos + q_len,
            "dsa_radix_topk invalid dims: q_len={q_len}, start_pos={start_pos}, stride={score_stride}, topk={topk}"
        );
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::NemoChonkDsaRadixTopk,
            1d(32, q_len as u32),
            [r_ptr: (scores, bytes_2d_i32(q_len, score_stride, 4)),
             w_ptr: (out_ids, bytes_2d_i32(q_len, topk, 4)),
             i32: start_pos, i32: score_stride, i32: topk],
            signal, wait
        )
    }

    /// Launch NoPE MQA-1 (`head_dim = 256`) attention forward (dense causal or sparse top-K, optional split-KV).
    pub fn dsa_mqa256_fwd<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &DsaMqa256FwdParams,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            p.q_len > 0
                && p.start_pos >= 0
                && p.topk > 0
                && (1..=16).contains(&p.n_heads)
                && p.q_stride >= p.n_heads * 256
                && p.num_splits >= 1
                && ((p.num_splits == 1 && p.out != 0)
                    || (p.num_splits > 1 && p.partial_o != 0 && p.partial_ml != 0)),
            "dsa_mqa256_fwd invalid args: q_len={}, start_pos={}, n_heads={}, num_splits={}",
            p.q_len,
            p.start_pos,
            p.n_heads,
            p.num_splits
        );
        let params = DsaMqa256FwdParams { pad: 0, ..*p };
        dispatch_pod!(
            self.0, sink, hot: HotKernel::NemoChonkDsaMqa256Fwd,
            2d((16, 1), (p.num_splits as u32, p.q_len as u32)), &params, signal, wait
        )
    }

    /// Reduce split-KV partial accumulators from [`Self::dsa_mqa256_fwd`] into FP16 `[q_len, n_heads * 256]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "compact 6-param split-KV reduce primitive with event sync"
    )]
    pub fn dsa_mqa256_split_reduce<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        partial_o: u64,
        partial_ml: u64,
        out: u64,
        q_len: i32,
        n_heads: i32,
        num_splits: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            q_len > 0 && (1..=16).contains(&n_heads) && num_splits > 1,
            "dsa_mqa256_split_reduce invalid dims: q_len={q_len}, n_heads={n_heads}, num_splits={num_splits}"
        );
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::NemoChonkDsaMqa256SplitReduce,
            2d((16, 1), (n_heads as u32, q_len as u32)),
            [r_ptr: partial_o, r_ptr: partial_ml, w_ptr: (out, bytes_2d_i32(q_len, n_heads * 256, 2)),
             i32: n_heads, i32: num_splits],
            signal, wait
        )
    }
}

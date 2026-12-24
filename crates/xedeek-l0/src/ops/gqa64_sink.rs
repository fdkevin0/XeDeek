//! Head-dim=64 GQA attention with QKV bias, YaRN RoPE, Q8_0 paged/ring KV, SWA, and learned softmax sinks.

use crate::attn_ops::PagedKvBufs;
use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::ops_common::{ceil_div, check_gqa_dims, SplitKPolicy};
use crate::pack::pod_abi::{Gqa64SinkParams, QkvBiasRopeKvwrite64Params};
use crate::{define_args, define_kernel_facade, dispatch_kernel, ensure_l0_arg};

define_args! {
    /// Typed arguments for [`Gqa64SinkKernels::qkv_bias_rope_kvwrite_64`].
    pub struct QkvBiasRopeKvwrite64Args {
        "Packed QKV input `[m, (n_heads + 2 * n_kv) * 64]` FP16." qkv: u64,
        "Optional QKV bias vector FP16." qkv_bias: Option<u64>,
        "RoPE cosine table." rope_cos: u64,
        "RoPE sine table." rope_sin: u64,
        "Rotated Q output `[m, n_heads * 64]` FP16." q_out: u64,
        "Paged/ring KV cache buffers." kv: PagedKvBufs,
        "Token count (`m > 0`)." m: i32,
        "Starting token position (`>= 0`)." pos_start: i32,
        "Query head count." n_heads: i32,
        "KV head count." n_kv: i32,
        "SWA ring capacity (`0` = linear paged)." swa_ring_cap: i32,
    }

    /// Typed arguments for [`Gqa64SinkKernels::gqa64_sink_decode`] and [`Gqa64SinkKernels::gqa64_sink_prefill`].
    pub struct Gqa64SinkArgs {
        "Rotated Q input `[m, n_heads * 64]` FP16." q_rot: u64,
        "Paged/ring KV cache buffers." kv: PagedKvBufs,
        "Optional per-head learned softmax sink logits FP32." sinks: Option<u64>,
        "Attention output `[m, n_heads * 64]` FP16." out: u64,
        "Query token count (`1` for decode, `>= 1` for prefill)." m: i32,
        "Starting token position (`pos` for decode, `pos_start` for prefill)." pos: i32,
        "Query head count." n_heads: i32,
        "KV head count." n_kv: i32,
        "Sliding-window span (`0` = full causal)." swa_window: i32,
        "SWA ring capacity (`0` = linear paged)." swa_ring_cap: i32,
    }
}

define_kernel_facade!(
    /// Zero-cost borrowed facade for head-dim=64 GQA+sink attention and FP16 padding helpers.
    Gqa64SinkKernels
);

impl Gqa64SinkKernels<'_> {
    /// Launch fused QKV bias + full head-dim=64 RoPE + Q8_0 paged/SWA-ring KV cache write.
    pub fn qkv_bias_rope_kvwrite_64<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &QkvBiasRopeKvwrite64Args,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_gqa_dims("qkv_bias_rope_kvwrite_64", p.m, p.n_heads, p.n_kv)?;
        ensure_l0_arg!(
            p.pos_start >= 0,
            "qkv_bias_rope_kvwrite_64 invalid pos_start={}",
            p.pos_start
        );
        let (q_dim, total_heads) = (p.n_heads * 64, p.n_heads + 2 * p.n_kv);
        let params = QkvBiasRopeKvwrite64Params {
            qkv: p.qkv,
            qkv_bias: p.qkv_bias.unwrap_or(0),
            rope_cos: p.rope_cos,
            rope_sin: p.rope_sin,
            q_out: p.q_out,
            k_pages: p.kv.k_pages,
            k_scales: p.kv.k_scales,
            v_pages: p.kv.v_pages,
            v_scales: p.kv.v_scales,
            page_table: p.kv.page_table,
            total_heads,
            pos_start: p.pos_start,
            qkv_dim: q_dim + 2 * p.n_kv * 64,
            n_heads: p.n_heads,
            q_dim,
            n_kv: p.n_kv,
            swa_ring_cap: p.swa_ring_cap,
            pad: 0,
        };
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::QkvBiasRopeKvwrite64,
            2d((16, 1), (ceil_div(total_heads, 16) as u32, p.m as u32)),
            [pod: &params.to_le_bytes()],
            signal, wait
        )
    }

    /// Launch single-token (`M = 1`) head-dim=64 GQA decode with SWA and learned softmax sink.
    pub fn gqa64_sink_decode<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &Gqa64SinkArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_gqa_dims("gqa64_sink_decode", 1, p.n_heads, p.n_kv)?;
        ensure_l0_arg!(p.pos >= 0, "gqa64_sink_decode invalid pos={}", p.pos);
        let kv_len = p.pos + 1;
        let kv_start = if p.swa_window > 0 && kv_len > p.swa_window {
            kv_len - p.swa_window
        } else {
            0
        };
        let win_len = kv_len - kv_start;
        let sk = SplitKPolicy::attn_window_sk(win_len);
        let sk_idx = HotKernel::inkling_sk_idx(sk).unwrap_or(0);
        let params = Gqa64SinkParams {
            q_rot: p.q_rot,
            k_pages: p.kv.k_pages,
            k_scales: p.kv.k_scales,
            v_pages: p.kv.v_pages,
            v_scales: p.kv.v_scales,
            page_table: p.kv.page_table,
            sinks: p.sinks.unwrap_or(0),
            out: p.out,
            m: 1,
            pos_start: p.pos,
            n_heads: p.n_heads,
            n_kv: p.n_kv,
            gqa_ratio: p.n_heads / p.n_kv,
            q_dim: p.n_heads * 64,
            q_wg_tiles: 0,
            kv_start,
            kv_len,
            win_len,
            swa_window: p.swa_window,
            swa_ring_cap: p.swa_ring_cap,
        };
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Gqa64SinkDecode { sk_idx },
            2d((sk as u32, 1), (1, p.n_heads as u32)),
            [pod: &params.to_le_bytes()],
            signal, wait
        )
    }

    /// Launch causal multi-token (`M >= 1`) head-dim=64 GQA prefill with SWA and learned sink.
    pub fn gqa64_sink_prefill<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &Gqa64SinkArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_gqa_dims("gqa64_sink_prefill", p.m, p.n_heads, p.n_kv)?;
        ensure_l0_arg!(p.pos >= 0, "gqa64_sink_prefill invalid pos={}", p.pos);
        let q_wg_tiles = ceil_div(p.m, 64);
        let params = Gqa64SinkParams {
            q_rot: p.q_rot,
            k_pages: p.kv.k_pages,
            k_scales: p.kv.k_scales,
            v_pages: p.kv.v_pages,
            v_scales: p.kv.v_scales,
            page_table: p.kv.page_table,
            sinks: p.sinks.unwrap_or(0),
            out: p.out,
            m: p.m,
            pos_start: p.pos,
            n_heads: p.n_heads,
            n_kv: p.n_kv,
            gqa_ratio: p.n_heads / p.n_kv,
            q_dim: p.n_heads * 64,
            q_wg_tiles,
            kv_start: 0,
            kv_len: 0,
            win_len: 0,
            swa_window: p.swa_window,
            swa_ring_cap: p.swa_ring_cap,
        };
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Gqa64SinkPrefill,
            1d(16, (p.n_heads * q_wg_tiles) as u32),
            [pod: &params.to_le_bytes()],
            signal, wait
        )
    }

    /// Zero-pad FP16 matrix rows from `[m, src_cols]` to `[m, dst_cols]` (multiples of 32).
    #[expect(clippy::too_many_arguments, reason = "compact 5-param padding kernel")]
    pub fn zero_pad_rows_f16<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        src: u64,
        dst: u64,
        m: i32,
        src_cols: i32,
        dst_cols: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0
                && src_cols > 0
                && dst_cols >= src_cols
                && (src_cols % 32) == 0
                && (dst_cols % 32) == 0,
            "zero_pad_rows_f16 invalid dims: m={m}, src_cols={src_cols}, dst_cols={dst_cols}"
        );
        let num_chunks = dst_cols / 32;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::ZeroPadRowsF16,
            2d((16, 1), (ceil_div(num_chunks, 16) as u32, m as u32)),
            [i32: num_chunks, i32: src_cols, ptr: src, ptr: dst, i32: dst_cols],
            signal, wait
        )
    }
}

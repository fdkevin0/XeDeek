//! Head-dim=64 GQA attention with QKV bias, YaRN RoPE, Q8_0 paged/ring KV, SWA, and learned softmax sinks.

use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::ops_common::{ceil_div, check_gqa_dims, SplitKPolicy};
use crate::pack::pod_abi::{Gqa64SinkParams, QkvBiasRopeKvwrite64Params};
use crate::{define_kernel_facade, dispatch_kernel, ensure_l0_arg};

define_kernel_facade!(
    /// Zero-cost borrowed facade for head-dim=64 GQA+sink attention and FP16 padding helpers.
    Gqa64SinkKernels
);

impl Gqa64SinkKernels<'_> {
    /// Launch fused QKV bias + full head-dim=64 RoPE + Q8_0 paged/SWA-ring KV cache write.
    pub fn qkv_bias_rope_kvwrite_64<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &QkvBiasRopeKvwrite64Params,
        m: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_gqa_dims("qkv_bias_rope_kvwrite_64", m, p.n_heads, p.n_kv)?;
        ensure_l0_arg!(
            p.pos_start >= 0,
            "qkv_bias_rope_kvwrite_64 invalid pos_start={}",
            p.pos_start
        );
        let (q_dim, total_heads) = (p.n_heads * 64, p.n_heads + 2 * p.n_kv);
        let mut params = *p;
        params.total_heads = total_heads;
        params.qkv_dim = q_dim + 2 * p.n_kv * 64;
        params.q_dim = q_dim;
        params.pad = 0;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::QkvBiasRopeKvwrite64,
            2d((16, 1), (ceil_div(total_heads, 16) as u32, m as u32)),
            [pod: &params.to_le_bytes()],
            signal, wait
        )
    }

    /// Launch single-token (`M = 1`) head-dim=64 GQA decode with SWA and learned softmax sink.
    pub fn gqa64_sink_decode<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &Gqa64SinkParams,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_gqa_dims("gqa64_sink_decode", 1, p.n_heads, p.n_kv)?;
        ensure_l0_arg!(
            p.pos_start >= 0,
            "gqa64_sink_decode invalid pos_start={}",
            p.pos_start
        );
        let kv_len = p.pos_start + 1;
        let kv_start = if p.swa_window > 0 && kv_len > p.swa_window {
            kv_len - p.swa_window
        } else {
            0
        };
        let win_len = kv_len - kv_start;
        let sk = SplitKPolicy::attn_window_sk(win_len);
        let sk_idx = HotKernel::inkling_sk_idx(sk).unwrap_or(0);
        let mut params = *p;
        params.m = 1;
        params.gqa_ratio = p.n_heads / p.n_kv;
        params.q_dim = p.n_heads * 64;
        params.q_wg_tiles = 0;
        params.kv_start = kv_start;
        params.kv_len = kv_len;
        params.win_len = win_len;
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
        p: &Gqa64SinkParams,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_gqa_dims("gqa64_sink_prefill", p.m, p.n_heads, p.n_kv)?;
        ensure_l0_arg!(
            p.pos_start >= 0,
            "gqa64_sink_prefill invalid pos_start={}",
            p.pos_start
        );
        let q_wg_tiles = ceil_div(p.m, 64);
        let mut params = *p;
        params.gqa_ratio = p.n_heads / p.n_kv;
        params.q_dim = p.n_heads * 64;
        params.q_wg_tiles = q_wg_tiles;
        params.kv_start = 0;
        params.kv_len = 0;
        params.win_len = 0;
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

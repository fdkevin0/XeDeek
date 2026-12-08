//! Head-dim=64 GQA attention with QKV bias, YaRN RoPE, Q8_0 paged/ring KV, SWA, and learned softmax sinks.

use crate::catalog::{ComputeSink, KernelCatalog};
use crate::ensure_l0_arg;
use crate::error::L0Result;
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::launch_args;
use crate::unit::KernelUnit;

/// Zero-cost borrowed facade for head-dim=64 GQA+sink attention and FP16 bias/padding helpers.
#[derive(Clone, Copy)]
pub struct Gqa64SinkKernels<'a>(&'a KernelCatalog);

impl<'a> Gqa64SinkKernels<'a> {
    /// Borrow the `Gqa64Sink` kernel facade over `catalog`.
    #[inline]
    pub const fn new(catalog: &'a KernelCatalog) -> Self {
        Self(catalog)
    }

    /// Launch fused QKV bias + full head-dim=64 RoPE + Q8_0 paged/SWA-ring KV cache write.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors flat Level-Zero ESIMD kernel ABI arguments"
    )]
    pub fn qkv_bias_rope_kvwrite_64<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        qkv: u64,
        qkv_bias: Option<u64>,
        rope_cos: u64,
        rope_sin: u64,
        q_out: u64,
        k_pages: u64,
        k_scales: u64,
        v_pages: u64,
        v_scales: u64,
        page_table: u64,
        m: i32,
        pos_start: i32,
        n_heads: i32,
        n_kv: i32,
        swa_ring_cap: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && pos_start >= 0 && n_heads > 0 && n_kv > 0 && (n_heads % n_kv) == 0,
            "qkv_bias_rope_kvwrite_64 invalid dims: m={m}, pos_start={pos_start}, n_heads={n_heads}, n_kv={n_kv}"
        );
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::QkvBiasRopeKvwrite64),
            KernelUnit::Gqa64Sink,
            || "launch_qkv_bias_rope_kvwrite_64E".to_owned(),
        )?;
        let (q_dim, total_heads) = (n_heads * 64, n_heads + 2 * n_kv);
        let args = launch_args![
            i32: total_heads, i32: pos_start, i32: q_dim + 2 * n_kv * 64, ptr: qkv, opt: qkv_bias,
            i32: n_heads, ptr: rope_cos, ptr: rope_sin, ptr: q_out, i32: q_dim, i32: swa_ring_cap,
            ptr: page_table, i32: n_kv, ptr: k_pages, ptr: k_scales, ptr: v_pages, ptr: v_scales,
        ];
        sink.launch_2d(
            kernel,
            (16, 1),
            (((total_heads + 15) / 16) as u32, m as u32),
            &args,
            signal,
            wait,
        )
    }

    /// Launch single-token (`M = 1`) head-dim=64 GQA decode with SWA and learned softmax sink.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors flat Level-Zero ESIMD kernel ABI arguments"
    )]
    pub fn gqa64_sink_decode<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        q_rot: u64,
        k_pages: u64,
        k_scales: u64,
        v_pages: u64,
        v_scales: u64,
        page_table: u64,
        sinks: Option<u64>,
        out: u64,
        pos: i32,
        n_heads: i32,
        n_kv: i32,
        swa_window: i32,
        swa_ring_cap: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            pos >= 0 && n_heads > 0 && n_kv > 0 && (n_heads % n_kv) == 0,
            "gqa64_sink_decode invalid dims: pos={pos}, n_heads={n_heads}, n_kv={n_kv}"
        );
        let kv_len = pos + 1;
        let kv_start = if swa_window > 0 && kv_len > swa_window {
            kv_len - swa_window
        } else {
            0
        };
        let win_len = kv_len - kv_start;
        let sk = if win_len >= 1024 {
            16
        } else if win_len >= 256 {
            8
        } else if win_len >= 64 {
            4
        } else {
            1
        };
        let hot = HotKernel::inkling_sk_idx(sk).map(|sk_idx| HotKernel::Gqa64SinkDecode { sk_idx });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::Gqa64Sink, || {
            format!("launch_gqa64_sink_decode_implILi{sk}EE")
        })?;
        let args = launch_args![
            i32: n_heads / n_kv, ptr: q_rot, i32: win_len, i32: kv_start, i32: kv_len,
            ptr: k_pages, ptr: k_scales, ptr: v_pages, ptr: v_scales, ptr: page_table,
            i32: n_kv, i32: swa_ring_cap, opt: sinks, ptr: out,
        ];
        sink.launch_2d(
            kernel,
            (sk as u32, 1),
            (1, n_heads as u32),
            &args,
            signal,
            wait,
        )
    }

    /// Launch causal multi-token (`M >= 1`) head-dim=64 GQA prefill with SWA and learned sink.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors flat Level-Zero ESIMD kernel ABI arguments"
    )]
    pub fn gqa64_sink_prefill<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        q_rot: u64,
        k_pages: u64,
        k_scales: u64,
        v_pages: u64,
        v_scales: u64,
        page_table: u64,
        sinks: Option<u64>,
        out: u64,
        m: i32,
        pos_start: i32,
        n_heads: i32,
        n_kv: i32,
        swa_window: i32,
        swa_ring_cap: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && pos_start >= 0 && n_heads > 0 && n_kv > 0 && (n_heads % n_kv) == 0,
            "gqa64_sink_prefill invalid dims: m={m}, pos_start={pos_start}, n_heads={n_heads}, n_kv={n_kv}"
        );
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::Gqa64SinkPrefill),
            KernelUnit::Gqa64Sink,
            || "launch_gqa64_sink_prefillE".to_owned(),
        )?;
        let q_wg_tiles = (m + 63) / 64;
        let args = launch_args![
            i32: q_wg_tiles, i32: n_heads / n_kv, i32: m, i32: pos_start, i32: swa_window,
            ptr: q_rot, i32: n_heads * 64, i32: swa_ring_cap, ptr: page_table, i32: n_kv,
            ptr: k_pages, ptr: k_scales, ptr: v_pages, ptr: v_scales, opt: sinks, ptr: out,
        ];
        sink.launch_1d(
            kernel,
            16,
            (n_heads * q_wg_tiles) as u32,
            &args,
            signal,
            wait,
        )
    }

    /// Launch fused FP16 bias + residual add: `out[m, h] = y[m, h] + bias[h] + residual[m, h]`.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors flat Level-Zero ESIMD kernel ABI arguments"
    )]
    pub fn add_bias_residual_f16<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        y: u64,
        bias: Option<u64>,
        residual: Option<u64>,
        out: u64,
        m: i32,
        hidden: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && hidden > 0 && (hidden % 32) == 0,
            "add_bias_residual_f16 invalid dims: m={m}, hidden={hidden}"
        );
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::AddBiasResidualF16),
            KernelUnit::Gqa64Sink,
            || "launch_add_bias_residual_f16E".to_owned(),
        )?;
        let num_chunks = hidden / 32;
        let args =
            launch_args![i32: num_chunks, i32: hidden, ptr: y, opt: bias, opt: residual, ptr: out];
        sink.launch_2d(
            kernel,
            (16, 1),
            (((num_chunks + 15) / 16) as u32, m as u32),
            &args,
            signal,
            wait,
        )
    }

    /// Zero-pad FP16 matrix rows from `[m, src_cols]` to `[m, dst_cols]` (multiples of 32).
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors flat Level-Zero ESIMD kernel ABI arguments"
    )]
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
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::ZeroPadRowsF16),
            KernelUnit::Gqa64Sink,
            || "launch_zero_pad_rows_f16E".to_owned(),
        )?;
        let num_chunks = dst_cols / 32;
        let args = launch_args![i32: num_chunks, i32: src_cols, ptr: src, ptr: dst, i32: dst_cols];
        sink.launch_2d(
            kernel,
            (16, 1),
            (((num_chunks + 15) / 16) as u32, m as u32),
            &args,
            signal,
            wait,
        )
    }
}

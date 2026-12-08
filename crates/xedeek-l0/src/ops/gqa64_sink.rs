//! Head-dim=64 GQA attention with QKV bias, YaRN RoPE, Q8_0 paged/ring KV, SWA, and learned softmax sinks.

use crate::catalog::{ComputeSink, KernelCatalog};
use crate::error::{L0Error, L0Result};
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::module::{GroupCount, GroupSize, LaunchArgs};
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
        if m <= 0 || pos_start < 0 || n_heads <= 0 || n_kv <= 0 || (n_heads % n_kv) != 0 {
            return Err(L0Error::InvalidArgument(format!(
                "qkv_bias_rope_kvwrite_64 invalid dims: m={m}, pos_start={pos_start}, n_heads={n_heads}, n_kv={n_kv}"
            )));
        }
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::QkvBiasRopeKvwrite64),
            KernelUnit::Gqa64Sink,
            || "launch_qkv_bias_rope_kvwrite_64E".to_owned(),
        )?;

        let q_dim = n_heads * 64;
        let kv_dim = n_kv * 64;
        let qkv_dim = q_dim + 2 * kv_dim;
        let total_heads = n_heads + 2 * n_kv;
        const LOCAL: i32 = 16;
        let num_wgs_x = ((total_heads + LOCAL - 1) / LOCAL) as u32;

        // Capture order from launch_qkv_bias_rope_kvwrite_64:
        // [0] total_heads, [1] pos_start, [2] qkv_dim, [3] qkv, [4] qkv_bias, [5] n_heads,
        // [6] rope_cos, [7] rope_sin, [8] q_out, [9] q_dim, [10] swa_ring_cap, [11] page_table,
        // [12] n_kv, [13] k_pages, [14] k_scales, [15] v_pages, [16] v_scales
        let args = LaunchArgs::new()
            .scalar_i32(total_heads)
            .scalar_i32(pos_start)
            .scalar_i32(qkv_dim)
            .device_addr(qkv)
            .device_addr(qkv_bias.unwrap_or(0))
            .scalar_i32(n_heads)
            .device_addr(rope_cos)
            .device_addr(rope_sin)
            .device_addr(q_out)
            .scalar_i32(q_dim)
            .scalar_i32(swa_ring_cap)
            .device_addr(page_table)
            .scalar_i32(n_kv)
            .device_addr(k_pages)
            .device_addr(k_scales)
            .device_addr(v_pages)
            .device_addr(v_scales);

        // SYCL nd_range<2>(range<2>(m, num_wgs_x * 16), range<2>(1, 16)) -> L0 (X=dim1, Y=dim0).
        sink.launch_kernel(
            kernel,
            GroupSize::new(LOCAL as u32, 1, 1),
            GroupCount::new(num_wgs_x, m as u32, 1),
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
        if pos < 0 || n_heads <= 0 || n_kv <= 0 || (n_heads % n_kv) != 0 {
            return Err(L0Error::InvalidArgument(format!(
                "gqa64_sink_decode invalid dims: pos={pos}, n_heads={n_heads}, n_kv={n_kv}"
            )));
        }
        let gqa_ratio = n_heads / n_kv;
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

        // Capture order from launch_gqa64_sink_decode_impl:
        // [0] gqa_ratio, [1] q_rot, [2] win_len, [3] kv_start, [4] kv_len,
        // [5] k_pages, [6] k_scales, [7] v_pages, [8] v_scales, [9] page_table,
        // [10] n_kv, [11] swa_ring_cap, [12] sinks, [13] out
        let args = LaunchArgs::new()
            .scalar_i32(gqa_ratio)
            .device_addr(q_rot)
            .scalar_i32(win_len)
            .scalar_i32(kv_start)
            .scalar_i32(kv_len)
            .device_addr(k_pages)
            .device_addr(k_scales)
            .device_addr(v_pages)
            .device_addr(v_scales)
            .device_addr(page_table)
            .scalar_i32(n_kv)
            .scalar_i32(swa_ring_cap)
            .device_addr(sinks.unwrap_or(0))
            .device_addr(out);

        // SYCL nd_range<2>(range<2>(n_heads, sk), range<2>(1, sk)) -> L0 (X=sk, Y=n_heads).
        sink.launch_kernel(
            kernel,
            GroupSize::new(sk as u32, 1, 1),
            GroupCount::new(1, n_heads as u32, 1),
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
        if m <= 0 || pos_start < 0 || n_heads <= 0 || n_kv <= 0 || (n_heads % n_kv) != 0 {
            return Err(L0Error::InvalidArgument(format!(
                "gqa64_sink_prefill invalid dims: m={m}, pos_start={pos_start}, n_heads={n_heads}, n_kv={n_kv}"
            )));
        }
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::Gqa64SinkPrefill),
            KernelUnit::Gqa64Sink,
            || "launch_gqa64_sink_prefillE".to_owned(),
        )?;

        const LOCAL: i32 = 16;
        const BM: i32 = 64;
        let q_wg_tiles = (m + BM - 1) / BM;
        let num_wgs = (n_heads * q_wg_tiles) as u32;
        let gqa_ratio = n_heads / n_kv;
        let q_dim = n_heads * 64;

        // Capture order from launch_gqa64_sink_prefill (XMX DPAS FlashPrefill):
        // [0] q_wg_tiles, [1] gqa_ratio, [2] m, [3] pos_start, [4] swa_window,
        // [5] q_rot, [6] q_dim, [7] swa_ring_cap, [8] page_table, [9] n_kv,
        // [10] k_pages, [11] k_scales, [12] v_pages, [13] v_scales, [14] sinks, [15] out
        let args = LaunchArgs::new()
            .scalar_i32(q_wg_tiles)
            .scalar_i32(gqa_ratio)
            .scalar_i32(m)
            .scalar_i32(pos_start)
            .scalar_i32(swa_window)
            .device_addr(q_rot)
            .scalar_i32(q_dim)
            .scalar_i32(swa_ring_cap)
            .device_addr(page_table)
            .scalar_i32(n_kv)
            .device_addr(k_pages)
            .device_addr(k_scales)
            .device_addr(v_pages)
            .device_addr(v_scales)
            .device_addr(sinks.unwrap_or(0))
            .device_addr(out);

        // SYCL nd_range<1>(num_wgs * 16, 16) -> L0 (X=num_wgs, local=16).
        sink.launch_kernel(
            kernel,
            GroupSize::d1(LOCAL as u32),
            GroupCount::d1(num_wgs),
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
        if m <= 0 || hidden <= 0 || (hidden % 32) != 0 {
            return Err(L0Error::InvalidArgument(format!(
                "add_bias_residual_f16 invalid dims: m={m}, hidden={hidden}"
            )));
        }
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::AddBiasResidualF16),
            KernelUnit::Gqa64Sink,
            || "launch_add_bias_residual_f16E".to_owned(),
        )?;

        const CHUNK: i32 = 32;
        const LOCAL: i32 = 16;
        let num_chunks = hidden / CHUNK;
        let num_wgs_x = ((num_chunks + LOCAL - 1) / LOCAL) as u32;

        // Capture order from launch_add_bias_residual_f16:
        // [0] num_chunks, [1] hidden, [2] y, [3] bias, [4] residual, [5] out
        let args = LaunchArgs::new()
            .scalar_i32(num_chunks)
            .scalar_i32(hidden)
            .device_addr(y)
            .device_addr(bias.unwrap_or(0))
            .device_addr(residual.unwrap_or(0))
            .device_addr(out);

        sink.launch_kernel(
            kernel,
            GroupSize::new(LOCAL as u32, 1, 1),
            GroupCount::new(num_wgs_x, m as u32, 1),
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
        if m <= 0
            || src_cols <= 0
            || dst_cols < src_cols
            || (src_cols % 32) != 0
            || (dst_cols % 32) != 0
        {
            return Err(L0Error::InvalidArgument(format!(
                "zero_pad_rows_f16 invalid dims: m={m}, src_cols={src_cols}, dst_cols={dst_cols}"
            )));
        }
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::ZeroPadRowsF16),
            KernelUnit::Gqa64Sink,
            || "launch_zero_pad_rows_f16E".to_owned(),
        )?;

        const CHUNK: i32 = 32;
        const LOCAL: i32 = 16;
        let num_chunks = dst_cols / CHUNK;
        let num_wgs_x = ((num_chunks + LOCAL - 1) / LOCAL) as u32;

        // Capture order from launch_zero_pad_rows_f16:
        // [0] num_chunks, [1] src_cols, [2] src, [3] dst, [4] dst_cols
        let args = LaunchArgs::new()
            .scalar_i32(num_chunks)
            .scalar_i32(src_cols)
            .device_addr(src)
            .device_addr(dst)
            .scalar_i32(dst_cols);

        sink.launch_kernel(
            kernel,
            GroupSize::new(LOCAL as u32, 1, 1),
            GroupCount::new(num_wgs_x, m as u32, 1),
            &args,
            signal,
            wait,
        )
    }
}

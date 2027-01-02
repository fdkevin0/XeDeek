//! Dynamic Hyper-Connections (DHC4), RMSNorm, residual add, embedding, argmax, and TopK64 launchers.

use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::event::Event;
use crate::hazard::{bytes_2d_i32, bytes_i32};
use crate::hot_kernels::HotKernel;
use crate::memory::typed_buf::{DevBufMut, DevBufRef};
use crate::module::{GroupCount, GroupSize};
use crate::ops_common::{ceil_div, check_grid_u32};
use crate::pack::pod_abi::{
    ArgmaxTop1ProbResult, Dhc4NormDownSiluParams, Eagle3DualRmsnormConcatParams,
    GpuArgmaxTop1ProbParams, RealPleGateConvAddParams,
};
use crate::{define_args, define_kernel_facade, dispatch_kernel, dispatch_pod, ensure_l0_arg};

/// Weight quantization format for Dynamic Hyper-Connections (`dhc4_fused_*`) projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DhcWeightFormat {
    /// `W4A16_G128` 4-bit group-128 weights.
    W4A16,
    /// `Q8_0_G128` 8-bit group-128 weights.
    Q8_0,
}

define_args! {
    /// Typed launch arguments for [`MiscKernels::dhc4_fused_up_gated_mix`].
    pub struct DhcUpGatedMixArgs {
        "Weight quantization format (`W4A16_G128` or `Q8_0_G128`)." format: DhcWeightFormat,
        "Padded SiLU bottleneck `[m, up_k_pad]` (FP16)." mid_pad: u64,
        "Normalized 4-stream state `[m, 4, hidden]` (FP16)." hc_normed: u64,
        "Up-projection quantized weights." up_w: u64,
        "Up-projection FP16 group scales." up_s: u64,
        "Output mixed hidden state `[m, hidden]` (FP16)." out_mixed: u64,
        "Model hidden dimension (`hidden % 32 == 0`)." hidden: i32,
        "Padded up-projection K dimension (`up_k_pad % 128 == 0`)." up_k_pad: i32,
        "Batch size (`1..=8`)." m: i32,
    }

    /// Typed launch arguments for [`MiscKernels::dhc4_fused_2k`].
    pub struct DhcFused2kArgs {
        "Weight quantization format (`W4A16_G128` or `Q8_0_G128`)." format: DhcWeightFormat,
        "Input 4-stream hidden state `[m, 4, hidden]` (FP16)." x_hc: u64,
        "4-stream RMSNorm weights `[4, hidden]` (FP32)." hc_norm_w: u64,
        "Optional post-block injection weights `[4, 4, hidden]` (FP16)." inject_w_f16: Option<u64>,
        "Down-projection quantized weights." down_w: u64,
        "Down-projection FP16 group scales." down_s: u64,
        "Up-projection quantized weights." up_w: u64,
        "Up-projection FP16 group scales." up_s: u64,
        "Scratch buffer for normalized 4-stream state `[m, 4, hidden]` (FP16)." hc_normed_scratch: u64,
        "Scratch buffer for padded SiLU bottleneck `[m, up_k_pad]` (FP16)." hc_mid_pad_scratch: u64,
        "Output mixed hidden state `[m, hidden]` (FP16)." out_mixed: u64,
        "Optional output post-injection weights `[m, 4]` (FP32)." out_post: Option<u64>,
        "Model hidden dimension (`hidden % 32 == 0`)." hidden: i32,
        "Bottleneck low-rank dimension (`lowrank % 16 == 0`)." lowrank: i32,
        "Padded up-projection K dimension (`up_k_pad >= lowrank`, `% 128 == 0`)." up_k_pad: i32,
        "RMSNorm epsilon." eps: f32,
        "Batch size (`1..=8`)." m: i32,
        "Optional fused previous block output `[m, hidden]` (FP16)." prev_block_out: Option<u64>,
        "Optional fused previous `h_post` weights `[m, 4]` (FP32)." prev_h_post: Option<u64>,
        "Optional output buffer for fused injected `x_hc` `[m, 4, hidden]` (FP16)." x_hc_injected_out: Option<u64>,
    }

    /// Typed arguments for [`MiscKernels::layernorm_f16`].
    pub struct LayerNormF16Args {
        "Input activations `[m, dim]` FP16." x: u64,
        "Scale weights `[dim]` FP32." w: u64,
        "Bias weights `[dim]` FP32." b: u64,
        "Normalized output `[m, dim]` FP16." out: u64,
        "Batch token count (`m > 0`)." m: i32,
        "Hidden width (`> 0`, `% 64 == 0`, `<= 4096`)." dim: i32,
        "LayerNorm epsilon (`1e-6`)." eps: f32,
    }
}

#[inline]
fn validate_topk64_bitmask(
    name: &str,
    m: i32,
    vocab: i32,
    bitmask: Option<(u64, i32)>,
) -> L0Result<(Option<u64>, i32, u64)> {
    match bitmask {
        Some((addr, stride_u32)) => {
            let min_stride = ceil_div(vocab, 32);
            ensure_l0_arg!(
                addr != 0 && addr.is_multiple_of(4) && stride_u32 >= min_stride,
                "{name} invalid bitmask: addr=0x{addr:x}, stride_u32={stride_u32} (need non-null, 4B-aligned, stride>={min_stride})"
            );
            Ok((Some(addr), stride_u32, bytes_2d_i32(m, stride_u32, 4)))
        }
        None => Ok((None, 0, 1)),
    }
}

#[inline]
fn check_hc_dims(name: &str, h: i32, m: i32) -> L0Result<()> {
    ensure_l0_arg!(
        h > 0 && (h % 32) == 0 && m > 0,
        "{name} invalid dims: hidden={h}, m={m}"
    );
    Ok(())
}

#[inline]
fn chunk_grid(chunks: i32, local: i32, m: i32) -> ((u32, u32), (u32, u32)) {
    (
        (local as u32, 1),
        (ceil_div(chunks, local) as u32, m as u32),
    )
}

define_kernel_facade!(
    /// Zero-cost borrowed facade for DHC4, RMSNorm, residual add, embedding, argmax, and TopK64 kernels.
    MiscKernels
);

impl MiscKernels<'_> {
    /// Launch Kernel 1 of `dhc4_fused_2k`: 4-stream RMSNorm + optional inject_post +
    /// W4A16_G128 or Q8_0_G128 down + SiLU(0.25*x) + zero-pad (`m in 1..=8`).
    pub fn dhc4_fused_norm_down_silu<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        format: DhcWeightFormat,
        p: &Dhc4NormDownSiluParams,
        m: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let (hidden, lowrank, up_k_pad) = (p.hidden, p.lowrank, p.up_k_pad);
        ensure_l0_arg!(
            (1..=8).contains(&m) && hidden > 0 && (hidden % 32) == 0
                && lowrank > 0 && (lowrank % 16) == 0 && up_k_pad >= lowrank && (up_k_pad % 16) == 0,
            "dhc4_fused_norm_down_silu invalid args: m={m}, hidden={hidden}, lowrank={lowrank}, up_k_pad={up_k_pad}"
        );
        let st = if (hidden % 1280) == 0 { 10 } else { 8 };
        let (m_tier, st10) = (HotKernel::m_tier_148(m), st == 10);
        let key = if format == DhcWeightFormat::Q8_0 {
            HotKernel::Dhc4Q8FusedNormDownSilu { m_tier, st10 }
        } else {
            HotKernel::Dhc4FusedNormDownSilu { m_tier, st10 }
        };
        let (hc_h, num_down_tiles) = (4 * hidden, lowrank / 16);
        let do_inject = p.inject_w_f16 != 0 && p.out_post != 0;
        let has_prev = p.prev_block_out != 0 && p.prev_h_post != 0;
        let write_prev = has_prev && p.x_hc_injected_out != 0;
        let role2_wgs = if m == 1 && do_inject { 4 } else { m };
        let mut params = *p;
        params.num_down_tiles = num_down_tiles;
        params.hc_h = hc_h;
        params.num_k_groups = hc_h / 128;
        params.has_prev = u32::from(has_prev);
        params.write_prev = u32::from(write_prev);
        params.do_inject = u32::from(do_inject);
        params.inv_h = 1.0f32 / (hidden as f32);
        params.m = m;
        dispatch_pod!(
            self.0, sink, hot: key, 1d((4 * st) as u32, (num_down_tiles + role2_wgs) as u32),
            &params, signal, wait
        )
    }

    /// Launch Kernel 2 of `dhc4_fused_2k`: W4A16_G128 or Q8_0_G128 up + 4-stream sigmoid gated mix (`m in 1..=8`).
    pub fn dhc4_fused_up_gated_mix<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &DhcUpGatedMixArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let (m, hidden, up_k_pad) = (p.m, p.hidden, p.up_k_pad);
        ensure_l0_arg!(
            (1..=8).contains(&m)
                && hidden > 0
                && (hidden % 32) == 0
                && up_k_pad > 0
                && (up_k_pad % 128) == 0,
            "dhc4_fused_up_gated_mix invalid args: m={m}, hidden={hidden}, up_k_pad={up_k_pad}"
        );
        let num_k_groups = up_k_pad / 128;
        let sk3 = (num_k_groups % 3) == 0;
        let split_k = if sk3 { 3 } else { 1 };
        let m_tier = HotKernel::m_tier_148(m);
        let key = if p.format == DhcWeightFormat::Q8_0 {
            HotKernel::Dhc4Q8FusedUpGatedMix { m_tier, sk3 }
        } else {
            HotKernel::Dhc4FusedUpGatedMix { m_tier, sk3 }
        };
        let wg_h_tiles = if split_k == 1 { 2 } else { 1 };
        let num_h_tiles = hidden / 16;
        let (mid_b, hc_b, out_b) = (
            bytes_2d_i32(m, up_k_pad, 2),
            bytes_2d_i32(m, 4 * hidden, 2),
            bytes_2d_i32(m, hidden, 2),
        );
        dispatch_kernel!(
            self.0, sink, hot: key, 1d((wg_h_tiles * 4 * split_k) as u32, (num_h_tiles / wg_h_tiles) as u32),
            [
                i32: num_h_tiles, i32: num_k_groups, i32: hidden,
                r_ptr: (p.mid_pad, mid_b), r_ptr: p.up_w,
                if m != 1 => { i32: up_k_pad },
                r_ptr: p.up_s, r_ptr: (p.hc_normed, hc_b), w_ptr: (p.out_mixed, out_b),
                if m != 1 => { i32: m },
            ],
            signal, wait
        )
    }

    /// Launch the fused 2-kernel Dynamic HC-4 pipeline (`dhc4_fused_norm_down_silu` -> `dhc4_fused_up_gated_mix`).
    pub fn dhc4_fused_2k<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &DhcFused2kArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let k1 = Dhc4NormDownSiluParams {
            x_hc: p.x_hc,
            hc_norm_w: p.hc_norm_w,
            inject_w_f16: p.inject_w_f16.unwrap_or(0),
            down_w: p.down_w,
            down_s: p.down_s,
            out_normed: p.hc_normed_scratch,
            out_mid_pad: p.hc_mid_pad_scratch,
            out_post: p.out_post.unwrap_or(0),
            prev_block_out: p.prev_block_out.unwrap_or(0),
            prev_h_post: p.prev_h_post.unwrap_or(0),
            x_hc_injected_out: p.x_hc_injected_out.unwrap_or(0),
            hidden: p.hidden,
            up_k_pad: p.up_k_pad,
            lowrank: p.lowrank,
            eps: p.eps,
            ..Default::default()
        };
        let k2 = DhcUpGatedMixArgs {
            format: p.format,
            mid_pad: p.hc_mid_pad_scratch,
            hc_normed: p.hc_normed_scratch,
            up_w: p.up_w,
            up_s: p.up_s,
            out_mixed: p.out_mixed,
            hidden: p.hidden,
            up_k_pad: p.up_k_pad,
            m: p.m,
        };
        self.dhc4_fused_norm_down_silu(sink, p.format, &k1, p.m, None, wait)?;
        sink.append_barrier()?;
        self.dhc4_fused_up_gated_mix(sink, &k2, signal, &[])
    }

    /// Launch bounds-checked, anti-aliased ESIMD RMSNorm (`out[m, hidden] = (x / rms(x)) * weight`).
    #[expect(
        clippy::too_many_arguments,
        reason = "ergonomic universal primitive launcher with tensors, dims, eps, and event sync"
    )]
    pub fn rmsnorm<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x: DevBufRef<'_, u16>,
        weight: DevBufRef<'_, f32>,
        out: DevBufMut<'_, u16>,
        m: i32,
        hidden: i32,
        eps: f32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && hidden > 0,
            "rmsnorm requires m>0, hidden>0 (got m={m}, hidden={hidden})"
        );
        let need_elems = (m as usize) * (hidden as usize);
        let need_w = hidden as usize;
        ensure_l0_arg!(
            x.len() >= need_elems && weight.len() >= need_w && out.len() >= need_elems,
            "rmsnorm buffer too small: x={}, weight={}, out={} (need x/out>={need_elems}, weight>={need_w})",
            x.len(),
            weight.len(),
            out.len()
        );
        if (hidden % 64) == 0 && hidden <= 8192 {
            let (idx, tpr) = match hidden {
                ..=1024 => (0, 16),
                1025..=2048 => (1, 32),
                2049..=4096 => (2, 64),
                _ => (3, 64),
            };
            return dispatch_kernel!(
                self.0, sink, hot: HotKernel::RmsnormFast { idx }, 2d((tpr, 1), (1, m as u32)),
                [buf_ref: x, i32: hidden, buf_mut: out, i32: hidden / 64, buf_ref: weight, f32: 1.0f32 / (hidden as f32), f32: eps],
                signal, wait
            );
        }
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::RmsnormGeneric, 2d((32, 1), (1, m as u32)),
            [buf_ref: x, i32: hidden, buf_mut: out, i32: hidden / 32, f32: eps, buf_ref: weight],
            signal, wait
        )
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
            self.0, sink, hot: HotKernel::LayerNormF16,
            1d(64, p.m as u32),
            [
                r_ptr: (p.x, ab), r_ptr: (p.w, wb), r_ptr: (p.b, wb), w_ptr: (p.out, ab),
                i32: p.dim, i32: chunks, f32: 1.0f32 / (p.dim as f32), f32: p.eps,
            ],
            signal, wait
        )
    }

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
            self.0, sink, hot: HotKernel::ClampedRelu2Inplace,
            1d(16, ceil_div(n_chunks, 16) as u32),
            [i32: n_chunks, rw_ptr: (x, bytes_i32(n, 2)), f32: clamp_scale],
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
            [i32: num_chunks, i32: src_cols, r_ptr: (src, bytes_2d_i32(m, src_cols, 2)),
             w_ptr: (dst, bytes_2d_i32(m, dst_cols, 2)), i32: dst_cols],
            signal, wait
        )
    }

    /// Launch bounds-checked, anti-aliased ESIMD FP16 residual add (`out = a + b`) when `(m * hidden) % 128 == 0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "ergonomic universal primitive launcher with tensors, dims, and event sync"
    )]
    pub fn residual_add_f16<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        a: DevBufRef<'_, u16>,
        b: DevBufRef<'_, u16>,
        out: DevBufMut<'_, u16>,
        m: i32,
        hidden: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && hidden > 0,
            "residual_add_f16 requires m>0, hidden>0 (got m={m}, hidden={hidden})"
        );
        let total = (m as usize) * (hidden as usize);
        ensure_l0_arg!(
            total.is_multiple_of(128),
            "residual_add_f16 ESIMD fast path requires (m*hidden)%128==0, got {total}"
        );
        ensure_l0_arg!(
            a.len() >= total && b.len() >= total && out.len() >= total,
            "residual_add_f16 buffer too small: a={}, b={}, out={} (need >={total})",
            a.len(),
            b.len(),
            out.len()
        );
        let chunks = (total / 128) as u64;
        let num_wgs = check_grid_u32("residual_add_f16", chunks.div_ceil(8))?;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::ResidualAddF16, 1d(8, num_wgs),
            [u64: chunks, buf_ref: a, buf_ref: b, buf_mut: out],
            signal, wait
        )
    }

    /// Launch bounds-checked, anti-aliased in-place ESIMD FP16 residual accumulate (`acc += addend`).
    ///
    /// Makes the in-place read-modify-write explicit in the type system while statically
    /// forbidding `addend` from aliasing `acc`.
    #[expect(
        clippy::too_many_arguments,
        reason = "ergonomic universal primitive launcher with tensors, dims, and event sync"
    )]
    pub fn residual_add_f16_inplace<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        acc: DevBufMut<'_, u16>,
        addend: DevBufRef<'_, u16>,
        m: i32,
        hidden: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && hidden > 0,
            "residual_add_f16_inplace requires m>0, hidden>0 (got m={m}, hidden={hidden})"
        );
        let total = (m as usize) * (hidden as usize);
        ensure_l0_arg!(
            total.is_multiple_of(128),
            "residual_add_f16_inplace ESIMD fast path requires (m*hidden)%128==0, got {total}"
        );
        ensure_l0_arg!(
            acc.len() >= total && addend.len() >= total,
            "residual_add_f16_inplace buffer too small: acc={}, addend={} (need >={total})",
            acc.len(),
            addend.len()
        );
        let chunks = (total / 128) as u64;
        let num_wgs = check_grid_u32("residual_add_f16_inplace", chunks.div_ceil(8))?;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::ResidualAddF16, 1d(8, num_wgs),
            [u64: chunks, buf_ref: acc.as_ref(), buf_ref: addend, buf_mut: acc],
            signal, wait
        )
    }

    /// Launch bounds-checked, anti-aliased FP16 embedding table lookup (`out[m, hidden] = embed_table[token_ids[tok], :]`).
    #[expect(
        clippy::too_many_arguments,
        reason = "ergonomic universal primitive launcher with tensors, dims, and event sync"
    )]
    pub fn embed_lookup<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        embed_table: DevBufRef<'_, u16>,
        token_ids: DevBufRef<'_, i32>,
        out: DevBufMut<'_, u16>,
        m: i32,
        hidden: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && hidden > 0,
            "embed_lookup requires m>0, hidden>0 (got m={m}, hidden={hidden})"
        );
        let need_out = (m as usize) * (hidden as usize);
        let need_ids = m as usize;
        ensure_l0_arg!(
            embed_table.len() >= hidden as usize && token_ids.len() >= need_ids && out.len() >= need_out,
            "embed_lookup buffer too small: embed={}, ids={}, out={} (need embed>={hidden}, ids>={need_ids}, out>={need_out})",
            embed_table.len(),
            token_ids.len(),
            out.len()
        );
        let total = need_out as u64;
        let num_wgs = check_grid_u32("embed_lookup", total.div_ceil(256))?;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::EmbedLookup, 1d(256, num_wgs),
            [u64: total, i32: hidden, buf_ref: token_ids, buf_mut: out, buf_ref: embed_table],
            signal, wait
        )
    }

    /// Launch bounds-checked, anti-aliased single-stage ESIMD FP16 argmax (`vocab >= 64 && vocab % 64 == 0`, 64B-aligned `logits`).
    #[expect(
        clippy::too_many_arguments,
        reason = "ergonomic universal primitive launcher with tensors, dims, and event sync"
    )]
    pub fn gpu_argmax_f16_single<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        logits: DevBufRef<'_, u16>,
        out_token_ids: DevBufMut<'_, i32>,
        draft_vocab_map: Option<DevBufRef<'_, i32>>,
        m: i32,
        vocab: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && vocab >= 64 && (vocab % 64) == 0 && logits.device_addr().is_multiple_of(64),
            "gpu_argmax_f16_single requires m>0, vocab>=64 && %64==0, 64B logits (got m={m}, vocab={vocab})"
        );
        let need_logits = (m as usize) * (vocab as usize);
        ensure_l0_arg!(
            logits.len() >= need_logits && out_token_ids.len() >= m as usize,
            "gpu_argmax_f16_single buffer too small: logits={}, out={} (need logits>={need_logits}, out>={m})",
            logits.len(),
            out_token_ids.len()
        );
        if let Some(vmap) = draft_vocab_map {
            ensure_l0_arg!(
                vmap.len() >= vocab as usize,
                "gpu_argmax_f16_single draft_vocab_map len {} < vocab {vocab}",
                vmap.len()
            );
        }
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::GpuArgmaxF16Single, 2d((64, 1), (1, m as u32)),
            [buf_ref: logits, i32: vocab, buf_mut: out_token_ids, opt_buf_ref: draft_vocab_map],
            signal, wait
        )
    }

    /// Launch 2-stage 32-WG ESIMD FP16 argmax (`1 <= m <= 16`, `vocab >= 32768 && vocab % 64 == 0`,
    /// 64B-aligned `logits`, `scratch_vals` and `scratch_idxs` at least `m * 32 * 4` bytes each).
    #[expect(
        clippy::too_many_arguments,
        reason = "ergonomic universal primitive launcher with tensors, scratch, dims, and event sync"
    )]
    pub fn gpu_argmax_f16_2stage<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        logits: u64,
        out_token_ids: u64,
        draft_vocab_map: Option<u64>,
        scratch_vals: u64,
        scratch_idxs: u64,
        m: i32,
        vocab: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=16).contains(&m) && vocab >= 32_768 && (vocab % 64) == 0 && logits.is_multiple_of(64),
            "gpu_argmax_f16_2stage requires 1<=m<=16, vocab>=32768 && %64==0, 64B logits (got m={m}, vocab={vocab})"
        );
        let (log_b, sc_b, out_b) = (
            bytes_2d_i32(m, vocab, 2),
            bytes_2d_i32(m, 32, 4),
            bytes_i32(m, 4),
        );
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::GpuArgmaxF16Stage1, 2d((16, 1), (32, m as u32)),
            [r_ptr: (logits, log_b), i32: vocab, w_ptr: (scratch_vals, sc_b), w_ptr: (scratch_idxs, sc_b)],
            None, wait
        )?;
        sink.append_barrier()?;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::GpuArgmaxF16Stage2, 1d(16, 1),
            [i32: m, r_ptr: (scratch_vals, sc_b), r_ptr: (scratch_idxs, sc_b), i32: vocab,
             w_ptr: (out_token_ids, out_b), r_opt: draft_vocab_map],
            signal, &[]
        )
    }

    /// Launch single-stage ESIMD FP32 argmax (`vocab >= 1`, 64B-aligned `logits`, `vocab % 16 == 0` when `m > 1`).
    #[expect(
        clippy::too_many_arguments,
        reason = "ergonomic universal primitive launcher with tensors, dims, and event sync"
    )]
    pub fn gpu_argmax_f32_single<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        logits: u64,
        out_token_ids: u64,
        draft_vocab_map: Option<u64>,
        m: i32,
        vocab: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && vocab > 0 && logits.is_multiple_of(64) && (m == 1 || (vocab % 16) == 0),
            "gpu_argmax_f32_single requires m>0, vocab>0, 64B logits (and vocab%16==0 for m>1) (got m={m}, vocab={vocab})"
        );
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::GpuArgmaxF32Single, 2d((64, 1), (1, m as u32)),
            [r_ptr: (logits, bytes_2d_i32(m, vocab, 4)), i32: vocab,
             w_ptr: (out_token_ids, bytes_i32(m, 4)), r_opt: draft_vocab_map],
            signal, wait
        )
    }

    /// Launch 2-stage 32-WG ESIMD FP32 argmax (`1 <= m <= 16`, `vocab >= 32768`, 64B-aligned `logits`,
    /// `vocab % 16 == 0` when `m > 1`, `scratch_vals` and `scratch_idxs` at least `m * 32 * 4` bytes each).
    #[expect(
        clippy::too_many_arguments,
        reason = "ergonomic universal primitive launcher with tensors, scratch, dims, and event sync"
    )]
    pub fn gpu_argmax_f32_2stage<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        logits: u64,
        out_token_ids: u64,
        draft_vocab_map: Option<u64>,
        scratch_vals: u64,
        scratch_idxs: u64,
        m: i32,
        vocab: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=16).contains(&m)
                && vocab >= 32_768
                && logits.is_multiple_of(64)
                && (m == 1 || (vocab % 16) == 0),
            "gpu_argmax_f32_2stage requires 1<=m<=16, vocab>=32768, 64B logits (and vocab%16==0 for m>1) (got m={m}, vocab={vocab})"
        );
        let (log_b, sc_b, out_b) = (
            bytes_2d_i32(m, vocab, 4),
            bytes_2d_i32(m, 32, 4),
            bytes_i32(m, 4),
        );
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::GpuArgmaxF32Stage1, 2d((16, 1), (32, m as u32)),
            [r_ptr: (logits, log_b), i32: vocab, w_ptr: (scratch_vals, sc_b), w_ptr: (scratch_idxs, sc_b)],
            None, wait
        )?;
        sink.append_barrier()?;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::GpuArgmaxF32Stage2, 1d(16, 1),
            [i32: m, r_ptr: (scratch_vals, sc_b), r_ptr: (scratch_idxs, sc_b), i32: vocab,
             w_ptr: (out_token_ids, out_b), r_opt: draft_vocab_map],
            signal, &[]
        )
    }

    /// Launch 2-stage 32-WG ESIMD FP32 argmax + exact top-1 softmax probability readout.
    ///
    /// Stage 1 partitions `[0..vocab)` across 32 workgroups (32 threads/WG) computing per-WG
    /// `(max_logit, argmax_id, online_exp_sum)`. Stage 2 merges the 32 partials into `[m]`
    /// [`crate::ArgmaxTop1ProbResult`] records with deterministic lowest-index tie-breaking.
    pub fn gpu_argmax_top1_prob_f32<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &GpuArgmaxTop1ProbParams,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=16).contains(&p.m)
                && p.vocab >= 1
                && p.logits != 0
                && p.logits.is_multiple_of(64)
                && (p.m == 1 || (p.vocab % 16) == 0)
                && p.scratch_vals != 0
                && p.scratch_vals.is_multiple_of(64)
                && p.scratch_idxs != 0
                && p.scratch_idxs.is_multiple_of(64)
                && p.scratch_sums != 0
                && p.scratch_sums.is_multiple_of(64)
                && p.out_results != 0
                && p.out_results.is_multiple_of(16),
            "gpu_argmax_top1_prob_f32 requires 1<=m<=16, vocab>=1, 64B logits/scratch, 16B out_results (and vocab%16==0 for m>1) (got m={}, vocab={})",
            p.m,
            p.vocab
        );
        let sc_b = bytes_2d_i32(p.m, 32, 4);
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::GpuArgmaxTop1ProbF32Stage1,
            2d((32, 1), (32, p.m as u32)),
            [pod_struct_raw: p,
             acc_r: (p.logits, bytes_2d_i32(p.m, p.vocab, 4), "logits"),
             acc_w: (p.scratch_vals, sc_b, "scratch_vals"),
             acc_w: (p.scratch_idxs, sc_b, "scratch_idxs"),
             acc_w: (p.scratch_sums, sc_b, "scratch_sums")],
            None, wait
        )?;
        sink.append_barrier()?;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::GpuArgmaxTop1ProbF32Stage2,
            1d(16, 1),
            [pod_struct_raw: p,
             acc_r: (p.scratch_vals, sc_b, "scratch_vals"),
             acc_r: (p.scratch_idxs, sc_b, "scratch_idxs"),
             acc_r: (p.scratch_sums, sc_b, "scratch_sums"),
             acc_w: (p.out_results, bytes_i32(p.m, ArgmaxTop1ProbResult::BYTE_SIZE as u64), "out_results")],
            signal, &[]
        )
    }

    /// Launch ESIMD Top-64 FP16 logit extraction (`d_topk_vals[m, 64]`, `d_topk_ids[m, 64]`)
    /// with optional GPU-fused bitmask filtering (`bitmask = Some((mask_u32_ptr, row_stride_u32))`).
    #[expect(
        clippy::too_many_arguments,
        reason = "ergonomic universal primitive launcher with tensors, optional bitmask, dims, and event sync"
    )]
    pub fn gpu_topk64_logits_f16<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        d_logits_f16: u64,
        d_topk_vals: u64,
        d_topk_ids: u64,
        m: i32,
        vocab: i32,
        bitmask: Option<(u64, i32)>,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=16).contains(&m) && vocab >= 64 && (vocab % 64) == 0,
            "gpu_topk64_logits_f16 requires 1<=m<=16, vocab>=64 && %64==0 (got m={m}, vocab={vocab})"
        );
        let (mask_ptr, mask_stride, mask_b) =
            validate_topk64_bitmask("gpu_topk64_logits_f16", m, vocab, bitmask)?;
        let tk_b = bytes_2d_i32(m, 64, 4);
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::GpuTopk64LogitsF16, 2d((64, 1), (1, m as u32)),
            [r_ptr: (d_logits_f16, bytes_2d_i32(m, vocab, 2)), i32: vocab,
             w_ptr: (d_topk_vals, tk_b), w_ptr: (d_topk_ids, tk_b),
             r_opt: (mask_ptr, mask_b), i32: mask_stride],
            signal, wait
        )
    }

    /// Launch ESIMD Top-64 FP32 logit extraction (`d_topk_vals[m, 64]`, `d_topk_ids[m, 64]`)
    /// with optional GPU-fused bitmask filtering (`bitmask = Some((mask_u32_ptr, row_stride_u32))`).
    #[expect(
        clippy::too_many_arguments,
        reason = "ergonomic universal primitive launcher matching gpu_topk64_logits_f16"
    )]
    pub fn gpu_topk64_logits_f32<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        d_logits_f32: u64,
        d_topk_vals: u64,
        d_topk_ids: u64,
        m: i32,
        vocab: i32,
        bitmask: Option<(u64, i32)>,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=16).contains(&m) && vocab >= 64,
            "gpu_topk64_logits_f32 requires 1<=m<=16, vocab>=64 (got m={m}, vocab={vocab})"
        );
        let (mask_ptr, mask_stride, mask_b) =
            validate_topk64_bitmask("gpu_topk64_logits_f32", m, vocab, bitmask)?;
        let tk_b = bytes_2d_i32(m, 64, 4);
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::GpuTopk64LogitsF32, 2d((64, 1), (1, m as u32)),
            [r_ptr: (d_logits_f32, bytes_2d_i32(m, vocab, 4)), i32: vocab,
             w_ptr: (d_topk_vals, tk_b), w_ptr: (d_topk_ids, tk_b),
             r_opt: (mask_ptr, mask_b), i32: mask_stride],
            signal, wait
        )
    }

    /// Convert FP16 logits/vectors `[n_elems]` to FP32 `[n_elems]`.
    pub fn f16_to_f32<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        src: u64,
        dst: u64,
        n_elems: u64,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        if n_elems == 0 {
            return Ok(());
        }
        let (src_b, dst_b) = (n_elems.saturating_mul(2), n_elems.saturating_mul(4));
        if n_elems.is_multiple_of(8) {
            let n_vec = n_elems / 8;
            let num_wgs = check_grid_u32("f16_to_f32", n_vec.div_ceil(256))?;
            return dispatch_kernel!(
                self.0, sink, hot: HotKernel::F16ToF32Vec8, 1d(256, num_wgs),
                [u64: n_vec, w_ptr: (dst, dst_b), r_ptr: (src, src_b)],
                signal, wait
            );
        }
        let num_wgs = check_grid_u32("f16_to_f32", n_elems)?;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::F16ToF32Scalar, 1d(1, num_wgs),
            [w_ptr: (dst, dst_b), r_ptr: (src, src_b)],
            signal, wait
        )
    }

    /// Capture `residual[m, hidden]` into `aux_hidden[tok, aux_slot, :]` (`hidden % 128 == 0`).
    #[expect(
        clippy::too_many_arguments,
        reason = "thin Level Zero kernel dispatch wrapper mirroring aux-capture ABI"
    )]
    pub fn capture_aux_slice<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        residual: u64,
        aux_hidden: u64,
        m: i32,
        hidden: i32,
        num_aux: i32,
        aux_slot: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && hidden > 0 && (hidden % 128) == 0 && num_aux > 0 && (0..num_aux).contains(&aux_slot),
            "capture_aux_slice invalid dims: m={m}, hidden={hidden}, num_aux={num_aux}, aux_slot={aux_slot}"
        );
        let chunks = hidden / 128;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::CaptureAuxSlice,
            2d((8, 1), (ceil_div(chunks, 8) as u32, m as u32)),
            [i32: chunks, i32: hidden, i32: num_aux, i32: aux_slot,
             r_ptr: (residual, bytes_2d_i32(m, hidden, 2)), w_ptr: aux_hidden],
            signal, wait
        )
    }

    /// EAGLE-3 fused dual RMSNorm (`embed` + `h_state` -> `[m, 2*hidden]`) + optional residual select.
    pub fn eagle3_dual_rmsnorm_concat<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &Eagle3DualRmsnormConcatParams,
        m: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let hidden = p.hidden;
        ensure_l0_arg!(
            m > 0 && hidden > 0 && (hidden % 32) == 0,
            "eagle3_dual_rmsnorm_concat invalid dims: m={m}, hidden={hidden}"
        );
        let (threads, chunks, hot) = if (hidden % 64) == 0 && hidden <= 8192 {
            let (t, idx) = match hidden {
                ..=1024 => (16, 0),
                1025..=2048 => (32, 1),
                2049..=4096 => (64, 2),
                _ => (64, 3),
            };
            (
                t,
                hidden / 64,
                HotKernel::Eagle3DualRmsnormConcatFast { idx },
            )
        } else {
            (32, hidden / 32, HotKernel::Eagle3DualRmsnormConcatGeneric)
        };
        let params = Eagle3DualRmsnormConcatParams {
            chunks,
            inv_hidden: 1.0f32 / (hidden as f32),
            norm_before_residual: u32::from(p.norm_before_residual != 0),
            pad: 0,
            ..*p
        };
        dispatch_pod!(
            self.0, sink, hot: hot,
            3d(GroupSize::d1(threads), GroupCount::new(1, 2, m as u32)), &params, signal, wait
        )
    }

    /// Dispatch 4-stream Hyper-Connections input aggregation (`hc_count == 4`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors flat HC-4 input-mix kernel launch operands"
    )]
    pub fn hc_input_mix<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x_hc: u64,
        h_pre: u64,
        x_in: u64,
        hidden: i32,
        m: i32,
        h_res: Option<u64>,
        x_hc_out: Option<u64>,
    ) -> L0Result<()> {
        check_hc_dims("hc_input_mix", hidden, m)?;
        let (nc, hr) = (hidden / 32, h_res.is_some() && x_hc_out.is_some());
        let (l, g) = chunk_grid(nc, 16, m);
        let (hc_b, h_b) = (bytes_2d_i32(m, 4 * hidden, 2), bytes_2d_i32(m, hidden, 2));
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::HcInputMix, 2d(l, g),
            [i32: nc, i32: hidden, r_ptr: (x_hc, hc_b), r_ptr: h_pre, w_ptr: (x_in, h_b),
             bool: hr, r_opt: h_res, w_opt: (x_hc_out, hc_b)]
        )
    }

    /// Dispatch 4-stream Hyper-Connections block residual injection (`hc_count == 4`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors flat HC-4 block-inject kernel launch operands"
    )]
    pub fn hc_block_inject<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x_hc: u64,
        block_out: u64,
        h_post: u64,
        x_hc_out: u64,
        hidden: i32,
        m: i32,
        h_res: Option<u64>,
    ) -> L0Result<()> {
        check_hc_dims("hc_block_inject", hidden, m)?;
        let nc = hidden / 32;
        let (l, g) = chunk_grid(nc, 16, m);
        let (hc_b, h_b) = (bytes_2d_i32(m, 4 * hidden, 2), bytes_2d_i32(m, hidden, 2));
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::HcBlockInject, 2d(l, g),
            [i32: nc, i32: hidden, r_ptr: (block_out, h_b), r_ptr: h_post,
             r_ptr: (x_hc, hc_b), w_ptr: (x_hc_out, hc_b), bool: h_res.is_some(), r_opt: h_res]
        )
    }

    /// Fused single-pass dual block + optional residual HC-4 injection.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors flat dual-block HC-4 inject kernel launch operands"
    )]
    pub fn hc_dual_block_inject_with_residual<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x_hc: u64,
        out_a: u64,
        h_post_a: u64,
        out_b: Option<u64>,
        h_post_b: Option<u64>,
        x_hc_out: u64,
        hidden: i32,
        m: i32,
        y_cpu: Option<u64>,
    ) -> L0Result<()> {
        check_hc_dims("hc_dual_block_inject_with_residual", hidden, m)?;
        ensure_l0_arg!(
            out_b.is_some() == h_post_b.is_some(),
            "hc_dual_block_inject_with_residual invalid b"
        );
        let chunk64 = (hidden % 64) == 0;
        let (chunk, local) = if chunk64 { (64, 8) } else { (32, 16) };
        let nc = hidden / chunk;
        let (l, g) = chunk_grid(nc, local, m);
        let (hc_b, h_b) = (bytes_2d_i32(m, 4 * hidden, 2), bytes_2d_i32(m, hidden, 2));
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::HcDualBlockInject { chunk64 }, 2d(l, g),
            [i32: nc, i32: hidden, r_ptr: (out_a, h_b), r_opt: (y_cpu, h_b),
             r_ptr: h_post_a, r_ptr: (x_hc, hc_b), w_ptr: (x_hc_out, hc_b),
             r_opt: (out_b, h_b), r_opt: h_post_b]
        )
    }

    /// Fused Dynamic HC-4 4-stream RMSNorm + optional FP16 `inject_w` post-scale.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors flat Dynamic HC-4 RMSNorm kernel launch operands"
    )]
    pub fn dhc_4stream_rmsnorm_inject_post<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x_hc: u64,
        hc_norm_w: u64,
        inject_w_f16: Option<u64>,
        out_normed: u64,
        out_post: Option<u64>,
        hidden: i32,
        eps: f32,
        m: i32,
    ) -> L0Result<()> {
        check_hc_dims("dhc_4stream_rmsnorm_inject_post", hidden, m)?;
        let hp = inject_w_f16.is_some() && out_post.is_some();
        let hc_b = bytes_2d_i32(m, 4 * hidden, 2);
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Dhc4StreamRmsnormInjectPost, 2d((32, 1), (1, m as u32)),
            [i32: hidden, r_ptr: (x_hc, hc_b), r_ptr: (hc_norm_w, bytes_i32(4 * hidden, 4)),
             w_ptr: (out_normed, hc_b), f32: 1.0 / (hidden as f32),
             f32: eps, i32: 4 * hidden, bool: hp, r_opt: inject_w_f16, w_opt: (out_post, bytes_i32(m, 16))]
        )
    }

    /// Apply `SiLU(0.25 * x)` and zero-pad `[m, lowrank]` to `[m, up_k_pad]`.
    pub fn dhc_silu_pad<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        hc_mid: u64,
        hc_mid_pad: u64,
        lowrank: i32,
        up_k_pad: i32,
        m: i32,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            lowrank >= 0 && up_k_pad > 0 && lowrank <= up_k_pad && (up_k_pad % 16) == 0 && m > 0,
            "dhc_silu_pad invalid dims: lowrank={lowrank}, up_k_pad={up_k_pad}, m={m}"
        );
        let nc = up_k_pad / 16;
        let (l, g) = chunk_grid(nc, nc.min(16), m);
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::DhcSiluPad, 2d(l, g),
            [i32: nc, r_ptr: (hc_mid, bytes_2d_i32(m, lowrank.max(1), 2)), i32: lowrank,
             w_ptr: (hc_mid_pad, bytes_2d_i32(m, up_k_pad, 2)), i32: up_k_pad]
        )
    }

    /// Fuse 4 dynamic-HC streams via `0.25 * sum_s(sigmoid(gate[s]) * normed[s])`.
    pub fn dhc_gated_mix<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        hc_gate: u64,
        hc_normed: u64,
        out_mixed: u64,
        hidden: i32,
        m: i32,
    ) -> L0Result<()> {
        check_hc_dims("dhc_gated_mix", hidden, m)?;
        let nc = hidden / 32;
        let (l, g) = chunk_grid(nc, 16, m);
        let hc_b = bytes_2d_i32(m, 4 * hidden, 2);
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::DhcGatedMix, 2d(l, g),
            [i32: nc, i32: hidden, r_ptr: (hc_gate, hc_b), r_ptr: (hc_normed, hc_b),
             w_ptr: (out_mixed, bytes_2d_i32(m, hidden, 2))]
        )
    }

    /// Real Layer-1 PLE gate + grouped RMSNorm + dilated-3 Conv1D + HC residual add.
    pub fn real_ple_gate_conv_add<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &RealPleGateConvAddParams,
        pos: i32,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            p.hidden > 0 && (p.hidden % 32) == 0 && pos >= 0,
            "real_ple_gate_conv_add invalid dims: hidden={}, pos={pos}",
            p.hidden
        );
        let sl = |d: i32| if pos >= d { (pos - d) % 10 } else { -1 };
        let params = RealPleGateConvAddParams {
            hc_h: 4u64 * (p.hidden as u64),
            slot_cur: pos % 10,
            slot_m3: sl(3),
            slot_m6: sl(6),
            slot_m9: sl(9),
            inv_h: 1.0 / (p.hidden as f32),
            pad: 0,
            ..*p
        };
        dispatch_pod!(self.0, sink, hot: HotKernel::RealPleGateConvAdd, 2d((16, 1), (1, 4)), &params)
    }
}

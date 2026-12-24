//! Dynamic Hyper-Connections (DHC4), RMSNorm, residual add, embedding, argmax, and TopK64 launchers.

use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::memory::typed_buf::{DevBufMut, DevBufRef};
use crate::module::{GroupCount, GroupSize};
use crate::ops_common::{ceil_div, check_grid_u32};
use crate::{define_args, define_kernel_facade, dispatch_kernel, ensure_l0_arg};

/// Weight quantization format for Dynamic Hyper-Connections (`dhc4_fused_*`) projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DhcWeightFormat {
    /// `W4A16_G128` 4-bit group-128 weights.
    W4A16,
    /// `Q8_0_G128` 8-bit group-128 weights.
    Q8_0,
}

define_args! {
    /// Typed launch arguments for [`MiscKernels::dhc4_fused_norm_down_silu`].
    pub struct DhcNormDownSiluArgs {
        "Weight quantization format (`W4A16_G128` or `Q8_0_G128`)." format: DhcWeightFormat,
        "Input 4-stream hidden state `[m, 4, hidden]` (FP16)." x_hc: u64,
        "4-stream RMSNorm weights `[4, hidden]` (FP32)." hc_norm_w: u64,
        "Optional post-block injection weights `[4, 4, hidden]` (FP16)." inject_w_f16: Option<u64>,
        "Down-projection quantized weights." down_w: u64,
        "Down-projection FP16 group scales." down_s: u64,
        "Output normalized 4-stream state `[m, 4, hidden]` (FP16)." out_normed: u64,
        "Output SiLU-activated zero-padded bottleneck `[m, up_k_pad]` (FP16)." out_mid_pad: u64,
        "Optional output post-injection weights `[m, 4]` (FP32)." out_post: Option<u64>,
        "Model hidden dimension (`hidden % 32 == 0`)." hidden: i32,
        "Bottleneck low-rank dimension (`lowrank % 16 == 0`)." lowrank: i32,
        "Padded up-projection K dimension (`up_k_pad >= lowrank`, `% 16 == 0`)." up_k_pad: i32,
        "RMSNorm epsilon." eps: f32,
        "Batch size (`1..=8`)." m: i32,
        "Optional fused previous block output `[m, hidden]` (FP16)." prev_block_out: Option<u64>,
        "Optional fused previous `h_post` weights `[m, 4]` (FP32)." prev_h_post: Option<u64>,
        "Optional output buffer for fused injected `x_hc` `[m, 4, hidden]` (FP16)." x_hc_injected_out: Option<u64>,
    }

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

    /// Typed launch arguments for [`MiscKernels::eagle3_dual_rmsnorm_concat`].
    pub struct DualRmsnormConcatArgs {
        "Input token embeddings `[m, hidden]` (FP16)." embed: u64,
        "Input target hidden states `[m, hidden]` (FP16)." h_state: u64,
        "Embedding RMSNorm weights `[hidden]` (FP32)." input_ln_w: u64,
        "Hidden-state RMSNorm weights `[hidden]` (FP32)." hidden_ln_w: u64,
        "Concatenated QKV input output `[m, 2 * hidden]` (FP16)." qkv_in_2h: u64,
        "Optional selected residual output `[m, hidden]` (FP16)." residual_out: Option<u64>,
        "Token count (`m > 0`)." m: i32,
        "Hidden dimension (`hidden > 0 && hidden % 32 == 0`)." hidden: i32,
        "RMSNorm epsilon." eps: f32,
        "Select normalized hidden state before residual when `true`." norm_before_residual: bool,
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
        p: &DhcNormDownSiluArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let (m, hidden, lowrank, up_k_pad) = (p.m, p.hidden, p.lowrank, p.up_k_pad);
        ensure_l0_arg!(
            (1..=8).contains(&m) && hidden > 0 && (hidden % 32) == 0
                && lowrank > 0 && (lowrank % 16) == 0 && up_k_pad >= lowrank && (up_k_pad % 16) == 0,
            "dhc4_fused_norm_down_silu invalid args: m={m}, hidden={hidden}, lowrank={lowrank}, up_k_pad={up_k_pad}"
        );
        let st = if (hidden % 1280) == 0 { 10 } else { 8 };
        let (m_idx, st10) = ((m - 1) as usize, st == 10);
        let key = if p.format == DhcWeightFormat::Q8_0 {
            HotKernel::Dhc4Q8FusedNormDownSilu { m_idx, st10 }
        } else {
            HotKernel::Dhc4FusedNormDownSilu { m_idx, st10 }
        };
        let (hc_h, num_down_tiles) = (4 * hidden, lowrank / 16);
        let do_inject = p.inject_w_f16.is_some() && p.out_post.is_some();
        let has_prev = p.prev_block_out.is_some() && p.prev_h_post.is_some();
        let write_prev = has_prev && p.x_hc_injected_out.is_some();
        let role2_wgs = if m == 1 && do_inject { 4 } else { m };
        let params = crate::pack::pod_abi::Dhc4NormDownSiluParams {
            x_hc: p.x_hc,
            hc_norm_w: p.hc_norm_w,
            inject_w_f16: p.inject_w_f16.unwrap_or(0),
            down_w: p.down_w,
            down_s: p.down_s,
            out_normed: p.out_normed,
            out_mid_pad: p.out_mid_pad,
            out_post: p.out_post.unwrap_or(0),
            prev_block_out: p.prev_block_out.unwrap_or(0),
            prev_h_post: p.prev_h_post.unwrap_or(0),
            x_hc_injected_out: p.x_hc_injected_out.unwrap_or(0),
            hidden,
            num_down_tiles,
            up_k_pad,
            lowrank,
            hc_h,
            num_k_groups: hc_h / 128,
            has_prev: u32::from(has_prev),
            write_prev: u32::from(write_prev),
            do_inject: u32::from(do_inject),
            inv_h: 1.0f32 / (hidden as f32),
            eps: p.eps,
            pad: 0,
        };
        dispatch_kernel!(
            self.0, sink, hot: key, 1d((4 * st) as u32, (num_down_tiles + role2_wgs) as u32),
            [pod: &params.to_le_bytes()],
            signal, wait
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
        let (split_k, sk_idx) = if (num_k_groups % 3) == 0 {
            (3, 2)
        } else if m <= 4 && (num_k_groups % 2) == 0 {
            (2, 1)
        } else {
            (1, 0)
        };
        let m_idx = (m - 1) as usize;
        let key = if p.format == DhcWeightFormat::Q8_0 {
            HotKernel::Dhc4Q8FusedUpGatedMix { m_idx, sk_idx }
        } else {
            HotKernel::Dhc4FusedUpGatedMix { m_idx, sk_idx }
        };
        let wg_h_tiles = if split_k == 1 || (m == 1 && split_k == 2) {
            2
        } else {
            1
        };
        let num_h_tiles = hidden / 16;
        dispatch_kernel!(
            self.0, sink, hot: key, 1d((wg_h_tiles * 4 * split_k) as u32, (num_h_tiles / wg_h_tiles) as u32),
            [
                i32: num_h_tiles, i32: num_k_groups, i32: hidden,
                if m == 1 => { ptr: p.mid_pad, ptr: p.up_w },
                if m != 1 => { ptr: p.up_w, ptr: p.mid_pad, i32: up_k_pad },
                ptr: p.up_s, ptr: p.hc_normed, ptr: p.out_mixed,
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
        let k1 = DhcNormDownSiluArgs {
            format: p.format,
            x_hc: p.x_hc,
            hc_norm_w: p.hc_norm_w,
            inject_w_f16: p.inject_w_f16,
            down_w: p.down_w,
            down_s: p.down_s,
            out_normed: p.hc_normed_scratch,
            out_mid_pad: p.hc_mid_pad_scratch,
            out_post: p.out_post,
            hidden: p.hidden,
            lowrank: p.lowrank,
            up_k_pad: p.up_k_pad,
            eps: p.eps,
            m: p.m,
            prev_block_out: p.prev_block_out,
            prev_h_post: p.prev_h_post,
            x_hc_injected_out: p.x_hc_injected_out,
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
        self.dhc4_fused_norm_down_silu(sink, &k1, None, wait)?;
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
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::GpuArgmaxF16Stage1, 2d((16, 1), (32, m as u32)),
            [ptr: logits, i32: vocab, ptr: scratch_vals, ptr: scratch_idxs],
            None, wait
        )?;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::GpuArgmaxF16Stage2, 1d(16, 1),
            [i32: m, ptr: scratch_vals, ptr: scratch_idxs, i32: vocab, ptr: out_token_ids, opt: draft_vocab_map],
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
            [ptr: logits, i32: vocab, ptr: out_token_ids, opt: draft_vocab_map],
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
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::GpuArgmaxF32Stage1, 2d((16, 1), (32, m as u32)),
            [ptr: logits, i32: vocab, ptr: scratch_vals, ptr: scratch_idxs],
            None, wait
        )?;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::GpuArgmaxF32Stage2, 1d(16, 1),
            [i32: m, ptr: scratch_vals, ptr: scratch_idxs, i32: vocab, ptr: out_token_ids, opt: draft_vocab_map],
            signal, &[]
        )
    }

    /// Launch ESIMD Top-64 FP16 logit extraction (`d_topk_vals[m, 64]`, `d_topk_ids[m, 64]`).
    #[expect(
        clippy::too_many_arguments,
        reason = "ergonomic universal primitive launcher with tensors, dims, and event sync"
    )]
    pub fn gpu_topk64_logits_f16<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        d_logits_f16: u64,
        d_topk_vals: u64,
        d_topk_ids: u64,
        m: i32,
        vocab: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=16).contains(&m) && vocab >= 64 && (vocab % 64) == 0,
            "gpu_topk64_logits_f16 requires 1<=m<=16, vocab>=64 && %64==0 (got m={m}, vocab={vocab})"
        );
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::GpuTopk64LogitsF16, 2d((64, 1), (1, m as u32)),
            [ptr: d_logits_f16, i32: vocab, ptr: d_topk_vals, ptr: d_topk_ids],
            signal, wait
        )
    }

    /// Launch ESIMD Top-64 FP32 logit extraction (`d_topk_vals[m, 64]`, `d_topk_ids[m, 64]`).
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
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=16).contains(&m) && vocab >= 64,
            "gpu_topk64_logits_f32 requires 1<=m<=16, vocab>=64 (got m={m}, vocab={vocab})"
        );
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::GpuTopk64LogitsF32, 2d((64, 1), (1, m as u32)),
            [ptr: d_logits_f32, i32: vocab, ptr: d_topk_vals, ptr: d_topk_ids],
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
        if n_elems.is_multiple_of(8) {
            let n_vec = n_elems / 8;
            let num_wgs = check_grid_u32("f16_to_f32", n_vec.div_ceil(256))?;
            return dispatch_kernel!(
                self.0, sink, hot: HotKernel::F16ToF32Vec8, 1d(256, num_wgs),
                [u64: n_vec, ptr: dst, ptr: src],
                signal, wait
            );
        }
        let num_wgs = check_grid_u32("f16_to_f32", n_elems)?;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::F16ToF32Scalar, 1d(1, num_wgs),
            [ptr: dst, ptr: src],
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
            [i32: chunks, i32: hidden, i32: num_aux, i32: aux_slot, ptr: residual, ptr: aux_hidden],
            signal, wait
        )
    }

    /// EAGLE-3 fused dual RMSNorm (`embed` + `h_state` -> `[m, 2*hidden]`) + optional residual select.
    pub fn eagle3_dual_rmsnorm_concat<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        spec: &DualRmsnormConcatArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let (m, hidden) = (spec.m, spec.hidden);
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
        let params = crate::pack::pod_abi::Eagle3DualRmsnormConcatParams {
            h_state: spec.h_state,
            embed: spec.embed,
            hidden_ln_w: spec.hidden_ln_w,
            input_ln_w: spec.input_ln_w,
            qkv_in_2h: spec.qkv_in_2h,
            residual_out: spec.residual_out.unwrap_or(0),
            hidden,
            chunks,
            inv_hidden: 1.0f32 / (hidden as f32),
            eps: spec.eps,
            norm_before_residual: u32::from(spec.norm_before_residual),
            pad: 0,
        };
        dispatch_kernel!(
            self.0, sink, hot: hot,
            3d(GroupSize::d1(threads), GroupCount::new(1, 2, m as u32)),
            [pod: &params.to_le_bytes()],
            signal, wait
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
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::HcInputMix, 2d(l, g),
            [i32: nc, i32: hidden, ptr: x_hc, ptr: h_pre, ptr: x_in, bool: hr, opt: h_res, opt: x_hc_out]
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
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::HcBlockInject, 2d(l, g),
            [i32: nc, i32: hidden, ptr: block_out, ptr: h_post, ptr: x_hc, ptr: x_hc_out,
             bool: h_res.is_some(), opt: h_res]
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
        let (has_res, has_b, chunk64) = (y_cpu.is_some(), out_b.is_some(), (hidden % 64) == 0);
        let (chunk, local) = if chunk64 { (64, 8) } else { (32, 16) };
        let nc = hidden / chunk;
        let (l, g) = chunk_grid(nc, local, m);
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::HcDualBlockInject { chunk64, has_res, has_b }, 2d(l, g),
            [i32: nc, i32: hidden, ptr: out_a,
             if has_res => { opt: y_cpu },
             ptr: h_post_a, ptr: x_hc, ptr: x_hc_out,
             if has_b => { opt: out_b, opt: h_post_b }]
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
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Dhc4StreamRmsnormInjectPost, 2d((32, 1), (1, m as u32)),
            [i32: hidden, ptr: x_hc, ptr: hc_norm_w, ptr: out_normed, f32: 1.0 / (hidden as f32),
             f32: eps, i32: 4 * hidden, bool: hp, opt: inject_w_f16, opt: out_post]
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
            [i32: nc, ptr: hc_mid, i32: lowrank, ptr: hc_mid_pad, i32: up_k_pad]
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
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::DhcGatedMix, 2d(l, g),
            [i32: nc, i32: hidden, ptr: hc_gate, ptr: hc_normed, ptr: out_mixed]
        )
    }

    /// Real Layer-1 PLE gate + grouped RMSNorm + dilated-3 Conv1D + HC residual add.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors flat RealPleGateConvAddParams device kernel operands"
    )]
    pub fn real_ple_gate_conv_add<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        ple_key: u64,
        ple_val: u64,
        x_hc_inout: u64,
        norm_key_w: u64,
        norm_query_w: u64,
        norm_conv_w: u64,
        conv_w: u64,
        conv_hist: u64,
        hidden: i32,
        pos: i32,
        eps: f32,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            hidden > 0 && (hidden % 32) == 0 && pos >= 0,
            "real_ple_gate_conv_add invalid dims: hidden={hidden}, pos={pos}"
        );
        let sl = |d: i32| if pos >= d { (pos - d) % 10 } else { -1 };
        let params = crate::pack::pod_abi::RealPleGateConvAddParams {
            ple_key,
            ple_val,
            x_hc_inout,
            norm_key_w,
            norm_query_w,
            norm_conv_w,
            conv_w,
            conv_hist,
            hc_h: 4u64 * (hidden as u64),
            hidden,
            slot_cur: pos % 10,
            slot_m3: sl(3),
            slot_m6: sl(6),
            slot_m9: sl(9),
            inv_h: 1.0 / (hidden as f32),
            eps,
            pad: 0,
        };
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::RealPleGateConvAdd, 2d((16, 1), (1, 4)),
            [pod: &params.to_le_bytes()]
        )
    }
}

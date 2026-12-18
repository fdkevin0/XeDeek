//! Dynamic Hyper-Connections (DHC4), RMSNorm, residual add, embedding, argmax, and TopK64 launchers.

use crate::catalog::{ComputeSink, KernelCatalog};
use crate::ensure_l0_arg;
use crate::error::{L0Error, L0Result};
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::launch_args;
use crate::unit::KernelUnit;

/// Weight quantization format for Dynamic Hyper-Connections (`dhc4_fused_*`) projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DhcWeightFormat {
    /// `W4A16_G128` 4-bit group-128 weights.
    W4A16,
    /// `Q8_0_G128` 8-bit group-128 weights.
    Q8_0,
}

/// Typed launch arguments for [`MiscKernels::dhc4_fused_norm_down_silu`].
#[derive(Debug, Clone, Copy)]
pub struct DhcNormDownSiluArgs {
    /// Weight quantization format (`W4A16_G128` or `Q8_0_G128`).
    pub format: DhcWeightFormat,
    /// Input 4-stream hidden state `[m, 4, hidden]` (FP16).
    pub x_hc: u64,
    /// 4-stream RMSNorm weights `[4, hidden]` (FP32).
    pub hc_norm_w: u64,
    /// Optional post-block injection weights `[4, 4, hidden]` (FP16).
    pub inject_w_f16: Option<u64>,
    /// Down-projection quantized weights.
    pub down_w: u64,
    /// Down-projection FP16 group scales.
    pub down_s: u64,
    /// Output normalized 4-stream state `[m, 4, hidden]` (FP16).
    pub out_normed: u64,
    /// Output SiLU-activated zero-padded bottleneck `[m, up_k_pad]` (FP16).
    pub out_mid_pad: u64,
    /// Optional output post-injection weights `[m, 4]` (FP32).
    pub out_post: Option<u64>,
    /// Model hidden dimension (`hidden % 32 == 0`).
    pub hidden: i32,
    /// Bottleneck low-rank dimension (`lowrank % 16 == 0`).
    pub lowrank: i32,
    /// Padded up-projection K dimension (`up_k_pad >= lowrank`, `% 16 == 0`).
    pub up_k_pad: i32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Batch size (`1..=8`).
    pub m: i32,
    /// Optional fused previous block output `[m, hidden]` (FP16).
    pub prev_block_out: Option<u64>,
    /// Optional fused previous `h_post` weights `[m, 4]` (FP32).
    pub prev_h_post: Option<u64>,
    /// Optional output buffer for fused injected `x_hc` `[m, 4, hidden]` (FP16).
    pub x_hc_injected_out: Option<u64>,
}

/// Typed launch arguments for [`MiscKernels::dhc4_fused_up_gated_mix`].
#[derive(Debug, Clone, Copy)]
pub struct DhcUpGatedMixArgs {
    /// Weight quantization format (`W4A16_G128` or `Q8_0_G128`).
    pub format: DhcWeightFormat,
    /// Padded SiLU bottleneck `[m, up_k_pad]` (FP16).
    pub mid_pad: u64,
    /// Normalized 4-stream state `[m, 4, hidden]` (FP16).
    pub hc_normed: u64,
    /// Up-projection quantized weights.
    pub up_w: u64,
    /// Up-projection FP16 group scales.
    pub up_s: u64,
    /// Output mixed hidden state `[m, hidden]` (FP16).
    pub out_mixed: u64,
    /// Model hidden dimension (`hidden % 32 == 0`).
    pub hidden: i32,
    /// Padded up-projection K dimension (`up_k_pad % 128 == 0`).
    pub up_k_pad: i32,
    /// Batch size (`1..=8`).
    pub m: i32,
}

/// Typed launch arguments for [`MiscKernels::dhc4_fused_2k`].
#[derive(Debug, Clone, Copy)]
pub struct DhcFused2kArgs {
    /// Weight quantization format (`W4A16_G128` or `Q8_0_G128`).
    pub format: DhcWeightFormat,
    /// Input 4-stream hidden state `[m, 4, hidden]` (FP16).
    pub x_hc: u64,
    /// 4-stream RMSNorm weights `[4, hidden]` (FP32).
    pub hc_norm_w: u64,
    /// Optional post-block injection weights `[4, 4, hidden]` (FP16).
    pub inject_w_f16: Option<u64>,
    /// Down-projection quantized weights.
    pub down_w: u64,
    /// Down-projection FP16 group scales.
    pub down_s: u64,
    /// Up-projection quantized weights.
    pub up_w: u64,
    /// Up-projection FP16 group scales.
    pub up_s: u64,
    /// Scratch buffer for normalized 4-stream state `[m, 4, hidden]` (FP16).
    pub hc_normed_scratch: u64,
    /// Scratch buffer for padded SiLU bottleneck `[m, up_k_pad]` (FP16).
    pub hc_mid_pad_scratch: u64,
    /// Output mixed hidden state `[m, hidden]` (FP16).
    pub out_mixed: u64,
    /// Optional output post-injection weights `[m, 4]` (FP32).
    pub out_post: Option<u64>,
    /// Model hidden dimension (`hidden % 32 == 0`).
    pub hidden: i32,
    /// Bottleneck low-rank dimension (`lowrank % 16 == 0`).
    pub lowrank: i32,
    /// Padded up-projection K dimension (`up_k_pad >= lowrank`, `% 128 == 0`).
    pub up_k_pad: i32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Batch size (`1..=8`).
    pub m: i32,
    /// Optional fused previous block output `[m, hidden]` (FP16).
    pub prev_block_out: Option<u64>,
    /// Optional fused previous `h_post` weights `[m, 4]` (FP32).
    pub prev_h_post: Option<u64>,
    /// Optional output buffer for fused injected `x_hc` `[m, 4, hidden]` (FP16).
    pub x_hc_injected_out: Option<u64>,
}

/// Zero-cost borrowed facade for DHC4, RMSNorm, residual add, embedding, argmax, and TopK64 kernels.
#[derive(Clone, Copy)]
pub struct MiscKernels<'a>(&'a KernelCatalog);

impl<'a> MiscKernels<'a> {
    /// Borrow the miscellaneous compute kernel facade over `catalog`.
    #[inline]
    pub const fn new(catalog: &'a KernelCatalog) -> Self {
        Self(catalog)
    }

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
            (1..=8).contains(&m)
                && hidden > 0
                && (hidden % 32) == 0
                && lowrank > 0
                && (lowrank % 16) == 0
                && up_k_pad >= lowrank
                && (up_k_pad % 16) == 0,
            "dhc4_fused_norm_down_silu invalid args: m={m}, hidden={hidden}, lowrank={lowrank}, up_k_pad={up_k_pad}"
        );
        let is_q8 = p.format == DhcWeightFormat::Q8_0;
        let st = if (hidden % 1280) == 0 { 10 } else { 8 };
        let (m_idx, st10) = ((m - 1) as usize, st == 10);
        let hot = Some(if is_q8 {
            HotKernel::Dhc4Q8FusedNormDownSilu { m_idx, st10 }
        } else {
            HotKernel::Dhc4FusedNormDownSilu { m_idx, st10 }
        });
        let q8 = if is_q8 { "_q8" } else { "" };
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::HcQsaPle, || {
            format!("launch_dhc4{q8}_fused_norm_down_silu_implILi{m}ELi{st}EE")
        })?;
        let (hc_h, num_down_tiles) = (4 * hidden, lowrank / 16);
        let do_inject = p.inject_w_f16.is_some() && p.out_post.is_some();
        let has_prev = p.prev_block_out.is_some() && p.prev_h_post.is_some();
        let write_prev = has_prev && p.x_hc_injected_out.is_some();
        let fast_m2_role2 = m == 2 && do_inject && !has_prev && hidden == st * 256;
        let role2_wgs = if (m == 1 && do_inject) || fast_m2_role2 {
            4
        } else {
            m
        };
        let args = launch_args![
            i32: hidden, i32: num_down_tiles, i32: up_k_pad, i32: lowrank, ptr: p.out_mid_pad,
            ptr: p.x_hc, ptr: p.hc_norm_w, ptr: p.out_normed, bool: has_prev, opt: p.prev_h_post,
            opt: p.prev_block_out, bool: write_prev, bool: do_inject, opt: p.x_hc_injected_out,
            f32: 1.0f32 / (hidden as f32), f32: p.eps, i32: hc_h, opt: p.inject_w_f16,
            opt: p.out_post, i32: hc_h / 128, ptr: p.down_w, ptr: p.down_s,
        ];
        sink.launch_1d(
            kernel,
            (4 * st) as u32,
            (num_down_tiles + role2_wgs) as u32,
            &args,
            signal,
            wait,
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
        let is_q8 = p.format == DhcWeightFormat::Q8_0;
        let num_k_groups = up_k_pad / 128;
        let (split_k, sk_idx) = if (num_k_groups % 3) == 0 {
            (3, 2)
        } else if m <= 2 && (num_k_groups % 2) == 0 {
            (2, 1)
        } else {
            (1, 0)
        };
        let m_idx = (m - 1) as usize;
        let hot = Some(if is_q8 {
            HotKernel::Dhc4Q8FusedUpGatedMix { m_idx, sk_idx }
        } else {
            HotKernel::Dhc4FusedUpGatedMix { m_idx, sk_idx }
        });
        let q8 = if is_q8 { "_q8" } else { "" };
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::HcQsaPle, || {
            format!("launch_dhc4{q8}_fused_up_gated_mix_implILi{m}ELi{split_k}EE")
        })?;
        let wg_h_tiles = if split_k == 1 || (m == 1 && split_k == 2) {
            2
        } else {
            1
        };
        let num_h_tiles = hidden / 16;
        let args = launch_args![
            i32: num_h_tiles, i32: num_k_groups, i32: hidden,
            if m == 1 => { ptr: p.mid_pad, ptr: p.up_w },
            if m != 1 => { ptr: p.up_w, ptr: p.mid_pad, i32: up_k_pad },
            ptr: p.up_s, ptr: p.hc_normed, ptr: p.out_mixed,
        ];
        sink.launch_1d(
            kernel,
            (wg_h_tiles * 4 * split_k) as u32,
            (num_h_tiles / wg_h_tiles) as u32,
            &args,
            signal,
            wait,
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
        self.dhc4_fused_norm_down_silu(
            sink,
            &DhcNormDownSiluArgs {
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
            },
            None,
            wait,
        )?;
        self.dhc4_fused_up_gated_mix(
            sink,
            &DhcUpGatedMixArgs {
                format: p.format,
                mid_pad: p.hc_mid_pad_scratch,
                hc_normed: p.hc_normed_scratch,
                up_w: p.up_w,
                up_s: p.up_s,
                out_mixed: p.out_mixed,
                hidden: p.hidden,
                up_k_pad: p.up_k_pad,
                m: p.m,
            },
            signal,
            &[],
        )
    }

    /// Launch ESIMD RMSNorm (`out[m, hidden] = (x / rms(x)) * weight`).
    pub fn rmsnorm<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x: u64,
        weight: u64,
        out: u64,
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
        if (hidden % 64) == 0 && hidden <= 8192 {
            let (idx, tpr, mc) = match hidden {
                ..=1024 => (0, 16, 1),
                1025..=2048 => (1, 32, 1),
                2049..=4096 => (2, 64, 1),
                _ => (3, 64, 2),
            };
            let kernel = self.0.hot_or_find_esimd(
                Some(HotKernel::RmsnormFast { idx }),
                KernelUnit::NormsRope,
                || format!("launch_rmsnorm_fastILi{tpr}ELi{mc}EE"),
            )?;
            let args = launch_args![
                ptr: x, i32: hidden, ptr: out, i32: hidden / 64, ptr: weight,
                f32: 1.0f32 / (hidden as f32), f32: eps,
            ];
            return sink.launch_2d(kernel, (tpr, 1), (1, m as u32), &args, signal, wait);
        }
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::RmsnormGeneric),
            KernelUnit::NormsRope,
            || "launch_rmsnormERN".to_owned(),
        )?;
        let args =
            launch_args![ptr: x, i32: hidden, ptr: out, i32: hidden / 32, f32: eps, ptr: weight];
        sink.launch_2d(kernel, (32, 1), (1, m as u32), &args, signal, wait)
    }

    /// Launch ESIMD FP16 residual add (`out = a + b`) when `(m * hidden) % 128 == 0`.
    pub fn residual_add_f16<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        a: u64,
        b: u64,
        out: u64,
        m: i32,
        hidden: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let total = (m as usize) * (hidden as usize);
        ensure_l0_arg!(
            total > 0 && total.is_multiple_of(128),
            "residual_add_f16 ESIMD fast path requires (m*hidden)%128==0, got {total}"
        );
        let kernel = self.0.hot_or_find(
            Some(HotKernel::ResidualAddF16),
            KernelUnit::NormsRope,
            |k| {
                k.execution_env().simd_size == 1
                    && k.name().contains("launch_residual_add_f16")
                    && k.name().contains("nd_itemILi1EEEE_")
            },
        )?;
        let chunks = (total / 128) as u64;
        let num_wgs = u32::try_from(chunks.div_ceil(8))
            .map_err(|_| L0Error::InvalidArgument("residual_add_f16 grid overflow".into()))?;
        let args = launch_args![u64: chunks, ptr: a, ptr: b, ptr: out];
        sink.launch_1d(kernel, 8, num_wgs, &args, signal, wait)
    }

    /// Launch FP16 embedding table lookup (`out_dev[m, hidden] = embed_table[token_ids[tok], :]`).
    pub fn embed_lookup<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        embed_table_host_or_dev: u64,
        token_ids_dev: u64,
        out_dev: u64,
        m: i32,
        hidden: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && hidden > 0,
            "embed_lookup requires m>0, hidden>0 (got m={m}, hidden={hidden})"
        );
        let kernel = self.0.hot_or_find(Some(HotKernel::EmbedLookup), KernelUnit::EmbedSample, |k| {
            k.name()
                == "_ZTSZN6xedeek7kernels19launch_embed_lookupERN4sycl3_V15queueEPKNS2_6detail9half_impl4halfEPKiPS7_iiEUlNS2_7nd_itemILi1EEEE_"
        })?;
        let total = (m as u64) * (hidden as u64);
        let num_wgs = u32::try_from(total.div_ceil(256))
            .map_err(|_| L0Error::InvalidArgument("embed_lookup grid overflow".into()))?;
        let args = launch_args![
            u64: total, i32: hidden, ptr: token_ids_dev, ptr: out_dev, ptr: embed_table_host_or_dev,
        ];
        sink.launch_1d(kernel, 256, num_wgs, &args, signal, wait)
    }

    /// Launch single-stage ESIMD FP16 argmax (`vocab >= 64 && vocab % 64 == 0`, 64B-aligned `logits`).
    pub fn gpu_argmax_f16_single<S: ComputeSink + ?Sized>(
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
            m > 0 && vocab >= 64 && (vocab % 64) == 0 && logits.is_multiple_of(64),
            "gpu_argmax_f16_single requires m>0, vocab>=64 && %64==0, 64B logits (got m={m}, vocab={vocab})"
        );
        let kernel = self.0.hot_or_find(
            Some(HotKernel::GpuArgmaxF16Single),
            KernelUnit::EmbedSample,
            |k| {
                k.execution_env().simd_size == 1
                    && k.name().contains("launch_gpu_argmax_f16")
                    && k.name().contains("nd_itemILi2EEEE0_")
            },
        )?;
        let args = launch_args![ptr: logits, i32: vocab, ptr: out_token_ids, opt: draft_vocab_map];
        sink.launch_2d(kernel, (64, 1), (1, m as u32), &args, signal, wait)
    }

    /// Launch 2-stage 32-WG ESIMD FP16 argmax (`1 <= m <= 16`, `vocab >= 32768 && vocab % 64 == 0`,
    /// 64B-aligned `logits`, `scratch_vals` and `scratch_idxs` at least `m * 32 * 4` bytes each).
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
        let k1 = self.0.hot_or_find(
            Some(HotKernel::GpuArgmaxF16Stage1),
            KernelUnit::EmbedSample,
            |k| {
                k.execution_env().simd_size == 1
                    && k.name().contains("launch_gpu_argmax_f16")
                    && k.name().ends_with("nd_itemILi2EEEE_")
            },
        )?;
        let k2 = self.0.hot_or_find(
            Some(HotKernel::GpuArgmaxF16Stage2),
            KernelUnit::EmbedSample,
            |k| {
                k.execution_env().simd_size == 1
                    && k.name().contains("launch_gpu_argmax_f16")
                    && k.name().ends_with("nd_itemILi1EEEE_")
            },
        )?;
        let args1 = launch_args![ptr: logits, i32: vocab, ptr: scratch_vals, ptr: scratch_idxs];
        sink.launch_2d(k1, (16, 1), (32, m as u32), &args1, None, wait)?;
        let args2 = launch_args![
            i32: m, ptr: scratch_vals, ptr: scratch_idxs, i32: vocab, ptr: out_token_ids, opt: draft_vocab_map,
        ];
        sink.launch_1d(k2, 16, 1, &args2, signal, &[])
    }

    /// Launch single-stage ESIMD FP32 argmax (`vocab >= 1`, 64B-aligned `logits`, `vocab % 16 == 0` when `m > 1`).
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
        let kernel = self.0.hot_or_find(
            Some(HotKernel::GpuArgmaxF32Single),
            KernelUnit::EmbedSample,
            |k| {
                k.execution_env().simd_size == 1
                    && k.name().contains("launch_gpu_argmax_f32")
                    && k.name().contains("nd_itemILi2EEEE0_")
            },
        )?;
        let args = launch_args![ptr: logits, i32: vocab, ptr: out_token_ids, opt: draft_vocab_map];
        sink.launch_2d(kernel, (64, 1), (1, m as u32), &args, signal, wait)
    }

    /// Launch 2-stage 32-WG ESIMD FP32 argmax (`1 <= m <= 16`, `vocab >= 32768`, 64B-aligned `logits`,
    /// `vocab % 16 == 0` when `m > 1`, `scratch_vals` and `scratch_idxs` at least `m * 32 * 4` bytes each).
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors flat Level-Zero ESIMD 2-stage argmax ABI"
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
        let k1 = self.0.hot_or_find(
            Some(HotKernel::GpuArgmaxF32Stage1),
            KernelUnit::EmbedSample,
            |k| {
                k.execution_env().simd_size == 1
                    && k.name().contains("launch_gpu_argmax_f32")
                    && k.name().ends_with("nd_itemILi2EEEE_")
            },
        )?;
        let k2 = self.0.hot_or_find(
            Some(HotKernel::GpuArgmaxF32Stage2),
            KernelUnit::EmbedSample,
            |k| {
                k.execution_env().simd_size == 1
                    && k.name().contains("launch_gpu_argmax_f32")
                    && k.name().ends_with("nd_itemILi1EEEE_")
            },
        )?;
        let args1 = launch_args![ptr: logits, i32: vocab, ptr: scratch_vals, ptr: scratch_idxs];
        sink.launch_2d(k1, (16, 1), (32, m as u32), &args1, None, wait)?;
        let args2 = launch_args![
            i32: m, ptr: scratch_vals, ptr: scratch_idxs, i32: vocab, ptr: out_token_ids, opt: draft_vocab_map,
        ];
        sink.launch_1d(k2, 16, 1, &args2, signal, &[])
    }

    /// Launch ESIMD Top-64 FP16 logit extraction (`d_topk_vals[m, 64]`, `d_topk_ids[m, 64]`).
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
        let kernel = self.0.hot_or_find(
            Some(HotKernel::GpuTopk64LogitsF16),
            KernelUnit::Dflash2,
            |k| {
                k.execution_env().simd_size == 1
                    && k.name().contains("launch_gpu_topk64_logits_impl")
                    && k.name().contains("half")
            },
        )?;
        let args = launch_args![ptr: d_logits_f16, i32: vocab, ptr: d_topk_vals, ptr: d_topk_ids];
        sink.launch_2d(kernel, (64, 1), (1, m as u32), &args, signal, wait)
    }
}

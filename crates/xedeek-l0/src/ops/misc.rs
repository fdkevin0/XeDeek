//! Dynamic Hyper-Connections (DHC4), RMSNorm, residual add, embedding, argmax, and TopK64 launchers.

use crate::error::{L0Error, L0Result};
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::module::{GroupCount, GroupSize, LaunchArgs};
use crate::unit::KernelUnit;

use crate::catalog::{ComputeSink, KernelCatalog};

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
    // -----------------------------------------------------------------------
    // 3. Dynamic Hyper-Connections (`dhc4_fused_2k`, `hc_*`) & GDN AB/Q8
    // -----------------------------------------------------------------------

    /// Launch Kernel 1 of `dhc4_fused_2k`: 4-stream RMSNorm + optional inject_post +
    /// W4A16_G128 or Q8_0_G128 down + SiLU(0.25*x) + zero-pad (`m in 1..=8`).
    pub fn dhc4_fused_norm_down_silu<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        params: &DhcNormDownSiluArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let m = params.m;
        let hidden = params.hidden;
        let lowrank = params.lowrank;
        let up_k_pad = params.up_k_pad;
        if m <= 0
            || m > 8
            || hidden <= 0
            || (hidden % 32) != 0
            || lowrank <= 0
            || (lowrank % 16) != 0
            || up_k_pad < lowrank
            || (up_k_pad % 16) != 0
        {
            return Err(L0Error::InvalidArgument(format!(
                "dhc4_fused_norm_down_silu invalid args: m={m}, hidden={hidden}, lowrank={lowrank}, up_k_pad={up_k_pad}"
            )));
        }
        let is_q8 = params.format == DhcWeightFormat::Q8_0;
        let stream_threads = if (hidden % 1280) == 0 { 10 } else { 8 };
        let hot = Some(if is_q8 {
            HotKernel::Dhc4Q8FusedNormDownSilu {
                m_idx: (m - 1) as usize,
                st10: stream_threads == 10,
            }
        } else {
            HotKernel::Dhc4FusedNormDownSilu {
                m_idx: (m - 1) as usize,
                st10: stream_threads == 10,
            }
        });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::HcQsaPle, || {
            if is_q8 {
                format!("launch_dhc4_q8_fused_norm_down_silu_implILi{m}ELi{stream_threads}EE")
            } else {
                format!("launch_dhc4_fused_norm_down_silu_implILi{m}ELi{stream_threads}EE")
            }
        })?;

        let local = (4 * stream_threads) as u32;
        let hc_h = 4 * hidden;
        let num_down_tiles = lowrank / 16;
        let num_k_groups = hc_h / 128;
        let do_inject = params.inject_w_f16.is_some() && params.out_post.is_some();
        let has_prev = params.prev_block_out.is_some() && params.prev_h_post.is_some();
        let write_prev = has_prev && params.x_hc_injected_out.is_some();
        let fast_m2_role2 = m == 2 && do_inject && !has_prev && hidden == stream_threads * 256;
        let role2_wgs = if (m == 1 && do_inject) || fast_m2_role2 {
            4
        } else {
            m
        };
        let total_wgs = (num_down_tiles + role2_wgs) as u32;
        let inv_h = 1.0f32 / (hidden as f32);

        let args = LaunchArgs::new()
            .scalar_i32(hidden)
            .scalar_i32(num_down_tiles)
            .scalar_i32(up_k_pad)
            .scalar_i32(lowrank)
            .device_addr(params.out_mid_pad)
            .device_addr(params.x_hc)
            .device_addr(params.hc_norm_w)
            .device_addr(params.out_normed)
            .scalar_bool(has_prev)
            .device_addr(params.prev_h_post.unwrap_or(0))
            .device_addr(params.prev_block_out.unwrap_or(0))
            .scalar_bool(write_prev)
            .scalar_bool(do_inject)
            .device_addr(params.x_hc_injected_out.unwrap_or(0))
            .scalar_f32(inv_h)
            .scalar_f32(params.eps)
            .scalar_i32(hc_h)
            .device_addr(params.inject_w_f16.unwrap_or(0))
            .device_addr(params.out_post.unwrap_or(0))
            .scalar_i32(num_k_groups)
            .device_addr(params.down_w)
            .device_addr(params.down_s);

        sink.launch_kernel(
            kernel,
            GroupSize::d1(local),
            GroupCount::d1(total_wgs),
            &args,
            signal,
            wait,
        )
    }

    /// Launch Kernel 2 of `dhc4_fused_2k`: W4A16_G128 or Q8_0_G128 up + 4-stream sigmoid gated mix (`m in 1..=8`).
    pub fn dhc4_fused_up_gated_mix<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        params: &DhcUpGatedMixArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let m = params.m;
        let hidden = params.hidden;
        let up_k_pad = params.up_k_pad;
        if m <= 0
            || m > 8
            || hidden <= 0
            || (hidden % 32) != 0
            || up_k_pad <= 0
            || (up_k_pad % 128) != 0
        {
            return Err(L0Error::InvalidArgument(format!(
                "dhc4_fused_up_gated_mix invalid args: m={m}, hidden={hidden}, up_k_pad={up_k_pad}"
            )));
        }
        let is_q8 = params.format == DhcWeightFormat::Q8_0;
        let (split_k, sk_idx) = if ((up_k_pad / 128) % 3) == 0 {
            (3, 2)
        } else if m <= 2 && ((up_k_pad / 128) % 2) == 0 {
            (2, 1)
        } else {
            (1, 0)
        };
        let hot = Some(if is_q8 {
            HotKernel::Dhc4Q8FusedUpGatedMix {
                m_idx: (m - 1) as usize,
                sk_idx,
            }
        } else {
            HotKernel::Dhc4FusedUpGatedMix {
                m_idx: (m - 1) as usize,
                sk_idx,
            }
        });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::HcQsaPle, || {
            if is_q8 {
                format!("launch_dhc4_q8_fused_up_gated_mix_implILi{m}ELi{split_k}EE")
            } else {
                format!("launch_dhc4_fused_up_gated_mix_implILi{m}ELi{split_k}EE")
            }
        })?;

        let wg_h_tiles = if split_k == 1 || (m == 1 && split_k == 2) {
            2
        } else {
            1
        };
        let local = (wg_h_tiles * 4 * split_k) as u32;
        let num_h_tiles = hidden / 16;
        let num_wgs = (num_h_tiles / wg_h_tiles) as u32;
        let num_k_groups = up_k_pad / 128;

        let args = if m == 1 {
            LaunchArgs::new()
                .scalar_i32(num_h_tiles)
                .scalar_i32(num_k_groups)
                .scalar_i32(hidden)
                .device_addr(params.mid_pad)
                .device_addr(params.up_w)
                .device_addr(params.up_s)
                .device_addr(params.hc_normed)
                .device_addr(params.out_mixed)
        } else {
            LaunchArgs::new()
                .scalar_i32(num_h_tiles)
                .scalar_i32(num_k_groups)
                .scalar_i32(hidden)
                .device_addr(params.up_w)
                .device_addr(params.mid_pad)
                .scalar_i32(up_k_pad)
                .device_addr(params.up_s)
                .device_addr(params.hc_normed)
                .device_addr(params.out_mixed)
        };

        sink.launch_kernel(
            kernel,
            GroupSize::d1(local),
            GroupCount::d1(num_wgs),
            &args,
            signal,
            wait,
        )
    }

    /// Launch the fused 2-kernel Dynamic HC-4 pipeline (`dhc4_fused_norm_down_silu` -> `dhc4_fused_up_gated_mix`).
    pub fn dhc4_fused_2k<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        params: &DhcFused2kArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        self.dhc4_fused_norm_down_silu(
            sink,
            &DhcNormDownSiluArgs {
                format: params.format,
                x_hc: params.x_hc,
                hc_norm_w: params.hc_norm_w,
                inject_w_f16: params.inject_w_f16,
                down_w: params.down_w,
                down_s: params.down_s,
                out_normed: params.hc_normed_scratch,
                out_mid_pad: params.hc_mid_pad_scratch,
                out_post: params.out_post,
                hidden: params.hidden,
                lowrank: params.lowrank,
                up_k_pad: params.up_k_pad,
                eps: params.eps,
                m: params.m,
                prev_block_out: params.prev_block_out,
                prev_h_post: params.prev_h_post,
                x_hc_injected_out: params.x_hc_injected_out,
            },
            None,
            wait,
        )?;
        self.dhc4_fused_up_gated_mix(
            sink,
            &DhcUpGatedMixArgs {
                format: params.format,
                mid_pad: params.hc_mid_pad_scratch,
                hc_normed: params.hc_normed_scratch,
                up_w: params.up_w,
                up_s: params.up_s,
                out_mixed: params.out_mixed,
                hidden: params.hidden,
                up_k_pad: params.up_k_pad,
                m: params.m,
            },
            signal,
            &[],
        )
    }

    // -----------------------------------------------------------------------
    // 6. Norms, Residual, Embed, Argmax, TopK64
    // -----------------------------------------------------------------------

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
        if m <= 0 || hidden <= 0 {
            return Err(L0Error::InvalidArgument(format!(
                "rmsnorm requires m>0, hidden>0 (got m={m}, hidden={hidden})"
            )));
        }
        if (hidden % 64) == 0 && hidden <= 8192 {
            let (idx, threads_per_row, max_chunks) = if hidden <= 1024 {
                (0, 16, 1)
            } else if hidden <= 2048 {
                (1, 32, 1)
            } else if hidden <= 4096 {
                (2, 64, 1)
            } else {
                (3, 64, 2)
            };
            let kernel = self.0.hot_or_find_esimd(
                Some(HotKernel::RmsnormFast { idx }),
                KernelUnit::NormsRope,
                || format!("launch_rmsnorm_fastILi{threads_per_row}ELi{max_chunks}EE"),
            )?;
            let chunks = hidden / 64;
            let inv_hidden = 1.0f32 / (hidden as f32);
            let args = LaunchArgs::new()
                .device_addr(x)
                .scalar_i32(hidden)
                .device_addr(out)
                .scalar_i32(chunks)
                .device_addr(weight)
                .scalar_f32(inv_hidden)
                .scalar_f32(eps);
            return sink.launch_kernel(
                kernel,
                GroupSize::new(threads_per_row as u32, 1, 1),
                GroupCount::new(1, m as u32, 1),
                &args,
                signal,
                wait,
            );
        }

        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::RmsnormGeneric),
            KernelUnit::NormsRope,
            || "launch_rmsnormERN".to_owned(),
        )?;
        let chunks = hidden / 32;
        let args = LaunchArgs::new()
            .device_addr(x)
            .scalar_i32(hidden)
            .device_addr(out)
            .scalar_i32(chunks)
            .scalar_f32(eps)
            .device_addr(weight);
        sink.launch_kernel(
            kernel,
            GroupSize::new(32, 1, 1),
            GroupCount::new(1, m as u32, 1),
            &args,
            signal,
            wait,
        )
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
        if total == 0 || !total.is_multiple_of(128) {
            return Err(L0Error::InvalidArgument(format!(
                "residual_add_f16 ESIMD fast path requires (m*hidden)%128==0, got {total}"
            )));
        }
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
        const LOCAL: u32 = 8;
        let num_wgs = u32::try_from(chunks.div_ceil(u64::from(LOCAL)))
            .map_err(|_| L0Error::InvalidArgument("residual_add_f16 grid overflow".into()))?;
        let args = LaunchArgs::new()
            .scalar_u64(chunks)
            .device_addr(a)
            .device_addr(b)
            .device_addr(out);
        sink.launch_kernel(
            kernel,
            GroupSize::d1(LOCAL),
            GroupCount::d1(num_wgs),
            &args,
            signal,
            wait,
        )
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
        if m <= 0 || hidden <= 0 {
            return Err(L0Error::InvalidArgument(format!(
                "embed_lookup requires m>0, hidden>0 (got m={m}, hidden={hidden})"
            )));
        }
        let kernel = self.0.hot_or_find(Some(HotKernel::EmbedLookup), KernelUnit::EmbedSample, |k| {
            k.name()
                == "_ZTSZN6xedeek7kernels19launch_embed_lookupERN4sycl3_V15queueEPKNS2_6detail9half_impl4halfEPKiPS7_iiEUlNS2_7nd_itemILi1EEEE_"
        })?;
        let total = (m as u64) * (hidden as u64);
        const LOCAL: u32 = 256;
        let num_wgs = u32::try_from(total.div_ceil(u64::from(LOCAL)))
            .map_err(|_| L0Error::InvalidArgument("embed_lookup grid overflow".into()))?;
        let args = LaunchArgs::new()
            .scalar_u64(total)
            .scalar_i32(hidden)
            .device_addr(token_ids_dev)
            .device_addr(out_dev)
            .device_addr(embed_table_host_or_dev);
        sink.launch_kernel(
            kernel,
            GroupSize::d1(LOCAL),
            GroupCount::d1(num_wgs),
            &args,
            signal,
            wait,
        )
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
        if m <= 0 || vocab < 64 || (vocab % 64) != 0 || !logits.is_multiple_of(64) {
            return Err(L0Error::InvalidArgument(format!(
                "gpu_argmax_f16_single requires m>0, vocab>=64 && %64==0, 64B logits (got m={m}, vocab={vocab})"
            )));
        }
        let kernel = self.0.hot_or_find(
            Some(HotKernel::GpuArgmaxF16Single),
            KernelUnit::EmbedSample,
            |k| {
                k.execution_env().simd_size == 1
                    && k.name().contains("launch_gpu_argmax_f16")
                    && k.name().contains("nd_itemILi2EEEE0_")
            },
        )?;
        let args = LaunchArgs::new()
            .device_addr(logits)
            .scalar_i32(vocab)
            .device_addr(out_token_ids)
            .device_addr(draft_vocab_map.unwrap_or(0));
        sink.launch_kernel(
            kernel,
            GroupSize::new(64, 1, 1),
            GroupCount::new(1, m as u32, 1),
            &args,
            signal,
            wait,
        )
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
        if m <= 0 || m > 16 || vocab < 32_768 || (vocab % 64) != 0 || !logits.is_multiple_of(64) {
            return Err(L0Error::InvalidArgument(format!(
                "gpu_argmax_f16_2stage requires 1<=m<=16, vocab>=32768 && %64==0, 64B logits (got m={m}, vocab={vocab})"
            )));
        }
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
        let args1 = LaunchArgs::new()
            .device_addr(logits)
            .scalar_i32(vocab)
            .device_addr(scratch_vals)
            .device_addr(scratch_idxs);
        sink.launch_kernel(
            k1,
            GroupSize::new(16, 1, 1),
            GroupCount::new(32, m as u32, 1),
            &args1,
            None,
            wait,
        )?;
        let args2 = LaunchArgs::new()
            .scalar_i32(m)
            .device_addr(scratch_vals)
            .device_addr(scratch_idxs)
            .scalar_i32(vocab)
            .device_addr(out_token_ids)
            .device_addr(draft_vocab_map.unwrap_or(0));
        sink.launch_kernel(
            k2,
            GroupSize::d1(16),
            GroupCount::d1(1),
            &args2,
            signal,
            &[],
        )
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
        if m <= 0 || m > 16 || vocab < 64 || (vocab % 64) != 0 {
            return Err(L0Error::InvalidArgument(format!(
                "gpu_topk64_logits_f16 requires 1<=m<=16, vocab>=64 && %64==0 (got m={m}, vocab={vocab})"
            )));
        }
        let kernel = self.0.hot_or_find(
            Some(HotKernel::GpuTopk64LogitsF16),
            KernelUnit::Dflash2,
            |k| {
                k.execution_env().simd_size == 1
                    && k.name().contains("launch_gpu_topk64_logits_impl")
                    && k.name().contains("half")
            },
        )?;
        let args = LaunchArgs::new()
            .device_addr(d_logits_f16)
            .scalar_i32(vocab)
            .device_addr(d_topk_vals)
            .device_addr(d_topk_ids);
        sink.launch_kernel(
            kernel,
            GroupSize::new(64, 1, 1),
            GroupCount::new(1, m as u32, 1),
            &args,
            signal,
            wait,
        )
    }
}

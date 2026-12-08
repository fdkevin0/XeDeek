//! Unified Multi-Head Latent Attention (MLA) & `noaux_tc` MoE router dispatch helpers (`esimd_mla.cpp`).

use crate::catalog::{ComputeSink, KernelCatalog};
use crate::error::{L0Error, L0Result};
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::module::{GroupCount, GroupSize, LaunchArgs};
use crate::unit::KernelUnit;

const MLA_KV_LORA_RANK: i32 = 512;
const MLA_ROPE_DIM: i32 = 64;

/// Arguments for [`MlaKernels::rope_kv_write`].
#[derive(Debug, Clone, Copy)]
pub struct MlaRopeKvWriteArgs {
    /// Device pointer to `kv_a[m, 576]` FP16 (`c_kv_raw[512]` + `k_pe_raw[64]`).
    pub kv_a: u64,
    /// Device pointer to `kv_a_layernorm.weight[512]` FP16.
    pub kv_a_norm_w: u64,
    /// Device pointer to `q_b[m, n_heads * (d_nope + 64)]` FP16 (in-place RoPE on `q_pe`).
    pub q_b: u64,
    /// Device pointer to RoPE `cos[max_ctx, 32]` FP16.
    pub rope_cos: u64,
    /// Device pointer to RoPE `sin[max_ctx, 32]` FP16.
    pub rope_sin: u64,
    /// Device pointer to planar compressed KV `c_kv_i8[max_ctx, 512]` (`int8_t`).
    pub c_kv_i8: u64,
    /// Device pointer to planar `Q8_0_G32` scales `c_kv_sc[max_ctx, 16]` FP16.
    pub c_kv_sc: u64,
    /// Device pointer to planar rotated `k_pe_f16[max_ctx, 64]` FP16.
    pub k_pe_f16: u64,
    /// Batch token count (`m >= 1`).
    pub m: i32,
    /// Starting token position (`pos_start >= 0`).
    pub pos_start: i32,
    /// Query head count (`n_heads % 4 == 0`).
    pub n_heads: i32,
    /// Non-RoPE query head dimension (`d_nope % 64 == 0`, e.g. `128` or `192`).
    pub d_nope: i32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// `true` for interleaved RoPE pairing (`GLM-4.7-Flash`, `DeepSeek-V3`), `false` for half-split.
    pub rope_interleave: bool,
}

/// Arguments for [`MlaKernels::absorbed_decode`].
#[derive(Debug, Clone, Copy)]
pub struct MlaAbsorbedDecodeArgs {
    /// Device pointer to absorbed query `q_abs[m, n_heads, 512]` FP16.
    pub q_abs: u64,
    /// Device pointer to `q_b[m, n_heads, d_nope + 64]` FP16 (`q_pe` at `+d_nope`).
    pub q_b: u64,
    /// Device pointer to planar `c_kv_i8[max_ctx, 512]`.
    pub c_kv_i8: u64,
    /// Device pointer to planar `c_kv_sc[max_ctx, 16]` FP16.
    pub c_kv_sc: u64,
    /// Device pointer to planar `k_pe_f16[max_ctx, 64]` FP16.
    pub k_pe_f16: u64,
    /// Device pointer to `o_latent[m, n_heads, 512]` FP16.
    pub o_latent: u64,
    /// Device pointer to Split-KV partial output `part_o[m, n_heads, num_splits, 512]` FP32.
    pub part_o: u64,
    /// Device pointer to Split-KV partial max `part_m[m, n_heads, num_splits]` FP32.
    pub part_m: u64,
    /// Device pointer to Split-KV partial sum `part_l[m, n_heads, num_splits]` FP32.
    pub part_l: u64,
    /// Token count (`m >= 1`).
    pub m: i32,
    /// Starting token position (`pos_start >= 0`).
    pub pos_start: i32,
    /// Query head count (`n_heads % 4 == 0`).
    pub n_heads: i32,
    /// Non-RoPE query head dimension (`d_nope % 64 == 0`).
    pub d_nope: i32,
    /// Attention softmax scale (`(d_nope + 64)^(-0.5) * mscale_attn^2`).
    pub softmax_scale: f32,
    /// Number of KV splits (`1` writes directly to `o_latent`; `> 1` requires `split_reduce`).
    pub num_splits: i32,
}

/// Arguments for [`MlaKernels::flash_prefill`].
#[derive(Debug, Clone, Copy)]
pub struct MlaFlashPrefillArgs {
    /// Device pointer to absorbed query `q_abs[m, n_heads, 512]` FP16.
    pub q_abs: u64,
    /// Device pointer to `q_b[m, n_heads, d_nope + 64]` FP16 (`q_pe` at `+d_nope`).
    pub q_b: u64,
    /// Device pointer to planar `c_kv_i8[max_ctx, 512]`.
    pub c_kv_i8: u64,
    /// Device pointer to planar `c_kv_sc[max_ctx, 16]` FP16.
    pub c_kv_sc: u64,
    /// Device pointer to planar `k_pe_f16[max_ctx, 64]` FP16.
    pub k_pe_f16: u64,
    /// Device pointer to `o_latent[m, n_heads, 512]` FP16.
    pub o_latent: u64,
    /// Prompt chunk token count (`m >= 1`).
    pub m: i32,
    /// Starting token position (`pos_start >= 0`).
    pub pos_start: i32,
    /// Query head count.
    pub n_heads: i32,
    /// Non-RoPE query head dimension (`d_nope % 64 == 0`).
    pub d_nope: i32,
    /// Attention softmax scale.
    pub softmax_scale: f32,
}

/// Arguments for [`MlaKernels::unabsorbed_flash_prefill_slab`].
#[derive(Debug, Clone, Copy)]
pub struct MlaUnabsorbedPrefillSlabArgs {
    /// Device pointer to `q_b[m, n_heads, d_nope + 64]` FP16 (post-RoPE).
    pub q_b: u64,
    /// Device pointer to expanded `kv_b[slab_len, n_heads, d_nope + d_v]` FP16.
    pub kv_b: u64,
    /// Device pointer to planar rotated `k_pe_f16[max_ctx, 64]` FP16.
    pub k_pe_f16: u64,
    /// Device pointer to running FP32 accumulator `state_o[m, n_heads, d_v]`.
    pub state_o: u64,
    /// Device pointer to running FP32 max `state_m[m, n_heads]`.
    pub state_m: u64,
    /// Device pointer to running FP32 denom `state_l[m, n_heads]`.
    pub state_l: u64,
    /// Device pointer to final normalized FP16 output `o_h[m, n_heads, d_v]` (written when `is_last_slab`).
    pub o_h: u64,
    /// Query chunk token count (`m >= 1`).
    pub m: i32,
    /// Starting global token position of queries (`pos_start >= 0`).
    pub pos_start: i32,
    /// Starting global KV token position of this slab (`kv_slab_start >= 0`).
    pub kv_slab_start: i32,
    /// Number of valid KV tokens in this slab (`slab_len >= 1`).
    pub slab_len: i32,
    /// Query head count.
    pub n_heads: i32,
    /// Non-RoPE query head dimension (`192` for GLM-4.7-Flash or `128` for DeepSeek-V3).
    pub d_nope: i32,
    /// Value head dimension (`256` for GLM-4.7-Flash or `128` for DeepSeek-V3).
    pub d_v: i32,
    /// Attention softmax scale.
    pub softmax_scale: f32,
    /// Whether this is the final KV slab (triggers normalization + FP16 write to `o_h`).
    pub is_last_slab: bool,
}

/// Arguments for [`MlaKernels::router_noaux_tc`].
#[derive(Debug, Clone, Copy)]
pub struct MlaRouterArgs {
    /// Device pointer to normalized hidden states `x[m, hidden]` FP16.
    pub x: u64,
    /// Device pointer to router weights `gate_w[num_experts, hidden]` FP16.
    pub gate_w: u64,
    /// Optional device pointer to `e_score_correction_bias[num_experts]` FP32.
    pub e_bias: Option<u64>,
    /// Output device pointer to selected expert IDs `out_ids[m, top_k]` `i32`.
    pub out_ids: u64,
    /// Output device pointer to scaled routing weights `out_wts[m, top_k]` `f32`.
    pub out_wts: u64,
    /// Optional output device pointer to effective `k_eff[m]` `i32`.
    pub out_keff: Option<u64>,
    /// Token count (`m >= 1`).
    pub m: i32,
    /// Hidden dimension (`hidden % 64 == 0`).
    pub hidden: i32,
    /// Total routed experts (`1..=256`).
    pub num_experts: i32,
    /// Active experts per token (`1..=16`).
    pub top_k: i32,
    /// Router expert group count (`1..=16`, divides `num_experts`).
    pub n_group: i32,
    /// Active expert groups retained (`1..=n_group`).
    pub topk_group: i32,
    /// Whether to renormalize selected top-k probabilities (`+ 1e-20`).
    pub norm_topk_prob: bool,
    /// Multiplicative scaling factor applied to selected routing weights.
    pub routed_scaling_factor: f32,
}

/// Grouped dispatcher for `esimd_mla.cpp` ESIMD kernels.
#[derive(Clone, Copy)]
pub struct MlaKernels<'a>(&'a KernelCatalog);

impl<'a> MlaKernels<'a> {
    /// Borrow the MLA kernel facade over `catalog`.
    #[inline]
    pub const fn new(catalog: &'a KernelCatalog) -> Self {
        Self(catalog)
    }

    /// Launch fused `kv_a` RMSNorm + `Q8_0_G32` `c_kv` cache write + interleaved/half-split RoPE.
    pub fn rope_kv_write<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MlaRopeKvWriteArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        if p.m <= 0 || p.pos_start < 0 || p.n_heads <= 0 || p.d_nope <= 0 || (p.d_nope % 64) != 0 {
            return Err(L0Error::InvalidArgument(format!(
                "mla_rope_kv_write invalid dims: m={}, pos={}, heads={}, d_nope={}",
                p.m, p.pos_start, p.n_heads, p.d_nope
            )));
        }
        let kernel =
            self.0
                .hot_or_find_esimd(Some(HotKernel::MlaRopeKvWrite), KernelUnit::Mla, || {
                    "launch_mla_rope_kv_writeE".to_owned()
                })?;
        let d_qk = p.d_nope + MLA_ROPE_DIM;
        let args = LaunchArgs::new()
            .scalar_i32(p.pos_start)
            .device_addr(p.kv_a)
            .scalar_f32(p.eps)
            .device_addr(p.kv_a_norm_w)
            .device_addr(p.c_kv_i8)
            .device_addr(p.c_kv_sc)
            .device_addr(p.rope_cos)
            .device_addr(p.rope_sin)
            .scalar_i32(i32::from(p.rope_interleave))
            .device_addr(p.k_pe_f16)
            .scalar_i32(p.n_heads)
            .device_addr(p.q_b)
            .scalar_i32(d_qk)
            .scalar_i32(p.d_nope);
        sink.launch_kernel(
            kernel,
            GroupSize::new(16, 1, 1),
            GroupCount::new(1, p.m as u32, 1),
            &args,
            signal,
            wait,
        )
    }

    /// Launch per-head batched Q absorption GEMV (`W_uk_T` in `Q8_0_G64` `[H, 512, d_nope]`).
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors Level Zero ESIMD kernel ABI arguments directly"
    )]
    pub fn absorb_q<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        q_b: u64,
        w_uk_t_q8: u64,
        w_uk_t_sc: u64,
        q_abs: u64,
        m: i32,
        n_heads: i32,
        d_nope: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        if m <= 0 || n_heads <= 0 || d_nope <= 0 || (d_nope % 64) != 0 {
            return Err(L0Error::InvalidArgument(format!(
                "mla_absorb_q invalid dims: m={m}, heads={n_heads}, d_nope={d_nope}"
            )));
        }
        let kernel =
            self.0
                .hot_or_find_esimd(Some(HotKernel::MlaAbsorbQ), KernelUnit::Mla, || {
                    "launch_mla_absorb_qE".to_owned()
                })?;
        let num_g = d_nope / 64;
        let d_qk = d_nope + MLA_ROPE_DIM;
        let num_m_tiles = (m + 3) / 4;
        let args = LaunchArgs::new()
            .scalar_i32(m)
            .scalar_i32(num_g)
            .scalar_i32(n_heads)
            .scalar_i32(d_qk)
            .device_addr(q_b)
            .scalar_i32(d_nope)
            .device_addr(w_uk_t_q8)
            .device_addr(w_uk_t_sc)
            .device_addr(q_abs);
        // nd_range<3>(num_m_tiles, n_heads, 8 * 16) -> L0 (x=dim2=8*16, y=dim1=n_heads, z=dim0=num_m_tiles)
        sink.launch_kernel(
            kernel,
            GroupSize::new(16, 1, 1),
            GroupCount::new(8, n_heads as u32, num_m_tiles as u32),
            &args,
            signal,
            wait,
        )
    }

    /// Launch latent-sliced Split-KV Absorbed FlashDecoding (`M = 1..8`, `G_H = 4` head reuse).
    ///
    /// Automatically dispatches `split_reduce` when `p.num_splits > 1`.
    pub fn absorbed_decode<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MlaAbsorbedDecodeArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        if p.m <= 0
            || p.pos_start < 0
            || p.n_heads <= 0
            || (p.n_heads % 4) != 0
            || p.d_nope <= 0
            || (p.d_nope % 64) != 0
            || p.num_splits <= 0
        {
            return Err(L0Error::InvalidArgument(format!(
                "mla_absorbed_decode invalid args: m={}, pos={}, heads={}, d_nope={}, splits={}",
                p.m, p.pos_start, p.n_heads, p.d_nope, p.num_splits
            )));
        }
        let single_split = p.num_splits == 1;
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::MlaAbsorbedDecode { single_split }),
            KernelUnit::Mla,
            || {
                format!(
                    "launch_mla_absorbed_decode_implILb{}EE",
                    usize::from(single_split)
                )
            },
        )?;
        let d_qk = p.d_nope + MLA_ROPE_DIM;
        let (local_sz, num_h_wgs, args) = if single_split {
            let wg_h = p.n_heads.min(32);
            let local_sz = wg_h * 2;
            let num_h_wgs = (p.n_heads + wg_h - 1) / wg_h;
            // SINGLE_SPLIT capture order: [0] num_h_wgs, [1] wg_h, [2] n_heads, [3] pos_start,
            // [4] q_abs, [5] q_b, [6] d_qk, [7] d_nope, [8] c_kv_i8, [9] c_kv_sc,
            // [10] k_pe_f16, [11] softmax_scale, [12] o_latent.
            let args = LaunchArgs::new()
                .scalar_i32(num_h_wgs)
                .scalar_i32(wg_h)
                .scalar_i32(p.n_heads)
                .scalar_i32(p.pos_start)
                .device_addr(p.q_abs)
                .device_addr(p.q_b)
                .scalar_i32(d_qk)
                .scalar_i32(p.d_nope)
                .device_addr(p.c_kv_i8)
                .device_addr(p.c_kv_sc)
                .device_addr(p.k_pe_f16)
                .scalar_f32(p.softmax_scale)
                .device_addr(p.o_latent);
            (local_sz, num_h_wgs, args)
        } else {
            let wg_h = p.n_heads.clamp(16, 32);
            let local_sz = wg_h * 2;
            let num_h_wgs = (p.n_heads + wg_h - 1) / wg_h;
            // MULTI_SPLIT capture order: [0] num_h_wgs, [1] wg_h, [2] n_heads, [3] pos_start,
            // [4] num_splits, [5] q_abs, [6] q_b, [7] d_qk, [8] d_nope, [9] c_kv_i8, [10] c_kv_sc,
            // [11] k_pe_f16, [12] softmax_scale, [13] part_o, [14] part_m, [15] part_l.
            let args = LaunchArgs::new()
                .scalar_i32(num_h_wgs)
                .scalar_i32(wg_h)
                .scalar_i32(p.n_heads)
                .scalar_i32(p.pos_start)
                .scalar_i32(p.num_splits)
                .device_addr(p.q_abs)
                .device_addr(p.q_b)
                .scalar_i32(d_qk)
                .scalar_i32(p.d_nope)
                .device_addr(p.c_kv_i8)
                .device_addr(p.c_kv_sc)
                .device_addr(p.k_pe_f16)
                .scalar_f32(p.softmax_scale)
                .device_addr(p.part_o)
                .device_addr(p.part_m)
                .device_addr(p.part_l);
            (local_sz, num_h_wgs, args)
        };
        // nd_range<3>(m * num_h_wgs, num_splits, local_sz)
        sink.launch_kernel(
            kernel,
            GroupSize::new(local_sz as u32, 1, 1),
            GroupCount::new(1, p.num_splits as u32, (p.m * num_h_wgs) as u32),
            &args,
            if single_split { signal } else { None },
            wait,
        )?;
        if !single_split {
            self.split_reduce(
                sink,
                p.part_o,
                p.part_m,
                p.part_l,
                p.o_latent,
                p.m,
                p.n_heads,
                p.num_splits,
                signal,
                &[],
            )?;
        }
        Ok(())
    }

    /// Launch Split-KV online-softmax reduction (`[m, n_heads, num_splits, 512]` FP32 -> FP16).
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors Level Zero ESIMD kernel ABI arguments directly"
    )]
    pub fn split_reduce<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        part_o: u64,
        part_m: u64,
        part_l: u64,
        o_latent: u64,
        m: i32,
        n_heads: i32,
        num_splits: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        if m <= 0 || n_heads <= 0 || num_splits <= 0 {
            return Err(L0Error::InvalidArgument(format!(
                "mla_split_reduce invalid args: m={m}, heads={n_heads}, splits={num_splits}"
            )));
        }
        let kernel =
            self.0
                .hot_or_find_esimd(Some(HotKernel::MlaSplitReduce), KernelUnit::Mla, || {
                    "launch_mla_split_reduceE".to_owned()
                })?;
        let args = LaunchArgs::new()
            .scalar_i32(num_splits)
            .device_addr(part_l)
            .device_addr(part_m)
            .device_addr(part_o)
            .device_addr(o_latent);
        // nd_range<3>(m * n_heads, 4, 8) -> L0 (x=8, y=4, z=m * n_heads)
        sink.launch_kernel(
            kernel,
            GroupSize::new(8, 1, 1),
            GroupCount::new(1, 4, (m * n_heads) as u32),
            &args,
            signal,
            wait,
        )
    }

    /// Launch per-head batched V expansion GEMV reading `W_uv` directly from tiled `kv_b_proj`.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors Level Zero ESIMD kernel ABI arguments directly"
    )]
    pub fn expand_v<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        o_latent: u64,
        kv_b_qw: u64,
        kv_b_sc: u64,
        o_h: u64,
        m: i32,
        n_heads: i32,
        d_nope: i32,
        d_v: i32,
        is_q8: bool,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        if m <= 0
            || n_heads <= 0
            || d_nope <= 0
            || (d_nope % 16) != 0
            || d_v <= 0
            || (d_v % 16) != 0
        {
            return Err(L0Error::InvalidArgument(format!(
                "mla_expand_v invalid dims: m={m}, heads={n_heads}, d_nope={d_nope}, d_v={d_v}"
            )));
        }
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::MlaExpandV { is_q8 }),
            KernelUnit::Mla,
            || format!("launch_mla_expand_v_implILb{}EE", usize::from(is_q8)),
        )?;
        let num_v_tiles = d_v / 16;
        let head_tile_stride = (d_nope + d_v) / 16;
        let v_tile_offset = d_nope / 16;
        let num_m_tiles = (m + 3) / 4;
        let num_v_wgs = (num_v_tiles + 3) / 4;
        let args = LaunchArgs::new()
            .scalar_i32(m)
            .scalar_i32(num_v_tiles)
            .scalar_i32(head_tile_stride)
            .scalar_i32(v_tile_offset)
            .device_addr(kv_b_sc)
            .scalar_i32(n_heads)
            .device_addr(o_latent)
            .device_addr(kv_b_qw)
            .scalar_i32(d_v)
            .device_addr(o_h);
        sink.launch_kernel(
            kernel,
            GroupSize::new(16, 1, 1),
            GroupCount::new(num_v_wgs as u32, n_heads as u32, num_m_tiles as u32),
            &args,
            signal,
            wait,
        )
    }

    /// Launch XMX DPAS absorbed causal FlashPrefill over the compressed `672 B/tok` KV cache.
    pub fn flash_prefill<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MlaFlashPrefillArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        if p.m <= 0 || p.pos_start < 0 || p.n_heads <= 0 || p.d_nope <= 0 || (p.d_nope % 64) != 0 {
            return Err(L0Error::InvalidArgument(format!(
                "mla_flash_prefill invalid args: m={}, pos={}, heads={}, d_nope={}",
                p.m, p.pos_start, p.n_heads, p.d_nope
            )));
        }
        let kernel =
            self.0
                .hot_or_find_esimd(Some(HotKernel::MlaFlashPrefill), KernelUnit::Mla, || {
                    "launch_mla_flash_prefillE".to_owned()
                })?;
        let num_q_blocks = (p.m + 15) / 16;
        let d_qk = p.d_nope + MLA_ROPE_DIM;
        let args = LaunchArgs::new()
            .scalar_i32(p.m)
            .scalar_i32(p.pos_start)
            .device_addr(p.c_kv_i8)
            .device_addr(p.c_kv_sc)
            .device_addr(p.k_pe_f16)
            .scalar_i32(p.n_heads)
            .device_addr(p.q_abs)
            .scalar_i32(d_qk)
            .scalar_i32(p.d_nope)
            .device_addr(p.q_b)
            .scalar_f32(p.softmax_scale)
            .device_addr(p.o_latent);
        // nd_range<3>(n_heads, num_q_blocks, 16)
        sink.launch_kernel(
            kernel,
            GroupSize::new(16, 1, 1),
            GroupCount::new(1, num_q_blocks as u32, p.n_heads as u32),
            &args,
            signal,
            wait,
        )
    }

    /// Launch MLA `noaux_tc` MoE router (FP32 sigmoid + bias + group top-2 + top-k + norm + scale).
    pub fn router_noaux_tc<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MlaRouterArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        if p.m <= 0
            || p.hidden <= 0
            || (p.hidden % 64) != 0
            || p.num_experts <= 0
            || p.num_experts > 256
            || p.top_k <= 0
            || p.top_k > 16
            || p.top_k > p.num_experts
            || p.n_group <= 0
            || p.n_group > 16
            || (p.num_experts % p.n_group) != 0
            || p.topk_group <= 0
            || p.topk_group > p.n_group
        {
            return Err(L0Error::InvalidArgument(format!(
                "mla_router_noaux_tc invalid args: m={}, hidden={}, E={}, k={}, g={}/{}",
                p.m, p.hidden, p.num_experts, p.top_k, p.topk_group, p.n_group
            )));
        }
        let kernel =
            self.0
                .hot_or_find_esimd(Some(HotKernel::MlaRouterNoAuxTc), KernelUnit::Mla, || {
                    "launch_mla_router_noaux_tcE".to_owned()
                })?;
        // Capture order: [0] x, [1] hidden, [2] num_experts, [3] gate_w, [4] e_bias,
        // [5] top_k, [6] n_group, [7] topk_group, [8] norm_topk_prob,
        // [9] routed_scaling_factor, [10] out_ids, [11] out_wts, [12] out_keff
        let args = LaunchArgs::new()
            .device_addr(p.x)
            .scalar_i32(p.hidden)
            .scalar_i32(p.num_experts)
            .device_addr(p.gate_w)
            .device_addr(p.e_bias.unwrap_or(0))
            .scalar_i32(p.top_k)
            .scalar_i32(p.n_group)
            .scalar_i32(p.topk_group)
            .scalar_i32(i32::from(p.norm_topk_prob))
            .scalar_f32(p.routed_scaling_factor)
            .device_addr(p.out_ids)
            .device_addr(p.out_wts)
            .device_addr(p.out_keff.unwrap_or(0));
        sink.launch_kernel(
            kernel,
            GroupSize::new(64, 1, 1),
            GroupCount::new(1, p.m as u32, 1),
            &args,
            signal,
            wait,
        )
    }

    /// Launch 2-stage multi-WG `M = 1` MLA `noaux_tc` MoE router across all Xe-cores.
    ///
    /// Stage 1 dispatches `num_experts` WGs × 16 threads (16-way K-split across `hidden`) into
    /// `logits_scratch[num_experts]` FP32; Stage 2 runs 1 thread over L2-hot logits for exact
    /// sigmoid + bias + group top-2 + top-k + normalization.
    pub fn router_noaux_tc_m1<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MlaRouterArgs,
        logits_scratch: u64,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        if p.m != 1
            || p.hidden <= 0
            || (p.hidden % 64) != 0
            || p.num_experts <= 0
            || p.num_experts > 256
            || p.top_k <= 0
            || p.top_k > 16
            || p.top_k > p.num_experts
            || p.n_group <= 0
            || p.n_group > 16
            || (p.num_experts % p.n_group) != 0
            || p.topk_group <= 0
            || p.topk_group > p.n_group
        {
            return Err(L0Error::InvalidArgument(format!(
                "mla_router_noaux_tc_m1 invalid args: m={}, hidden={}, E={}, k={}, g={}/{}",
                p.m, p.hidden, p.num_experts, p.top_k, p.topk_group, p.n_group
            )));
        }
        let k_logits = self.0.hot_or_find_esimd(
            Some(HotKernel::MlaRouterLogitsM1),
            KernelUnit::Mla,
            || "launch_mla_router_logits_m1E".to_owned(),
        )?;
        let k_select = self.0.hot_or_find_esimd(
            Some(HotKernel::MlaRouterSelectM1),
            KernelUnit::Mla,
            || "launch_mla_router_select_m1E".to_owned(),
        )?;
        let k_chunks = p.hidden / 64;
        let chunks_per_thr = (k_chunks + 15) / 16;
        // Stage 1 capture order: [0] chunks_per_thr, [1] k_chunks, [2] gate_w, [3] hidden,
        // [4] x, [5] out_logits
        let logits_args = LaunchArgs::new()
            .scalar_i32(chunks_per_thr)
            .scalar_i32(k_chunks)
            .device_addr(p.gate_w)
            .scalar_i32(p.hidden)
            .device_addr(p.x)
            .device_addr(logits_scratch);
        sink.launch_kernel(
            k_logits,
            GroupSize::new(16, 1, 1),
            GroupCount::new(1, p.num_experts as u32, 1),
            &logits_args,
            None,
            wait,
        )?;
        // Stage 2 capture order: [0] num_experts, [1] n_group, [2] topk_group, [3] logits,
        // [4] e_bias, [5] top_k, [6] norm_topk_prob, [7] routed_scaling_factor,
        // [8] out_ids, [9] out_wts, [10] out_keff
        let select_args = LaunchArgs::new()
            .scalar_i32(p.num_experts)
            .scalar_i32(p.n_group)
            .scalar_i32(p.topk_group)
            .device_addr(logits_scratch)
            .device_addr(p.e_bias.unwrap_or(0))
            .scalar_i32(p.top_k)
            .scalar_i32(i32::from(p.norm_topk_prob))
            .scalar_f32(p.routed_scaling_factor)
            .device_addr(p.out_ids)
            .device_addr(p.out_wts)
            .device_addr(p.out_keff.unwrap_or(0));
        sink.launch_kernel(
            k_select,
            GroupSize::d1(1),
            GroupCount::d1(1),
            &select_args,
            signal,
            &[],
        )
    }

    /// Launch elementwise FP16 SwiGLU (`out = silu(gate) * up`) for Q8 dense/shared MLPs.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors Level Zero ESIMD kernel ABI arguments directly"
    )]
    pub fn silu_mul_f16<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        gate: u64,
        up: u64,
        out: u64,
        m: i32,
        inter: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        if m <= 0 || inter <= 0 || (inter % 32) != 0 {
            return Err(L0Error::InvalidArgument(format!(
                "mla_silu_mul_f16 invalid dims: m={m}, inter={inter}"
            )));
        }
        let kernel =
            self.0
                .hot_or_find_esimd(Some(HotKernel::MlaSiluMulF16), KernelUnit::Mla, || {
                    "launch_mla_silu_mul_f16E".to_owned()
                })?;
        let num_chunks = inter / 32;
        let num_wgs = (num_chunks + 15) / 16;
        let args = LaunchArgs::new()
            .scalar_i32(num_chunks)
            .scalar_i32(inter)
            .device_addr(gate)
            .device_addr(up)
            .device_addr(out);
        sink.launch_kernel(
            kernel,
            GroupSize::new(16, 1, 1),
            GroupCount::new(num_wgs as u32, m as u32, 1),
            &args,
            signal,
            wait,
        )
    }

    /// Launch Q8_0_G32 `c_kv[kv_start..kv_start+n_tokens, 512]` -> FP16 `[n_tokens, 512]` dequantization.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors Level Zero ESIMD kernel ABI arguments directly"
    )]
    pub fn dequant_c_kv<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        c_kv_i8: u64,
        c_kv_sc: u64,
        out_f16: u64,
        kv_start: i32,
        n_tokens: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        if kv_start < 0 || n_tokens <= 0 {
            return Err(L0Error::InvalidArgument(format!(
                "mla_dequant_c_kv invalid dims: kv_start={kv_start}, n_tokens={n_tokens}"
            )));
        }
        let kernel =
            self.0
                .hot_or_find_esimd(Some(HotKernel::MlaDequantCKv), KernelUnit::Mla, || {
                    "launch_mla_dequant_c_kvE".to_owned()
                })?;
        // Capture order: [0] kv_start, [1] c_kv_i8, [2] c_kv_sc, [3] out_f16
        let args = LaunchArgs::new()
            .scalar_i32(kv_start)
            .device_addr(c_kv_i8)
            .device_addr(c_kv_sc)
            .device_addr(out_f16);
        sink.launch_kernel(
            kernel,
            GroupSize::new(16, 1, 1),
            GroupCount::new(1, n_tokens as u32, 1),
            &args,
            signal,
            wait,
        )
    }

    /// Launch un-absorbed XMX DPAS causal FlashPrefill over one expanded `kv_b` slab
    /// (`(d_nope=192, d_v=256)` for GLM-4.7-Flash or `(d_nope=128, d_v=128)` for DeepSeek-V3).
    pub fn unabsorbed_flash_prefill_slab<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MlaUnabsorbedPrefillSlabArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let is_d128 = match (p.d_nope, p.d_v) {
            (192, 256) => false,
            (128, 128) => true,
            _ => {
                return Err(L0Error::InvalidArgument(format!(
                    "mla_unabsorbed_flash_prefill_slab unsupported dims: d_nope={}, d_v={}",
                    p.d_nope, p.d_v
                )));
            }
        };
        if p.m <= 0 || p.pos_start < 0 || p.kv_slab_start < 0 || p.slab_len <= 0 || p.n_heads <= 0 {
            return Err(L0Error::InvalidArgument(format!(
                "mla_unabsorbed_flash_prefill_slab invalid args: m={}, pos={}, kv_start={}, slab_len={}, heads={}",
                p.m, p.pos_start, p.kv_slab_start, p.slab_len, p.n_heads
            )));
        }
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::MlaUnabsorbedFlashPrefillSlab { is_d128 }),
            KernelUnit::Mla,
            || {
                if is_d128 {
                    "launch_mla_unabsorbed_flash_prefill_slab_implILi128ELi128EE".to_owned()
                } else {
                    "launch_mla_unabsorbed_flash_prefill_slab_implILi192ELi256EE".to_owned()
                }
            },
        )?;
        let local_threads = if is_d128 { 16u32 } else { 32u32 };
        let num_q_blocks = ((p.m + 63) / 64) as u32;
        // Capture order: [0] m, [1] pos_start, [2] kv_slab_start, [3] is_last_slab,
        // [4] n_heads, [5] state_l, [6] state_o, [7] o_h, [8] state_m, [9] slab_len,
        // [10] kv_b, [11] k_pe_f16, [12] q_b, [13] softmax_scale
        let args = LaunchArgs::new()
            .scalar_i32(p.m)
            .scalar_i32(p.pos_start)
            .scalar_i32(p.kv_slab_start)
            .scalar_i32(i32::from(p.is_last_slab))
            .scalar_i32(p.n_heads)
            .device_addr(p.state_l)
            .device_addr(p.state_o)
            .device_addr(p.o_h)
            .device_addr(p.state_m)
            .scalar_i32(p.slab_len)
            .device_addr(p.kv_b)
            .device_addr(p.k_pe_f16)
            .device_addr(p.q_b)
            .scalar_f32(p.softmax_scale);
        // nd_range<3>(n_heads, num_q_blocks, local_threads) -> L0 (X=local_threads, Y=num_q_blocks, Z=n_heads)
        sink.launch_kernel(
            kernel,
            GroupSize::new(local_threads, 1, 1),
            GroupCount::new(1, num_q_blocks, p.n_heads as u32),
            &args,
            signal,
            wait,
        )
    }

    /// Select optimal Split-KV split count for `kv_len` (aligned with `MlaAbsorbedDecode`).
    #[inline]
    #[must_use]
    pub const fn choose_num_splits(kv_len: usize, m: usize) -> i32 {
        let _ = MLA_KV_LORA_RANK;
        if m > 1 || kv_len < 128 {
            1
        } else if kv_len < 256 {
            8
        } else if kv_len < 512 {
            16
        } else if kv_len < 2048 {
            32
        } else {
            64
        }
    }
}

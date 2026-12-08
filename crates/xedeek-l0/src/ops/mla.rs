//! Unified Multi-Head Latent Attention (MLA) & `noaux_tc` MoE router dispatch helpers (`esimd_mla.cpp`).

use crate::catalog::{ComputeSink, KernelCatalog};
use crate::ensure_l0_arg;
use crate::error::{L0Error, L0Result};
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::launch_args;
use crate::module::{GroupCount, GroupSize};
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

fn validate_router_args(p: &MlaRouterArgs, name: &str, require_m1: bool) -> L0Result<()> {
    ensure_l0_arg!(
        (if require_m1 { p.m == 1 } else { p.m > 0 })
            && p.hidden > 0
            && (p.hidden % 64) == 0
            && (1..=256).contains(&p.num_experts)
            && (1..=16).contains(&p.top_k)
            && p.top_k <= p.num_experts
            && (1..=16).contains(&p.n_group)
            && (p.num_experts % p.n_group) == 0
            && (1..=p.n_group).contains(&p.topk_group),
        "{name} invalid args: m={}, hidden={}, E={}, k={}, g={}/{}",
        p.m,
        p.hidden,
        p.num_experts,
        p.top_k,
        p.topk_group,
        p.n_group
    );
    Ok(())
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
        ensure_l0_arg!(
            p.m > 0 && p.pos_start >= 0 && p.n_heads > 0 && p.d_nope > 0 && (p.d_nope % 64) == 0,
            "mla_rope_kv_write invalid dims: m={}, pos={}, heads={}, d_nope={}",
            p.m,
            p.pos_start,
            p.n_heads,
            p.d_nope
        );
        let kernel =
            self.0
                .hot_or_find_esimd(Some(HotKernel::MlaRopeKvWrite), KernelUnit::Mla, || {
                    "launch_mla_rope_kv_writeE".to_owned()
                })?;
        let args = launch_args![
            i32: p.pos_start, ptr: p.kv_a, f32: p.eps, ptr: p.kv_a_norm_w,
            ptr: p.c_kv_i8, ptr: p.c_kv_sc, ptr: p.rope_cos, ptr: p.rope_sin,
            i32: i32::from(p.rope_interleave), ptr: p.k_pe_f16, i32: p.n_heads,
            ptr: p.q_b, i32: p.d_nope + MLA_ROPE_DIM, i32: p.d_nope,
        ];
        sink.launch_2d(kernel, (16, 1), (1, p.m as u32), &args, signal, wait)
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
        ensure_l0_arg!(
            m > 0 && n_heads > 0 && d_nope > 0 && (d_nope % 64) == 0,
            "mla_absorb_q invalid dims: m={m}, heads={n_heads}, d_nope={d_nope}"
        );
        let kernel =
            self.0
                .hot_or_find_esimd(Some(HotKernel::MlaAbsorbQ), KernelUnit::Mla, || {
                    "launch_mla_absorb_qE".to_owned()
                })?;
        let args = launch_args![
            i32: m, i32: d_nope / 64, i32: n_heads, i32: d_nope + MLA_ROPE_DIM,
            ptr: q_b, i32: d_nope, ptr: w_uk_t_q8, ptr: w_uk_t_sc, ptr: q_abs,
        ];
        sink.launch_kernel(
            kernel,
            GroupSize::d1(16),
            GroupCount::new(8, n_heads as u32, ((m + 3) / 4) as u32),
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
        ensure_l0_arg!(
            p.m > 0
                && p.pos_start >= 0
                && p.n_heads > 0
                && (p.n_heads % 4) == 0
                && p.d_nope > 0
                && (p.d_nope % 64) == 0
                && p.num_splits > 0,
            "mla_absorbed_decode invalid args: m={}, pos={}, heads={}, d_nope={}, splits={}",
            p.m,
            p.pos_start,
            p.n_heads,
            p.d_nope,
            p.num_splits
        );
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
        let wg_h = if single_split {
            p.n_heads.min(32)
        } else {
            p.n_heads.clamp(16, 32)
        };
        let num_h_wgs = (p.n_heads + wg_h - 1) / wg_h;
        let args = launch_args![
            i32: num_h_wgs, i32: wg_h, i32: p.n_heads, i32: p.pos_start,
            if !single_split => { i32: p.num_splits },
            ptr: p.q_abs, ptr: p.q_b, i32: p.d_nope + MLA_ROPE_DIM, i32: p.d_nope,
            ptr: p.c_kv_i8, ptr: p.c_kv_sc, ptr: p.k_pe_f16, f32: p.softmax_scale,
            if single_split => { ptr: p.o_latent },
            if !single_split => { ptr: p.part_o, ptr: p.part_m, ptr: p.part_l },
        ];
        sink.launch_kernel(
            kernel,
            GroupSize::d1((wg_h * 2) as u32),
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
        ensure_l0_arg!(
            m > 0 && n_heads > 0 && num_splits > 0,
            "mla_split_reduce invalid args: m={m}, heads={n_heads}, splits={num_splits}"
        );
        let kernel =
            self.0
                .hot_or_find_esimd(Some(HotKernel::MlaSplitReduce), KernelUnit::Mla, || {
                    "launch_mla_split_reduceE".to_owned()
                })?;
        let args =
            launch_args![i32: num_splits, ptr: part_l, ptr: part_m, ptr: part_o, ptr: o_latent];
        sink.launch_kernel(
            kernel,
            GroupSize::d1(8),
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
        ensure_l0_arg!(
            m > 0 && n_heads > 0 && d_nope > 0 && (d_nope % 16) == 0 && d_v > 0 && (d_v % 16) == 0,
            "mla_expand_v invalid dims: m={m}, heads={n_heads}, d_nope={d_nope}, d_v={d_v}"
        );
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::MlaExpandV { is_q8 }),
            KernelUnit::Mla,
            || format!("launch_mla_expand_v_implILb{}EE", usize::from(is_q8)),
        )?;
        let num_v_tiles = d_v / 16;
        let args = launch_args![
            i32: m, i32: num_v_tiles, i32: (d_nope + d_v) / 16, i32: d_nope / 16,
            ptr: kv_b_sc, i32: n_heads, ptr: o_latent, ptr: kv_b_qw, i32: d_v, ptr: o_h,
        ];
        sink.launch_kernel(
            kernel,
            GroupSize::d1(16),
            GroupCount::new(
                ((num_v_tiles + 3) / 4) as u32,
                n_heads as u32,
                ((m + 3) / 4) as u32,
            ),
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
        ensure_l0_arg!(
            p.m > 0 && p.pos_start >= 0 && p.n_heads > 0 && p.d_nope > 0 && (p.d_nope % 64) == 0,
            "mla_flash_prefill invalid args: m={}, pos={}, heads={}, d_nope={}",
            p.m,
            p.pos_start,
            p.n_heads,
            p.d_nope
        );
        let kernel =
            self.0
                .hot_or_find_esimd(Some(HotKernel::MlaFlashPrefill), KernelUnit::Mla, || {
                    "launch_mla_flash_prefillE".to_owned()
                })?;
        let args = launch_args![
            i32: p.m, i32: p.pos_start, ptr: p.c_kv_i8, ptr: p.c_kv_sc, ptr: p.k_pe_f16,
            i32: p.n_heads, ptr: p.q_abs, i32: p.d_nope + MLA_ROPE_DIM, i32: p.d_nope,
            ptr: p.q_b, f32: p.softmax_scale, ptr: p.o_latent,
        ];
        sink.launch_kernel(
            kernel,
            GroupSize::d1(16),
            GroupCount::new(1, ((p.m + 15) / 16) as u32, p.n_heads as u32),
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
        validate_router_args(p, "mla_router_noaux_tc", false)?;
        let kernel =
            self.0
                .hot_or_find_esimd(Some(HotKernel::MlaRouterNoAuxTc), KernelUnit::Mla, || {
                    "launch_mla_router_noaux_tcE".to_owned()
                })?;
        let args = launch_args![
            ptr: p.x, i32: p.hidden, i32: p.num_experts, ptr: p.gate_w, opt: p.e_bias,
            i32: p.top_k, i32: p.n_group, i32: p.topk_group, i32: i32::from(p.norm_topk_prob),
            f32: p.routed_scaling_factor, ptr: p.out_ids, ptr: p.out_wts, opt: p.out_keff,
        ];
        sink.launch_2d(kernel, (64, 1), (1, p.m as u32), &args, signal, wait)
    }

    /// Launch 2-stage multi-WG `M = 1` MLA `noaux_tc` MoE router across all Xe-cores.
    pub fn router_noaux_tc_m1<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MlaRouterArgs,
        logits_scratch: u64,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        validate_router_args(p, "mla_router_noaux_tc_m1", true)?;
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
        let logits_args = launch_args![
            i32: (k_chunks + 15) / 16, i32: k_chunks, ptr: p.gate_w, i32: p.hidden, ptr: p.x, ptr: logits_scratch,
        ];
        sink.launch_2d(
            k_logits,
            (16, 1),
            (1, p.num_experts as u32),
            &logits_args,
            None,
            wait,
        )?;
        let select_args = launch_args![
            i32: p.num_experts, i32: p.n_group, i32: p.topk_group, ptr: logits_scratch, opt: p.e_bias,
            i32: p.top_k, i32: i32::from(p.norm_topk_prob), f32: p.routed_scaling_factor,
            ptr: p.out_ids, ptr: p.out_wts, opt: p.out_keff,
        ];
        sink.launch_1d(k_select, 1, 1, &select_args, signal, &[])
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
        ensure_l0_arg!(
            m > 0 && inter > 0 && (inter % 32) == 0,
            "mla_silu_mul_f16 invalid dims: m={m}, inter={inter}"
        );
        let kernel =
            self.0
                .hot_or_find_esimd(Some(HotKernel::MlaSiluMulF16), KernelUnit::Mla, || {
                    "launch_mla_silu_mul_f16E".to_owned()
                })?;
        let num_chunks = inter / 32;
        let args = launch_args![i32: num_chunks, i32: inter, ptr: gate, ptr: up, ptr: out];
        sink.launch_2d(
            kernel,
            (16, 1),
            (((num_chunks + 15) / 16) as u32, m as u32),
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
        ensure_l0_arg!(
            kv_start >= 0 && n_tokens > 0,
            "mla_dequant_c_kv invalid dims: kv_start={kv_start}, n_tokens={n_tokens}"
        );
        let kernel =
            self.0
                .hot_or_find_esimd(Some(HotKernel::MlaDequantCKv), KernelUnit::Mla, || {
                    "launch_mla_dequant_c_kvE".to_owned()
                })?;
        let args = launch_args![i32: kv_start, ptr: c_kv_i8, ptr: c_kv_sc, ptr: out_f16];
        sink.launch_2d(kernel, (16, 1), (1, n_tokens as u32), &args, signal, wait)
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
        ensure_l0_arg!(
            p.m > 0 && p.pos_start >= 0 && p.kv_slab_start >= 0 && p.slab_len > 0 && p.n_heads > 0,
            "mla_unabsorbed_flash_prefill_slab invalid args: m={}, pos={}, kv_start={}, slab_len={}, heads={}",
            p.m, p.pos_start, p.kv_slab_start, p.slab_len, p.n_heads
        );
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
        let args = launch_args![
            i32: p.m, i32: p.pos_start, i32: p.kv_slab_start, i32: i32::from(p.is_last_slab),
            i32: p.n_heads, ptr: p.state_l, ptr: p.state_o, ptr: p.o_h, ptr: p.state_m,
            i32: p.slab_len, ptr: p.kv_b, ptr: p.k_pe_f16, ptr: p.q_b, f32: p.softmax_scale,
        ];
        sink.launch_kernel(
            kernel,
            GroupSize::d1(if is_d128 { 16 } else { 32 }),
            GroupCount::new(1, ((p.m + 63) / 64) as u32, p.n_heads as u32),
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
        match (m, kv_len) {
            (2.., _) | (_, ..128) => 1,
            (_, 128..256) => 8,
            (_, 256..512) => 16,
            (_, 512..2048) => 32,
            _ => 64,
        }
    }
}

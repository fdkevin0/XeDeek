//! Unified Multi-Head Latent Attention (MLA) & `noaux_tc` MoE router dispatch helpers (`esimd_mla.cpp`).

use crate::catalog::ComputeSink;
use crate::error::{L0Error, L0Result};
use crate::event::Event;
use crate::hazard::bytes_2d_i32;
use crate::hot_kernels::HotKernel;
use crate::module::{GroupCount, GroupSize};
use crate::ops_common::ceil_div;
use crate::pack::pod_abi::{
    MlaAbsorbedDecodeParams, MlaFlashPrefillParams, MlaRopeKvWriteParams, MlaRouterNoAuxTcParams,
};
use crate::{define_kernel_facade, dispatch_kernel, dispatch_pod, ensure_l0_arg};

const MLA_KV_LORA_RANK: i32 = 512;
const MLA_ROPE_DIM: i32 = 64;

fn validate_router_args(p: &MlaRouterNoAuxTcParams, name: &str, require_m1: bool) -> L0Result<()> {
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

define_kernel_facade!(
    /// Grouped dispatcher for `esimd_mla.cpp` ESIMD kernels.
    MlaKernels
);

impl MlaKernels<'_> {
    /// Launch fused `kv_a` RMSNorm + `Q8_0_G32` `c_kv` cache write + interleaved/half-split RoPE.
    pub fn rope_kv_write<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MlaRopeKvWriteParams,
        m: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && p.pos_start >= 0 && p.n_heads > 0 && p.d_nope > 0 && (p.d_nope % 64) == 0,
            "mla_rope_kv_write invalid dims: m={m}, pos={}, heads={}, d_nope={}",
            p.pos_start,
            p.n_heads,
            p.d_nope
        );
        let params = MlaRopeKvWriteParams {
            d_qk: p.d_nope + MLA_ROPE_DIM,
            rope_interleave: i32::from(p.rope_interleave != 0),
            ..*p
        };
        dispatch_pod!(
            self.0, sink,
            non_null("mla_rope_kv_write"): [p.kv_a, p.kv_a_norm_w, p.q_b, p.rope_cos, p.rope_sin, p.c_kv_i8, p.c_kv_sc, p.k_pe_f16],
            hot: HotKernel::MlaRopeKvWrite, 2d((16, 1), (1, m as u32)), &params, signal, wait
        )
    }

    /// Launch per-head batched Q absorption GEMV (`W_uk_T` in `Q8_0_G64` `[H, 512, d_nope]`).
    #[expect(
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
        let d_qk = d_nope + MLA_ROPE_DIM;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MlaAbsorbQ,
            3d(GroupSize::d1(16), GroupCount::new(8, n_heads as u32, ceil_div(m, 4) as u32)),
            [
                i32: m, i32: d_nope / 64, i32: n_heads, i32: d_qk,
                r_ptr: (q_b, bytes_2d_i32(m * n_heads, d_qk, 2)), i32: d_nope,
                r_ptr: w_uk_t_q8, r_ptr: w_uk_t_sc,
                w_ptr: (q_abs, bytes_2d_i32(m * n_heads, MLA_KV_LORA_RANK, 2)),
            ],
            signal, wait
        )
    }

    /// Launch latent-sliced Split-KV Absorbed FlashDecoding (`M = 1..8`, `G_H = 4` head reuse).
    ///
    /// Automatically dispatches `split_reduce` when `p.num_splits > 1`.
    pub fn absorbed_decode<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MlaAbsorbedDecodeParams,
        m: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0
                && p.pos_start >= 0
                && p.n_heads > 0
                && (p.n_heads % 4) == 0
                && p.d_nope > 0
                && (p.d_nope % 64) == 0
                && p.num_splits > 0,
            "mla_absorbed_decode invalid args: m={m}, pos={}, heads={}, d_nope={}, splits={}",
            p.pos_start,
            p.n_heads,
            p.d_nope,
            p.num_splits
        );
        let single_split = p.num_splits == 1;
        let wg_h = if single_split {
            p.n_heads.min(32)
        } else {
            p.n_heads.clamp(16, 32)
        };
        let num_h_wgs = ceil_div(p.n_heads, wg_h);
        let mut params = *p;
        if single_split {
            params.part_o = 0;
            params.part_m = 0;
            params.part_l = 0;
        } else {
            params.o_latent = 0;
        }
        params.num_h_wgs = num_h_wgs;
        params.wg_h = wg_h;
        params.d_qk = p.d_nope + MLA_ROPE_DIM;
        dispatch_pod!(
            self.0, sink, hot: HotKernel::MlaAbsorbedDecode { single_split },
            3d(GroupSize::d1((wg_h * 2) as u32), GroupCount::new(1, p.num_splits as u32, (m * num_h_wgs) as u32)),
            &params, if single_split { signal } else { None }, wait
        )?;
        if !single_split {
            sink.append_barrier()?;
            self.split_reduce(
                sink,
                p.part_o,
                p.part_m,
                p.part_l,
                p.o_latent,
                m,
                p.n_heads,
                p.num_splits,
                signal,
                &[],
            )?;
        }
        Ok(())
    }

    /// Launch Split-KV online-softmax reduction (`[m, n_heads, num_splits, 512]` FP32 -> FP16).
    #[expect(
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
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MlaSplitReduce,
            3d(GroupSize::d1(8), GroupCount::new(1, 4, (m * n_heads) as u32)),
            [i32: num_splits, r_ptr: part_l, r_ptr: part_m, r_ptr: part_o,
             w_ptr: (o_latent, bytes_2d_i32(m * n_heads, MLA_KV_LORA_RANK, 2))],
            signal, wait
        )
    }

    /// Launch per-head batched V expansion GEMV reading `W_uv` directly from tiled `kv_b_proj`.
    #[expect(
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
        let num_v_tiles = d_v / 16;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MlaExpandV { is_q8 },
            3d(GroupSize::d1(16), GroupCount::new(ceil_div(num_v_tiles, 4) as u32, n_heads as u32, ceil_div(m, 4) as u32)),
            [
                i32: m, i32: num_v_tiles, i32: (d_nope + d_v) / 16, i32: d_nope / 16,
                r_ptr: kv_b_sc, i32: n_heads, r_ptr: (o_latent, bytes_2d_i32(m * n_heads, MLA_KV_LORA_RANK, 2)),
                r_ptr: kv_b_qw, i32: d_v, w_ptr: (o_h, bytes_2d_i32(m * n_heads, d_v, 2)),
            ],
            signal, wait
        )
    }

    /// Launch XMX DPAS absorbed causal FlashPrefill over the compressed `672 B/tok` KV cache.
    pub fn flash_prefill<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MlaFlashPrefillParams,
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
        let mut params = *p;
        params.kv_b = 0;
        params.state_o = 0;
        params.state_m = 0;
        params.state_l = 0;
        params.d_qk = p.d_nope + MLA_ROPE_DIM;
        params.kv_slab_start = 0;
        params.slab_len = 0;
        params.is_last_slab = 0;
        params.pad = 0;
        dispatch_pod!(
            self.0, sink, hot: HotKernel::MlaFlashPrefill,
            3d(GroupSize::d1(16), GroupCount::new(1, ceil_div(p.m, 16) as u32, p.n_heads as u32)),
            &params, signal, wait
        )
    }

    /// Launch MLA `noaux_tc` MoE router (FP32 sigmoid + bias + group top-2 + top-k + norm + scale).
    pub fn router_noaux_tc<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MlaRouterNoAuxTcParams,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        validate_router_args(p, "mla_router_noaux_tc", false)?;
        let params = MlaRouterNoAuxTcParams {
            logits: 0,
            norm_topk_prob: u32::from(p.norm_topk_prob != 0),
            ..*p
        };
        dispatch_pod!(self.0, sink, hot: HotKernel::MlaRouterNoAuxTc, 2d((64, 1), (1, p.m as u32)), &params, signal, wait)
    }

    /// Launch 2-stage multi-WG `M = 1` MLA `noaux_tc` MoE router across all Xe-cores.
    pub fn router_noaux_tc_m1<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MlaRouterNoAuxTcParams,
        logits_scratch: u64,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        validate_router_args(p, "mla_router_noaux_tc_m1", true)?;
        let k_chunks = p.hidden / 64;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MlaRouterLogitsM1, 2d((16, 1), (1, p.num_experts as u32)),
            [i32: ceil_div(k_chunks, 16), i32: k_chunks, r_ptr: p.gate_w, i32: p.hidden,
             r_ptr: (p.x, bytes_2d_i32(1, p.hidden, 2)),
             w_ptr: (logits_scratch, bytes_2d_i32(1, p.num_experts, 4))],
            None, wait
        )?;
        sink.append_barrier()?;
        let params = MlaRouterNoAuxTcParams {
            x: 0,
            gate_w: 0,
            logits: logits_scratch,
            norm_topk_prob: u32::from(p.norm_topk_prob != 0),
            ..*p
        };
        dispatch_pod!(self.0, sink, hot: HotKernel::MlaRouterSelectM1, 1d(1, 1), &params, signal, &[])
    }

    /// Launch elementwise FP16 SwiGLU (`out = silu(gate) * up`) for Q8 dense/shared MLPs.
    #[expect(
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
        let (num_chunks, bytes) = (inter / 32, bytes_2d_i32(m, inter, 2));
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MlaSiluMulF16,
            2d((16, 1), (ceil_div(num_chunks, 16) as u32, m as u32)),
            [i32: num_chunks, i32: inter, r_ptr: (gate, bytes), r_ptr: (up, bytes), w_ptr: (out, bytes)],
            signal, wait
        )
    }

    /// Launch Q8_0_G32 `c_kv[kv_start..kv_start+n_tokens, 512]` -> FP16 `[n_tokens, 512]` dequantization.
    #[expect(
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
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MlaDequantCKv, 2d((16, 1), (1, n_tokens as u32)),
            [i32: kv_start, r_ptr: c_kv_i8, r_ptr: c_kv_sc,
             w_ptr: (out_f16, bytes_2d_i32(n_tokens, MLA_KV_LORA_RANK, 2))],
            signal, wait
        )
    }

    /// Launch un-absorbed XMX DPAS causal FlashPrefill over one expanded `kv_b` slab
    /// (`(d_nope=192, d_v=256)` for GLM-4.7-Flash or `(d_nope=128, d_v=128)` for DeepSeek-V3).
    pub fn unabsorbed_flash_prefill_slab<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MlaFlashPrefillParams,
        d_v: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let is_d128 = match (p.d_nope, d_v) {
            (192, 256) => false,
            (128, 128) => true,
            _ => {
                return Err(L0Error::InvalidArgument(format!(
                    "mla_unabsorbed_flash_prefill_slab unsupported dims: d_nope={}, d_v={d_v}",
                    p.d_nope
                )));
            }
        };
        ensure_l0_arg!(
            p.m > 0 && p.pos_start >= 0 && p.kv_slab_start >= 0 && p.slab_len > 0 && p.n_heads > 0,
            "mla_unabsorbed_flash_prefill_slab invalid args: m={}, pos={}, kv_start={}, slab_len={}, heads={}",
            p.m, p.pos_start, p.kv_slab_start, p.slab_len, p.n_heads
        );
        let mut params = *p;
        params.q_abs = 0;
        params.c_kv_i8 = 0;
        params.c_kv_sc = 0;
        params.d_qk = 0;
        params.d_nope = 0;
        params.is_last_slab = i32::from(p.is_last_slab != 0);
        params.pad = 0;
        dispatch_pod!(
            self.0, sink, hot: HotKernel::MlaUnabsorbedFlashPrefillSlab { is_d128 },
            3d(GroupSize::d1(if is_d128 { 16 } else { 32 }), GroupCount::new(1, ceil_div(p.m, 64) as u32, p.n_heads as u32)),
            &params, signal, wait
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

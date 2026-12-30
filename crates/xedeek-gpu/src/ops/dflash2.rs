//! DFlash2 speculative block-diffusion drafter ESIMD kernel launchers (`KernelUnit::Dflash2`).

use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::hazard::bytes_2d_i32;
use crate::hot_kernels::HotKernel;
use crate::pack::pod_abi::{
    Dflash2FusedConvFinishRmsnormParams, Dflash2FusedQkvBidirAttnParams,
    Dflash2FusedRmsnormConvPrepParams, Dflash2KvAppendParams, Dflash2RmsnormF32ToF16Params,
};
use crate::{define_args, define_kernel_facade, dispatch_kernel, dispatch_pod, ensure_l0_arg};

const DFLASH2_HEAD_DIM: i32 = 128;
const DFLASH2_CONV_GROUP: i32 = 16;
const DFLASH2_TOPK: i32 = 16;
const DFLASH2_TOPK_BLOCKS: u32 = 32;

define_args! {
    /// Typed arguments for [`Dflash2Kernels::dflash2_fused_conv_proj_prep`].
    pub struct Dflash2FusedConvProjPrepArgs {
        "Normalized input activations `[block_size, hidden]` FP16." norm_x: u64,
        "Base dynamic conv kernel weights." conv_base: u64,
        "Dynamic conv projection weights (`W4A16_G128`)." conv_proj_w: u64,
        "Dynamic conv projection scales." conv_proj_s: u64,
        "Output delta conv kernel buffer." out_delta_kernels: u64,
        "Output prepared conv activations `[block_size, hidden]` FP16." out_conv_f16: u64,
        "Block size (`1..=8`)." block_size: i32,
        "Hidden width (`>= 256`, `% 256 == 0`)." hidden: i32,
    }

    /// Typed arguments for [`Dflash2Kernels::dflash2_topk_candidates`].
    pub struct Dflash2TopkCandidatesArgs {
        "`true` for FP16 logits, `false` for FP32 logits." is_f16: bool,
        "Input logits `[block_size, vocab]`." logits: u64,
        "Output top-16 values `[block_size, 16]` FP32." out_vals: u64,
        "Output top-16 token IDs `[block_size, 16]` i32." out_ids: u64,
        "Optional draft-to-target vocabulary map." draft_vocab_map: Option<u64>,
        "Stage-1 scratch values buffer." scratch_vals: u64,
        "Stage-1 scratch IDs buffer." scratch_ids: u64,
        "Block size / step count (`1..=16`)." block_size: i32,
        "Vocabulary size (`>= 16`)." vocab: i32,
    }

    /// Typed arguments for [`Dflash2Kernels::dflash2_selector_gates`].
    pub struct Dflash2SelectorGatesArgs {
        "Final normalized hidden states `[steps, hidden]` FP16." final_hidden: u64,
        "Selector projection weights `[rank, hidden]`." h_proj: u64,
        "Output selector gates `[steps, rank]` FP32." out_gates: u64,
        "Number of draft steps (`1..=16`)." steps: i32,
        "Selector projection rank (`> 0`)." rank: i32,
        "Hidden width (`>= 64`, `% 64 == 0`)." hidden: i32,
    }
}

#[inline]
fn dflash2_rms_tier(hidden: i32) -> (usize, u32) {
    match hidden {
        ..=2048 => (0, 32),
        2049..=4096 => (1, 64),
        _ => (2, 64),
    }
}

#[inline]
fn power_of_two_mask(cap: i32) -> i32 {
    if cap > 0 && (cap & (cap - 1)) == 0 {
        cap - 1
    } else {
        0
    }
}

#[inline]
fn conv_grid(block_size: i32, hidden: i32, name: &str) -> L0Result<(i32, i32)> {
    ensure_l0_arg!(
        (1..=8).contains(&block_size) && hidden >= 256 && (hidden % 256) == 0,
        "{name} invalid: B={block_size}, hidden={hidden}"
    );
    let num_groups = hidden / DFLASH2_CONV_GROUP;
    Ok((num_groups, num_groups / 16))
}

define_kernel_facade!(
    /// Zero-cost borrowed facade for DFlash2 drafter kernels (`esimd_dflash2.cpp.o`).
    Dflash2Kernels
);

impl Dflash2Kernels<'_> {
    /// Appends `m` projected context K/V rows into per-layer circular `k_ctx`/`v_ctx` buffers.
    pub fn dflash2_kv_append<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &Dflash2KvAppendParams,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            p.m > 0 && p.n_kv_heads > 0 && p.kv_ring_cap >= 0,
            "dflash2_kv_append invalid: m={}, n_kv={}",
            p.m,
            p.n_kv_heads
        );
        let params = Dflash2KvAppendParams {
            kv_dim: p.n_kv_heads * DFLASH2_HEAD_DIM,
            ring_mask: power_of_two_mask(p.kv_ring_cap),
            pad: 0,
            ..*p
        };
        dispatch_pod!(self.0, sink, hot: HotKernel::Dflash2KvAppend, 2d((1, 1), (p.n_kv_heads as u32, p.m as u32)), &params)
    }

    /// FP32 residual -> FP16 RMSNorm (`launch_dflash2_rmsnorm_f32_to_f16_fast`).
    pub fn dflash2_rmsnorm_f32_to_f16<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &Dflash2RmsnormF32ToF16Params,
        m: i32,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && (64..=8192).contains(&p.hidden) && (p.hidden % 64) == 0,
            "dflash2_rmsnorm_f32_to_f16 invalid: m={m}, hidden={}",
            p.hidden
        );
        let (idx, threads) = dflash2_rms_tier(p.hidden);
        let params = Dflash2RmsnormF32ToF16Params {
            chunks: p.hidden / 64,
            inv_hidden: 1.0 / (p.hidden as f32),
            ..*p
        };
        dispatch_pod!(self.0, sink, hot: HotKernel::Dflash2RmsnormF32ToF16 { idx }, 2d((threads, 1), (1, m as u32)), &params)
    }

    /// Fused dynamic conv kernel projection + causal 2-tap conv prepare (`side=0`, `block_size <= 8`).
    pub fn dflash2_fused_conv_proj_prep<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &Dflash2FusedConvProjPrepArgs,
    ) -> L0Result<()> {
        let (num_groups, ng_tiles) =
            conv_grid(p.block_size, p.hidden, "dflash2_fused_conv_proj_prep")?;
        let act = bytes_2d_i32(p.block_size, p.hidden, 2);
        dispatch_kernel!(
            self.0, sink,
            hot: HotKernel::Dflash2FusedConvProjPrep { m_tier: HotKernel::m_tier_148(p.block_size) },
            1d(32, 3 * ng_tiles),
            [i32: ng_tiles, i32: p.hidden, i32: p.hidden / 128, r_ptr: p.conv_proj_w,
             r_ptr: (p.norm_x, act), r_ptr: p.conv_proj_s, i32: num_groups,
             w_ptr: p.out_delta_kernels, r_ptr: p.conv_base, w_ptr: (p.out_conv_f16, act),
             i32: p.block_size]
        )
    }

    /// Fused FP32->FP16 RMSNorm + dynamic conv kernel projection + causal 2-tap conv prepare (`side=0`).
    pub fn dflash2_fused_rmsnorm_conv_prep<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &Dflash2FusedRmsnormConvPrepParams,
        block_size: i32,
    ) -> L0Result<()> {
        if p.conv_base == 0 || p.conv_proj_w == 0 || p.conv_proj_s == 0 {
            return self.dflash2_rmsnorm_f32_to_f16(
                sink,
                &Dflash2RmsnormF32ToF16Params {
                    x_f32: p.residual_f32,
                    weight: p.norm_w,
                    out_f16: p.out_conv_f16,
                    hidden: p.hidden,
                    eps: p.eps,
                    ..Default::default()
                },
                block_size,
            );
        }
        if p.out_norm_f16 != 0 && p.out_norm_f16 != p.out_conv_f16 {
            self.dflash2_rmsnorm_f32_to_f16(
                sink,
                &Dflash2RmsnormF32ToF16Params {
                    x_f32: p.residual_f32,
                    weight: p.norm_w,
                    out_f16: p.out_norm_f16,
                    hidden: p.hidden,
                    eps: p.eps,
                    ..Default::default()
                },
                block_size,
            )?;
            sink.append_barrier()?;
            return self.dflash2_fused_conv_proj_prep(
                sink,
                &Dflash2FusedConvProjPrepArgs {
                    norm_x: p.out_norm_f16,
                    conv_base: p.conv_base,
                    conv_proj_w: p.conv_proj_w,
                    conv_proj_s: p.conv_proj_s,
                    out_delta_kernels: p.out_delta_kernels,
                    out_conv_f16: p.out_conv_f16,
                    block_size,
                    hidden: p.hidden,
                },
            );
        }
        let (num_groups, ng_tiles) =
            conv_grid(block_size, p.hidden, "dflash2_fused_rmsnorm_conv_prep")?;
        let mut params = *p;
        params.ng_tiles = ng_tiles;
        params.chunks64 = p.hidden / 64;
        params.num_k_groups = p.hidden / 128;
        params.num_groups = num_groups;
        params.write_norm = u32::from(p.out_norm_f16 != 0);
        params.inv_hidden = 1.0 / (p.hidden as f32);
        params.block_size = block_size;
        params.pad = 0;
        dispatch_pod!(
            self.0, sink, hot: HotKernel::Dflash2FusedRmsnormConvPrep { m_tier: HotKernel::m_tier_148(block_size) },
            1d(32, 3 * ng_tiles), &params
        )
    }

    /// Fused interleaved-QKV prep (QK-norm + 2D factored RoPE) + bidirectional/causal block attention.
    pub fn dflash2_fused_qkv_bidir_attn_dev<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &Dflash2FusedQkvBidirAttnParams,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=16).contains(&p.block_size)
                && p.n_heads > 0
                && p.n_kv_heads > 0
                && (p.n_heads % p.n_kv_heads) == 0,
            "dflash2_fused_qkv_bidir_attn_dev invalid: B={}",
            p.block_size
        );
        let (q_dim, kv_dim) = (
            p.n_heads * DFLASH2_HEAD_DIM,
            p.n_kv_heads * DFLASH2_HEAD_DIM,
        );
        let mut params = *p;
        params.gqa_ratio = p.n_heads / p.n_kv_heads;
        params.q_dim = q_dim;
        params.kv_dim = kv_dim;
        params.qkv_dim = q_dim + 2 * kv_dim;
        params.eff_window =
            if p.kv_ring_cap > 0 && (p.eff_window <= 0 || p.eff_window >= p.kv_ring_cap) {
                p.kv_ring_cap
            } else {
                p.eff_window
            };
        params.ring_mask = power_of_two_mask(p.kv_ring_cap);
        params.causal_block = u32::from(p.causal_block != 0);
        params.inv_sqrt_d = 1.0f32 / (DFLASH2_HEAD_DIM as f32).sqrt();
        params.pad = 0;
        dispatch_pod!(
            self.0, sink, hot: HotKernel::Dflash2FusedQkvBidirAttnDev,
            2d((16, 1), (p.block_size as u32, p.n_heads as u32)), &params
        )
    }

    /// Fused causal conv finish (`side=1`) + FP32 residual add + next RMSNorm.
    pub fn dflash2_fused_conv_finish_rmsnorm<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &Dflash2FusedConvFinishRmsnormParams,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=16).contains(&p.block_size)
                && (64..=8192).contains(&p.hidden)
                && (p.hidden % 64) == 0,
            "dflash2_fused_conv_finish_rmsnorm invalid: B={}, hidden={}",
            p.block_size,
            p.hidden
        );
        let eff_norm_rows = if p.norm_rows < 0 {
            p.block_size - p.norm_row_offset
        } else {
            p.norm_rows
        };
        let (idx, threads) = dflash2_rms_tier(p.hidden);
        let has_conv = p.base_kernel_finish != 0 && p.delta_kernels != 0;
        let mut params = *p;
        if !has_conv {
            params.base_kernel_finish = 0;
            params.delta_kernels = 0;
        }
        params.num_groups = p.hidden / DFLASH2_CONV_GROUP;
        params.chunks64 = p.hidden / 64;
        params.norm_rows = eff_norm_rows;
        params.inv_hidden = 1.0 / (p.hidden as f32);
        dispatch_pod!(
            self.0, sink, hot: HotKernel::Dflash2FusedConvFinishRmsnorm { idx },
            2d((threads, 1), (1, p.block_size as u32)), &params
        )
    }

    /// Per-position Top-16 candidate extractor for FP16 (`is_f16=true`) or FP32 (`is_f16=false`) logits.
    pub fn dflash2_topk_candidates<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &Dflash2TopkCandidatesArgs,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=16).contains(&p.block_size) && p.vocab >= DFLASH2_TOPK,
            "dflash2_topk_candidates invalid: B={}, vocab={}",
            p.block_size,
            p.vocab
        );
        let logit_eb = if p.is_f16 { 2 } else { 4 };
        let sc_bytes = bytes_2d_i32(p.block_size, DFLASH2_TOPK_BLOCKS as i32 * DFLASH2_TOPK, 4);
        let out_bytes = bytes_2d_i32(p.block_size, DFLASH2_TOPK, 4);
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Dflash2TopkCandidatesStage1 { is_f16: p.is_f16 },
            2d((16, 1), (DFLASH2_TOPK_BLOCKS, p.block_size as u32)),
            [r_ptr: (p.logits, bytes_2d_i32(p.block_size, p.vocab, logit_eb)), i32: p.vocab,
             w_ptr: (p.scratch_vals, sc_bytes), w_ptr: (p.scratch_ids, sc_bytes)]
        )?;
        sink.append_barrier()?;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Dflash2TopkCandidatesStage2 { is_f16: p.is_f16 },
            2d((16, 1), (1, p.block_size as u32)),
            [r_ptr: (p.scratch_vals, sc_bytes), r_ptr: (p.scratch_ids, sc_bytes),
             r_opt: p.draft_vocab_map, w_ptr: (p.out_vals, out_bytes), w_ptr: (p.out_ids, out_bytes)]
        )
    }

    /// GPU selector gate projection: `gates[t, r] = dot(final_hidden[t, :], h_proj[r, :])`.
    pub fn dflash2_selector_gates<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &Dflash2SelectorGatesArgs,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=16).contains(&p.steps) && p.rank > 0 && p.hidden >= 64 && (p.hidden % 64) == 0,
            "dflash2_selector_gates invalid: steps={}, rank={}",
            p.steps,
            p.rank
        );
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Dflash2SelectorGates, 1d(16, (p.rank + 15) / 16),
            [i32: p.rank, r_ptr: p.h_proj, i32: p.hidden, i32: p.steps,
             r_ptr: (p.final_hidden, bytes_2d_i32(p.steps, p.hidden, 2)),
             w_ptr: (p.out_gates, bytes_2d_i32(p.steps, p.rank, 4))]
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dflash2_rms_tier_and_ring_mask_helpers() {
        assert_eq!(dflash2_rms_tier(1024), (0, 32));
        assert_eq!(dflash2_rms_tier(2048), (0, 32));
        assert_eq!(dflash2_rms_tier(2560), (1, 64));
        assert_eq!(dflash2_rms_tier(4096), (1, 64));
        assert_eq!(dflash2_rms_tier(5120), (2, 64));

        assert_eq!(power_of_two_mask(0), 0);
        assert_eq!(power_of_two_mask(1024), 1023);
        assert_eq!(power_of_two_mask(1000), 0);
    }

    #[test]
    fn dflash2_conv_grid_validates_block_and_hidden() {
        assert_eq!(conv_grid(8, 2560, "test").unwrap(), (160, 10));
        assert!(conv_grid(0, 2560, "test").is_err());
        assert!(conv_grid(9, 2560, "test").is_err());
        assert!(conv_grid(4, 128, "test").is_err());
        assert!(conv_grid(4, 300, "test").is_err());
    }
}

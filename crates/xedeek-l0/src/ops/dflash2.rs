//! DFlash2 speculative block-diffusion drafter ESIMD kernel launchers (`KernelUnit::Dflash2`).

use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::hot_kernels::HotKernel;
use crate::pack::pod_abi::{Dflash2FusedRmsnormConvPrepParams, Dflash2RmsnormF32ToF16Params};
use crate::{define_args, define_kernel_facade, dispatch_kernel, ensure_l0_arg};

const DFLASH2_HEAD_DIM: i32 = 128;
const DFLASH2_CONV_GROUP: i32 = 16;
const DFLASH2_TOPK: i32 = 16;
const DFLASH2_TOPK_BLOCKS: u32 = 32;

define_args! {
    /// Typed arguments for [`Dflash2Kernels::dflash2_kv_append`].
    pub struct Dflash2KvAppendArgs {
        "Projected context K/V input buffer `[m, 2 * n_kv_heads * 128]` FP16." kv_in: u64,
        "Optional per-head K RMSNorm weight." k_norm: Option<u64>,
        "Optional 2D factored RoPE low-frequency table." rope_lo: Option<u64>,
        "Optional 2D factored RoPE high-frequency table." rope_hi: Option<u64>,
        "Destination circular K context cache." k_ctx: u64,
        "Destination circular V context cache." v_ctx: u64,
        "Token count to append (`m > 0`)." m: i32,
        "Starting sequence position." pos_start: i32,
        "Number of KV heads (`> 0`)." n_kv_heads: i32,
        "Circular KV ring capacity (`>= 0`, `0` = linear)." kv_ring_cap: i32,
        "RMSNorm epsilon." rms_eps: f32,
    }

    /// Typed arguments for [`Dflash2Kernels::dflash2_rmsnorm_f32_to_f16`].
    pub struct Dflash2RmsnormF32ToF16Args {
        "FP32 input residual buffer `[m, hidden]`." x_f32: u64,
        "RMSNorm weight vector `[hidden]`." weight: u64,
        "FP16 normalized output buffer `[m, hidden]`." out_f16: u64,
        "Row count (`m > 0`)." m: i32,
        "Hidden width (`64..=8192`, `% 64 == 0`)." hidden: i32,
        "RMSNorm epsilon." eps: f32,
    }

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

    /// Typed arguments for [`Dflash2Kernels::dflash2_fused_rmsnorm_conv_prep`].
    pub struct Dflash2FusedRmsnormConvPrepArgs {
        "FP32 input residual buffer `[block_size, hidden]`." residual_f32: u64,
        "RMSNorm weight vector `[hidden]`." norm_w: u64,
        "Optional base dynamic conv kernel weights." conv_base: Option<u64>,
        "Optional dynamic conv projection weights." conv_proj_w: Option<u64>,
        "Optional dynamic conv projection scales." conv_proj_s: Option<u64>,
        "Output delta conv kernel buffer." out_delta_kernels: u64,
        "Output prepared conv activations `[block_size, hidden]` FP16." out_conv_f16: u64,
        "Block size (`1..=8`)." block_size: i32,
        "Hidden width (`>= 256`, `% 256 == 0`)." hidden: i32,
        "RMSNorm epsilon." eps: f32,
        "Optional separate FP16 RMSNorm output buffer." out_norm_f16: Option<u64>,
    }

    /// Typed arguments for [`Dflash2Kernels::dflash2_fused_qkv_bidir_attn_dev`].
    pub struct Dflash2FusedQkvBidirAttnArgs {
        "Interleaved block QKV buffer `[block_size, q_dim + 2 * kv_dim]` FP16." qkv: u64,
        "Optional per-head Q RMSNorm weight." q_norm: Option<u64>,
        "Optional per-head K RMSNorm weight." k_norm: Option<u64>,
        "Optional 2D factored RoPE low-frequency table." rope_lo: Option<u64>,
        "Optional 2D factored RoPE high-frequency table." rope_hi: Option<u64>,
        "Optional cached context K buffer." k_ctx: Option<u64>,
        "Optional cached context V buffer." v_ctx: Option<u64>,
        "Output attention tensor `[block_size, q_dim]` FP16." attn_out: u64,
        "Device-side `[pos_start, ctx_len]` control buffer." pos_ctx_dev: u64,
        "Block size (`1..=16`)." block_size: i32,
        "Number of query heads (`> 0`)." n_heads: i32,
        "Number of KV heads (`> 0`, divides `n_heads`)." n_kv_heads: i32,
        "Effective sliding-window size (`<= 0` = unbounded)." sliding_window: i32,
        "Whether intra-block attention is causal instead of bidirectional." causal_block: bool,
        "Circular KV ring capacity (`0` = linear)." kv_ring_cap: i32,
        "RMSNorm epsilon." rms_eps: f32,
    }

    /// Typed arguments for [`Dflash2Kernels::dflash2_fused_conv_finish_rmsnorm`].
    pub struct Dflash2FusedConvFinishRmsnormArgs {
        "Sublayer output buffer `[block_size, hidden]` FP16." x_in: u64,
        "Optional finish-side base conv kernel weights." base_kernel_finish: Option<u64>,
        "Optional delta conv kernels from prep stage." delta_kernels: Option<u64>,
        "In-place FP32 residual buffer `[block_size, hidden]`." residual_f32: u64,
        "Next-layer RMSNorm weight vector `[hidden]`." norm_w: u64,
        "Output normalized activations FP16." out_norm_f16: u64,
        "Block size (`1..=16`)." block_size: i32,
        "Hidden width (`64..=8192`, `% 64 == 0`)." hidden: i32,
        "RMSNorm epsilon." eps: f32,
        "First row offset to normalize." norm_row_offset: i32,
        "Number of rows to normalize (`< 0` = `block_size - norm_row_offset`)." norm_rows: i32,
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
        p: &Dflash2KvAppendArgs,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            p.m > 0 && p.n_kv_heads > 0 && p.kv_ring_cap >= 0,
            "dflash2_kv_append invalid: m={}, n_kv={}",
            p.m,
            p.n_kv_heads
        );
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Dflash2KvAppend, 2d((1, 1), (p.n_kv_heads as u32, p.m as u32)),
            [i32: p.pos_start, i32: power_of_two_mask(p.kv_ring_cap), i32: p.kv_ring_cap,
             i32: p.n_kv_heads * DFLASH2_HEAD_DIM, i32: p.n_kv_heads, ptr: p.kv_in, opt: p.k_norm,
             opt: p.rope_lo, opt: p.rope_hi, f32: p.rms_eps, ptr: p.k_ctx, ptr: p.v_ctx]
        )
    }

    /// FP32 residual -> FP16 RMSNorm (`launch_dflash2_rmsnorm_f32_to_f16_fast`).
    pub fn dflash2_rmsnorm_f32_to_f16<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &Dflash2RmsnormF32ToF16Args,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            p.m > 0 && (64..=8192).contains(&p.hidden) && (p.hidden % 64) == 0,
            "dflash2_rmsnorm_f32_to_f16 invalid: m={}, hidden={}",
            p.m,
            p.hidden
        );
        let (idx, threads) = dflash2_rms_tier(p.hidden);
        let params = Dflash2RmsnormF32ToF16Params {
            x_f32: p.x_f32,
            weight: p.weight,
            out_f16: p.out_f16,
            hidden: p.hidden,
            chunks: p.hidden / 64,
            inv_hidden: 1.0 / (p.hidden as f32),
            eps: p.eps,
        };
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Dflash2RmsnormF32ToF16 { idx }, 2d((threads, 1), (1, p.m as u32)),
            [pod: &params.to_le_bytes()]
        )
    }

    /// Fused dynamic conv kernel projection + causal 2-tap conv prepare (`side=0`, `block_size <= 8`).
    pub fn dflash2_fused_conv_proj_prep<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &Dflash2FusedConvProjPrepArgs,
    ) -> L0Result<()> {
        let (num_groups, ng_tiles) =
            conv_grid(p.block_size, p.hidden, "dflash2_fused_conv_proj_prep")?;
        dispatch_kernel!(
            self.0, sink,
            hot: HotKernel::Dflash2FusedConvProjPrep { b_idx: (p.block_size - 1) as usize },
            1d(32, 3 * ng_tiles),
            [i32: ng_tiles, i32: p.hidden, i32: p.hidden / 128, ptr: p.conv_proj_w, ptr: p.norm_x,
             ptr: p.conv_proj_s, i32: num_groups, ptr: p.out_delta_kernels, ptr: p.conv_base, ptr: p.out_conv_f16]
        )
    }

    /// Fused FP32->FP16 RMSNorm + dynamic conv kernel projection + causal 2-tap conv prepare (`side=0`).
    pub fn dflash2_fused_rmsnorm_conv_prep<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &Dflash2FusedRmsnormConvPrepArgs,
    ) -> L0Result<()> {
        let (Some(cb), Some(cpw), Some(cps)) = (p.conv_base, p.conv_proj_w, p.conv_proj_s) else {
            return self.dflash2_rmsnorm_f32_to_f16(
                sink,
                &Dflash2RmsnormF32ToF16Args {
                    x_f32: p.residual_f32,
                    weight: p.norm_w,
                    out_f16: p.out_conv_f16,
                    m: p.block_size,
                    hidden: p.hidden,
                    eps: p.eps,
                },
            );
        };
        if let Some(norm_out) = p.out_norm_f16.filter(|&ptr| ptr != p.out_conv_f16) {
            self.dflash2_rmsnorm_f32_to_f16(
                sink,
                &Dflash2RmsnormF32ToF16Args {
                    x_f32: p.residual_f32,
                    weight: p.norm_w,
                    out_f16: norm_out,
                    m: p.block_size,
                    hidden: p.hidden,
                    eps: p.eps,
                },
            )?;
            return self.dflash2_fused_conv_proj_prep(
                sink,
                &Dflash2FusedConvProjPrepArgs {
                    norm_x: norm_out,
                    conv_base: cb,
                    conv_proj_w: cpw,
                    conv_proj_s: cps,
                    out_delta_kernels: p.out_delta_kernels,
                    out_conv_f16: p.out_conv_f16,
                    block_size: p.block_size,
                    hidden: p.hidden,
                },
            );
        }
        let (num_groups, ng_tiles) =
            conv_grid(p.block_size, p.hidden, "dflash2_fused_rmsnorm_conv_prep")?;
        let params = Dflash2FusedRmsnormConvPrepParams {
            residual_f32: p.residual_f32,
            norm_w: p.norm_w,
            conv_base: cb,
            conv_proj_w: cpw,
            conv_proj_s: cps,
            out_delta_kernels: p.out_delta_kernels,
            out_conv_f16: p.out_conv_f16,
            out_norm_f16: p.out_norm_f16.unwrap_or(0),
            ng_tiles,
            hidden: p.hidden,
            chunks64: p.hidden / 64,
            num_k_groups: p.hidden / 128,
            num_groups,
            write_norm: u32::from(p.out_norm_f16.is_some()),
            inv_hidden: 1.0 / (p.hidden as f32),
            eps: p.eps,
        };
        dispatch_kernel!(
            self.0, sink,
            hot: HotKernel::Dflash2FusedRmsnormConvPrep { b_idx: (p.block_size - 1) as usize },
            1d(32, 3 * ng_tiles),
            [pod: &params.to_le_bytes()]
        )
    }

    /// Fused interleaved-QKV prep (QK-norm + 2D factored RoPE) + bidirectional/causal block attention.
    pub fn dflash2_fused_qkv_bidir_attn_dev<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &Dflash2FusedQkvBidirAttnArgs,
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
        let eff_window =
            if p.kv_ring_cap > 0 && (p.sliding_window <= 0 || p.sliding_window >= p.kv_ring_cap) {
                p.kv_ring_cap
            } else {
                p.sliding_window
            };
        let params = crate::pack::pod_abi::Dflash2FusedQkvBidirAttnParams {
            qkv: p.qkv,
            q_norm: p.q_norm.unwrap_or(0),
            k_norm: p.k_norm.unwrap_or(0),
            rope_lo: p.rope_lo.unwrap_or(0),
            rope_hi: p.rope_hi.unwrap_or(0),
            k_ctx: p.k_ctx.unwrap_or(0),
            v_ctx: p.v_ctx.unwrap_or(0),
            attn_out: p.attn_out,
            pos_ctx_dev: p.pos_ctx_dev,
            block_size: p.block_size,
            n_heads: p.n_heads,
            n_kv_heads: p.n_kv_heads,
            gqa_ratio: p.n_heads / p.n_kv_heads,
            q_dim,
            kv_dim,
            qkv_dim: q_dim + 2 * kv_dim,
            eff_window,
            kv_ring_cap: p.kv_ring_cap,
            ring_mask: power_of_two_mask(p.kv_ring_cap),
            causal_block: u32::from(p.causal_block),
            rms_eps: p.rms_eps,
            inv_sqrt_d: 1.0f32 / (DFLASH2_HEAD_DIM as f32).sqrt(),
            pad: 0,
        };
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Dflash2FusedQkvBidirAttnDev,
            2d((16, 1), (p.block_size as u32, p.n_heads as u32)),
            [pod: &params.to_le_bytes()]
        )
    }

    /// Fused causal conv finish (`side=1`) + FP32 residual add + next RMSNorm.
    pub fn dflash2_fused_conv_finish_rmsnorm<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &Dflash2FusedConvFinishRmsnormArgs,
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
        let has_conv = p.base_kernel_finish.is_some() && p.delta_kernels.is_some();
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Dflash2FusedConvFinishRmsnorm { idx, has_conv },
            2d((threads, 1), (1, p.block_size as u32)),
            [i32: p.hidden,
             if has_conv => { i32: p.hidden / DFLASH2_CONV_GROUP },
             i32: p.norm_row_offset, i32: eff_norm_rows, i32: p.hidden / 64, ptr: p.x_in,
             if has_conv => { opt: p.base_kernel_finish, opt: p.delta_kernels },
             ptr: p.residual_f32, ptr: p.norm_w, f32: 1.0 / (p.hidden as f32), f32: p.eps, ptr: p.out_norm_f16]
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
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Dflash2TopkCandidatesStage1 { is_f16: p.is_f16 },
            2d((16, 1), (DFLASH2_TOPK_BLOCKS, p.block_size as u32)),
            [ptr: p.logits, i32: p.vocab, ptr: p.scratch_vals, ptr: p.scratch_ids]
        )?;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Dflash2TopkCandidatesStage2 { is_f16: p.is_f16 },
            2d((16, 1), (1, p.block_size as u32)),
            [ptr: p.scratch_vals, ptr: p.scratch_ids, opt: p.draft_vocab_map, ptr: p.out_vals, ptr: p.out_ids]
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
            [i32: p.rank, ptr: p.h_proj, i32: p.hidden, i32: p.steps, ptr: p.final_hidden, ptr: p.out_gates]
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

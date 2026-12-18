//! DFlash2 speculative block-diffusion drafter ESIMD kernel launchers (`KernelUnit::Dflash2`).

use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::hot_kernels::HotKernel;
use crate::{define_kernel_facade, dispatch_kernel, ensure_l0_arg};

const DFLASH2_HEAD_DIM: i32 = 128;
const DFLASH2_CONV_GROUP: i32 = 16;
const DFLASH2_TOPK: i32 = 16;
const DFLASH2_TOPK_BLOCKS: u32 = 32;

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
        kv_in: u64,
        k_norm: Option<u64>,
        rope_lo: Option<u64>,
        rope_hi: Option<u64>,
        k_ctx: u64,
        v_ctx: u64,
        m: i32,
        pos_start: i32,
        n_kv_heads: i32,
        kv_ring_cap: i32,
        rms_eps: f32,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && n_kv_heads > 0 && kv_ring_cap >= 0,
            "dflash2_kv_append invalid: m={m}, n_kv={n_kv_heads}"
        );
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Dflash2KvAppend, 2d((1, 1), (n_kv_heads as u32, m as u32)),
            [i32: pos_start, i32: power_of_two_mask(kv_ring_cap), i32: kv_ring_cap,
             i32: n_kv_heads * DFLASH2_HEAD_DIM, i32: n_kv_heads, ptr: kv_in, opt: k_norm,
             opt: rope_lo, opt: rope_hi, f32: rms_eps, ptr: k_ctx, ptr: v_ctx]
        )
    }

    /// FP32 residual -> FP16 RMSNorm (`launch_dflash2_rmsnorm_f32_to_f16_fast`).
    pub fn dflash2_rmsnorm_f32_to_f16<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x_f32: u64,
        weight: u64,
        out_f16: u64,
        m: i32,
        hidden: i32,
        eps: f32,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && (64..=8192).contains(&hidden) && (hidden % 64) == 0,
            "dflash2_rmsnorm_f32_to_f16 invalid: m={m}, hidden={hidden}"
        );
        let (idx, threads) = dflash2_rms_tier(hidden);
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Dflash2RmsnormF32ToF16 { idx }, 2d((threads, 1), (1, m as u32)),
            [ptr: x_f32, i32: hidden, ptr: out_f16, i32: hidden / 64, ptr: weight,
             f32: 1.0 / (hidden as f32), f32: eps]
        )
    }

    /// Fused dynamic conv kernel projection + causal 2-tap conv prepare (`side=0`, `block_size <= 8`).
    pub fn dflash2_fused_conv_proj_prep<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        norm_x: u64,
        conv_base: u64,
        conv_proj_w: u64,
        conv_proj_s: u64,
        out_delta_kernels: u64,
        out_conv_f16: u64,
        block_size: i32,
        hidden: i32,
    ) -> L0Result<()> {
        let (num_groups, ng_tiles) = conv_grid(block_size, hidden, "dflash2_fused_conv_proj_prep")?;
        dispatch_kernel!(
            self.0, sink,
            hot: HotKernel::Dflash2FusedConvProjPrep { b_idx: (block_size - 1) as usize },
            1d(32, 3 * ng_tiles),
            [i32: ng_tiles, i32: hidden, i32: hidden / 128, ptr: conv_proj_w, ptr: norm_x,
             ptr: conv_proj_s, i32: num_groups, ptr: out_delta_kernels, ptr: conv_base, ptr: out_conv_f16]
        )
    }

    /// Fused FP32->FP16 RMSNorm + dynamic conv kernel projection + causal 2-tap conv prepare (`side=0`).
    pub fn dflash2_fused_rmsnorm_conv_prep<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        residual_f32: u64,
        norm_w: u64,
        conv_base: Option<u64>,
        conv_proj_w: Option<u64>,
        conv_proj_s: Option<u64>,
        out_delta_kernels: u64,
        out_conv_f16: u64,
        block_size: i32,
        hidden: i32,
        eps: f32,
        out_norm_f16: Option<u64>,
    ) -> L0Result<()> {
        let (Some(cb), Some(cpw), Some(cps)) = (conv_base, conv_proj_w, conv_proj_s) else {
            return self.dflash2_rmsnorm_f32_to_f16(
                sink,
                residual_f32,
                norm_w,
                out_conv_f16,
                block_size,
                hidden,
                eps,
            );
        };
        if let Some(norm_out) = out_norm_f16.filter(|&p| p != out_conv_f16) {
            self.dflash2_rmsnorm_f32_to_f16(
                sink,
                residual_f32,
                norm_w,
                norm_out,
                block_size,
                hidden,
                eps,
            )?;
            return self.dflash2_fused_conv_proj_prep(
                sink,
                norm_out,
                cb,
                cpw,
                cps,
                out_delta_kernels,
                out_conv_f16,
                block_size,
                hidden,
            );
        }
        let (num_groups, ng_tiles) =
            conv_grid(block_size, hidden, "dflash2_fused_rmsnorm_conv_prep")?;
        dispatch_kernel!(
            self.0, sink,
            hot: HotKernel::Dflash2FusedRmsnormConvPrep { b_idx: (block_size - 1) as usize },
            1d(32, 3 * ng_tiles),
            [i32: ng_tiles, i32: hidden, i32: hidden / 64, ptr: residual_f32, f32: 1.0 / (hidden as f32),
             f32: eps, i32: hidden / 128, ptr: cpw, ptr: norm_w, ptr: cps, i32: num_groups,
             ptr: out_delta_kernels, ptr: cb, bool: out_norm_f16.is_some(), opt: out_norm_f16, ptr: out_conv_f16]
        )
    }

    /// Fused interleaved-QKV prep (QK-norm + 2D factored RoPE) + bidirectional/causal block attention.
    pub fn dflash2_fused_qkv_bidir_attn_dev<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        qkv: u64,
        q_norm: Option<u64>,
        k_norm: Option<u64>,
        rope_lo: Option<u64>,
        rope_hi: Option<u64>,
        k_ctx: Option<u64>,
        v_ctx: Option<u64>,
        attn_out: u64,
        pos_ctx_dev: u64,
        block_size: i32,
        n_heads: i32,
        n_kv_heads: i32,
        sliding_window: i32,
        causal_block: bool,
        kv_ring_cap: i32,
        rms_eps: f32,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=16).contains(&block_size)
                && n_heads > 0
                && n_kv_heads > 0
                && (n_heads % n_kv_heads) == 0,
            "dflash2_fused_qkv_bidir_attn_dev invalid: B={block_size}"
        );
        let (q_dim, kv_dim) = (n_heads * DFLASH2_HEAD_DIM, n_kv_heads * DFLASH2_HEAD_DIM);
        let eff_window =
            if kv_ring_cap > 0 && (sliding_window <= 0 || sliding_window >= kv_ring_cap) {
                kv_ring_cap
            } else {
                sliding_window
            };
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Dflash2FusedQkvBidirAttnDev,
            2d((16, 1), (block_size as u32, n_heads as u32)),
            [i32: n_heads / n_kv_heads, ptr: pos_ctx_dev, i32: eff_window, bool: causal_block,
             i32: block_size, ptr: qkv, i32: q_dim + 2 * kv_dim, opt: q_norm, opt: rope_lo, opt: rope_hi,
             f32: rms_eps, f32: 1.0f32 / (DFLASH2_HEAD_DIM as f32).sqrt(), i32: power_of_two_mask(kv_ring_cap),
             i32: kv_ring_cap, i32: n_kv_heads, opt: k_ctx, opt: v_ctx, i32: q_dim, i32: kv_dim,
             opt: k_norm, i32: n_heads, ptr: attn_out]
        )
    }

    /// Fused causal conv finish (`side=1`) + FP32 residual add + next RMSNorm.
    pub fn dflash2_fused_conv_finish_rmsnorm<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x_in: u64,
        base_kernel_finish: Option<u64>,
        delta_kernels: Option<u64>,
        residual_f32: u64,
        norm_w: u64,
        out_norm_f16: u64,
        block_size: i32,
        hidden: i32,
        eps: f32,
        norm_row_offset: i32,
        norm_rows: i32,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=16).contains(&block_size) && (64..=8192).contains(&hidden) && (hidden % 64) == 0,
            "dflash2_fused_conv_finish_rmsnorm invalid: B={block_size}, hidden={hidden}"
        );
        let eff_norm_rows = if norm_rows < 0 {
            block_size - norm_row_offset
        } else {
            norm_rows
        };
        let (idx, threads) = dflash2_rms_tier(hidden);
        let has_conv = base_kernel_finish.is_some() && delta_kernels.is_some();
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Dflash2FusedConvFinishRmsnorm { idx, has_conv },
            2d((threads, 1), (1, block_size as u32)),
            [i32: hidden,
             if has_conv => { i32: hidden / DFLASH2_CONV_GROUP },
             i32: norm_row_offset, i32: eff_norm_rows, i32: hidden / 64, ptr: x_in,
             if has_conv => { opt: base_kernel_finish, opt: delta_kernels },
             ptr: residual_f32, ptr: norm_w, f32: 1.0 / (hidden as f32), f32: eps, ptr: out_norm_f16]
        )
    }

    /// Per-position Top-16 candidate extractor for FP16 (`is_f16=true`) or FP32 (`is_f16=false`) logits.
    pub fn dflash2_topk_candidates<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        is_f16: bool,
        logits: u64,
        out_vals: u64,
        out_ids: u64,
        draft_vocab_map: Option<u64>,
        scratch_vals: u64,
        scratch_ids: u64,
        block_size: i32,
        vocab: i32,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=16).contains(&block_size) && vocab >= DFLASH2_TOPK,
            "dflash2_topk_candidates invalid: B={block_size}, vocab={vocab}"
        );
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Dflash2TopkCandidatesStage1 { is_f16 },
            2d((16, 1), (DFLASH2_TOPK_BLOCKS, block_size as u32)),
            [ptr: logits, i32: vocab, ptr: scratch_vals, ptr: scratch_ids]
        )?;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Dflash2TopkCandidatesStage2 { is_f16 },
            2d((16, 1), (1, block_size as u32)),
            [ptr: scratch_vals, ptr: scratch_ids, opt: draft_vocab_map, ptr: out_vals, ptr: out_ids]
        )
    }

    /// GPU selector gate projection: `gates[t, r] = dot(final_hidden[t, :], h_proj[r, :])`.
    pub fn dflash2_selector_gates<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        final_hidden: u64,
        h_proj: u64,
        out_gates: u64,
        steps: i32,
        rank: i32,
        hidden: i32,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=16).contains(&steps) && rank > 0 && hidden >= 64 && (hidden % 64) == 0,
            "dflash2_selector_gates invalid: steps={steps}, rank={rank}"
        );
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Dflash2SelectorGates, 1d(16, (rank + 15) / 16),
            [i32: rank, ptr: h_proj, i32: hidden, i32: steps, ptr: final_hidden, ptr: out_gates]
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

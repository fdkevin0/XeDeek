//! Built-in 3L DSpark MTP drafter ESIMD kernel launchers (`KernelUnit::LoopOps`),
//! extending [`LoopKernels`].

use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::loop_ops::LoopKernels;
use crate::ops_common::check_gqa_dims;
use crate::unit::KernelUnit;
use crate::{dispatch_kernel, ensure_l0_arg};

/// Fixed DSpark speculative block size (1 anchor + up to 7 masked positions).
pub const DSPARK_BLOCK_SIZE: usize = 8;
/// Maximum number of draft tokens proposed per DSpark block step.
pub const DSPARK_MAX_DRAFTS: usize = 7;
/// Feature ring indexed by `(pos_start + b) & 15` in DSpark mix and Markov kernels.
pub const DSPARK_RING_SLOTS: usize = 16;
/// The Markov output projection unconditionally reads four 64-lane vectors per row.
pub const DSPARK_MARKOV_RANK: usize = 256;
/// Candidate vocabulary width reranked per Markov step in DSpark.
pub const DSPARK_CANDS: usize = 256;

// RoPE, cache writes and attention always transfer two 64-lane vectors per head.
const DSPARK_HEAD_DIM: i32 = 128;

fn block_dims(
    block_size: i32,
    n_heads: i32,
    n_kv: i32,
    head_dim: i32,
    pos_start: i32,
) -> L0Result<(i32, i32)> {
    check_gqa_dims("inkling_dspark", block_size, n_heads, n_kv)?;
    ensure_l0_arg!(
        head_dim == DSPARK_HEAD_DIM
            && block_size <= DSPARK_BLOCK_SIZE as i32
            && pos_start >= 0
            && pos_start.checked_add(block_size - 1).is_some()
            && i64::from(n_heads) + 2 * i64::from(n_kv) <= i64::from(i32::MAX / DSPARK_HEAD_DIM),
        "inkling_dspark invalid QKV: B={block_size}, heads={n_heads}, kv={n_kv}, dim={head_dim}, pos={pos_start}"
    );
    Ok((n_heads * head_dim, n_kv * head_dim))
}

fn swiglu_groups(block_size: i32, inter: i32) -> L0Result<i32> {
    // The kernel divides the group ID by inter / 64 and indexes rows of 2 * inter.
    ensure_l0_arg!(
        (1..=DSPARK_BLOCK_SIZE as i32).contains(&block_size)
            && (1..=i32::MAX / 2).contains(&inter)
            && inter % 64 == 0,
        "inkling_dspark_swiglu invalid: B={block_size}, inter={inter}"
    );
    Ok(block_size * (inter / 64))
}

fn markov_output_dim(hidden: i32, rank: i32) -> L0Result<i32> {
    ensure_l0_arg!(
        hidden > 0 && hidden % 64 == 0 && rank == DSPARK_MARKOV_RANK as i32,
        "inkling_dspark_markov invalid: hidden={hidden}, rank={rank}"
    );
    Ok(3 * rank)
}

impl LoopKernels<'_> {
    /// Mixes 4 target tap hidden states `[4, tap_stride, hidden]` using `fuse_alpha[4, 4]`
    /// and per-stream `dflare_norm`, writing layers `0..2` to `out_mix` and layer `3` to `f_ring`.
    pub fn inkling_dspark_mix<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        taps: u64,
        b_count: i32,
        tap_stride: i32,
        fuse_alpha: u64,
        n0: u64,
        n1: u64,
        n2: u64,
        n3: u64,
        out_mix: u64,
        f_ring: u64,
        hidden: i32,
        eps: f32,
        pos_start: i32,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=DSPARK_RING_SLOTS as i32).contains(&b_count)
                && tap_stride >= b_count && tap_stride <= (i32::MAX - (b_count - 1)) / 3
                && hidden > 0 && hidden % 16 == 0
                && pos_start >= 0 && pos_start.checked_add(b_count - 1).is_some(),
            "inkling_dspark_mix invalid: B={b_count}, stride={tap_stride}, hidden={hidden}, pos={pos_start}"
        );
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &["launch_inkling_dspark_mix"]),
            1d(16, b_count * 4),
            [ptr: fuse_alpha, ptr: n0, ptr: n1, ptr: n2, ptr: n3, ptr: taps, i32: tap_stride,
             i32: hidden, f32: eps, ptr: f_ring, i32: pos_start, ptr: out_mix, i32: b_count]
        )
    }

    /// Applies per-head K RMSNorm + NeoX RoPE and stores context K/V into DSpark KV cache.
    pub fn inkling_dspark_store_ctx_kv<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        kv_in: u64,
        k_norm_ctx: u64,
        rope_cos: u64,
        rope_sin: u64,
        k_cache: u64,
        v_cache: u64,
        b_count: i32,
        n_kv: i32,
        head_dim: i32,
        cap: i32,
        eps: f32,
        pos_start: i32,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            head_dim == DSPARK_HEAD_DIM
                && n_kv > 0 && n_kv <= i32::MAX / (2 * DSPARK_HEAD_DIM)
                && b_count > 0 && b_count <= cap && b_count.checked_mul(n_kv).is_some()
                && pos_start >= 0 && pos_start.checked_add(b_count - 1).is_some(),
            "inkling_dspark_store_ctx_kv invalid: B={b_count}, kv={n_kv}, dim={head_dim}, cap={cap}, pos={pos_start}"
        );
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &["launch_inkling_dspark_store_ctx_kv"]),
            1d(1, b_count * n_kv),
            [i32: n_kv, i32: pos_start, i32: cap, ptr: kv_in, i32: n_kv * head_dim, i32: head_dim,
             ptr: k_cache, ptr: v_cache, f32: eps, ptr: k_norm_ctx, ptr: rope_cos, i32: head_dim / 2, ptr: rope_sin]
        )
    }

    /// Initializes 8-row DSpark block: row 0 = `rmsnorm(embed[anchor_tok], embed_norm)`, rows 1..7 = `mask_embed`.
    pub fn inkling_dspark_init_block<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        h_embed_tokens: u64,
        embed_norm: u64,
        mask_embed: u64,
        anchor_tok: i32,
        block_x: u64,
        block_size: i32,
        hidden: i32,
        eps: f32,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            anchor_tok >= 0 && (1..=DSPARK_BLOCK_SIZE as i32).contains(&block_size)
                && hidden > 0 && hidden % 16 == 0,
            "inkling_dspark_init_block invalid: anchor={anchor_tok}, B={block_size}, hidden={hidden}"
        );
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &["launch_inkling_dspark_init_block"]),
            1d(16, block_size),
            [ptr: block_x, i32: hidden, ptr: h_embed_tokens, i32: anchor_tok, f32: eps,
             ptr: embed_norm, ptr: mask_embed]
        )
    }

    /// In-place per-head Q/K RMSNorm + NeoX RoPE on 8-row DSpark block QKV `[B, q_dim + 2*kv_dim]`.
    pub fn inkling_dspark_block_qk_rope<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        qkv: u64,
        q_norm: u64,
        k_norm: u64,
        rope_cos: u64,
        rope_sin: u64,
        block_size: i32,
        n_heads: i32,
        n_kv: i32,
        head_dim: i32,
        eps: f32,
        pos_start: i32,
    ) -> L0Result<()> {
        let (q_dim, kv_dim) = block_dims(block_size, n_heads, n_kv, head_dim, pos_start)?;
        let total_h = n_heads + n_kv;
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &["launch_inkling_dspark_block_qk_rope"]),
            1d(1, block_size * total_h),
            [i32: total_h, i32: pos_start, i32: n_heads, ptr: qkv, i32: q_dim + 2 * kv_dim,
             i32: head_dim, i32: q_dim, ptr: q_norm, ptr: k_norm, f32: eps, ptr: rope_cos,
             i32: head_dim / 2, ptr: rope_sin]
        )
    }

    /// Bidirectional block attention attending over cached context KV `[first..pos_start)` + block rows.
    pub fn inkling_dspark_attn<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        qkv: u64,
        k_cache: u64,
        v_cache: u64,
        attn_out: u64,
        block_size: i32,
        n_heads: i32,
        n_kv: i32,
        head_dim: i32,
        cap: i32,
        max_win: i32,
        pos_start: i32,
    ) -> L0Result<()> {
        let (q_dim, kv_dim) = block_dims(block_size, n_heads, n_kv, head_dim, pos_start)?;
        ensure_l0_arg!(
            cap > 0 && max_win >= 0 && max_win.min(pos_start) <= cap,
            "inkling_dspark_attn invalid cache: cap={cap}, max_win={max_win}, pos={pos_start}"
        );
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &["launch_inkling_dspark_attn"]),
            1d(1, block_size * n_heads),
            [i32: n_heads, i32: n_heads / n_kv, ptr: qkv, i32: q_dim + 2 * kv_dim, i32: head_dim,
             i32: pos_start, i32: max_win, i32: cap, i32: n_kv, ptr: k_cache, ptr: v_cache,
             i32: block_size, i32: q_dim, i32: kv_dim, ptr: attn_out]
        )
    }

    /// Standard SwiGLU on contiguous `[B, 2*inter] -> [B, inter]`.
    pub fn inkling_dspark_swiglu<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        gu: u64,
        out: u64,
        block_size: i32,
        inter: i32,
    ) -> L0Result<()> {
        let groups = swiglu_groups(block_size, inter)?;
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &["launch_inkling_dspark_swiglu"]),
            1d(1, groups),
            [i32: inter, ptr: gu, ptr: out]
        )
    }

    /// Precomputes Markov RNN inputs `c_f`, `c_h`, and zeroes `state[rank]`.
    pub fn inkling_dspark_markov_pre<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        f_ring: u64,
        normed_h: u64,
        rnn_w_f: u64,
        rnn_w_h: u64,
        c_f: u64,
        c_h: u64,
        state: u64,
        num_drafts: i32,
        hidden: i32,
        rank: i32,
        pos_start: i32,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=DSPARK_MAX_DRAFTS as i32).contains(&num_drafts) && pos_start >= 0,
            "inkling_dspark_markov_pre invalid: drafts={num_drafts}, pos={pos_start}"
        );
        let out_dim = markov_output_dim(hidden, rank)?;
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &["launch_inkling_dspark_markov_pre"]),
            1d(1, out_dim),
            [i32: rank, ptr: state, i32: pos_start, ptr: f_ring, i32: hidden, ptr: rnn_w_f, ptr: c_f,
             ptr: rnn_w_h, i32: num_drafts, ptr: normed_h, ptr: c_h, i32: out_dim]
        )
    }

    /// Extracts striped Top-256 candidate values & IDs from FP16 base logits `[num_drafts, vocab_stride]`.
    pub fn inkling_dspark_topk256_f16<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        base_logits_f16: u64,
        cand_val: u64,
        cand_tok: u64,
        num_drafts: i32,
        vocab_stride: i32,
        argmax_vocab: i32,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=DSPARK_MAX_DRAFTS as i32).contains(&num_drafts)
                && (1..=vocab_stride).contains(&argmax_vocab),
            "inkling_dspark_topk256 invalid: drafts={num_drafts}, stride={vocab_stride}, vocab={argmax_vocab}"
        );
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &["launch_inkling_dspark_topk256_f16"]),
            1d(1, num_drafts * 32),
            [ptr: base_logits_f16, i32: vocab_stride, i32: argmax_vocab, ptr: cand_val, ptr: cand_tok]
        )
    }

    /// 3-stage sequential Markov RNN step reading pinned-DDR5 `markov_w1[prev_tok]` -> `delta_h[hidden]`.
    pub fn inkling_dspark_markov_step<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        h_markov_w1: u64,
        rnn_w_sp: u64,
        rnn_bias: u64,
        c_h_i: u64,
        c_f: u64,
        hidden_out_w: u64,
        hidden_out_b: u64,
        prev_tok_dev: u64,
        state: u64,
        raw_rnn: u64,
        delta_h: u64,
        hidden: i32,
        rank: i32,
    ) -> L0Result<()> {
        let pfx = "launch_inkling_dspark_markov_step";
        let out_dim = markov_output_dim(hidden, rank)?;
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &[pfx, "nd_itemILi1EEEE_"]), 1d(1, out_dim),
            [ptr: prev_tok_dev, ptr: h_markov_w1, i32: rank, ptr: rnn_w_sp, ptr: state, ptr: raw_rnn,
             ptr: rnn_bias, ptr: c_h_i, ptr: c_f]
        )?;
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &[pfx, "nd_itemILi1EEEE0_"]), 1d(1, rank / 64),
            [ptr: raw_rnn, i32: rank, ptr: state]
        )?;
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &[pfx, "nd_itemILi1EEEE1_"]), 1d(1, hidden / 4),
            [ptr: raw_rnn, i32: rank, ptr: hidden_out_w, ptr: delta_h, ptr: hidden_out_b]
        )
    }

    /// 2-stage Top-256 Markov rerank using shared Target `W4A16` `lm_head` -> argmax `out_tok[0]`.
    pub fn inkling_dspark_markov_rerank_argmax<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        lm_head_w: u64,
        lm_head_s: u64,
        delta_h: u64,
        cand_val: u64,
        cand_tok: u64,
        cand_scores: u64,
        out_tok: u64,
        hidden: i32,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            hidden > 0 && hidden % 128 == 0,
            "inkling_dspark_markov_rerank_argmax invalid: hidden={hidden}"
        );
        let pfx = "launch_inkling_dspark_markov_rerank_argmax";
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &[pfx, "nd_itemILi1EEEE_"]), 1d(1, DSPARK_CANDS),
            [ptr: cand_tok, i32: hidden / 128, ptr: lm_head_s, ptr: lm_head_w, ptr: delta_h,
             ptr: cand_scores, ptr: cand_val]
        )?;
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &[pfx, "nd_itemILi1EEEE0_"]), 1d(1, 1),
            [ptr: cand_scores, ptr: cand_tok, ptr: out_tok]
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dspark_block_requires_integral_gqa_and_fixed_width() {
        assert_eq!(block_dims(8, 12, 3, 128, 0).unwrap(), (1536, 384));
        assert!(block_dims(8, 12, 0, 128, 0).is_err());
        assert!(block_dims(8, 12, 5, 128, 0).is_err());
        assert!(block_dims(8, 12, 3, 64, 0).is_err());
        assert!(block_dims(8, 12, 3, 128, -1).is_err());
    }

    #[test]
    fn dspark_vector_kernels_require_complete_rows() {
        assert_eq!(swiglu_groups(8, 128).unwrap(), 16);
        assert!(swiglu_groups(8, 32).is_err());
        assert!(swiglu_groups(8, 96).is_err());
        assert_eq!(markov_output_dim(2304, 256).unwrap(), 768);
        assert!(markov_output_dim(2304, 128).is_err());
        assert!(markov_output_dim(2304, 512).is_err());
        assert!(markov_output_dim(2305, 256).is_err());
    }
}

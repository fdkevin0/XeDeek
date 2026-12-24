//! Built-in 3L DSpark MTP drafter ESIMD kernel launchers (`KernelUnit::LoopOps`),
//! extending [`LoopKernels`].

use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::loop_ops::LoopKernels;
use crate::ops_common::check_gqa_dims;
use crate::pack::pod_abi::{DsparkAttnParams, DsparkInitBlockParams, DsparkTopk256F16Params};
use crate::unit::KernelUnit;
use crate::{define_args, dispatch_kernel, ensure_l0_arg};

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

define_args! {
    /// Typed arguments for [`LoopKernels::inkling_dspark_mix`].
    pub struct DsparkMixArgs {
        "Target tap hidden states `[4, tap_stride, hidden]` FP16." taps: u64,
        "Number of tokens in wave (`1..=16`)." b_count: i32,
        "Tap token stride (`>= b_count`)." tap_stride: i32,
        "Mixing weights `[4, 4]`." fuse_alpha: u64,
        "Layer-0 `dflare_norm` weights." n0: u64,
        "Layer-1 `dflare_norm` weights." n1: u64,
        "Layer-2 `dflare_norm` weights." n2: u64,
        "Markov `dflare_norm` weights." n3: u64,
        "Output mixed states for layers `0..2`." out_mix: u64,
        "Output 16-slot feature ring for layer `3`." f_ring: u64,
        "Hidden dimension (`> 0`, `% 16 == 0`)." hidden: i32,
        "RMSNorm epsilon." eps: f32,
        "Starting sequence position (`>= 0`)." pos_start: i32,
    }

    /// Typed arguments for [`LoopKernels::inkling_dspark_store_ctx_kv`].
    pub struct DsparkStoreCtxKvArgs {
        "Projected context K/V input buffer." kv_in: u64,
        "Per-head context K RMSNorm weights." k_norm_ctx: u64,
        "NeoX RoPE cosine table." rope_cos: u64,
        "NeoX RoPE sine table." rope_sin: u64,
        "Destination DSpark K cache." k_cache: u64,
        "Destination DSpark V cache." v_cache: u64,
        "Number of tokens in wave (`1..=cap`)." b_count: i32,
        "Number of KV heads (`> 0`)." n_kv: i32,
        "Per-head dimension (`128`)." head_dim: i32,
        "KV cache slot capacity." cap: i32,
        "RMSNorm epsilon." eps: f32,
        "Starting sequence position (`>= 0`)." pos_start: i32,
    }

    /// Typed arguments for [`LoopKernels::inkling_dspark_init_block`].
    pub struct DsparkInitBlockArgs {
        "Pinned host/device token embedding table." h_embed_tokens: u64,
        "Embedding RMSNorm weights." embed_norm: u64,
        "Learned mask embedding vector." mask_embed: u64,
        "Anchor token ID (`>= 0`)." anchor_tok: i32,
        "Output block activation buffer `[block_size, hidden]` FP16." block_x: u64,
        "Block size (`1..=8`)." block_size: i32,
        "Hidden dimension (`> 0`, `% 16 == 0`)." hidden: i32,
        "RMSNorm epsilon." eps: f32,
    }

    /// Typed arguments for [`LoopKernels::inkling_dspark_block_qk_rope`].
    pub struct DsparkBlockQkRopeArgs {
        "In-place block QKV buffer `[block_size, q_dim + 2 * kv_dim]` FP16." qkv: u64,
        "Per-head Q RMSNorm weights." q_norm: u64,
        "Per-head K RMSNorm weights." k_norm: u64,
        "NeoX RoPE cosine table." rope_cos: u64,
        "NeoX RoPE sine table." rope_sin: u64,
        "Block size (`1..=8`)." block_size: i32,
        "Number of query heads (`> 0`)." n_heads: i32,
        "Number of KV heads (`> 0`, divides `n_heads`)." n_kv: i32,
        "Per-head dimension (`128`)." head_dim: i32,
        "RMSNorm epsilon." eps: f32,
        "Starting sequence position (`>= 0`)." pos_start: i32,
    }

    /// Typed arguments for [`LoopKernels::inkling_dspark_attn`].
    pub struct DsparkAttnArgs {
        "Prepared block QKV buffer `[block_size, q_dim + 2 * kv_dim]` FP16." qkv: u64,
        "Cached context K buffer." k_cache: u64,
        "Cached context V buffer." v_cache: u64,
        "Output attention buffer `[block_size, q_dim]` FP16." attn_out: u64,
        "Block size (`1..=8`)." block_size: i32,
        "Number of query heads (`> 0`)." n_heads: i32,
        "Number of KV heads (`> 0`, divides `n_heads`)." n_kv: i32,
        "Per-head dimension (`128`)." head_dim: i32,
        "KV cache slot capacity (`> 0`)." cap: i32,
        "Maximum context window (`>= 0`)." max_win: i32,
        "Starting sequence position (`>= 0`)." pos_start: i32,
    }

    /// Typed arguments for [`LoopKernels::inkling_dspark_markov_pre`].
    pub struct DsparkMarkovPreArgs {
        "16-slot feature ring buffer." f_ring: u64,
        "Normalized final draft hidden states `[num_drafts, hidden]`." normed_h: u64,
        "RNN feature projection weights." rnn_w_f: u64,
        "RNN hidden projection weights." rnn_w_h: u64,
        "Output projected feature buffer `c_f`." c_f: u64,
        "Output projected hidden buffer `c_h`." c_h: u64,
        "RNN state buffer `[rank]` to zero-initialize." state: u64,
        "Number of draft tokens (`1..=7`)." num_drafts: i32,
        "Hidden dimension (`> 0`, `% 64 == 0`)." hidden: i32,
        "Markov RNN rank (`256`)." rank: i32,
        "Starting sequence position (`>= 0`)." pos_start: i32,
    }

    /// Typed arguments for [`LoopKernels::inkling_dspark_topk256_f16`].
    pub struct DsparkTopk256F16Args {
        "Input FP16 base logits `[num_drafts, vocab_stride]`." base_logits_f16: u64,
        "Output candidate logit values `[num_drafts, 256]` FP32." cand_val: u64,
        "Output candidate token IDs `[num_drafts, 256]` i32." cand_tok: u64,
        "Number of draft tokens (`1..=7`)." num_drafts: i32,
        "Row stride of `base_logits_f16`." vocab_stride: i32,
        "Active vocabulary range (`1..=vocab_stride`)." argmax_vocab: i32,
    }

    /// Typed arguments for [`LoopKernels::inkling_dspark_markov_step`].
    pub struct DsparkMarkovStepArgs {
        "Pinned DDR5 `markov_w1` embedding table." h_markov_w1: u64,
        "RNN recurrent state projection weights." rnn_w_sp: u64,
        "RNN bias vector." rnn_bias: u64,
        "Precomputed `c_h` slice for current draft step." c_h_i: u64,
        "Precomputed `c_f` feature vector." c_f: u64,
        "Hidden delta output projection weights." hidden_out_w: u64,
        "Hidden delta output projection bias." hidden_out_b: u64,
        "Device pointer to previous drafted token ID." prev_tok_dev: u64,
        "In-place RNN state buffer `[rank]`." state: u64,
        "Scratch raw RNN gate buffer `[3 * rank]`." raw_rnn: u64,
        "Output hidden delta `[hidden]` FP16." delta_h: u64,
        "Hidden dimension (`> 0`, `% 64 == 0`)." hidden: i32,
        "Markov RNN rank (`256`)." rank: i32,
    }

    /// Typed arguments for [`LoopKernels::inkling_dspark_markov_rerank_argmax`].
    pub struct DsparkMarkovRerankArgmaxArgs {
        "Shared target `W4A16` LM head weights." lm_head_w: u64,
        "Shared target `W4A16` LM head scales." lm_head_s: u64,
        "Markov hidden delta `[hidden]` FP16." delta_h: u64,
        "Base top-256 candidate logit values." cand_val: u64,
        "Top-256 candidate token IDs." cand_tok: u64,
        "Scratch reranked candidate scores `[256]`." cand_scores: u64,
        "Output argmax token ID pointer." out_tok: u64,
        "Hidden dimension (`> 0`, `% 128 == 0`)." hidden: i32,
    }
}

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
        p: &DsparkMixArgs,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=DSPARK_RING_SLOTS as i32).contains(&p.b_count)
                && p.tap_stride >= p.b_count
                && p.tap_stride <= (i32::MAX - (p.b_count - 1)) / 3
                && p.hidden > 0
                && p.hidden % 16 == 0
                && p.pos_start >= 0
                && p.pos_start.checked_add(p.b_count - 1).is_some(),
            "inkling_dspark_mix invalid: B={}, stride={}, hidden={}, pos={}",
            p.b_count,
            p.tap_stride,
            p.hidden,
            p.pos_start
        );
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &["launch_inkling_dspark_mix"]),
            1d(16, p.b_count * 4),
            [ptr: p.fuse_alpha, ptr: p.n0, ptr: p.n1, ptr: p.n2, ptr: p.n3, ptr: p.taps, i32: p.tap_stride,
             i32: p.hidden, f32: p.eps, ptr: p.f_ring, i32: p.pos_start, ptr: p.out_mix, i32: p.b_count]
        )
    }

    /// Applies per-head K RMSNorm + NeoX RoPE and stores context K/V into DSpark KV cache.
    pub fn inkling_dspark_store_ctx_kv<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &DsparkStoreCtxKvArgs,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            p.head_dim == DSPARK_HEAD_DIM
                && p.n_kv > 0
                && p.n_kv <= i32::MAX / (2 * DSPARK_HEAD_DIM)
                && p.b_count > 0
                && p.b_count <= p.cap
                && p.b_count.checked_mul(p.n_kv).is_some()
                && p.pos_start >= 0
                && p.pos_start.checked_add(p.b_count - 1).is_some(),
            "inkling_dspark_store_ctx_kv invalid: B={}, kv={}, dim={}, cap={}, pos={}",
            p.b_count,
            p.n_kv,
            p.head_dim,
            p.cap,
            p.pos_start
        );
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &["launch_inkling_dspark_store_ctx_kv"]),
            1d(1, p.b_count * p.n_kv),
            [i32: p.n_kv, i32: p.pos_start, i32: p.cap, ptr: p.kv_in, i32: p.n_kv * p.head_dim, i32: p.head_dim,
             ptr: p.k_cache, ptr: p.v_cache, f32: p.eps, ptr: p.k_norm_ctx, ptr: p.rope_cos, i32: p.head_dim / 2, ptr: p.rope_sin]
        )
    }

    /// Initializes 8-row DSpark block: row 0 = `rmsnorm(embed[anchor_tok], embed_norm)`, rows 1..7 = `mask_embed`.
    pub fn inkling_dspark_init_block<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &DsparkInitBlockArgs,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            p.anchor_tok >= 0
                && (1..=DSPARK_BLOCK_SIZE as i32).contains(&p.block_size)
                && p.hidden > 0
                && p.hidden % 16 == 0,
            "inkling_dspark_init_block invalid: anchor={}, B={}, hidden={}",
            p.anchor_tok,
            p.block_size,
            p.hidden
        );
        let params = DsparkInitBlockParams {
            h_embed_tokens: p.h_embed_tokens,
            embed_norm: p.embed_norm,
            mask_embed: p.mask_embed,
            block_x: p.block_x,
            anchor_tok: p.anchor_tok,
            hidden: p.hidden,
            eps: p.eps,
            pad: 0,
        };
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &["launch_inkling_dspark_init_block"]),
            1d(16, p.block_size),
            [pod: &params.to_le_bytes()]
        )
    }

    /// In-place per-head Q/K RMSNorm + NeoX RoPE on 8-row DSpark block QKV `[B, q_dim + 2*kv_dim]`.
    pub fn inkling_dspark_block_qk_rope<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &DsparkBlockQkRopeArgs,
    ) -> L0Result<()> {
        let (q_dim, kv_dim) = block_dims(p.block_size, p.n_heads, p.n_kv, p.head_dim, p.pos_start)?;
        let total_h = p.n_heads + p.n_kv;
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &["launch_inkling_dspark_block_qk_rope"]),
            1d(1, p.block_size * total_h),
            [i32: total_h, i32: p.pos_start, i32: p.n_heads, ptr: p.qkv, i32: q_dim + 2 * kv_dim,
             i32: p.head_dim, i32: q_dim, ptr: p.q_norm, ptr: p.k_norm, f32: p.eps, ptr: p.rope_cos,
             i32: p.head_dim / 2, ptr: p.rope_sin]
        )
    }

    /// Bidirectional block attention attending over cached context KV `[first..pos_start)` + block rows.
    pub fn inkling_dspark_attn<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &DsparkAttnArgs,
    ) -> L0Result<()> {
        let (q_dim, kv_dim) = block_dims(p.block_size, p.n_heads, p.n_kv, p.head_dim, p.pos_start)?;
        ensure_l0_arg!(
            p.cap > 0 && p.max_win >= 0 && p.max_win.min(p.pos_start) <= p.cap,
            "inkling_dspark_attn invalid cache: cap={}, max_win={}, pos={}",
            p.cap,
            p.max_win,
            p.pos_start
        );
        let params = DsparkAttnParams {
            qkv: p.qkv,
            k_cache: p.k_cache,
            v_cache: p.v_cache,
            attn_out: p.attn_out,
            block_size: p.block_size,
            n_heads: p.n_heads,
            n_kv: p.n_kv,
            gqa_ratio: p.n_heads / p.n_kv,
            head_dim: p.head_dim,
            q_dim,
            kv_dim,
            qkv_stride: q_dim + 2 * kv_dim,
            cap: p.cap,
            max_win: p.max_win,
            pos_start: p.pos_start,
            pad: 0,
        };
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &["launch_inkling_dspark_attn"]),
            1d(1, p.block_size * p.n_heads),
            [pod: &params.to_le_bytes()]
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
        p: &DsparkMarkovPreArgs,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=DSPARK_MAX_DRAFTS as i32).contains(&p.num_drafts) && p.pos_start >= 0,
            "inkling_dspark_markov_pre invalid: drafts={}, pos={}",
            p.num_drafts,
            p.pos_start
        );
        let out_dim = markov_output_dim(p.hidden, p.rank)?;
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &["launch_inkling_dspark_markov_pre"]),
            1d(1, out_dim),
            [i32: p.rank, ptr: p.state, i32: p.pos_start, ptr: p.f_ring, i32: p.hidden, ptr: p.rnn_w_f, ptr: p.c_f,
             ptr: p.rnn_w_h, i32: p.num_drafts, ptr: p.normed_h, ptr: p.c_h, i32: out_dim]
        )
    }

    /// Extracts striped Top-256 candidate values & IDs from FP16 base logits `[num_drafts, vocab_stride]`.
    pub fn inkling_dspark_topk256_f16<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &DsparkTopk256F16Args,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=DSPARK_MAX_DRAFTS as i32).contains(&p.num_drafts)
                && (1..=p.vocab_stride).contains(&p.argmax_vocab),
            "inkling_dspark_topk256 invalid: drafts={}, stride={}, vocab={}",
            p.num_drafts,
            p.vocab_stride,
            p.argmax_vocab
        );
        let params = DsparkTopk256F16Params {
            base_logits_f16: p.base_logits_f16,
            cand_val: p.cand_val,
            cand_tok: p.cand_tok,
            vocab_stride: p.vocab_stride,
            argmax_vocab: p.argmax_vocab,
        };
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &["launch_inkling_dspark_topk256_f16"]),
            1d(1, p.num_drafts * 32),
            [pod: &params.to_le_bytes()]
        )
    }

    /// 3-stage sequential Markov RNN step reading pinned-DDR5 `markov_w1[prev_tok]` -> `delta_h[hidden]`.
    pub fn inkling_dspark_markov_step<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &DsparkMarkovStepArgs,
    ) -> L0Result<()> {
        let pfx = "launch_inkling_dspark_markov_step";
        let out_dim = markov_output_dim(p.hidden, p.rank)?;
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &[pfx, "nd_itemILi1EEEE_"]), 1d(1, out_dim),
            [ptr: p.prev_tok_dev, ptr: p.h_markov_w1, i32: p.rank, ptr: p.rnn_w_sp, ptr: p.state, ptr: p.raw_rnn,
             ptr: p.rnn_bias, ptr: p.c_h_i, ptr: p.c_f]
        )?;
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &[pfx, "nd_itemILi1EEEE0_"]), 1d(1, p.rank / 64),
            [ptr: p.raw_rnn, i32: p.rank, ptr: p.state]
        )?;
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &[pfx, "nd_itemILi1EEEE1_"]), 1d(1, p.hidden / 4),
            [ptr: p.raw_rnn, i32: p.rank, ptr: p.hidden_out_w, ptr: p.delta_h, ptr: p.hidden_out_b]
        )
    }

    /// 2-stage Top-256 Markov rerank using shared Target `W4A16` `lm_head` -> argmax `out_tok[0]`.
    pub fn inkling_dspark_markov_rerank_argmax<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &DsparkMarkovRerankArgmaxArgs,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            p.hidden > 0 && p.hidden % 128 == 0,
            "inkling_dspark_markov_rerank_argmax invalid: hidden={}",
            p.hidden
        );
        let pfx = "launch_inkling_dspark_markov_rerank_argmax";
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &[pfx, "nd_itemILi1EEEE_"]), 1d(1, DSPARK_CANDS),
            [ptr: p.cand_tok, i32: p.hidden / 128, ptr: p.lm_head_s, ptr: p.lm_head_w, ptr: p.delta_h,
             ptr: p.cand_scores, ptr: p.cand_val]
        )?;
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &[pfx, "nd_itemILi1EEEE0_"]), 1d(1, 1),
            [ptr: p.cand_scores, ptr: p.cand_tok, ptr: p.out_tok]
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

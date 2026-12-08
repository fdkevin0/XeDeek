//! Level Zero `.zebin` kernel dispatch wrappers for the built-in 3L DSpark MTP drafter
//! (`KernelUnit::LoopOps`).

use xedeek_l0::{launch_args, ComputeSink, KernelCatalog, KernelUnit, L0Result};

use crate::kernels::find_esimd_kernel;

pub(crate) const DSPARK_BLOCK_SIZE: usize = 8;
pub(crate) const DSPARK_MAX_DRAFTS: usize = 7;
pub(crate) const DSPARK_CANDS: usize = 256;

/// Mixes 4 target tap hidden states `[4, tap_stride, hidden]` using `fuse_alpha[4, 4]`
/// and per-stream `dflare_norm`, writing layers `0..2` to `out_mix` and layer `3` to `f_ring`.
pub fn inkling_dspark_mix<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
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
    let kernel = find_esimd_kernel(catalog, KernelUnit::LoopOps, &["launch_inkling_dspark_mix"])?;
    let args = launch_args![
        ptr: fuse_alpha, ptr: n0, ptr: n1, ptr: n2, ptr: n3, ptr: taps, i32: tap_stride,
        i32: hidden, f32: eps, ptr: f_ring, i32: pos_start, ptr: out_mix, i32: b_count,
    ];
    sink.exec_1d(kernel, 16, (b_count * 4) as u32, &args)
}

/// Applies per-head K RMSNorm + NeoX RoPE and stores context K/V into DSpark KV cache.
pub fn inkling_dspark_store_ctx_kv<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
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
    let kernel = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &["launch_inkling_dspark_store_ctx_kv"],
    )?;
    let args = launch_args![
        i32: n_kv, i32: pos_start, i32: cap, ptr: kv_in, i32: n_kv * head_dim, i32: head_dim,
        ptr: k_cache, ptr: v_cache, f32: eps, ptr: k_norm_ctx, ptr: rope_cos, i32: head_dim / 2, ptr: rope_sin,
    ];
    sink.exec_1d(kernel, 1, (b_count * n_kv) as u32, &args)
}

/// Initializes 8-row DSpark block: row 0 = `rmsnorm(embed[anchor_tok], embed_norm)`, rows 1..7 = `mask_embed`.
pub fn inkling_dspark_init_block<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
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
    let kernel = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &["launch_inkling_dspark_init_block"],
    )?;
    let args = launch_args![
        ptr: block_x, i32: hidden, ptr: h_embed_tokens, i32: anchor_tok, f32: eps,
        ptr: embed_norm, ptr: mask_embed,
    ];
    sink.exec_1d(kernel, 16, block_size as u32, &args)
}

/// In-place per-head Q/K RMSNorm + NeoX RoPE on 8-row DSpark block QKV `[B, q_dim + 2*kv_dim]`.
pub fn inkling_dspark_block_qk_rope<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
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
    let kernel = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &["launch_inkling_dspark_block_qk_rope"],
    )?;
    let (q_dim, total_h) = (n_heads * head_dim, n_heads + n_kv);
    let args = launch_args![
        i32: total_h, i32: pos_start, i32: n_heads, ptr: qkv, i32: q_dim + 2 * n_kv * head_dim,
        i32: head_dim, i32: q_dim, ptr: q_norm, ptr: k_norm, f32: eps, ptr: rope_cos,
        i32: head_dim / 2, ptr: rope_sin,
    ];
    sink.exec_1d(kernel, 1, (block_size * total_h) as u32, &args)
}

/// Bidirectional block attention attending over cached context KV `[first..pos_start)` + block rows.
pub fn inkling_dspark_attn<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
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
    let kernel = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &["launch_inkling_dspark_attn"],
    )?;
    let (q_dim, kv_dim) = (n_heads * head_dim, n_kv * head_dim);
    let args = launch_args![
        i32: n_heads, i32: n_heads / n_kv, ptr: qkv, i32: q_dim + 2 * kv_dim, i32: head_dim,
        i32: pos_start, i32: max_win, i32: cap, i32: n_kv, ptr: k_cache, ptr: v_cache,
        i32: block_size, i32: q_dim, i32: kv_dim, ptr: attn_out,
    ];
    sink.exec_1d(kernel, 1, (block_size * n_heads) as u32, &args)
}

/// Standard SwiGLU on contiguous `[B, 2*inter] -> [B, inter]`.
pub fn inkling_dspark_swiglu<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    gu: u64,
    out: u64,
    block_size: i32,
    inter: i32,
) -> L0Result<()> {
    let kernel = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &["launch_inkling_dspark_swiglu"],
    )?;
    let args = launch_args![i32: inter, ptr: gu, ptr: out];
    sink.exec_1d(kernel, 1, ((block_size * inter) / 64) as u32, &args)
}

/// Precomputes Markov RNN inputs `c_f`, `c_h`, and zeroes `state[rank]`.
pub fn inkling_dspark_markov_pre<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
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
    let kernel = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &["launch_inkling_dspark_markov_pre"],
    )?;
    let out_dim = 3 * rank;
    let args = launch_args![
        i32: rank, ptr: state, i32: pos_start, ptr: f_ring, i32: hidden, ptr: rnn_w_f, ptr: c_f,
        ptr: rnn_w_h, i32: num_drafts, ptr: normed_h, ptr: c_h, i32: out_dim,
    ];
    sink.exec_1d(kernel, 1, out_dim as u32, &args)
}

/// Extracts striped Top-256 candidate values & IDs from FP16 base logits `[num_drafts, vocab_stride]`.
pub fn inkling_dspark_topk256_f16<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    base_logits_f16: u64,
    cand_val: u64,
    cand_tok: u64,
    num_drafts: i32,
    vocab_stride: i32,
    argmax_vocab: i32,
) -> L0Result<()> {
    let kernel = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &["launch_inkling_dspark_topk256_f16"],
    )?;
    let args = launch_args![ptr: base_logits_f16, i32: vocab_stride, i32: argmax_vocab, ptr: cand_val, ptr: cand_tok];
    sink.exec_1d(kernel, 1, (num_drafts * 32) as u32, &args)
}

/// 3-stage sequential Markov RNN step reading pinned-DDR5 `markov_w1[prev_tok]` -> `delta_h[hidden]`.
pub fn inkling_dspark_markov_step<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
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
    let k1 = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &["launch_inkling_dspark_markov_step", "nd_itemILi1EEEE_"],
    )?;
    let args1 = launch_args![
        ptr: prev_tok_dev, ptr: h_markov_w1, i32: rank, ptr: rnn_w_sp, ptr: state, ptr: raw_rnn,
        ptr: rnn_bias, ptr: c_h_i, ptr: c_f,
    ];
    sink.exec_1d(k1, 1, (3 * rank) as u32, &args1)?;

    let k2 = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &["launch_inkling_dspark_markov_step", "nd_itemILi1EEEE0_"],
    )?;
    sink.exec_1d(
        k2,
        1,
        (rank / 64) as u32,
        &launch_args![ptr: raw_rnn, i32: rank, ptr: state],
    )?;

    let k3 = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &["launch_inkling_dspark_markov_step", "nd_itemILi1EEEE1_"],
    )?;
    let args3 =
        launch_args![ptr: raw_rnn, i32: rank, ptr: hidden_out_w, ptr: delta_h, ptr: hidden_out_b];
    sink.exec_1d(k3, 1, (hidden / 4) as u32, &args3)
}

/// 2-stage Top-256 Markov rerank using shared Target W4A16 `lm_head` -> argmax `out_tok[0]`.
pub fn inkling_dspark_markov_rerank_argmax<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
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
    let k1 = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &[
            "launch_inkling_dspark_markov_rerank_argmax",
            "nd_itemILi1EEEE_",
        ],
    )?;
    let args1 = launch_args![
        ptr: cand_tok, i32: hidden / 128, ptr: lm_head_s, ptr: lm_head_w, ptr: delta_h,
        ptr: cand_scores, ptr: cand_val,
    ];
    sink.exec_1d(k1, 1, DSPARK_CANDS as u32, &args1)?;

    let k2 = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &[
            "launch_inkling_dspark_markov_rerank_argmax",
            "nd_itemILi1EEEE0_",
        ],
    )?;
    sink.exec_1d(
        k2,
        1,
        1,
        &launch_args![ptr: cand_scores, ptr: cand_tok, ptr: out_tok],
    )
}

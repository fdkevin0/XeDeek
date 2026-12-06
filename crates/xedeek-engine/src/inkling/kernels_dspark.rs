//! Level Zero `.zebin` kernel dispatch wrappers for the built-in 3L DSpark MTP drafter
//! (`KernelUnit::LoopOps`).

use xedeek_l0::{
    ComputeSink, GroupCount, GroupSize, KernelCatalog, KernelUnit, L0Result, LaunchArgs,
};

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
    let args = LaunchArgs::new()
        .device_addr(fuse_alpha)
        .device_addr(n0)
        .device_addr(n1)
        .device_addr(n2)
        .device_addr(n3)
        .device_addr(taps)
        .scalar_i32(tap_stride)
        .scalar_i32(hidden)
        .scalar_f32(eps)
        .device_addr(f_ring)
        .scalar_i32(pos_start)
        .device_addr(out_mix)
        .scalar_i32(b_count);
    sink.launch_kernel(
        kernel,
        GroupSize::d1(16),
        GroupCount::d1((b_count * 4) as u32),
        &args,
        None,
        &[],
    )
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
    let args = LaunchArgs::new()
        .scalar_i32(n_kv)
        .scalar_i32(pos_start)
        .scalar_i32(cap)
        .device_addr(kv_in)
        .scalar_i32(n_kv * head_dim)
        .scalar_i32(head_dim)
        .device_addr(k_cache)
        .device_addr(v_cache)
        .scalar_f32(eps)
        .device_addr(k_norm_ctx)
        .device_addr(rope_cos)
        .scalar_i32(head_dim / 2)
        .device_addr(rope_sin);
    sink.launch_kernel(
        kernel,
        GroupSize::d1(1),
        GroupCount::d1((b_count * n_kv) as u32),
        &args,
        None,
        &[],
    )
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
    let args = LaunchArgs::new()
        .device_addr(block_x)
        .scalar_i32(hidden)
        .device_addr(h_embed_tokens)
        .scalar_i32(anchor_tok)
        .scalar_f32(eps)
        .device_addr(embed_norm)
        .device_addr(mask_embed);
    sink.launch_kernel(
        kernel,
        GroupSize::d1(16),
        GroupCount::d1(block_size as u32),
        &args,
        None,
        &[],
    )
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
    let q_dim = n_heads * head_dim;
    let qkv_stride = q_dim + 2 * n_kv * head_dim;
    let total_h = n_heads + n_kv;
    let args = LaunchArgs::new()
        .scalar_i32(total_h)
        .scalar_i32(pos_start)
        .scalar_i32(n_heads)
        .device_addr(qkv)
        .scalar_i32(qkv_stride)
        .scalar_i32(head_dim)
        .scalar_i32(q_dim)
        .device_addr(q_norm)
        .device_addr(k_norm)
        .scalar_f32(eps)
        .device_addr(rope_cos)
        .scalar_i32(head_dim / 2)
        .device_addr(rope_sin);
    sink.launch_kernel(
        kernel,
        GroupSize::d1(1),
        GroupCount::d1((block_size * total_h) as u32),
        &args,
        None,
        &[],
    )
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
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv * head_dim;
    let args = LaunchArgs::new()
        .scalar_i32(n_heads)
        .scalar_i32(n_heads / n_kv)
        .device_addr(qkv)
        .scalar_i32(q_dim + 2 * kv_dim)
        .scalar_i32(head_dim)
        .scalar_i32(pos_start)
        .scalar_i32(max_win)
        .scalar_i32(cap)
        .scalar_i32(n_kv)
        .device_addr(k_cache)
        .device_addr(v_cache)
        .scalar_i32(block_size)
        .scalar_i32(q_dim)
        .scalar_i32(kv_dim)
        .device_addr(attn_out);
    sink.launch_kernel(
        kernel,
        GroupSize::d1(1),
        GroupCount::d1((block_size * n_heads) as u32),
        &args,
        None,
        &[],
    )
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
    let args = LaunchArgs::new()
        .scalar_i32(inter)
        .device_addr(gu)
        .device_addr(out);
    sink.launch_kernel(
        kernel,
        GroupSize::d1(1),
        GroupCount::d1(((block_size * inter) / 64) as u32),
        &args,
        None,
        &[],
    )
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
    let args = LaunchArgs::new()
        .scalar_i32(rank)
        .device_addr(state)
        .scalar_i32(pos_start)
        .device_addr(f_ring)
        .scalar_i32(hidden)
        .device_addr(rnn_w_f)
        .device_addr(c_f)
        .device_addr(rnn_w_h)
        .scalar_i32(num_drafts)
        .device_addr(normed_h)
        .device_addr(c_h)
        .scalar_i32(out_dim);
    sink.launch_kernel(
        kernel,
        GroupSize::d1(1),
        GroupCount::d1(out_dim as u32),
        &args,
        None,
        &[],
    )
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
    let args = LaunchArgs::new()
        .device_addr(base_logits_f16)
        .scalar_i32(vocab_stride)
        .scalar_i32(argmax_vocab)
        .device_addr(cand_val)
        .device_addr(cand_tok);
    sink.launch_kernel(
        kernel,
        GroupSize::d1(1),
        GroupCount::d1((num_drafts * 32) as u32),
        &args,
        None,
        &[],
    )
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
    let args1 = LaunchArgs::new()
        .device_addr(prev_tok_dev)
        .device_addr(h_markov_w1)
        .scalar_i32(rank)
        .device_addr(rnn_w_sp)
        .device_addr(state)
        .device_addr(raw_rnn)
        .device_addr(rnn_bias)
        .device_addr(c_h_i)
        .device_addr(c_f);
    sink.launch_kernel(
        k1,
        GroupSize::d1(1),
        GroupCount::d1((3 * rank) as u32),
        &args1,
        None,
        &[],
    )?;

    let k2 = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &["launch_inkling_dspark_markov_step", "nd_itemILi1EEEE0_"],
    )?;
    let args2 = LaunchArgs::new()
        .device_addr(raw_rnn)
        .scalar_i32(rank)
        .device_addr(state);
    sink.launch_kernel(
        k2,
        GroupSize::d1(1),
        GroupCount::d1((rank / 64) as u32),
        &args2,
        None,
        &[],
    )?;

    let k3 = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &["launch_inkling_dspark_markov_step", "nd_itemILi1EEEE1_"],
    )?;
    let args3 = LaunchArgs::new()
        .device_addr(raw_rnn)
        .scalar_i32(rank)
        .device_addr(hidden_out_w)
        .device_addr(delta_h)
        .device_addr(hidden_out_b);
    sink.launch_kernel(
        k3,
        GroupSize::d1(1),
        GroupCount::d1((hidden / 4) as u32),
        &args3,
        None,
        &[],
    )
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
    let args1 = LaunchArgs::new()
        .device_addr(cand_tok)
        .scalar_i32(hidden / 128)
        .device_addr(lm_head_s)
        .device_addr(lm_head_w)
        .device_addr(delta_h)
        .device_addr(cand_scores)
        .device_addr(cand_val);
    sink.launch_kernel(
        k1,
        GroupSize::d1(1),
        GroupCount::d1(DSPARK_CANDS as u32),
        &args1,
        None,
        &[],
    )?;

    let k2 = find_esimd_kernel(
        catalog,
        KernelUnit::LoopOps,
        &[
            "launch_inkling_dspark_markov_rerank_argmax",
            "nd_itemILi1EEEE0_",
        ],
    )?;
    let args2 = LaunchArgs::new()
        .device_addr(cand_scores)
        .device_addr(cand_tok)
        .device_addr(out_tok);
    sink.launch_kernel(k2, GroupSize::d1(1), GroupCount::d1(1), &args2, None, &[])
}

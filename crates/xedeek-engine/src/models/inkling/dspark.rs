//! Built-in 3-layer `DsparkMtpDrafter` (loaded directly from HF `mtp.safetensors`)
//! with pinned-DDR5 `markov_w1`, `B=8` block draft, and Top-256 Markov reranking.

use std::path::Path;

use bytemuck::cast_slice;
use xedeek_core::ModelConfig;
use xedeek_hf::inkling::DsparkMtpPacked;
use xedeek_hf::{
    extract_inkling_pruned_lm_head, load_dspark_mtp_weights, load_split_bpe_pruned_vocab_map,
    PrunedDraftLmHead,
};
use xedeek_l0::{
    ArenaAlloc, DeviceArena, DsparkAttnParams, DsparkBlockQkRopeArgs, DsparkInitBlockParams,
    DsparkMarkovPreArgs, DsparkMarkovRerankArgmaxArgs, DsparkMarkovStepArgs, DsparkMixArgs,
    DsparkStoreCtxKvArgs, DsparkTopk256F16Params, ImmediateList, KernelCatalog, L0Context,
    LoopKernels, MiscKernels, PinnedHostBuffer, TypedResidual, TypedW4a16LinearArgs, W4a16Kernels,
    DSPARK_BLOCK_SIZE, DSPARK_CANDS, DSPARK_MARKOV_RANK, DSPARK_MAX_DRAFTS, DSPARK_RING_SLOTS,
};

use crate::arena_upload::{define_arena_workspace, ArenaLayout};
use crate::causal_target::{
    upload_bytes_arena, with_upload_ring, DevSlice, MAX_VERIFY_M, ZERO_ALLOC,
};
use crate::flash_next::runtime_ops::pinned_addr;
use crate::linear_dispatch::LinearWeight;
use crate::models::causal::rmsnorm_f16_typed;
use crate::models::loader::upload_rope_tables_arena;
use crate::EngineError;

use super::state::{
    DsparkLayerWeights, DsparkState, InklingRunner, INKLING_BATCH_M, INKLING_DSPARK_DRAFT_VOCAB,
    INKLING_UNPADDED_VOCAB,
};

define_arena_workspace! {
    /// Named GPU scratch slices for [`DsparkState`] (exact reservation order).
    struct DsparkWsSlices {
        spec: DsparkWsSpec,
        plan: DsparkWsPlan,
        fields: {
            d_rope_cos,
            d_rope_sin,
            d_taps,
            d_mix,
            d_kv_tmp,
            d_f_ring,
            d_block_x,
            d_normed,
            d_qkv,
            d_attn_out,
            d_gu,
            d_swiglu,
            d_c_f,
            d_c_h,
            d_state,
            d_raw_rnn,
            d_delta_h,
            d_cand_val,
            d_cand_tok_raw,
            d_cand_tok,
            d_cand_scores,
            d_draft_toks,
        }
    }
}

impl InklingRunner {
    /// Loads the built-in 3-layer DSpark MTP drafter directly from `mtp.safetensors`
    /// (or an HF checkpoint directory containing `mtp.safetensors`).
    pub fn load_dspark_mtp(&mut self, mtp_path: impl AsRef<Path>) -> Result<(), EngineError> {
        let packed = load_dspark_mtp_weights(mtp_path.as_ref(), &self.cfg)?;
        validate_dspark_config(&self.cfg, &packed)?;

        let dcfg = packed.config;
        let rank = packed.rank;
        let inter = dcfg.intermediate_size as usize;
        let mut h_markov_w1 =
            PinnedHostBuffer::alloc_aligned(&self.ctx, packed.markov_w1_f16.len())?;
        h_markov_w1.write_bytes(&packed.markov_w1_f16)?;

        let pruned_lm = load_pruned_dspark_lm_head(
            &self.hf_dir,
            mtp_path.as_ref(),
            self.cfg.active_lm_head_vocab as usize,
        )?;
        let kv = alloc_dspark_kv_arena(&self.ctx, &self.cfg, self.max_ctx)?;
        let list = self.runtime.compute()?;
        let loaded = upload_dspark_weights(&self.ctx, list, &packed, pruned_lm.as_ref(), &kv)?;
        drop(packed);

        let (ws_arena, w, ws_vram_bytes) =
            alloc_dspark_workspace(&self.ctx, list, &self.cfg, &dcfg, self.max_ctx, rank)?;

        self.dspark = Some(DsparkState {
            capture_taps: false,
            inter,
            weight_vram_bytes: loaded.weight_vram_bytes,
            kv_vram_bytes: kv.vram_bytes,
            ws_vram_bytes,
            weight_arena: loaded.weight_arena,
            kv_arena: kv.arena,
            ws_arena,
            h_markov_w1,
            h_draft_toks: PinnedHostBuffer::alloc_aligned(&self.ctx, DSPARK_BLOCK_SIZE * 4)?,
            layers: loaded.layers,
            d_fuse_alpha: loaded.g_slices[0],
            d_mask_embed: loaded.g_slices[1],
            d_final_norm: loaded.g_slices[2],
            d_markov_dflare_norm: loaded.g_slices[3],
            d_rnn_w_sp: loaded.g_slices[4],
            d_rnn_w_h: loaded.g_slices[5],
            d_rnn_w_f: loaded.g_slices[6],
            d_rnn_bias: loaded.g_slices[7],
            d_hidden_out_w: loaded.g_slices[8],
            d_hidden_out_b: loaded.g_slices[9],
            d_rope_cos: w.d_rope_cos,
            d_rope_sin: w.d_rope_sin,
            d_taps: w.d_taps,
            d_mix: w.d_mix,
            d_kv_tmp: w.d_kv_tmp,
            d_f_ring: w.d_f_ring,
            d_block_x: w.d_block_x,
            d_normed: w.d_normed,
            d_qkv: w.d_qkv,
            d_attn_out: w.d_attn_out,
            d_gu: w.d_gu,
            d_swiglu: w.d_swiglu,
            d_c_f: w.d_c_f,
            d_c_h: w.d_c_h,
            d_state: w.d_state,
            d_raw_rnn: w.d_raw_rnn,
            d_delta_h: w.d_delta_h,
            d_cand_val: w.d_cand_val,
            d_cand_tok_raw: w.d_cand_tok_raw,
            d_cand_tok: w.d_cand_tok,
            d_cand_scores: w.d_cand_scores,
            d_draft_toks: w.d_draft_toks,
            draft_vocab: loaded.draft_vocab,
            d_draft_lm_w: loaded.d_draft_lm_w,
            d_draft_lm_s: loaded.d_draft_lm_s,
            d_draft_vocab_map: loaded.d_draft_vocab_map,
        });
        Ok(())
    }

    pub(crate) fn commit_dspark_ctx(
        &mut self,
        b_count: usize,
        tap_stride: usize,
        pos_start: usize,
    ) -> Result<(), EngineError> {
        let ds = self
            .dspark
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("DSpark not loaded".into()))?;
        let (h, n_kv, head_d, kv_dim) = (
            self.cfg.hidden_size as i32,
            self.cfg.num_key_value_heads as i32,
            self.cfg.head_dim as i32,
            self.cfg.kv_dim() as i32,
        );
        let eps = self.cfg.rms_norm_eps;
        let list = self.runtime.compute()?;
        let h_bytes = (h as usize) * 2;
        // Commit in <= 16-token waves so `f_ring[(pos_start + b) & 15]` has no concurrent slot writes.
        let mut off = 0usize;
        while off < b_count {
            let sub = (b_count - off).min(DSPARK_RING_SLOTS);
            let taps_sub = ds.d_taps.offset_bytes(off * h_bytes).addr;
            let pos_sub = (pos_start + off) as i32;
            LoopKernels::new(&self.catalog).inkling_dspark_mix(
                list,
                &DsparkMixArgs {
                    taps: taps_sub,
                    b_count: sub as i32,
                    tap_stride: tap_stride as i32,
                    fuse_alpha: ds.d_fuse_alpha.addr,
                    n0: ds.layers[0].dflare_norm.addr,
                    n1: ds.layers[1].dflare_norm.addr,
                    n2: ds.layers[2].dflare_norm.addr,
                    n3: ds.d_markov_dflare_norm.addr,
                    out_mix: ds.d_mix.addr,
                    f_ring: ds.d_f_ring.addr,
                    hidden: h,
                    eps,
                    pos_start: pos_sub,
                },
            )?;
            for l in 0..3 {
                let dl = ds.layers[l];
                let mix_l = ds.d_mix.offset_bytes(l * sub * h_bytes);
                dspark_w4a16_linear(
                    &self.catalog,
                    list,
                    &mut ds.ws_arena,
                    &ds.weight_arena,
                    mix_l,
                    dl.kv_ctx_w,
                    dl.kv_ctx_s,
                    ds.d_kv_tmp,
                    sub as i32,
                    2 * kv_dim,
                    h,
                    false,
                )?;
                LoopKernels::new(&self.catalog).inkling_dspark_store_ctx_kv(
                    list,
                    &DsparkStoreCtxKvArgs {
                        kv_in: ds.d_kv_tmp.addr,
                        k_norm_ctx: dl.k_norm_ctx.addr,
                        rope_cos: ds.d_rope_cos.addr,
                        rope_sin: ds.d_rope_sin.addr,
                        k_cache: dl.k_cache.addr,
                        v_cache: dl.v_cache.addr,
                        b_count: sub as i32,
                        n_kv,
                        head_dim: head_d,
                        cap: dl.kv_cap as i32,
                        eps,
                        pos_start: pos_sub,
                    },
                )?;
            }
            off += sub;
        }
        Ok(())
    }

    pub(crate) fn draft_dspark_block(
        &mut self,
        anchor_tok: i32,
        pos_start: usize,
        num_drafts: usize,
        out_drafts: &mut [i32],
    ) -> Result<(), EngineError> {
        let ds = self
            .dspark
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("DSpark not loaded".into()))?;
        let b_sz = DSPARK_BLOCK_SIZE as i32;
        let h = self.cfg.hidden_size as i32;
        let head_d = self.cfg.head_dim as usize;
        debug_assert!(
            (pos_start + DSPARK_BLOCK_SIZE) * (head_d / 2) * 4
                <= ds.d_rope_cos.alloc_bytes().min(ds.d_rope_sin.alloc_bytes())
        );

        ds.h_draft_toks.as_bytes_mut()[0..4].copy_from_slice(&anchor_tok.to_le_bytes());
        let list = self.runtime.compute()?;
        ds.d_draft_toks
            .copy_h2d(&mut ds.ws_arena, list, &ds.h_draft_toks, 0, 4, None, &[])?;
        LoopKernels::new(&self.catalog).inkling_dspark_init_block(
            list,
            &DsparkInitBlockParams {
                h_embed_tokens: pinned_addr(&self.h_embed_tokens),
                embed_norm: self.d_embed_norm.addr,
                mask_embed: ds.d_mask_embed.addr,
                block_x: ds.d_block_x.addr,
                anchor_tok,
                hidden: h,
                eps: self.cfg.rms_norm_eps,
                ..Default::default()
            },
            b_sz,
        )?;
        for l in 0..3 {
            run_dspark_layer(&self.catalog, list, &self.cfg, ds, l, pos_start as i32)?;
        }
        run_dspark_candidates(
            &self.catalog,
            list,
            &self.cfg,
            ds,
            &self.weight_arena,
            &mut self.workspace_arena,
            DsparkCandidateArgs {
                lm_head: self.lm_head,
                d_logits_f16: self.ws.d_logits_f16,
                pos_start: pos_start as i32,
                num_drafts: num_drafts as i32,
            },
        )?;
        run_dspark_markov_rerank(
            &self.catalog,
            list,
            ds,
            self.lm_head,
            h,
            &mut out_drafts[..num_drafts],
        )
    }
}

struct DsparkKvAlloc {
    arena: DeviceArena,
    vram_bytes: u64,
    allocs: [(bool, usize, ArenaAlloc, ArenaAlloc); 3],
}

struct DsparkLoadedWeights {
    weight_arena: DeviceArena,
    weight_vram_bytes: u64,
    g_slices: [DevSlice; 10],
    layers: [DsparkLayerWeights; 3],
    draft_vocab: usize,
    d_draft_lm_w: DevSlice,
    d_draft_lm_s: DevSlice,
    d_draft_vocab_map: DevSlice,
}

#[derive(Clone, Copy)]
struct DsparkCandidateArgs {
    lm_head: LinearWeight,
    d_logits_f16: DevSlice,
    pos_start: i32,
    num_drafts: i32,
}

fn validate_dspark_config(
    target: &ModelConfig,
    packed: &DsparkMtpPacked,
) -> Result<(), EngineError> {
    let dcfg = &packed.config;
    if dcfg.num_hidden_layers != 3
        || packed.layers.len() != 3
        || packed.rank != DSPARK_MARKOV_RANK
        || dcfg.hidden_size != target.hidden_size
        || dcfg.num_attention_heads != target.num_attention_heads
        || dcfg.num_key_value_heads != target.num_key_value_heads
        || dcfg.head_dim != target.head_dim
    {
        return Err(EngineError::Runtime(
            "DSpark MTP safetensors config mismatch with Inkling-2-Mini target".into(),
        ));
    }
    Ok(())
}

fn alloc_dspark_kv_arena(
    ctx: &L0Context,
    cfg: &ModelConfig,
    max_ctx: usize,
) -> Result<DsparkKvAlloc, EngineError> {
    let swa = if cfg.swa_window_size > 0 {
        cfg.swa_window_size as usize
    } else {
        1024
    };
    let kv_dim = cfg.kv_dim() as usize;
    let mut arena = DeviceArena::for_device(ctx);
    let mut allocs = [(false, 0usize, ZERO_ALLOC, ZERO_ALLOC); 3];
    for (l, ka) in allocs.iter_mut().enumerate() {
        let is_loc = l == 0 || l == 2;
        let cap = if is_loc { swa + MAX_VERIFY_M } else { max_ctx };
        let b = cap * kv_dim * 2;
        *ka = (is_loc, cap, arena.reserve(b)?, arena.reserve(b)?);
    }
    arena.materialize(ctx)?;
    let vram_bytes = arena.total_allocated_bytes() as u64;
    Ok(DsparkKvAlloc {
        arena,
        vram_bytes,
        allocs,
    })
}

fn build_dspark_layer_weights(
    s: &[DevSlice; 16],
    kv_arena: &DeviceArena,
    kv_alloc: (bool, usize, ArenaAlloc, ArenaAlloc),
) -> Result<DsparkLayerWeights, EngineError> {
    let (is_local, kv_cap, ka, va) = kv_alloc;
    Ok(DsparkLayerWeights {
        attn_norm: s[0],
        dflare_norm: s[1],
        q_norm: s[2],
        k_norm: s[3],
        k_norm_ctx: s[4],
        mlp_norm: s[5],
        qkv_w: s[6],
        qkv_s: s[7],
        kv_ctx_w: s[8],
        kv_ctx_s: s[9],
        o_w: s[10],
        o_s: s[11],
        gate_up_w: s[12],
        gate_up_s: s[13],
        down_w: s[14],
        down_s: s[15],
        is_local,
        kv_cap,
        k_cache: DevSlice::from_alloc(kv_arena, ka)?,
        v_cache: DevSlice::from_alloc(kv_arena, va)?,
    })
}

fn upload_dspark_weights(
    ctx: &L0Context,
    list: &mut ImmediateList,
    packed: &DsparkMtpPacked,
    pruned_lm: Option<&PrunedDraftLmHead>,
    kv: &DsparkKvAlloc,
) -> Result<DsparkLoadedWeights, EngineError> {
    let mut weight_arena = DeviceArena::for_device(ctx);
    let global_payloads: [&[u8]; 10] = [
        cast_slice(&packed.fuse_alpha),
        &packed.mask_embed_f16,
        cast_slice(&packed.final_norm),
        cast_slice(&packed.markov_dflare_norm),
        &packed.rnn_w_sp_f16,
        &packed.rnn_w_h_f16,
        &packed.rnn_w_f_f16,
        cast_slice(&packed.rnn_bias),
        &packed.hidden_out_w_f16,
        cast_slice(&packed.hidden_out_b),
    ];
    let g_allocs = reserve_array(&mut weight_arena, global_payloads.map(<[u8]>::len))?;
    let dlm_allocs = if let Some(p) = pruned_lm {
        reserve_array(
            &mut weight_arena,
            [p.qw.len() * 4, p.sc.len() * 2, p.draft_to_target.len() * 4],
        )?
    } else {
        [ZERO_ALLOC; 3]
    };
    let mut lallocs = Vec::with_capacity(3);
    for dl in &packed.layers {
        lallocs.push(reserve_array(
            &mut weight_arena,
            dspark_layer_payloads(dl).map(<[u8]>::len),
        )?);
    }

    weight_arena.materialize(ctx)?;
    let weight_vram_bytes = weight_arena.total_allocated_bytes() as u64;
    let g_slices = slices_array(&weight_arena, g_allocs)?;
    let (draft_vocab, d_draft_lm_w, d_draft_lm_s, d_draft_vocab_map) = if let Some(p) = pruned_lm {
        let [w, s, m] = slices_array(&weight_arena, dlm_allocs)?;
        (p.draft_to_target.len(), w, s, m)
    } else {
        (0, DevSlice::null(), DevSlice::null(), DevSlice::null())
    };

    let mut layers: [DsparkLayerWeights; 3] = Default::default();
    with_upload_ring(ctx, list, |ring, list| {
        for (&dst, payload) in g_slices.iter().zip(global_payloads) {
            upload_bytes_arena(&mut weight_arena, list, ring, dst, payload)?;
        }
        if let Some(p) = pruned_lm {
            for (dst, bytes) in [
                (d_draft_lm_w, cast_slice::<u32, u8>(&p.qw)),
                (d_draft_lm_s, cast_slice::<u16, u8>(&p.sc)),
                (d_draft_vocab_map, cast_slice::<u32, u8>(&p.draft_to_target)),
            ] {
                upload_bytes_arena(&mut weight_arena, list, ring, dst, bytes)?;
            }
        }
        for (l, (dl, &allocs)) in packed.layers.iter().zip(lallocs.iter()).enumerate() {
            let s = slices_array(&weight_arena, allocs)?;
            for (&ds, payload) in s.iter().zip(dspark_layer_payloads(dl)) {
                upload_bytes_arena(&mut weight_arena, list, ring, ds, payload)?;
            }
            layers[l] = build_dspark_layer_weights(&s, &kv.arena, kv.allocs[l])?;
        }
        Ok(())
    })?;

    Ok(DsparkLoadedWeights {
        weight_arena,
        weight_vram_bytes,
        g_slices,
        layers,
        draft_vocab,
        d_draft_lm_w,
        d_draft_lm_s,
        d_draft_vocab_map,
    })
}

fn alloc_dspark_workspace(
    ctx: &L0Context,
    list: &mut ImmediateList,
    cfg: &ModelConfig,
    dcfg: &ModelConfig,
    max_ctx: usize,
    rank: usize,
) -> Result<(DeviceArena, DsparkWsSlices, u64), EngineError> {
    let (hidden, q_dim, kv_dim, half_d) = (
        cfg.hidden_size as usize,
        cfg.q_dim() as usize,
        cfg.kv_dim() as usize,
        (cfg.head_dim / 2) as usize,
    );
    let inter = dcfg.intermediate_size as usize;
    let (b_sz, k_max) = (DSPARK_BLOCK_SIZE, DSPARK_MAX_DRAFTS);
    // DSpark rotates the entire block even when only a short draft fits after the anchor.
    let rope_rows = max_ctx + b_sz - 1;
    let rope_bytes = rope_rows * half_d * 4;
    let (mut ws_arena, w) = DsparkWsSlices::allocate(
        ctx,
        DeviceArena::for_device(ctx),
        DsparkWsSpec {
            d_rope_cos: rope_bytes,
            d_rope_sin: rope_bytes,
            d_taps: 4 * INKLING_BATCH_M * hidden * 2,
            d_mix: 3 * DSPARK_RING_SLOTS * hidden * 2,
            d_kv_tmp: DSPARK_RING_SLOTS * 2 * kv_dim * 2,
            d_f_ring: DSPARK_RING_SLOTS * hidden * 2,
            d_block_x: b_sz * hidden * 2,
            d_normed: b_sz * hidden * 2,
            d_qkv: b_sz * (q_dim + 2 * kv_dim) * 2,
            d_attn_out: b_sz * q_dim * 2,
            d_gu: b_sz * 2 * inter * 2,
            d_swiglu: b_sz * inter * 2,
            d_c_f: 3 * rank * 4,
            d_c_h: k_max * 3 * rank * 4,
            d_state: rank * 4,
            d_raw_rnn: 3 * rank * 4,
            d_delta_h: hidden * 2,
            d_cand_val: k_max * DSPARK_CANDS * 4,
            d_cand_tok_raw: k_max * DSPARK_CANDS * 4,
            d_cand_tok: k_max * DSPARK_CANDS * 4,
            d_cand_scores: DSPARK_CANDS * 4,
            d_draft_toks: b_sz * 4,
        },
    )?;
    let ws_vram_bytes = ws_arena.total_allocated_bytes() as u64;
    upload_rope_tables_arena(
        ctx,
        &mut ws_arena,
        list,
        w.d_rope_cos,
        w.d_rope_sin,
        rope_rows,
        cfg.head_dim as usize,
        dcfg.rope_theta,
        dcfg.rope_yarn,
        dcfg.rope_llama3,
        dcfg.rope_freqs.as_deref(),
    )?;
    let fr_slab = ws_arena.slab_mut(w.d_f_ring.alloc.slab_idx)?;
    list.fill_zero_at(
        fr_slab,
        w.d_f_ring.alloc.offset + w.d_f_ring.inner_off,
        DSPARK_RING_SLOTS * hidden * 2,
        None,
        &[],
    )?;
    list.synchronize()?;
    Ok((ws_arena, w, ws_vram_bytes))
}

#[expect(
    clippy::too_many_arguments,
    reason = "typed DSpark W4A16 linear helper bundling workspace/weight arenas and dims"
)]
fn dspark_w4a16_linear(
    catalog: &KernelCatalog,
    list: &mut ImmediateList,
    ws_arena: &mut DeviceArena,
    weight_arena: &DeviceArena,
    x: DevSlice,
    qw: DevSlice,
    sc: DevSlice,
    y: DevSlice,
    m: i32,
    n: i32,
    k: i32,
    in_place_residual: bool,
) -> Result<(), EngineError> {
    let (m_u, n_u, k_u) = (m as usize, n as usize, k as usize);
    let mut scope = ws_arena.disjoint_scope();
    let x_buf = x.borrow_ref::<u16>(&mut scope, m_u * k_u)?;
    let y_buf = y.borrow_mut::<u16>(&mut scope, m_u * n_u)?;
    let qw_buf = qw.as_typed_ref::<u32>(weight_arena, n_u * (k_u / 8))?;
    let sc_buf = sc.as_typed_ref::<u16>(weight_arena, n_u * (k_u / 128))?;
    W4a16Kernels::new(catalog).w4a16_linear(
        list,
        TypedW4a16LinearArgs {
            x: x_buf,
            qweight: qw_buf,
            scales: sc_buf,
            y: y_buf,
            m,
            n,
            k,
            residual: if in_place_residual {
                TypedResidual::InPlace
            } else {
                TypedResidual::None
            },
        },
        None,
        &[],
    )?;
    Ok(())
}

fn run_dspark_layer(
    catalog: &KernelCatalog,
    list: &mut ImmediateList,
    cfg: &ModelConfig,
    ds: &mut DsparkState,
    layer_idx: usize,
    pos_start: i32,
) -> Result<(), EngineError> {
    let dl = ds.layers[layer_idx];
    let b_sz = DSPARK_BLOCK_SIZE as i32;
    let (h, n_heads, n_kv, head_d) = (
        cfg.hidden_size as i32,
        cfg.num_attention_heads as i32,
        cfg.num_key_value_heads as i32,
        cfg.head_dim as i32,
    );
    let (q_dim, kv_dim) = (cfg.q_dim() as i32, cfg.kv_dim() as i32);
    let qkv_dim = q_dim + 2 * kv_dim;
    let swa = if cfg.swa_window_size > 0 {
        cfg.swa_window_size as i32
    } else {
        1024
    };
    let eps = cfg.rms_norm_eps;
    let lk = LoopKernels::new(catalog);

    rmsnorm_f16_typed(
        catalog,
        list,
        &mut ds.ws_arena,
        &ds.weight_arena,
        ds.d_block_x,
        dl.attn_norm,
        ds.d_normed,
        b_sz,
        h,
        eps,
    )?;
    dspark_w4a16_linear(
        catalog,
        list,
        &mut ds.ws_arena,
        &ds.weight_arena,
        ds.d_normed,
        dl.qkv_w,
        dl.qkv_s,
        ds.d_qkv,
        b_sz,
        qkv_dim,
        h,
        false,
    )?;
    lk.inkling_dspark_block_qk_rope(
        list,
        &DsparkBlockQkRopeArgs {
            qkv: ds.d_qkv.addr,
            q_norm: dl.q_norm.addr,
            k_norm: dl.k_norm.addr,
            rope_cos: ds.d_rope_cos.addr,
            rope_sin: ds.d_rope_sin.addr,
            block_size: b_sz,
            n_heads,
            n_kv,
            head_dim: head_d,
            eps,
            pos_start,
        },
    )?;
    let max_win = if dl.is_local { swa } else { dl.kv_cap as i32 };
    lk.inkling_dspark_attn(
        list,
        &DsparkAttnParams {
            qkv: ds.d_qkv.addr,
            k_cache: dl.k_cache.addr,
            v_cache: dl.v_cache.addr,
            attn_out: ds.d_attn_out.addr,
            block_size: b_sz,
            n_heads,
            n_kv,
            head_dim: head_d,
            cap: dl.kv_cap as i32,
            max_win,
            pos_start,
            ..Default::default()
        },
    )?;
    dspark_w4a16_linear(
        catalog,
        list,
        &mut ds.ws_arena,
        &ds.weight_arena,
        ds.d_attn_out,
        dl.o_w,
        dl.o_s,
        ds.d_block_x,
        b_sz,
        h,
        q_dim,
        true,
    )?;
    run_dspark_layer_mlp(catalog, list, cfg, ds, &dl)
}

fn run_dspark_layer_mlp(
    catalog: &KernelCatalog,
    list: &mut ImmediateList,
    cfg: &ModelConfig,
    ds: &mut DsparkState,
    dl: &DsparkLayerWeights,
) -> Result<(), EngineError> {
    let b_sz = DSPARK_BLOCK_SIZE as i32;
    let (h, ds_inter, eps) = (cfg.hidden_size as i32, ds.inter as i32, cfg.rms_norm_eps);
    let lk = LoopKernels::new(catalog);

    rmsnorm_f16_typed(
        catalog,
        list,
        &mut ds.ws_arena,
        &ds.weight_arena,
        ds.d_block_x,
        dl.mlp_norm,
        ds.d_normed,
        b_sz,
        h,
        eps,
    )?;
    dspark_w4a16_linear(
        catalog,
        list,
        &mut ds.ws_arena,
        &ds.weight_arena,
        ds.d_normed,
        dl.gate_up_w,
        dl.gate_up_s,
        ds.d_gu,
        b_sz,
        2 * ds_inter,
        h,
        false,
    )?;
    lk.inkling_dspark_swiglu(list, ds.d_gu.addr, ds.d_swiglu.addr, b_sz, ds_inter)?;
    dspark_w4a16_linear(
        catalog,
        list,
        &mut ds.ws_arena,
        &ds.weight_arena,
        ds.d_swiglu,
        dl.down_w,
        dl.down_s,
        ds.d_block_x,
        b_sz,
        h,
        ds_inter,
        true,
    )?;
    Ok(())
}

fn run_dspark_candidates(
    catalog: &KernelCatalog,
    list: &mut ImmediateList,
    cfg: &ModelConfig,
    ds: &mut DsparkState,
    target_weight_arena: &DeviceArena,
    target_ws_arena: &mut DeviceArena,
    args: DsparkCandidateArgs,
) -> Result<(), EngineError> {
    let h = cfg.hidden_size as i32;
    let active_vocab = cfg.active_lm_head_vocab as i32;
    let argmax_vocab = active_vocab.min(INKLING_UNPADDED_VOCAB as i32);
    let misc = MiscKernels::new(catalog);
    let lk = LoopKernels::new(catalog);

    rmsnorm_f16_typed(
        catalog,
        list,
        &mut ds.ws_arena,
        &ds.weight_arena,
        ds.d_block_x.offset_bytes((h as usize) * 2),
        ds.d_final_norm,
        ds.d_normed,
        args.num_drafts,
        h,
        cfg.rms_norm_eps,
    )?;
    lk.inkling_dspark_markov_pre(
        list,
        &DsparkMarkovPreArgs {
            f_ring: ds.d_f_ring.addr,
            normed_h: ds.d_normed.addr,
            rnn_w_f: ds.d_rnn_w_f.addr,
            rnn_w_h: ds.d_rnn_w_h.addr,
            c_f: ds.d_c_f.addr,
            c_h: ds.d_c_h.addr,
            state: ds.d_state.addr,
            num_drafts: args.num_drafts,
            hidden: h,
            rank: DSPARK_MARKOV_RANK as i32,
            pos_start: args.pos_start,
        },
    )?;
    let (lm_arena, lm_w, lm_s, lm_v, lm_av, cand_dst) = if ds.draft_vocab > 0 {
        let dv = ds.draft_vocab as i32;
        (
            &ds.weight_arena,
            ds.d_draft_lm_w,
            ds.d_draft_lm_s,
            dv,
            dv,
            ds.d_cand_tok_raw.addr,
        )
    } else {
        (
            target_weight_arena,
            args.lm_head.w,
            args.lm_head.s,
            active_vocab,
            argmax_vocab,
            ds.d_cand_tok.addr,
        )
    };
    {
        let (m_u, v_u, h_u) = (args.num_drafts as usize, lm_v as usize, h as usize);
        let x = ds.d_normed.as_typed_ref::<u16>(&ds.ws_arena, m_u * h_u)?;
        let qweight = lm_w.as_typed_ref::<u32>(lm_arena, v_u * (h_u / 8))?;
        let scales = lm_s.as_typed_ref::<u16>(lm_arena, v_u * (h_u / 128))?;
        let y = args
            .d_logits_f16
            .as_typed_mut::<u16>(target_ws_arena, m_u * v_u)?;
        W4a16Kernels::new(catalog).w4a16_linear(
            list,
            TypedW4a16LinearArgs {
                x,
                qweight,
                scales,
                y,
                m: args.num_drafts,
                n: lm_v,
                k: h,
                residual: TypedResidual::None,
            },
            None,
            &[],
        )?;
    }
    lk.inkling_dspark_topk256_f16(
        list,
        &DsparkTopk256F16Params {
            base_logits_f16: args.d_logits_f16.addr,
            cand_val: ds.d_cand_val.addr,
            cand_tok: cand_dst,
            vocab_stride: lm_v,
            argmax_vocab: lm_av,
        },
        args.num_drafts,
    )?;
    if ds.draft_vocab > 0 {
        // Remap pruned candidate IDs [0..draft_vocab) -> target token IDs on GPU.
        let count = (args.num_drafts as usize) * DSPARK_CANDS;
        let embed_map = ds
            .d_draft_vocab_map
            .as_typed_ref::<u16>(&ds.weight_arena, ds.draft_vocab * 2)?;
        let mut scope = ds.ws_arena.disjoint_scope();
        let ids = ds.d_cand_tok_raw.borrow_ref::<i32>(&mut scope, count)?;
        let out = ds.d_cand_tok.borrow_mut::<u16>(&mut scope, count * 2)?;
        misc.embed_lookup(list, embed_map, ids, out, count as i32, 2, None, &[])?;
    }
    Ok(())
}

fn run_dspark_markov_rerank(
    catalog: &KernelCatalog,
    list: &mut ImmediateList,
    ds: &mut DsparkState,
    lm_head: LinearWeight,
    h: i32,
    out_drafts: &mut [i32],
) -> Result<(), EngineError> {
    let num_drafts = out_drafts.len();
    let w1_addr = pinned_addr(&ds.h_markov_w1);
    let lk = LoopKernels::new(catalog);
    for i in 0..num_drafts {
        lk.inkling_dspark_markov_step(
            list,
            &DsparkMarkovStepArgs {
                h_markov_w1: w1_addr,
                rnn_w_sp: ds.d_rnn_w_sp.addr,
                rnn_bias: ds.d_rnn_bias.addr,
                c_h_i: ds.d_c_h.offset_bytes(i * 3 * DSPARK_MARKOV_RANK * 4).addr,
                c_f: ds.d_c_f.addr,
                hidden_out_w: ds.d_hidden_out_w.addr,
                hidden_out_b: ds.d_hidden_out_b.addr,
                prev_tok_dev: ds.d_draft_toks.offset_bytes(i * 4).addr,
                state: ds.d_state.addr,
                raw_rnn: ds.d_raw_rnn.addr,
                delta_h: ds.d_delta_h.addr,
                hidden: h,
                rank: DSPARK_MARKOV_RANK as i32,
            },
        )?;
        lk.inkling_dspark_markov_rerank_argmax(
            list,
            &DsparkMarkovRerankArgmaxArgs {
                lm_head_w: lm_head.w.addr,
                lm_head_s: lm_head.s.addr,
                delta_h: ds.d_delta_h.addr,
                cand_val: ds.d_cand_val.offset_bytes(i * DSPARK_CANDS * 4).addr,
                cand_tok: ds.d_cand_tok.offset_bytes(i * DSPARK_CANDS * 4).addr,
                cand_scores: ds.d_cand_scores.addr,
                out_tok: ds.d_draft_toks.offset_bytes((i + 1) * 4).addr,
                hidden: h,
            },
        )?;
    }
    ds.d_draft_toks.offset_bytes(4).copy_d2h(
        &ds.ws_arena,
        list,
        &mut ds.h_draft_toks,
        4,
        num_drafts * 4,
        None,
        &[],
    )?;
    list.synchronize()?;
    for (i, c) in ds.h_draft_toks.as_bytes()[4..(num_drafts + 1) * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
    {
        out_drafts[i] = i32::from_le_bytes(*c);
    }
    Ok(())
}

fn reserve_array<const N: usize>(
    arena: &mut DeviceArena,
    sizes: [usize; N],
) -> Result<[xedeek_l0::ArenaAlloc; N], EngineError> {
    let mut out = [ZERO_ALLOC; N];
    for (dst, bytes) in out.iter_mut().zip(sizes) {
        *dst = arena.reserve(bytes)?;
    }
    Ok(out)
}

fn slices_array<const N: usize>(
    arena: &DeviceArena,
    allocs: [xedeek_l0::ArenaAlloc; N],
) -> Result<[DevSlice; N], EngineError> {
    let mut out = [DevSlice::null(); N];
    for (dst, alloc) in out.iter_mut().zip(allocs) {
        *dst = DevSlice::from_alloc(arena, alloc)?;
    }
    Ok(out)
}

fn dspark_layer_payloads(dl: &xedeek_hf::DsparkLayerPacked) -> [&[u8]; 16] {
    [
        cast_slice(&dl.attn_norm),
        cast_slice(&dl.dflare_norm),
        cast_slice(&dl.q_norm),
        cast_slice(&dl.k_norm),
        cast_slice(&dl.k_norm_ctx),
        cast_slice(&dl.mlp_norm),
        dl.qkv.qweight_bytes(),
        dl.qkv.scale_bytes(),
        dl.kv_ctx.qweight_bytes(),
        dl.kv_ctx.scale_bytes(),
        dl.o_proj.qweight_bytes(),
        dl.o_proj.scale_bytes(),
        dl.gate_up.qweight_bytes(),
        dl.gate_up.scale_bytes(),
        dl.down.qweight_bytes(),
        dl.down.scale_bytes(),
    ]
}

fn load_pruned_dspark_lm_head(
    hf_dir: &Path,
    mtp_path: &Path,
    active_vocab: usize,
) -> Result<Option<crate::dflash2::loader::PrunedDraftLmHead>, EngineError> {
    let vocab_cap = active_vocab.min(INKLING_UNPADDED_VOCAB);
    if vocab_cap <= INKLING_DSPARK_DRAFT_VOCAB {
        return Ok(None);
    }
    let tok_path = [
        hf_dir.join("tokenizer.json"),
        mtp_path.parent().unwrap_or(hf_dir).join("tokenizer.json"),
    ]
    .into_iter()
    .find(|p| p.is_file());
    let Some(tok_path) = tok_path else {
        return Ok(None);
    };
    let (draft_to_target, _stats) =
        load_split_bpe_pruned_vocab_map(&tok_path, INKLING_DSPARK_DRAFT_VOCAB, vocab_cap)?;
    let (qw, sc) = extract_inkling_pruned_lm_head(hf_dir, &draft_to_target)?;
    Ok(Some(crate::dflash2::loader::PrunedDraftLmHead {
        qw,
        sc,
        draft_to_target,
    }))
}

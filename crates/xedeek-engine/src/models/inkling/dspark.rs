//! Built-in 3-layer `DsparkMtpDrafter` (loaded directly from HF `mtp.safetensors`)
//! with pinned-DDR5 `markov_w1`, `B=8` block draft, and Top-256 Markov reranking.

use std::path::Path;

use bytemuck::cast_slice;
use xedeek_hf::{
    extract_inkling_pruned_lm_head, load_dspark_mtp_weights, load_split_bpe_pruned_vocab_map,
};
use xedeek_l0::{DeviceArena, PinnedHostBuffer};

use crate::causal_target::{
    upload_bytes_arena, with_upload_ring, DevSlice, MAX_VERIFY_M, ZERO_ALLOC,
};
use crate::flash_next::runtime_ops::pinned_addr;
use crate::models::loader::upload_rope_tables_arena;
use crate::EngineError;

use super::kernels_dspark::{
    inkling_dspark_attn, inkling_dspark_block_qk_rope, inkling_dspark_init_block,
    inkling_dspark_markov_pre, inkling_dspark_markov_rerank_argmax, inkling_dspark_markov_step,
    inkling_dspark_mix, inkling_dspark_store_ctx_kv, inkling_dspark_swiglu,
    inkling_dspark_topk256_f16, DSPARK_BLOCK_SIZE, DSPARK_CANDS, DSPARK_MAX_DRAFTS,
};
use super::state::{
    DsparkLayerWeights, DsparkState, InklingRunner, INKLING_BATCH_M, INKLING_DSPARK_DRAFT_VOCAB,
    INKLING_UNPADDED_VOCAB,
};

const DSPARK_COMMIT_SUB_BATCH: usize = 16;

impl InklingRunner {
    /// Loads the built-in 3-layer DSpark MTP drafter directly from `mtp.safetensors`
    /// (or an HF checkpoint directory containing `mtp.safetensors`).
    pub fn load_dspark_mtp(&mut self, mtp_path: impl AsRef<Path>) -> Result<(), EngineError> {
        let packed = load_dspark_mtp_weights(mtp_path.as_ref(), &self.cfg)?;
        let dcfg = packed.config;
        if dcfg.num_hidden_layers != 3
            || packed.layers.len() != 3
            || dcfg.hidden_size != self.cfg.hidden_size
            || dcfg.num_attention_heads != self.cfg.num_attention_heads
            || dcfg.num_key_value_heads != self.cfg.num_key_value_heads
            || dcfg.head_dim != self.cfg.head_dim
        {
            return Err(EngineError::Runtime(
                "DSpark MTP safetensors config mismatch with Inkling-2-Mini target".into(),
            ));
        }

        let rank = packed.rank;
        let mut h_markov_w1 =
            PinnedHostBuffer::alloc_aligned(&self.ctx, packed.markov_w1_f16.len())?;
        h_markov_w1.write_bytes(&packed.markov_w1_f16)?;

        let pruned_lm = load_pruned_dspark_lm_head(
            &self.hf_dir,
            mtp_path.as_ref(),
            self.cfg.active_lm_head_vocab as usize,
        )?;

        let mut weight_arena = DeviceArena::for_device(&self.ctx);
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
        let mut g_allocs = [ZERO_ALLOC; 10];
        for (slot, payload) in g_allocs.iter_mut().zip(global_payloads) {
            *slot = weight_arena.reserve(payload.len())?;
        }
        let (a_dlm_w, a_dlm_s, a_dmap) = if let Some((ref qw, ref sc, ref vmap)) = pruned_lm {
            (
                weight_arena.reserve(qw.len() * 4)?,
                weight_arena.reserve(sc.len() * 2)?,
                weight_arena.reserve(vmap.len() * 4)?,
            )
        } else {
            (ZERO_ALLOC, ZERO_ALLOC, ZERO_ALLOC)
        };

        let mut lallocs = Vec::with_capacity(3);
        for dl in &packed.layers {
            let mut arr = [ZERO_ALLOC; 16];
            for (slot, bytes) in arr.iter_mut().zip(dspark_layer_payloads(dl)) {
                *slot = weight_arena.reserve(bytes.len())?;
            }
            lallocs.push(arr);
        }

        weight_arena.materialize(&self.ctx)?;
        let weight_vram_bytes = weight_arena.total_allocated_bytes() as u64;
        let list = self.runtime.compute()?;

        let mut g_slices = [DevSlice::null(); 10];
        for (dst, alloc) in g_slices.iter_mut().zip(g_allocs) {
            *dst = DevSlice::from_alloc(&weight_arena, alloc)?;
        }
        let (draft_vocab, d_draft_lm_w, d_draft_lm_s, d_draft_vocab_map) =
            if let Some((_, _, ref vmap)) = pruned_lm {
                (
                    vmap.len(),
                    DevSlice::from_alloc(&weight_arena, a_dlm_w)?,
                    DevSlice::from_alloc(&weight_arena, a_dlm_s)?,
                    DevSlice::from_alloc(&weight_arena, a_dmap)?,
                )
            } else {
                (0, DevSlice::null(), DevSlice::null(), DevSlice::null())
            };

        let swa = if self.cfg.swa_window_size > 0 {
            self.cfg.swa_window_size as usize
        } else {
            1024
        };
        let kv_dim = self.cfg.kv_dim() as usize;
        let mut kv_arena = DeviceArena::for_device(&self.ctx);
        let mut kv_allocs = [(false, 0usize, ZERO_ALLOC, ZERO_ALLOC); 3];
        for (l, ka) in kv_allocs.iter_mut().enumerate() {
            let is_loc = l == 0 || l == 2;
            let cap = if is_loc {
                swa + MAX_VERIFY_M
            } else {
                self.max_ctx
            };
            let b = cap * kv_dim * 2;
            *ka = (is_loc, cap, kv_arena.reserve(b)?, kv_arena.reserve(b)?);
        }
        kv_arena.materialize(&self.ctx)?;
        let kv_vram_bytes = kv_arena.total_allocated_bytes() as u64;

        let mut layers: [DsparkLayerWeights; 3] = Default::default();
        with_upload_ring(&self.ctx, list, |ring, list| {
            for (&dst, payload) in g_slices.iter().zip(global_payloads) {
                upload_bytes_arena(&mut weight_arena, list, ring, dst, payload)?;
            }
            if let Some((ref qw, ref sc, ref vmap)) = pruned_lm {
                upload_bytes_arena(&mut weight_arena, list, ring, d_draft_lm_w, cast_slice(qw))?;
                upload_bytes_arena(&mut weight_arena, list, ring, d_draft_lm_s, cast_slice(sc))?;
                upload_bytes_arena(
                    &mut weight_arena,
                    list,
                    ring,
                    d_draft_vocab_map,
                    cast_slice(vmap),
                )?;
            }
            for (l, (dl, allocs)) in packed.layers.iter().zip(lallocs.iter()).enumerate() {
                let mut s = [DevSlice::null(); 16];
                for (i, payload) in dspark_layer_payloads(dl).into_iter().enumerate() {
                    let ds = DevSlice::from_alloc(&weight_arena, allocs[i])?;
                    upload_bytes_arena(&mut weight_arena, list, ring, ds, payload)?;
                    s[i] = ds;
                }
                let (is_local, kv_cap, ka, va) = kv_allocs[l];
                layers[l] = DsparkLayerWeights {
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
                    k_cache: DevSlice::from_alloc(&kv_arena, ka)?,
                    v_cache: DevSlice::from_alloc(&kv_arena, va)?,
                };
            }
            Ok(())
        })?;
        drop(packed);

        let (hidden, q_dim, half_d) = (
            self.cfg.hidden_size as usize,
            self.cfg.q_dim() as usize,
            (self.cfg.head_dim / 2) as usize,
        );
        let inter = dcfg.intermediate_size as usize;
        let (b_sz, k_max) = (DSPARK_BLOCK_SIZE, DSPARK_MAX_DRAFTS);
        let mut ws_arena = DeviceArena::for_device(&self.ctx);
        let ws_sizes: [usize; 22] = [
            self.max_ctx * half_d * 4,
            self.max_ctx * half_d * 4,
            4 * INKLING_BATCH_M * hidden * 2,
            3 * DSPARK_COMMIT_SUB_BATCH * hidden * 2,
            DSPARK_COMMIT_SUB_BATCH * 2 * kv_dim * 2,
            16 * hidden * 2,
            b_sz * hidden * 2,
            b_sz * hidden * 2,
            b_sz * (q_dim + 2 * kv_dim) * 2,
            b_sz * q_dim * 2,
            b_sz * 2 * inter * 2,
            b_sz * inter * 2,
            3 * rank * 4,
            k_max * 3 * rank * 4,
            rank * 4,
            3 * rank * 4,
            hidden * 2,
            k_max * DSPARK_CANDS * 4,
            k_max * DSPARK_CANDS * 4,
            k_max * DSPARK_CANDS * 4,
            DSPARK_CANDS * 4,
            b_sz * 4,
        ];
        let mut ws_allocs = [ZERO_ALLOC; 22];
        for (slot, bytes) in ws_allocs.iter_mut().zip(ws_sizes) {
            *slot = ws_arena.reserve(bytes)?;
        }
        ws_arena.materialize(&self.ctx)?;
        let ws_vram_bytes = ws_arena.total_allocated_bytes() as u64;
        let mut w = [DevSlice::null(); 22];
        for (dst, alloc) in w.iter_mut().zip(ws_allocs) {
            *dst = DevSlice::from_alloc(&ws_arena, alloc)?;
        }
        upload_rope_tables_arena(
            &self.ctx,
            &mut ws_arena,
            list,
            w[0],
            w[1],
            self.max_ctx,
            self.cfg.head_dim as usize,
            dcfg.rope_theta,
        )?;
        let fr_slab = ws_arena.slab_mut(w[5].alloc.slab_idx)?;
        list.fill_zero_at(
            fr_slab,
            w[5].alloc.offset + w[5].inner_off,
            16 * hidden * 2,
            None,
            &[],
        )?;
        list.synchronize()?;

        self.dspark = Some(DsparkState {
            capture_taps: false,
            inter,
            rank,
            weight_vram_bytes,
            kv_vram_bytes,
            ws_vram_bytes,
            weight_arena,
            kv_arena,
            ws_arena,
            h_markov_w1,
            h_draft_toks: PinnedHostBuffer::alloc_aligned(&self.ctx, b_sz * 4)?,
            layers,
            d_fuse_alpha: g_slices[0],
            d_mask_embed: g_slices[1],
            d_final_norm: g_slices[2],
            d_markov_dflare_norm: g_slices[3],
            d_rnn_w_sp: g_slices[4],
            d_rnn_w_h: g_slices[5],
            d_rnn_w_f: g_slices[6],
            d_rnn_bias: g_slices[7],
            d_hidden_out_w: g_slices[8],
            d_hidden_out_b: g_slices[9],
            d_rope_cos: w[0],
            d_rope_sin: w[1],
            d_taps: w[2],
            d_mix: w[3],
            d_kv_tmp: w[4],
            d_f_ring: w[5],
            d_block_x: w[6],
            d_normed: w[7],
            d_qkv: w[8],
            d_attn_out: w[9],
            d_gu: w[10],
            d_swiglu: w[11],
            d_c_f: w[12],
            d_c_h: w[13],
            d_state: w[14],
            d_raw_rnn: w[15],
            d_delta_h: w[16],
            d_cand_val: w[17],
            d_cand_tok_raw: w[18],
            d_cand_tok: w[19],
            d_cand_scores: w[20],
            d_draft_toks: w[21],
            draft_vocab,
            d_draft_lm_w,
            d_draft_lm_s,
            d_draft_vocab_map,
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
            .as_ref()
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
            let sub = (b_count - off).min(DSPARK_COMMIT_SUB_BATCH);
            let taps_sub = ds.d_taps.offset_bytes(off * h_bytes).addr;
            let pos_sub = (pos_start + off) as i32;
            inkling_dspark_mix(
                &self.catalog,
                list,
                taps_sub,
                sub as i32,
                tap_stride as i32,
                ds.d_fuse_alpha.addr,
                ds.layers[0].dflare_norm.addr,
                ds.layers[1].dflare_norm.addr,
                ds.layers[2].dflare_norm.addr,
                ds.d_markov_dflare_norm.addr,
                ds.d_mix.addr,
                ds.d_f_ring.addr,
                h,
                eps,
                pos_sub,
            )?;
            for l in 0..3 {
                let dl = &ds.layers[l];
                let mix_l = ds.d_mix.offset_bytes(l * sub * h_bytes).addr;
                xedeek_l0::W4a16Kernels::new(&self.catalog).w4a16_linear(
                    list,
                    mix_l,
                    dl.kv_ctx_w.addr,
                    dl.kv_ctx_s.addr,
                    ds.d_kv_tmp.addr,
                    sub as i32,
                    2 * kv_dim,
                    h,
                    None,
                    None,
                    &[],
                )?;
                inkling_dspark_store_ctx_kv(
                    &self.catalog,
                    list,
                    ds.d_kv_tmp.addr,
                    dl.k_norm_ctx.addr,
                    ds.d_rope_cos.addr,
                    ds.d_rope_sin.addr,
                    dl.k_cache.addr,
                    dl.v_cache.addr,
                    sub as i32,
                    n_kv,
                    head_d,
                    dl.kv_cap as i32,
                    eps,
                    pos_sub,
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
        let (h, n_heads, n_kv, head_d) = (
            self.cfg.hidden_size as i32,
            self.cfg.num_attention_heads as i32,
            self.cfg.num_key_value_heads as i32,
            self.cfg.head_dim as i32,
        );
        let (q_dim, kv_dim, ds_inter, rank) = (
            self.cfg.q_dim() as i32,
            self.cfg.kv_dim() as i32,
            ds.inter as i32,
            ds.rank as i32,
        );
        let qkv_dim = q_dim + 2 * kv_dim;
        let swa = if self.cfg.swa_window_size > 0 {
            self.cfg.swa_window_size as i32
        } else {
            1024
        };
        let active_vocab = self.cfg.active_lm_head_vocab as i32;
        let argmax_vocab = active_vocab.min(INKLING_UNPADDED_VOCAB as i32);
        let eps = self.cfg.rms_norm_eps;
        let n_d = num_drafts as i32;

        ds.h_draft_toks.as_bytes_mut()[0..4].copy_from_slice(&anchor_tok.to_le_bytes());
        let list = self.runtime.compute()?;
        ds.d_draft_toks
            .copy_h2d(&mut ds.ws_arena, list, &ds.h_draft_toks, 0, 4, None, &[])?;
        inkling_dspark_init_block(
            &self.catalog,
            list,
            pinned_addr(&self.h_embed_tokens),
            self.d_embed_norm.addr,
            ds.d_mask_embed.addr,
            anchor_tok,
            ds.d_block_x.addr,
            b_sz,
            h,
            eps,
        )?;
        let misc = xedeek_l0::MiscKernels::new(&self.catalog);
        let w4 = xedeek_l0::W4a16Kernels::new(&self.catalog);
        for dl in &ds.layers {
            misc.rmsnorm(
                list,
                ds.d_block_x.addr,
                dl.attn_norm.addr,
                ds.d_normed.addr,
                b_sz,
                h,
                eps,
                None,
                &[],
            )?;
            w4.w4a16_linear(
                list,
                ds.d_normed.addr,
                dl.qkv_w.addr,
                dl.qkv_s.addr,
                ds.d_qkv.addr,
                b_sz,
                qkv_dim,
                h,
                None,
                None,
                &[],
            )?;
            inkling_dspark_block_qk_rope(
                &self.catalog,
                list,
                ds.d_qkv.addr,
                dl.q_norm.addr,
                dl.k_norm.addr,
                ds.d_rope_cos.addr,
                ds.d_rope_sin.addr,
                b_sz,
                n_heads,
                n_kv,
                head_d,
                eps,
                pos_start as i32,
            )?;
            let max_win = if dl.is_local { swa } else { dl.kv_cap as i32 };
            inkling_dspark_attn(
                &self.catalog,
                list,
                ds.d_qkv.addr,
                dl.k_cache.addr,
                dl.v_cache.addr,
                ds.d_attn_out.addr,
                b_sz,
                n_heads,
                n_kv,
                head_d,
                dl.kv_cap as i32,
                max_win,
                pos_start as i32,
            )?;
            w4.w4a16_linear(
                list,
                ds.d_attn_out.addr,
                dl.o_w.addr,
                dl.o_s.addr,
                ds.d_block_x.addr,
                b_sz,
                h,
                q_dim,
                Some(ds.d_block_x.addr),
                None,
                &[],
            )?;
            misc.rmsnorm(
                list,
                ds.d_block_x.addr,
                dl.mlp_norm.addr,
                ds.d_normed.addr,
                b_sz,
                h,
                eps,
                None,
                &[],
            )?;
            w4.w4a16_linear(
                list,
                ds.d_normed.addr,
                dl.gate_up_w.addr,
                dl.gate_up_s.addr,
                ds.d_gu.addr,
                b_sz,
                2 * ds_inter,
                h,
                None,
                None,
                &[],
            )?;
            inkling_dspark_swiglu(
                &self.catalog,
                list,
                ds.d_gu.addr,
                ds.d_swiglu.addr,
                b_sz,
                ds_inter,
            )?;
            w4.w4a16_linear(
                list,
                ds.d_swiglu.addr,
                dl.down_w.addr,
                dl.down_s.addr,
                ds.d_block_x.addr,
                b_sz,
                h,
                ds_inter,
                Some(ds.d_block_x.addr),
                None,
                &[],
            )?;
        }
        misc.rmsnorm(
            list,
            ds.d_block_x.offset_bytes((h as usize) * 2).addr,
            ds.d_final_norm.addr,
            ds.d_normed.addr,
            n_d,
            h,
            eps,
            None,
            &[],
        )?;
        inkling_dspark_markov_pre(
            &self.catalog,
            list,
            ds.d_f_ring.addr,
            ds.d_normed.addr,
            ds.d_rnn_w_f.addr,
            ds.d_rnn_w_h.addr,
            ds.d_c_f.addr,
            ds.d_c_h.addr,
            ds.d_state.addr,
            n_d,
            h,
            rank,
            pos_start as i32,
        )?;
        if ds.draft_vocab > 0 {
            let dv = ds.draft_vocab as i32;
            w4.w4a16_linear(
                list,
                ds.d_normed.addr,
                ds.d_draft_lm_w.addr,
                ds.d_draft_lm_s.addr,
                self.ws.d_logits_f16.addr,
                n_d,
                dv,
                h,
                None,
                None,
                &[],
            )?;
            inkling_dspark_topk256_f16(
                &self.catalog,
                list,
                self.ws.d_logits_f16.addr,
                ds.d_cand_val.addr,
                ds.d_cand_tok_raw.addr,
                n_d,
                dv,
                dv,
            )?;
            // Remap pruned candidate IDs [0..draft_vocab) -> target token IDs in-place on GPU.
            misc.embed_lookup(
                list,
                ds.d_draft_vocab_map.addr,
                ds.d_cand_tok_raw.addr,
                ds.d_cand_tok.addr,
                n_d * (DSPARK_CANDS as i32),
                2,
                None,
                &[],
            )?;
        } else {
            w4.w4a16_linear(
                list,
                ds.d_normed.addr,
                self.lm_head.w.addr,
                self.lm_head.s.addr,
                self.ws.d_logits_f16.addr,
                n_d,
                active_vocab,
                h,
                None,
                None,
                &[],
            )?;
            inkling_dspark_topk256_f16(
                &self.catalog,
                list,
                self.ws.d_logits_f16.addr,
                ds.d_cand_val.addr,
                ds.d_cand_tok.addr,
                n_d,
                active_vocab,
                argmax_vocab,
            )?;
        }

        let w1_addr = pinned_addr(&ds.h_markov_w1);
        for i in 0..num_drafts {
            inkling_dspark_markov_step(
                &self.catalog,
                list,
                w1_addr,
                ds.d_rnn_w_sp.addr,
                ds.d_rnn_bias.addr,
                ds.d_c_h.offset_bytes(i * 3 * (rank as usize) * 4).addr,
                ds.d_c_f.addr,
                ds.d_hidden_out_w.addr,
                ds.d_hidden_out_b.addr,
                ds.d_draft_toks.offset_bytes(i * 4).addr,
                ds.d_state.addr,
                ds.d_raw_rnn.addr,
                ds.d_delta_h.addr,
                h,
                rank,
            )?;
            inkling_dspark_markov_rerank_argmax(
                &self.catalog,
                list,
                self.lm_head.w.addr,
                self.lm_head.s.addr,
                ds.d_delta_h.addr,
                ds.d_cand_val.offset_bytes(i * DSPARK_CANDS * 4).addr,
                ds.d_cand_tok.offset_bytes(i * DSPARK_CANDS * 4).addr,
                ds.d_cand_scores.addr,
                ds.d_draft_toks.offset_bytes((i + 1) * 4).addr,
                h,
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

type PrunedDsparkLmHead = (Vec<u32>, Vec<u16>, Vec<u32>);

fn load_pruned_dspark_lm_head(
    hf_dir: &Path,
    mtp_path: &Path,
    active_vocab: usize,
) -> Result<Option<PrunedDsparkLmHead>, EngineError> {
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
    let (vocab_map, _stats) =
        load_split_bpe_pruned_vocab_map(&tok_path, INKLING_DSPARK_DRAFT_VOCAB, vocab_cap)?;
    let (qw, sc) = extract_inkling_pruned_lm_head(hf_dir, &vocab_map)?;
    Ok(Some((qw, sc, vocab_map)))
}

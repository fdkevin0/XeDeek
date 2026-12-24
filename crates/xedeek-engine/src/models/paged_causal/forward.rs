//! Unified batched forward execution (`prefill`, `decode_one`, `verify_batch_topk64`,
//! `forward_batch_decode`, `commit_verify`, NVMe state checkpointing) for [`PagedCausalState`].

use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::causal_target::{DFlashTargetRef, PrefixRestore, MAX_VERIFY_M};
use crate::lm_head::LM_VERIFY_TOPK;
use crate::models::causal::{
    commit_paged_verify, dispatch_paged_gqa_128_block, make_dflash_target_ref, rmsnorm_f16_typed,
    run_paged_batch_decode, run_paged_chunk_slot, run_paged_verify_batch, run_prefill_chunks,
    Gqa128Layer, Gqa128Scratch, PagedAttnSlots, PagedForwardTarget, PagedIo,
};
use crate::models::nvme_cache::{
    restore_paged_kv_nvme_slot, restore_paged_kv_with_buffers, save_device_segments,
    save_paged_kv_nvme_slot, SegmentSrc,
};
use crate::moe::{
    dispatch_router_512_topk, MoeExecutor, MoeGpuCtx, MoePass, RoutedStep, Router512Dispatch,
};
use crate::EngineError;

use super::types::{
    GdnSpecRollback, PagedCausalMoeStats, PagedCausalState, PagedChannelMixer, PagedExecMode,
    PagedLayerWeights, PagedTokenMixer,
};

impl PagedForwardTarget for PagedCausalState {
    fn paged_io(&mut self) -> PagedIo<'_> {
        PagedIo {
            runtime: &mut self.runtime,
            catalog: &self.catalog,
            cfg: &self.cfg,
            kv: &mut self.kv,
            embed_tokens_f16: &self.embed_tokens_f16,
            h_embed_stage: &mut self.ws.h_embed_stage,
            weight_arena: &self.weight_arena,
            ws_arena: &mut self.ws_arena,
            d_residual: self.ws.s.d_residual,
            final_norm: self.final_norm,
            d_norm: self.ws.s.d_norm,
            lm_head: &mut self.lm_head,
            aux: &mut self.aux,
        }
    }
}

impl PagedCausalState {
    pub(crate) fn runtime_info(&self) -> ModelRuntimeInfo {
        let spec_vram = self
            .spec_rollback
            .as_ref()
            .map_or(0, GdnSpecRollback::vram_bytes);
        let (hot_cap, moe_vram, moe_quant, num_experts, vram_cap_bytes) =
            if let Some(moe) = self.moe_exec.as_ref() {
                let (hc, mv, mq) = moe.runtime_meta();
                (
                    hc as i32,
                    mv,
                    mq,
                    self.cfg.num_experts as i32,
                    self.vram_cap_bytes,
                )
            } else {
                (0, 0, self.weight_label.into(), 0, 0)
            };
        ModelRuntimeInfo {
            model_name: self.model_name.clone(),
            max_ctx: self.max_ctx as i32,
            hot_cap,
            num_experts,
            moe_quant,
            vram_used_bytes: self.vram_used_bytes + self.aux.vram_bytes() + spec_vram + moe_vram,
            vram_cap_bytes,
            dflash2_enabled: false,
        }
    }

    pub(crate) fn moe_runtime_stats(&self) -> PagedCausalMoeStats {
        let (total_routed, vram_hits, cpu_misses, eplb_promotions) = self
            .moe_exec
            .as_ref()
            .map_or((0, 0, 0, 0), MoeExecutor::aggregate_stats);
        PagedCausalMoeStats {
            total_routed,
            vram_hits,
            cpu_misses,
            eplb_promotions,
            total_layer_tokens: self.total_layer_tokens,
        }
    }

    pub(crate) fn kv_nvme_hits(&self) -> u64 {
        self.nvme_cache.hits()
    }
    pub(crate) fn flush_nvme(&mut self) {
        self.nvme_cache.flush();
    }
    pub(crate) fn max_batch_size(&self) -> usize {
        self.kv.max_slots()
    }
    pub(crate) fn hot_cap(&self) -> usize {
        self.moe_exec.as_ref().map_or(0, |m| m.runtime_meta().0)
    }

    pub(crate) fn can_fit_slot(&self, slot: usize, total_tokens: usize) -> bool {
        slot < self.kv.max_slots() && self.kv.can_fit_tokens_slot(slot, total_tokens)
    }

    pub(crate) fn flush_on_drop(&mut self) {
        if let Some(moe) = self.moe_exec.as_mut() {
            let _ = moe.flush_and_save(self.hot_order_path.as_deref());
            let _ = self.runtime.enter_idle();
        }
    }

    pub(crate) fn enter_idle(&mut self) -> Result<(), EngineError> {
        if let Some(moe) = self.moe_exec.as_mut() {
            moe.flush_and_save(self.hot_order_path.as_deref())?;
        }
        self.runtime.enter_idle().map_err(EngineError::from)
    }

    pub(crate) fn reset_all_state(&mut self) -> Result<(), EngineError> {
        if let Some(moe) = self.moe_exec.as_mut() {
            moe.reset(true)?;
        }
        self.kv.reset();
        self.last_verify_m = 0;
        self.last_verify_pos_start = 0;
        self.last_slot_argmax.fill(None);
        if self.num_gdn_layers > 0 {
            let list = self.runtime.compute()?;
            for buf in self
                .d_gdn_conv_states
                .iter_mut()
                .chain(&mut self.d_gdn_rec_states)
            {
                let len = buf.len();
                list.fill_zero_at(buf, 0, len, None, &[])?;
            }
            list.synchronize()?;
        }
        Ok(())
    }

    pub(crate) fn reset_single_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        if slot >= self.kv.max_slots() {
            return Err(EngineError::Runtime(format!(
                "paged_causal reset_slot {slot} out of bounds (max={})",
                self.kv.max_slots()
            )));
        }
        if let Some(moe) = self.moe_exec.as_mut() {
            if slot == 0 {
                moe.reset(false)?;
                self.last_verify_m = 0;
                self.last_verify_pos_start = 0;
            } else {
                moe.flush_and_save(None)?;
            }
        }
        self.kv.reset_slot(slot);
        self.last_slot_argmax[slot] = None;
        if self.num_gdn_layers > 0 {
            let list = self.runtime.compute()?;
            let (cl, rl) = (
                self.d_gdn_conv_states[slot].len(),
                self.d_gdn_rec_states[slot].len(),
            );
            list.fill_zero_at(&mut self.d_gdn_conv_states[slot], 0, cl, None, &[])?;
            list.fill_zero_at(&mut self.d_gdn_rec_states[slot], 0, rl, None, &[])?;
            list.synchronize()?;
        }
        Ok(())
    }

    pub(crate) fn dflash_target_ref(&mut self) -> Option<DFlashTargetRef<'_>> {
        make_dflash_target_ref(
            &mut self.runtime,
            &self.catalog,
            &self.embed_tokens_f16,
            &self.lm_head,
            &self.aux,
            &self.cfg,
        )
    }

    pub(crate) fn try_restore_nvme_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        if self.num_gdn_layers > 0 {
            if slot >= self.d_gdn_conv_states.len() {
                return Ok(PrefixRestore::default());
            }
            let mut extra = [
                &mut self.d_gdn_conv_states[slot],
                &mut self.d_gdn_rec_states[slot],
            ];
            let (restore, meta_next_tok) = restore_paged_kv_with_buffers(
                &self.nvme_cache,
                &mut self.kv,
                &mut extra,
                &mut self.nvme_stage,
                &mut self.runtime,
                slot,
                prompt_ids,
                max_restore_tokens,
                need_logits,
            )?;
            if restore.cached_tokens > 0 {
                self.last_slot_argmax[slot] = meta_next_tok.map(|tok| (restore.cached_tokens, tok));
            }
            return Ok(restore);
        }
        let list = self.runtime.compute()?;
        restore_paged_kv_nvme_slot(
            &self.nvme_cache,
            &mut self.kv,
            &mut self.nvme_stage,
            list,
            slot,
            prompt_ids,
            max_restore_tokens,
        )
    }

    pub(crate) fn save_nvme_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
    ) -> Result<(), EngineError> {
        if self.num_gdn_layers > 0 {
            if slot >= self.d_gdn_conv_states.len() || tokens.len() > self.max_ctx {
                return Ok(());
            }
            let exact_next_token = self.last_slot_argmax[slot]
                .filter(|&(len, _)| len == tokens.len())
                .map(|(_, tok)| tok);
            let Some(stage) = self.nvme_stage.as_mut() else {
                return Ok(());
            };
            return save_device_segments(
                &self.nvme_cache,
                &mut self.runtime,
                stage,
                tokens,
                exact_next_token,
                &[
                    SegmentSrc::PagedKv {
                        kv: &self.kv,
                        slot,
                        n_tokens: tokens.len(),
                    },
                    SegmentSrc::DeviceBuf(&self.d_gdn_conv_states[slot]),
                    SegmentSrc::DeviceBuf(&self.d_gdn_rec_states[slot]),
                ],
            );
        }
        let list = self.runtime.compute()?;
        save_paged_kv_nvme_slot(
            &self.nvme_cache,
            &self.kv,
            &mut self.nvme_stage,
            list,
            slot,
            tokens,
        )
    }

    pub(crate) fn prefill(
        &mut self,
        prompt_ids: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let (max_ctx, chunk_m) = (self.max_ctx, self.prefill_chunk_m);
        run_prefill_chunks(
            "PagedCausalTarget",
            prompt_ids,
            pos_start,
            (max_ctx, chunk_m),
            compute_last,
            want_logits,
            |c, p, cl, wl| self.forward_chunk_slot(0, c, p, cl, wl, false, MoePass::Prefill),
        )
    }

    pub(crate) fn forward_chunk(
        &mut self,
        toks: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
        capture_aux: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let pass = if toks.len() == 1 {
            MoePass::Decode
        } else {
            MoePass::Prefill
        };
        self.forward_chunk_slot(
            0,
            toks,
            pos_start,
            compute_last,
            want_logits,
            capture_aux,
            pass,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "unified single-slot chunk forward with aux capture and MoE pass mode"
    )]
    pub(crate) fn forward_chunk_slot(
        &mut self,
        slot: usize,
        toks: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
        capture_aux: bool,
        pass: MoePass,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let (max_ctx, chunk_m) = (self.max_ctx, self.prefill_chunk_m);
        let (tok, logits) = run_paged_chunk_slot(
            self,
            "paged_causal",
            slot,
            toks,
            pos_start,
            max_ctx,
            chunk_m,
            compute_last,
            want_logits,
            |this, m| {
                this.run_layers(
                    m,
                    PagedExecMode::Single {
                        slot,
                        pos_start,
                        capture_aux,
                        record_replay: false,
                    },
                    pass,
                )
            },
        )?;
        self.last_slot_argmax[slot] = compute_last.then_some((pos_start + toks.len(), tok));
        Ok((tok, logits))
    }

    pub(crate) fn verify_batch_topk64(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        aux_layer_ids: &[u32],
        capture_aux: bool,
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<u64, EngineError> {
        self.forward_topk64(
            tokens,
            pos_start,
            MoePass::Verify,
            aux_layer_ids,
            capture_aux,
            out_vals,
            out_ids,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared Top-64 prefill_aux and verify_batch execution path"
    )]
    pub(crate) fn forward_topk64(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        pass: MoePass,
        aux_layer_ids: &[u32],
        capture_aux: bool,
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<u64, EngineError> {
        let (m, max_ctx, aux_cap) = (tokens.len(), self.max_ctx, self.layers.len() + 1);
        let do_aux = capture_aux && !aux_layer_ids.is_empty();
        let record_replay = pass == MoePass::Verify && self.num_gdn_layers > 0;
        let aux_addr = run_paged_verify_batch(
            self,
            "paged_causal",
            tokens,
            pos_start,
            max_ctx,
            aux_cap,
            aux_layer_ids,
            do_aux,
            out_vals,
            out_ids,
            |this| {
                if !record_replay {
                    return Ok(());
                }
                if this.spec_rollback.is_none() {
                    let ctx = this.runtime.context().clone();
                    let list = this.runtime.compute()?;
                    this.spec_rollback = Some(GdnSpecRollback::allocate(
                        &ctx,
                        list,
                        &this.cfg,
                        &this.layers,
                        this.num_gdn_layers,
                    )?);
                }
                this.snapshot_gdn_slot0()
            },
            |this, m| {
                this.run_layers(
                    m,
                    PagedExecMode::Single {
                        slot: 0,
                        pos_start,
                        capture_aux: do_aux,
                        record_replay,
                    },
                    pass,
                )
            },
        )?;
        if pass == MoePass::Verify {
            self.last_verify_pos_start = pos_start;
            self.last_verify_m = m;
        }
        self.last_slot_argmax[0] = out_ids
            .get((m - 1) * LM_VERIFY_TOPK)
            .copied()
            .map(|tok| (pos_start + m, tok));
        Ok(aux_addr)
    }

    pub(crate) fn commit_verify(&mut self, n_valid: usize) -> Result<(), EngineError> {
        let prev_m = self.last_verify_m;
        commit_paged_verify(
            &mut self.kv,
            self.last_verify_pos_start,
            &mut self.last_verify_m,
            n_valid,
        )?;
        if n_valid < prev_m && self.num_gdn_layers > 0 {
            self.replay_gdn_slot0(n_valid)?;
        }
        if let Some(moe_exec) = self.moe_exec.as_mut() {
            let (layers, moe_indices) = (&self.layers, &self.moe_layer_indices);
            moe_exec.commit_verify_routes(
                n_valid,
                &mut self.weight_arena,
                &mut self.runtime,
                |moe_i| match layers[moe_indices[moe_i]].channel {
                    PagedChannelMixer::HybridMoe { hot_experts, .. } => hot_experts,
                    PagedChannelMixer::Dense { .. } => unreachable!("moe_layer_indices invariant"),
                },
            )?;
        }
        Ok(())
    }

    pub(crate) fn forward_batch_decode(
        &mut self,
        slots: &[usize],
        tokens: &[i32],
        positions: &[usize],
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        let (max_slots, max_ctx) = (self.kv.max_slots().min(MAX_VERIFY_M), self.max_ctx);
        run_paged_batch_decode(
            self,
            "paged_causal",
            slots,
            tokens,
            positions,
            max_slots,
            max_ctx,
            out_vals,
            out_ids,
            |this, b| {
                this.run_layers(
                    b,
                    PagedExecMode::Multi { slots, positions },
                    MoePass::Decode,
                )
            },
        )
    }

    fn run_layers(
        &mut self,
        m: usize,
        mode: PagedExecMode<'_>,
        pass: MoePass,
    ) -> Result<(), EngineError> {
        let (m_i32, hidden, eps) = (m as i32, self.cfg.hidden_size as i32, self.cfg.rms_norm_eps);
        let (capture_aux, attn_slots) = match mode {
            PagedExecMode::Single {
                slot,
                pos_start,
                capture_aux,
                ..
            } => (capture_aux, PagedAttnSlots::Single { slot, pos_start }),
            PagedExecMode::Multi { slots, positions } => {
                (false, PagedAttnSlots::Multi { slots, positions })
            }
        };
        let gqa_ws = Gqa128Scratch {
            d_residual: self.ws.s.d_residual,
            d_norm: self.ws.s.d_norm,
            d_qkv: self.ws.s.d_qkv,
            d_qkv_planar: self.ws.s.d_qkv_planar,
            d_q_rot: self.ws.s.d_q_rot,
            d_attn_out: self.ws.s.d_attn_out,
            cos_addr: self.ws.d_rope_cos.device_addr(),
            sin_addr: self.ws.d_rope_sin.device_addr(),
        };
        for l in 0..self.layers.len() {
            let lw = self.layers[l];
            if capture_aux {
                let list = self.runtime.compute()?;
                self.aux
                    .capture_layer(&self.catalog, list, l, self.ws.s.d_residual.addr, m_i32)?;
            }
            self.dispatch_token_mixer(&lw, &gqa_ws, m, mode, attn_slots)?;
            self.dispatch_channel_mixer(&lw, m, (m_i32, hidden, eps), pass)?;
        }
        if capture_aux {
            let list = self.runtime.compute()?;
            self.aux.capture_layer(
                &self.catalog,
                list,
                self.layers.len(),
                self.ws.s.d_residual.addr,
                m_i32,
            )?;
        }
        Ok(())
    }

    fn rmsnorm_residual(
        &mut self,
        norm_w: crate::causal_target::DevSlice,
        m: i32,
    ) -> Result<(), EngineError> {
        let list = self.runtime.compute()?;
        rmsnorm_f16_typed(
            &self.catalog,
            list,
            &mut self.ws_arena,
            &self.weight_arena,
            self.ws.s.d_residual,
            norm_w,
            self.ws.s.d_norm,
            m,
            self.cfg.hidden_size as i32,
            self.cfg.rms_norm_eps,
        )
    }

    fn dispatch_token_mixer(
        &mut self,
        lw: &PagedLayerWeights,
        gqa_ws: &Gqa128Scratch,
        m: usize,
        mode: PagedExecMode<'_>,
        attn_slots: PagedAttnSlots<'_>,
    ) -> Result<(), EngineError> {
        match &lw.token {
            PagedTokenMixer::Gqa128 {
                kv_layer_idx,
                qkv,
                q_norm,
                k_norm,
                o_proj,
            } => {
                let list = self.runtime.compute()?;
                dispatch_paged_gqa_128_block(
                    &self.catalog,
                    &self.weight_arena,
                    &mut self.ws_arena,
                    list,
                    &self.kv,
                    *kv_layer_idx,
                    &self.cfg,
                    Gqa128Layer {
                        attn_norm: lw.attn_norm,
                        qkv,
                        q_norm: q_norm.opt_addr(),
                        k_norm: k_norm.opt_addr(),
                        o_proj,
                    },
                    gqa_ws,
                    m,
                    attn_slots,
                )
            }
            PagedTokenMixer::Gqa256Gated { .. } => {
                self.rmsnorm_residual(lw.attn_norm, m as i32)?;
                self.dispatch_gqa256_mixer(&lw.token, m, mode)
            }
            PagedTokenMixer::Gdn(gdn) => {
                self.rmsnorm_residual(lw.attn_norm, m as i32)?;
                self.dispatch_gdn_mixer(gdn, m, mode)
            }
        }
    }

    fn dispatch_channel_mixer(
        &mut self,
        lw: &PagedLayerWeights,
        m: usize,
        (m_i32, hidden, eps): (i32, i32, f32),
        pass: MoePass,
    ) -> Result<(), EngineError> {
        match lw.channel {
            PagedChannelMixer::Dense { mlp, inter } => {
                let _ = eps;
                self.rmsnorm_residual(lw.mlp_norm, m_i32)?;
                let list = self.runtime.compute()?;
                mlp.dispatch_from_norm(
                    &self.catalog,
                    &self.weight_arena,
                    &mut self.ws_arena,
                    list,
                    self.ws.s.d_norm,
                    self.ws.s.d_mlp_mid,
                    (self.ws.s.d_mlp_up.addr != 0).then_some(self.ws.s.d_mlp_up),
                    self.ws.s.d_residual,
                    self.ws.s.d_residual,
                    self.ws.nvfp4_seq.as_ref(),
                    m_i32,
                    hidden,
                    inter,
                )
            }
            PagedChannelMixer::HybridMoe {
                moe_layer_idx,
                router_w,
                router_bias,
                hot_experts,
            } => {
                self.rmsnorm_residual(lw.mlp_norm, m_i32)?;
                {
                    let list = self.runtime.compute()?;
                    let sc = self.ws.moe;
                    let router = Router512Dispatch {
                        x: self.ws.s.d_norm.addr,
                        router_w: router_w.addr,
                        router_bias: router_bias.opt_addr(),
                        router_logits: self.ws.s.d_router_logits.addr,
                        out_ids: sc.d_router_ids.addr,
                        out_wts: sc.d_router_wts.addr,
                        out_keff: Some(sc.d_router_keff.addr),
                        m,
                        top_p: self.moe_top_p,
                        min_k: self.moe_min_k,
                        ..Router512Dispatch::from_config(&self.cfg)
                    };
                    dispatch_router_512_topk(&self.catalog, list, &router)?;
                }
                self.total_layer_tokens += m as u64;
                let moe_exec = self
                    .moe_exec
                    .as_mut()
                    .ok_or_else(|| EngineError::Runtime("missing MoeExecutor".into()))?;
                let mut gpu = MoeGpuCtx {
                    weight_arena: &mut self.weight_arena,
                    ws_arena: &mut self.ws_arena,
                    runtime: &mut self.runtime,
                    catalog: &self.catalog,
                };
                moe_exec.exec_routed(
                    &RoutedStep {
                        moe_idx: moe_layer_idx,
                        m,
                        hot: &hot_experts,
                        sc: &self.ws.moe,
                        d_norm: self.ws.s.d_norm,
                        d_res: self.ws.s.d_residual,
                        pass,
                    },
                    &mut gpu,
                )
            }
        }
    }
}

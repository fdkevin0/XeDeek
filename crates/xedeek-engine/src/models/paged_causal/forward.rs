//! Unified batched forward execution (`prefill`, `decode_one`, `verify_batch_topk64`,
//! `forward_batch_decode`, `commit_verify`, NVMe state checkpointing) for [`PagedCausalTarget`].

use std::time::Instant;

use xedeek_l0::{ComputeSink, ImmediateList, KernelCatalog, L0Runtime};
use xedeek_runtime::api::MultimodalEmbedding;
use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::causal_target::{AuxCaptureBuf, DFlashTargetRef, DevSlice, PrefixRestore, MAX_VERIFY_M};
use crate::drafters::eagle3::{Eagle3Drafter, Eagle3Exec, EAGLE_CHUNK_M};
use crate::drafters::eagle3_spec::{Eagle3PrefillResult, Eagle3Target};
use crate::kv::dc_box::working_set::step_freeze_depth;
use crate::kv::dc_box::DcBoxConfig;
use crate::kv::nvme_cache::{
    restore_paged_kv_nvme_slot, restore_paged_kv_with_buffers, save_device_segments,
    save_paged_kv_nvme_slot, NvmeStateCache, SegmentSrc,
};
use crate::kv::KV_PAGE_TOKENS;
use crate::linear_dispatch::LinearWeight;
use crate::lm_head::LM_VERIFY_TOPK;
use crate::models::causal::{
    commit_paged_verify, dispatch_paged_gqa_128_block, make_dflash_target_ref, rmsnorm_f16_typed,
    run_paged_batch_decode, run_paged_chunk_slot, run_paged_verify_batch, run_prefill_chunks,
    Gqa128Layer, Gqa128Scratch, PagedAttnSlots, PagedForwardTarget, PagedIo,
};
use crate::moe::{MoeExecutor, MoeGpuCtx, MoePass, RoutedStep, Router512Dispatch};
use crate::multimodal::{ActiveMultimodalState, MropeShape, MultimodalGeometry};
use crate::telemetry::op_profiler::{
    OpClass, NUM_OP_CLASSES, OP_TAG_DENSE_MLP, OP_TAG_NORM_RESIDUAL,
};
use crate::EngineError;

use super::gdn::{dispatch_gdn_mixer, dispatch_gqa256_mixer};
use super::types::{
    GdnSpecRollback, PagedCausalMoeStats, PagedCausalTarget, PagedChannelMixer, PagedDispatchCtx,
    PagedExecMode, PagedLayerBackend, PagedLayerWeights, PagedTokenMixer, MAX_GDN_BATCH_SIZE,
};

impl PagedForwardTarget for PagedCausalTarget {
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
            slot_multimodal: &self.slot_multimodal,
        }
    }
}

impl PagedCausalTarget {
    pub(crate) fn load_ms(&self) -> f64 {
        self.load_ms
    }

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
                    self.cfg.moe.num_experts as i32,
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

    /// Returns cumulative MoE routing and EPLB residency statistics (zeroed for dense models).
    #[must_use]
    pub fn moe_runtime_stats(&self) -> PagedCausalMoeStats {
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

    /// Re-entrantly freezes (`true`) or unfreezes (`false`) `DC-Box` `L4` working-set refreshes.
    pub fn set_working_set_frozen(&mut self, frozen: bool) {
        step_freeze_depth(&mut self.working_set_freeze_depth, frozen);
        if let Some(dc) = self.dc_box.as_mut() {
            dc.set_working_set_frozen(frozen);
        }
    }

    /// Returns the current re-entrant `L4` working-set freeze depth (`0` = unfrozen).
    #[must_use]
    pub const fn working_set_freeze_depth(&self) -> u32 {
        self.working_set_freeze_depth
    }

    /// Returns the active opt-in `DC-Box` sparse decoding configuration (`None` = exact).
    #[must_use]
    pub fn dc_box_config(&self) -> Option<DcBoxConfig> {
        self.dc_box
            .as_ref()
            .map(super::types::DcBoxPagedState::config)
    }

    /// Prepares the compacted sparse page table (and fetches any NVMe cold pages via
    /// `PreIoReadPlan` + `DirectBlockIo`) for one `(kv_layer, slot)` decode step.
    pub fn prepare_dc_box_decode_layer(
        &mut self,
        kv_layer: usize,
        slot: usize,
        pos_start: usize,
        m: usize,
        q_heads: &[f32],
    ) -> Result<Option<Vec<Vec<u8>>>, EngineError> {
        let Some(state) = self.dc_box.as_mut() else {
            return Ok(None);
        };
        let full_pt = self.kv.page_table_slot(slot);
        let list = self.runtime.compute()?;
        state.prepare_layer_slot(list, (kv_layer, slot, pos_start, m), q_heads, full_pt)
    }

    /// Returns cumulative L2 NVMe prefix cache hits for the target model.
    #[must_use]
    pub fn kv_nvme_hits(&self) -> u64 {
        self.nvme_cache.hits()
    }

    /// Returns cumulative atomic L2 NVMe prefix cache hits for EAGLE-3 if active.
    #[must_use]
    pub fn eagle3_nvme_hits(&self) -> u64 {
        self.eagle3_nvme.as_ref().map_or(0, NvmeStateCache::hits)
    }

    pub(crate) fn flush_nvme(&mut self) {
        self.nvme_cache.flush();
    }

    pub(crate) fn max_batch_size(&self) -> usize {
        self.kv.max_slots()
    }

    /// Returns active hot experts pinned in VRAM per MoE layer (`0` for dense models).
    #[must_use]
    pub fn hot_cap(&self) -> usize {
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
        if let Some(dc) = self.dc_box.as_mut() {
            dc.reset();
        }
        self.working_set_freeze_depth = 0;
        self.last_verify_m = 0;
        self.last_verify_pos_start = 0;
        self.last_slot_argmax.fill(None);
        self.slot_multimodal.fill_with(|| None);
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
        if let Some(dc) = self.dc_box.as_mut() {
            dc.clear_slot(slot);
        }
        self.last_slot_argmax[slot] = None;
        self.slot_multimodal[slot] = None;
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

    #[inline]
    fn rope_addrs_all_slots(&self) -> [(u64, u64); MAX_VERIFY_M] {
        let base = (
            self.ws.d_rope_cos.device_addr(),
            self.ws.d_rope_sin.device_addr(),
        );
        let mut out = [base; MAX_VERIFY_M];
        for (dst, mm) in out.iter_mut().zip(&self.slot_multimodal) {
            if let Some(m) = mm.as_ref() {
                *dst = m.rope_addrs();
            }
        }
        out
    }

    pub(crate) fn set_multimodal_inputs_slot(
        &mut self,
        slot: usize,
        prompt_len: usize,
        max_gen: usize,
        inputs: Vec<MultimodalEmbedding>,
    ) -> Result<(), EngineError> {
        if slot >= self.slot_multimodal.len() {
            return Err(EngineError::Runtime(format!(
                "paged_causal multimodal slot {slot} out of bounds (max={})",
                self.slot_multimodal.len()
            )));
        }
        if inputs.is_empty() {
            self.slot_multimodal[slot] = None;
            return Ok(());
        }
        if prompt_len > self.max_ctx {
            return Err(EngineError::Runtime(format!(
                "multimodal prompt_len ({prompt_len}) exceeds max_ctx ({})",
                self.max_ctx
            )));
        }
        let rot_dim = if self.cfg.mixer.partial_rotary_dim > 0 {
            self.cfg.mixer.partial_rotary_dim as usize
        } else if self.cfg.head_dim == 256 && self.num_gdn_layers > 0 {
            64
        } else {
            self.cfg.head_dim as usize
        };
        let cap_tokens = prompt_len
            .saturating_add(max_gen.min(4096))
            .clamp(prompt_len, self.max_ctx);
        let geom = MultimodalGeometry::from_config(&self.cfg, 1);
        let ctx = self.runtime.context().clone();
        let list = self.runtime.compute()?;
        let mm = ActiveMultimodalState::build(
            &ctx,
            list,
            MropeShape {
                prompt_len,
                cap_tokens,
                half_rot: rot_dim / 2,
                rope_theta: self.cfg.rope_theta,
                hidden_size: self.cfg.hidden_size as usize,
                geom,
            },
            inputs,
        )?;
        self.slot_multimodal[slot] = Some(mm);
        Ok(())
    }

    fn ensure_mrope_pos_slot(&mut self, slot: usize, end_pos: usize) -> Result<(), EngineError> {
        if self
            .slot_multimodal
            .get(slot)
            .and_then(Option::as_ref)
            .is_some_and(|mm| end_pos > mm.cap_tokens)
        {
            let ctx = self.runtime.context().clone();
            let list = self.runtime.compute()?;
            if let Some(mm) = self.slot_multimodal[slot].as_mut() {
                mm.ensure_capacity(&ctx, list, end_pos)?;
            }
        }
        Ok(())
    }

    pub(crate) fn compute_op_bytes_per_tok(&self, pos: usize) -> [u64; NUM_OP_CLASSES] {
        let mut b = [0u64; NUM_OP_CLASSES];
        let (h, tk) = (
            u64::from(self.cfg.hidden_size),
            u64::from(self.cfg.moe.num_experts_per_tok),
        );
        let (gu_b, dn_b) = self.moe_exec.as_ref().map_or((0u64, 0u64), |m| {
            let lens = m.expert_lens();
            (lens.gu_bytes() as u64, lens.dn_bytes() as u64)
        });
        for lw in &self.layers {
            b[OpClass::NormResidual as usize] +=
                DevSlice::total_bytes(&[lw.attn_norm, lw.mlp_norm]) + 8 * h;
            match &lw.token {
                PagedTokenMixer::Gqa128 {
                    qkv,
                    q_norm,
                    k_norm,
                    o_proj,
                    ..
                } => {
                    b[OpClass::AttnGqa as usize] +=
                        DevSlice::total_bytes(&[qkv.w, qkv.s, qkv.bias, *q_norm, *k_norm])
                            + o_proj.vram_bytes();
                }
                PagedTokenMixer::Gqa256Gated {
                    qkv,
                    gate,
                    q_norm,
                    k_norm,
                    o_proj,
                    ..
                } => {
                    b[OpClass::AttnGqa as usize] +=
                        DevSlice::total_bytes(&[qkv.w, qkv.s, qkv.bias, *q_norm, *k_norm])
                            + gate.as_ref().map_or(0, LinearWeight::vram_bytes)
                            + o_proj.vram_bytes();
                }
                PagedTokenMixer::Gdn(gdn) => {
                    b[OpClass::GdnQkvZ as usize] += gdn.qkv.vram_bytes();
                    b[OpClass::GdnAbConv as usize] +=
                        DevSlice::total_bytes(&[gdn.a_w, gdn.b_w, gdn.conv_w]);
                    b[OpClass::GdnRecurrent as usize] +=
                        DevSlice::total_bytes(&[gdn.a_log, gdn.dt_bias, gdn.norm_w]);
                    b[OpClass::GdnOut as usize] += gdn.out.vram_bytes();
                }
            }
            match lw.channel {
                PagedChannelMixer::Dense { mlp, .. } => {
                    b[OpClass::DenseMlp as usize] +=
                        DevSlice::total_bytes(&[mlp.gate_up_w, mlp.gate_up_s, mlp.gate_up_gs])
                            + mlp.down.vram_bytes();
                }
                PagedChannelMixer::HybridMoe {
                    router_w,
                    router_bias,
                    ..
                } => {
                    b[OpClass::MoeRouterPack as usize] +=
                        DevSlice::total_bytes(&[router_w, router_bias]);
                    b[OpClass::MoeW3Gu as usize] += tk * gu_b;
                    b[OpClass::MoeW4Dn as usize] += tk * dn_b;
                }
            }
        }
        let kv_per_tok = (self.kv.bytes_per_page() / KV_PAGE_TOKENS) as u64;
        b[OpClass::AttnGqa as usize] += ((pos + 1) as u64) * kv_per_tok;
        if let Some(conv0) = self.d_gdn_conv_states.first() {
            b[OpClass::GdnAbConv as usize] += 2 * (conv0.len() as u64);
        }
        if let Some(rec0) = self.d_gdn_rec_states.first() {
            b[OpClass::GdnRecurrent as usize] += 2 * (rec0.len() as u64);
        }
        b[OpClass::NormResidual as usize] += DevSlice::total_bytes(&[self.final_norm]) + 4 * h;
        b[OpClass::LmHeadArgmax as usize] +=
            self.lm_head.vram_bytes() + 4 * u64::from(self.cfg.active_lm_head_vocab);
        b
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
        self.ensure_mrope_pos_slot(slot, pos_start + toks.len())?;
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
        self.ensure_mrope_pos_slot(0, pos_start + tokens.len())?;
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
        if let Some(dc) = self.dc_box.as_mut() {
            dc.truncate_and_clear(self.last_verify_pos_start + n_valid);
        }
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
        for (&slot, &pos) in slots.iter().zip(positions) {
            self.ensure_mrope_pos_slot(slot, pos + 1)?;
        }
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
        let n_gdn_slots = self.d_gdn_conv_states.len().min(MAX_GDN_BATCH_SIZE);
        let mut gdn_conv_addrs = [0u64; MAX_GDN_BATCH_SIZE];
        let mut gdn_rec_addrs = [0u64; MAX_GDN_BATCH_SIZE];
        for i in 0..n_gdn_slots {
            gdn_conv_addrs[i] = self.d_gdn_conv_states[i].device_addr();
            gdn_rec_addrs[i] = self.d_gdn_rec_states[i].device_addr();
        }
        let rope_addrs_per_slot = self.rope_addrs_all_slots();
        let mut ctx = PagedDispatchCtx {
            catalog: &self.catalog,
            cfg: &self.cfg,
            weight_arena: &mut self.weight_arena,
            ws_arena: &mut self.ws_arena,
            ws: &self.ws.s,
            nvfp4_seq: self.ws.nvfp4_seq.as_ref(),
            rope_addrs_per_slot,
            kv: self
                .dc_box
                .as_ref()
                .map_or(self.kv.view(), |dc| dc.apply_view(self.kv.view(), m)),
            gdn_conv_addrs: &gdn_conv_addrs[..n_gdn_slots],
            gdn_rec_addrs: &gdn_rec_addrs[..n_gdn_slots],
            spec_rollback: self.spec_rollback.as_mut(),
            moe_sc: self.ws.moe,
            moe_top_p: self.moe_top_p,
            moe_min_k: self.moe_min_k,
        };
        let mut backend = LivePagedBackend {
            runtime: &mut self.runtime,
            aux: &mut self.aux,
            moe_exec: self.moe_exec.as_mut(),
            total_layer_tokens: &mut self.total_layer_tokens,
        };
        dispatch_paged_layers(&self.layers, &mut ctx, &mut backend, m, mode, pass)
    }
}

struct LivePagedBackend<'a> {
    runtime: &'a mut L0Runtime,
    aux: &'a mut AuxCaptureBuf,
    moe_exec: Option<&'a mut MoeExecutor>,
    total_layer_tokens: &'a mut u64,
}

impl PagedLayerBackend for LivePagedBackend<'_> {
    type Sink = ImmediateList;

    fn compute_sink(&mut self) -> Result<&mut ImmediateList, EngineError> {
        self.runtime.compute().map_err(EngineError::from)
    }

    fn capture_aux(
        &mut self,
        catalog: &KernelCatalog,
        layer: usize,
        residual_addr: u64,
        m: i32,
    ) -> Result<(), EngineError> {
        let list = self.runtime.compute()?;
        self.aux
            .capture_layer(catalog, list, layer, residual_addr, m)
    }

    fn exec_moe_layer(
        &mut self,
        ctx: &mut PagedDispatchCtx<'_>,
        step: &RoutedStep<'_>,
    ) -> Result<(), EngineError> {
        *self.total_layer_tokens += step.m as u64;
        let moe_exec = self
            .moe_exec
            .as_deref_mut()
            .ok_or_else(|| EngineError::Runtime("missing MoeExecutor".into()))?;
        let mut gpu = MoeGpuCtx {
            weight_arena: ctx.weight_arena,
            ws_arena: ctx.ws_arena,
            runtime: self.runtime,
            catalog: ctx.catalog,
        };
        moe_exec.exec_routed(step, &mut gpu)
    }
}

/// Unified [`ComputeSink`]-generic layer loop shared by live [`PagedCausalTarget::run_layers`]
/// and offline [`xedeek_l0::RecordingComputeSink`] tests.
pub(crate) fn dispatch_paged_layers<B: PagedLayerBackend>(
    layers: &[PagedLayerWeights],
    ctx: &mut PagedDispatchCtx<'_>,
    backend: &mut B,
    m: usize,
    mode: PagedExecMode<'_>,
    pass: MoePass,
) -> Result<(), EngineError> {
    let (m_i32, hidden) = (m as i32, ctx.cfg.hidden_size as i32);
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
        d_residual: ctx.ws.d_residual,
        d_norm: ctx.ws.d_norm,
        d_qkv: ctx.ws.d_qkv,
        d_qkv_planar: ctx.ws.d_qkv_planar,
        d_q_rot: ctx.ws.d_q_rot,
        d_attn_out: ctx.ws.d_attn_out,
        rope_addrs_per_slot: ctx.rope_addrs_per_slot,
    };
    for (l, lw) in layers.iter().enumerate() {
        if capture_aux {
            backend.capture_aux(ctx.catalog, l, ctx.ws.d_residual.addr(), m_i32)?;
        }
        {
            let sink = backend.compute_sink()?;
            dispatch_token_mixer(ctx, sink, lw, &gqa_ws, m, mode, attn_slots)?;
        }
        dispatch_channel_mixer(ctx, backend, lw, m, (m_i32, hidden), pass)?;
    }
    if capture_aux {
        backend.capture_aux(ctx.catalog, layers.len(), ctx.ws.d_residual.addr(), m_i32)?;
    }
    Ok(())
}

fn rmsnorm_residual<S: ComputeSink + ?Sized>(
    ctx: &mut PagedDispatchCtx<'_>,
    sink: &mut S,
    norm_w: DevSlice,
    m: i32,
) -> Result<(), EngineError> {
    sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
    rmsnorm_f16_typed(
        ctx.catalog,
        sink,
        ctx.ws_arena,
        ctx.weight_arena,
        ctx.ws.d_residual,
        norm_w,
        ctx.ws.d_norm,
        m,
        ctx.cfg.hidden_size as i32,
        ctx.cfg.rms_norm_eps,
    )
}

fn dispatch_token_mixer<S: ComputeSink + ?Sized>(
    ctx: &mut PagedDispatchCtx<'_>,
    sink: &mut S,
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
        } => dispatch_paged_gqa_128_block(
            ctx.catalog,
            ctx.weight_arena,
            ctx.ws_arena,
            sink,
            ctx.kv,
            *kv_layer_idx,
            ctx.cfg,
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
        ),
        PagedTokenMixer::Gqa256Gated { .. } => {
            rmsnorm_residual(ctx, sink, lw.attn_norm, m as i32)?;
            dispatch_gqa256_mixer(ctx, sink, &lw.token, m, mode)
        }
        PagedTokenMixer::Gdn(gdn) => {
            rmsnorm_residual(ctx, sink, lw.attn_norm, m as i32)?;
            dispatch_gdn_mixer(ctx, sink, gdn, m, mode)
        }
    }
}

fn dispatch_channel_mixer<B: PagedLayerBackend>(
    ctx: &mut PagedDispatchCtx<'_>,
    backend: &mut B,
    lw: &PagedLayerWeights,
    m: usize,
    (m_i32, hidden): (i32, i32),
    pass: MoePass,
) -> Result<(), EngineError> {
    match lw.channel {
        PagedChannelMixer::Dense { mlp, inter } => {
            let sink = backend.compute_sink()?;
            rmsnorm_residual(ctx, sink, lw.mlp_norm, m_i32)?;
            sink.set_profile_tag(OP_TAG_DENSE_MLP);
            mlp.dispatch_from_norm(
                ctx.catalog,
                ctx.weight_arena,
                ctx.ws_arena,
                sink,
                ctx.ws.d_norm,
                ctx.ws.d_mlp_mid,
                (ctx.ws.d_mlp_up.addr() != 0).then_some(ctx.ws.d_mlp_up),
                ctx.ws.d_residual,
                ctx.ws.d_residual,
                ctx.nvfp4_seq,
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
            {
                let sink = backend.compute_sink()?;
                rmsnorm_residual(ctx, sink, lw.mlp_norm, m_i32)?;
                let sc = ctx.moe_sc;
                let router = Router512Dispatch {
                    x: ctx.ws.d_norm.addr(),
                    router_w: router_w.addr(),
                    router_bias: router_bias.opt_addr(),
                    router_logits: ctx.ws.d_router_logits.addr(),
                    out_ids: sc.d_router_ids.addr(),
                    out_wts: sc.d_router_wts.addr(),
                    out_keff: Some(sc.d_router_keff.addr()),
                    m,
                    top_p: ctx.moe_top_p,
                    min_k: ctx.moe_min_k,
                    ..Router512Dispatch::from_config(ctx.cfg)
                };
                router.dispatch(ctx.catalog, sink)?;
            }
            let sc = ctx.moe_sc;
            let step = RoutedStep {
                moe_idx: moe_layer_idx,
                m,
                hot: &hot_experts,
                sc: &sc,
                d_norm: ctx.ws.d_norm,
                d_res: ctx.ws.d_residual,
                pass,
            };
            backend.exec_moe_layer(ctx, &step)
        }
    }
}

impl PagedCausalTarget {
    fn restore_eagle_nvme(
        &mut self,
        eagle: &mut Eagle3Drafter,
        prompt_ids: &[i32],
    ) -> Result<(usize, usize, f64), EngineError> {
        let (t_bpp, e_bpp, b_aux_len) = (
            self.kv.bytes_per_page(),
            eagle.kv_bytes_per_page(),
            eagle.aux_row_bytes(),
        );
        let loaded = self.eagle3_nvme.as_ref().and_then(|cache| {
            self.nvme_stage.as_ref()?;
            cache.find_and_load_segments(
                prompt_ids,
                prompt_ids.len().saturating_sub(1),
                true,
                |n| {
                    (n > 0 && n.is_multiple_of(KV_PAGE_TOKENS)).then(|| {
                        let b = n / KV_PAGE_TOKENS;
                        vec![b * t_bpp, b * e_bpp, b_aux_len]
                    })
                },
            )
        });
        if let (Some(loaded), Some(stage)) = (loaded, self.nvme_stage.as_mut()) {
            if let Some(segs) = loaded.segments() {
                let cached_tokens = loaded.token_count();
                let list = self.runtime.compute()?;
                self.kv
                    .restore_slot_pages_h2d(0, list, stage, cached_tokens, segs[0])?;
                let mut exec = Eagle3Exec {
                    embed_mmap: &self.embed_tokens_f16,
                    catalog: &self.catalog,
                    list,
                };
                if eagle.restore_nvme_with_boundary(
                    &mut exec,
                    stage,
                    (cached_tokens, prompt_ids[cached_tokens]),
                    (segs[1], segs[2]),
                )? {
                    return Ok((
                        cached_tokens,
                        cached_tokens / KV_PAGE_TOKENS,
                        loaded.elapsed_ms(),
                    ));
                }
            }
        }
        self.kv.reset();
        eagle.reset_kv();
        Ok((0, 0, 0.0))
    }

    fn save_eagle_nvme(
        &mut self,
        eagle: &Eagle3Drafter,
        prompt_ids: &[i32],
        cached_blocks: usize,
        full_blocks: usize,
        final_b_aux: &[u8],
    ) -> Result<(), EngineError> {
        if full_blocks <= cached_blocks || final_b_aux.len() != eagle.aux_row_bytes() {
            return Ok(());
        }
        let prefix = &prompt_ids[..full_blocks * KV_PAGE_TOKENS];
        let (Some(cache), Some(stage)) = (self.eagle3_nvme.as_ref(), self.nvme_stage.as_mut())
        else {
            return Ok(());
        };
        if !cache.can_store_exact(prefix, false) {
            return Ok(());
        }
        let list = self.runtime.compute()?;
        let eagle_kv = eagle.capture_kv_pages_d2h(list, stage, prefix.len())?;
        save_device_segments(
            cache,
            &mut self.runtime,
            stage,
            prefix,
            None,
            &[
                SegmentSrc::PagedKv {
                    kv: &self.kv,
                    slot: 0,
                    n_tokens: prefix.len(),
                },
                SegmentSrc::HostBytes(&eagle_kv),
                SegmentSrc::HostBytes(final_b_aux),
            ],
        )
    }
}

impl Eagle3Target for PagedCausalTarget {
    fn eagle3_max_ctx(&self) -> usize {
        self.max_ctx
    }

    fn eagle3_exec(&mut self) -> Result<Eagle3Exec<'_>, EngineError> {
        Ok(Eagle3Exec {
            embed_mmap: &self.embed_tokens_f16,
            catalog: &self.catalog,
            list: self.runtime.compute()?,
        })
    }

    fn eagle3_truncate_kv(&mut self, pos: usize) {
        self.kv.truncate_to_tokens(pos);
    }

    fn eagle3_prefill(
        &mut self,
        eagle: &mut Eagle3Drafter,
        prompt_ids: &[i32],
        aux_layers: &[u32],
        greedy: bool,
    ) -> Result<Eagle3PrefillResult, EngineError> {
        let aux_row_bytes = eagle.aux_row_bytes();
        let tp0 = Instant::now();
        let (cached_tokens, cached_blocks, restore_ms) =
            self.restore_eagle_nvme(eagle, prompt_ids)?;
        let ctx = self.runtime.context().clone();
        let prefill_cap = self.prefill_chunk_m.min(EAGLE_CHUNK_M);
        self.aux.ensure_allocated(
            &ctx,
            prefill_cap,
            aux_layers,
            self.cfg.hidden_size as usize,
            self.cfg.num_hidden_layers as usize + 1,
        )?;
        let full_blocks = prompt_ids.len().saturating_sub(1) / KV_PAGE_TOKENS;
        let final_b_end = full_blocks
            .checked_sub(1)
            .filter(|_| full_blocks > cached_blocks)
            .map(|b| b * KV_PAGE_TOKENS + (KV_PAGE_TOKENS - 1));
        let mut final_b_aux = Vec::new();
        let (mut off, mut cur_tok, mut logits_opt) = (cached_tokens, 0i32, None);
        while off < prompt_ids.len() {
            let m = (prompt_ids.len() - off).min(prefill_cap);
            let is_last = off + m == prompt_ids.len();
            let (tok, lopt) = self.forward_chunk(
                &prompt_ids[off..off + m],
                off,
                is_last,
                is_last && !greedy,
                true,
            )?;
            let aux_addr = self.aux.addr();
            if let Some(b_end) = final_b_end.filter(|&e| e >= off && e < off + m) {
                let list = self.runtime.compute()?;
                let src_row = aux_addr + ((b_end - off) * aux_row_bytes) as u64;
                final_b_aux = eagle.capture_boundary_aux(&self.catalog, list, src_row)?;
            }
            let mut exec = Eagle3Exec {
                embed_mmap: &self.embed_tokens_f16,
                catalog: &self.catalog,
                list: self.runtime.compute()?,
            };
            let aux_ref = self.aux.as_f16_ref()?;
            let kv_m = m - usize::from(is_last);
            if kv_m > 0 {
                eagle.prefill_kv_chunk(
                    &mut exec,
                    &prompt_ids[off + 1..off + 1 + kv_m],
                    aux_ref,
                    off,
                )?;
            }
            if is_last {
                let last_aux = aux_addr + ((m - 1) * aux_row_bytes) as u64;
                eagle.push_aux_to_queue(exec.catalog, exec.list, last_aux, 1, 0)?;
                (cur_tok, logits_opt) = (tok, lopt);
            }
            off += m;
        }
        self.save_eagle_nvme(eagle, prompt_ids, cached_blocks, full_blocks, &final_b_aux)?;
        Ok(Eagle3PrefillResult {
            cur_tok,
            logits_opt,
            cached_tokens,
            restore_ms,
            prefill_ms: tp0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    fn eagle3_verify_batch_topk64(
        &mut self,
        batch: &[i32],
        pos: usize,
        aux_layers: &[u32],
        vvals: &mut [f32],
        vids: &mut [i32],
    ) -> Result<u64, EngineError> {
        self.verify_batch_topk64(batch, pos, aux_layers, true, vvals, vids)
    }

    fn eagle3_decode_one(
        &mut self,
        cur_tok: i32,
        pos: usize,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.forward_chunk(&[cur_tok], pos, true, want_logits, false)
    }

    fn eagle3_set_working_set_frozen(&mut self, frozen: bool) {
        self.set_working_set_frozen(frozen);
    }
}

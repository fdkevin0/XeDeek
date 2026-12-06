//! Forward execution (`M=1` decode, `M>8` WY-GDN + XMX-256 prefill, `M<=8` verify)
//! and single-launch 48-layer GDN snapshot/replay rollback for `Qwen3.8-27B`.

use std::time::Instant;

use xedeek_l0::{AttnGateType, ImmediateList, KernelCatalog};
use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::causal_target::{DFlashTargetRef, PrefixRestore, MAX_VERIFY_M};
use crate::dflash2::kernels::gdn_restore_and_replay_36l;
use crate::flash_next::kernels::w4a16_linear_split_ext;
use crate::kernels::{
    fused_w4a16_gate_up_silu, gdn_ab_proj_f16, gdn_chunked_prefill, gqa_prefill_256,
};
use crate::kv::{KV_PAGE_TOKENS, MIN_EXACT_PREFIX_LEN};
use crate::lm_head::WeightQuant;
use crate::lm_head::{
    dispatch_dense_gate_up_swiglu_nvfp4, dispatch_linear_f16, dispatch_linear_residual,
    dispatch_qkv_nvfp4, dispatch_qkv_nvfp4_arena,
};
use crate::qwen38_dense::l2_cache::{
    copy_dev_to_host_chunked, copy_host_to_dev_chunked, Qwen38L2Snapshot,
};
use crate::qwen38_dense::loader::{GdnSpecRollback, Q38LayerWeights, Qwen38DenseLoaded};
use crate::qwen3_dense::stage_embed_rows;
use crate::EngineError;

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors fused GDN in_proj_qkv + in_proj_z kernel operands"
)]
fn dispatch_gdn_qkv_z(
    catalog: &KernelCatalog,
    list: &mut ImmediateList,
    lw: &Q38LayerWeights,
    x: u64,
    y_qkv: u64,
    gdn_qkv: i32,
    y_z: u64,
    gdn_v: i32,
    m: i32,
    hidden: i32,
) -> Result<(), EngineError> {
    if lw.gdn_qkv_quant == WeightQuant::W4A16G128 && lw.gdn_z_quant == WeightQuant::W4A16G128 {
        w4a16_linear_split_ext(
            catalog,
            list,
            x,
            lw.gdn_qkv_w.addr,
            lw.gdn_qkv_s.addr,
            y_qkv,
            gdn_qkv,
            y_z,
            gdn_v,
            0,
            0,
            m,
            hidden,
        )?;
        return Ok(());
    }
    dispatch_linear_f16(
        catalog,
        list,
        lw.gdn_qkv_quant,
        x,
        lw.gdn_qkv_w.addr,
        lw.gdn_qkv_s.addr,
        lw.gdn_qkv_gs,
        y_qkv,
        m,
        gdn_qkv,
        hidden,
    )?;
    dispatch_linear_f16(
        catalog,
        list,
        lw.gdn_z_quant,
        x,
        lw.gdn_z_w.addr,
        lw.gdn_z_s.addr,
        lw.gdn_z_gs,
        y_z,
        m,
        gdn_v,
        hidden,
    )?;
    Ok(())
}

impl Qwen38DenseLoaded {
    pub(crate) fn runtime_info(&self) -> ModelRuntimeInfo {
        let spec_vram = self
            .spec_rollback
            .as_ref()
            .map_or(0, GdnSpecRollback::vram_bytes);
        let has_nvfp4 = self.layers.iter().any(|lw| {
            lw.gate_up_quant == WeightQuant::Nvfp4G16
                || lw.down_quant == WeightQuant::Nvfp4G16
                || lw.gdn_qkv_quant == WeightQuant::Nvfp4G16
                || lw.gdn_out_quant == WeightQuant::Nvfp4G16
                || lw.qkv_quant == WeightQuant::Nvfp4G16
                || lw.o_quant == WeightQuant::Nvfp4G16
        });
        ModelRuntimeInfo {
            model_name: self.model_name.clone(),
            max_ctx: self.max_ctx as i32,
            hot_cap: 0,
            num_experts: 0,
            moe_quant: if has_nvfp4 {
                "dense_nvfp4".into()
            } else {
                "dense_w4a16".into()
            },
            vram_used_bytes: self.vram_used_bytes + self.aux.vram_bytes() + spec_vram,
            vram_cap_bytes: 0,
            dflash2_enabled: false,
        }
    }

    pub(crate) fn max_batch_size(&self) -> usize {
        self.kv.max_slots()
    }

    pub(crate) fn can_fit_slot(&self, slot: usize, total_tokens: usize) -> bool {
        slot < self.kv.max_slots() && self.kv.can_fit_tokens_slot(slot, total_tokens)
    }

    pub(crate) fn reset_state(&mut self) -> Result<(), EngineError> {
        self.kv.reset();
        self.last_slot_argmax.fill(None);
        let list = self.runtime.compute()?;
        for conv in &mut self.d_gdn_conv_states {
            let len = conv.len();
            list.fill_zero_at(conv, 0, len, None, &[])?;
        }
        for rec in &mut self.d_gdn_rec_states {
            let len = rec.len();
            list.fill_zero_at(rec, 0, len, None, &[])?;
        }
        list.synchronize().map_err(EngineError::from)
    }

    pub(crate) fn reset_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        if slot >= self.d_gdn_conv_states.len() {
            return Err(EngineError::Runtime(format!(
                "qwen38_dense reset_slot {slot} out of bounds (max={})",
                self.d_gdn_conv_states.len()
            )));
        }
        self.kv.reset_slot(slot);
        self.last_slot_argmax[slot] = None;
        let list = self.runtime.compute()?;
        let conv_len = self.d_gdn_conv_states[slot].len();
        let rec_len = self.d_gdn_rec_states[slot].len();
        list.fill_zero_at(&mut self.d_gdn_conv_states[slot], 0, conv_len, None, &[])?;
        list.fill_zero_at(&mut self.d_gdn_rec_states[slot], 0, rec_len, None, &[])?;
        list.synchronize().map_err(EngineError::from)
    }

    pub(crate) fn try_restore_prefix_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        if !self.l2_cache.enabled() || slot >= self.d_gdn_conv_states.len() {
            return Ok(PrefixRestore::default());
        }
        let t0 = Instant::now();
        let Some(snap) = self
            .l2_cache
            .match_longest(prompt_ids, max_restore_tokens, need_logits)
        else {
            return Ok(PrefixRestore::default());
        };
        if !self.kv.can_fit_tokens_slot(slot, snap.tokens.len()) {
            return Ok(PrefixRestore::default());
        }
        let Some(stage) = self.l2_stage.as_mut() else {
            return Ok(PrefixRestore::default());
        };
        let list = self.runtime.compute()?;
        self.kv
            .restore_slot_pages_h2d(slot, list, stage, snap.tokens.len(), &snap.kv_pages)?;
        copy_host_to_dev_chunked(
            list,
            &mut self.d_gdn_conv_states[slot],
            stage,
            &snap.gdn_conv,
        )?;
        copy_host_to_dev_chunked(list, &mut self.d_gdn_rec_states[slot], stage, &snap.gdn_rec)?;
        self.last_slot_argmax[slot] = snap.exact_next_token.map(|tok| (snap.tokens.len(), tok));
        let exact_next_token = (snap.tokens.len() == prompt_ids.len())
            .then_some(snap.exact_next_token)
            .flatten();
        Ok(PrefixRestore {
            cache_tier: 2,
            cached_tokens: snap.tokens.len(),
            restore_ms: t0.elapsed().as_secs_f64() * 1000.0,
            exact_next_token,
        })
    }

    pub(crate) fn save_prefix_checkpoint_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
    ) -> Result<(), EngineError> {
        if !self.l2_cache.enabled()
            || slot >= self.d_gdn_conv_states.len()
            || tokens.len() < MIN_EXACT_PREFIX_LEN
            || tokens.len() > self.max_ctx
        {
            return Ok(());
        }
        let exact_next_token = self.last_slot_argmax[slot]
            .filter(|&(len, _)| len == tokens.len())
            .map(|(_, tok)| tok);
        if self.l2_cache.touch_if_exact(tokens, exact_next_token) {
            return Ok(());
        }
        let est_bytes = tokens.len().div_ceil(KV_PAGE_TOKENS) * self.kv.bytes_per_page()
            + self.d_gdn_conv_states[slot].len()
            + self.d_gdn_rec_states[slot].len()
            + tokens.len() * 4;
        if est_bytes > self.l2_cache.max_bytes()
            || self
                .l2_cache
                .should_skip_for_nearby_prefix(tokens, est_bytes)
        {
            return Ok(());
        }
        let Some(stage) = self.l2_stage.as_mut() else {
            return Ok(());
        };
        let list = self.runtime.compute()?;
        let kv_pages = self
            .kv
            .capture_slot_pages_d2h(slot, list, stage, tokens.len())?;
        let gdn_conv = copy_dev_to_host_chunked(list, &self.d_gdn_conv_states[slot], stage)?;
        let gdn_rec = copy_dev_to_host_chunked(list, &self.d_gdn_rec_states[slot], stage)?;
        let _ = self.l2_cache.insert(Qwen38L2Snapshot {
            tokens: tokens.to_vec(),
            kv_pages,
            gdn_conv,
            gdn_rec,
            exact_next_token,
            lru_tick: 0,
        });
        Ok(())
    }

    pub(crate) fn clear_prefix_cache(&mut self) {
        self.l2_cache.clear();
    }

    pub(crate) fn prefill(
        &mut self,
        prompt_ids: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let mut off = 0usize;
        let mut out = (0i32, None);
        while off < prompt_ids.len() {
            let take = (prompt_ids.len() - off).min(self.prefill_chunk_m);
            let is_last = off + take == prompt_ids.len();
            out = self.forward_chunk(
                &prompt_ids[off..off + take],
                pos_start + off,
                is_last && compute_last,
                is_last && want_logits,
            )?;
            off += take;
        }
        Ok(out)
    }

    pub(crate) fn forward_chunk(
        &mut self,
        toks: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.forward_chunk_slot(0, toks, pos_start, compute_last, want_logits)
    }

    pub(crate) fn forward_chunk_slot(
        &mut self,
        slot: usize,
        toks: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let m = toks.len();
        if m == 0
            || m > self.prefill_chunk_m
            || slot >= self.kv.max_slots()
            || pos_start + m > self.max_ctx
        {
            return Err(EngineError::Runtime(format!(
                "qwen38_dense forward_chunk_slot invalid slot={slot}, m={m}, pos={pos_start}"
            )));
        }
        let hidden = self.cfg.hidden_size as usize;
        let emb_bytes = stage_embed_rows(
            &self.embed_tokens_f16,
            self.cfg.vocab_size,
            hidden,
            toks,
            &mut self.ws.h_embed_stage,
        )?;
        let list = self.runtime.compute()?;
        self.kv.ensure_tokens_slot(slot, list, pos_start + m)?;
        self.ws.d_residual.copy_h2d(
            &mut self.ws_arena,
            list,
            &self.ws.h_embed_stage,
            0,
            emb_bytes,
            None,
            &[],
        )?;
        self.run_layers_slot(slot, m, pos_start, false, false)?;
        if !compute_last {
            self.last_slot_argmax[slot] = None;
            self.runtime.compute()?.synchronize()?;
            return Ok((0, None));
        }
        let list = self.runtime.compute()?;
        let last_off = (m - 1) * hidden * 2;
        xedeek_l0::MiscKernels::new(&self.catalog).rmsnorm(
            list,
            self.ws.d_residual.offset_bytes(last_off).addr,
            self.final_norm.addr,
            self.ws.d_norm.addr,
            1,
            hidden as i32,
            self.cfg.rms_norm_eps,
            None,
            &[],
        )?;
        let (tok, logits) = self.lm_head.forward_last_token(
            &self.catalog,
            list,
            self.ws.d_norm.addr,
            want_logits,
        )?;
        self.last_slot_argmax[slot] = Some((pos_start + m, tok));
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
        let m = tokens.len();
        if m == 0 || m > MAX_VERIFY_M || pos_start + m > self.max_ctx {
            return Err(EngineError::Runtime(format!(
                "qwen38_dense verify_batch invalid m={m}, pos={pos_start}"
            )));
        }
        let ctx = self.runtime.context().clone();
        if self.spec_rollback.is_none() && self.num_gdn_layers > 0 {
            let list = self.runtime.compute()?;
            self.spec_rollback = Some(GdnSpecRollback::allocate(
                &ctx,
                list,
                &self.cfg,
                &self.layers,
                self.num_gdn_layers,
            )?);
        }
        let hidden = self.cfg.hidden_size as usize;
        if capture_aux && !aux_layer_ids.is_empty() {
            self.aux.ensure_allocated(
                &ctx,
                MAX_VERIFY_M,
                aux_layer_ids,
                hidden,
                self.layers.len() + 1,
            )?;
        }
        let emb_bytes = stage_embed_rows(
            &self.embed_tokens_f16,
            self.cfg.vocab_size,
            hidden,
            tokens,
            &mut self.ws.h_embed_stage,
        )?;
        let list = self.runtime.compute()?;
        self.kv.ensure_tokens(list, pos_start + m)?;
        if let Some(rb) = self.spec_rollback.as_ref() {
            let gdn_qkv = self.cfg.gdn_qkv_dim() as i32;
            let gdn_vh = self.cfg.gdn_num_v_heads as i32;
            let gdn_hd = self.cfg.gdn_head_dim as i32;
            let nl = self.num_gdn_layers as i32;
            xedeek_l0::GdnKernels::new(&self.catalog).gdn_state_copy(
                list,
                Some(self.d_gdn_conv_states[0].device_addr()),
                Some(self.d_gdn_rec_states[0].device_addr()),
                Some(rb.d_conv_snap.device_addr()),
                Some(rb.d_rec_snap.device_addr()),
                nl * gdn_qkv,
                nl * gdn_vh,
                gdn_hd,
                None,
                &[],
            )?;
        }
        self.ws.d_residual.copy_h2d(
            &mut self.ws_arena,
            list,
            &self.ws.h_embed_stage,
            0,
            emb_bytes,
            None,
            &[],
        )?;
        self.run_layers_slot(
            0,
            m,
            pos_start,
            capture_aux && !aux_layer_ids.is_empty(),
            self.num_gdn_layers > 0,
        )?;
        let list = self.runtime.compute()?;
        xedeek_l0::MiscKernels::new(&self.catalog).rmsnorm(
            list,
            self.ws.d_residual.addr,
            self.final_norm.addr,
            self.ws.d_norm.addr,
            m as i32,
            hidden as i32,
            self.cfg.rms_norm_eps,
            None,
            &[],
        )?;
        self.lm_head.forward_verify_topk64(
            &self.catalog,
            list,
            self.ws.d_norm.addr,
            m,
            out_vals,
            out_ids,
        )?;
        self.last_verify_pos_start = pos_start;
        self.last_verify_m = m;
        self.last_slot_argmax[0] = out_ids
            .get((m - 1) * crate::lm_head::LM_VERIFY_TOPK)
            .copied()
            .map(|tok| (pos_start + m, tok));
        Ok(self.aux.addr())
    }

    pub(crate) fn commit_verify(&mut self, n_valid: usize) -> Result<(), EngineError> {
        if n_valid > self.last_verify_m {
            return Err(EngineError::Runtime(format!(
                "commit_verify n_valid={n_valid} > last_verify_m={}",
                self.last_verify_m
            )));
        }
        self.kv
            .truncate_to_tokens(self.last_verify_pos_start + n_valid);
        if n_valid < self.last_verify_m && self.num_gdn_layers > 0 {
            let rb = self
                .spec_rollback
                .as_ref()
                .ok_or_else(|| EngineError::Runtime("missing GdnSpecRollback".into()))?;
            let list = self.runtime.compute()?;
            gdn_restore_and_replay_36l(
                &self.catalog,
                list,
                rb.d_conv_snap.device_addr(),
                rb.d_rec_snap.device_addr(),
                self.d_gdn_conv_states[0].device_addr(),
                self.d_gdn_rec_states[0].device_addr(),
                rb.d_replay_qkv.device_addr(),
                rb.d_replay_a.device_addr(),
                rb.d_replay_b.device_addr(),
                rb.d_layer_ptrs.device_addr(),
                self.num_gdn_layers as i32,
                n_valid as i32,
                MAX_VERIFY_M as i32,
                self.last_verify_pos_start as i32,
                self.cfg.gdn_num_k_heads as i32,
                self.cfg.gdn_num_v_heads as i32,
                self.cfg.rms_norm_eps,
            )?;
        }
        self.last_verify_m = n_valid;
        Ok(())
    }

    pub(crate) fn dflash_target_ref(&mut self) -> DFlashTargetRef<'_> {
        DFlashTargetRef {
            runtime: &mut self.runtime,
            catalog: &self.catalog,
            embed_mmap: &self.embed_tokens_f16,
            lm_head_w: self.lm_head.weight_addr(),
            lm_head_s: self.lm_head.scale_addr(),
            lm_head_dtype: self.lm_head.dtype(),
            lm_head_global_scale: self.lm_head.global_scale(),
            vocab_size: self.cfg.vocab_size,
            active_vocab: self.cfg.active_lm_head_vocab,
            logits_f32_scratch: Some(self.lm_head.logits_f32_addr()),
        }
    }

    /// Executes one batched `M = B` decode step across `B` independent active sequence slots,
    /// amortizing all dense linear projections (`QKV`, `Z`, `a/b`, `O`, `MLP`, `LM head`) across
    /// all `B` tokens while updating each slot's isolated GDN recurrent/conv state and KV pages.
    pub(crate) fn forward_batch_decode(
        &mut self,
        slots: &[usize],
        tokens: &[i32],
        positions: &[usize],
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        let b = slots.len();
        let max_slots = self.kv.max_slots();
        if b == 0 || b > max_slots || tokens.len() != b || positions.len() != b {
            return Err(EngineError::Runtime(format!(
                "qwen38_dense forward_batch_decode invalid batch b={b} (max_slots={max_slots}, tokens={}, positions={})",
                tokens.len(),
                positions.len(),
            )));
        }
        for i in 0..b {
            if slots[i] >= max_slots || positions[i] >= self.max_ctx {
                return Err(EngineError::Runtime(format!(
                    "qwen38_dense forward_batch_decode out of bounds slot={} pos={}",
                    slots[i], positions[i]
                )));
            }
        }
        let hidden = self.cfg.hidden_size as usize;
        let emb_bytes = stage_embed_rows(
            &self.embed_tokens_f16,
            self.cfg.vocab_size,
            hidden,
            tokens,
            &mut self.ws.h_embed_stage,
        )?;
        let list = self.runtime.compute()?;
        for i in 0..b {
            self.kv
                .ensure_tokens_slot(slots[i], list, positions[i] + 1)?;
        }
        self.ws.d_residual.copy_h2d(
            &mut self.ws_arena,
            list,
            &self.ws.h_embed_stage,
            0,
            emb_bytes,
            None,
            &[],
        )?;

        let (b_i32, hidden_i32, inter_i32) = (
            b as i32,
            self.cfg.hidden_size as i32,
            self.cfg.intermediate_size as i32,
        );
        let (n_heads, n_kv) = (
            self.cfg.num_attention_heads as i32,
            self.cfg.num_key_value_heads as i32,
        );
        let (q_dim_u, kv_dim_u, qkv_dim_u) = (
            self.cfg.q_dim() as usize,
            self.cfg.kv_dim() as usize,
            self.cfg.qkv_dim() as usize,
        );
        let (q_dim, kv_dim, qkv_dim, eps) = (
            q_dim_u as i32,
            kv_dim_u as i32,
            qkv_dim_u as i32,
            self.cfg.rms_norm_eps,
        );
        let (gdn_kh, gdn_vh_u) = (
            self.cfg.gdn_num_k_heads as i32,
            self.cfg.gdn_num_v_heads as usize,
        );
        let (gdn_qkv_u, gdn_v_u, gdn_hd) = (
            self.cfg.gdn_qkv_dim() as usize,
            self.cfg.gdn_v_dim() as usize,
            self.cfg.gdn_head_dim as i32,
        );
        let (gdn_vh, gdn_qkv, gdn_v) = (gdn_vh_u as i32, gdn_qkv_u as i32, gdn_v_u as i32);
        let q_scale = 1.0f32 / (gdn_hd as f32).sqrt();
        let conv_stride = 4u64 * (gdn_qkv_u as u64) * 2;
        let rec_stride = (gdn_vh_u as u64) * (gdn_hd as u64) * (gdn_hd as u64) * 4;
        let (cos_addr, sin_addr) = (
            self.ws.d_rope_cos.device_addr(),
            self.ws.d_rope_sin.device_addr(),
        );

        for lw in &self.layers {
            xedeek_l0::MiscKernels::new(&self.catalog).rmsnorm(
                list,
                self.ws.d_residual.addr,
                lw.attn_norm.addr,
                self.ws.d_norm.addr,
                b_i32,
                hidden_i32,
                eps,
                None,
                &[],
            )?;
            if lw.is_gdn {
                let gl = lw.gdn_layer_idx as u64;
                dispatch_gdn_qkv_z(
                    &self.catalog,
                    list,
                    lw,
                    self.ws.d_norm.addr,
                    self.ws.d_gdn_qkv.addr,
                    gdn_qkv,
                    self.ws.d_gdn_z.addr,
                    gdn_v,
                    b_i32,
                    hidden_i32,
                )?;
                gdn_ab_proj_f16(
                    &self.catalog,
                    list,
                    self.ws.d_norm.addr,
                    lw.gdn_a_w.addr,
                    lw.gdn_b_w.addr,
                    self.ws.d_gdn_a.addr,
                    self.ws.d_gdn_b.addr,
                    gdn_vh,
                    hidden_i32,
                    b_i32,
                )?;
                for i in 0..b {
                    let slot = slots[i];
                    let pos_i32 = positions[i] as i32;
                    let conv_st = self.d_gdn_conv_states[slot].device_addr() + gl * conv_stride;
                    let rec_st = self.d_gdn_rec_states[slot].device_addr() + gl * rec_stride;
                    let qkv_row = self.ws.d_gdn_qkv.offset_bytes(i * gdn_qkv_u * 2).addr;
                    let qkv_conv_row = self.ws.d_gdn_qkv_conv.offset_bytes(i * gdn_qkv_u * 2).addr;
                    let z_row = self.ws.d_gdn_z.offset_bytes(i * gdn_v_u * 2).addr;
                    let a_row = self.ws.d_gdn_a.offset_bytes(i * gdn_vh_u * 2).addr;
                    let b_row = self.ws.d_gdn_b.offset_bytes(i * gdn_vh_u * 2).addr;
                    let out_row = self.ws.d_gdn_out.offset_bytes(i * gdn_v_u * 2).addr;
                    xedeek_l0::GdnKernels::new(&self.catalog).gdn_conv1d_silu(
                        list,
                        qkv_row,
                        lw.gdn_conv_w.addr,
                        None,
                        conv_st,
                        qkv_conv_row,
                        1,
                        gdn_qkv,
                        pos_i32,
                        None,
                        None,
                        &[],
                    )?;
                    xedeek_l0::GdnKernels::new(&self.catalog).gdn_recurrent_step(
                        list,
                        qkv_conv_row,
                        Some(z_row),
                        a_row,
                        b_row,
                        lw.gdn_a_log.addr,
                        lw.gdn_dt_bias.addr,
                        lw.gdn_norm_w.addr,
                        rec_st,
                        out_row,
                        1,
                        gdn_kh,
                        gdn_vh,
                        eps,
                        q_scale,
                        AttnGateType::Swish,
                        None,
                        &[],
                    )?;
                }
                dispatch_linear_residual(
                    &self.catalog,
                    list,
                    lw.gdn_out_quant,
                    self.ws.d_gdn_out.addr,
                    lw.gdn_out_w.addr,
                    lw.gdn_out_s.addr,
                    lw.gdn_out_gs,
                    self.ws.d_residual.addr,
                    b_i32,
                    hidden_i32,
                    gdn_v,
                    Some(self.ws.d_residual.addr),
                )?;
            } else {
                let kv_l = self.kv.layer(lw.kv_layer_idx)?;
                if lw.qkv_quant == WeightQuant::Nvfp4G16 {
                    dispatch_qkv_nvfp4(
                        &self.catalog,
                        list,
                        self.ws.d_norm.addr,
                        lw.qkv_w.addr,
                        lw.qkv_s.addr,
                        lw.qkv_gs,
                        self.ws.d_qkv.addr,
                        b_i32,
                        q_dim,
                        kv_dim,
                        hidden_i32,
                    )?;
                } else {
                    dispatch_linear_f16(
                        &self.catalog,
                        list,
                        lw.qkv_quant,
                        self.ws.d_norm.addr,
                        lw.qkv_w.addr,
                        lw.qkv_s.addr,
                        lw.qkv_gs[0],
                        self.ws.d_qkv.addr,
                        b_i32,
                        qkv_dim,
                        hidden_i32,
                    )?;
                }
                dispatch_linear_f16(
                    &self.catalog,
                    list,
                    lw.attn_gate_quant,
                    self.ws.d_norm.addr,
                    lw.attn_gate_w.addr,
                    lw.attn_gate_s.addr,
                    lw.attn_gate_gs,
                    self.ws.d_attn_gate.addr,
                    b_i32,
                    q_dim,
                    hidden_i32,
                )?;
                for i in 0..b {
                    let pt_addr = self.kv.page_table_addr_slot(slots[i]);
                    let pos_i32 = positions[i] as i32;
                    let qkv_row = self.ws.d_qkv.offset_bytes(i * qkv_dim_u * 2).addr;
                    let q_rot_row = self.ws.d_q_rot.offset_bytes(i * q_dim_u * 2).addr;
                    let gate_row = self.ws.d_attn_gate.offset_bytes(i * q_dim_u * 2).addr;
                    let out_row = self.ws.d_attn_out.offset_bytes(i * q_dim_u * 2).addr;
                    xedeek_l0::AttnKernels::new(&self.catalog).qknorm_prope_kvwrite(
                        list,
                        qkv_row,
                        Some(lw.q_norm.addr),
                        Some(lw.k_norm.addr),
                        cos_addr,
                        sin_addr,
                        q_rot_row,
                        kv_l.k_pages_addr(),
                        kv_l.k_scales_addr(),
                        kv_l.v_pages_addr(),
                        kv_l.v_scales_addr(),
                        pt_addr,
                        1,
                        pos_i32,
                        None,
                        n_heads,
                        n_kv,
                        eps,
                        None,
                        &[],
                    )?;
                    xedeek_l0::AttnKernels::new(&self.catalog).gqa_decode_256(
                        list,
                        q_rot_row,
                        Some(gate_row),
                        kv_l.k_pages_addr(),
                        kv_l.k_scales_addr(),
                        kv_l.v_pages_addr(),
                        kv_l.v_scales_addr(),
                        pt_addr,
                        out_row,
                        1,
                        pos_i32,
                        None,
                        n_heads,
                        n_kv,
                        self.full_gate_type,
                        None,
                        &[],
                    )?;
                }
                dispatch_linear_residual(
                    &self.catalog,
                    list,
                    lw.o_quant,
                    self.ws.d_attn_out.addr,
                    lw.o_w.addr,
                    lw.o_s.addr,
                    lw.o_gs,
                    self.ws.d_residual.addr,
                    b_i32,
                    hidden_i32,
                    q_dim,
                    Some(self.ws.d_residual.addr),
                )?;
            }

            xedeek_l0::MiscKernels::new(&self.catalog).rmsnorm(
                list,
                self.ws.d_residual.addr,
                lw.mlp_norm.addr,
                self.ws.d_norm.addr,
                b_i32,
                hidden_i32,
                eps,
                None,
                &[],
            )?;
            if lw.gate_up_quant == WeightQuant::Nvfp4G16 {
                let seq = self
                    .ws
                    .nvfp4_seq
                    .as_ref()
                    .ok_or_else(|| EngineError::Runtime("missing nvfp4_seq".into()))?;
                dispatch_dense_gate_up_swiglu_nvfp4(
                    &self.catalog,
                    list,
                    self.ws.d_norm.addr,
                    lw.gate_up_w.addr,
                    lw.gate_up_s.addr,
                    lw.gate_up_gs.addr,
                    seq,
                    self.ws.d_mlp_mid.addr,
                    b_i32,
                    inter_i32,
                    hidden_i32,
                )?;
            } else {
                fused_w4a16_gate_up_silu(
                    &self.catalog,
                    list,
                    self.ws.d_norm.addr,
                    lw.gate_up_w.addr,
                    lw.gate_up_s.addr,
                    self.ws.d_mlp_mid.addr,
                    b_i32,
                    inter_i32,
                    hidden_i32,
                )?;
            }
            dispatch_linear_residual(
                &self.catalog,
                list,
                lw.down_quant,
                self.ws.d_mlp_mid.addr,
                lw.down_w.addr,
                lw.down_s.addr,
                lw.down_gs,
                self.ws.d_residual.addr,
                b_i32,
                hidden_i32,
                inter_i32,
                Some(self.ws.d_residual.addr),
            )?;
        }

        xedeek_l0::MiscKernels::new(&self.catalog).rmsnorm(
            list,
            self.ws.d_residual.addr,
            self.final_norm.addr,
            self.ws.d_norm.addr,
            b_i32,
            hidden_i32,
            eps,
            None,
            &[],
        )?;
        self.lm_head.forward_verify_topk64(
            &self.catalog,
            list,
            self.ws.d_norm.addr,
            b,
            out_vals,
            out_ids,
        )
    }

    fn run_layers_slot(
        &mut self,
        slot: usize,
        m: usize,
        pos_start: usize,
        capture_aux: bool,
        record_replay: bool,
    ) -> Result<(), EngineError> {
        let (m_i32, hidden, inter) = (
            m as i32,
            self.cfg.hidden_size as i32,
            self.cfg.intermediate_size as i32,
        );
        let (n_heads, n_kv) = (
            self.cfg.num_attention_heads as i32,
            self.cfg.num_key_value_heads as i32,
        );
        let (q_dim, kv_dim, qkv_dim, eps) = (
            self.cfg.q_dim() as i32,
            self.cfg.kv_dim() as i32,
            self.cfg.qkv_dim() as i32,
            self.cfg.rms_norm_eps,
        );
        let (gdn_kh, gdn_vh) = (
            self.cfg.gdn_num_k_heads as i32,
            self.cfg.gdn_num_v_heads as i32,
        );
        let (gdn_qkv, gdn_v, gdn_hd) = (
            self.cfg.gdn_qkv_dim() as i32,
            self.cfg.gdn_v_dim() as i32,
            self.cfg.gdn_head_dim as i32,
        );
        let q_scale = 1.0f32 / (gdn_hd as f32).sqrt();
        let conv_base = self.d_gdn_conv_states[slot].device_addr();
        let rec_base = self.d_gdn_rec_states[slot].device_addr();
        let conv_stride = 4u64 * (gdn_qkv as u64) * 2;
        let rec_stride = (gdn_vh as u64) * (gdn_hd as u64) * (gdn_hd as u64) * 4;
        let pt_addr = self.kv.page_table_addr_slot(slot);
        let list = self.runtime.compute()?;

        for (l, lw) in self.layers.iter().enumerate() {
            if capture_aux {
                self.aux
                    .capture_layer(&self.catalog, list, l, self.ws.d_residual.addr, m_i32)?;
            }
            xedeek_l0::MiscKernels::new(&self.catalog).rmsnorm(
                list,
                self.ws.d_residual.addr,
                lw.attn_norm.addr,
                self.ws.d_norm.addr,
                m_i32,
                hidden,
                eps,
                None,
                &[],
            )?;

            if lw.is_gdn {
                let gl = lw.gdn_layer_idx;
                let (qkv_dst, a_dst, b_dst) = match (record_replay, self.spec_rollback.as_ref()) {
                    (true, Some(rb)) => (
                        rb.d_replay_qkv.device_addr()
                            + (gl * MAX_VERIFY_M * (gdn_qkv as usize) * 2) as u64,
                        rb.d_replay_a.device_addr()
                            + (gl * MAX_VERIFY_M * (gdn_vh as usize) * 2) as u64,
                        rb.d_replay_b.device_addr()
                            + (gl * MAX_VERIFY_M * (gdn_vh as usize) * 2) as u64,
                    ),
                    _ => (
                        self.ws.d_gdn_qkv.addr,
                        self.ws.d_gdn_a.addr,
                        self.ws.d_gdn_b.addr,
                    ),
                };
                dispatch_gdn_qkv_z(
                    &self.catalog,
                    list,
                    lw,
                    self.ws.d_norm.addr,
                    qkv_dst,
                    gdn_qkv,
                    self.ws.d_gdn_z.addr,
                    gdn_v,
                    m_i32,
                    hidden,
                )?;
                gdn_ab_proj_f16(
                    &self.catalog,
                    list,
                    self.ws.d_norm.addr,
                    lw.gdn_a_w.addr,
                    lw.gdn_b_w.addr,
                    a_dst,
                    b_dst,
                    gdn_vh,
                    hidden,
                    m_i32,
                )?;

                let conv_st = conv_base + (gl as u64) * conv_stride;
                let rec_st = rec_base + (gl as u64) * rec_stride;
                xedeek_l0::GdnKernels::new(&self.catalog).gdn_conv1d_silu(
                    list,
                    qkv_dst,
                    lw.gdn_conv_w.addr,
                    None,
                    conv_st,
                    self.ws.d_gdn_qkv_conv.addr,
                    m_i32,
                    gdn_qkv,
                    pos_start as i32,
                    None,
                    None,
                    &[],
                )?;
                if m > 1 {
                    gdn_chunked_prefill(
                        &self.catalog,
                        list,
                        self.ws.d_gdn_qkv_conv.addr,
                        Some(self.ws.d_gdn_z.addr),
                        a_dst,
                        b_dst,
                        lw.gdn_a_log.addr,
                        lw.gdn_dt_bias.addr,
                        lw.gdn_norm_w.addr,
                        rec_st,
                        self.ws.d_gdn_out.addr,
                        m_i32,
                        gdn_kh,
                        gdn_vh,
                        eps,
                        q_scale,
                        AttnGateType::Swish,
                    )?;
                } else {
                    xedeek_l0::GdnKernels::new(&self.catalog).gdn_recurrent_step(
                        list,
                        self.ws.d_gdn_qkv_conv.addr,
                        Some(self.ws.d_gdn_z.addr),
                        a_dst,
                        b_dst,
                        lw.gdn_a_log.addr,
                        lw.gdn_dt_bias.addr,
                        lw.gdn_norm_w.addr,
                        rec_st,
                        self.ws.d_gdn_out.addr,
                        m_i32,
                        gdn_kh,
                        gdn_vh,
                        eps,
                        q_scale,
                        AttnGateType::Swish,
                        None,
                        &[],
                    )?;
                }
                dispatch_linear_residual(
                    &self.catalog,
                    list,
                    lw.gdn_out_quant,
                    self.ws.d_gdn_out.addr,
                    lw.gdn_out_w.addr,
                    lw.gdn_out_s.addr,
                    lw.gdn_out_gs,
                    self.ws.d_residual.addr,
                    m_i32,
                    hidden,
                    gdn_v,
                    Some(self.ws.d_residual.addr),
                )?;
            } else {
                let kv_l = self.kv.layer(lw.kv_layer_idx)?;
                if lw.qkv_quant == WeightQuant::Nvfp4G16 {
                    dispatch_qkv_nvfp4_arena(
                        &self.catalog,
                        &mut self.ws_arena,
                        list,
                        self.ws.d_norm.addr,
                        lw.qkv_w.addr,
                        lw.qkv_s.addr,
                        lw.qkv_gs,
                        self.ws.d_qkv,
                        (self.ws.d_qkv_planar.addr != 0).then_some(self.ws.d_qkv_planar),
                        m_i32,
                        q_dim,
                        kv_dim,
                        hidden,
                    )?;
                } else {
                    dispatch_linear_f16(
                        &self.catalog,
                        list,
                        lw.qkv_quant,
                        self.ws.d_norm.addr,
                        lw.qkv_w.addr,
                        lw.qkv_s.addr,
                        lw.qkv_gs[0],
                        self.ws.d_qkv.addr,
                        m_i32,
                        qkv_dim,
                        hidden,
                    )?;
                }
                dispatch_linear_f16(
                    &self.catalog,
                    list,
                    lw.attn_gate_quant,
                    self.ws.d_norm.addr,
                    lw.attn_gate_w.addr,
                    lw.attn_gate_s.addr,
                    lw.attn_gate_gs,
                    self.ws.d_attn_gate.addr,
                    m_i32,
                    q_dim,
                    hidden,
                )?;
                xedeek_l0::AttnKernels::new(&self.catalog).qknorm_prope_kvwrite(
                    list,
                    self.ws.d_qkv.addr,
                    Some(lw.q_norm.addr),
                    Some(lw.k_norm.addr),
                    self.ws.d_rope_cos.device_addr(),
                    self.ws.d_rope_sin.device_addr(),
                    self.ws.d_q_rot.addr,
                    kv_l.k_pages_addr(),
                    kv_l.k_scales_addr(),
                    kv_l.v_pages_addr(),
                    kv_l.v_scales_addr(),
                    pt_addr,
                    m_i32,
                    pos_start as i32,
                    None,
                    n_heads,
                    n_kv,
                    eps,
                    None,
                    &[],
                )?;
                if m > 8 {
                    gqa_prefill_256(
                        &self.catalog,
                        list,
                        self.ws.d_q_rot.addr,
                        Some(self.ws.d_attn_gate.addr),
                        kv_l.k_pages_addr(),
                        kv_l.k_scales_addr(),
                        kv_l.v_pages_addr(),
                        kv_l.v_scales_addr(),
                        pt_addr,
                        self.ws.d_attn_out.addr,
                        m_i32,
                        pos_start as i32,
                        n_heads,
                        n_kv,
                        self.full_gate_type,
                    )?;
                } else {
                    xedeek_l0::AttnKernels::new(&self.catalog).gqa_decode_256(
                        list,
                        self.ws.d_q_rot.addr,
                        Some(self.ws.d_attn_gate.addr),
                        kv_l.k_pages_addr(),
                        kv_l.k_scales_addr(),
                        kv_l.v_pages_addr(),
                        kv_l.v_scales_addr(),
                        pt_addr,
                        self.ws.d_attn_out.addr,
                        m_i32,
                        pos_start as i32,
                        None,
                        n_heads,
                        n_kv,
                        self.full_gate_type,
                        None,
                        &[],
                    )?;
                }
                dispatch_linear_residual(
                    &self.catalog,
                    list,
                    lw.o_quant,
                    self.ws.d_attn_out.addr,
                    lw.o_w.addr,
                    lw.o_s.addr,
                    lw.o_gs,
                    self.ws.d_residual.addr,
                    m_i32,
                    hidden,
                    q_dim,
                    Some(self.ws.d_residual.addr),
                )?;
            }

            xedeek_l0::MiscKernels::new(&self.catalog).rmsnorm(
                list,
                self.ws.d_residual.addr,
                lw.mlp_norm.addr,
                self.ws.d_norm.addr,
                m_i32,
                hidden,
                eps,
                None,
                &[],
            )?;
            if lw.gate_up_quant == WeightQuant::Nvfp4G16 {
                let seq = self
                    .ws
                    .nvfp4_seq
                    .as_ref()
                    .ok_or_else(|| EngineError::Runtime("missing nvfp4_seq".into()))?;
                dispatch_dense_gate_up_swiglu_nvfp4(
                    &self.catalog,
                    list,
                    self.ws.d_norm.addr,
                    lw.gate_up_w.addr,
                    lw.gate_up_s.addr,
                    lw.gate_up_gs.addr,
                    seq,
                    self.ws.d_mlp_mid.addr,
                    m_i32,
                    inter,
                    hidden,
                )?;
            } else {
                fused_w4a16_gate_up_silu(
                    &self.catalog,
                    list,
                    self.ws.d_norm.addr,
                    lw.gate_up_w.addr,
                    lw.gate_up_s.addr,
                    self.ws.d_mlp_mid.addr,
                    m_i32,
                    inter,
                    hidden,
                )?;
            }
            dispatch_linear_residual(
                &self.catalog,
                list,
                lw.down_quant,
                self.ws.d_mlp_mid.addr,
                lw.down_w.addr,
                lw.down_s.addr,
                lw.down_gs,
                self.ws.d_residual.addr,
                m_i32,
                hidden,
                inter,
                Some(self.ws.d_residual.addr),
            )?;
        }
        if capture_aux {
            self.aux.capture_layer(
                &self.catalog,
                list,
                self.layers.len(),
                self.ws.d_residual.addr,
                m_i32,
            )?;
        }
        Ok(())
    }
}

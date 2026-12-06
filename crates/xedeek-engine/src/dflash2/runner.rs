//! `DFlash2Runner`: 1-pass `M=B` block-diffusion drafter with circular KV cache,
//! `40 KB` pinned embed trick, and host-pinned `DFlash2PathSelector`.

use crate::policy::{topk_softmax_prob, DFlash2PathSelector};
use std::path::Path;
use xedeek_core::quant::w4a16::W4A16G128Spec;
use xedeek_core::{DFlash2Config, ModelConfig, TensorDType};
use xedeek_l0::{ImmediateList, KernelCatalog, L0Context};

pub use crate::causal_target::DFlashTargetRef;
use crate::dflash2::kernels::{
    dflash2_fused_conv_finish_rmsnorm, dflash2_fused_conv_proj_prep,
    dflash2_fused_qkv_bidir_attn_dev, dflash2_fused_rmsnorm_conv_prep, dflash2_kv_append,
    dflash2_rmsnorm_f32_to_f16, dflash2_selector_gates, dflash2_topk_candidates,
};
use crate::dflash2::loader::{
    load_dflash2_state, DFlash2LoadedState, DFLASH2_MAX_CTX_CHUNK, DFLASH2_TOPK,
};
use crate::kernels::fused_w4a16_gate_up_silu;
use crate::lm_head::{f16_to_f32, q8_lm_head};
use crate::EngineError;

/// 1-pass `M=B` parallel block-diffusion drafter sharing Target's `L0Context`,
/// `embed_tokens` mmap, and `lm_head` weights.
pub struct DFlash2Runner {
    st: DFlash2LoadedState,
    ctx_valid_start: usize,
    ctx_len: usize,
    mask_prefilled: bool,
    last_topk_vals: Vec<f32>,
    last_topk_ids: Vec<i32>,
    last_selector_gates: Vec<f32>,
}

impl DFlash2Runner {
    /// Loads a DFlash2 HuggingFace Safetensors directory using an explicit `L0Context` and `ImmediateList`.
    pub fn load_with_ctx(
        ctx: &L0Context,
        list: &mut ImmediateList,
        hf_dir: impl AsRef<Path>,
        max_ctx: usize,
    ) -> Result<Self, EngineError> {
        Self::load_with_ctx_and_target(ctx, list, hf_dir, None, max_ctx)
    }

    /// Loads a DFlash2 HuggingFace Safetensors directory using an explicit `L0Context` and
    /// `ImmediateList`, optionally synthesizing a pruned `32K` `W4A16_G128` draft LM head from
    /// `target_lm_source` when the drafter omits its own `lm_head.weight` and Target uses `Q8_0`.
    pub fn load_with_ctx_and_target(
        ctx: &L0Context,
        list: &mut ImmediateList,
        hf_dir: impl AsRef<Path>,
        target_lm_source: Option<(&Path, TensorDType)>,
        max_ctx: usize,
    ) -> Result<Self, EngineError> {
        let st = load_dflash2_state(ctx, list, hf_dir.as_ref(), target_lm_source, max_ctx)?;
        let b = st.ext.block_size as usize;
        let sel_rank = st
            .selector
            .as_ref()
            .map_or(1, crate::policy::DFlash2PathSelector::rank);
        Ok(Self {
            st,
            ctx_valid_start: 0,
            ctx_len: 0,
            mask_prefilled: false,
            last_topk_vals: vec![0.0; b * DFLASH2_TOPK],
            last_topk_ids: vec![0; b * DFLASH2_TOPK],
            last_selector_gates: vec![0.0; b * sel_rank],
        })
    }

    /// Returns the draft model configuration.
    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.st.cfg
    }
    /// Returns the DFlash2 drafter configuration metadata.
    #[must_use]
    pub const fn dflash2_config(&self) -> &DFlash2Config {
        &self.st.ext
    }
    /// Returns maximum context length configured for this draft runner.
    #[must_use]
    pub const fn max_ctx(&self) -> usize {
        self.st.max_ctx
    }
    /// Returns capacity of the circular context KV cache.
    #[must_use]
    pub const fn kv_ring_cap(&self) -> usize {
        self.st.kv_ring_cap
    }
    /// Returns current populated context length.
    #[must_use]
    pub const fn ctx_len(&self) -> usize {
        self.ctx_len
    }
    /// Returns speculative draft block size `B`.
    #[must_use]
    pub const fn block_size(&self) -> usize {
        self.st.ext.block_size as usize
    }
    /// Returns whether the host speculative path selector is active.
    #[must_use]
    pub const fn has_selector(&self) -> bool {
        self.st.selector.is_some()
    }
    /// Returns whether this drafter uses its own (embedded or pruned) LM head weights.
    #[must_use]
    pub const fn has_own_lm_head(&self) -> bool {
        self.st.has_own_lm_head
    }
    /// Returns the `draft_id -> target_id` mapping table when using a pruned draft LM head.
    #[must_use]
    pub fn draft_vocab_map(&self) -> &[u32] {
        &self.st.draft_to_target
    }
    /// Returns host memory footprint of selector tables in bytes.
    #[must_use]
    pub const fn host_selector_bytes(&self) -> u64 {
        self.st.host_selector_bytes
    }
    /// Returns flattened `[B, selector_rank]` gate activations from the last draft step.
    #[must_use]
    pub fn last_selector_gates(&self) -> &[f32] {
        &self.last_selector_gates
    }
    /// Splits immutable draft output slices from mutable selector access to avoid per-step clones.
    #[must_use]
    pub fn draft_outputs_and_selector_mut(
        &mut self,
    ) -> (
        &[f32],
        &[i32],
        &[f32],
        Option<&mut DFlash2PathSelector<'static>>,
    ) {
        (
            &self.last_topk_vals,
            &self.last_topk_ids,
            &self.last_selector_gates,
            self.st.selector.as_mut(),
        )
    }
    /// Returns Target layer indices whose hidden states are captured into aux features.
    #[must_use]
    pub fn aux_layer_ids(&self) -> Vec<u32> {
        self.st.cfg.aux_layers().to_vec()
    }
    /// Returns total device VRAM footprint of weights, ring KV, and workspaces in bytes.
    #[must_use]
    pub const fn vram_bytes(&self) -> u64 {
        self.st.weight_vram_bytes + self.st.kv_vram_bytes + self.st.workspace_vram_bytes
    }

    /// Resets DFlash2 circular context KV length to `0`.
    pub fn reset_context(&mut self) {
        self.ctx_valid_start = 0;
        self.ctx_len = 0;
    }

    /// Projects `[m, num_aux * hidden]` Target aux states -> `[m, hidden]` FP16 into `d_ctx_fc_out`.
    pub fn project_aux_chunk(
        &mut self,
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        aux_hidden_dev: u64,
        m: usize,
    ) -> Result<u64, EngineError> {
        if aux_hidden_dev == 0 || m == 0 || m > DFLASH2_MAX_CTX_CHUNK {
            return Err(EngineError::Runtime(format!(
                "DFlash2 project_aux_chunk invalid m={m}"
            )));
        }
        let hidden = self.st.cfg.hidden_size as i32;
        let fc_in = (self.st.cfg.num_aux_layers * self.st.cfg.hidden_size) as i32;
        if self.st.d_hidden_norm.addr != 0 {
            xedeek_l0::W4a16Kernels::new(catalog).w4a16_linear(
                list,
                aux_hidden_dev,
                self.st.d_fc_w.addr,
                self.st.d_fc_s.addr,
                self.st.d_ctx_fc_tmp.addr,
                m as i32,
                hidden,
                fc_in,
                None,
                None,
                &[],
            )?;
            xedeek_l0::MiscKernels::new(catalog).rmsnorm(
                list,
                self.st.d_ctx_fc_tmp.addr,
                self.st.d_hidden_norm.addr,
                self.st.d_ctx_fc_out.addr,
                m as i32,
                hidden,
                self.st.cfg.rms_norm_eps,
                None,
                &[],
            )?;
        } else {
            xedeek_l0::W4a16Kernels::new(catalog).w4a16_linear(
                list,
                aux_hidden_dev,
                self.st.d_fc_w.addr,
                self.st.d_fc_s.addr,
                self.st.d_ctx_fc_out.addr,
                m as i32,
                hidden,
                fc_in,
                None,
                None,
                &[],
            )?;
        }
        Ok(self.st.d_ctx_fc_out.addr)
    }

    /// Projects `m` Target aux hidden states and appends K/V into DFlash2 circular context KV.
    pub fn append_context_aux(
        &mut self,
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        aux_hidden_dev: u64,
        m: usize,
        pos_start: usize,
    ) -> Result<(), EngineError> {
        if m == 0 {
            return Ok(());
        }
        if pos_start + m > self.st.max_ctx {
            return Err(EngineError::Runtime(
                "DFlash2 append_context_aux exceeded max_ctx".into(),
            ));
        }
        let fc_in = (self.st.cfg.num_aux_layers * self.st.cfg.hidden_size) as usize;
        let start_off = m.saturating_sub(self.st.kv_ring_cap);
        let chunk_cap = DFLASH2_MAX_CTX_CHUNK.min(self.st.kv_ring_cap);
        let mut off = start_off;
        while off < m {
            let cm = (m - off).min(chunk_cap);
            let aux_chunk = aux_hidden_dev + (off * fc_in * 2) as u64;
            let fc_out = self.project_aux_chunk(catalog, list, aux_chunk, cm)?;
            self.append_projected_chunk_layers(catalog, list, fc_out, cm, pos_start + off)?;
            off += cm;
        }
        if pos_start != self.ctx_len {
            self.ctx_valid_start = pos_start + start_off;
        }
        self.ctx_len = pos_start + m;
        self.ctx_valid_start = self
            .ctx_valid_start
            .max(self.ctx_len.saturating_sub(self.st.kv_ring_cap));
        Ok(())
    }

    fn append_projected_chunk_layers(
        &mut self,
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        fc_out_dev: u64,
        cm: usize,
        pos_start: usize,
    ) -> Result<(), EngineError> {
        let (hidden, q_dim, kv_dim) = (
            self.st.cfg.hidden_size as usize,
            self.st.cfg.q_dim() as usize,
            self.st.cfg.kv_dim() as usize,
        );
        let kv_w_off = W4A16G128Spec::qweight_u32_count(q_dim, hidden) * 4;
        let kv_s_off = W4A16G128Spec::scale_f16_count(q_dim, hidden) * 2;
        for l in 0..self.st.layers.len() {
            let lw = self.st.layers[l];
            xedeek_l0::W4a16Kernels::new(catalog).w4a16_linear(
                list,
                fc_out_dev,
                lw.qkv_w.offset_bytes(kv_w_off).addr,
                lw.qkv_s.offset_bytes(kv_s_off).addr,
                self.st.d_ctx_kv_tmp.addr,
                cm as i32,
                (2 * kv_dim) as i32,
                hidden as i32,
                None,
                None,
                &[],
            )?;
            dflash2_kv_append(
                catalog,
                list,
                self.st.d_ctx_kv_tmp.addr,
                lw.k_norm.opt_addr(),
                Some(self.st.d_rope_lo.addr),
                Some(self.st.d_rope_hi.addr),
                self.st.d_k_ctx[l].addr,
                self.st.d_v_ctx[l].addr,
                cm as i32,
                pos_start as i32,
                self.st.cfg.num_key_value_heads as i32,
                self.st.kv_ring_cap as i32,
                self.st.cfg.rms_norm_eps,
            )?;
        }
        Ok(())
    }

    /// Runner-agnostic `draft_step` accepting [`DFlashTargetRef`] so all target families share [`DFlash2Runner`].
    pub fn draft_step_ref(
        &mut self,
        target: &mut DFlashTargetRef<'_>,
        anchor_token: i32,
        pos_start: usize,
        num_draft_tokens: usize,
        out_draft_tokens: &mut [i32],
        mut out_step_probs: Option<&mut [f32]>,
        run_selector: bool,
    ) -> Result<(), EngineError> {
        let b = self.st.ext.block_size as usize;
        let steps = num_draft_tokens.min(b - 1);
        if steps == 0 {
            return Ok(());
        }
        if pos_start + b > self.st.max_ctx {
            return Err(EngineError::Runtime(
                "DFlash2 draft_step exceeded max_ctx".into(),
            ));
        }

        let hidden = self.st.cfg.hidden_size as usize;
        let emb_bytes = hidden * 2;
        let vocab_max = target.vocab_size.saturating_sub(1) as i32;
        let raw = target.embed_mmap;
        let dst = self.st.h_embed_block.as_bytes_mut();
        if !self.mask_prefilled {
            let mask_tok =
                if self.st.ext.mask_token_id > 0 && self.st.ext.mask_token_id < target.vocab_size {
                    self.st.ext.mask_token_id as usize
                } else {
                    0
                };
            let off = mask_tok * emb_bytes;
            let mask_end = off
                .checked_add(emb_bytes)
                .filter(|&e| e <= raw.len())
                .ok_or_else(|| {
                    EngineError::Runtime("DFlash2 mask embed slice out of bounds".into())
                })?;
            for slot in 1..b {
                dst[slot * emb_bytes..(slot + 1) * emb_bytes].copy_from_slice(&raw[off..mask_end]);
            }
            self.mask_prefilled = true;
        }
        let anchor_off = (anchor_token.clamp(0, vocab_max) as usize) * emb_bytes;
        let anchor_end = anchor_off
            .checked_add(emb_bytes)
            .filter(|&e| e <= raw.len())
            .ok_or_else(|| {
                EngineError::Runtime("DFlash2 anchor embed slice out of bounds".into())
            })?;
        dst[..emb_bytes].copy_from_slice(&raw[anchor_off..anchor_end]);

        let valid_span = self.ctx_len.saturating_sub(self.ctx_valid_start);
        let eff_ctx_len = if valid_span > 0 { self.ctx_len } else { 0 };
        let swa = self.st.ext.sliding_window as usize;
        let eff_swa = if swa > 0 {
            swa.min(valid_span)
        } else {
            valid_span
        };

        let mut ctrl = [0u8; 8];
        ctrl[0..4].copy_from_slice(&(pos_start as i32).to_le_bytes());
        ctrl[4..8].copy_from_slice(&(eff_ctx_len as i32).to_le_bytes());
        self.st.h_draft_ctrl.write_bytes(&ctrl)?;

        let list = target.runtime.compute()?;
        self.st.d_draft_ctrl.copy_h2d(
            &mut self.st.workspace_arena,
            list,
            &self.st.h_draft_ctrl,
            0,
            8,
            None,
            &[],
        )?;
        self.st.d_norm.copy_h2d(
            &mut self.st.workspace_arena,
            list,
            &self.st.h_embed_block,
            0,
            b * emb_bytes,
            None,
            &[],
        )?;
        f16_to_f32(
            target.catalog,
            list,
            self.st.d_norm.addr,
            self.st.d_residual_f32.addr,
            (b * hidden) as u64,
        )?;
        self.run_drafter_layers(target.catalog, list, b, steps, eff_swa)?;

        let (lm_w, lm_s, lm_dtype, lm_gs, vmap, vocab) = if self.st.has_own_lm_head {
            (
                self.st.d_lm_head_w.addr,
                self.st.d_lm_head_s.addr,
                TensorDType::W4A16G128,
                1.0f32,
                self.st.d_draft_vocab_map.opt_addr(),
                self.st.cfg.active_lm_head_vocab as i32,
            )
        } else {
            (
                target.lm_head_w,
                target.lm_head_s,
                target.lm_head_dtype,
                target.lm_head_global_scale,
                None,
                target.active_vocab as i32,
            )
        };
        let (is_f16, logits_addr, vmap) = match lm_dtype {
            TensorDType::W4A16G128 => {
                xedeek_l0::W4a16Kernels::new(target.catalog).w4a16_linear(
                    list,
                    self.st.d_norm.addr,
                    lm_w,
                    lm_s,
                    self.st.d_logits_f16.addr,
                    steps as i32,
                    vocab,
                    hidden as i32,
                    None,
                    None,
                    &[],
                )?;
                (true, self.st.d_logits_f16.addr, vmap)
            }
            TensorDType::Nvfp4G16 => {
                xedeek_l0::Nvfp4Kernels::new(target.catalog).nvfp4_linear(
                    list,
                    self.st.d_norm.addr,
                    lm_w,
                    lm_s,
                    lm_gs,
                    self.st.d_logits_f16.addr,
                    steps as i32,
                    vocab,
                    hidden as i32,
                    None,
                    None,
                    &[],
                )?;
                (true, self.st.d_logits_f16.addr, vmap)
            }
            TensorDType::Q8_0 => {
                let out = target
                    .logits_f32_scratch
                    .or_else(|| (steps * 2 <= b).then_some(self.st.d_logits_f16.addr))
                    .ok_or_else(|| {
                        EngineError::Runtime(
                            "DFlash2 shared Q8_0 LM head requires logits_f32_scratch".into(),
                        )
                    })?;
                q8_lm_head(
                    target.catalog,
                    list,
                    self.st.d_norm.addr,
                    lm_w,
                    lm_s,
                    out,
                    steps as i32,
                    vocab,
                    hidden as i32,
                )?;
                (false, out, None)
            }
            other => {
                return Err(EngineError::Runtime(format!(
                    "DFlash2 unsupported LM head dtype {other:?}"
                )))
            }
        };
        dflash2_topk_candidates(
            target.catalog,
            list,
            is_f16,
            logits_addr,
            self.st.d_topk_vals.addr,
            self.st.d_topk_ids.addr,
            vmap,
            self.st.d_topk_scratch_vals.addr,
            self.st.d_topk_scratch_ids.addr,
            steps as i32,
            vocab,
        )?;

        let topk_elems = steps * DFLASH2_TOPK;
        self.st.d_topk_vals.copy_d2h(
            &self.st.workspace_arena,
            list,
            &mut self.st.h_topk_vals,
            0,
            topk_elems * 4,
            None,
            &[],
        )?;
        self.st.d_topk_ids.copy_d2h(
            &self.st.workspace_arena,
            list,
            &mut self.st.h_topk_ids,
            0,
            topk_elems * 4,
            None,
            &[],
        )?;
        let rank = self
            .st
            .selector
            .as_ref()
            .map_or(0, crate::policy::DFlash2PathSelector::rank);
        if rank > 0 {
            dflash2_selector_gates(
                target.catalog,
                list,
                self.st.d_norm.addr,
                self.st.d_selector_h_proj.addr,
                self.st.d_selector_gates.addr,
                steps as i32,
                rank as i32,
                hidden as i32,
            )?;
            self.st.d_selector_gates.copy_d2h(
                &self.st.workspace_arena,
                list,
                &mut self.st.h_selector_gates,
                0,
                steps * rank * 4,
                None,
                &[],
            )?;
        }
        list.synchronize()?;

        for (i, c) in self.st.h_topk_vals.as_bytes()[..topk_elems * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
        {
            self.last_topk_vals[i] = f32::from_le_bytes(*c);
        }
        for (i, c) in self.st.h_topk_ids.as_bytes()[..topk_elems * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
        {
            self.last_topk_ids[i] = i32::from_le_bytes(*c);
        }
        if rank > 0 {
            for (i, c) in self.st.h_selector_gates.as_bytes()[..steps * rank * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .enumerate()
            {
                self.last_selector_gates[i] = f32::from_le_bytes(*c);
            }
        }

        if run_selector {
            if let Some(sel) = self.st.selector.as_mut() {
                let res = sel.select_greedy(
                    anchor_token,
                    &self.last_topk_ids[..topk_elems],
                    &self.last_topk_vals[..topk_elems],
                    &self.last_selector_gates[..steps * rank],
                    steps,
                    DFLASH2_TOPK,
                    (self.st.ext.selector_top_k as usize).max(1),
                    out_step_probs.as_deref_mut(),
                )?;
                out_draft_tokens[..steps].copy_from_slice(&res.token_ids[..steps]);
                return Ok(());
            }
        }
        for t in 0..steps {
            let row = t * DFLASH2_TOPK;
            out_draft_tokens[t] = self.last_topk_ids[row];
            if let Some(probs) = out_step_probs.as_deref_mut() {
                if t < probs.len() {
                    probs[t] = topk_softmax_prob(&self.last_topk_vals[row..row + DFLASH2_TOPK], 0);
                }
            }
        }
        Ok(())
    }

    fn run_drafter_layers(
        &self,
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        b: usize,
        steps: usize,
        eff_swa: usize,
    ) -> Result<(), EngineError> {
        let (n_layers, hidden, inter) = (
            self.st.layers.len(),
            self.st.cfg.hidden_size as i32,
            self.st.cfg.intermediate_size as i32,
        );
        let (n_heads, n_kv, q_dim, qkv_dim) = (
            self.st.cfg.num_attention_heads as i32,
            self.st.cfg.num_key_value_heads as i32,
            self.st.cfg.q_dim() as i32,
            self.st.cfg.qkv_dim() as i32,
        );
        let (eps, causal_blk, gated_conv, b_i32) = (
            self.st.cfg.rms_norm_eps,
            self.st.ext.causal_block_enabled(),
            self.st.ext.gated_conv_enabled(),
            b as i32,
        );
        if n_layers == 0 {
            let res_off = self
                .st
                .d_residual_f32
                .offset_bytes((hidden as usize) * 4)
                .addr;
            return dflash2_rmsnorm_f32_to_f16(
                catalog,
                list,
                res_off,
                self.st.d_final_norm.addr,
                self.st.d_norm.addr,
                steps as i32,
                hidden,
                eps,
            )
            .map_err(EngineError::from);
        }

        let lw0 = &self.st.layers[0];
        let has_ac0 = gated_conv && lw0.attn_conv_base.addr != 0 && lw0.attn_conv_proj_w.addr != 0;
        dflash2_fused_rmsnorm_conv_prep(
            catalog,
            list,
            self.st.d_residual_f32.addr,
            lw0.attn_norm.addr,
            has_ac0.then_some(lw0.attn_conv_base.addr),
            has_ac0.then_some(lw0.attn_conv_proj_w.addr),
            has_ac0.then_some(lw0.attn_conv_proj_s.addr),
            self.st.d_conv_delta.addr,
            if has_ac0 {
                self.st.d_conv_tmp.addr
            } else {
                self.st.d_norm.addr
            },
            b_i32,
            hidden,
            eps,
            has_ac0.then_some(self.st.d_norm.addr),
        )?;

        let finish_off = (hidden as usize) * 4;
        for (l, lw) in self.st.layers.iter().enumerate() {
            let has_ac = gated_conv && lw.attn_conv_base.addr != 0 && lw.attn_conv_proj_w.addr != 0;
            let attn_in = if l > 0 && has_ac {
                dflash2_fused_conv_proj_prep(
                    catalog,
                    list,
                    self.st.d_norm.addr,
                    lw.attn_conv_base.addr,
                    lw.attn_conv_proj_w.addr,
                    lw.attn_conv_proj_s.addr,
                    self.st.d_conv_delta.addr,
                    self.st.d_conv_tmp.addr,
                    b_i32,
                    hidden,
                )?;
                self.st.d_conv_tmp.addr
            } else if l == 0 && has_ac {
                self.st.d_conv_tmp.addr
            } else {
                self.st.d_norm.addr
            };
            xedeek_l0::W4a16Kernels::new(catalog).w4a16_linear(
                list,
                attn_in,
                lw.qkv_w.addr,
                lw.qkv_s.addr,
                self.st.d_qkv.addr,
                b_i32,
                qkv_dim,
                hidden,
                None,
                None,
                &[],
            )?;
            dflash2_fused_qkv_bidir_attn_dev(
                catalog,
                list,
                self.st.d_qkv.addr,
                lw.q_norm.opt_addr(),
                lw.k_norm.opt_addr(),
                Some(self.st.d_rope_lo.addr),
                Some(self.st.d_rope_hi.addr),
                Some(self.st.d_k_ctx[l].addr),
                Some(self.st.d_v_ctx[l].addr),
                self.st.d_attn_out.addr,
                self.st.d_draft_ctrl.addr,
                b_i32,
                n_heads,
                n_kv,
                eff_swa as i32,
                causal_blk,
                self.st.kv_ring_cap as i32,
                eps,
            )?;
            xedeek_l0::W4a16Kernels::new(catalog).w4a16_linear(
                list,
                self.st.d_attn_out.addr,
                lw.o_w.addr,
                lw.o_s.addr,
                self.st.d_conv_tmp.addr,
                b_i32,
                hidden,
                q_dim,
                None,
                None,
                &[],
            )?;
            dflash2_fused_conv_finish_rmsnorm(
                catalog,
                list,
                self.st.d_conv_tmp.addr,
                has_ac.then_some(lw.attn_conv_base.offset_bytes(finish_off).addr),
                has_ac.then_some(self.st.d_conv_delta.addr),
                self.st.d_residual_f32.addr,
                lw.mlp_norm.addr,
                self.st.d_norm.addr,
                b_i32,
                hidden,
                eps,
                0,
                b_i32,
            )?;

            let has_mc = gated_conv && lw.mlp_conv_base.addr != 0 && lw.mlp_conv_proj_w.addr != 0;
            let mlp_in = if has_mc {
                dflash2_fused_conv_proj_prep(
                    catalog,
                    list,
                    self.st.d_norm.addr,
                    lw.mlp_conv_base.addr,
                    lw.mlp_conv_proj_w.addr,
                    lw.mlp_conv_proj_s.addr,
                    self.st.d_conv_delta.addr,
                    self.st.d_conv_tmp.addr,
                    b_i32,
                    hidden,
                )?;
                self.st.d_conv_tmp.addr
            } else {
                self.st.d_norm.addr
            };
            fused_w4a16_gate_up_silu(
                catalog,
                list,
                mlp_in,
                lw.gate_up_w.addr,
                lw.gate_up_s.addr,
                self.st.d_mlp_mid.addr,
                b_i32,
                inter,
                hidden,
            )?;
            xedeek_l0::W4a16Kernels::new(catalog).w4a16_linear(
                list,
                self.st.d_mlp_mid.addr,
                lw.down_w.addr,
                lw.down_s.addr,
                self.st.d_conv_tmp.addr,
                b_i32,
                hidden,
                inter,
                None,
                None,
                &[],
            )?;
            let (next_norm, row_off, norm_rows) = if l + 1 < n_layers {
                (self.st.layers[l + 1].attn_norm.addr, 0, b_i32)
            } else {
                (self.st.d_final_norm.addr, 1, steps as i32)
            };
            dflash2_fused_conv_finish_rmsnorm(
                catalog,
                list,
                self.st.d_conv_tmp.addr,
                has_mc.then_some(lw.mlp_conv_base.offset_bytes(finish_off).addr),
                has_mc.then_some(self.st.d_conv_delta.addr),
                self.st.d_residual_f32.addr,
                next_norm,
                self.st.d_norm.addr,
                b_i32,
                hidden,
                eps,
                row_off,
                norm_rows,
            )?;
        }
        Ok(())
    }
}

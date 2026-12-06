//! Batched forward pass (`M=1` decode, `M>8` XMX-128 prefill, `M<=8` Top-64 verify)
//! for dense Qwen3 (`0.6B` / `8B` / `14B`).

use std::path::Path;
use std::time::Instant;

use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::causal_target::{DFlashTargetRef, PrefixRestore, MAX_VERIFY_M};
use crate::dflash2::DFlash2Runner;
use crate::kernels::fused_w4a16_gate_up_silu;
use crate::kv::paged::fused_qknorm_rope_kvwrite;
use crate::lm_head::WeightQuant;
use crate::lm_head::{
    dispatch_dense_gate_up_swiglu_nvfp4, dispatch_linear_f16, dispatch_linear_residual,
    dispatch_qkv_nvfp4, dispatch_qkv_nvfp4_arena,
};
use crate::qwen3_dense::loader::{stage_embed_rows, DenseLoaded};
use crate::EngineError;

impl DenseLoaded {
    pub(crate) fn runtime_info(&self) -> ModelRuntimeInfo {
        let has_nvfp4 = self.layers.iter().any(|lw| {
            lw.qkv_quant == WeightQuant::Nvfp4G16
                || lw.o_quant == WeightQuant::Nvfp4G16
                || lw.gate_up_quant == WeightQuant::Nvfp4G16
                || lw.down_quant == WeightQuant::Nvfp4G16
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
            vram_used_bytes: self.vram_used_bytes + self.aux.vram_bytes(),
            vram_cap_bytes: 0,
            dflash2_enabled: false,
        }
    }

    pub(crate) fn forward_chunk(
        &mut self,
        toks: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
        capture_aux: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.forward_chunk_slot(0, toks, pos_start, compute_last, want_logits, capture_aux)
    }

    pub(crate) fn forward_chunk_slot(
        &mut self,
        slot: usize,
        toks: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
        capture_aux: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let m = toks.len();
        if m == 0 || m > self.prefill_chunk_m || pos_start + m > self.max_ctx {
            return Err(EngineError::Runtime(format!(
                "qwen3_dense forward_chunk invalid m={m}, pos={pos_start}"
            )));
        }
        let hidden = self.cfg.hidden_size as usize;
        let embed_bytes = stage_embed_rows(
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
            embed_bytes,
            None,
            &[],
        )?;
        self.run_layers_slot(slot, m, pos_start, capture_aux)?;
        if !compute_last {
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
        self.lm_head
            .forward_last_token(&self.catalog, list, self.ws.d_norm.addr, want_logits)
    }

    pub(crate) fn run_layers(
        &mut self,
        m: usize,
        pos_start: usize,
        capture_aux: bool,
    ) -> Result<(), EngineError> {
        self.run_layers_slot(0, m, pos_start, capture_aux)
    }

    pub(crate) fn run_layers_slot(
        &mut self,
        slot: usize,
        m: usize,
        pos_start: usize,
        capture_aux: bool,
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
        let (pt_addr, is_q4) = (self.kv.page_table_addr_slot(slot), self.kv.is_q4());
        let list = self.runtime.compute()?;

        for (l, lw) in self.layers.iter().enumerate() {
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
            if capture_aux {
                self.aux
                    .capture_layer(&self.catalog, list, l, self.ws.d_residual.addr, m_i32)?;
            }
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
            let kv_l = self.kv.layer(l)?;
            fused_qknorm_rope_kvwrite(
                &self.catalog,
                list,
                self.ws.d_qkv.addr,
                lw.q_norm.opt_addr(),
                lw.k_norm.opt_addr(),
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
                is_q4,
            )?;
            if m <= 8 {
                xedeek_l0::AttnKernels::new(&self.catalog).gqa_flash_decoding(
                    list,
                    self.ws.d_q_rot.addr,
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
                    0,
                    is_q4,
                    None,
                    &[],
                )?;
            } else {
                xedeek_l0::AttnKernels::new(&self.catalog).gqa_xmx_prefill_128(
                    list,
                    self.ws.d_q_rot.addr,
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
                    is_q4,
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
                false,
            )?;
            off += take;
        }
        Ok(out)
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
                "qwen3_dense verify_batch invalid m={m}, pos={pos_start}"
            )));
        }
        let hidden = self.cfg.hidden_size as usize;
        if capture_aux && !aux_layer_ids.is_empty() {
            let ctx = self.runtime.context().clone();
            self.aux.ensure_allocated(
                &ctx,
                MAX_VERIFY_M,
                aux_layer_ids,
                hidden,
                self.layers.len() + 1,
            )?;
        }
        let embed_bytes = stage_embed_rows(
            &self.embed_tokens_f16,
            self.cfg.vocab_size,
            hidden,
            tokens,
            &mut self.ws.h_embed_stage,
        )?;
        let list = self.runtime.compute()?;
        self.kv.ensure_tokens(list, pos_start + m)?;
        self.ws.d_residual.copy_h2d(
            &mut self.ws_arena,
            list,
            &self.ws.h_embed_stage,
            0,
            embed_bytes,
            None,
            &[],
        )?;
        self.run_layers(m, pos_start, capture_aux && !aux_layer_ids.is_empty())?;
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
        Ok(self.aux.addr())
    }

    /// Executes one batched `M = B` decode step across `B` independent active sequence slots,
    /// amortizing all weight-bound projections once via XMX `dpas` and dispatching single-sequence
    /// RoPE+KVWrite and GQA decode attention per slot via async `ImmediateList` pointer offsets.
    pub(crate) fn forward_batch_decode(
        &mut self,
        slots: &[usize],
        tokens: &[i32],
        positions: &[usize],
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        let b = slots.len();
        if b == 0 || b > MAX_VERIFY_M || tokens.len() != b || positions.len() != b {
            return Err(EngineError::Runtime(format!(
                "qwen3_dense forward_batch_decode invalid batch b={b} (tokens={}, positions={})",
                tokens.len(),
                positions.len(),
            )));
        }
        for i in 0..b {
            if slots[i] >= self.kv.max_slots() || positions[i] >= self.max_ctx {
                return Err(EngineError::Runtime(format!(
                    "qwen3_dense forward_batch_decode out of bounds slot={} pos={}",
                    slots[i], positions[i],
                )));
            }
        }
        let hidden = self.cfg.hidden_size as usize;
        let embed_bytes = stage_embed_rows(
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
            embed_bytes,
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
        let (q_dim_usize, kv_dim_usize, qkv_dim_usize) = (
            self.cfg.q_dim() as usize,
            self.cfg.kv_dim() as usize,
            self.cfg.qkv_dim() as usize,
        );
        let (q_dim, kv_dim, qkv_dim, eps, is_q4) = (
            q_dim_usize as i32,
            kv_dim_usize as i32,
            qkv_dim_usize as i32,
            self.cfg.rms_norm_eps,
            self.kv.is_q4(),
        );
        let (cos_addr, sin_addr) = (
            self.ws.d_rope_cos.device_addr(),
            self.ws.d_rope_sin.device_addr(),
        );

        for (l, lw) in self.layers.iter().enumerate() {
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
            let kv_l = self.kv.layer(l)?;
            for i in 0..b {
                let pt_addr = self.kv.page_table_addr_slot(slots[i]);
                let qkv_row = self.ws.d_qkv.offset_bytes(i * qkv_dim_usize * 2).addr;
                let q_rot_row = self.ws.d_q_rot.offset_bytes(i * q_dim_usize * 2).addr;
                let attn_out_row = self.ws.d_attn_out.offset_bytes(i * q_dim_usize * 2).addr;
                let pos_i32 = positions[i] as i32;
                fused_qknorm_rope_kvwrite(
                    &self.catalog,
                    list,
                    qkv_row,
                    lw.q_norm.opt_addr(),
                    lw.k_norm.opt_addr(),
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
                    is_q4,
                )?;
                xedeek_l0::AttnKernels::new(&self.catalog).gqa_flash_decoding(
                    list,
                    q_rot_row,
                    kv_l.k_pages_addr(),
                    kv_l.k_scales_addr(),
                    kv_l.v_pages_addr(),
                    kv_l.v_scales_addr(),
                    pt_addr,
                    attn_out_row,
                    1,
                    pos_i32,
                    None,
                    n_heads,
                    n_kv,
                    0,
                    is_q4,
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

    pub(crate) fn kv_l2_stats(&self) -> (usize, usize, u64) {
        self.kv.l2_stats()
    }

    pub(crate) fn enter_idle(&mut self) -> Result<(), EngineError> {
        self.runtime.enter_idle().map_err(EngineError::from)
    }

    pub(crate) fn reset_kv(&mut self) {
        self.kv.reset();
    }

    pub(crate) fn reset_kv_slot(&mut self, slot: usize) {
        self.kv.reset_slot(slot);
    }

    pub(crate) fn clear_prefix_cache(&mut self) {
        self.kv.clear_l2();
    }

    pub(crate) fn max_batch_size(&self) -> usize {
        self.kv.max_slots()
    }

    pub(crate) fn can_fit_slot(&self, slot: usize, total_tokens: usize) -> bool {
        self.kv.can_fit_tokens_slot(slot, total_tokens)
    }

    pub(crate) fn try_restore_prefix_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
    ) -> Result<PrefixRestore, EngineError> {
        let t0 = Instant::now();
        let cap = max_restore_tokens.min(prompt_ids.len().saturating_sub(1));
        let pages = self.kv.match_l2_prefix(prompt_ids, cap);
        if pages.is_empty() {
            return Ok(PrefixRestore::default());
        }
        let list = self.runtime.compute()?;
        let cached = self.kv.restore_l2_pages_slot(slot, list, &pages)?;
        Ok(PrefixRestore {
            cache_tier: 2,
            cached_tokens: cached,
            restore_ms: t0.elapsed().as_secs_f64() * 1000.0,
            exact_next_token: None,
        })
    }

    pub(crate) fn save_prefix_checkpoint_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
    ) -> Result<(), EngineError> {
        let list = self.runtime.compute()?;
        self.kv.save_l2_pages_slot(slot, list, tokens)?;
        Ok(())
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
        self.last_verify_m = n_valid;
        Ok(())
    }

    pub(crate) fn load_dflash2(
        &mut self,
        draft_path: &Path,
        target_hf_dir: &Path,
    ) -> Result<DFlash2Runner, EngineError> {
        let ctx = self.runtime.context().clone();
        let lm_dtype = self.lm_head.dtype();
        let list = self.runtime.compute()?;
        let dflash2 = DFlash2Runner::load_with_ctx_and_target(
            &ctx,
            list,
            draft_path,
            Some((target_hf_dir, lm_dtype)),
            self.max_ctx,
        )?;
        if dflash2.config().hidden_size != self.cfg.hidden_size {
            return Err(EngineError::Runtime(
                "DFlash2 hidden_size mismatch with Target".into(),
            ));
        }
        Ok(dflash2)
    }
}

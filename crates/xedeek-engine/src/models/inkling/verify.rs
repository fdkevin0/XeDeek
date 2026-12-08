//! 0-ULP batched `M=1..=8` speculative verification, local SWA KV snapshot/restore,
//! and dynamic MoE top-p telemetry for real `Inkling-2-Mini`.

use xedeek_l0::SwaAttnParams;

use crate::causal_target::ExpertQuant;
use crate::dflash2::kernels::moe_build_batch_hot_meta_dev;
use crate::flash_next::moe_packs::{
    moe_meta_addrs, DEV_HOT_META_GROUP_CNT_OFF, DEV_HOT_META_GROUP_PAIRS_OFF,
    DEV_HOT_META_GROUP_SLOTS_OFF, DEV_HOT_META_GROUP_TOKS_OFF, DEV_HOT_META_GROUP_WTS_OFF,
    DEV_HOT_META_TOK_CNT_OFF, DEV_HOT_META_TOK_PAIRS_OFF, MAX_ROUTED_EXPERTS_CAP,
};
use crate::flash_next::prep::budget::MAX_VERIFY_M;
use crate::flash_next::runtime_ops::pinned_addr;
use crate::lm_head::{dispatch_linear_f16, dispatch_moe_dn_grouped, dispatch_moe_gu_grouped};
use crate::EngineError;

use super::forward::{copy_tap_to_dspark, copy_ws_d2d, pre_attn_stream_cfg, tap_slot_for_visit};
use super::kernels::{
    inkling_attn_prep_store_q8, inkling_controller_v2, inkling_depth_norm,
    inkling_f16_softcap_argmax, inkling_moe_router_topk, inkling_sconv_res_batched,
    AttnPrepStoreQ8Args, ControllerV2Args, DepthNormArgs, INKLING_CROSS_PASS_RANK,
};
use super::state::{
    InklingRunner, INKLING_BATCH_M, INKLING_MAX_MOE_GROUPS, INKLING_UNPADDED_VOCAB,
};

/// Output mode for [`InklingRunner::run_batch_forward`].
#[derive(Clone, Copy)]
pub(crate) enum BatchLmMode {
    /// Intermediate prefill chunk: skip LM head and argmax.
    Skip,
    /// Final prefill chunk: evaluate LM head + argmax on the last token only (`d_out_token`).
    LastOnly { write_logits_f32: bool },
    /// Speculative verify (`M <= MAX_VERIFY_M`): evaluate LM head + argmax on all `M` tokens.
    VerifyAll,
}

impl InklingRunner {
    /// Configures dynamic top-p MoE truncation (`top_p = 1.0, min_k = 8` is fixed top-8).
    pub fn set_moe_top_p(&mut self, top_p: f32, min_k: usize) {
        self.moe_top_p = top_p.clamp(0.01, 1.0);
        self.moe_min_k = min_k.clamp(1, self.cfg.num_experts_per_tok as usize);
    }

    /// Resets the device dynamic-k accumulator and call counter.
    pub fn reset_moe_k_eff_stats(&mut self) -> Result<(), EngineError> {
        let list = self.runtime.compute()?;
        let ke = self.ws.d_moe_k_eff_accum;
        let buf = self.workspace_arena.slab_mut(ke.alloc.slab_idx)?;
        list.fill_zero_at(buf, ke.alloc.offset + ke.inner_off, 4, None, &[])?;
        list.synchronize()?;
        self.moe_k_eff_calls = 0;
        Ok(())
    }

    /// Returns the mean effective active experts per MoE call since last reset.
    pub fn read_mean_moe_k_eff(&mut self) -> Result<f64, EngineError> {
        let top_k = self.cfg.num_experts_per_tok as usize;
        if self.moe_top_p >= 1.0 || self.moe_min_k >= top_k || self.moe_k_eff_calls == 0 {
            return Ok(top_k as f64);
        }
        let list = self.runtime.compute()?;
        self.ws.d_moe_k_eff_accum.copy_d2h(
            &self.workspace_arena,
            list,
            &mut self.h_io_buf,
            20,
            4,
            None,
            &[],
        )?;
        list.synchronize()?;
        let total = i32::from_le_bytes(
            self.h_io_buf.as_bytes()[20..24]
                .try_into()
                .map_err(|_| EngineError::Runtime("bad k_eff bytes".into()))?,
        );
        Ok(f64::from(total) / (self.moe_k_eff_calls as f64))
    }

    fn snapshot_swa_kv(&mut self, pos_start: usize, m: usize) -> Result<(), EngineError> {
        let swa = self.cfg.swa_window_size as usize;
        self.swa_snapshot_pos_start = -1;
        self.swa_snapshot_m = 0;
        if m <= 1
            || swa == 0
            || self.num_local_visits == 0
            || self.ws.d_swa_kv_backup.addr == 0
            || pos_start + m <= swa
        {
            return Ok(());
        }
        let data_slot_bytes = self.cfg.kv_dim() as usize;
        let scale_slot_bytes = (self.cfg.num_key_value_heads as usize) * 4;
        let slot_bytes = data_slot_bytes + scale_slot_bytes;
        let visit_stride = (MAX_VERIFY_M - 1) * 2 * slot_bytes;
        let list = self.runtime.compute()?;
        let bk_base = self.ws.d_swa_kv_backup;
        let dst_slab = self.workspace_arena.slab_mut(bk_base.alloc.slab_idx)?;

        let mut loc_idx = 0usize;
        for v in &self.visits {
            if v.is_global {
                continue;
            }
            let k_slab = self.kv_arena.slab(v.k_cache.alloc.slab_idx)?;
            let ks_slab = self.kv_arena.slab(v.k_scales.alloc.slab_idx)?;
            let v_slab = self.kv_arena.slab(v.v_cache.alloc.slab_idx)?;
            let vs_slab = self.kv_arena.slab(v.v_scales.alloc.slab_idx)?;
            for j in 0..(m - 1) {
                let slot = (pos_start + 1 + j) % swa;
                let dst_off = bk_base.alloc.offset
                    + bk_base.inner_off
                    + loc_idx * visit_stride
                    + j * 2 * slot_bytes;
                list.copy_d2d_at(
                    dst_slab,
                    dst_off,
                    k_slab,
                    v.k_cache.alloc.offset + v.k_cache.inner_off + slot * data_slot_bytes,
                    data_slot_bytes,
                    None,
                    &[],
                )?;
                list.copy_d2d_at(
                    dst_slab,
                    dst_off + data_slot_bytes,
                    ks_slab,
                    v.k_scales.alloc.offset + v.k_scales.inner_off + slot * scale_slot_bytes,
                    scale_slot_bytes,
                    None,
                    &[],
                )?;
                list.copy_d2d_at(
                    dst_slab,
                    dst_off + slot_bytes,
                    v_slab,
                    v.v_cache.alloc.offset + v.v_cache.inner_off + slot * data_slot_bytes,
                    data_slot_bytes,
                    None,
                    &[],
                )?;
                list.copy_d2d_at(
                    dst_slab,
                    dst_off + slot_bytes + data_slot_bytes,
                    vs_slab,
                    v.v_scales.alloc.offset + v.v_scales.inner_off + slot * scale_slot_bytes,
                    scale_slot_bytes,
                    None,
                    &[],
                )?;
            }
            loc_idx += 1;
        }
        self.swa_snapshot_pos_start = (pos_start + 1) as i32;
        self.swa_snapshot_m = m - 1;
        Ok(())
    }

    /// Restores `count` rejected local SWA KV slots starting at `reject_pos_start`.
    pub fn restore_swa_kv(
        &mut self,
        reject_pos_start: usize,
        count: usize,
    ) -> Result<(), EngineError> {
        let swa = self.cfg.swa_window_size as usize;
        if count == 0
            || self.swa_snapshot_pos_start < 0
            || self.swa_snapshot_m == 0
            || swa == 0
            || self.ws.d_swa_kv_backup.addr == 0
        {
            self.swa_snapshot_pos_start = -1;
            self.swa_snapshot_m = 0;
            return Ok(());
        }
        let offset = (reject_pos_start as i32) - self.swa_snapshot_pos_start;
        if offset < 0 || ((offset as usize) + count) > self.swa_snapshot_m {
            self.swa_snapshot_pos_start = -1;
            self.swa_snapshot_m = 0;
            return Ok(());
        }
        let data_slot_bytes = self.cfg.kv_dim() as usize;
        let scale_slot_bytes = (self.cfg.num_key_value_heads as usize) * 4;
        let slot_bytes = data_slot_bytes + scale_slot_bytes;
        let visit_stride = (MAX_VERIFY_M - 1) * 2 * slot_bytes;
        let list = self.runtime.compute()?;
        let bk_base = self.ws.d_swa_kv_backup;
        let src_slab = self.workspace_arena.slab(bk_base.alloc.slab_idx)?;

        let mut loc_idx = 0usize;
        for v in &self.visits {
            if v.is_global {
                continue;
            }
            for r in 0..count {
                let j = (offset as usize) + r;
                let slot = (reject_pos_start + r) % swa;
                let src_off = bk_base.alloc.offset
                    + bk_base.inner_off
                    + loc_idx * visit_stride
                    + j * 2 * slot_bytes;
                let k_slab = self.kv_arena.slab_mut(v.k_cache.alloc.slab_idx)?;
                list.copy_d2d_at(
                    k_slab,
                    v.k_cache.alloc.offset + v.k_cache.inner_off + slot * data_slot_bytes,
                    src_slab,
                    src_off,
                    data_slot_bytes,
                    None,
                    &[],
                )?;
                let ks_slab = self.kv_arena.slab_mut(v.k_scales.alloc.slab_idx)?;
                list.copy_d2d_at(
                    ks_slab,
                    v.k_scales.alloc.offset + v.k_scales.inner_off + slot * scale_slot_bytes,
                    src_slab,
                    src_off + data_slot_bytes,
                    scale_slot_bytes,
                    None,
                    &[],
                )?;
                let v_slab = self.kv_arena.slab_mut(v.v_cache.alloc.slab_idx)?;
                list.copy_d2d_at(
                    v_slab,
                    v.v_cache.alloc.offset + v.v_cache.inner_off + slot * data_slot_bytes,
                    src_slab,
                    src_off + slot_bytes,
                    data_slot_bytes,
                    None,
                    &[],
                )?;
                let vs_slab = self.kv_arena.slab_mut(v.v_scales.alloc.slab_idx)?;
                list.copy_d2d_at(
                    vs_slab,
                    v.v_scales.alloc.offset + v.v_scales.inner_off + slot * scale_slot_bytes,
                    src_slab,
                    src_off + slot_bytes + data_slot_bytes,
                    scale_slot_bytes,
                    None,
                    &[],
                )?;
            }
            loc_idx += 1;
        }
        self.swa_snapshot_pos_start = -1;
        self.swa_snapshot_m = 0;
        Ok(())
    }

    /// Processes `prompt_ids` via chunked batched prefill (`M <= 256`) starting at `pos_start`,
    /// skipping the LM head on all prompt tokens except the final token.
    pub fn prefill_tokens(
        &mut self,
        prompt_ids: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        if prompt_ids.is_empty() {
            return Err(EngineError::Runtime(
                "InklingRunner::prefill requires non-empty prompt".into(),
            ));
        }
        if pos_start == 0 {
            self.reset_state()?;
        }
        let n = prompt_ids.len();
        let mut off = 0usize;
        while off < n {
            let chunk_len = (n - off).min(INKLING_BATCH_M);
            let is_last = off + chunk_len == n;
            if chunk_len == 1 {
                self.step_token_async(
                    prompt_ids[off],
                    pos_start + off,
                    is_last && compute_last,
                    is_last && compute_last && want_logits,
                )?;
            } else {
                let lm_mode = if is_last && compute_last {
                    BatchLmMode::LastOnly {
                        write_logits_f32: want_logits,
                    }
                } else {
                    BatchLmMode::Skip
                };
                self.run_batch_forward(
                    &prompt_ids[off..off + chunk_len],
                    pos_start + off,
                    lm_mode,
                )?;
            }
            if !is_last {
                self.runtime.compute()?.synchronize()?;
            }
            off += chunk_len;
        }
        if !compute_last {
            self.runtime.compute()?.synchronize()?;
            return Ok((0, None));
        }
        self.read_step_output(want_logits)
    }

    /// Runs 0-ULP batched verification of `1 <= tokens.len() <= 8` starting at `pos_start`.
    pub fn verify_batch(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        out_tokens: &mut [i32],
    ) -> Result<(), EngineError> {
        let m = tokens.len();
        if m == 0 || m > MAX_VERIFY_M || out_tokens.len() < m || pos_start + m > self.max_ctx {
            return Err(EngineError::Runtime(format!(
                "InklingRunner::verify_batch invalid m={m}, pos_start={pos_start}"
            )));
        }
        if m == 1 {
            let (tok, _) = self.decode_one_token(tokens[0], pos_start, false)?;
            out_tokens[0] = tok;
            return Ok(());
        }
        self.snapshot_swa_kv(pos_start, m)?;
        self.run_batch_forward(tokens, pos_start, BatchLmMode::VerifyAll)?;
        let out_off = INKLING_BATCH_M * 4;
        let list = self.runtime.compute()?;
        self.ws.d_v_out_tokens.copy_d2h(
            &self.workspace_arena,
            list,
            &mut self.h_verify_io,
            out_off,
            m * 4,
            None,
            &[],
        )?;
        list.synchronize()?;
        for (i, c) in self.h_verify_io.as_bytes()[out_off..out_off + m * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
        {
            out_tokens[i] = i32::from_le_bytes(*c);
        }
        Ok(())
    }

    /// Runs a batched forward pass of `2 <= tokens.len() <= INKLING_BATCH_M` starting at `pos_start`.
    ///
    /// Used by both `verify_batch` (`M <= 8`) and chunked `prefill_tokens` (`M <= 64`).
    pub(crate) fn run_batch_forward(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        lm_mode: BatchLmMode,
    ) -> Result<(), EngineError> {
        let m = tokens.len();
        if !(2..=INKLING_BATCH_M).contains(&m) || pos_start + m > self.max_ctx {
            return Err(EngineError::Runtime(format!(
                "InklingRunner::run_batch_forward invalid m={m}, pos_start={pos_start}"
            )));
        }

        let hidden = self.cfg.hidden_size as usize;
        let h_i32 = hidden as i32;
        let n_heads = self.cfg.num_attention_heads as i32;
        let n_kv = self.cfg.num_key_value_heads as i32;
        let head_dim = self.cfg.head_dim as i32;
        let q_dim = self.cfg.q_dim() as i32;
        let kv_dim = self.cfg.kv_dim() as i32;
        let swa_window = self.cfg.swa_window_size as i32;
        let num_experts = self.cfg.num_experts as i32;
        let top_k = self.cfg.num_experts_per_tok as i32;
        let moe_inter = self.cfg.moe_intermediate_size as i32;
        let active_vocab = self.cfg.active_lm_head_vocab as i32;
        let argmax_vocab = active_vocab.min(INKLING_UNPADDED_VOCAB as i32);
        let loop_start = self.cfg.loop_start_layer as usize;
        let loop_end = self.cfg.loop_end_layer as usize;
        let block_layers = self.attnres_block_size.max(1);
        let eps = self.cfg.rms_norm_eps;
        let m_i32 = m as i32;
        let m_hidden_bytes = m * hidden * 2;
        let rank = INKLING_CROSS_PASS_RANK as usize;
        let track_keff = self.moe_top_p < 1.0 && self.moe_min_k < (top_k as usize);
        let capture_taps = self.dspark.as_ref().is_some_and(|d| d.capture_taps);

        for (i, &tok) in tokens.iter().enumerate() {
            self.h_verify_io.as_bytes_mut()[i * 4..(i + 1) * 4].copy_from_slice(&tok.to_le_bytes());
        }
        let list = self.runtime.compute()?;
        self.ws.d_v_tokens.copy_h2d(
            &mut self.workspace_arena,
            list,
            &self.h_verify_io,
            0,
            m * 4,
            None,
            &[],
        )?;
        xedeek_l0::MiscKernels::new(&self.catalog).embed_lookup(
            list,
            pinned_addr(&self.h_embed_tokens),
            self.ws.d_v_tokens.addr,
            self.ws.d_v_norm.addr,
            m_i32,
            h_i32,
            None,
            &[],
        )?;
        xedeek_l0::MiscKernels::new(&self.catalog).rmsnorm(
            list,
            self.ws.d_v_norm.addr,
            self.d_embed_norm.addr,
            self.ws.d_v_residual.addr,
            m_i32,
            h_i32,
            eps,
            None,
            &[],
        )?;

        let (mut block_count, mut has_prior) = (0usize, false);

        for visit_idx in 0..self.visits.len() {
            let phys_l = self.visits[visit_idx].phys_layer;
            let pass_idx = self.visits[visit_idx].pass_idx;
            let is_global = self.visits[visit_idx].is_global;
            let max_kv_slots = self.visits[visit_idx].max_kv_slots;
            let k_cache = self.visits[visit_idx].k_cache;
            let k_scales = self.visits[visit_idx].k_scales;
            let v_cache = self.visits[visit_idx].v_cache;
            let v_scales = self.visits[visit_idx].v_scales;
            let sconv_ring = self.visits[visit_idx].sconv_ring;
            let mlp_sconv_ring = self.visits[visit_idx].mlp_sconv_ring;
            let k_sconv_ring = self.visits[visit_idx].k_sconv_ring;
            let v_sconv_ring = self.visits[visit_idx].v_sconv_ring;
            let lw = &self.layers[phys_l];
            let is_loop = phys_l >= loop_start && phys_l < loop_end;

            if is_loop && phys_l == loop_start {
                if pass_idx == 0 {
                    copy_ws_d2d(
                        &mut self.workspace_arena,
                        list,
                        self.ws.d_v_prelude,
                        self.ws.d_v_residual,
                        m_hidden_bytes,
                    )?;
                } else {
                    let src_saved = self.ws.d_v_block_states.offset_bytes(2 * m_hidden_bytes);
                    copy_ws_d2d(
                        &mut self.workspace_arena,
                        list,
                        self.ws.d_v_saved,
                        src_saved,
                        m_hidden_bytes,
                    )?;
                    inkling_depth_norm(
                        &self.catalog,
                        list,
                        &DepthNormArgs {
                            x: self.ws.d_v_residual.addr,
                            blocks: None,
                            n_blocks: 0,
                            queries: None,
                            norm0: None,
                            norm1: None,
                            norm2: None,
                            out0: Some(self.ws.d_v_prior_last.addr),
                            out1: None,
                            out2: None,
                            partial_out: None,
                            n_out: 1,
                            hidden: h_i32,
                            eps,
                            batch_m: m_i32,
                        },
                    )?;
                    copy_ws_d2d(
                        &mut self.workspace_arena,
                        list,
                        self.ws.d_v_residual,
                        self.ws.d_v_prelude,
                        m_hidden_bytes,
                    )?;
                    block_count = 1;
                    has_prior = true;
                }
            }

            let use_prior = is_loop && has_prior;
            let distinct_inputs = is_global || use_prior;
            let is_boundary = phys_l.is_multiple_of(block_layers);
            let partial_out = is_boundary.then(|| {
                self.ws
                    .d_v_block_states
                    .offset_bytes(block_count * m_hidden_bytes)
                    .addr
            });
            let stream = pre_attn_stream_cfg(
                lw,
                is_global,
                use_prior,
                self.ws.d_v_attn_in_0,
                self.ws.d_v_attn_in_1,
                self.ws.d_v_attn_in_2,
                self.ws.d_v_conv_out,
            );

            inkling_depth_norm(
                &self.catalog,
                list,
                &DepthNormArgs {
                    x: self.ws.d_v_residual.addr,
                    blocks: Some(self.ws.d_v_block_states.addr),
                    n_blocks: block_count as i32,
                    queries: (phys_l > 0).then_some(lw.attnres_q.addr),
                    norm0: stream.norm0,
                    norm1: stream.norm1,
                    norm2: stream.norm2,
                    out0: stream.out0,
                    out1: stream.out1,
                    out2: stream.out2,
                    partial_out,
                    n_out: stream.n_out,
                    hidden: h_i32,
                    eps,
                    batch_m: m_i32,
                },
            )?;

            if use_prior {
                let loc = phys_l - loop_start;
                let (x0, x1, x2) = if is_global {
                    (
                        self.ws.d_v_attn_in_0.addr,
                        self.ws.d_v_attn_in_1.addr,
                        self.ws.d_v_attn_in_2.addr,
                    )
                } else {
                    (
                        self.ws.d_v_conv_out.addr,
                        self.ws.d_v_conv_out.addr,
                        self.ws.d_v_conv_out.addr,
                    )
                };
                inkling_controller_v2(
                    &self.catalog,
                    list,
                    &ControllerV2Args {
                        x0,
                        x1: Some(x1),
                        x2: Some(x2),
                        saved: self.ws.d_v_saved.addr,
                        prior_last: self.ws.d_v_prior_last.addr,
                        cp_q0: self.d_cross_pass_q.offset_bytes(2 * loc * hidden * 4).addr,
                        cp_q1: Some(
                            self.d_cross_pass_kv_q
                                .offset_bytes(2 * loc * hidden * 4)
                                .addr,
                        ),
                        cp_q2: Some(
                            self.d_cross_pass_kv_q
                                .offset_bytes((2 * loc + 1) * hidden * 4)
                                .addr,
                        ),
                        w_down: lw.ctrl_w_down.addr,
                        w_up_forget: lw.ctrl_w_up_forget.addr,
                        w_up_gain: lw.ctrl_w_up_gain.addr,
                        norm0: lw.attn_norm.addr,
                        norm1: Some(if is_global {
                            lw.k_in_norm.addr
                        } else {
                            lw.attn_norm.addr
                        }),
                        norm2: Some(if is_global {
                            lw.v_in_norm.addr
                        } else {
                            lw.attn_norm.addr
                        }),
                        out0: self.ws.d_v_attn_in_0.addr,
                        out1: Some(self.ws.d_v_attn_in_1.addr),
                        out2: Some(self.ws.d_v_attn_in_2.addr),
                        msg_scratch: self.ws.d_v_ctrl_msg.addr,
                        cat_scratch: self.ws.d_v_ctrl_cat.addr,
                        d_scratch: self.ws.d_v_ctrl_d.addr,
                        n_streams: 3,
                        hidden: h_i32,
                        eps,
                        batch_m: m_i32,
                    },
                )?;
            }

            let in_q = self.ws.d_v_attn_in_0.addr;
            let in_k = if distinct_inputs {
                self.ws.d_v_attn_in_1.addr
            } else {
                in_q
            };
            let in_v = if distinct_inputs {
                self.ws.d_v_attn_in_2.addr
            } else {
                in_q
            };
            dispatch_linear_f16(
                &self.catalog,
                list,
                lw.qkv_quant,
                in_q,
                lw.qkv_w.addr,
                lw.qkv_s.addr,
                lw.qkv_gs,
                self.ws.d_v_qrgs.addr,
                m_i32,
                lw.qrgs_rows,
                h_i32,
            )?;
            dispatch_linear_f16(
                &self.catalog,
                list,
                lw.wk_quant,
                in_k,
                lw.wk_w.addr,
                lw.wk_s.addr,
                lw.wk_gs,
                self.ws.d_v_k_proj.addr,
                m_i32,
                kv_dim,
                h_i32,
            )?;
            dispatch_linear_f16(
                &self.catalog,
                list,
                lw.wv_quant,
                in_v,
                lw.wv_w.addr,
                lw.wv_s.addr,
                lw.wv_gs,
                self.ws.d_v_v_proj.addr,
                m_i32,
                kv_dim,
                h_i32,
            )?;

            let d_rel = if lw.d_rel_proj > 0 { lw.d_rel_proj } else { 16 };
            for i in 0..m {
                inkling_attn_prep_store_q8(
                    &self.catalog,
                    list,
                    &AttnPrepStoreQ8Args {
                        qrgs: self
                            .ws
                            .d_v_qrgs
                            .offset_bytes(i * (lw.qrgs_rows as usize) * 2)
                            .addr,
                        k_proj: self
                            .ws
                            .d_v_k_proj
                            .offset_bytes(i * (kv_dim as usize) * 2)
                            .addr,
                        v_proj: self
                            .ws
                            .d_v_v_proj
                            .offset_bytes(i * (kv_dim as usize) * 2)
                            .addr,
                        in_k: is_global.then_some(in_k + (i * hidden * 2) as u64),
                        in_v: is_global.then_some(in_v + (i * hidden * 2) as u64),
                        k_sconv_w: lw.k_sconv_w.addr,
                        v_sconv_w: lw.v_sconv_w.addr,
                        k_sconv_proj: is_global.then_some(lw.k_sconv_proj.addr),
                        v_sconv_proj: is_global.then_some(lw.v_sconv_proj.addr),
                        k_ring: k_sconv_ring.addr,
                        v_ring: v_sconv_ring.addr,
                        q_clip_scale: lw.q_clip_scale.addr,
                        rel_clip_scale: lw.rel_clip_scale.addr,
                        k_cache: k_cache.addr,
                        k_scales: k_scales.addr,
                        v_cache: v_cache.addr,
                        v_scales: v_scales.addr,
                        num_heads: n_heads,
                        num_kv_heads: n_kv,
                        head_dim,
                        d_rel,
                        hidden: h_i32,
                        max_kv_slots: max_kv_slots as i32,
                        is_global,
                        qk_clip: self.cfg.qk_clip,
                        rel_clip: self.cfg.rel_pos_clip,
                        eps,
                        pos_imm: (pos_start + i) as i32,
                        pos_dev: None,
                    },
                )?;
            }

            let r_dim = n_heads * d_rel;
            let vq = self.ws.d_v_qrgs.addr;
            let ap = SwaAttnParams {
                num_heads: n_heads,
                num_kv_heads: n_kv,
                head_dim,
                d_rel,
                swa_window: if is_global { 0 } else { swa_window },
                max_kv_slots: max_kv_slots as i32,
                kv_len: (pos_start + m) as i32,
                pos: pos_start as i32,
                qk_clip: 0.0,
                rel_clip: 0.0,
                log_scale_floor: 0.0,
                log_scale_alpha: 0.0,
                is_global,
                rel_extent: lw.rel_buckets,
            };
            xedeek_l0::LoopKernels::new(&self.catalog).swa_attn_verify_q8(
                list,
                vq,
                Some(vq + (q_dim * 2) as u64),
                Some(vq + ((q_dim + r_dim) * 2) as u64),
                k_cache.addr,
                k_scales.addr,
                v_cache.addr,
                v_scales.addr,
                None,
                lw.rel_bias.opt_addr(),
                None,
                Some(vq + ((q_dim + r_dim + q_dim) * 2) as u64),
                self.ws.d_v_attn_out.addr,
                &ap,
                m_i32,
                lw.qrgs_rows,
                lw.qrgs_rows,
                lw.qrgs_rows,
                lw.qrgs_rows,
                0,
                None,
                &[],
            )?;

            if is_boundary {
                block_count += 1;
            }
            let res_addr = (!is_boundary).then_some(self.ws.d_v_residual.addr);
            dispatch_linear_f16(
                &self.catalog,
                list,
                lw.o_quant,
                self.ws.d_v_attn_out.addr,
                lw.o_w.addr,
                lw.o_s.addr,
                lw.o_gs,
                self.ws.d_v_conv_out.addr,
                m_i32,
                h_i32,
                q_dim,
            )?;
            inkling_sconv_res_batched(
                &self.catalog,
                list,
                self.ws.d_v_conv_out.addr,
                lw.sconv_w_static.addr,
                sconv_ring.addr,
                res_addr,
                self.ws.d_v_res_post_attn.addr,
                h_i32,
                m_i32,
                pos_start as i32,
                None,
            )?;

            if use_prior {
                inkling_depth_norm(
                    &self.catalog,
                    list,
                    &DepthNormArgs {
                        x: self.ws.d_v_res_post_attn.addr,
                        blocks: Some(self.ws.d_v_block_states.addr),
                        n_blocks: block_count as i32,
                        queries: lw.mlp_query.opt_addr(),
                        norm0: None,
                        norm1: None,
                        norm2: None,
                        out0: Some(self.ws.d_v_conv_out.addr),
                        out1: None,
                        out2: None,
                        partial_out: None,
                        n_out: 1,
                        hidden: h_i32,
                        eps,
                        batch_m: m_i32,
                    },
                )?;
                let loc = phys_l - loop_start;
                inkling_controller_v2(
                    &self.catalog,
                    list,
                    &ControllerV2Args {
                        x0: self.ws.d_v_conv_out.addr,
                        x1: None,
                        x2: None,
                        saved: self.ws.d_v_saved.addr,
                        prior_last: self.ws.d_v_prior_last.addr,
                        cp_q0: self
                            .d_cross_pass_q
                            .offset_bytes((2 * loc + 1) * hidden * 4)
                            .addr,
                        cp_q1: None,
                        cp_q2: None,
                        w_down: lw
                            .ctrl_w_down
                            .offset_bytes(3 * rank * (2 * hidden) * 2)
                            .addr,
                        w_up_forget: lw.ctrl_w_up_forget.offset_bytes(3 * rank * hidden * 2).addr,
                        w_up_gain: lw.ctrl_w_up_gain.offset_bytes(3 * rank * hidden * 2).addr,
                        norm0: lw.mlp_norm.addr,
                        norm1: None,
                        norm2: None,
                        out0: self.ws.d_v_norm.addr,
                        out1: None,
                        out2: None,
                        msg_scratch: self.ws.d_v_ctrl_msg.addr,
                        cat_scratch: self.ws.d_v_ctrl_cat.addr,
                        d_scratch: self.ws.d_v_ctrl_d.addr,
                        n_streams: 1,
                        hidden: h_i32,
                        eps,
                        batch_m: m_i32,
                    },
                )?;
            } else {
                inkling_depth_norm(
                    &self.catalog,
                    list,
                    &DepthNormArgs {
                        x: self.ws.d_v_res_post_attn.addr,
                        blocks: Some(self.ws.d_v_block_states.addr),
                        n_blocks: block_count as i32,
                        queries: lw.mlp_query.opt_addr(),
                        norm0: Some(lw.mlp_norm.addr),
                        norm1: None,
                        norm2: None,
                        out0: Some(self.ws.d_v_norm.addr),
                        out1: None,
                        out2: None,
                        partial_out: None,
                        n_out: 1,
                        hidden: h_i32,
                        eps,
                        batch_m: m_i32,
                    },
                )?;
            }

            inkling_moe_router_topk(
                &self.catalog,
                list,
                self.ws.d_v_norm.addr,
                lw.router_w.addr,
                lw.router_bias.opt_addr(),
                self.ws.d_v_expert_ids.addr,
                self.ws.d_v_expert_weights.addr,
                num_experts,
                h_i32,
                top_k,
                self.cfg.route_scale,
                self.ws.d_v_router_logits.addr,
                m_i32,
                self.moe_top_p,
                self.moe_min_k as i32,
                track_keff.then_some(self.ws.d_moe_k_eff_accum.addr),
            )?;
            let gu_eq = ExpertQuant::from_tensor_dtype(lw.experts_gu_quant)?;
            let dn_eq = ExpertQuant::from_tensor_dtype(lw.experts_dn_quant)?;
            let (slots, cnt, tids, pids, wts, hcnt, hpids, num_groups, tok_pair_stride) =
                if m <= MAX_VERIFY_M {
                    let dm = self.ws.d_dev_hot_batch_meta.addr;
                    moe_build_batch_hot_meta_dev(
                        &self.catalog,
                        list,
                        self.ws.d_v_expert_ids.addr,
                        self.ws.d_v_expert_weights.addr,
                        None,
                        self.ws.d_slot_table_id.addr,
                        dm,
                        m_i32,
                        top_k,
                    )?;
                    (
                        dm + (DEV_HOT_META_GROUP_SLOTS_OFF as u64),
                        dm + (DEV_HOT_META_GROUP_CNT_OFF as u64),
                        dm + (DEV_HOT_META_GROUP_TOKS_OFF as u64),
                        dm + (DEV_HOT_META_GROUP_PAIRS_OFF as u64),
                        dm + (DEV_HOT_META_GROUP_WTS_OFF as u64),
                        dm + (DEV_HOT_META_TOK_CNT_OFF as u64),
                        dm + (DEV_HOT_META_TOK_PAIRS_OFF as u64),
                        m_i32 * top_k,
                        top_k,
                    )
                } else {
                    let max_groups = (m * (top_k as usize))
                        .min((num_experts as usize) + (m * (top_k as usize)) / 8)
                        .min(INKLING_MAX_MOE_GROUPS);
                    let addrs = moe_meta_addrs(
                        self.ws.d_prefill_moe_meta.addr,
                        INKLING_MAX_MOE_GROUPS,
                        INKLING_BATCH_M,
                    );
                    xedeek_l0::MoeKernels::new(&self.catalog).moe_build_prefill_hot_meta_dev(
                        list,
                        self.ws.d_v_expert_ids.addr,
                        self.ws.d_v_expert_weights.addr,
                        None,
                        self.ws.d_slot_table_id.addr,
                        addrs.slots,
                        addrs.cnt,
                        addrs.tids,
                        addrs.pids,
                        addrs.wts,
                        addrs.hcnt,
                        addrs.hpids,
                        m_i32,
                        num_experts,
                        top_k,
                        max_groups as i32,
                        None,
                        &[],
                    )?;
                    (
                        addrs.slots,
                        addrs.cnt,
                        addrs.tids,
                        addrs.pids,
                        addrs.wts,
                        addrs.hcnt,
                        addrs.hpids,
                        max_groups as i32,
                        MAX_ROUTED_EXPERTS_CAP as i32,
                    )
                };
            dispatch_moe_gu_grouped(
                &self.catalog,
                list,
                gu_eq,
                self.ws.d_v_norm.addr,
                lw.experts_gate_up_w.addr,
                lw.experts_gate_up_s.addr,
                lw.experts_gu_gs.addr,
                slots,
                cnt,
                tids,
                pids,
                self.ws.d_v_moe_mid.addr,
                num_groups,
                moe_inter,
                h_i32,
                self.cfg.swiglu_gate_cap,
                self.cfg.swiglu_up_cap,
            )?;
            dispatch_moe_dn_grouped(
                &self.catalog,
                list,
                dn_eq,
                self.ws.d_v_moe_mid.addr,
                lw.experts_down_w.addr,
                lw.experts_down_s.addr,
                lw.experts_dn_gs.addr,
                slots,
                cnt,
                pids,
                wts,
                hcnt,
                hpids,
                self.ws.d_v_moe_pair_out.addr,
                self.ws.d_v_conv_out.addr,
                m_i32,
                tok_pair_stride,
                num_groups,
                h_i32,
                moe_inter,
                None,
            )?;
            inkling_sconv_res_batched(
                &self.catalog,
                list,
                self.ws.d_v_conv_out.addr,
                lw.mlp_sconv_w.addr,
                mlp_sconv_ring.addr,
                Some(self.ws.d_v_res_post_attn.addr),
                self.ws.d_v_residual.addr,
                h_i32,
                m_i32,
                pos_start as i32,
                None,
            )?;

            if capture_taps {
                if let Some(slot) = tap_slot_for_visit(visit_idx) {
                    copy_tap_to_dspark(
                        &self.workspace_arena,
                        self.dspark.as_mut(),
                        list,
                        self.ws.d_v_residual,
                        slot,
                        m_hidden_bytes,
                    )?;
                }
            }
        }

        if track_keff {
            self.moe_k_eff_calls += (m * self.visits.len()) as u64;
        }
        if matches!(lm_mode, BatchLmMode::Skip) && !capture_taps {
            return Ok(());
        }
        inkling_depth_norm(
            &self.catalog,
            list,
            &DepthNormArgs {
                x: self.ws.d_v_residual.addr,
                blocks: Some(self.ws.d_v_block_states.addr),
                n_blocks: block_count as i32,
                queries: Some(self.d_output_query.addr),
                norm0: Some(self.d_final_norm.addr),
                norm1: None,
                norm2: None,
                out0: Some(self.ws.d_v_norm.addr),
                out1: None,
                out2: None,
                partial_out: None,
                n_out: 1,
                hidden: h_i32,
                eps,
                batch_m: m_i32,
            },
        )?;
        if capture_taps {
            copy_tap_to_dspark(
                &self.workspace_arena,
                self.dspark.as_mut(),
                list,
                self.ws.d_v_norm,
                3,
                m_hidden_bytes,
            )?;
            if !matches!(lm_mode, BatchLmMode::VerifyAll) {
                self.commit_dspark_ctx(m, INKLING_BATCH_M, pos_start)?;
            }
        }
        let list = self.runtime.compute()?;
        match lm_mode {
            BatchLmMode::Skip => Ok(()),
            BatchLmMode::LastOnly { write_logits_f32 } => {
                let last_norm = self.ws.d_v_norm.offset_bytes((m - 1) * hidden * 2).addr;
                dispatch_linear_f16(
                    &self.catalog,
                    list,
                    self.lm_head_quant,
                    last_norm,
                    self.d_lm_head_w.addr,
                    self.d_lm_head_s.addr,
                    self.lm_head_gs,
                    self.ws.d_logits_f16.addr,
                    1,
                    active_vocab,
                    h_i32,
                )?;
                inkling_f16_softcap_argmax(
                    &self.catalog,
                    list,
                    self.ws.d_logits_f16.addr,
                    write_logits_f32.then_some(self.ws.d_logits.addr),
                    self.ws.d_out_token.addr,
                    self.d_draft_vocab_map.opt_addr(),
                    self.ws.d_argmax_vals.addr,
                    self.ws.d_argmax_idxs.addr,
                    active_vocab,
                    argmax_vocab,
                    self.cfg.final_logit_softcap,
                )?;
                Ok(())
            }
            BatchLmMode::VerifyAll => {
                dispatch_linear_f16(
                    &self.catalog,
                    list,
                    self.lm_head_quant,
                    self.ws.d_v_norm.addr,
                    self.d_lm_head_w.addr,
                    self.d_lm_head_s.addr,
                    self.lm_head_gs,
                    self.ws.d_v_logits_f16.addr,
                    m_i32,
                    active_vocab,
                    h_i32,
                )?;
                for i in 0..m {
                    inkling_f16_softcap_argmax(
                        &self.catalog,
                        list,
                        self.ws
                            .d_v_logits_f16
                            .offset_bytes(i * (active_vocab as usize) * 2)
                            .addr,
                        None,
                        self.ws.d_v_out_tokens.offset_bytes(i * 4).addr,
                        self.d_draft_vocab_map.opt_addr(),
                        self.ws.d_argmax_vals.addr,
                        self.ws.d_argmax_idxs.addr,
                        active_vocab,
                        argmax_vocab,
                        self.cfg.final_logit_softcap,
                    )?;
                }
                Ok(())
            }
        }
    }
}

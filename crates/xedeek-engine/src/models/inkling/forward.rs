//! Unified `M=1` decode, chunked prefill (`M<=256`), 0-ULP speculative verification (`M<=8`),
//! local SWA KV snapshot/restore, and dynamic MoE top-p telemetry for `Inkling-2-Mini`.

use xedeek_core::TensorDType;
use xedeek_l0::{
    AttnPrepStoreQ8Args, ControllerV2Args, DepthNormArgs, DeviceArena, ImmediateList,
    InklingF16SoftcapArgmaxArgs, InklingMoeDownSconvResArgs, InklingMoeGateUpSwigluArgs,
    InklingMoeRouterTopkArgs, InklingOProjSconvResArgs, InklingQrgsKvW4a16Args,
    InklingSconvResBatchedArgs, LoopKernels, MoeKernels, SwaAttnParams, INKLING_CROSS_PASS_RANK,
    INKLING_SCONV_RING_SLOTS,
};

use crate::causal_target::{DevSlice, ExpertQuant, MAX_VERIFY_M};
use crate::flash_next::moe_packs::{
    moe_meta_addrs, DEV_HOT_META_GROUP_CNT_OFF, DEV_HOT_META_GROUP_PAIRS_OFF,
    DEV_HOT_META_GROUP_SLOTS_OFF, DEV_HOT_META_GROUP_TOKS_OFF, DEV_HOT_META_GROUP_WTS_OFF,
    DEV_HOT_META_TOK_CNT_OFF, DEV_HOT_META_TOK_PAIRS_OFF, MAX_ROUTED_EXPERTS_CAP,
};
use crate::flash_next::runtime_ops::pinned_addr;
use crate::linear_dispatch::{dispatch_moe_dn_grouped, dispatch_moe_gu_grouped, WeightQuant};
use crate::models::causal::rmsnorm_f16;
use crate::EngineError;

use super::state::{
    DsparkState, InklingLayerWeights, InklingRunner, INKLING_BATCH_M, INKLING_MAX_MOE_GROUPS,
    INKLING_UNPADDED_VOCAB,
};

const IO_OUT_OFF: usize = INKLING_BATCH_M * 4;
const IO_KEFF_OFF: usize = (INKLING_BATCH_M + MAX_VERIFY_M) * 4;

/// Output mode for [`InklingRunner::run_forward`].
#[derive(Clone, Copy)]
pub(crate) enum BatchLmMode {
    /// Intermediate prefill chunk: skip LM head and argmax.
    Skip,
    /// Single-token decode or final prefill chunk: LM head + argmax on last token (`d_out_tokens[0]`).
    LastOnly { write_logits_f32: bool },
    /// Speculative verify (`M <= MAX_VERIFY_M`): LM head + argmax on all `M` tokens.
    VerifyAll,
}

#[derive(Clone, Copy)]
struct VisitStepCtx {
    visit_idx: usize,
    m: usize,
    pos_start: usize,
}

#[derive(Clone, Copy)]
struct BatchMoeMeta {
    slots: u64,
    cnt: u64,
    tids: u64,
    pids: u64,
    wts: u64,
    hcnt: u64,
    hpids: u64,
    num_groups: i32,
    tok_pair_stride: i32,
}

impl InklingRunner {
    /// Resets all 48-visit SConv rings, MoE tracking, and optional DSpark context ring.
    pub fn reset_state(&mut self) -> Result<(), EngineError> {
        let h = self.cfg.hidden_size as usize;
        let kv = self.cfg.kv_dim() as usize;
        let (ring_bytes, kv_ring_bytes) = (
            INKLING_SCONV_RING_SLOTS * h * 2,
            INKLING_SCONV_RING_SLOTS * kv * 2,
        );
        let list = self.runtime.compute()?;
        for v in &self.visits {
            for (sl, len) in [
                (v.sconv_ring, ring_bytes),
                (v.mlp_sconv_ring, ring_bytes),
                (v.k_sconv_ring, kv_ring_bytes),
                (v.v_sconv_ring, kv_ring_bytes),
            ] {
                sl.fill_zero(&mut self.workspace_arena, list, len)?;
            }
        }
        self.ws
            .d_moe_k_eff_accum
            .fill_zero(&mut self.workspace_arena, list, 4)?;
        self.moe_k_eff_calls = 0;

        if let Some(ds) = self.dspark.as_mut() {
            ds.d_f_ring.fill_zero(&mut ds.ws_arena, list, 16 * h * 2)?;
        }
        list.synchronize()?;
        Ok(())
    }

    /// Configures dynamic top-p MoE truncation (`top_p = 1.0, min_k = 8` is fixed top-8).
    pub fn set_moe_top_p(&mut self, top_p: f32, min_k: usize) {
        self.moe_top_p = top_p.clamp(0.01, 1.0);
        self.moe_min_k = min_k.clamp(1, self.cfg.num_experts_per_tok as usize);
    }

    /// Resets the device dynamic-k accumulator and call counter.
    pub fn reset_moe_k_eff_stats(&mut self) -> Result<(), EngineError> {
        let list = self.runtime.compute()?;
        self.ws
            .d_moe_k_eff_accum
            .fill_zero(&mut self.workspace_arena, list, 4)?;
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
            IO_KEFF_OFF,
            4,
            None,
            &[],
        )?;
        list.synchronize()?;
        let total = i32::from_le_bytes(
            self.h_io_buf.as_bytes()[IO_KEFF_OFF..IO_KEFF_OFF + 4]
                .try_into()
                .map_err(|_| EngineError::Runtime("bad k_eff bytes".into()))?,
        );
        Ok(f64::from(total) / (self.moe_k_eff_calls as f64))
    }

    /// Decodes a single token at `pos`, returning `(argmax_id, optional_logits)`.
    pub fn decode_one_token(
        &mut self,
        token_id: i32,
        pos: usize,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.run_forward(
            &[token_id],
            pos,
            BatchLmMode::LastOnly {
                write_logits_f32: want_logits,
            },
        )?;
        self.read_step_output(want_logits)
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
            let lm_mode = if is_last && compute_last {
                BatchLmMode::LastOnly {
                    write_logits_f32: want_logits,
                }
            } else {
                BatchLmMode::Skip
            };
            self.run_forward(&prompt_ids[off..off + chunk_len], pos_start + off, lm_mode)?;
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
        self.run_forward(tokens, pos_start, BatchLmMode::VerifyAll)?;
        let list = self.runtime.compute()?;
        self.ws.d_out_tokens.copy_d2h(
            &self.workspace_arena,
            list,
            &mut self.h_io_buf,
            IO_OUT_OFF,
            m * 4,
            None,
            &[],
        )?;
        list.synchronize()?;
        for (i, c) in self.h_io_buf.as_bytes()[IO_OUT_OFF..IO_OUT_OFF + m * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
        {
            out_tokens[i] = i32::from_le_bytes(*c);
        }
        Ok(())
    }

    /// Restores `count` rejected local SWA KV slots starting at `reject_pos_start`.
    pub fn restore_swa_kv(
        &mut self,
        reject_pos_start: usize,
        count: usize,
    ) -> Result<(), EngineError> {
        let swa = self.cfg.swa_window_size as usize;
        let offset = (reject_pos_start as i32) - self.swa_snapshot_pos_start;
        let valid = count > 0
            && self.swa_snapshot_pos_start >= 0
            && self.swa_snapshot_m > 0
            && swa > 0
            && self.ws.d_swa_kv_backup.addr != 0
            && offset >= 0
            && ((offset as usize) + count) <= self.swa_snapshot_m;
        if valid {
            self.transfer_swa_kv(true, reject_pos_start, offset as usize, count)?;
        }
        self.swa_snapshot_pos_start = -1;
        self.swa_snapshot_m = 0;
        Ok(())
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
        self.transfer_swa_kv(false, pos_start + 1, 0, m - 1)?;
        self.swa_snapshot_pos_start = (pos_start + 1) as i32;
        self.swa_snapshot_m = m - 1;
        Ok(())
    }

    fn transfer_swa_kv(
        &mut self,
        restore: bool,
        start_pos: usize,
        start_j: usize,
        count: usize,
    ) -> Result<(), EngineError> {
        let swa = self.cfg.swa_window_size as usize;
        let data_b = self.cfg.kv_dim() as usize;
        let scale_b = (self.cfg.num_key_value_heads as usize) * 4;
        let slot_b = data_b + scale_b;
        let visit_stride = (MAX_VERIFY_M - 1) * 2 * slot_b;
        let bk = self.ws.d_swa_kv_backup;
        let list = self.runtime.compute()?;

        let mut loc_idx = 0usize;
        for v in &self.visits {
            if v.is_global {
                continue;
            }
            for r in 0..count {
                let slot = (start_pos + r) % swa;
                let bk_off = bk.alloc.offset
                    + bk.inner_off
                    + loc_idx * visit_stride
                    + (start_j + r) * 2 * slot_b;
                let parts = [
                    (v.k_cache, 0usize, data_b),
                    (v.k_scales, data_b, scale_b),
                    (v.v_cache, slot_b, data_b),
                    (v.v_scales, slot_b + data_b, scale_b),
                ];
                for (kv_sl, bk_sub, bytes) in parts {
                    let kv_off = kv_sl.alloc.offset + kv_sl.inner_off + slot * bytes;
                    if restore {
                        let dst = self.kv_arena.slab_mut(kv_sl.alloc.slab_idx)?;
                        let src = self.workspace_arena.slab(bk.alloc.slab_idx)?;
                        list.copy_d2d_at(dst, kv_off, src, bk_off + bk_sub, bytes, None, &[])?;
                    } else {
                        let dst = self.workspace_arena.slab_mut(bk.alloc.slab_idx)?;
                        let src = self.kv_arena.slab(kv_sl.alloc.slab_idx)?;
                        list.copy_d2d_at(dst, bk_off + bk_sub, src, kv_off, bytes, None, &[])?;
                    }
                }
            }
            loc_idx += 1;
        }
        Ok(())
    }

    pub(crate) fn run_forward(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        lm_mode: BatchLmMode,
    ) -> Result<(), EngineError> {
        let m = tokens.len();
        if !(1..=INKLING_BATCH_M).contains(&m) || pos_start + m > self.max_ctx {
            return Err(EngineError::Runtime(format!(
                "InklingRunner::run_forward invalid m={m}, pos_start={pos_start}"
            )));
        }
        let hidden = self.cfg.hidden_size as usize;
        let (h_i32, m_i32, m_hidden_bytes) = (hidden as i32, m as i32, m * hidden * 2);
        let top_k = self.cfg.num_experts_per_tok as usize;
        let track_keff = self.moe_top_p < 1.0 && self.moe_min_k < top_k;
        let capture_taps = self.dspark.as_ref().is_some_and(|d| d.capture_taps);

        for (i, &tok) in tokens.iter().enumerate() {
            self.h_io_buf.as_bytes_mut()[i * 4..(i + 1) * 4].copy_from_slice(&tok.to_le_bytes());
        }
        {
            let list = self.runtime.compute()?;
            self.ws.d_tokens.copy_h2d(
                &mut self.workspace_arena,
                list,
                &self.h_io_buf,
                0,
                m * 4,
                None,
                &[],
            )?;
            xedeek_l0::MiscKernels::new(&self.catalog).embed_lookup(
                list,
                pinned_addr(&self.h_embed_tokens),
                self.ws.d_tokens.addr,
                self.ws.d_norm.addr,
                m_i32,
                h_i32,
                None,
                &[],
            )?;
            rmsnorm_f16(
                &self.catalog,
                list,
                self.ws.d_norm.addr,
                self.d_embed_norm.addr,
                self.ws.d_residual.addr,
                m_i32,
                h_i32,
                self.cfg.rms_norm_eps,
            )?;
        }

        let (mut block_count, mut has_prior) = (0usize, false);
        for visit_idx in 0..self.visits.len() {
            let use_prior = self.run_visit_attention(
                visit_idx,
                m,
                pos_start,
                &mut block_count,
                &mut has_prior,
            )?;
            self.run_visit_moe(visit_idx, m, pos_start, block_count, use_prior, track_keff)?;
            if capture_taps {
                if let Some(slot) = tap_slot_for_visit(visit_idx) {
                    let list = self.runtime.compute()?;
                    copy_tap_to_dspark(
                        &self.workspace_arena,
                        self.dspark.as_mut(),
                        list,
                        self.ws.d_residual,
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
        self.run_final_lm_head(m, pos_start, block_count, lm_mode, capture_taps)
    }

    fn run_visit_attention(
        &mut self,
        visit_idx: usize,
        m: usize,
        pos_start: usize,
        block_count: &mut usize,
        has_prior: &mut bool,
    ) -> Result<bool, EngineError> {
        let step = VisitStepCtx {
            visit_idx,
            m,
            pos_start,
        };
        let (loop_start, loop_end) = (
            self.cfg.loop_start_layer as usize,
            self.cfg.loop_end_layer as usize,
        );
        let v = &self.visits[visit_idx];
        let (phys_l, pass_idx, is_global) = (v.phys_layer, v.pass_idx, v.is_global);
        let is_loop = phys_l >= loop_start && phys_l < loop_end;

        if is_loop && phys_l == loop_start {
            self.prepare_loop_pass_state(pass_idx, m, block_count, has_prior)?;
        }

        let use_prior = is_loop && *has_prior;
        let distinct_inputs = is_global || use_prior;
        let is_boundary = phys_l.is_multiple_of(self.attnres_block_size.max(1));

        self.run_pre_attn_depth_norm(step, *block_count, use_prior, is_boundary)?;
        if use_prior {
            self.run_pre_attn_controller(step)?;
        }
        self.run_visit_qkv_proj(step, distinct_inputs)?;
        self.run_visit_attn_prep_store(step, distinct_inputs)?;
        self.run_visit_swa_attn(step)?;
        if is_boundary {
            *block_count += 1;
        }
        self.run_visit_o_proj_sconv(step, is_boundary)?;
        Ok(use_prior)
    }

    fn prepare_loop_pass_state(
        &mut self,
        pass_idx: usize,
        m: usize,
        block_count: &mut usize,
        has_prior: &mut bool,
    ) -> Result<(), EngineError> {
        let hidden = self.cfg.hidden_size as usize;
        let m_hidden_bytes = m * hidden * 2;
        let list = self.runtime.compute()?;
        if pass_idx == 0 {
            copy_ws_d2d(
                &mut self.workspace_arena,
                list,
                self.ws.d_prelude,
                self.ws.d_residual,
                m_hidden_bytes,
            )?;
            return Ok(());
        }
        let src_saved = self.ws.d_block_states.offset_bytes(2 * m_hidden_bytes);
        copy_ws_d2d(
            &mut self.workspace_arena,
            list,
            self.ws.d_saved,
            src_saved,
            m_hidden_bytes,
        )?;
        LoopKernels::new(&self.catalog).inkling_depth_norm(
            list,
            &DepthNormArgs {
                x: self.ws.d_residual.addr,
                out0: Some(self.ws.d_prior_last.addr),
                n_out: 1,
                hidden: hidden as i32,
                eps: self.cfg.rms_norm_eps,
                batch_m: m as i32,
                ..Default::default()
            },
        )?;
        copy_ws_d2d(
            &mut self.workspace_arena,
            list,
            self.ws.d_residual,
            self.ws.d_prelude,
            m_hidden_bytes,
        )?;
        *block_count = 1;
        *has_prior = true;
        Ok(())
    }

    fn run_pre_attn_depth_norm(
        &mut self,
        step: VisitStepCtx,
        block_count: usize,
        use_prior: bool,
        is_boundary: bool,
    ) -> Result<(), EngineError> {
        let hidden = self.cfg.hidden_size as usize;
        let m_hidden_bytes = step.m * hidden * 2;
        let v = &self.visits[step.visit_idx];
        let (phys_l, is_global) = (v.phys_layer, v.is_global);
        let lw = &self.layers[phys_l];
        let partial_out = is_boundary.then(|| {
            self.ws
                .d_block_states
                .offset_bytes(block_count * m_hidden_bytes)
                .addr
        });
        let stream = pre_attn_stream_cfg(
            lw,
            is_global,
            use_prior,
            self.ws.d_attn_in_0,
            self.ws.d_attn_in_1,
            self.ws.d_attn_in_2,
            self.ws.d_conv_out,
        );
        let list = self.runtime.compute()?;
        LoopKernels::new(&self.catalog).inkling_depth_norm(
            list,
            &DepthNormArgs {
                x: self.ws.d_residual.addr,
                blocks: Some(self.ws.d_block_states.addr),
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
                hidden: hidden as i32,
                eps: self.cfg.rms_norm_eps,
                batch_m: step.m as i32,
            },
        )?;
        Ok(())
    }

    fn run_pre_attn_controller(&mut self, step: VisitStepCtx) -> Result<(), EngineError> {
        let hidden = self.cfg.hidden_size as usize;
        let v = &self.visits[step.visit_idx];
        let (phys_l, is_global) = (v.phys_layer, v.is_global);
        let lw = &self.layers[phys_l];
        let loc = phys_l - (self.cfg.loop_start_layer as usize);
        let (x0, x1, x2) = if is_global {
            (
                self.ws.d_attn_in_0.addr,
                self.ws.d_attn_in_1.addr,
                self.ws.d_attn_in_2.addr,
            )
        } else {
            (
                self.ws.d_conv_out.addr,
                self.ws.d_conv_out.addr,
                self.ws.d_conv_out.addr,
            )
        };
        let list = self.runtime.compute()?;
        LoopKernels::new(&self.catalog).inkling_controller_v2(
            list,
            &ControllerV2Args {
                x0,
                x1: Some(x1),
                x2: Some(x2),
                saved: self.ws.d_saved.addr,
                prior_last: self.ws.d_prior_last.addr,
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
                out0: self.ws.d_attn_in_0.addr,
                out1: Some(self.ws.d_attn_in_1.addr),
                out2: Some(self.ws.d_attn_in_2.addr),
                msg_scratch: self.ws.d_ctrl_msg.addr,
                cat_scratch: self.ws.d_ctrl_cat.addr,
                d_scratch: self.ws.d_ctrl_d.addr,
                n_streams: 3,
                hidden: hidden as i32,
                eps: self.cfg.rms_norm_eps,
                batch_m: step.m as i32,
            },
        )?;
        Ok(())
    }

    fn run_visit_qkv_proj(
        &mut self,
        step: VisitStepCtx,
        distinct_inputs: bool,
    ) -> Result<(), EngineError> {
        let h_i32 = self.cfg.hidden_size as i32;
        let kv_dim = self.cfg.kv_dim() as i32;
        let m_i32 = step.m as i32;
        let lw = &self.layers[self.visits[step.visit_idx].phys_layer];
        let in_q = self.ws.d_attn_in_0.addr;
        let in_k = if distinct_inputs {
            self.ws.d_attn_in_1.addr
        } else {
            in_q
        };
        let in_v = if distinct_inputs {
            self.ws.d_attn_in_2.addr
        } else {
            in_q
        };
        let qrgs_rows = lw.qkv.out_features;
        let list = self.runtime.compute()?;
        if step.m == 1
            && lw.qkv.quant == WeightQuant::W4A16G128
            && lw.wk.quant == WeightQuant::W4A16G128
            && lw.wv.quant == WeightQuant::W4A16G128
        {
            LoopKernels::new(&self.catalog).inkling_qrgs_kv_w4a16(
                list,
                &InklingQrgsKvW4a16Args {
                    in_q,
                    in_k,
                    in_v,
                    qrgs_w: lw.qkv.w.addr,
                    qrgs_s: lw.qkv.s.addr,
                    wk_w: lw.wk.w.addr,
                    wk_s: lw.wk.s.addr,
                    wv_w: lw.wv.w.addr,
                    wv_s: lw.wv.s.addr,
                    qrgs_out: self.ws.d_qrgs.addr,
                    k_out: self.ws.d_k_proj.addr,
                    v_out: self.ws.d_v_proj.addr,
                    qrgs_rows,
                    kv_dim,
                    hidden: h_i32,
                },
            )?;
        } else {
            lw.qkv
                .linear_f16(&self.catalog, list, in_q, self.ws.d_qrgs.addr, m_i32)?;
            lw.wk
                .linear_f16(&self.catalog, list, in_k, self.ws.d_k_proj.addr, m_i32)?;
            lw.wv
                .linear_f16(&self.catalog, list, in_v, self.ws.d_v_proj.addr, m_i32)?;
        }
        Ok(())
    }

    fn run_visit_attn_prep_store(
        &mut self,
        step: VisitStepCtx,
        distinct_inputs: bool,
    ) -> Result<(), EngineError> {
        let hidden = self.cfg.hidden_size as usize;
        let kv_dim = self.cfg.kv_dim() as usize;
        let v = &self.visits[step.visit_idx];
        let (is_global, max_kv_slots) = (v.is_global, v.max_kv_slots as i32);
        let (k_cache, k_scales, v_cache, v_scales) = (v.k_cache, v.k_scales, v.v_cache, v.v_scales);
        let (k_sconv_ring, v_sconv_ring) = (v.k_sconv_ring, v.v_sconv_ring);
        let lw = &self.layers[v.phys_layer];
        let qrgs_rows = lw.qkv.out_features as usize;
        let d_rel = if lw.d_rel_proj > 0 { lw.d_rel_proj } else { 16 };
        let in_q = self.ws.d_attn_in_0.addr;
        let in_k = if distinct_inputs {
            self.ws.d_attn_in_1.addr
        } else {
            in_q
        };
        let in_v = if distinct_inputs {
            self.ws.d_attn_in_2.addr
        } else {
            in_q
        };
        let list = self.runtime.compute()?;
        let loop_k = LoopKernels::new(&self.catalog);

        for i in 0..step.m {
            loop_k.inkling_attn_prep_store_q8(
                list,
                &AttnPrepStoreQ8Args {
                    qrgs: self.ws.d_qrgs.offset_bytes(i * qrgs_rows * 2).addr,
                    k_proj: self.ws.d_k_proj.offset_bytes(i * kv_dim * 2).addr,
                    v_proj: self.ws.d_v_proj.offset_bytes(i * kv_dim * 2).addr,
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
                    num_heads: self.cfg.num_attention_heads as i32,
                    num_kv_heads: self.cfg.num_key_value_heads as i32,
                    head_dim: self.cfg.head_dim as i32,
                    d_rel,
                    hidden: hidden as i32,
                    max_kv_slots,
                    is_global,
                    qk_clip: self.cfg.qk_clip,
                    rel_clip: self.cfg.rel_pos_clip,
                    eps: self.cfg.rms_norm_eps,
                    pos_imm: (step.pos_start + i) as i32,
                    pos_dev: None,
                },
            )?;
        }
        Ok(())
    }

    fn run_visit_swa_attn(&mut self, step: VisitStepCtx) -> Result<(), EngineError> {
        let (n_heads, n_kv, head_dim) = (
            self.cfg.num_attention_heads as i32,
            self.cfg.num_key_value_heads as i32,
            self.cfg.head_dim as i32,
        );
        let q_dim = self.cfg.q_dim() as i32;
        let swa_window = self.cfg.swa_window_size as i32;
        let v = &self.visits[step.visit_idx];
        let lw = &self.layers[v.phys_layer];
        let qrgs_rows = lw.qkv.out_features;
        let d_rel = if lw.d_rel_proj > 0 { lw.d_rel_proj } else { 16 };
        let r_dim = n_heads * d_rel;
        let qrgs_a = self.ws.d_qrgs.addr;

        let ap = SwaAttnParams {
            num_heads: n_heads,
            num_kv_heads: n_kv,
            head_dim,
            d_rel,
            swa_window: if v.is_global { 0 } else { swa_window },
            max_kv_slots: v.max_kv_slots as i32,
            kv_len: (step.pos_start + step.m) as i32,
            pos: step.pos_start as i32,
            qk_clip: 0.0,
            rel_clip: 0.0,
            log_scale_floor: 0.0,
            log_scale_alpha: 0.0,
            is_global: v.is_global,
            rel_extent: lw.rel_buckets,
        };
        let swa_bufs = xedeek_l0::SwaAttnBufs {
            q_in: qrgs_a,
            r_in: Some(qrgs_a + (q_dim * 2) as u64),
            gate_in: Some(qrgs_a + ((q_dim + r_dim) * 2) as u64),
            k_cache: v.k_cache.addr,
            v_cache: v.v_cache.addr,
            q8_scales: Some((v.k_scales.addr, v.v_scales.addr)),
            q_clip_scale: None,
            rel_logits_proj: lw.rel_bias.opt_addr(),
            rel_clip_scale: None,
            sinks: Some(qrgs_a + ((q_dim + r_dim + q_dim) * 2) as u64),
            out: self.ws.d_attn_out.addr,
        };
        let list = self.runtime.compute()?;
        let loop_k = LoopKernels::new(&self.catalog);
        if step.m == 1 {
            loop_k.swa_attn_decode(list, &swa_bufs, &ap, None, 0, None, &[])?;
        } else {
            loop_k.swa_attn_verify(
                list,
                &xedeek_l0::SwaAttnVerifyArgs {
                    bufs: swa_bufs,
                    params: ap,
                    m: step.m as i32,
                    q_stride: qrgs_rows,
                    r_stride: qrgs_rows,
                    gate_stride: qrgs_rows,
                    sinks_stride: qrgs_rows,
                    force_split_kv: 0,
                },
                None,
                &[],
            )?;
        }
        Ok(())
    }

    fn run_visit_o_proj_sconv(
        &mut self,
        step: VisitStepCtx,
        is_boundary: bool,
    ) -> Result<(), EngineError> {
        let h_i32 = self.cfg.hidden_size as i32;
        let q_dim = self.cfg.q_dim() as i32;
        let m_i32 = step.m as i32;
        let v = &self.visits[step.visit_idx];
        let sconv_ring = v.sconv_ring;
        let lw = &self.layers[v.phys_layer];
        let res_addr = (!is_boundary).then_some(self.ws.d_residual.addr);
        let list = self.runtime.compute()?;

        if step.m == 1 && lw.o_proj.quant == WeightQuant::W4A16G128 {
            LoopKernels::new(&self.catalog).inkling_o_proj_sconv_res(
                list,
                &InklingOProjSconvResArgs {
                    x: self.ws.d_attn_out.addr,
                    o_w: lw.o_proj.w.addr,
                    o_s: lw.o_proj.s.addr,
                    w_static: lw.sconv_w_static.addr,
                    ring: sconv_ring.addr,
                    res_in: res_addr,
                    out: self.ws.d_res_post_attn.addr,
                    hidden: h_i32,
                    q_dim,
                    pos_imm: step.pos_start as i32,
                    pos_dev: None,
                },
            )?;
        } else {
            lw.o_proj.linear_f16(
                &self.catalog,
                list,
                self.ws.d_attn_out.addr,
                self.ws.d_conv_out.addr,
                m_i32,
            )?;
            LoopKernels::new(&self.catalog).inkling_sconv_res_batched(
                list,
                &InklingSconvResBatchedArgs {
                    cur_in: self.ws.d_conv_out.addr,
                    w_static: lw.sconv_w_static.addr,
                    ring: sconv_ring.addr,
                    res_in: res_addr,
                    out: self.ws.d_res_post_attn.addr,
                    hidden: h_i32,
                    batch_m: m_i32,
                    pos_imm: step.pos_start as i32,
                    pos_dev: None,
                },
            )?;
        }
        Ok(())
    }

    fn run_visit_moe(
        &mut self,
        visit_idx: usize,
        m: usize,
        pos_start: usize,
        block_count: usize,
        use_prior: bool,
        track_keff: bool,
    ) -> Result<(), EngineError> {
        let step = VisitStepCtx {
            visit_idx,
            m,
            pos_start,
        };
        self.run_visit_moe_norm_and_ctrl(step, block_count, use_prior)?;
        {
            let lw = &self.layers[self.visits[visit_idx].phys_layer];
            let list = self.runtime.compute()?;
            LoopKernels::new(&self.catalog).inkling_moe_router_topk(
                list,
                &InklingMoeRouterTopkArgs {
                    x: self.ws.d_norm.addr,
                    router_weight: lw.router_w.addr,
                    router_bias: lw.router_bias.opt_addr(),
                    out_expert_ids: self.ws.d_expert_ids.addr,
                    out_expert_weights: self.ws.d_expert_weights.addr,
                    num_experts: self.cfg.num_experts as i32,
                    hidden: self.cfg.hidden_size as i32,
                    top_k: self.cfg.num_experts_per_tok as i32,
                    route_scale: self.cfg.route_scale,
                    logits_scratch: self.ws.d_router_logits.addr,
                    batch_m: m as i32,
                    top_p: self.moe_top_p,
                    min_k: self.moe_min_k as i32,
                    k_eff_accum: track_keff.then_some(self.ws.d_moe_k_eff_accum.addr),
                },
            )?;
        }
        if m == 1 {
            self.run_visit_moe_m1_gate_up(step)?;
            self.run_visit_moe_m1_down_sconv(step)
        } else {
            self.run_visit_moe_batched(step)
        }
    }

    fn run_visit_moe_norm_and_ctrl(
        &mut self,
        step: VisitStepCtx,
        block_count: usize,
        use_prior: bool,
    ) -> Result<(), EngineError> {
        let hidden = self.cfg.hidden_size as usize;
        let (h_i32, m_i32) = (hidden as i32, step.m as i32);
        let (loop_start, eps, rank) = (
            self.cfg.loop_start_layer as usize,
            self.cfg.rms_norm_eps,
            INKLING_CROSS_PASS_RANK as usize,
        );
        let phys_l = self.visits[step.visit_idx].phys_layer;
        let lw = &self.layers[phys_l];
        let list = self.runtime.compute()?;
        let loop_k = LoopKernels::new(&self.catalog);

        loop_k.inkling_depth_norm(
            list,
            &DepthNormArgs {
                x: self.ws.d_res_post_attn.addr,
                blocks: Some(self.ws.d_block_states.addr),
                n_blocks: block_count as i32,
                queries: lw.mlp_query.opt_addr(),
                norm0: (!use_prior).then_some(lw.mlp_norm.addr),
                out0: Some(if use_prior {
                    self.ws.d_conv_out.addr
                } else {
                    self.ws.d_norm.addr
                }),
                n_out: 1,
                hidden: h_i32,
                eps,
                batch_m: m_i32,
                ..Default::default()
            },
        )?;
        if use_prior {
            let loc = phys_l - loop_start;
            loop_k.inkling_controller_v2(
                list,
                &ControllerV2Args {
                    x0: self.ws.d_conv_out.addr,
                    saved: self.ws.d_saved.addr,
                    prior_last: self.ws.d_prior_last.addr,
                    cp_q0: self
                        .d_cross_pass_q
                        .offset_bytes((2 * loc + 1) * hidden * 4)
                        .addr,
                    w_down: lw
                        .ctrl_w_down
                        .offset_bytes(3 * rank * (2 * hidden) * 2)
                        .addr,
                    w_up_forget: lw.ctrl_w_up_forget.offset_bytes(3 * rank * hidden * 2).addr,
                    w_up_gain: lw.ctrl_w_up_gain.offset_bytes(3 * rank * hidden * 2).addr,
                    norm0: lw.mlp_norm.addr,
                    out0: self.ws.d_norm.addr,
                    msg_scratch: self.ws.d_ctrl_msg.addr,
                    cat_scratch: self.ws.d_ctrl_cat.addr,
                    d_scratch: self.ws.d_ctrl_d.addr,
                    n_streams: 1,
                    hidden: h_i32,
                    eps,
                    batch_m: m_i32,
                    ..Default::default()
                },
            )?;
        }
        Ok(())
    }

    fn run_visit_moe_m1_gate_up(&mut self, step: VisitStepCtx) -> Result<(), EngineError> {
        let h_i32 = self.cfg.hidden_size as i32;
        let top_k = self.cfg.num_experts_per_tok as i32;
        let moe_inter = self.cfg.moe_intermediate_size as i32;
        let lw = &self.layers[self.visits[step.visit_idx].phys_layer];
        let list = self.runtime.compute()?;

        if lw.experts_gu_quant == TensorDType::Nvfp4G16 {
            xedeek_l0::Nvfp4Kernels::new(&self.catalog).moe_nvfp4_gate_up_swiglu(
                list,
                &xedeek_l0::MoeNvfp4GateUpArgs {
                    x: self.ws.d_norm.addr,
                    experts_qw: lw.experts_gate_up_w.addr,
                    experts_sc: lw.experts_gate_up_s.addr,
                    experts_global_scales: lw.experts_gu_gs.addr,
                    active_expert_ids: self.ws.d_expert_ids.addr,
                    out_mid: self.ws.d_moe_mid.addr,
                    num_active: top_k,
                    inter: moe_inter,
                    hidden: h_i32,
                    gate_cap: self.cfg.swiglu_gate_cap,
                    up_cap: self.cfg.swiglu_up_cap,
                    split_k: 0,
                },
                None,
                &[],
            )?;
        } else {
            LoopKernels::new(&self.catalog).inkling_moe_gate_up_swiglu(
                list,
                &InklingMoeGateUpSwigluArgs {
                    x: self.ws.d_norm.addr,
                    experts_qw: lw.experts_gate_up_w.addr,
                    experts_sc: lw.experts_gate_up_s.addr,
                    active_expert_ids: self.ws.d_expert_ids.addr,
                    out_mid: self.ws.d_moe_mid.addr,
                    num_active: top_k,
                    inter: moe_inter,
                    hidden: h_i32,
                    gate_cap: self.cfg.swiglu_gate_cap,
                    up_cap: self.cfg.swiglu_up_cap,
                },
            )?;
        }
        Ok(())
    }

    fn run_visit_moe_m1_down_sconv(&mut self, step: VisitStepCtx) -> Result<(), EngineError> {
        let h_i32 = self.cfg.hidden_size as i32;
        let top_k = self.cfg.num_experts_per_tok as i32;
        let moe_inter = self.cfg.moe_intermediate_size as i32;
        let v = &self.visits[step.visit_idx];
        let mlp_sconv_ring = v.mlp_sconv_ring;
        let lw = &self.layers[v.phys_layer];
        let list = self.runtime.compute()?;

        if lw.experts_dn_quant == TensorDType::Nvfp4G16 {
            xedeek_l0::Nvfp4Kernels::new(&self.catalog).moe_nvfp4_down_sconv_res(
                list,
                &xedeek_l0::MoeNvfp4DownSconvResArgs {
                    down: xedeek_l0::MoeNvfp4DownAccumArgs {
                        x_mid: self.ws.d_moe_mid.addr,
                        experts_qw: lw.experts_down_w.addr,
                        experts_sc: lw.experts_down_s.addr,
                        experts_global_scales: lw.experts_dn_gs.addr,
                        active_expert_ids: self.ws.d_expert_ids.addr,
                        active_expert_weights: self.ws.d_expert_weights.addr,
                        y: self.ws.d_residual.addr,
                        num_active: top_k,
                        hidden: h_i32,
                        inter: moe_inter,
                        residual_add: Some(self.ws.d_res_post_attn.addr),
                        split_k: 0,
                    },
                    w_static: lw.mlp_sconv_w.addr,
                    ring: mlp_sconv_ring.addr,
                    pos_imm: step.pos_start as i32,
                    pos_dev: None,
                },
                None,
                &[],
            )?;
        } else {
            LoopKernels::new(&self.catalog).inkling_moe_down_sconv_res(
                list,
                &InklingMoeDownSconvResArgs {
                    x_mid: self.ws.d_moe_mid.addr,
                    experts_qw: lw.experts_down_w.addr,
                    experts_sc: lw.experts_down_s.addr,
                    active_expert_ids: self.ws.d_expert_ids.addr,
                    active_expert_weights: self.ws.d_expert_weights.addr,
                    w_static: lw.mlp_sconv_w.addr,
                    ring: mlp_sconv_ring.addr,
                    res_in: Some(self.ws.d_res_post_attn.addr),
                    out: self.ws.d_residual.addr,
                    num_active: top_k,
                    hidden: h_i32,
                    inter: moe_inter,
                    pos_imm: step.pos_start as i32,
                    pos_dev: None,
                },
            )?;
        }
        Ok(())
    }

    fn build_visit_moe_batch_meta(&mut self, m: usize) -> Result<BatchMoeMeta, EngineError> {
        let m_i32 = m as i32;
        let num_experts = self.cfg.num_experts as i32;
        let top_k = self.cfg.num_experts_per_tok as i32;
        let list = self.runtime.compute()?;

        if m <= MAX_VERIFY_M {
            let dm = self.ws.d_dev_hot_batch_meta.addr;
            MoeKernels::new(&self.catalog).moe_build_batch_hot_meta_dev(
                list,
                self.ws.d_expert_ids.addr,
                self.ws.d_expert_weights.addr,
                None,
                self.ws.d_slot_table_id.addr,
                dm,
                m_i32,
                top_k,
                None,
                &[],
            )?;
            return Ok(BatchMoeMeta {
                slots: dm + (DEV_HOT_META_GROUP_SLOTS_OFF as u64),
                cnt: dm + (DEV_HOT_META_GROUP_CNT_OFF as u64),
                tids: dm + (DEV_HOT_META_GROUP_TOKS_OFF as u64),
                pids: dm + (DEV_HOT_META_GROUP_PAIRS_OFF as u64),
                wts: dm + (DEV_HOT_META_GROUP_WTS_OFF as u64),
                hcnt: dm + (DEV_HOT_META_TOK_CNT_OFF as u64),
                hpids: dm + (DEV_HOT_META_TOK_PAIRS_OFF as u64),
                num_groups: m_i32 * top_k,
                tok_pair_stride: top_k,
            });
        }

        let max_groups = (m * (top_k as usize))
            .min((num_experts as usize) + (m * (top_k as usize)) / 8)
            .min(INKLING_MAX_MOE_GROUPS);
        let addrs = moe_meta_addrs(
            self.ws.d_prefill_moe_meta.addr,
            INKLING_MAX_MOE_GROUPS,
            INKLING_BATCH_M,
        );
        MoeKernels::new(&self.catalog).moe_build_prefill_hot_meta_dev(
            list,
            &xedeek_l0::MoeBuildPrefillHotMetaArgs {
                d_routed_ids: self.ws.d_expert_ids.addr,
                d_routed_wts: self.ws.d_expert_weights.addr,
                d_k_eff: None,
                d_slot_table_layer: self.ws.d_slot_table_id.addr,
                groups: xedeek_l0::MoeGroupBufs {
                    slots: addrs.slots,
                    tok_cnt: addrs.cnt,
                    tok_ids: addrs.tids,
                    pair_ids: addrs.pids,
                    tok_wts: addrs.wts,
                },
                tok_hot_cnt: addrs.hcnt,
                tok_hot_pair_ids: addrs.hpids,
                m: m_i32,
                num_experts,
                top_k,
                max_groups_bound: max_groups as i32,
            },
            None,
            &[],
        )?;
        Ok(BatchMoeMeta {
            slots: addrs.slots,
            cnt: addrs.cnt,
            tids: addrs.tids,
            pids: addrs.pids,
            wts: addrs.wts,
            hcnt: addrs.hcnt,
            hpids: addrs.hpids,
            num_groups: max_groups as i32,
            tok_pair_stride: MAX_ROUTED_EXPERTS_CAP as i32,
        })
    }

    fn run_visit_moe_batched(&mut self, step: VisitStepCtx) -> Result<(), EngineError> {
        let meta = self.build_visit_moe_batch_meta(step.m)?;
        let h_i32 = self.cfg.hidden_size as i32;
        let m_i32 = step.m as i32;
        let moe_inter = self.cfg.moe_intermediate_size as i32;
        let v = &self.visits[step.visit_idx];
        let mlp_sconv_ring = v.mlp_sconv_ring;
        let lw = &self.layers[v.phys_layer];
        let gu_eq = ExpertQuant::from_tensor_dtype(lw.experts_gu_quant)?;
        let dn_eq = ExpertQuant::from_tensor_dtype(lw.experts_dn_quant)?;
        let list = self.runtime.compute()?;

        dispatch_moe_gu_grouped(
            &self.catalog,
            list,
            gu_eq,
            self.ws.d_norm.addr,
            lw.experts_gate_up_w.addr,
            lw.experts_gate_up_s.addr,
            lw.experts_gu_gs.addr,
            meta.slots,
            meta.cnt,
            meta.tids,
            meta.pids,
            self.ws.d_moe_mid.addr,
            meta.num_groups,
            moe_inter,
            h_i32,
            self.cfg.swiglu_gate_cap,
            self.cfg.swiglu_up_cap,
        )?;
        dispatch_moe_dn_grouped(
            &self.catalog,
            list,
            dn_eq,
            self.ws.d_moe_mid.addr,
            lw.experts_down_w.addr,
            lw.experts_down_s.addr,
            lw.experts_dn_gs.addr,
            meta.slots,
            meta.cnt,
            meta.pids,
            meta.wts,
            meta.hcnt,
            meta.hpids,
            self.ws.d_moe_pair_out.addr,
            self.ws.d_conv_out.addr,
            m_i32,
            meta.tok_pair_stride,
            meta.num_groups,
            h_i32,
            moe_inter,
            None,
        )?;
        LoopKernels::new(&self.catalog).inkling_sconv_res_batched(
            list,
            &InklingSconvResBatchedArgs {
                cur_in: self.ws.d_conv_out.addr,
                w_static: lw.mlp_sconv_w.addr,
                ring: mlp_sconv_ring.addr,
                res_in: Some(self.ws.d_res_post_attn.addr),
                out: self.ws.d_residual.addr,
                hidden: h_i32,
                batch_m: m_i32,
                pos_imm: step.pos_start as i32,
                pos_dev: None,
            },
        )?;
        Ok(())
    }

    fn run_final_lm_head(
        &mut self,
        m: usize,
        pos_start: usize,
        block_count: usize,
        lm_mode: BatchLmMode,
        capture_taps: bool,
    ) -> Result<(), EngineError> {
        let hidden = self.cfg.hidden_size as usize;
        let (h_i32, m_i32, m_hidden_bytes) = (hidden as i32, m as i32, m * hidden * 2);
        let active_vocab = self.cfg.active_lm_head_vocab as i32;
        let argmax_vocab = active_vocab.min(INKLING_UNPADDED_VOCAB as i32);
        {
            let list = self.runtime.compute()?;
            LoopKernels::new(&self.catalog).inkling_depth_norm(
                list,
                &DepthNormArgs {
                    x: self.ws.d_residual.addr,
                    blocks: Some(self.ws.d_block_states.addr),
                    n_blocks: block_count as i32,
                    queries: Some(self.d_output_query.addr),
                    norm0: Some(self.d_final_norm.addr),
                    out0: Some(self.ws.d_norm.addr),
                    n_out: 1,
                    hidden: h_i32,
                    eps: self.cfg.rms_norm_eps,
                    batch_m: m_i32,
                    ..Default::default()
                },
            )?;
            if capture_taps {
                copy_tap_to_dspark(
                    &self.workspace_arena,
                    self.dspark.as_mut(),
                    list,
                    self.ws.d_norm,
                    3,
                    m_hidden_bytes,
                )?;
            }
        }
        if capture_taps && !matches!(lm_mode, BatchLmMode::VerifyAll) {
            self.commit_dspark_ctx(m, INKLING_BATCH_M, pos_start)?;
        }
        let list = self.runtime.compute()?;
        let (lm_in, lm_m, write_f32) = match lm_mode {
            BatchLmMode::Skip => return Ok(()),
            BatchLmMode::LastOnly { write_logits_f32 } => (
                self.ws.d_norm.offset_bytes((m - 1) * hidden * 2).addr,
                1usize,
                write_logits_f32,
            ),
            BatchLmMode::VerifyAll => (self.ws.d_norm.addr, m, false),
        };
        self.lm_head.linear_f16(
            &self.catalog,
            list,
            lm_in,
            self.ws.d_logits_f16.addr,
            lm_m as i32,
        )?;
        for i in 0..lm_m {
            LoopKernels::new(&self.catalog).inkling_f16_softcap_argmax(
                list,
                &InklingF16SoftcapArgmaxArgs {
                    logits_f16: self
                        .ws
                        .d_logits_f16
                        .offset_bytes(i * (active_vocab as usize) * 2)
                        .addr,
                    logits_f32_out: write_f32.then_some(self.ws.d_logits.addr),
                    out_token: self.ws.d_out_tokens.offset_bytes(i * 4).addr,
                    draft_vocab_map: self.d_draft_vocab_map.opt_addr(),
                    argmax_vals: self.ws.d_argmax_vals.addr,
                    argmax_idxs: self.ws.d_argmax_idxs.addr,
                    active_vocab,
                    argmax_vocab,
                    softcap: self.cfg.final_logit_softcap,
                },
            )?;
        }
        Ok(())
    }

    pub(crate) fn read_step_output(
        &mut self,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let list = self.runtime.compute()?;
        self.ws.d_out_tokens.copy_d2h(
            &self.workspace_arena,
            list,
            &mut self.h_io_buf,
            IO_OUT_OFF,
            4,
            None,
            &[],
        )?;
        let active_vocab = self.cfg.active_lm_head_vocab as usize;
        if want_logits {
            self.ws.d_logits.copy_d2h(
                &self.workspace_arena,
                list,
                &mut self.h_logits_f32,
                0,
                active_vocab * 4,
                None,
                &[],
            )?;
        }
        list.synchronize()?;
        let tok = i32::from_le_bytes(
            self.h_io_buf.as_bytes()[IO_OUT_OFF..IO_OUT_OFF + 4]
                .try_into()
                .map_err(|_| EngineError::Runtime("bad out_token".into()))?,
        );
        let logits = want_logits.then(|| {
            self.h_logits_f32.as_bytes()[..active_vocab * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        });
        Ok((tok, logits))
    }
}

fn copy_ws_d2d(
    arena: &mut DeviceArena,
    list: &mut ImmediateList,
    dst: DevSlice,
    src: DevSlice,
    bytes: usize,
) -> Result<(), EngineError> {
    list.copy_d2d_arena(
        arena,
        dst.alloc,
        dst.inner_off,
        src.alloc,
        src.inner_off,
        bytes,
        None,
        &[],
    )
    .map_err(EngineError::from)
}

#[derive(Clone, Copy)]
struct PreAttnStreamCfg {
    norm0: Option<u64>,
    norm1: Option<u64>,
    norm2: Option<u64>,
    out0: Option<u64>,
    out1: Option<u64>,
    out2: Option<u64>,
    n_out: i32,
}

fn pre_attn_stream_cfg(
    lw: &InklingLayerWeights,
    is_global: bool,
    use_prior: bool,
    in0: DevSlice,
    in1: DevSlice,
    in2: DevSlice,
    conv_out: DevSlice,
) -> PreAttnStreamCfg {
    let apply_norm = !use_prior;
    PreAttnStreamCfg {
        norm0: apply_norm.then_some(lw.attn_norm.addr),
        norm1: (apply_norm && is_global)
            .then(|| lw.k_in_norm.opt_addr())
            .flatten(),
        norm2: (apply_norm && is_global)
            .then(|| lw.v_in_norm.opt_addr())
            .flatten(),
        out0: Some(if !is_global && use_prior {
            conv_out.addr
        } else {
            in0.addr
        }),
        out1: is_global.then_some(in1.addr),
        out2: is_global.then_some(in2.addr),
        n_out: if is_global { 3 } else { 1 },
    }
}

const fn tap_slot_for_visit(visit_idx: usize) -> Option<usize> {
    match visit_idx {
        4 => Some(0),
        22 => Some(1),
        40 => Some(2),
        _ => None,
    }
}

fn copy_tap_to_dspark(
    ws_arena: &DeviceArena,
    ds: Option<&mut DsparkState>,
    list: &mut ImmediateList,
    src: DevSlice,
    tap_slot: usize,
    bytes: usize,
) -> Result<(), EngineError> {
    let Some(ds) = ds else {
        return Ok(());
    };
    let hidden_bytes = ds.d_delta_h.alloc.size.max(1);
    let dst = ds
        .d_taps
        .offset_bytes(tap_slot * INKLING_BATCH_M * hidden_bytes);
    let src_slab = ws_arena.slab(src.alloc.slab_idx)?;
    let dst_slab = ds.ws_arena.slab_mut(dst.alloc.slab_idx)?;
    list.copy_d2d_at(
        dst_slab,
        dst.alloc.offset + dst.inner_off,
        src_slab,
        src.alloc.offset + src.inner_off,
        bytes,
        None,
        &[],
    )?;
    Ok(())
}

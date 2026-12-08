//! Single-token (`M=1`) forward pass, prompt prefill, and sequence state reset
//! for real `Inkling-2-Mini`.

use xedeek_core::TensorDType;
use xedeek_l0::{DeviceArena, ImmediateList, SwaAttnParams};

use crate::flash_next::model_types::DevSlice;
use crate::flash_next::runtime_ops::pinned_addr;
use crate::lm_head::dispatch_linear_f16;
use crate::lm_head::WeightQuant;
use crate::EngineError;

use super::kernels::{
    inkling_attn_prep_store_q8, inkling_controller_v2, inkling_depth_norm,
    inkling_f16_softcap_argmax, inkling_moe_down_sconv_res, inkling_moe_gate_up_swiglu,
    inkling_moe_router_topk, inkling_o_proj_sconv_res, inkling_qrgs_kv_w4a16,
    inkling_sconv_res_batched, AttnPrepStoreQ8Args, ControllerV2Args, DepthNormArgs,
    INKLING_CROSS_PASS_RANK, INKLING_SCONV_RING_SLOTS,
};
use super::state::DsparkState;
use super::state::{InklingLayerWeights, InklingRunner, INKLING_BATCH_M, INKLING_UNPADDED_VOCAB};

impl InklingRunner {
    /// Resets all 48-visit SConv rings, MoE tracking, and optional DSpark context ring.
    pub fn reset_state(&mut self) -> Result<(), EngineError> {
        let h = self.cfg.hidden_size as usize;
        let kv = self.cfg.kv_dim() as usize;
        let ring_bytes = INKLING_SCONV_RING_SLOTS * h * 2;
        let kv_ring_bytes = INKLING_SCONV_RING_SLOTS * kv * 2;

        let list = self.runtime.compute()?;
        for v in &self.visits {
            for (sl, len) in [
                (v.sconv_ring, ring_bytes),
                (v.mlp_sconv_ring, ring_bytes),
                (v.k_sconv_ring, kv_ring_bytes),
                (v.v_sconv_ring, kv_ring_bytes),
            ] {
                let buf = self.workspace_arena.slab_mut(sl.alloc.slab_idx)?;
                list.fill_zero_at(buf, sl.alloc.offset + sl.inner_off, len, None, &[])?;
            }
        }
        let ke = self.ws.d_moe_k_eff_accum;
        let buf = self.workspace_arena.slab_mut(ke.alloc.slab_idx)?;
        list.fill_zero_at(buf, ke.alloc.offset + ke.inner_off, 4, None, &[])?;
        self.moe_k_eff_calls = 0;

        if let Some(ds) = self.dspark.as_mut() {
            let fr = ds.d_f_ring;
            let buf = ds.ws_arena.slab_mut(fr.alloc.slab_idx)?;
            list.fill_zero_at(buf, fr.alloc.offset + fr.inner_off, 16 * h * 2, None, &[])?;
        }
        list.synchronize()?;
        Ok(())
    }

    /// Decodes a single token at `pos`, returning `(argmax_id, optional_logits)`.
    pub fn decode_one_token(
        &mut self,
        token_id: i32,
        pos: usize,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.step_token_async(token_id, pos, true, want_logits)?;
        self.read_step_output(want_logits)
    }

    pub(crate) fn step_token_async(
        &mut self,
        token_id: i32,
        pos: usize,
        run_lm_head: bool,
        write_logits_f32: bool,
    ) -> Result<(), EngineError> {
        if pos >= self.max_ctx {
            return Err(EngineError::Runtime(format!(
                "InklingRunner pos {pos} out of [0, {})",
                self.max_ctx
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
        let h_bytes = hidden * 2;
        let rank = INKLING_CROSS_PASS_RANK as usize;
        let track_keff = self.moe_top_p < 1.0 && self.moe_min_k < (top_k as usize);
        let capture_taps = self.dspark.as_ref().is_some_and(|d| d.capture_taps);

        self.h_io_buf.as_bytes_mut()[0..4].copy_from_slice(&token_id.to_le_bytes());
        let list = self.runtime.compute()?;
        self.ws.d_token_id.copy_h2d(
            &mut self.workspace_arena,
            list,
            &self.h_io_buf,
            0,
            4,
            None,
            &[],
        )?;
        xedeek_l0::MiscKernels::new(&self.catalog).embed_lookup(
            list,
            pinned_addr(&self.h_embed_tokens),
            self.ws.d_token_id.addr,
            self.ws.d_norm.addr,
            1,
            h_i32,
            None,
            &[],
        )?;
        xedeek_l0::MiscKernels::new(&self.catalog).rmsnorm(
            list,
            self.ws.d_norm.addr,
            self.d_embed_norm.addr,
            self.ws.d_residual.addr,
            1,
            h_i32,
            eps,
            None,
            &[],
        )?;

        let (mut block_count, mut has_prior) = (0usize, false);
        let pos_i32 = pos as i32;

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
                        self.ws.d_prelude,
                        self.ws.d_residual,
                        h_bytes,
                    )?;
                } else {
                    let src_saved = self.ws.d_block_states.offset_bytes(2 * h_bytes);
                    copy_ws_d2d(
                        &mut self.workspace_arena,
                        list,
                        self.ws.d_saved,
                        src_saved,
                        h_bytes,
                    )?;
                    inkling_depth_norm(
                        &self.catalog,
                        list,
                        &DepthNormArgs {
                            x: self.ws.d_residual.addr,
                            blocks: None,
                            n_blocks: 0,
                            queries: None,
                            norm0: None,
                            norm1: None,
                            norm2: None,
                            out0: Some(self.ws.d_prior_last.addr),
                            out1: None,
                            out2: None,
                            partial_out: None,
                            n_out: 1,
                            hidden: h_i32,
                            eps,
                            batch_m: 1,
                        },
                    )?;
                    copy_ws_d2d(
                        &mut self.workspace_arena,
                        list,
                        self.ws.d_residual,
                        self.ws.d_prelude,
                        h_bytes,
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
                    .d_block_states
                    .offset_bytes(block_count * h_bytes)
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

            inkling_depth_norm(
                &self.catalog,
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
                    hidden: h_i32,
                    eps,
                    batch_m: 1,
                },
            )?;

            if use_prior {
                let loc = phys_l - loop_start;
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
                inkling_controller_v2(
                    &self.catalog,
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
                        hidden: h_i32,
                        eps,
                        batch_m: 1,
                    },
                )?;
            }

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
            if lw.qkv_quant == WeightQuant::W4A16G128
                && lw.wk_quant == WeightQuant::W4A16G128
                && lw.wv_quant == WeightQuant::W4A16G128
            {
                inkling_qrgs_kv_w4a16(
                    &self.catalog,
                    list,
                    in_q,
                    in_k,
                    in_v,
                    lw.qkv_w.addr,
                    lw.qkv_s.addr,
                    lw.wk_w.addr,
                    lw.wk_s.addr,
                    lw.wv_w.addr,
                    lw.wv_s.addr,
                    self.ws.d_qrgs.addr,
                    self.ws.d_k_proj.addr,
                    self.ws.d_v_proj.addr,
                    lw.qrgs_rows,
                    kv_dim,
                    h_i32,
                )?;
            } else {
                dispatch_linear_f16(
                    &self.catalog,
                    list,
                    lw.qkv_quant,
                    in_q,
                    lw.qkv_w.addr,
                    lw.qkv_s.addr,
                    lw.qkv_gs,
                    self.ws.d_qrgs.addr,
                    1,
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
                    self.ws.d_k_proj.addr,
                    1,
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
                    self.ws.d_v_proj.addr,
                    1,
                    kv_dim,
                    h_i32,
                )?;
            }

            let d_rel = if lw.d_rel_proj > 0 { lw.d_rel_proj } else { 16 };
            inkling_attn_prep_store_q8(
                &self.catalog,
                list,
                &AttnPrepStoreQ8Args {
                    qrgs: self.ws.d_qrgs.addr,
                    k_proj: self.ws.d_k_proj.addr,
                    v_proj: self.ws.d_v_proj.addr,
                    in_k: is_global.then_some(in_k),
                    in_v: is_global.then_some(in_v),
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
                    pos_imm: pos_i32,
                    pos_dev: None,
                },
            )?;

            let r_dim = n_heads * d_rel;
            let qrgs_a = self.ws.d_qrgs.addr;
            let ap = SwaAttnParams {
                num_heads: n_heads,
                num_kv_heads: n_kv,
                head_dim,
                d_rel,
                swa_window: if is_global { 0 } else { swa_window },
                max_kv_slots: max_kv_slots as i32,
                kv_len: pos_i32 + 1,
                pos: pos_i32,
                qk_clip: 0.0,
                rel_clip: 0.0,
                log_scale_floor: 0.0,
                log_scale_alpha: 0.0,
                is_global,
                rel_extent: lw.rel_buckets,
            };
            xedeek_l0::LoopKernels::new(&self.catalog).swa_attn_decode_q8(
                list,
                qrgs_a,
                Some(qrgs_a + (q_dim * 2) as u64),
                Some(qrgs_a + ((q_dim + r_dim) * 2) as u64),
                k_cache.addr,
                k_scales.addr,
                v_cache.addr,
                v_scales.addr,
                None,
                lw.rel_bias.opt_addr(),
                None,
                Some(qrgs_a + ((q_dim + r_dim + q_dim) * 2) as u64),
                self.ws.d_attn_out.addr,
                &ap,
                None,
                0,
                None,
                &[],
            )?;

            if is_boundary {
                block_count += 1;
            }
            if lw.o_quant == WeightQuant::Nvfp4G16 {
                let res_addr = (!is_boundary).then_some(self.ws.d_residual.addr);
                xedeek_l0::Nvfp4Kernels::new(&self.catalog).nvfp4_linear(
                    list,
                    self.ws.d_attn_out.addr,
                    lw.o_w.addr,
                    lw.o_s.addr,
                    lw.o_gs,
                    self.ws.d_conv_out.addr,
                    1,
                    h_i32,
                    q_dim,
                    None,
                    None,
                    &[],
                )?;
                inkling_sconv_res_batched(
                    &self.catalog,
                    list,
                    self.ws.d_conv_out.addr,
                    lw.sconv_w_static.addr,
                    sconv_ring.addr,
                    res_addr,
                    self.ws.d_res_post_attn.addr,
                    h_i32,
                    1,
                    pos_i32,
                    None,
                )?;
            } else {
                inkling_o_proj_sconv_res(
                    &self.catalog,
                    list,
                    self.ws.d_attn_out.addr,
                    lw.o_w.addr,
                    lw.o_s.addr,
                    lw.sconv_w_static.addr,
                    sconv_ring.addr,
                    (!is_boundary).then_some(self.ws.d_residual.addr),
                    self.ws.d_res_post_attn.addr,
                    h_i32,
                    q_dim,
                    pos_i32,
                    None,
                )?;
            }

            if use_prior {
                inkling_depth_norm(
                    &self.catalog,
                    list,
                    &DepthNormArgs {
                        x: self.ws.d_res_post_attn.addr,
                        blocks: Some(self.ws.d_block_states.addr),
                        n_blocks: block_count as i32,
                        queries: lw.mlp_query.opt_addr(),
                        norm0: None,
                        norm1: None,
                        norm2: None,
                        out0: Some(self.ws.d_conv_out.addr),
                        out1: None,
                        out2: None,
                        partial_out: None,
                        n_out: 1,
                        hidden: h_i32,
                        eps,
                        batch_m: 1,
                    },
                )?;
                let loc = phys_l - loop_start;
                inkling_controller_v2(
                    &self.catalog,
                    list,
                    &ControllerV2Args {
                        x0: self.ws.d_conv_out.addr,
                        x1: None,
                        x2: None,
                        saved: self.ws.d_saved.addr,
                        prior_last: self.ws.d_prior_last.addr,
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
                        out0: self.ws.d_norm.addr,
                        out1: None,
                        out2: None,
                        msg_scratch: self.ws.d_ctrl_msg.addr,
                        cat_scratch: self.ws.d_ctrl_cat.addr,
                        d_scratch: self.ws.d_ctrl_d.addr,
                        n_streams: 1,
                        hidden: h_i32,
                        eps,
                        batch_m: 1,
                    },
                )?;
            } else {
                inkling_depth_norm(
                    &self.catalog,
                    list,
                    &DepthNormArgs {
                        x: self.ws.d_res_post_attn.addr,
                        blocks: Some(self.ws.d_block_states.addr),
                        n_blocks: block_count as i32,
                        queries: lw.mlp_query.opt_addr(),
                        norm0: Some(lw.mlp_norm.addr),
                        norm1: None,
                        norm2: None,
                        out0: Some(self.ws.d_norm.addr),
                        out1: None,
                        out2: None,
                        partial_out: None,
                        n_out: 1,
                        hidden: h_i32,
                        eps,
                        batch_m: 1,
                    },
                )?;
            }

            inkling_moe_router_topk(
                &self.catalog,
                list,
                self.ws.d_norm.addr,
                lw.router_w.addr,
                lw.router_bias.opt_addr(),
                self.ws.d_expert_ids.addr,
                self.ws.d_expert_weights.addr,
                num_experts,
                h_i32,
                top_k,
                self.cfg.route_scale,
                self.ws.d_router_logits.addr,
                1,
                self.moe_top_p,
                self.moe_min_k as i32,
                track_keff.then_some(self.ws.d_moe_k_eff_accum.addr),
            )?;
            if lw.experts_gu_quant == TensorDType::Nvfp4G16 {
                xedeek_l0::Nvfp4Kernels::new(&self.catalog).moe_nvfp4_gate_up_swiglu(
                    list,
                    self.ws.d_norm.addr,
                    lw.experts_gate_up_w.addr,
                    lw.experts_gate_up_s.addr,
                    lw.experts_gu_gs.addr,
                    self.ws.d_expert_ids.addr,
                    self.ws.d_moe_mid.addr,
                    top_k,
                    moe_inter,
                    h_i32,
                    self.cfg.swiglu_gate_cap,
                    self.cfg.swiglu_up_cap,
                    0,
                    None,
                    &[],
                )?;
            } else {
                inkling_moe_gate_up_swiglu(
                    &self.catalog,
                    list,
                    self.ws.d_norm.addr,
                    lw.experts_gate_up_w.addr,
                    lw.experts_gate_up_s.addr,
                    self.ws.d_expert_ids.addr,
                    self.ws.d_moe_mid.addr,
                    top_k,
                    moe_inter,
                    h_i32,
                    self.cfg.swiglu_gate_cap,
                    self.cfg.swiglu_up_cap,
                )?;
            }
            if lw.experts_dn_quant == TensorDType::Nvfp4G16 {
                xedeek_l0::Nvfp4Kernels::new(&self.catalog).moe_nvfp4_down_sconv_res(
                    list,
                    self.ws.d_moe_mid.addr,
                    lw.experts_down_w.addr,
                    lw.experts_down_s.addr,
                    lw.experts_dn_gs.addr,
                    self.ws.d_expert_ids.addr,
                    self.ws.d_expert_weights.addr,
                    lw.mlp_sconv_w.addr,
                    mlp_sconv_ring.addr,
                    Some(self.ws.d_res_post_attn.addr),
                    self.ws.d_residual.addr,
                    top_k,
                    h_i32,
                    moe_inter,
                    pos_i32,
                    None,
                    0,
                    None,
                    &[],
                )?;
            } else {
                inkling_moe_down_sconv_res(
                    &self.catalog,
                    list,
                    self.ws.d_moe_mid.addr,
                    lw.experts_down_w.addr,
                    lw.experts_down_s.addr,
                    self.ws.d_expert_ids.addr,
                    self.ws.d_expert_weights.addr,
                    lw.mlp_sconv_w.addr,
                    mlp_sconv_ring.addr,
                    Some(self.ws.d_res_post_attn.addr),
                    self.ws.d_residual.addr,
                    top_k,
                    h_i32,
                    moe_inter,
                    pos_i32,
                    None,
                )?;
            }

            if capture_taps {
                if let Some(slot) = tap_slot_for_visit(visit_idx) {
                    copy_tap_to_dspark(
                        &self.workspace_arena,
                        self.dspark.as_mut(),
                        list,
                        self.ws.d_residual,
                        slot,
                        h_bytes,
                    )?;
                }
            }
        }

        if track_keff {
            self.moe_k_eff_calls += self.visits.len() as u64;
        }
        if !run_lm_head && !capture_taps {
            return Ok(());
        }

        inkling_depth_norm(
            &self.catalog,
            list,
            &DepthNormArgs {
                x: self.ws.d_residual.addr,
                blocks: Some(self.ws.d_block_states.addr),
                n_blocks: block_count as i32,
                queries: Some(self.d_output_query.addr),
                norm0: Some(self.d_final_norm.addr),
                norm1: None,
                norm2: None,
                out0: Some(self.ws.d_norm.addr),
                out1: None,
                out2: None,
                partial_out: None,
                n_out: 1,
                hidden: h_i32,
                eps,
                batch_m: 1,
            },
        )?;
        if capture_taps {
            copy_tap_to_dspark(
                &self.workspace_arena,
                self.dspark.as_mut(),
                list,
                self.ws.d_norm,
                3,
                h_bytes,
            )?;
            self.commit_dspark_ctx(1, INKLING_BATCH_M, pos)?;
        }
        if !run_lm_head {
            return Ok(());
        }
        let list = self.runtime.compute()?;
        dispatch_linear_f16(
            &self.catalog,
            list,
            self.lm_head_quant,
            self.ws.d_norm.addr,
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

    pub(crate) fn read_step_output(
        &mut self,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let list = self.runtime.compute()?;
        self.ws.d_out_token.copy_d2h(
            &self.workspace_arena,
            list,
            &mut self.h_io_buf,
            16,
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
            self.h_io_buf.as_bytes()[16..20]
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

pub(crate) fn copy_ws_d2d(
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
pub(crate) struct PreAttnStreamCfg {
    pub(crate) norm0: Option<u64>,
    pub(crate) norm1: Option<u64>,
    pub(crate) norm2: Option<u64>,
    pub(crate) out0: Option<u64>,
    pub(crate) out1: Option<u64>,
    pub(crate) out2: Option<u64>,
    pub(crate) n_out: i32,
}

pub(crate) fn pre_attn_stream_cfg(
    lw: &InklingLayerWeights,
    is_global: bool,
    use_prior: bool,
    in0: DevSlice,
    in1: DevSlice,
    in2: DevSlice,
    conv_out: DevSlice,
) -> PreAttnStreamCfg {
    if !is_global && !use_prior {
        PreAttnStreamCfg {
            norm0: Some(lw.attn_norm.addr),
            norm1: None,
            norm2: None,
            out0: Some(in0.addr),
            out1: None,
            out2: None,
            n_out: 1,
        }
    } else if is_global && !use_prior {
        PreAttnStreamCfg {
            norm0: Some(lw.attn_norm.addr),
            norm1: lw.k_in_norm.opt_addr(),
            norm2: lw.v_in_norm.opt_addr(),
            out0: Some(in0.addr),
            out1: Some(in1.addr),
            out2: Some(in2.addr),
            n_out: 3,
        }
    } else if is_global {
        PreAttnStreamCfg {
            norm0: None,
            norm1: None,
            norm2: None,
            out0: Some(in0.addr),
            out1: Some(in1.addr),
            out2: Some(in2.addr),
            n_out: 3,
        }
    } else {
        PreAttnStreamCfg {
            norm0: None,
            norm1: None,
            norm2: None,
            out0: Some(conv_out.addr),
            out1: None,
            out2: None,
            n_out: 1,
        }
    }
}

pub(crate) const fn tap_slot_for_visit(visit_idx: usize) -> Option<usize> {
    match visit_idx {
        4 => Some(0),
        22 => Some(1),
        40 => Some(2),
        _ => None,
    }
}

pub(crate) fn copy_tap_to_dspark(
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
    let hidden_bytes = (ds.d_delta_h.alloc.size).max(1);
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

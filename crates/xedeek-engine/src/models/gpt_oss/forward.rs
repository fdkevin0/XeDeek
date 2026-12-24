//! GPU forward pass (decode `M=1` and chunked prefill `M<=256`) for `GptOssTarget` (`MXFP4_G32`).

use xedeek_l0::{
    Gqa64SinkKernels, MiscKernels, Mxfp4Kernels, TypedQ8LinearArgs, TypedResidual, W4a16Kernels,
};

use crate::causal_target::ExpertQuant;
use crate::models::causal::{rmsnorm_f16_typed, run_prefill_chunks, update_l1_cached_tokens};
use crate::models::loader::stage_embed_to_dev;
use crate::moe::{
    build_prefill_hot_meta_dev, dispatch_grouped_moe_pair, dispatch_m1_moe_pair,
    resident_prefill_max_groups, GroupedMoeDispatch, GroupedMoeIo, HotExpertAddrs, HotExpertBiases,
    M1MoeDispatch, MoeActivation, MoeMetaAddrs, MoeMetaTarget,
};
use crate::EngineError;

use super::state::{GptOssTarget, GPT_OSS_SWIGLU_ALPHA};

impl GptOssTarget {
    /// Runs chunked prefill across `tokens` starting at `pos_start`.
    pub(crate) fn prefill_tokens(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let (max_ctx, chunk_m) = (self.max_ctx, self.prefill_chunk_m);
        run_prefill_chunks(
            "GptOssTarget",
            tokens,
            pos_start,
            (max_ctx, chunk_m),
            compute_last,
            want_logits,
            |chunk, pos, comp_last, logits| self.forward_chunk(chunk, pos, comp_last, logits),
        )
    }

    /// Executes one contiguous token chunk (`1 <= tokens.len() <= prefill_chunk_m`).
    pub(crate) fn forward_chunk(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let m = tokens.len();
        if m == 0 || m > self.prefill_chunk_m {
            return Err(EngineError::Runtime(format!(
                "GptOssTarget::forward_chunk invalid m={m} (max={})",
                self.prefill_chunk_m
            )));
        }
        if pos_start + m > self.max_ctx {
            return Err(EngineError::Runtime(format!(
                "position {} exceeds max_ctx={}",
                pos_start + m,
                self.max_ctx
            )));
        }

        let hidden = self.cfg.hidden_size as usize;
        let needs_pad = self.pad_k > hidden;

        {
            let list = self.runtime.compute()?;
            stage_embed_to_dev(
                &self.embed_tokens_f16,
                self.cfg.vocab_size,
                hidden,
                tokens,
                &mut self.ws.h_embed_stage,
                &mut self.ws_arena,
                list,
                self.ws.d_residual,
            )?;
        }

        for l in 0..self.layers.len() {
            self.dispatch_layer_attention(l, m, pos_start)?;
            self.dispatch_layer_moe(l, m)?;
        }

        // Record resident KV prefix state for exact L1 multi-turn prefix cache reuse.
        if pos_start == 0 {
            self.kv_high_water = 0;
        }
        update_l1_cached_tokens(&mut self.cached_tokens, pos_start, tokens);
        self.kv_high_water = self.kv_high_water.max(pos_start + m);

        // Final RMSNorm + LM head on the last token of the chunk.
        // Non-final chunks must synchronize before returning so the next chunk's
        // `stage_embed_rows` does not overwrite `h_embed_stage` while `copy_h2d` is queued.
        if !compute_last {
            self.runtime.compute()?.synchronize()?;
            return Ok((0, None));
        }
        let last_res = self.ws.d_residual.offset_bytes((m - 1) * hidden * 2);
        self.rmsnorm_into_norm_or_pad(last_res, self.final_norm, 1, needs_pad)?;
        let list = self.runtime.compute()?;
        let lm_in = if needs_pad {
            self.ws
                .d_norm_pad_m1
                .typed_subslice_ref::<u16>(0, self.pad_k)?
        } else {
            self.ws
                .d_norm
                .as_typed_ref::<u16>(&self.ws_arena, self.pad_k)?
        };
        self.lm_head
            .forward_last_token(&self.catalog, list, lm_in, want_logits)
    }

    fn rmsnorm_into_norm_or_pad(
        &mut self,
        src: crate::causal_target::DevSlice,
        weight: crate::causal_target::DevSlice,
        m: usize,
        use_pad_m1: bool,
    ) -> Result<(), EngineError> {
        let hidden = self.cfg.hidden_size as usize;
        let list = self.runtime.compute()?;
        if use_pad_m1 {
            let x_buf = src.as_typed_ref::<u16>(&self.ws_arena, hidden)?;
            let w_buf = weight.as_typed_ref::<f32>(&self.weight_arena, hidden)?;
            let out_buf = self.ws.d_norm_pad_m1.typed_subslice_mut::<u16>(0, hidden)?;
            MiscKernels::new(&self.catalog).rmsnorm(
                list,
                x_buf,
                w_buf,
                out_buf,
                1,
                hidden as i32,
                self.cfg.rms_norm_eps,
                None,
                &[],
            )?;
            return Ok(());
        }
        rmsnorm_f16_typed(
            &self.catalog,
            list,
            &mut self.ws_arena,
            &self.weight_arena,
            src,
            weight,
            self.ws.d_norm,
            m as i32,
            hidden as i32,
            self.cfg.rms_norm_eps,
        )?;
        Ok(())
    }

    fn dispatch_layer_qkv_proj(&mut self, layer_idx: usize, m: usize) -> Result<(), EngineError> {
        let lw = self.layers[layer_idx];
        let hidden = self.cfg.hidden_size as usize;
        let needs_pad = self.pad_k > hidden;
        let m_i32 = m as i32;
        // On M=1 decode, write directly into `d_norm_pad_m1` whose `[hidden..pad_k]` tail
        // is permanently zero-initialized at load time (eliminates 24 zero_pad launches/tok).
        let use_pad_m1 = needs_pad && m == 1;
        self.rmsnorm_into_norm_or_pad(self.ws.d_residual, lw.input_ln, m, use_pad_m1)?;
        let list = self.runtime.compute()?;
        if needs_pad && m > 1 {
            Gqa64SinkKernels::new(&self.catalog).zero_pad_rows_f16(
                list,
                self.ws.d_norm.addr,
                self.ws.d_norm_pad.addr,
                m_i32,
                hidden as i32,
                self.pad_k as i32,
                None,
                &[],
            )?;
            lw.qkv.linear_f16(
                &self.catalog,
                list,
                &self.weight_arena,
                &mut self.ws_arena,
                (self.ws.d_norm_pad, self.ws.d_qkv),
                m_i32,
            )?;
        } else if use_pad_m1 {
            let x_buf = self
                .ws
                .d_norm_pad_m1
                .typed_subslice_ref::<u16>(0, self.pad_k)?;
            let out_buf = self
                .ws
                .d_qkv
                .as_typed_mut::<u16>(&mut self.ws_arena, lw.qkv.out_features as usize)?;
            lw.qkv.borrow(&self.weight_arena)?.dispatch(
                &self.catalog,
                list,
                x_buf,
                out_buf,
                TypedResidual::None,
                m_i32,
            )?;
        } else {
            lw.qkv.linear_f16(
                &self.catalog,
                list,
                &self.weight_arena,
                &mut self.ws_arena,
                (self.ws.d_norm, self.ws.d_qkv),
                m_i32,
            )?;
        }
        Ok(())
    }

    fn dispatch_layer_attention(
        &mut self,
        layer_idx: usize,
        m: usize,
        pos_start: usize,
    ) -> Result<(), EngineError> {
        let lw = self.layers[layer_idx];
        let n_heads = self.cfg.num_attention_heads as i32;
        let n_kv = self.cfg.num_key_value_heads as i32;
        let m_i32 = m as i32;

        self.dispatch_layer_qkv_proj(layer_idx, m)?;
        let gqa = Gqa64SinkKernels::new(&self.catalog);
        let list = self.runtime.compute()?;

        let page_table = self.ws.d_page_table.device_addr();
        let (swa_window, swa_ring_cap) = lw.window.kernel_args();
        gqa.qkv_bias_rope_kvwrite_64(
            list,
            &xedeek_l0::QkvBiasRopeKvwrite64Params {
                qkv: self.ws.d_qkv.addr,
                qkv_bias: lw.qkv_bias.opt_addr().unwrap_or(0),
                rope_cos: self.ws.d_rope_cos.device_addr(),
                rope_sin: self.ws.d_rope_sin.device_addr(),
                q_out: self.ws.d_q_rot.addr,
                k_pages: lw.k_pages.addr,
                k_scales: lw.k_scales.addr,
                v_pages: lw.v_pages.addr,
                v_scales: lw.v_scales.addr,
                page_table,
                pos_start: pos_start as i32,
                n_heads,
                n_kv,
                swa_ring_cap,
                ..Default::default()
            },
            m_i32,
            None,
            &[],
        )?;

        let gqa_args = xedeek_l0::Gqa64SinkParams {
            q_rot: self.ws.d_q_rot.addr,
            k_pages: lw.k_pages.addr,
            k_scales: lw.k_scales.addr,
            v_pages: lw.v_pages.addr,
            v_scales: lw.v_scales.addr,
            page_table,
            sinks: lw.sinks.opt_addr().unwrap_or(0),
            out: self.ws.d_attn_out.addr,
            m: m_i32,
            pos_start: pos_start as i32,
            n_heads,
            n_kv,
            swa_window,
            swa_ring_cap,
            ..Default::default()
        };
        if m == 1 {
            gqa.gqa64_sink_decode(list, &gqa_args, None, &[])?;
        } else {
            gqa.gqa64_sink_prefill(list, &gqa_args, None, &[])?;
        }

        let (o_out, o_in) = (
            lw.o_proj.out_features as usize,
            lw.o_proj.in_features as usize,
        );
        let mut scope = self.ws_arena.disjoint_scope();
        let x = self.ws.d_attn_out.borrow_ref::<u16>(&mut scope, m * o_in)?;
        let out = self
            .ws
            .d_residual
            .borrow_mut::<u16>(&mut scope, m * o_out)?;
        let qweight = lw
            .o_proj
            .w
            .as_typed_ref::<u32>(&self.weight_arena, o_out * (o_in / 4))?;
        let scales = lw
            .o_proj
            .s
            .as_typed_ref::<u16>(&self.weight_arena, o_out * (o_in / 128))?;
        let bias = (lw.o_bias.addr != 0)
            .then(|| lw.o_bias.as_typed_ref::<u16>(&self.weight_arena, o_out))
            .transpose()?;
        W4a16Kernels::new(&self.catalog).q8_g128_linear_f16(
            list,
            TypedQ8LinearArgs {
                x,
                qweight,
                scales,
                out,
                m: m_i32,
                out_features: lw.o_proj.out_features,
                in_features: lw.o_proj.in_features,
                bias,
                residual: TypedResidual::InPlace,
            },
            None,
            &[],
        )?;
        Ok(())
    }

    fn dispatch_layer_moe_router(&mut self, layer_idx: usize, m: usize) -> Result<(), EngineError> {
        let lw = self.layers[layer_idx];
        let list = self.runtime.compute()?;
        rmsnorm_f16_typed(
            &self.catalog,
            list,
            &mut self.ws_arena,
            &self.weight_arena,
            self.ws.d_residual,
            lw.post_ln,
            self.ws.d_norm,
            m as i32,
            self.cfg.hidden_size as i32,
            self.cfg.rms_norm_eps,
        )?;
        let (ws, cat) = (&self.ws, &self.catalog);
        Mxfp4Kernels::new(cat).gpt_oss_router_topk(
            list,
            &xedeek_l0::GptOssRouterArgs {
                x: ws.d_norm.addr,
                router_w: lw.router_w.addr,
                router_bias: lw.router_bias.opt_addr(),
                out_ids: ws.d_router_ids.addr,
                out_wts: ws.d_router_wts.addr,
                num_experts: self.cfg.num_experts as i32,
                hidden: self.cfg.hidden_size as i32,
                top_k: self.cfg.num_experts_per_tok as i32,
                m: m as i32,
            },
            None,
            &[],
        )?;
        Ok(())
    }

    fn dispatch_layer_moe(&mut self, layer_idx: usize, m: usize) -> Result<(), EngineError> {
        self.dispatch_layer_moe_router(layer_idx, m)?;
        let lw = self.layers[layer_idx];
        let (num_e, top_k) = (
            self.cfg.num_experts as usize,
            self.cfg.num_experts_per_tok as usize,
        );
        let (hi, ii) = (
            self.cfg.hidden_size as i32,
            self.cfg.moe_intermediate_size as i32,
        );
        let addrs = MoeMetaAddrs {
            slots: self.ws.d_grp_slots.addr,
            cnt: self.ws.d_grp_cnt.addr,
            tids: self.ws.d_grp_tok_ids.addr,
            pids: self.ws.d_grp_pair_ids.addr,
            wts: self.ws.d_grp_wts.addr,
            hcnt: self.ws.d_tok_cnt.addr,
            hpids: self.ws.d_tok_pair_ids.addr,
        };
        let (ws, cat, list) = (&self.ws, &self.catalog, self.runtime.compute()?);
        let act = MoeActivation::GptOssSwiGlu {
            alpha: GPT_OSS_SWIGLU_ALPHA,
            limit: self.cfg.swiglu_limit,
        };
        let weights = HotExpertAddrs {
            gu_qw: lw.experts_gu_qw.addr,
            gu_sc: lw.experts_gu_sc.addr,
            dn_qw: lw.experts_dn_qw.addr,
            dn_sc: lw.experts_dn_sc.addr,
            ..Default::default()
        };
        let biases = HotExpertBiases {
            gu: lw.experts_gu_bias.opt_addr(),
            dn: lw.experts_dn_bias.opt_addr(),
        };
        let (quants, res) = (
            (ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32),
            ws.d_residual.addr,
        );
        if m == 1 {
            let d = M1MoeDispatch {
                quants,
                activation: act,
                weights,
                biases,
                x: ws.d_norm.addr,
                mid: ws.d_moe_mid.addr,
                y: res,
                active_ids: ws.d_router_ids.addr,
                active_wts: ws.d_router_wts.addr,
                num_active: top_k as i32,
                hidden: hi,
                inter: ii,
                residual_add: Some(res),
                ..Default::default()
            };
            return Ok(dispatch_m1_moe_pair(cat, list, &d, None)?);
        }
        let max_g = resident_prefill_max_groups(m, top_k, num_e);
        if max_g == 0 {
            return Ok(());
        }
        let meta = build_prefill_hot_meta_dev(
            cat,
            list,
            (ws.d_router_ids.addr, ws.d_router_wts.addr, None),
            ws.d_slot_table_identity.device_addr(),
            MoeMetaTarget::Split(addrs),
            (m, num_e, top_k, max_g),
        )?;
        let d = GroupedMoeDispatch {
            quants,
            activation: act,
            weights,
            biases,
            meta,
            io: GroupedMoeIo {
                x: ws.d_norm.addr,
                mid: ws.d_moe_mid.addr,
                pair_out: ws.d_pair_out.addr,
                y: res,
                residual_add: Some(res),
            },
            m: m as i32,
            hidden: hi,
            inter: ii,
        };
        Ok(dispatch_grouped_moe_pair(cat, list, &d, None)?)
    }
}

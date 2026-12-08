//! GPU forward pass (decode `M=1` and chunked prefill `M<=256`) for `GptOssTarget` (`MXFP4_G32`).

use xedeek_l0::{Gqa64SinkKernels, MiscKernels, MoeKernels, Mxfp4Kernels, W4a16Kernels};

use crate::flash_next::moe_packs::{MAX_ROUTED_EXPERTS_CAP, PREFILL_META_GROUP_STRIDE};
use crate::flash_next::prefill::moe::resident_prefill_max_groups;
use crate::qwen3_dense::stage_embed_rows;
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
        if tokens.is_empty() {
            return Err(EngineError::Runtime(
                "GptOssTarget::prefill_tokens requires non-empty tokens".into(),
            ));
        }
        if pos_start + tokens.len() > self.max_ctx {
            return Err(EngineError::Runtime(format!(
                "sequence length {} exceeds max_ctx={}",
                pos_start + tokens.len(),
                self.max_ctx
            )));
        }
        let mut out = (0i32, None);
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk_len = (tokens.len() - offset).min(self.prefill_chunk_m);
            let is_last = offset + chunk_len == tokens.len();
            out = self.forward_chunk(
                &tokens[offset..offset + chunk_len],
                pos_start + offset,
                compute_last && is_last,
                want_logits && is_last,
            )?;
            offset += chunk_len;
        }
        Ok(out)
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
        let inter = self.cfg.moe_intermediate_size as usize;
        let n_heads = self.cfg.num_attention_heads as i32;
        let n_kv = self.cfg.num_key_value_heads as i32;
        let num_experts = self.cfg.num_experts as usize;
        let top_k = self.cfg.num_experts_per_tok as usize;
        let eps = self.cfg.rms_norm_eps;
        let swiglu_limit = self.cfg.swiglu_limit;
        let needs_pad = self.pad_k > hidden;
        let m_i32 = m as i32;

        // 1. Stage embedding rows on host -> H2D into `d_residual`.
        let emb_bytes = stage_embed_rows(
            &self.embed_tokens_f16,
            self.cfg.vocab_size,
            hidden,
            tokens,
            &mut self.ws.h_embed_stage,
        )?;
        {
            let list = self.runtime.compute()?;
            self.ws.d_residual.copy_h2d(
                &mut self.ws_arena,
                list,
                &self.ws.h_embed_stage,
                0,
                emb_bytes,
                None,
                &[],
            )?;
        }

        let rope_cos_addr = self.ws.d_rope_cos.device_addr();
        let rope_sin_addr = self.ws.d_rope_sin.device_addr();
        let page_table_addr = self.ws.d_page_table.device_addr();

        // 2. Transformer layers.
        for l in 0..self.layers.len() {
            let lw = self.layers[l];
            {
                let misc = MiscKernels::new(&self.catalog);
                let gqa = Gqa64SinkKernels::new(&self.catalog);
                let mxfp4 = Mxfp4Kernels::new(&self.catalog);
                let list = self.runtime.compute()?;

                // Attention pre-norm + optional K zero-padding -> QKV Q8_0 linear (XMX DPAS for M>8).
                // On M=1 decode, write directly into `d_norm_pad_m1` whose `[hidden..pad_k]` tail
                // is permanently zero-initialized at load time (eliminates 24 zero_pad launches/tok).
                let qkv_in_addr = if needs_pad && m == 1 {
                    let dst = self.ws.d_norm_pad_m1.device_addr();
                    misc.rmsnorm(
                        list,
                        self.ws.d_residual.addr,
                        lw.input_ln.addr,
                        dst,
                        1,
                        hidden as i32,
                        eps,
                        None,
                        &[],
                    )?;
                    dst
                } else {
                    misc.rmsnorm(
                        list,
                        self.ws.d_residual.addr,
                        lw.input_ln.addr,
                        self.ws.d_norm.addr,
                        m_i32,
                        hidden as i32,
                        eps,
                        None,
                        &[],
                    )?;
                    if needs_pad {
                        gqa.zero_pad_rows_f16(
                            list,
                            self.ws.d_norm.addr,
                            self.ws.d_norm_pad.addr,
                            m_i32,
                            hidden as i32,
                            self.pad_k as i32,
                            None,
                            &[],
                        )?;
                        self.ws.d_norm_pad.addr
                    } else {
                        self.ws.d_norm.addr
                    }
                };
                lw.qkv
                    .linear_f16(&self.catalog, list, qkv_in_addr, self.ws.d_qkv.addr, m_i32)?;

                // QKV bias + YaRN RoPE + Q8_0 KV cache write (SWA ring or full-attn paged).
                gqa.qkv_bias_rope_kvwrite_64(
                    list,
                    self.ws.d_qkv.addr,
                    lw.qkv_bias.opt_addr(),
                    rope_cos_addr,
                    rope_sin_addr,
                    self.ws.d_q_rot.addr,
                    lw.k_pages.addr,
                    lw.k_scales.addr,
                    lw.v_pages.addr,
                    lw.v_scales.addr,
                    page_table_addr,
                    m_i32,
                    pos_start as i32,
                    n_heads,
                    n_kv,
                    lw.swa_ring_cap,
                    None,
                    &[],
                )?;

                // GQA head_dim=64 attention with SWA + learned softmax sink.
                if m == 1 {
                    gqa.gqa64_sink_decode(
                        list,
                        self.ws.d_q_rot.addr,
                        lw.k_pages.addr,
                        lw.k_scales.addr,
                        lw.v_pages.addr,
                        lw.v_scales.addr,
                        page_table_addr,
                        lw.sinks.opt_addr(),
                        self.ws.d_attn_out.addr,
                        pos_start as i32,
                        n_heads,
                        n_kv,
                        lw.swa_window,
                        lw.swa_ring_cap,
                        None,
                        &[],
                    )?;
                } else {
                    gqa.gqa64_sink_prefill(
                        list,
                        self.ws.d_q_rot.addr,
                        lw.k_pages.addr,
                        lw.k_scales.addr,
                        lw.v_pages.addr,
                        lw.v_scales.addr,
                        page_table_addr,
                        lw.sinks.opt_addr(),
                        self.ws.d_attn_out.addr,
                        m_i32,
                        pos_start as i32,
                        n_heads,
                        n_kv,
                        lw.swa_window,
                        lw.swa_ring_cap,
                        None,
                        &[],
                    )?;
                }

                // O-proj Q8_0 with fused bias + in-place residual add (1 launch on decode & prefill).
                W4a16Kernels::new(&self.catalog).q8_g128_linear_f16_bias_residual(
                    list,
                    self.ws.d_attn_out.addr,
                    lw.o_proj.w.addr,
                    lw.o_proj.s.addr,
                    self.ws.d_residual.addr,
                    m_i32,
                    lw.o_proj.out_features,
                    lw.o_proj.in_features,
                    lw.o_bias.opt_addr(),
                    Some(self.ws.d_residual.addr),
                    None,
                    &[],
                )?;

                // Post-attention RMSNorm + Router Top-K + Softmax(Top-K).
                misc.rmsnorm(
                    list,
                    self.ws.d_residual.addr,
                    lw.post_ln.addr,
                    self.ws.d_norm.addr,
                    m_i32,
                    hidden as i32,
                    eps,
                    None,
                    &[],
                )?;
                mxfp4.gpt_oss_router_topk(
                    list,
                    self.ws.d_norm.addr,
                    lw.router_w.addr,
                    lw.router_bias.opt_addr(),
                    self.ws.d_router_ids.addr,
                    self.ws.d_router_wts.addr,
                    num_experts as i32,
                    hidden as i32,
                    top_k as i32,
                    m_i32,
                    None,
                    &[],
                )?;

                // MoE MXFP4_G32 execution: M=1 direct decode vs M>=2 grouped XMX DPAS.
                if m == 1 {
                    mxfp4.moe_mxfp4_gate_up_swiglu(
                        list,
                        self.ws.d_norm.addr,
                        lw.experts_gu_qw.addr,
                        lw.experts_gu_sc.addr,
                        lw.experts_gu_bias.opt_addr(),
                        self.ws.d_router_ids.addr,
                        self.ws.d_moe_mid.addr,
                        top_k as i32,
                        inter as i32,
                        hidden as i32,
                        GPT_OSS_SWIGLU_ALPHA,
                        swiglu_limit,
                        None,
                        &[],
                    )?;
                    mxfp4.moe_mxfp4_down_accum(
                        list,
                        self.ws.d_moe_mid.addr,
                        lw.experts_dn_qw.addr,
                        lw.experts_dn_sc.addr,
                        lw.experts_dn_bias.opt_addr(),
                        self.ws.d_router_ids.addr,
                        self.ws.d_router_wts.addr,
                        self.ws.d_residual.addr,
                        top_k as i32,
                        hidden as i32,
                        inter as i32,
                        Some(self.ws.d_residual.addr),
                        None,
                        &[],
                    )?;
                }
            }

            if m > 1 {
                self.dispatch_grouped_mxfp4_moe(l, m, num_experts, top_k, hidden, inter)?;
            }
        }

        // 3. Record resident KV prefix state for exact L1 multi-turn prefix cache reuse.
        if pos_start == 0 {
            self.cached_tokens.clear();
            self.kv_high_water = 0;
        } else if pos_start < self.cached_tokens.len() {
            self.cached_tokens.truncate(pos_start);
        }
        if self.cached_tokens.len() == pos_start {
            self.cached_tokens.extend_from_slice(tokens);
        } else {
            self.cached_tokens.clear();
        }
        self.kv_high_water = self.kv_high_water.max(pos_start + m);

        // 4. Final RMSNorm + LM head on the last token of the chunk.
        //    Non-final chunks must synchronize before returning so the next chunk's
        //    `stage_embed_rows` does not overwrite `h_embed_stage` while `copy_h2d` is queued.
        if !compute_last {
            self.runtime.compute()?.synchronize()?;
            return Ok((0, None));
        }
        let last_res_addr = self.ws.d_residual.addr + (((m - 1) * hidden * 2) as u64);
        let misc = MiscKernels::new(&self.catalog);
        let list = self.runtime.compute()?;
        let lm_in_addr = if needs_pad {
            let dst = self.ws.d_norm_pad_m1.device_addr();
            misc.rmsnorm(
                list,
                last_res_addr,
                self.final_norm.addr,
                dst,
                1,
                hidden as i32,
                eps,
                None,
                &[],
            )?;
            dst
        } else {
            misc.rmsnorm(
                list,
                last_res_addr,
                self.final_norm.addr,
                self.ws.d_norm.addr,
                1,
                hidden as i32,
                eps,
                None,
                &[],
            )?;
            self.ws.d_norm.addr
        };
        self.lm_head
            .forward_last_token(&self.catalog, list, lm_in_addr, want_logits)
    }

    fn dispatch_grouped_mxfp4_moe(
        &mut self,
        layer_idx: usize,
        m: usize,
        num_experts: usize,
        top_k: usize,
        hidden: usize,
        inter: usize,
    ) -> Result<(), EngineError> {
        let max_groups = resident_prefill_max_groups(m, top_k, num_experts);
        if max_groups == 0 {
            return Ok(());
        }
        let lw = self.layers[layer_idx];
        let moe = MoeKernels::new(&self.catalog);
        let mxfp4 = Mxfp4Kernels::new(&self.catalog);
        let list = self.runtime.compute()?;

        // Zero-sync device-side MoE token bucketing (eliminates per-layer D2H + sync + H2D).
        moe.moe_build_prefill_hot_meta_dev(
            list,
            self.ws.d_router_ids.addr,
            self.ws.d_router_wts.addr,
            None,
            self.ws.d_slot_table_identity.device_addr(),
            self.ws.d_grp_slots.addr,
            self.ws.d_grp_cnt.addr,
            self.ws.d_grp_tok_ids.addr,
            self.ws.d_grp_pair_ids.addr,
            self.ws.d_grp_wts.addr,
            self.ws.d_tok_cnt.addr,
            self.ws.d_tok_pair_ids.addr,
            m as i32,
            num_experts as i32,
            top_k as i32,
            max_groups as i32,
            None,
            &[],
        )?;

        mxfp4.moe_mxfp4_gate_up_swiglu_grouped(
            list,
            self.ws.d_norm.addr,
            lw.experts_gu_qw.addr,
            lw.experts_gu_sc.addr,
            lw.experts_gu_bias.opt_addr(),
            self.ws.d_grp_slots.addr,
            self.ws.d_grp_cnt.addr,
            self.ws.d_grp_tok_ids.addr,
            self.ws.d_grp_pair_ids.addr,
            self.ws.d_moe_mid.addr,
            max_groups as i32,
            PREFILL_META_GROUP_STRIDE as i32,
            inter as i32,
            hidden as i32,
            GPT_OSS_SWIGLU_ALPHA,
            self.cfg.swiglu_limit,
            None,
            &[],
        )?;
        mxfp4.moe_mxfp4_down_grouped_accum(
            list,
            self.ws.d_moe_mid.addr,
            lw.experts_dn_qw.addr,
            lw.experts_dn_sc.addr,
            lw.experts_dn_bias.opt_addr(),
            self.ws.d_grp_slots.addr,
            self.ws.d_grp_cnt.addr,
            self.ws.d_grp_pair_ids.addr,
            self.ws.d_grp_wts.addr,
            self.ws.d_tok_cnt.addr,
            self.ws.d_tok_pair_ids.addr,
            self.ws.d_pair_out.addr,
            self.ws.d_residual.addr,
            m as i32,
            MAX_ROUTED_EXPERTS_CAP as i32,
            max_groups as i32,
            PREFILL_META_GROUP_STRIDE as i32,
            hidden as i32,
            inter as i32,
            Some(self.ws.d_residual.addr),
            None,
            &[],
        )?;
        Ok(())
    }
}

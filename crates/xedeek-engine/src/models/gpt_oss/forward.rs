//! GPU forward pass (decode `M=1` and chunked prefill `M<=256`) for `GptOssTarget` (`MXFP4_G32`).

use xedeek_l0::{Gqa64SinkKernels, MoeKernels, Mxfp4Kernels, W4a16Kernels};

use crate::flash_next::moe_packs::{MAX_ROUTED_EXPERTS_CAP, PREFILL_META_GROUP_STRIDE};
use crate::flash_next::prefill::moe::resident_prefill_max_groups;
use crate::models::causal::{rmsnorm_f16, run_prefill_chunks, update_l1_cached_tokens};
use crate::models::loader::stage_embed_to_dev;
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
            max_ctx,
            chunk_m,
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
        let inter = self.cfg.moe_intermediate_size as usize;
        let n_heads = self.cfg.num_attention_heads as i32;
        let n_kv = self.cfg.num_key_value_heads as i32;
        let num_experts = self.cfg.num_experts as usize;
        let top_k = self.cfg.num_experts_per_tok as usize;
        let eps = self.cfg.rms_norm_eps;
        let swiglu_limit = self.cfg.swiglu_limit;
        let needs_pad = self.pad_k > hidden;
        let m_i32 = m as i32;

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

        let rope_cos_addr = self.ws.d_rope_cos.device_addr();
        let rope_sin_addr = self.ws.d_rope_sin.device_addr();
        let page_table_addr = self.ws.d_page_table.device_addr();

        // 2. Transformer layers.
        for l in 0..self.layers.len() {
            let lw = self.layers[l];
            {
                let gqa = Gqa64SinkKernels::new(&self.catalog);
                let mxfp4 = Mxfp4Kernels::new(&self.catalog);
                let list = self.runtime.compute()?;

                // Attention pre-norm + optional K zero-padding -> QKV Q8_0 linear (XMX DPAS for M>8).
                // On M=1 decode, write directly into `d_norm_pad_m1` whose `[hidden..pad_k]` tail
                // is permanently zero-initialized at load time (eliminates 24 zero_pad launches/tok).
                let norm_dst = if needs_pad && m == 1 {
                    self.ws.d_norm_pad_m1.device_addr()
                } else {
                    self.ws.d_norm.addr
                };
                rmsnorm_f16(
                    &self.catalog,
                    list,
                    self.ws.d_residual.addr,
                    lw.input_ln.addr,
                    norm_dst,
                    m_i32,
                    hidden as i32,
                    eps,
                )?;
                let qkv_in_addr = if needs_pad && m > 1 {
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
                    norm_dst
                };
                lw.qkv
                    .linear_f16(&self.catalog, list, qkv_in_addr, self.ws.d_qkv.addr, m_i32)?;

                let kv = xedeek_l0::PagedKvBufs {
                    k_pages: lw.k_pages.addr,
                    k_scales: lw.k_scales.addr,
                    v_pages: lw.v_pages.addr,
                    v_scales: lw.v_scales.addr,
                    page_table: page_table_addr,
                };
                let (swa_window, swa_ring_cap) = lw.window.kernel_args();
                gqa.qkv_bias_rope_kvwrite_64(
                    list,
                    &xedeek_l0::QkvBiasRopeKvwrite64Args {
                        qkv: self.ws.d_qkv.addr,
                        qkv_bias: lw.qkv_bias.opt_addr(),
                        rope_cos: rope_cos_addr,
                        rope_sin: rope_sin_addr,
                        q_out: self.ws.d_q_rot.addr,
                        kv,
                        m: m_i32,
                        pos_start: pos_start as i32,
                        n_heads,
                        n_kv,
                        swa_ring_cap,
                    },
                    None,
                    &[],
                )?;

                // GQA head_dim=64 attention with SWA + learned softmax sink.
                let gqa_args = xedeek_l0::Gqa64SinkArgs {
                    q_rot: self.ws.d_q_rot.addr,
                    kv,
                    sinks: lw.sinks.opt_addr(),
                    out: self.ws.d_attn_out.addr,
                    m: m_i32,
                    pos: pos_start as i32,
                    n_heads,
                    n_kv,
                    swa_window,
                    swa_ring_cap,
                };
                if m == 1 {
                    gqa.gqa64_sink_decode(list, &gqa_args, None, &[])?;
                } else {
                    gqa.gqa64_sink_prefill(list, &gqa_args, None, &[])?;
                }

                // O-proj Q8_0 with fused bias + in-place residual add (1 launch on decode & prefill).
                W4a16Kernels::new(&self.catalog).q8_g128_linear_f16_bias_residual(
                    list,
                    &xedeek_l0::Q8LinearArgs {
                        x: self.ws.d_attn_out.addr,
                        qweight: lw.o_proj.w.addr,
                        scales: lw.o_proj.s.addr,
                        out: self.ws.d_residual.addr,
                        m: m_i32,
                        out_features: lw.o_proj.out_features,
                        in_features: lw.o_proj.in_features,
                        bias: lw.o_bias.opt_addr(),
                        residual_add: Some(self.ws.d_residual.addr),
                    },
                    None,
                    &[],
                )?;

                // Post-attention RMSNorm + Router Top-K + Softmax(Top-K).
                rmsnorm_f16(
                    &self.catalog,
                    list,
                    self.ws.d_residual.addr,
                    lw.post_ln.addr,
                    self.ws.d_norm.addr,
                    m_i32,
                    hidden as i32,
                    eps,
                )?;
                mxfp4.gpt_oss_router_topk(
                    list,
                    &xedeek_l0::GptOssRouterArgs {
                        x: self.ws.d_norm.addr,
                        router_w: lw.router_w.addr,
                        router_bias: lw.router_bias.opt_addr(),
                        out_ids: self.ws.d_router_ids.addr,
                        out_wts: self.ws.d_router_wts.addr,
                        num_experts: num_experts as i32,
                        hidden: hidden as i32,
                        top_k: top_k as i32,
                        m: m_i32,
                    },
                    None,
                    &[],
                )?;

                // MoE MXFP4_G32 execution: M=1 direct decode vs M>=2 grouped XMX DPAS.
                if m == 1 {
                    mxfp4.moe_mxfp4_gate_up_swiglu(
                        list,
                        &xedeek_l0::MoeMxfp4GateUpArgs {
                            x: self.ws.d_norm.addr,
                            experts_qw: lw.experts_gu_qw.addr,
                            experts_sc: lw.experts_gu_sc.addr,
                            experts_bias: lw.experts_gu_bias.opt_addr(),
                            active_expert_ids: self.ws.d_router_ids.addr,
                            out_mid: self.ws.d_moe_mid.addr,
                            num_active: top_k as i32,
                            inter: inter as i32,
                            hidden: hidden as i32,
                            alpha: GPT_OSS_SWIGLU_ALPHA,
                            limit: swiglu_limit,
                        },
                        None,
                        &[],
                    )?;
                    mxfp4.moe_mxfp4_down_accum(
                        list,
                        &xedeek_l0::MoeMxfp4DownAccumArgs {
                            x_mid: self.ws.d_moe_mid.addr,
                            experts_qw: lw.experts_dn_qw.addr,
                            experts_sc: lw.experts_dn_sc.addr,
                            experts_bias: lw.experts_dn_bias.opt_addr(),
                            active_expert_ids: self.ws.d_router_ids.addr,
                            active_expert_weights: self.ws.d_router_wts.addr,
                            y: self.ws.d_residual.addr,
                            num_active: top_k as i32,
                            hidden: hidden as i32,
                            inter: inter as i32,
                            residual_add: Some(self.ws.d_residual.addr),
                        },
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
            self.kv_high_water = 0;
        }
        update_l1_cached_tokens(&mut self.cached_tokens, pos_start, tokens);
        self.kv_high_water = self.kv_high_water.max(pos_start + m);

        // 4. Final RMSNorm + LM head on the last token of the chunk.
        //    Non-final chunks must synchronize before returning so the next chunk's
        //    `stage_embed_rows` does not overwrite `h_embed_stage` while `copy_h2d` is queued.
        if !compute_last {
            self.runtime.compute()?.synchronize()?;
            return Ok((0, None));
        }
        let last_res_addr = self.ws.d_residual.addr + (((m - 1) * hidden * 2) as u64);
        let list = self.runtime.compute()?;
        let lm_in_addr = if needs_pad {
            self.ws.d_norm_pad_m1.device_addr()
        } else {
            self.ws.d_norm.addr
        };
        rmsnorm_f16(
            &self.catalog,
            list,
            last_res_addr,
            self.final_norm.addr,
            lm_in_addr,
            1,
            hidden as i32,
            eps,
        )?;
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

        let groups = xedeek_l0::MoeGroupBufs {
            slots: self.ws.d_grp_slots.addr,
            tok_cnt: self.ws.d_grp_cnt.addr,
            tok_ids: self.ws.d_grp_tok_ids.addr,
            pair_ids: self.ws.d_grp_pair_ids.addr,
            tok_wts: self.ws.d_grp_wts.addr,
        };
        // Zero-sync device-side MoE token bucketing (eliminates per-layer D2H + sync + H2D).
        moe.moe_build_prefill_hot_meta_dev(
            list,
            &xedeek_l0::MoeBuildPrefillHotMetaArgs {
                d_routed_ids: self.ws.d_router_ids.addr,
                d_routed_wts: self.ws.d_router_wts.addr,
                d_k_eff: None,
                d_slot_table_layer: self.ws.d_slot_table_identity.device_addr(),
                groups,
                tok_hot_cnt: self.ws.d_tok_cnt.addr,
                tok_hot_pair_ids: self.ws.d_tok_pair_ids.addr,
                m: m as i32,
                num_experts: num_experts as i32,
                top_k: top_k as i32,
                max_groups_bound: max_groups as i32,
            },
            None,
            &[],
        )?;

        mxfp4.moe_mxfp4_gate_up_swiglu_grouped(
            list,
            &xedeek_l0::MoeMxfp4GateUpGroupedArgs {
                x: self.ws.d_norm.addr,
                experts_qw: lw.experts_gu_qw.addr,
                experts_sc: lw.experts_gu_sc.addr,
                experts_bias: lw.experts_gu_bias.opt_addr(),
                groups,
                out_mid: self.ws.d_moe_mid.addr,
                num_groups: max_groups as i32,
                group_stride: PREFILL_META_GROUP_STRIDE as i32,
                inter: inter as i32,
                hidden: hidden as i32,
                alpha: GPT_OSS_SWIGLU_ALPHA,
                limit: self.cfg.swiglu_limit,
            },
            None,
            &[],
        )?;
        mxfp4.moe_mxfp4_down_grouped_accum(
            list,
            &xedeek_l0::MoeMxfp4DownGroupedStage1Args {
                x_mid: self.ws.d_moe_mid.addr,
                experts_qw: lw.experts_dn_qw.addr,
                experts_sc: lw.experts_dn_sc.addr,
                experts_bias: lw.experts_dn_bias.opt_addr(),
                groups,
                pair_out_half: self.ws.d_pair_out.addr,
                num_groups: max_groups as i32,
                group_stride: PREFILL_META_GROUP_STRIDE as i32,
                hidden: hidden as i32,
                inter: inter as i32,
            },
            &xedeek_l0::MoeDownReduceArgs {
                pair_out_half: self.ws.d_pair_out.addr,
                tok_hot_cnt: self.ws.d_tok_cnt.addr,
                tok_hot_pair_ids: self.ws.d_tok_pair_ids.addr,
                y: self.ws.d_residual.addr,
                m: m as i32,
                top_k: MAX_ROUTED_EXPERTS_CAP as i32,
                hidden: hidden as i32,
                residual_add: Some(self.ws.d_residual.addr),
            },
            None,
            &[],
        )?;
        Ok(())
    }
}

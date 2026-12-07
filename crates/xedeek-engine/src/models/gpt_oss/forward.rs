//! GPU forward pass (decode `M=1` and chunked prefill `M<=256`) for `GptOssTarget` (`MXFP4_G32`).

use bytemuck::cast_slice;
use xedeek_l0::{Gqa64SinkKernels, ImmediateList, KernelCatalog, MiscKernels, Mxfp4Kernels};

use crate::lm_head::LinearWeight;
use crate::qwen3_dense::stage_embed_rows;
use crate::EngineError;

use super::state::{GptOssTarget, GPT_OSS_SWIGLU_ALPHA};

/// Dispatches `Q8_0` linear projection in `M <= 8` strips so multi-token prefill uses the
/// SLM-cooperative `verify_slm` kernels (8x weight reuse per workgroup).
fn q8_linear_striped(
    catalog: &KernelCatalog,
    list: &mut ImmediateList,
    weight: &LinearWeight,
    x_base: u64,
    y_base: u64,
    m: usize,
) -> Result<(), EngineError> {
    let x_row_bytes = (weight.in_features as u64) * 2;
    let y_row_bytes = (weight.out_features as u64) * 2;
    let mut off = 0usize;
    while off < m {
        let strip = (m - off).min(8);
        weight.linear_f16(
            catalog,
            list,
            x_base + (off as u64) * x_row_bytes,
            y_base + (off as u64) * y_row_bytes,
            strip as i32,
        )?;
        off += strip;
    }
    Ok(())
}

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

                // Attention pre-norm + optional K zero-padding -> QKV Q8_0 linear.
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
                let qkv_in_addr = if needs_pad {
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
                };
                q8_linear_striped(
                    &self.catalog,
                    list,
                    &lw.qkv,
                    qkv_in_addr,
                    self.ws.d_qkv.addr,
                    m,
                )?;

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

                // O-proj Q8_0 + bias + residual add.
                q8_linear_striped(
                    &self.catalog,
                    list,
                    &lw.o_proj,
                    self.ws.d_attn_out.addr,
                    self.ws.d_o_out.addr,
                    m,
                )?;
                gqa.add_bias_residual_f16(
                    list,
                    self.ws.d_o_out.addr,
                    lw.o_bias.opt_addr(),
                    Some(self.ws.d_residual.addr),
                    self.ws.d_residual.addr,
                    m_i32,
                    hidden as i32,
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
        if !compute_last {
            return Ok((0, None));
        }
        let last_res_addr = self.ws.d_residual.addr + (((m - 1) * hidden * 2) as u64);
        let misc = MiscKernels::new(&self.catalog);
        let gqa = Gqa64SinkKernels::new(&self.catalog);
        let list = self.runtime.compute()?;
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
        let lm_in_addr = if needs_pad {
            gqa.zero_pad_rows_f16(
                list,
                self.ws.d_norm.addr,
                self.ws.d_norm_pad.addr,
                1,
                hidden as i32,
                self.pad_k as i32,
                None,
                &[],
            )?;
            self.ws.d_norm_pad.addr
        } else {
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
        let total_pairs = m * top_k;
        let pair_bytes = total_pairs * 4;
        {
            let list = self.runtime.compute()?;
            self.ws.d_router_ids.copy_d2h(
                &self.ws_arena,
                list,
                &mut self.ws.h_router_ids,
                0,
                pair_bytes,
                None,
                &[],
            )?;
            self.ws.d_router_wts.copy_d2h(
                &self.ws_arena,
                list,
                &mut self.ws.h_router_wts,
                0,
                pair_bytes,
                None,
                &[],
            )?;
            list.synchronize()?;
        }

        let ids_raw = &self.ws.h_router_ids.as_bytes()[..pair_bytes];
        let wts_raw = &self.ws.h_router_wts.as_bytes()[..pair_bytes];
        let mut buckets: Vec<Vec<(i32, i32, f32)>> = vec![Vec::new(); num_experts];
        for tok in 0..m {
            for k in 0..top_k {
                let pid = tok * top_k + k;
                let off = pid * 4;
                let eid = i32::from_le_bytes(
                    ids_raw[off..off + 4]
                        .try_into()
                        .map_err(|_| EngineError::Runtime("invalid router id slice".into()))?,
                );
                let wt = f32::from_le_bytes(
                    wts_raw[off..off + 4]
                        .try_into()
                        .map_err(|_| EngineError::Runtime("invalid router weight slice".into()))?,
                );
                if eid >= 0 && (eid as usize) < num_experts {
                    buckets[eid as usize].push((tok as i32, pid as i32, wt));
                }
            }
        }

        let active_experts: Vec<usize> = buckets
            .iter()
            .enumerate()
            .filter_map(|(e, b)| (!b.is_empty()).then_some(e))
            .collect();
        if active_experts.is_empty() {
            return Ok(());
        }
        let num_groups = active_experts.len();
        let group_stride = active_experts
            .iter()
            .map(|&e| buckets[e].len())
            .max()
            .unwrap_or(1);

        let mut grp_slots = Vec::with_capacity(num_groups);
        let mut grp_cnt = Vec::with_capacity(num_groups);
        let mut grp_tok_ids = vec![0i32; num_groups * group_stride];
        let mut grp_pair_ids = vec![0i32; num_groups * group_stride];
        let mut grp_wts = vec![0.0f32; num_groups * group_stride];

        for (g, &e) in active_experts.iter().enumerate() {
            let b = &buckets[e];
            grp_slots.push(e as i32);
            grp_cnt.push(b.len() as i32);
            let base = g * group_stride;
            for (j, &(tok, pid, wt)) in b.iter().enumerate() {
                grp_tok_ids[base + j] = tok;
                grp_pair_ids[base + j] = pid;
                grp_wts[base + j] = wt;
            }
        }
        let tok_cnt: Vec<i32> = vec![top_k as i32; m];
        let tok_pair_ids: Vec<i32> = (0..total_pairs as i32).collect();

        // Pack all i32 metadata arrays contiguously in `h_grp_i32` for zero extra allocations.
        let s_slots = grp_slots.len() * 4;
        let s_cnt = grp_cnt.len() * 4;
        let s_tok = grp_tok_ids.len() * 4;
        let s_pair = grp_pair_ids.len() * 4;
        let s_tcnt = tok_cnt.len() * 4;
        let s_tpid = tok_pair_ids.len() * 4;
        let off_cnt = s_slots;
        let off_tok = off_cnt + s_cnt;
        let off_pair = off_tok + s_tok;
        let off_tcnt = off_pair + s_pair;
        let off_tpid = off_tcnt + s_tcnt;
        {
            let dst = self.ws.h_grp_i32.as_bytes_mut();
            dst[..s_slots].copy_from_slice(cast_slice(&grp_slots));
            dst[off_cnt..off_cnt + s_cnt].copy_from_slice(cast_slice(&grp_cnt));
            dst[off_tok..off_tok + s_tok].copy_from_slice(cast_slice(&grp_tok_ids));
            dst[off_pair..off_pair + s_pair].copy_from_slice(cast_slice(&grp_pair_ids));
            dst[off_tcnt..off_tcnt + s_tcnt].copy_from_slice(cast_slice(&tok_cnt));
            dst[off_tpid..off_tpid + s_tpid].copy_from_slice(cast_slice(&tok_pair_ids));
        }
        let s_wts = grp_wts.len() * 4;
        self.ws.h_grp_f32.as_bytes_mut()[..s_wts].copy_from_slice(cast_slice(&grp_wts));

        let lw = self.layers[layer_idx];
        let mxfp4 = Mxfp4Kernels::new(&self.catalog);
        let list = self.runtime.compute()?;
        self.ws.d_grp_slots.copy_h2d(
            &mut self.ws_arena,
            list,
            &self.ws.h_grp_i32,
            0,
            s_slots,
            None,
            &[],
        )?;
        self.ws.d_grp_cnt.copy_h2d(
            &mut self.ws_arena,
            list,
            &self.ws.h_grp_i32,
            off_cnt,
            s_cnt,
            None,
            &[],
        )?;
        self.ws.d_grp_tok_ids.copy_h2d(
            &mut self.ws_arena,
            list,
            &self.ws.h_grp_i32,
            off_tok,
            s_tok,
            None,
            &[],
        )?;
        self.ws.d_grp_pair_ids.copy_h2d(
            &mut self.ws_arena,
            list,
            &self.ws.h_grp_i32,
            off_pair,
            s_pair,
            None,
            &[],
        )?;
        self.ws.d_tok_cnt.copy_h2d(
            &mut self.ws_arena,
            list,
            &self.ws.h_grp_i32,
            off_tcnt,
            s_tcnt,
            None,
            &[],
        )?;
        self.ws.d_tok_pair_ids.copy_h2d(
            &mut self.ws_arena,
            list,
            &self.ws.h_grp_i32,
            off_tpid,
            s_tpid,
            None,
            &[],
        )?;
        self.ws.d_grp_wts.copy_h2d(
            &mut self.ws_arena,
            list,
            &self.ws.h_grp_f32,
            0,
            s_wts,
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
            num_groups as i32,
            group_stride as i32,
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
            top_k as i32,
            num_groups as i32,
            group_stride as i32,
            hidden as i32,
            inter as i32,
            Some(self.ws.d_residual.addr),
            None,
            &[],
        )?;
        Ok(())
    }
}

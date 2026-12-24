//! Embedded Depth-3 MoE MTP (`mtp_layers.0`) lossless speculative decoding for [`NemoChonkTarget`].
//!
//! Combines:
//! - GPU-resident hidden-state handoff (`ws.d_last_h` -> `ws.d_mtp_h_a` <-> `ws.d_mtp_h_b`) with
//!   zero per-step hidden D2H/H2D roundtrips in the decode loop
//! - Exact `O(1)` async D2D GDP `rec_state` + `conv_state` rollback (`~0.06 ms`)
//! - L1 prefix cache restoration preserving both GDP checkpoints and MTP KV + `h_last`
//! - Lossless greedy and stochastic Leviathan verification via [`crate::spec_driver::verify_round`]
//! - Dual-loop Bellman optimal-stopping dynamic burst length (`k in 0..=3`) via
//!   [`crate::flash_next::verify::mtp_k::MtpAdaptiveKController`]

use std::time::Instant;

use xedeek_l0::{
    DsaKvScatterArgs, LayerNormF16Args, MiscKernels, NemoChonkKernels, NemoChonkRouterArgs,
};
use xedeek_runtime::api::GenerateRequest;

use crate::causal_target::{CustomSpecOutput, PrefixRestore, SpeculativeStats, MAX_VERIFY_M};
use crate::flash_next::verify::mtp_k::{DraftStepDecision, MtpDraftSession};
use crate::lm_head::LM_VERIFY_TOPK;
use crate::models::causal::rmsnorm_f16;
use crate::models::loader::stage_embed_to_dev;
use crate::policy::PromptLookupIndex;
use crate::spec_driver::{
    copy_recent_window, initial_recent, ms_since, new_sampler, run_spec_loop, CommitAccounting,
    DraftRoundCtx, DraftedBurst, SpecIndexes, SpecLoopState, SpecRoundSummary, SpecSession,
    VerifyCommit,
};
use crate::EngineError;

use super::forward::run_dsa_mixer;
use super::state::{NemoChonkMtpOutput, NemoChonkTarget, NEMOCHONK_MTP_MAX_K};

#[inline]
fn topk_top1_prob(vals: &[f32]) -> f32 {
    if vals.is_empty() || !vals[0].is_finite() {
        return 0.0;
    }
    let max_v = vals[0];
    let sum: f64 = vals
        .iter()
        .filter(|v| v.is_finite())
        .map(|&v| f64::from(v - max_v).exp())
        .sum();
    (1.0 / sum.max(1.0)) as f32
}

struct MtpPrefillOut {
    first_vals: [f32; LM_VERIFY_TOPK],
    first_ids: [i32; LM_VERIFY_TOPK],
    last_h: Vec<u8>,
}

/// Pending true trunk `(token, hidden)` pairs waiting to be fed into MTP before the next draft.
enum PendingMtpSync {
    /// Lives directly in `ws.d_last_h[0..len]` on GPU (zero copy).
    OnDeviceLastH {
        pos_start: usize,
        tokens: [i32; MAX_VERIFY_M],
        len: usize,
    },
    /// Lives in host RAM (used right after prefill for the single carry vector, or across `k=0` bypass).
    OnHost {
        pos_start: usize,
        tokens: Vec<i32>,
        h_f16: Vec<u8>,
    },
}

impl NemoChonkTarget {
    /// Projects `tokens` + `h_prev_dev` through Megatron MTP input norms and linear mix into `ws.d_mtp_x`.
    fn run_mtp_input_mix(&mut self, tokens: &[i32], h_prev_dev: u64) -> Result<(), EngineError> {
        let m_i32 = tokens.len() as i32;
        let dim = self.cfg.hidden_size as usize;
        let eps = self.cfg.rms_norm_eps;
        let mtp = self
            .mtp
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("MTP layer not loaded".into()))?;
        let (norm_e, norm_h, linear_e, linear_h) =
            (mtp.norm_e, mtp.norm_h, mtp.linear_e, mtp.linear_h);
        let list = self.runtime.compute()?;
        stage_embed_to_dev(
            &self.embed_tokens_f16,
            self.cfg.vocab_size,
            dim,
            tokens,
            &mut self.ws.h_embed_stage,
            &mut self.ws_arena,
            list,
            self.ws.d_embed,
        )?;
        rmsnorm_f16(
            &self.catalog,
            list,
            self.ws.d_embed.addr,
            norm_e.addr,
            self.ws.d_attn_in.addr,
            m_i32,
            dim as i32,
            eps,
        )?;
        linear_e.linear_f16(
            &self.catalog,
            list,
            self.ws.d_attn_in.addr,
            self.ws.d_mtp_x.addr,
            m_i32,
        )?;
        rmsnorm_f16(
            &self.catalog,
            list,
            h_prev_dev,
            norm_h.addr,
            self.ws.d_attn_in.addr,
            m_i32,
            dim as i32,
            eps,
        )?;
        linear_h.linear_f16_residual(
            &self.catalog,
            list,
            self.ws.d_attn_in.addr,
            self.ws.d_mtp_x.addr,
            m_i32,
            Some(self.ws.d_mtp_x.addr),
        )?;
        Ok(())
    }

    /// Populates only MTP's persistent DSA KV + indexer-K caches (`k_cache`, `v_cache`, `ik_cache`)
    /// for positions `pos_start..pos_start+m`, skipping attention readout and MoE FFN because
    /// `mtp_layers.0` is single-layer and no downstream state reads its intermediate FFN outputs.
    fn prefill_mtp_kv_only(
        &mut self,
        tokens: &[i32],
        h_prev_dev: u64,
        pos_start: usize,
    ) -> Result<(), EngineError> {
        let m = tokens.len();
        let dim = self.cfg.hidden_size as usize;
        if m == 0 || m > self.prefill_chunk_m {
            return Err(EngineError::Runtime(format!(
                "prefill_mtp_kv_only invalid m={m} (max={})",
                self.prefill_chunk_m
            )));
        }
        if pos_start + m > self.max_ctx {
            return Err(EngineError::Runtime(format!(
                "MTP position {} exceeds max_ctx={}",
                pos_start + m,
                self.max_ctx
            )));
        }
        let mtp = self
            .mtp
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("MTP layer not loaded".into()))?;
        let (attn_norm, dsa) = (mtp.attn_norm, mtp.dsa);

        let nc = self.cfg.nemochonk;
        let n_heads = self.cfg.num_attention_heads as i32;
        let head_dim = self.cfg.head_dim as i32;
        let idx_dim = nc.dsa_idx_head_dim as i32;
        let q_dim = n_heads * head_dim;
        let qkv_stride = q_dim + 2 * head_dim;
        let eps = self.cfg.rms_norm_eps;
        let m_i32 = m as i32;

        self.run_mtp_input_mix(tokens, h_prev_dev)?;
        let list = self.runtime.compute()?;
        rmsnorm_f16(
            &self.catalog,
            list,
            self.ws.d_mtp_x.addr,
            attn_norm.addr,
            self.ws.d_attn_in.addr,
            m_i32,
            dim as i32,
            eps,
        )?;
        let nc_k = NemoChonkKernels::new(&self.catalog);
        dsa.wqkv.linear_f16(
            &self.catalog,
            list,
            self.ws.d_attn_in.addr,
            self.ws.d_qkv.addr,
            m_i32,
        )?;
        nc_k.dsa_kv_scatter(
            list,
            &DsaKvScatterArgs {
                qkv_in: self.ws.d_qkv.addr,
                k_cache: dsa.k_cache.addr,
                v_cache: dsa.v_cache.addr,
                m: m_i32,
                q_dim,
                head_dim,
                qkv_stride,
                start_pos: pos_start as i32,
            },
            None,
            &[],
        )?;
        dsa.idx_wk.linear_f16(
            &self.catalog,
            list,
            self.ws.d_attn_in.addr,
            self.ws.d_idx_k_raw.addr,
            m_i32,
        )?;
        let ik_dst = dsa
            .ik_cache
            .offset_bytes(pos_start * (idx_dim as usize) * 2)
            .addr;
        nc_k.layernorm_f16(
            list,
            &LayerNormF16Args {
                x: self.ws.d_idx_k_raw.addr,
                w: dsa.idx_k_norm_w.addr,
                b: dsa.idx_k_norm_b.addr,
                out: ik_dst,
                m: m_i32,
                dim: idx_dim,
                eps: nc.dsa_idx_norm_eps,
            },
            None,
            &[],
        )?;
        // Synchronize before returning so callers can safely reuse `h_embed_stage`, `d_last_h`,
        // and `d_mtp_h_a` on the next chunk or subsequent full MTP draft step.
        list.synchronize()?;
        self.mtp_seq_pos = pos_start + m;
        Ok(())
    }

    /// Runs the embedded Depth-3 MoE MTP layer directly from GPU `h_prev_dev` -> GPU `out_h_dev`
    /// (`out_h_dev` may safely differ from `ws.d_last_h` so trunk verify hiddens remain intact).
    fn forward_mtp_device(
        &mut self,
        tokens: &[i32],
        h_prev_dev: u64,
        out_h_dev: u64,
        pos_start: usize,
        topk_out: Option<(&mut [f32], &mut [i32])>,
    ) -> Result<i32, EngineError> {
        let m = tokens.len();
        let dim = self.cfg.hidden_size as usize;
        if m == 0 || m > self.prefill_chunk_m {
            return Err(EngineError::Runtime(format!(
                "forward_mtp_device invalid m={m} (max={})",
                self.prefill_chunk_m
            )));
        }
        if pos_start + m > self.max_ctx {
            return Err(EngineError::Runtime(format!(
                "MTP position {} exceeds max_ctx={}",
                pos_start + m,
                self.max_ctx
            )));
        }
        let mtp = self
            .mtp
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("MTP layer not loaded".into()))?;
        let (out_norm, attn_norm, dsa, ffn_norm, moe) =
            (mtp.out_norm, mtp.attn_norm, mtp.dsa, mtp.ffn_norm, mtp.moe);

        let nc = self.cfg.nemochonk;
        let moe_inter = self.cfg.moe_intermediate_size as usize;
        let latent = nc.moe_latent_dim as usize;
        let n_heads = self.cfg.num_attention_heads as i32;
        let head_dim = self.cfg.head_dim as i32;
        let idx_heads = nc.dsa_idx_heads as i32;
        let idx_dim = nc.dsa_idx_head_dim as i32;
        let num_experts = self.cfg.num_experts as i32;
        let top_k = self.cfg.num_experts_per_tok as usize;
        let eps = self.cfg.rms_norm_eps;
        let clamp_scale = nc.relu2_clamp_scale;
        let m_i32 = m as i32;

        self.run_mtp_input_mix(tokens, h_prev_dev)?;
        {
            let list = self.runtime.compute()?;
            rmsnorm_f16(
                &self.catalog,
                list,
                self.ws.d_mtp_x.addr,
                moe.shortcut_norm.addr,
                self.ws.d_shortcut_in.addr,
                m_i32,
                dim as i32,
                eps,
            )?;
            let nc_k = NemoChonkKernels::new(&self.catalog);
            nc_k.router_topk(
                list,
                &NemoChonkRouterArgs {
                    x: self.ws.d_shortcut_in.addr,
                    router_w: moe.router_w.addr,
                    router_bias: moe.router_bias.opt_addr(),
                    out_ids: self.ws.d_router_ids.addr,
                    out_wts: self.ws.d_router_wts.addr,
                    num_experts,
                    hidden: dim as i32,
                    top_k: top_k as i32,
                    routed_scale: self.cfg.route_scale,
                    bias_in_score_space: !nc.router_bias_on_logits,
                    m: m_i32,
                },
                None,
                &[],
            )?;
            moe.down_proj.linear_f16(
                &self.catalog,
                list,
                self.ws.d_shortcut_in.addr,
                self.ws.d_latent_in.addr,
                m_i32,
            )?;
            self.ws.d_router_ids.copy_d2h(
                &self.ws_arena,
                list,
                &mut self.ws.h_router_ids,
                0,
                m * top_k * 4,
                None,
                &[],
            )?;
            self.ws.d_router_wts.copy_d2h(
                &self.ws_arena,
                list,
                &mut self.ws.h_router_wts,
                0,
                m * top_k * 4,
                None,
                &[],
            )?;
            self.ws.d_latent_in.copy_d2h(
                &self.ws_arena,
                list,
                &mut self.ws.h_latent_in,
                0,
                m * latent * 2,
                Some(&self.ws.ev_route),
                &[],
            )?;

            rmsnorm_f16(
                &self.catalog,
                list,
                self.ws.d_mtp_x.addr,
                attn_norm.addr,
                self.ws.d_attn_in.addr,
                m_i32,
                dim as i32,
                eps,
            )?;
            run_dsa_mixer(
                &self.catalog,
                list,
                &dsa,
                self.ws.d_attn_in.addr,
                self.ws.d_qkv.addr,
                self.ws.d_idx_q_norm.addr,
                self.ws.d_idx_q.addr,
                self.ws.d_idx_k_raw.addr,
                self.ws.d_idx_w.addr,
                self.ws.d_idx_scores.addr,
                self.ws.d_idx_topk.addr,
                self.ws.d_dsa_part_o.addr,
                self.ws.d_dsa_part_ml.addr,
                self.ws.d_mixer_mid.addr,
                self.ws.d_mixer_out.addr,
                m_i32,
                pos_start as i32,
                dim as i32,
                n_heads,
                head_dim,
                idx_heads,
                idx_dim,
                nc.dsa_idx_norm_eps,
                nc.dsa_topk as i32,
            )?;
            let misc = MiscKernels::new(&self.catalog);
            misc.residual_add_f16(
                list,
                self.ws.d_mtp_x.addr,
                self.ws.d_mixer_out.addr,
                self.ws.d_mtp_res.addr,
                m_i32,
                dim as i32,
                None,
                &[],
            )?;
            rmsnorm_f16(
                &self.catalog,
                list,
                self.ws.d_mtp_res.addr,
                ffn_norm.addr,
                self.ws.d_ffn_in.addr,
                m_i32,
                dim as i32,
                eps,
            )?;
            moe.shared_w1.linear_f16(
                &self.catalog,
                list,
                self.ws.d_ffn_in.addr,
                self.ws.d_shared_mid.addr,
                m_i32,
            )?;
            nc_k.clamped_relu2_inplace(
                list,
                self.ws.d_shared_mid.addr,
                (m * moe_inter) as i32,
                clamp_scale,
                None,
                &[],
            )?;
            moe.shared_w2.linear_f16(
                &self.catalog,
                list,
                self.ws.d_shared_mid.addr,
                self.ws.d_shared_out.addr,
                m_i32,
            )?;
        }

        let mtp_owned = self
            .mtp
            .take()
            .ok_or_else(|| EngineError::Runtime("MTP layer vanished".into()))?;
        let res = self.finish_routed_moe(&moe, Some(&mtp_owned.cold), m, false);
        self.mtp = Some(mtp_owned);
        let _ = res?;

        let list = self.runtime.compute()?;
        let misc = MiscKernels::new(&self.catalog);
        misc.residual_add_f16(
            list,
            self.ws.d_mtp_res.addr,
            self.ws.d_routed_out.addr,
            self.ws.d_mtp_res.addr,
            m_i32,
            dim as i32,
            None,
            &[],
        )?;
        misc.residual_add_f16(
            list,
            self.ws.d_mtp_res.addr,
            self.ws.d_shared_out.addr,
            self.ws.d_mtp_res.addr,
            m_i32,
            dim as i32,
            None,
            &[],
        )?;
        rmsnorm_f16(
            &self.catalog,
            list,
            self.ws.d_mtp_res.addr,
            out_norm.addr,
            out_h_dev,
            m_i32,
            dim as i32,
            eps,
        )?;
        self.mtp_seq_pos = pos_start + m;
        if let Some((vals, ids)) = topk_out {
            let last_h_addr = out_h_dev + ((m - 1) * dim * 2) as u64;
            self.lm_head
                .forward_verify_topk64(&self.catalog, list, last_h_addr, 1, vals, ids)?;
            Ok(ids[0])
        } else {
            Ok(-1)
        }
    }

    /// Runs one step of the embedded Depth-3 MoE MTP layer (`mtp_layers.0`) with Megatron norms,
    /// single-stream residual DSA MQA-1, and Shortcut Latent MoE (cold `MXFP4_G32` on CPU).
    pub fn forward_mtp_step(
        &mut self,
        tokens: &[i32],
        h_prev_f16: &[u8],
        pos_start: usize,
        want_logits: bool,
    ) -> Result<NemoChonkMtpOutput, EngineError> {
        let m = tokens.len();
        let dim = self.cfg.hidden_size as usize;
        let n_b = m * dim * 2;
        if h_prev_f16.len() != n_b {
            return Err(EngineError::Runtime(format!(
                "forward_mtp_step h_prev bytes={} expected {n_b}",
                h_prev_f16.len(),
            )));
        }
        {
            let list = self.runtime.compute()?;
            self.ws.h_embed_stage.as_bytes_mut()[..n_b].copy_from_slice(h_prev_f16);
            self.ws.d_mtp_h_a.copy_h2d(
                &mut self.ws_arena,
                list,
                &self.ws.h_embed_stage,
                0,
                n_b,
                None,
                &[],
            )?;
            list.synchronize()?;
        }
        let _ = self.forward_mtp_device(
            tokens,
            self.ws.d_mtp_h_a.addr,
            self.ws.d_last_h.addr,
            pos_start,
            None,
        )?;
        let list = self.runtime.compute()?;
        self.ws.d_last_h.copy_d2h(
            &self.ws_arena,
            list,
            &mut self.ws.h_embed_stage,
            0,
            n_b,
            None,
            &[],
        )?;
        list.synchronize()?;
        let h_out_bytes = self.ws.h_embed_stage.as_bytes()[..n_b].to_vec();
        let last_h_addr = self.ws.d_last_h.offset_bytes((m - 1) * dim * 2).addr;
        let (pred_tok, logits) =
            self.lm_head
                .forward_last_token(&self.catalog, list, last_h_addr, want_logits)?;
        Ok(NemoChonkMtpOutput {
            pred_token: pred_tok,
            hidden_f16: h_out_bytes,
            logits,
        })
    }

    fn copy_last_h_slice_d2h(
        &mut self,
        token_offset: usize,
        count: usize,
    ) -> Result<Vec<u8>, EngineError> {
        let dim = self.cfg.hidden_size as usize;
        let bytes = count * dim * 2;
        let list = self.runtime.compute()?;
        self.ws
            .d_last_h
            .offset_bytes(token_offset * dim * 2)
            .copy_d2h(
                &self.ws_arena,
                list,
                &mut self.ws.h_embed_stage,
                0,
                bytes,
                None,
                &[],
            )?;
        list.synchronize()?;
        Ok(self.ws.h_embed_stage.as_bytes()[..bytes].to_vec())
    }

    fn upload_host_h_to_dev(
        &mut self,
        dst: crate::causal_target::DevSlice,
        h_f16: &[u8],
    ) -> Result<(), EngineError> {
        let list = self.runtime.compute()?;
        self.ws.h_embed_stage.as_bytes_mut()[..h_f16.len()].copy_from_slice(h_f16);
        dst.copy_h2d(
            &mut self.ws_arena,
            list,
            &self.ws.h_embed_stage,
            0,
            h_f16.len(),
            None,
            &[],
        )?;
        list.synchronize()?;
        Ok(())
    }

    /// Restores matching L1 GDP + MTP prefix if exact, otherwise resets all states to 0.
    fn restore_or_reset_for_spec(
        &mut self,
        prompt_ids: &[i32],
    ) -> Result<(PrefixRestore, Option<Vec<u8>>), EngineError> {
        let dim_bytes = (self.cfg.hidden_size as usize) * 2;
        let max_restore = prompt_ids
            .len()
            .saturating_sub(1)
            .min(self.mtp_checkpoint_len);
        let restore = if max_restore > 0
            && self.mtp_checkpoint_len > 0
            && self.mtp_checkpoint_len == self.gdp_checkpoint_len
            && self.mtp_checkpoint_h_last.len() == dim_bytes
        {
            let r = self.try_restore_prefix_impl(prompt_ids, max_restore)?;
            if r.cached_tokens == self.mtp_checkpoint_len && r.cached_tokens < prompt_ids.len() {
                self.mtp_seq_pos = r.cached_tokens - 1;
                (r, Some(self.mtp_checkpoint_h_last.clone()))
            } else {
                self.reset_recurrent_and_kv_state()?;
                (PrefixRestore::default(), None)
            }
        } else {
            self.reset_recurrent_and_kv_state()?;
            (PrefixRestore::default(), None)
        };
        Ok(restore)
    }

    /// Prefills `prompt_ids[start_off..]` in trunk AND MTP KV caches (aligned through `P - 1`),
    /// returning first-token Top-64 logits/IDs and the final trunk hidden state vector.
    fn prefill_prompt_with_mtp(
        &mut self,
        prompt_ids: &[i32],
        start_off: usize,
        carry_h_f16: Option<Vec<u8>>,
    ) -> Result<MtpPrefillOut, EngineError> {
        let dim = self.cfg.hidden_size as usize;
        let dim_bytes = dim * 2;
        let chunk_m = self.prefill_chunk_m;
        let total = prompt_ids.len();
        let mut off = start_off;
        let mut topk_vals = [0.0f32; LM_VERIFY_TOPK];
        let mut topk_ids = [0i32; LM_VERIFY_TOPK];
        let mut has_carry = false;

        if let Some(prev_h) = carry_h_f16 {
            self.upload_host_h_to_dev(self.ws.d_mtp_h_b, &prev_h)?;
            has_carry = true;
        }

        let mut last_h: Option<Vec<u8>> = None;
        while off < total {
            let end = (off + chunk_m).min(total);
            let chunk = &prompt_ids[off..end];
            let m = chunk.len();
            let is_last = end == total;

            let _ = self.run_trunk_and_readout(chunk, off, true, false, &[])?;

            if has_carry {
                // Assemble `[prev_chunk_last_h, d_last_h[0..m-1]]` on-device into `d_mtp_h_a`
                // so all `m` tokens populate MTP KV in one batched GPU-only call.
                let list = self.runtime.compute()?;
                list.copy_d2d_arena(
                    &mut self.ws_arena,
                    self.ws.d_mtp_h_a.alloc,
                    0,
                    self.ws.d_mtp_h_b.alloc,
                    0,
                    dim_bytes,
                    None,
                    &[],
                )?;
                if m > 1 {
                    list.copy_d2d_arena(
                        &mut self.ws_arena,
                        self.ws.d_mtp_h_a.alloc,
                        dim_bytes,
                        self.ws.d_last_h.alloc,
                        0,
                        (m - 1) * dim_bytes,
                        None,
                        &[],
                    )?;
                }
                self.prefill_mtp_kv_only(chunk, self.ws.d_mtp_h_a.addr, off - 1)?;
            } else if m > 1 {
                self.prefill_mtp_kv_only(&chunk[1..], self.ws.d_last_h.addr, off)?;
            }

            if is_last {
                let last_h_addr = self.ws.d_last_h.offset_bytes((m - 1) * dim_bytes).addr;
                let list = self.runtime.compute()?;
                self.lm_head.forward_verify_topk64(
                    &self.catalog,
                    list,
                    last_h_addr,
                    1,
                    &mut topk_vals,
                    &mut topk_ids,
                )?;
                last_h = Some(self.copy_last_h_slice_d2h(m - 1, 1)?);
            } else {
                // Keep chunk carry hidden state GPU-resident across chunks (`0` D2H/H2D syncs).
                let list = self.runtime.compute()?;
                list.copy_d2d_arena(
                    &mut self.ws_arena,
                    self.ws.d_mtp_h_b.alloc,
                    0,
                    self.ws.d_last_h.alloc,
                    (m - 1) * dim_bytes,
                    dim_bytes,
                    None,
                    &[],
                )?;
                has_carry = true;
            }
            off = end;
        }

        let last_h = last_h.ok_or_else(|| {
            EngineError::Runtime("prefill_prompt_with_mtp produced no trunk hidden state".into())
        })?;
        Ok(MtpPrefillOut {
            first_vals: topk_vals,
            first_ids: topk_ids,
            last_h,
        })
    }

    /// Runs MTP sync on `pending` and returns `out_h_dev_addr` for Depth-1 (using KV-only
    /// population for prefix tokens `0..len-1` so only the final token runs cold CPU MoE).
    fn sync_pending_mtp_and_draft_first(
        &mut self,
        pending: PendingMtpSync,
        out_vals: &mut [f32; LM_VERIFY_TOPK],
        out_ids: &mut [i32; LM_VERIFY_TOPK],
    ) -> Result<u64, EngineError> {
        let dim_bytes = (self.cfg.hidden_size as usize) * 2;
        match pending {
            PendingMtpSync::OnDeviceLastH {
                pos_start,
                tokens,
                len,
            } => {
                if len > 1 {
                    self.prefill_mtp_kv_only(&tokens[..len - 1], self.ws.d_last_h.addr, pos_start)?;
                }
                let last_h_in = self.ws.d_last_h.offset_bytes((len - 1) * dim_bytes).addr;
                let _ = self.forward_mtp_device(
                    &tokens[len - 1..len],
                    last_h_in,
                    self.ws.d_mtp_h_a.addr,
                    pos_start + len - 1,
                    Some((out_vals, out_ids)),
                )?;
                Ok(self.ws.d_mtp_h_a.addr)
            }
            PendingMtpSync::OnHost {
                pos_start,
                tokens,
                h_f16,
            } => {
                let total = tokens.len();
                let prefix_len = total.checked_sub(1).ok_or_else(|| {
                    EngineError::Runtime("PendingMtpSync::OnHost must be non-empty".into())
                })?;
                let chunk_m = self.prefill_chunk_m;
                let mut off = 0usize;
                while off < prefix_len {
                    let end = (off + chunk_m).min(prefix_len);
                    let slice_bytes = &h_f16[off * dim_bytes..end * dim_bytes];
                    self.upload_host_h_to_dev(self.ws.d_last_h, slice_bytes)?;
                    self.prefill_mtp_kv_only(
                        &tokens[off..end],
                        self.ws.d_last_h.addr,
                        pos_start + off,
                    )?;
                    off = end;
                }
                let last_slice = &h_f16[prefix_len * dim_bytes..total * dim_bytes];
                self.upload_host_h_to_dev(self.ws.d_mtp_h_b, last_slice)?;
                let _ = self.forward_mtp_device(
                    &tokens[prefix_len..total],
                    self.ws.d_mtp_h_b.addr,
                    self.ws.d_mtp_h_a.addr,
                    pos_start + prefix_len,
                    Some((out_vals, out_ids)),
                )?;
                Ok(self.ws.d_mtp_h_a.addr)
            }
        }
    }

    /// Runs lossless speculative decoding (greedy or stochastic) using the embedded Depth-3 MoE MTP layer.
    pub(crate) fn generate_spec_mtp(
        &mut self,
        req: &GenerateRequest,
        max_gen: usize,
        on_batch: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<CustomSpecOutput, EngineError> {
        let prompt_ids = &req.prompt_ids;
        if prompt_ids.is_empty() || max_gen == 0 {
            return Ok(CustomSpecOutput::default());
        }

        self.mtp_ctrl.reset_for_request();
        let mut sampler = new_sampler(req);
        let mut recent = initial_recent(prompt_ids, &req.sampling, max_gen);
        let mut stats = SpeculativeStats::default();

        // 1. L1 prefix restore (GDP + MTP) or clean reset + chunked trunk & MTP prefill.
        let t_pre = Instant::now();
        let (restore, carry_h) = self.restore_or_reset_for_spec(prompt_ids)?;
        let MtpPrefillOut {
            first_vals,
            first_ids,
            last_h: last_prompt_h,
        } = self.prefill_prompt_with_mtp(prompt_ids, restore.cached_tokens, carry_h)?;
        stats.prefill_ms = ms_since(t_pre);

        // Save L1 checkpoint right after prompt prefill so subsequent turns restore both GDP & MTP.
        let _ = self.save_prefix_checkpoint_impl(prompt_ids);
        if self.gdp_checkpoint_len == prompt_ids.len() {
            self.mtp_checkpoint_len = prompt_ids.len();
            self.mtp_checkpoint_h_last.clone_from(&last_prompt_h);
        }

        let cur_tok = match sampler.as_mut() {
            Some(smp) => {
                let t = smp.sample_from_topk(&first_vals, &first_ids, &recent);
                recent.push(t);
                t
            }
            None => first_ids[0],
        };

        let mut lookup = PromptLookupIndex::new();
        let mut idx = SpecIndexes::prompt_lookup_only(&mut lookup, false);
        let mut generated = Vec::with_capacity(max_gen);
        idx.begin(prompt_ids, &mut generated, cur_tok);
        stats.total_emitted = 1;
        let keep_going = on_batch(&[cur_tok]);
        if !keep_going {
            stats.cancelled = true;
        }
        if !keep_going || req.is_eos_token(cur_tok) || generated.len() >= max_gen {
            return Ok(CustomSpecOutput {
                generated,
                stats,
                cache_tier: restore.cache_tier,
                cached_tokens: restore.cached_tokens,
                restore_ms: restore.restore_ms,
            });
        }

        // 2. Main Depth-3 MoE MTP speculative decode loop via unified `run_spec_loop`.
        let t_dec = Instant::now();
        let mtp_dynamic = self.mtp_ctrl.is_enabled();
        let mut session = (
            self,
            NemoChonkMtpState::new(
                req.sampling.penalty_window,
                mtp_dynamic,
                PendingMtpSync::OnHost {
                    pos_start: prompt_ids.len() - 1,
                    tokens: vec![cur_tok],
                    h_f16: last_prompt_h,
                },
            ),
        );
        let mut loop_state = SpecLoopState {
            cur_tok,
            cur_pos: prompt_ids.len(),
            max_gen,
            stops: req.stop_tokens(),
            sampler: sampler.as_mut(),
            recent: &mut recent,
            generated: &mut generated,
            stats: &mut stats,
        };
        let _ = run_spec_loop(
            &mut session,
            &mut idx,
            &mut loop_state,
            None,
            on_batch,
            || false,
        )?;

        stats.decode_ms = ms_since(t_dec);
        Ok(CustomSpecOutput {
            generated,
            stats,
            cache_tier: restore.cache_tier,
            cached_tokens: restore.cached_tokens,
            restore_ms: restore.restore_ms,
        })
    }
}

struct NemoChonkMtpState {
    penalty_window: usize,
    mtp_dynamic: bool,
    pending: Option<PendingMtpSync>,
    draft_rec: Vec<i32>,
    d_vals: [f32; LM_VERIFY_TOPK],
    d_ids: [i32; LM_VERIFY_TOPK],
    round_probs: [f32; NEMOCHONK_MTP_MAX_K],
    last_avail_k: usize,
    last_is_probe: bool,
    last_d1_ms: f64,
    last_d_self_ms: f64,
    last_d_self_steps: usize,
}

impl NemoChonkMtpState {
    fn new(penalty_window: usize, mtp_dynamic: bool, pending: PendingMtpSync) -> Self {
        Self {
            penalty_window,
            mtp_dynamic,
            pending: Some(pending),
            draft_rec: Vec::new(),
            d_vals: [0.0f32; LM_VERIFY_TOPK],
            d_ids: [0i32; LM_VERIFY_TOPK],
            round_probs: [0.0f32; NEMOCHONK_MTP_MAX_K],
            last_avail_k: 0,
            last_is_probe: false,
            last_d1_ms: 0.0,
            last_d_self_ms: 0.0,
            last_d_self_steps: 0,
        }
    }
}

impl NemoChonkTarget {
    fn mtp_draft_round(
        &mut self,
        st: &mut NemoChonkMtpState,
        ctx: &mut DraftRoundCtx<'_, '_, '_>,
    ) -> Result<Option<DraftedBurst>, EngineError> {
        let ctx_k = self.max_ctx.saturating_sub(ctx.cur_pos + 1);
        let avail_k = if ctx.rem_gen >= 2 && ctx_k >= 1 {
            self.mtp_draft_k.min(ctx.rem_gen - 1).min(ctx_k)
        } else {
            0
        };
        let (budget_k, is_probe) = if avail_k > 0 {
            self.mtp_ctrl.plan_max_k(avail_k)
        } else {
            (0, false)
        };
        st.last_avail_k = avail_k;
        st.last_is_probe = is_probe;
        if budget_k == 0 {
            return Ok(None);
        }

        let td0 = Instant::now();
        if ctx.sampler.is_some() {
            copy_recent_window(&mut st.draft_rec, ctx.recent, st.penalty_window);
        }
        let pending = st
            .pending
            .take()
            .ok_or_else(|| EngineError::Runtime("missing pending MTP sync state".into()))?;
        let h1_dev =
            self.sync_pending_mtp_and_draft_first(pending, &mut st.d_vals, &mut st.d_ids)?;
        st.last_d1_ms = ms_since(td0);
        let committed_mtp_pos = self.mtp_seq_pos;

        ctx.batch[0] = ctx.cur_tok;
        let mut k = 0usize;
        let mut d_self_ms = 0.0f64;
        let mut d_self_steps = 0usize;
        let mut session = MtpDraftSession::new();
        let mut cur_h_dev = h1_dev;
        let mut write_to_b = true;

        for step in 0..budget_k {
            if step > 0 {
                let prev_tok = ctx.batch[step];
                if ctx.stops.contains(prev_tok) {
                    break;
                }
                let ts0 = Instant::now();
                let out_h_dev = if write_to_b {
                    self.ws.d_mtp_h_b.addr
                } else {
                    self.ws.d_mtp_h_a.addr
                };
                let _ = self.forward_mtp_device(
                    &[prev_tok],
                    cur_h_dev,
                    out_h_dev,
                    committed_mtp_pos + step - 1,
                    Some((&mut st.d_vals, &mut st.d_ids)),
                )?;
                d_self_ms += ms_since(ts0);
                d_self_steps += 1;
                cur_h_dev = out_h_dev;
                write_to_b = !write_to_b;
            }

            let (tok, prob) = match ctx.sampler.as_deref_mut() {
                Some(smp) => {
                    let dist = smp.build_draft_dist_from_topk(&st.d_vals, &st.d_ids, &st.draft_rec);
                    let t = smp.sample_from_draft_dist(&dist);
                    let p = dist.prob_of(t) as f32;
                    ctx.ddists[step] = dist;
                    if st.penalty_window > 0 {
                        st.draft_rec.push(t);
                    }
                    (t, p)
                }
                None => (st.d_ids[0], topk_top1_prob(&st.d_vals)),
            };

            let decision = if st.mtp_dynamic {
                self.mtp_ctrl.evaluate_step(&mut session, prob, budget_k)
            } else {
                DraftStepDecision::Continue
            };
            if decision == DraftStepDecision::StopDrop {
                break;
            }
            ctx.batch[step + 1] = tok;
            st.round_probs[step] = prob;
            k = step + 1;
            if decision == DraftStepDecision::StopKeep {
                break;
            }
        }
        self.mtp_seq_pos = committed_mtp_pos;
        st.last_d_self_ms = d_self_ms;
        st.last_d_self_steps = d_self_steps;

        Ok(Some(DraftedBurst {
            k,
            planned_k: budget_k,
            used_lookup: false,
        }))
    }

    fn mtp_commit_or_rollback(
        &mut self,
        st: &mut NemoChonkMtpState,
        commit: &VerifyCommit<'_>,
    ) -> Result<CommitAccounting, EngineError> {
        let emitted = commit.emitted_tokens;
        // The last token is the next input, even when it was an accepted stop.
        self.rollback_gdp_after_verify(commit.pos_before, emitted.len() - 1, commit.k)?;
        self.seq_pos = commit.pos_before + emitted.len();
        self.cached_tokens.truncate(self.seq_pos);
        let mut tokens = [0i32; MAX_VERIFY_M];
        tokens[..emitted.len()].copy_from_slice(emitted);
        st.pending = Some(PendingMtpSync::OnDeviceLastH {
            pos_start: commit.pos_before,
            tokens,
            len: emitted.len(),
        });
        Ok(CommitAccounting::VerifyAll)
    }

    fn mtp_on_spec_round_complete(
        &mut self,
        st: &NemoChonkMtpState,
        summary: &SpecRoundSummary,
        stats: &mut SpeculativeStats,
    ) {
        stats.total_draft_proposed += summary.k;
        stats.total_draft_accepted += summary.accepted;
        stats.k_choice_counts[summary.k.min(8)] += 1;
        self.mtp_ctrl.observe_spec_round(
            &st.round_probs[..summary.k],
            summary.accepted,
            st.last_d1_ms,
            st.last_d_self_ms,
            st.last_d_self_steps,
            summary.verify_ms,
            st.last_is_probe,
        );
    }

    fn mtp_on_target_only_step(
        &mut self,
        st: &NemoChonkMtpState,
        step_ms: f64,
        stats: &mut SpeculativeStats,
    ) {
        stats.k_choice_counts[0] += 1;
        self.mtp_ctrl
            .observe_bypass_round(step_ms, st.last_avail_k > 0);
    }
}

impl SpecSession for (&mut NemoChonkTarget, NemoChonkMtpState) {
    #[inline]
    fn max_ctx(&self) -> usize {
        self.0.max_ctx
    }

    fn draft_round(
        &mut self,
        ctx: &mut DraftRoundCtx<'_, '_, '_>,
    ) -> Result<Option<DraftedBurst>, EngineError> {
        self.0.mtp_draft_round(&mut self.1, ctx)
    }

    fn verify_batch(
        &mut self,
        batch: &[i32],
        pos: usize,
        _greedy: bool,
        vvals: &mut [f32],
        vids: &mut [i32],
    ) -> Result<(), EngineError> {
        self.0.forward_verify_topk64(batch, pos, vvals, vids)
    }

    fn commit_or_rollback(
        &mut self,
        commit: &VerifyCommit<'_>,
    ) -> Result<CommitAccounting, EngineError> {
        self.0.mtp_commit_or_rollback(&mut self.1, commit)
    }

    fn decode_target_only_step(
        &mut self,
        cur_tok: i32,
        pos: usize,
        sampler: Option<&mut xedeek_runtime::sampler::TokenSampler>,
        recent: &[i32],
    ) -> Result<i32, EngineError> {
        let (target, st) = (&mut *self.0, &mut self.1);
        // Preserve any un-synced GPU hidden state before `forward_verify_topk64` overwrites `d_last_h`.
        if let Some(PendingMtpSync::OnDeviceLastH {
            pos_start,
            tokens,
            len,
        }) = st.pending.take()
        {
            let h = target.copy_last_h_slice_d2h(0, len)?;
            st.pending = Some(PendingMtpSync::OnHost {
                pos_start,
                tokens: tokens[..len].to_vec(),
                h_f16: h,
            });
        } else if let Some(existing) = st.pending.take() {
            st.pending = Some(existing);
        }
        target.forward_verify_topk64(&[cur_tok], pos, &mut st.d_vals, &mut st.d_ids)?;
        Ok(match sampler {
            Some(smp) => smp.sample_from_topk(&st.d_vals, &st.d_ids, recent),
            None => st.d_ids[0],
        })
    }

    fn on_spec_round_complete(&mut self, summary: &SpecRoundSummary, stats: &mut SpeculativeStats) {
        self.0.mtp_on_spec_round_complete(&self.1, summary, stats);
    }

    fn on_target_only_step(
        &mut self,
        step_ms: f64,
        _emitted_tok: i32,
        _pos_after: usize,
        stats: &mut SpeculativeStats,
    ) {
        self.0.mtp_on_target_only_step(&self.1, step_ms, stats);
    }

    fn on_target_only_continue(&mut self, emitted_tok: i32) -> Result<(), EngineError> {
        let h_new = self.0.copy_last_h_slice_d2h(0, 1)?;
        if let Some(PendingMtpSync::OnHost { tokens, h_f16, .. }) = self.1.pending.as_mut() {
            tokens.push(emitted_tok);
            h_f16.extend_from_slice(&h_new);
        }
        Ok(())
    }
}

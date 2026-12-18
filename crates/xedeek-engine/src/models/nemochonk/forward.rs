//! Hybrid GPU-hot + CPU-cold forward pass (decode `M=1`, chunked prefill `M<=128`,
//! Shortcut MoE overlap with GPU mixer, and embedded Depth-3 MoE MTP) for [`NemoChonkTarget`].

use std::collections::BTreeMap;
use std::time::Instant;

use bytemuck::{cast_slice, cast_slice_mut};
use xedeek_core::quant::mxfp4::Mxfp4G32Spec;
use xedeek_core::{NemoChonkFfnKind, NemoChonkMixerKind};
use xedeek_cpu_moe::{Mxfp4Relu2ExpertView, Mxfp4Relu2Group};
use xedeek_l0::event::ROUTE_SPIN_BUDGET_US;
use xedeek_l0::{
    DsaIndexerScoresArgs, DsaKvScatterArgs, DsaMqa256FwdArgs, GdnConv1dArgs, GdnKernels,
    ImmediateList, KernelCatalog, LayerNormF16Args, MiscKernels, MoeDownReduceArgs, MoeGroupBufs,
    MoeKernels, MoeMxfp4DownAccumArgs, MoeMxfp4DownGroupedStage1Args, MoeMxfp4UpRelu2Args,
    MoeMxfp4UpRelu2GroupedArgs, Mxfp4Kernels, NemoChonkGdpStepArgs, NemoChonkKernels,
    NemoChonkRouterArgs, WideResReadRmsNormArgs, WideResWriteArgs,
};

use crate::causal_target::PrefixRestore;
use crate::models::causal::{rmsnorm_f16, run_prefill_chunks, update_l1_cached_tokens};
use crate::models::loader::stage_embed_to_dev;
use crate::models::nvme_cache::l1_lcp_prefix_len;
use crate::EngineError;

use super::state::{
    ColdMxfp4Layer, DsaWeights, GdpWeights, MoeWeights, NemoChonkBlockProbe, NemoChonkMtpOutput,
    NemoChonkProbeOutput, NemoChonkTarget, NEMOCHONK_DSA_MAX_SPLITS,
};

#[allow(
    clippy::too_many_arguments,
    reason = "dispatches GDP conv1d + Householder=3 recurrence + wo projection"
)]
fn run_gdp_mixer(
    catalog: &KernelCatalog,
    list: &mut ImmediateList,
    gdp: &GdpWeights,
    d_in: u64,
    d_qkv: u64,
    d_qkv_conv: u64,
    d_dbg: u64,
    d_mid: u64,
    d_out: u64,
    state_snaps: Option<u64>,
    m: i32,
    pos_start: i32,
    gdp_heads: i32,
    norm_eps: f32,
) -> Result<(), EngineError> {
    let gdn = GdnKernels::new(catalog);
    let nc = NemoChonkKernels::new(catalog);
    gdp.wqkv.linear_f16(catalog, list, d_in, d_qkv, m)?;
    gdp.w_dbg.linear_f16(catalog, list, d_in, d_dbg, m)?;
    gdn.gdn_conv1d_silu(
        list,
        &GdnConv1dArgs {
            qkv_in: d_qkv,
            conv_w: gdp.qkv_conv_w.addr,
            conv_bias: None,
            conv_state: gdp.conv_state.addr,
            qkv_out: d_qkv_conv,
            m,
            channels: gdp_heads * 704,
            ring_pos_imm: pos_start,
            ring_pos_dev: None,
        },
        None,
        &[],
    )?;
    nc.gdp_step(
        list,
        &NemoChonkGdpStepArgs {
            qkv_in: d_qkv_conv,
            dbg_in: d_dbg,
            a_log: gdp.a_log.addr,
            dt_bias: gdp.dt_bias.addr,
            o_norm_w: gdp.o_norm.addr,
            state: gdp.rec_state.addr,
            out: d_mid,
            m,
            n_heads: gdp_heads,
            norm_eps,
            decay_lb: -1e30,
            state_snaps,
        },
        None,
        &[],
    )?;
    gdp.wo.linear_f16(catalog, list, d_mid, d_out, m)?;
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "dispatches DSA MQA-1 + Lightning Indexer KV populate + sparse/dense attention"
)]
fn run_dsa_mixer(
    catalog: &KernelCatalog,
    list: &mut ImmediateList,
    dsa: &DsaWeights,
    d_in: u64,
    d_qkv: u64,
    d_idx_q_norm: u64,
    d_idx_q: u64,
    d_idx_k_raw: u64,
    d_idx_w: u64,
    d_idx_scores: u64,
    d_idx_topk: u64,
    d_part_o: u64,
    d_part_ml: u64,
    d_mid: u64,
    d_out: u64,
    m: i32,
    pos_start: i32,
    dim: i32,
    n_heads: i32,
    head_dim: i32,
    idx_heads: i32,
    idx_dim: i32,
    idx_eps: f32,
    dsa_topk: i32,
) -> Result<(), EngineError> {
    let nc = NemoChonkKernels::new(catalog);
    let q_dim = n_heads * head_dim;
    let qkv_stride = q_dim + 2 * head_dim;
    let total_len = pos_start + m;

    // 1. QKV projection + scatter K/V into planar FP16 KV caches.
    dsa.wqkv.linear_f16(catalog, list, d_in, d_qkv, m)?;
    nc.dsa_kv_scatter(
        list,
        &DsaKvScatterArgs {
            qkv_in: d_qkv,
            k_cache: dsa.k_cache.addr,
            v_cache: dsa.v_cache.addr,
            m,
            q_dim,
            head_dim,
            qkv_stride,
            start_pos: pos_start,
        },
        None,
        &[],
    )?;

    // 2. Always populate indexer key cache `ik_cache[pos_start..total_len, idx_dim]` so
    //    future tokens crossing `dsa_topk` have full historical indexer keys.
    dsa.idx_wk.linear_f16(catalog, list, d_in, d_idx_k_raw, m)?;
    let ik_dst = dsa
        .ik_cache
        .offset_bytes((pos_start as usize) * (idx_dim as usize) * 2)
        .addr;
    nc.layernorm_f16(
        list,
        &LayerNormF16Args {
            x: d_idx_k_raw,
            w: dsa.idx_k_norm_w.addr,
            b: dsa.idx_k_norm_b.addr,
            out: ik_dst,
            m,
            dim: idx_dim,
            eps: idx_eps,
        },
        None,
        &[],
    )?;

    // 3. Only evaluate indexer queries, scores, and radix top-K when `total_len > dsa_topk`.
    let topk_ptr = if total_len > dsa_topk {
        nc.layernorm_f16(
            list,
            &LayerNormF16Args {
                x: d_in,
                w: dsa.idx_q_norm_w.addr,
                b: dsa.idx_q_norm_b.addr,
                out: d_idx_q_norm,
                m,
                dim,
                eps: idx_eps,
            },
            None,
            &[],
        )?;
        dsa.idx_wq_b
            .linear_f16(catalog, list, d_idx_q_norm, d_idx_q, m)?;
        dsa.idx_weights_proj
            .linear_f16(catalog, list, d_in, d_idx_w, m)?;
        let inv_sqrt_hd = ((idx_heads * idx_dim) as f32).sqrt().recip();
        nc.dsa_indexer_scores(
            list,
            &DsaIndexerScoresArgs {
                iq: d_idx_q,
                ik_cache: dsa.ik_cache.addr,
                iw: d_idx_w,
                scores_out: d_idx_scores,
                q_len: m,
                kv_len: total_len,
                start_pos: pos_start,
                score_stride: total_len,
                iw_stride: ((idx_heads as usize).next_multiple_of(16)) as i32,
                inv_sqrt_hd,
            },
            None,
            &[],
        )?;
        nc.dsa_radix_topk(
            list,
            d_idx_scores,
            d_idx_topk,
            m,
            pos_start,
            total_len,
            dsa_topk,
            None,
            &[],
        )?;
        Some(d_idx_topk)
    } else {
        None
    };

    // 4. MQA-1 NoPE Attention (split-KV for single-token long-context decode, single-pass otherwise).
    let eff_len = total_len.min(dsa_topk);
    let num_splits = if m == 1 && eff_len >= 128 {
        ((eff_len + 63) / 64).clamp(2, NEMOCHONK_DSA_MAX_SPLITS as i32)
    } else {
        1
    };
    let scale = (head_dim as f32).sqrt().recip();
    if num_splits == 1 {
        nc.dsa_mqa256_fwd(
            list,
            &DsaMqa256FwdArgs {
                q_in: d_qkv,
                k_cache: dsa.k_cache.addr,
                v_cache: dsa.v_cache.addr,
                topk_ids: topk_ptr,
                out: Some(d_mid),
                partial_o: None,
                partial_ml: None,
                q_len: m,
                start_pos: pos_start,
                topk: dsa_topk,
                q_stride: qkv_stride,
                n_heads,
                num_splits: 1,
                scale,
            },
            None,
            &[],
        )?;
    } else {
        nc.dsa_mqa256_fwd(
            list,
            &DsaMqa256FwdArgs {
                q_in: d_qkv,
                k_cache: dsa.k_cache.addr,
                v_cache: dsa.v_cache.addr,
                topk_ids: topk_ptr,
                out: None,
                partial_o: Some(d_part_o),
                partial_ml: Some(d_part_ml),
                q_len: m,
                start_pos: pos_start,
                topk: dsa_topk,
                q_stride: qkv_stride,
                n_heads,
                num_splits,
                scale,
            },
            None,
            &[],
        )?;
        nc.dsa_mqa256_split_reduce(
            list,
            d_part_o,
            d_part_ml,
            d_mid,
            m,
            n_heads,
            num_splits,
            None,
            &[],
        )?;
    }
    dsa.wo.linear_f16(catalog, list, d_mid, d_out, m)?;
    Ok(())
}

fn make_expert_view(
    cold: &ColdMxfp4Layer,
    eid: usize,
    w1_qw_u32: usize,
    w1_sc_u8: usize,
    w2_qw_u32: usize,
    w2_sc_u8: usize,
) -> Mxfp4Relu2ExpertView<'_> {
    Mxfp4Relu2ExpertView {
        w1_qw: &cold.w1_qw[eid * w1_qw_u32..(eid + 1) * w1_qw_u32],
        w1_sc: &cold.w1_sc[eid * w1_sc_u8..(eid + 1) * w1_sc_u8],
        w2_qw: &cold.w2_qw[eid * w2_qw_u32..(eid + 1) * w2_qw_u32],
        w2_sc: &cold.w2_sc[eid * w2_sc_u8..(eid + 1) * w2_sc_u8],
    }
}

type MoeRouteProbe = (Vec<i32>, Vec<f32>);

impl NemoChonkTarget {
    /// Resets all GDP conv/recurrent states and DSA/MTP KV caches to zero.
    pub(crate) fn reset_recurrent_and_kv_state(&mut self) -> Result<(), EngineError> {
        self.drain_pending_promo()?;
        {
            let list = self.runtime.compute()?;
            self.state_arena
                .for_each_slab_mut(|slab| list.fill_zero(slab, None, &[]))?;
            list.synchronize()?;
        }
        self.seq_pos = 0;
        self.mtp_seq_pos = 0;
        self.cached_tokens.clear();
        self.gdp_checkpoint_len = 0;
        self.mtp_checkpoint_len = 0;
        Ok(())
    }

    /// Snapshots all 32 GDP `conv_state` ring buffers (`~4.1 MiB` total) via async D2D before a
    /// speculative verify chunk so rejected ring slots can be restored in `~0.01 ms`.
    pub(crate) fn snapshot_gdp_conv_pre(&mut self) -> Result<(), EngineError> {
        let gdp_heads = self.cfg.nemochonk.gdp_num_heads as usize;
        let conv_b = 4 * gdp_heads * 704 * 2;
        let list = self.runtime.compute()?;
        let mut gdp_idx = 0usize;
        for blk in &self.blocks {
            let Some(gdp) = blk.gdp else { continue };
            gdp.conv_state.copy_d2d_to_slice(
                &self.state_arena,
                &mut self.ws_arena,
                self.ws.d_gdp_conv_snaps[gdp_idx],
                list,
                conv_b,
                None,
                &[],
            )?;
            gdp_idx += 1;
        }
        Ok(())
    }

    /// Rolls back all 32 GDP `rec_state` and `conv_state` ring buffers after a speculative verify
    /// chunk `[pos_start .. pos_start + k + 1]` that accepted `accepted < k` draft tokens (`~0.06 ms` D2D).
    pub(crate) fn rollback_gdp_after_verify(
        &mut self,
        pos_start: usize,
        accepted: usize,
        k: usize,
    ) -> Result<(), EngineError> {
        if accepted >= k {
            return Ok(());
        }
        let gdp_heads = self.cfg.nemochonk.gdp_num_heads as usize;
        let rec_b = gdp_heads * 64 * 128 * 4;
        let tap_b = gdp_heads * 704 * 2;
        let list = self.runtime.compute()?;
        let mut gdp_idx = 0usize;
        for blk in &self.blocks {
            let Some(gdp) = blk.gdp else { continue };
            self.ws.d_gdp_rec_snaps[gdp_idx]
                .offset_bytes(accepted * rec_b)
                .copy_d2d_to_slice(
                    &self.ws_arena,
                    &mut self.state_arena,
                    gdp.rec_state,
                    list,
                    rec_b,
                    None,
                    &[],
                )?;
            for j in (accepted + 1)..=k {
                let slot = (pos_start + j) % 4;
                self.ws.d_gdp_conv_snaps[gdp_idx]
                    .offset_bytes(slot * tap_b)
                    .copy_d2d_to_slice(
                        &self.ws_arena,
                        &mut self.state_arena,
                        gdp.conv_state.offset_bytes(slot * tap_b),
                        list,
                        tap_b,
                        None,
                        &[],
                    )?;
            }
            gdp_idx += 1;
        }
        Ok(())
    }

    /// Saves the 32 GDP conv+recurrent states (`~28.8 MiB`) to host RAM at the current prefix length
    /// so multi-turn requests can restore the shared prefix in ~2 ms (DSA KV caches are append-only).
    pub(crate) fn save_prefix_checkpoint_impl(
        &mut self,
        tokens: &[i32],
    ) -> Result<(), EngineError> {
        if tokens.is_empty()
            || tokens.len() != self.seq_pos
            || self.cached_tokens.len() < tokens.len()
            || self.cached_tokens[..tokens.len()] != *tokens
        {
            return Ok(());
        }
        let gdp_heads = self.cfg.nemochonk.gdp_num_heads as usize;
        let conv_b = 4 * gdp_heads * 704 * 2;
        let rec_b = gdp_heads * 64 * 128 * 4;
        let num_gdp = self.blocks.iter().filter(|b| b.gdp.is_some()).count();
        let total_b = num_gdp * (conv_b + rec_b);
        if self.gdp_checkpoint_bytes.len() != total_b {
            self.gdp_checkpoint_bytes.resize(total_b, 0);
        }

        let list = self.runtime.compute()?;
        let mut off = 0usize;
        for blk in &self.blocks {
            let Some(gdp) = blk.gdp else { continue };
            for (slice, len) in [(gdp.conv_state, conv_b), (gdp.rec_state, rec_b)] {
                slice.copy_d2h(
                    &self.state_arena,
                    list,
                    &mut self.ws.h_gdp_ckpt_stage,
                    0,
                    len,
                    None,
                    &[],
                )?;
                list.synchronize()?;
                self.gdp_checkpoint_bytes[off..off + len]
                    .copy_from_slice(&self.ws.h_gdp_ckpt_stage.as_bytes()[..len]);
                off += len;
            }
        }
        self.gdp_checkpoint_len = tokens.len();
        Ok(())
    }

    /// Restores a matching L1 prefix from live state (`0 ms`) or the saved GDP recurrent checkpoint
    /// (`~2 ms` H2D for 28.8 MiB; DSA KV caches remain intact in VRAM).
    pub(crate) fn try_restore_prefix_impl(
        &mut self,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
    ) -> Result<PrefixRestore, EngineError> {
        let lcp = l1_lcp_prefix_len(&self.cached_tokens, prompt_ids, max_restore_tokens);
        if lcp == 0 {
            return Ok(PrefixRestore::default());
        }
        if lcp == self.seq_pos {
            return Ok(PrefixRestore {
                cache_tier: 1,
                cached_tokens: lcp,
                restore_ms: 0.0,
                exact_next_token: None,
            });
        }
        if self.gdp_checkpoint_len == 0 || lcp < self.gdp_checkpoint_len {
            return Ok(PrefixRestore::default());
        }
        let t0 = Instant::now();
        let gdp_heads = self.cfg.nemochonk.gdp_num_heads as usize;
        let conv_b = 4 * gdp_heads * 704 * 2;
        let rec_b = gdp_heads * 64 * 128 * 4;
        let list = self.runtime.compute()?;
        let mut off = 0usize;
        for blk in &self.blocks {
            let Some(gdp) = blk.gdp else { continue };
            for (slice, len) in [(gdp.conv_state, conv_b), (gdp.rec_state, rec_b)] {
                self.ws.h_gdp_ckpt_stage.as_bytes_mut()[..len]
                    .copy_from_slice(&self.gdp_checkpoint_bytes[off..off + len]);
                slice.copy_h2d(
                    &mut self.state_arena,
                    list,
                    &self.ws.h_gdp_ckpt_stage,
                    0,
                    len,
                    None,
                    &[],
                )?;
                list.synchronize()?;
                off += len;
            }
        }
        let restore_len = self.gdp_checkpoint_len;
        self.cached_tokens.truncate(restore_len);
        self.seq_pos = restore_len;
        Ok(PrefixRestore {
            cache_tier: 1,
            cached_tokens: restore_len,
            restore_ms: t0.elapsed().as_secs_f64() * 1000.0,
            exact_next_token: None,
        })
    }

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
            "NemoChonkTarget",
            tokens,
            pos_start,
            max_ctx,
            chunk_m,
            compute_last,
            want_logits,
            |chunk, pos, comp_last, logits| self.forward_chunk(chunk, pos, comp_last, logits),
        )
    }

    /// Runs one contiguous token chunk (`1 <= tokens.len() <= prefill_chunk_m`).
    pub(crate) fn forward_chunk(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let out =
            self.forward_chunk_with_probes(tokens, pos_start, compute_last, want_logits, &[])?;
        Ok((out.next_token, out.logits))
    }

    /// Runs trunk prefill/decode and returns logits, hidden states, and optional block probes.
    pub fn forward_with_probes(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        want_logits: bool,
        probe_blocks: &[usize],
    ) -> Result<NemoChonkProbeOutput, EngineError> {
        self.forward_chunk_with_probes(tokens, pos_start, true, want_logits, probe_blocks)
    }

    pub(crate) fn drain_pending_promo(&mut self) -> Result<(), EngineError> {
        if let Some(swap) = self.pending_promo.take() {
            self.ws
                .ev_promo
                .wait_bounded_spin_us(ROUTE_SPIN_BUDGET_US)?;
            self.ws.ev_promo.reset()?;
            self.residency
                .finish_swap(&swap)
                .map_err(|e| EngineError::Runtime(format!("finish_swap failed: {e}")))?;
        }
        Ok(())
    }

    fn maybe_schedule_eplb_swap(
        &mut self,
        moe_idx: usize,
        wait_hot_moe: bool,
    ) -> Result<(), EngineError> {
        if !self.enable_eplb || self.pending_promo.is_some() {
            return Ok(());
        }
        let mut swaps = Vec::new();
        self.residency
            .plan_rebalance(moe_idx as u32, &mut swaps)
            .map_err(|e| EngineError::Runtime(format!("plan_rebalance failed: {e}")))?;
        let Some(swap) = swaps.into_iter().next() else {
            return Ok(());
        };
        let Some(blk_moe) = self
            .blocks
            .iter()
            .filter_map(|b| b.moe)
            .find(|m| m.moe_layer_idx == moe_idx)
        else {
            return Ok(());
        };
        let inter = self.cfg.moe_intermediate_size as usize;
        let latent = self.cfg.nemochonk.moe_latent_dim as usize;
        let w1_qw_u32 = Mxfp4G32Spec::qweight_u32_count(inter, latent);
        let w1_sc_u8 = Mxfp4G32Spec::scale_u8_count(inter, latent);
        let w2_qw_u32 = Mxfp4G32Spec::qweight_u32_count(latent, inter);
        let w2_sc_u8 = Mxfp4G32Spec::scale_u8_count(latent, inter);
        let eid = swap.promote_expert as usize;
        let slot = swap.vram_slot as usize;

        let cold = &self.cold_layers[moe_idx];
        let b0: &[u8] = cast_slice(&cold.w1_qw[eid * w1_qw_u32..(eid + 1) * w1_qw_u32]);
        let b1: &[u8] = &cold.w1_sc[eid * w1_sc_u8..(eid + 1) * w1_sc_u8];
        let b2: &[u8] = cast_slice(&cold.w2_qw[eid * w2_qw_u32..(eid + 1) * w2_qw_u32]);
        let b3: &[u8] = &cold.w2_sc[eid * w2_sc_u8..(eid + 1) * w2_sc_u8];

        let dst = self.ws.h_promo_stage.as_bytes_mut();
        let o0 = 0;
        let o1 = o0 + b0.len();
        let o2 = o1 + b1.len();
        let o3 = o2 + b2.len();
        dst[o0..o1].copy_from_slice(b0);
        dst[o1..o2].copy_from_slice(b1);
        dst[o2..o3].copy_from_slice(b2);
        dst[o3..o3 + b3.len()].copy_from_slice(b3);

        self.residency
            .begin_swap(&swap)
            .map_err(|e| EngineError::Runtime(format!("begin_swap failed: {e}")))?;

        let copy = self.runtime.copy()?;
        let hot_wait_arr = [&self.ws.ev_hot_moe];
        let first_wait: &[&xedeek_l0::Event] = if wait_hot_moe { &hot_wait_arr } else { &[] };
        blk_moe.hot_w1_qw.offset_bytes(slot * b0.len()).copy_h2d(
            &mut self.weight_arena,
            copy,
            &self.ws.h_promo_stage,
            o0,
            b0.len(),
            None,
            first_wait,
        )?;
        blk_moe.hot_w1_sc.offset_bytes(slot * b1.len()).copy_h2d(
            &mut self.weight_arena,
            copy,
            &self.ws.h_promo_stage,
            o1,
            b1.len(),
            None,
            &[],
        )?;
        blk_moe.hot_w2_qw.offset_bytes(slot * b2.len()).copy_h2d(
            &mut self.weight_arena,
            copy,
            &self.ws.h_promo_stage,
            o2,
            b2.len(),
            None,
            &[],
        )?;
        blk_moe.hot_w2_sc.offset_bytes(slot * b3.len()).copy_h2d(
            &mut self.weight_arena,
            copy,
            &self.ws.h_promo_stage,
            o3,
            b3.len(),
            Some(&self.ws.ev_promo),
            &[],
        )?;
        self.pending_promo = Some(swap);
        Ok(())
    }

    /// Completes the routed MoE stage after `ev_route` signals, evaluating cold experts on CPU
    /// (overlapped with GPU mixer/shared) and hot experts on GPU, then norm + up_proj -> `d_routed_out`.
    fn finish_routed_moe(
        &mut self,
        moe: &MoeWeights,
        cold_override: Option<&ColdMxfp4Layer>,
        m: usize,
        want_probe: bool,
    ) -> Result<Option<MoeRouteProbe>, EngineError> {
        let nc = self.cfg.nemochonk;
        let latent = nc.moe_latent_dim as usize;
        let inter = self.cfg.moe_intermediate_size as usize;
        let top_k = self.cfg.num_experts_per_tok as usize;
        let clamp_scale = nc.relu2_clamp_scale;
        let eps = self.cfg.rms_norm_eps;
        let m_i32 = m as i32;

        let w1_qw_u32 = Mxfp4G32Spec::qweight_u32_count(inter, latent);
        let w1_sc_u8 = Mxfp4G32Spec::scale_u8_count(inter, latent);
        let w2_qw_u32 = Mxfp4G32Spec::qweight_u32_count(latent, inter);
        let w2_sc_u8 = Mxfp4G32Spec::scale_u8_count(latent, inter);

        // Wait for router IDs, weights, and latent_in D2H (already running in parallel with GPU mixer!).
        self.ws
            .ev_route
            .wait_bounded_spin_us(ROUTE_SPIN_BUDGET_US)?;
        self.ws.ev_route.reset()?;

        let is_mtp = cold_override.is_some();
        let has_hot_pool = !is_mtp && self.hot_cap > 0;
        if has_hot_pool
            && self
                .pending_promo
                .is_some_and(|s| s.layer_idx as usize == moe.moe_layer_idx)
        {
            self.drain_pending_promo()?;
        }

        let ids_all: &[i32] = cast_slice(&self.ws.h_router_ids.as_bytes()[..m * top_k * 4]);
        let wts_all: &[f32] = cast_slice(&self.ws.h_router_wts.as_bytes()[..m * top_k * 4]);
        let probe_out = want_probe.then(|| {
            let off = (m - 1) * top_k;
            (
                ids_all[off..off + top_k].to_vec(),
                wts_all[off..off + top_k].to_vec(),
            )
        });

        if has_hot_pool && m <= 4 {
            let _ = self
                .residency
                .record_decode_round(moe.moe_layer_idx as u32, ids_all, m, top_k);
        }
        let signal_hot_for_eplb =
            has_hot_pool && m <= 4 && self.enable_eplb && self.pending_promo.is_none();

        let latent_src_addr: u64;

        if m == 1 {
            let mut hot_slots = [0i32; 16];
            let mut hot_wts = [0.0f32; 16];
            let mut hot_cnt = 0usize;
            let mut cold_eids = [0usize; 16];
            let mut cold_wts = [0.0f32; 16];
            let mut cold_cnt = 0usize;

            for k in 0..top_k {
                let eid = ids_all[k];
                let wt = wts_all[k];
                if eid < 0 {
                    continue;
                }
                let slot = if has_hot_pool {
                    self.residency
                        .slot_of(moe.moe_layer_idx as u32, eid as u32)
                        .unwrap_or(-1)
                } else {
                    -1
                };
                if slot >= 0 {
                    hot_slots[hot_cnt] = i32::from(slot);
                    hot_wts[hot_cnt] = wt;
                    hot_cnt += 1;
                } else {
                    cold_eids[cold_cnt] = eid as usize;
                    cold_wts[cold_cnt] = wt;
                    cold_cnt += 1;
                }
            }

            if cold_cnt > 0 {
                let cold = cold_override.unwrap_or_else(|| &self.cold_layers[moe.moe_layer_idx]);
                let views: Vec<Mxfp4Relu2ExpertView<'_>> = (0..cold_cnt)
                    .map(|i| {
                        make_expert_view(
                            cold,
                            cold_eids[i],
                            w1_qw_u32,
                            w1_sc_u8,
                            w2_qw_u32,
                            w2_sc_u8,
                        )
                    })
                    .collect();
                let x_f16: &[u16] = cast_slice(&self.ws.h_latent_in.as_bytes()[..latent * 2]);
                let y_f16: &mut [u16] =
                    cast_slice_mut(&mut self.ws.h_y_cpu.as_bytes_mut()[..latent * 2]);
                self.cpu_engine
                    .eval_mxfp4_relu2_experts_f16(
                        x_f16,
                        &views,
                        &cold_wts[..cold_cnt],
                        latent,
                        inter,
                        clamp_scale,
                        y_f16,
                    )
                    .map_err(|e| EngineError::Runtime(format!("CPU MXFP4 MoE failed: {e}")))?;

                let list = self.runtime.compute()?;
                self.ws.d_y_cpu.copy_h2d(
                    &mut self.ws_arena,
                    list,
                    &self.ws.h_y_cpu,
                    0,
                    latent * 2,
                    None,
                    &[],
                )?;
            }

            if hot_cnt > 0 {
                if signal_hot_for_eplb {
                    self.ws.ev_hot_moe.reset()?;
                }
                self.ws.h_hot_ids.as_bytes_mut()[..hot_cnt * 4]
                    .copy_from_slice(cast_slice(&hot_slots[..hot_cnt]));
                self.ws.h_hot_wts.as_bytes_mut()[..hot_cnt * 4]
                    .copy_from_slice(cast_slice(&hot_wts[..hot_cnt]));
                let list = self.runtime.compute()?;
                self.ws.d_hot_ids.copy_h2d(
                    &mut self.ws_arena,
                    list,
                    &self.ws.h_hot_ids,
                    0,
                    hot_cnt * 4,
                    None,
                    &[],
                )?;
                self.ws.d_hot_wts.copy_h2d(
                    &mut self.ws_arena,
                    list,
                    &self.ws.h_hot_wts,
                    0,
                    hot_cnt * 4,
                    None,
                    &[],
                )?;
                let mxfp4 = Mxfp4Kernels::new(&self.catalog);
                mxfp4.moe_mxfp4_up_relu2(
                    list,
                    &MoeMxfp4UpRelu2Args {
                        x: self.ws.d_latent_in.addr,
                        experts_qw: moe.hot_w1_qw.addr,
                        experts_sc: moe.hot_w1_sc.addr,
                        active_expert_ids: self.ws.d_hot_ids.addr,
                        out_mid: self.ws.d_moe_mid.addr,
                        num_active: hot_cnt as i32,
                        inter: inter as i32,
                        hidden: latent as i32,
                        clamp_scale,
                    },
                    None,
                    &[],
                )?;
                mxfp4.moe_mxfp4_down_accum(
                    list,
                    &MoeMxfp4DownAccumArgs {
                        x_mid: self.ws.d_moe_mid.addr,
                        experts_qw: moe.hot_w2_qw.addr,
                        experts_sc: moe.hot_w2_sc.addr,
                        experts_bias: None,
                        active_expert_ids: self.ws.d_hot_ids.addr,
                        active_expert_weights: self.ws.d_hot_wts.addr,
                        y: self.ws.d_latent_out.addr,
                        num_active: hot_cnt as i32,
                        hidden: latent as i32,
                        inter: inter as i32,
                        residual_add: (cold_cnt > 0).then_some(self.ws.d_y_cpu.addr),
                    },
                    signal_hot_for_eplb.then_some(&self.ws.ev_hot_moe),
                    &[],
                )?;
                latent_src_addr = self.ws.d_latent_out.addr;
            } else {
                latent_src_addr = self.ws.d_y_cpu.addr;
            }

            if has_hot_pool {
                self.maybe_schedule_eplb_swap(
                    moe.moe_layer_idx,
                    signal_hot_for_eplb && hot_cnt > 0,
                )?;
            }
        } else {
            // Multi-token prefill (M >= 2): group hot & cold experts separately.
            let mut hot_by_slot: BTreeMap<i32, Vec<(i32, f32)>> = BTreeMap::new();
            let mut cold_by_eid: BTreeMap<usize, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
            for tok in 0..m {
                for k in 0..top_k {
                    let eid = ids_all[tok * top_k + k];
                    let wt = wts_all[tok * top_k + k];
                    if eid < 0 {
                        continue;
                    }
                    let slot = if has_hot_pool {
                        self.residency
                            .slot_of(moe.moe_layer_idx as u32, eid as u32)
                            .unwrap_or(-1)
                    } else {
                        -1
                    };
                    if slot >= 0 {
                        hot_by_slot
                            .entry(i32::from(slot))
                            .or_default()
                            .push((tok as i32, wt));
                    } else {
                        let entry = cold_by_eid.entry(eid as usize).or_default();
                        entry.0.push(tok);
                        entry.1.push(wt);
                    }
                }
            }

            let has_cold = !cold_by_eid.is_empty();
            if has_cold {
                let cold = cold_override.unwrap_or_else(|| &self.cold_layers[moe.moe_layer_idx]);
                let groups: Vec<Mxfp4Relu2Group<'_>> = cold_by_eid
                    .iter()
                    .map(|(&eid, (toks, wts))| Mxfp4Relu2Group {
                        expert: make_expert_view(
                            cold, eid, w1_qw_u32, w1_sc_u8, w2_qw_u32, w2_sc_u8,
                        ),
                        token_indices: toks,
                        route_weights: wts,
                    })
                    .collect();
                let x_f16: &[u16] = cast_slice(&self.ws.h_latent_in.as_bytes()[..m * latent * 2]);
                let y_f16: &mut [u16] =
                    cast_slice_mut(&mut self.ws.h_y_cpu.as_bytes_mut()[..m * latent * 2]);
                self.cpu_engine
                    .eval_mxfp4_relu2_grouped_f16(
                        x_f16,
                        m,
                        &groups,
                        latent,
                        inter,
                        clamp_scale,
                        y_f16,
                    )
                    .map_err(|e| {
                        EngineError::Runtime(format!("CPU grouped MXFP4 MoE failed: {e}"))
                    })?;

                let list = self.runtime.compute()?;
                self.ws.d_y_cpu.copy_h2d(
                    &mut self.ws_arena,
                    list,
                    &self.ws.h_y_cpu,
                    0,
                    m * latent * 2,
                    None,
                    &[],
                )?;
            }

            let has_hot_groups = !hot_by_slot.is_empty();
            if hot_by_slot.is_empty() {
                latent_src_addr = self.ws.d_y_cpu.addr;
            } else {
                if signal_hot_for_eplb {
                    self.ws.ev_hot_moe.reset()?;
                }
                let num_groups = hot_by_slot.len();
                let stride = m;
                let mut slots = vec![0i32; num_groups];
                let mut cnts = vec![0i32; num_groups];
                let mut tids = vec![0i32; num_groups * stride];
                let mut pids = vec![0i32; num_groups * stride];
                let mut wts = vec![0.0f32; num_groups * stride];
                let mut tok_cnt = vec![0i32; m];
                let mut tok_pair_ids = vec![0i32; m * top_k];
                let mut pair_cursor = 0i32;

                for (g, (&slot, pairs)) in hot_by_slot.iter().enumerate() {
                    slots[g] = slot;
                    cnts[g] = pairs.len() as i32;
                    for (j, &(tok, wt)) in pairs.iter().enumerate() {
                        let pid = pair_cursor;
                        pair_cursor += 1;
                        tids[g * stride + j] = tok;
                        pids[g * stride + j] = pid;
                        wts[g * stride + j] = wt;
                        let tu = tok as usize;
                        let c = tok_cnt[tu] as usize;
                        tok_pair_ids[tu * top_k + c] = pid;
                        tok_cnt[tu] += 1;
                    }
                }

                let meta_buf = self.ws.h_grp_meta.as_bytes_mut();
                let mut off = 0usize;
                let mut push_slice = |bytes: &[u8]| -> (usize, usize) {
                    let start = off;
                    meta_buf[start..start + bytes.len()].copy_from_slice(bytes);
                    off += bytes.len();
                    (start, bytes.len())
                };
                let s_slots = push_slice(cast_slice(&slots));
                let s_cnts = push_slice(cast_slice(&cnts));
                let s_tids = push_slice(cast_slice(&tids));
                let s_pids = push_slice(cast_slice(&pids));
                let s_wts = push_slice(cast_slice(&wts));
                let s_tcnt = push_slice(cast_slice(&tok_cnt));
                let s_tpids = push_slice(cast_slice(&tok_pair_ids));

                let list = self.runtime.compute()?;
                for (dst, (start, len)) in [
                    (self.ws.d_grp_slots, s_slots),
                    (self.ws.d_grp_cnt, s_cnts),
                    (self.ws.d_grp_tok_ids, s_tids),
                    (self.ws.d_grp_pair_ids, s_pids),
                    (self.ws.d_grp_wts, s_wts),
                    (self.ws.d_tok_cnt, s_tcnt),
                    (self.ws.d_tok_pair_ids, s_tpids),
                ] {
                    dst.copy_h2d(
                        &mut self.ws_arena,
                        list,
                        &self.ws.h_grp_meta,
                        start,
                        len,
                        None,
                        &[],
                    )?;
                }

                let mxfp4 = Mxfp4Kernels::new(&self.catalog);
                let groups = MoeGroupBufs {
                    slots: self.ws.d_grp_slots.addr,
                    tok_cnt: self.ws.d_grp_cnt.addr,
                    tok_ids: self.ws.d_grp_tok_ids.addr,
                    pair_ids: self.ws.d_grp_pair_ids.addr,
                    tok_wts: self.ws.d_grp_wts.addr,
                };
                mxfp4.moe_mxfp4_up_relu2_grouped(
                    list,
                    &MoeMxfp4UpRelu2GroupedArgs {
                        x: self.ws.d_latent_in.addr,
                        experts_qw: moe.hot_w1_qw.addr,
                        experts_sc: moe.hot_w1_sc.addr,
                        groups,
                        out_mid: self.ws.d_moe_mid.addr,
                        num_groups: num_groups as i32,
                        group_stride: stride as i32,
                        inter: inter as i32,
                        hidden: latent as i32,
                        clamp_scale,
                    },
                    None,
                    &[],
                )?;
                mxfp4.moe_mxfp4_down_grouped_stage1(
                    list,
                    &MoeMxfp4DownGroupedStage1Args {
                        x_mid: self.ws.d_moe_mid.addr,
                        experts_qw: moe.hot_w2_qw.addr,
                        experts_sc: moe.hot_w2_sc.addr,
                        experts_bias: None,
                        groups,
                        pair_out_half: self.ws.d_moe_pair_out.addr,
                        num_groups: num_groups as i32,
                        group_stride: stride as i32,
                        hidden: latent as i32,
                        inter: inter as i32,
                    },
                    signal_hot_for_eplb.then_some(&self.ws.ev_hot_moe),
                    &[],
                )?;
                MoeKernels::new(&self.catalog).moe_w4a16_down_reduce_stage2(
                    list,
                    &MoeDownReduceArgs {
                        pair_out_half: self.ws.d_moe_pair_out.addr,
                        tok_hot_cnt: self.ws.d_tok_cnt.addr,
                        tok_hot_pair_ids: self.ws.d_tok_pair_ids.addr,
                        y: self.ws.d_latent_out.addr,
                        m: m_i32,
                        top_k: top_k as i32,
                        hidden: latent as i32,
                        residual_add: has_cold.then_some(self.ws.d_y_cpu.addr),
                    },
                    None,
                    &[],
                )?;
                latent_src_addr = self.ws.d_latent_out.addr;
            }
            if has_hot_pool && m <= 4 {
                self.maybe_schedule_eplb_swap(
                    moe.moe_layer_idx,
                    signal_hot_for_eplb && has_hot_groups,
                )?;
            }
        }

        // RMSNorm(latent) -> up_proj [latent -> dim] -> d_routed_out.
        let list = self.runtime.compute()?;
        rmsnorm_f16(
            &self.catalog,
            list,
            latent_src_addr,
            moe.expert_norm.addr,
            self.ws.d_latent_norm.addr,
            m_i32,
            latent as i32,
            eps,
        )?;
        moe.up_proj.linear_f16(
            &self.catalog,
            list,
            self.ws.d_latent_norm.addr,
            self.ws.d_routed_out.addr,
            m_i32,
        )?;
        Ok(probe_out)
    }

    /// Executes all 40 trunk blocks and optional final Wide Residual readout -> `ws.d_last_h`.
    pub(crate) fn run_trunk_and_readout(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        compute_readout: bool,
        record_gdp_snaps: bool,
        probe_blocks: &[usize],
    ) -> Result<Vec<NemoChonkBlockProbe>, EngineError> {
        let m = tokens.len();
        if m == 0 || m > self.prefill_chunk_m {
            return Err(EngineError::Runtime(format!(
                "NemoChonkTarget::forward_chunk invalid m={m} (max={})",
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

        let nc = self.cfg.nemochonk;
        let dim = self.cfg.hidden_size as usize;
        let dense_inter = self.cfg.intermediate_size as usize;
        let moe_inter = self.cfg.moe_intermediate_size as usize;
        let latent = nc.moe_latent_dim as usize;
        let n_heads = self.cfg.num_attention_heads as i32;
        let head_dim = self.cfg.head_dim as i32;
        let gdp_heads = nc.gdp_num_heads as i32;
        let idx_heads = nc.dsa_idx_heads as i32;
        let idx_dim = nc.dsa_idx_head_dim as i32;
        let num_experts = self.cfg.num_experts as i32;
        let top_k = self.cfg.num_experts_per_tok as usize;
        let eps = self.cfg.rms_norm_eps;
        let clamp_scale = nc.relu2_clamp_scale;
        let m_i32 = m as i32;

        // 1. Stage embeddings -> broadcast into FP32 3-stream Wide Residual state.
        {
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
            NemoChonkKernels::new(&self.catalog).wide_res_init(
                list,
                self.ws.d_embed.addr,
                self.ws.d_streams.addr,
                m_i32,
                dim as i32,
                3,
                None,
                &[],
            )?;
        }

        let mut probes = Vec::new();
        let num_blocks = self.blocks.len();
        let mut gdp_idx = 0usize;

        // 2. Execute all 40 fused decoder blocks.
        for bid in 0..num_blocks {
            let blk = self.blocks[bid];
            let want_probe = probe_blocks.contains(&bid);

            // Step A: Read attention input (and shortcut MoE input BEFORE mixer writes!).
            {
                let nc_k = NemoChonkKernels::new(&self.catalog);
                let list = self.runtime.compute()?;
                nc_k.wide_res_read_rmsnorm(
                    list,
                    &WideResReadRmsNormArgs {
                        streams: self.ws.d_streams.addr,
                        read_w: blk.attn_conn.read_w.addr,
                        norm_w: blk.attn_norm.addr,
                        out: self.ws.d_attn_in.addr,
                        m: m_i32,
                        dim: dim as i32,
                        eps,
                    },
                    None,
                    &[],
                )?;

                if let Some(moe) = blk.moe {
                    // Launch Shortcut MoE router + latent down_proj BEFORE mixer so cold CPU
                    // MXFP4_G32 evaluation overlaps 100% with the GPU GDP/DSA mixer + shared expert!
                    nc_k.wide_res_read_rmsnorm(
                        list,
                        &WideResReadRmsNormArgs {
                            streams: self.ws.d_streams.addr,
                            read_w: moe.shortcut_read_w.addr,
                            norm_w: moe.shortcut_norm.addr,
                            out: self.ws.d_shortcut_in.addr,
                            m: m_i32,
                            dim: dim as i32,
                            eps,
                        },
                        None,
                        &[],
                    )?;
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
                }

                // Step B: Run GDP or DSA mixer on GPU (overlapped with CPU route wait/cold MoE!).
                match blk.mixer_kind {
                    NemoChonkMixerKind::Gdp => {
                        let gdp = blk.gdp.as_ref().ok_or_else(|| {
                            EngineError::Runtime(format!("missing GDP weights on block {bid}"))
                        })?;
                        let snaps = record_gdp_snaps.then(|| self.ws.d_gdp_rec_snaps[gdp_idx].addr);
                        gdp_idx += 1;
                        run_gdp_mixer(
                            &self.catalog,
                            list,
                            gdp,
                            self.ws.d_attn_in.addr,
                            self.ws.d_qkv.addr,
                            self.ws.d_qkv_conv.addr,
                            self.ws.d_dbg.addr,
                            self.ws.d_mixer_mid.addr,
                            self.ws.d_mixer_out.addr,
                            snaps,
                            m_i32,
                            pos_start as i32,
                            gdp_heads,
                            eps,
                        )?;
                    }
                    NemoChonkMixerKind::Dsa => {
                        let dsa = blk.dsa.as_ref().ok_or_else(|| {
                            EngineError::Runtime(format!("missing DSA weights on block {bid}"))
                        })?;
                        run_dsa_mixer(
                            &self.catalog,
                            list,
                            dsa,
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
                    }
                }

                // Wide Residual write after mixer.
                nc_k.wide_res_write(
                    list,
                    &WideResWriteArgs {
                        streams: self.ws.d_streams.addr,
                        u: self.ws.d_mixer_out.addr,
                        extra: None,
                        ret_w: blk.attn_conn.ret_w.addr,
                        write_w: blk.attn_conn.write_w.addr,
                        m: m_i32,
                        dim: dim as i32,
                    },
                    None,
                    &[],
                )?;

                // Step C: FFN (Dense or Shared Expert submitted immediately while CPU runs cold MoE!).
                match blk.ffn_kind {
                    NemoChonkFfnKind::None => {}
                    NemoChonkFfnKind::Dense => {
                        let fc = blk.ffn_conn.ok_or_else(|| {
                            EngineError::Runtime(format!("missing ffn_conn on block {bid}"))
                        })?;
                        let df = blk.dense_ffn.as_ref().ok_or_else(|| {
                            EngineError::Runtime(format!("missing dense_ffn on block {bid}"))
                        })?;
                        nc_k.wide_res_read_rmsnorm(
                            list,
                            &WideResReadRmsNormArgs {
                                streams: self.ws.d_streams.addr,
                                read_w: fc.read_w.addr,
                                norm_w: blk.ffn_norm.addr,
                                out: self.ws.d_ffn_in.addr,
                                m: m_i32,
                                dim: dim as i32,
                                eps,
                            },
                            None,
                            &[],
                        )?;
                        df.w1.linear_f16(
                            &self.catalog,
                            list,
                            self.ws.d_ffn_in.addr,
                            self.ws.d_dense_mid.addr,
                            m_i32,
                        )?;
                        nc_k.clamped_relu2_inplace(
                            list,
                            self.ws.d_dense_mid.addr,
                            (m * dense_inter) as i32,
                            clamp_scale,
                            None,
                            &[],
                        )?;
                        df.w2.linear_f16(
                            &self.catalog,
                            list,
                            self.ws.d_dense_mid.addr,
                            self.ws.d_routed_out.addr,
                            m_i32,
                        )?;
                        nc_k.wide_res_write(
                            list,
                            &WideResWriteArgs {
                                streams: self.ws.d_streams.addr,
                                u: self.ws.d_routed_out.addr,
                                extra: None,
                                ret_w: fc.ret_w.addr,
                                write_w: fc.write_w.addr,
                                m: m_i32,
                                dim: dim as i32,
                            },
                            None,
                            &[],
                        )?;
                    }
                    NemoChonkFfnKind::Moe => {
                        let fc = blk.ffn_conn.ok_or_else(|| {
                            EngineError::Runtime(format!("missing ffn_conn on block {bid}"))
                        })?;
                        let moe = blk.moe.as_ref().ok_or_else(|| {
                            EngineError::Runtime(format!("missing moe on block {bid}"))
                        })?;
                        nc_k.wide_res_read_rmsnorm(
                            list,
                            &WideResReadRmsNormArgs {
                                streams: self.ws.d_streams.addr,
                                read_w: fc.read_w.addr,
                                norm_w: blk.ffn_norm.addr,
                                out: self.ws.d_ffn_in.addr,
                                m: m_i32,
                                dim: dim as i32,
                                eps,
                            },
                            None,
                            &[],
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
                }
            }

            // Step D: Complete routed MoE (cold CPU + hot GPU) and fuse `routed_out + shared_out` write.
            let mut p_moe_ids = Vec::new();
            let mut p_moe_wts = Vec::new();
            if let Some(moe) = blk.moe {
                let fc = blk.ffn_conn.ok_or_else(|| {
                    EngineError::Runtime(format!("missing ffn_conn on block {bid}"))
                })?;
                if let Some((ids, wts)) = self.finish_routed_moe(&moe, None, m, want_probe)? {
                    p_moe_ids = ids;
                    p_moe_wts = wts;
                }
                let list = self.runtime.compute()?;
                NemoChonkKernels::new(&self.catalog).wide_res_write(
                    list,
                    &WideResWriteArgs {
                        streams: self.ws.d_streams.addr,
                        u: self.ws.d_routed_out.addr,
                        extra: Some(self.ws.d_shared_out.addr),
                        ret_w: fc.ret_w.addr,
                        write_w: fc.write_w.addr,
                        m: m_i32,
                        dim: dim as i32,
                    },
                    None,
                    &[],
                )?;
            }

            if want_probe {
                let mut streams_l2 = [0.0f32; 3];
                let last_stream_off = (m - 1) * 3 * dim * 4;
                let bytes = 3 * dim * 4;
                let list = self.runtime.compute()?;
                self.ws.d_streams.offset_bytes(last_stream_off).copy_d2h(
                    &self.ws_arena,
                    list,
                    &mut self.ws.h_embed_stage,
                    0,
                    bytes,
                    None,
                    &[],
                )?;
                list.synchronize()?;
                let s_f32: &[f32] = cast_slice(&self.ws.h_embed_stage.as_bytes()[..bytes]);
                for s in 0..3 {
                    let sq: f64 = s_f32[s * dim..(s + 1) * dim]
                        .iter()
                        .map(|&v| f64::from(v) * f64::from(v))
                        .sum();
                    streams_l2[s] = sq.sqrt() as f32;
                }
                probes.push(NemoChonkBlockProbe {
                    block_idx: bid,
                    moe_top_ids: p_moe_ids,
                    moe_top_wts: p_moe_wts,
                    streams_l2,
                });
            }
        }

        self.seq_pos = pos_start + m;
        update_l1_cached_tokens(&mut self.cached_tokens, pos_start, tokens);

        if compute_readout {
            let list = self.runtime.compute()?;
            NemoChonkKernels::new(&self.catalog).wide_res_read_rmsnorm(
                list,
                &WideResReadRmsNormArgs {
                    streams: self.ws.d_streams.addr,
                    read_w: self.readout_w.addr,
                    norm_w: self.final_norm.addr,
                    out: self.ws.d_last_h.addr,
                    m: m_i32,
                    dim: dim as i32,
                    eps,
                },
                None,
                &[],
            )?;
        }
        Ok(probes)
    }

    /// Runs trunk prefill/decode chunk with optional per-block diagnostic probes.
    pub(crate) fn forward_chunk_with_probes(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
        probe_blocks: &[usize],
    ) -> Result<NemoChonkProbeOutput, EngineError> {
        let m = tokens.len();
        let dim = self.cfg.hidden_size as usize;
        let need_readout = compute_last || !probe_blocks.is_empty();
        let probes =
            self.run_trunk_and_readout(tokens, pos_start, need_readout, false, probe_blocks)?;

        let (next_tok, logits, h_bytes) = if need_readout {
            let list = self.runtime.compute()?;
            let h_bytes = if probe_blocks.is_empty() {
                Vec::new()
            } else {
                let n_b = m * dim * 2;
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
                self.ws.h_embed_stage.as_bytes()[..n_b].to_vec()
            };
            let (tok, logits) = if compute_last {
                let last_h_addr = self.ws.d_last_h.offset_bytes((m - 1) * dim * 2).addr;
                self.lm_head
                    .forward_last_token(&self.catalog, list, last_h_addr, want_logits)?
            } else {
                list.synchronize()?;
                (-1, None)
            };
            (tok, logits, h_bytes)
        } else {
            self.runtime.compute()?.synchronize()?;
            (-1, None, Vec::new())
        };

        Ok(NemoChonkProbeOutput {
            next_token: next_tok,
            logits,
            hidden_f16: h_bytes,
            probes,
        })
    }

    /// Runs a speculative verification batch (`1 <= tokens.len() <= 4`) with per-step GDP snapshots,
    /// returning Top-64 logits/IDs for all `m` tokens while leaving trunk hidden states in `ws.d_last_h`.
    pub(crate) fn forward_verify_topk64(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        self.drain_pending_promo()?;
        let m = tokens.len();
        if m > 1 {
            self.snapshot_gdp_conv_pre()?;
        }
        let _ = self.run_trunk_and_readout(tokens, pos_start, true, m > 1, &[])?;
        let list = self.runtime.compute()?;
        self.lm_head.forward_verify_topk64(
            &self.catalog,
            list,
            self.ws.d_last_h.addr,
            m,
            out_vals,
            out_ids,
        )
    }

    /// Runs the embedded Depth-3 MoE MTP layer directly from GPU `h_prev_dev` -> GPU `out_h_dev`
    /// (`out_h_dev` may safely differ from `ws.d_last_h` so trunk verify hiddens remain intact).
    pub(crate) fn forward_mtp_device(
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
        let (norm_e, norm_h, linear_e, linear_h, out_norm, attn_norm, dsa, ffn_norm, moe) = (
            mtp.norm_e,
            mtp.norm_h,
            mtp.linear_e,
            mtp.linear_h,
            mtp.out_norm,
            mtp.attn_norm,
            mtp.dsa,
            mtp.ffn_norm,
            mtp.moe,
        );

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

        {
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
}

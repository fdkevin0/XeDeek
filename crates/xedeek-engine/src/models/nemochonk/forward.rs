//! Hybrid GPU-hot + CPU-cold forward pass (decode `M=1`, chunked prefill `M<=128`,
//! Shortcut MoE overlap with GPU mixer, and embedded Depth-3 MoE MTP) for [`NemoChonkTarget`].

use std::collections::BTreeMap;
use std::time::Instant;

use bytemuck::{cast_slice, cast_slice_mut};
use xedeek_core::quant::mxfp4::Mxfp4G32Spec;
use xedeek_core::{ModelConfig, NemoChonkFfnKind, NemoChonkMixerKind};
use xedeek_cpu_moe::{Mxfp4Relu2ExpertView, Mxfp4Relu2Group};
use xedeek_l0::event::ROUTE_SPIN_BUDGET_US;
use xedeek_l0::{
    DsaIndexerScoresArgs, DsaKvScatterArgs, DsaMqa256FwdArgs, GdnConv1dArgs, GdnKernels,
    ImmediateList, KernelCatalog, LayerNormF16Args, MoeDownReduceArgs, MoeGroupBufs, MoeKernels,
    MoeMxfp4DownAccumArgs, MoeMxfp4DownGroupedStage1Args, MoeMxfp4UpRelu2Args,
    MoeMxfp4UpRelu2GroupedArgs, Mxfp4Kernels, NemoChonkGdpStepArgs, NemoChonkKernels,
    NemoChonkRouterArgs, WideResReadRmsNormArgs, WideResWriteArgs,
};

use crate::causal_target::PrefixRestore;
use crate::flash_next::moe_exec::{
    partition_m1_routes, GroupedHotCsr, GroupedMoeRoutes, M1RouteSplit,
};
use crate::models::causal::{rmsnorm_f16, run_prefill_chunks, update_l1_cached_tokens};
use crate::models::loader::stage_embed_to_dev;
use crate::models::nvme_cache::l1_lcp_prefix_len;
use crate::EngineError;

use super::state::{
    ColdMxfp4Layer, DenseFfnWeights, DsaWeights, GdpWeights, MoeWeights, NemoChonkBlockProbe,
    NemoChonkBlockWeights, NemoChonkProbeOutput, NemoChonkTarget, NemoChonkWorkspace, WideResConn,
    NEMOCHONK_DSA_MAX_SPLITS,
};

struct GdpMixerParams {
    m: i32,
    pos_start: i32,
    gdp_heads: i32,
    norm_eps: f32,
    state_snaps: Option<u64>,
}

fn run_gdp_mixer(
    catalog: &KernelCatalog,
    list: &mut ImmediateList,
    gdp: &GdpWeights,
    ws: &NemoChonkWorkspace,
    p: &GdpMixerParams,
) -> Result<(), EngineError> {
    let gdn = GdnKernels::new(catalog);
    let nc = NemoChonkKernels::new(catalog);
    gdp.wqkv
        .linear_f16(catalog, list, ws.d_attn_in.addr, ws.d_qkv.addr, p.m)?;
    gdp.w_dbg
        .linear_f16(catalog, list, ws.d_attn_in.addr, ws.d_dbg.addr, p.m)?;
    gdn.gdn_conv1d_silu(
        list,
        &GdnConv1dArgs {
            qkv_in: ws.d_qkv.addr,
            conv_w: gdp.qkv_conv_w.addr,
            conv_bias: None,
            conv_state: gdp.conv_state.addr,
            qkv_out: ws.d_qkv_conv.addr,
            m: p.m,
            channels: p.gdp_heads * 704,
            ring_pos_imm: p.pos_start,
            ring_pos_dev: None,
        },
        None,
        &[],
    )?;
    nc.gdp_step(
        list,
        &NemoChonkGdpStepArgs {
            qkv_in: ws.d_qkv_conv.addr,
            dbg_in: ws.d_dbg.addr,
            a_log: gdp.a_log.addr,
            dt_bias: gdp.dt_bias.addr,
            o_norm_w: gdp.o_norm.addr,
            state: gdp.rec_state.addr,
            out: ws.d_mixer_mid.addr,
            m: p.m,
            n_heads: p.gdp_heads,
            norm_eps: p.norm_eps,
            decay_lb: -1e30,
            state_snaps: p.state_snaps,
        },
        None,
        &[],
    )?;
    gdp.wo
        .linear_f16(catalog, list, ws.d_mixer_mid.addr, ws.d_mixer_out.addr, p.m)?;
    Ok(())
}

#[derive(Clone, Copy)]
pub(super) struct DsaMixerParams {
    pub(super) m: i32,
    pub(super) pos_start: i32,
    pub(super) dim: i32,
    pub(super) n_heads: i32,
    pub(super) head_dim: i32,
    pub(super) idx_heads: i32,
    pub(super) idx_dim: i32,
    pub(super) idx_eps: f32,
    pub(super) dsa_topk: i32,
}

impl DsaMixerParams {
    pub(super) const fn from_config(cfg: &ModelConfig, m: i32, pos_start: i32) -> Self {
        let nc = cfg.nemochonk;
        Self {
            m,
            pos_start,
            dim: cfg.hidden_size as i32,
            n_heads: cfg.num_attention_heads as i32,
            head_dim: cfg.head_dim as i32,
            idx_heads: nc.dsa_idx_heads as i32,
            idx_dim: nc.dsa_idx_head_dim as i32,
            idx_eps: nc.dsa_idx_norm_eps,
            dsa_topk: nc.dsa_topk as i32,
        }
    }
}

fn run_dsa_kv_and_indexer_k(
    catalog: &KernelCatalog,
    list: &mut ImmediateList,
    dsa: &DsaWeights,
    ws: &NemoChonkWorkspace,
    p: &DsaMixerParams,
) -> Result<(), EngineError> {
    let nc = NemoChonkKernels::new(catalog);
    let q_dim = p.n_heads * p.head_dim;
    let qkv_stride = q_dim + 2 * p.head_dim;

    // 1. QKV projection + scatter K/V into planar FP16 KV caches.
    dsa.wqkv
        .linear_f16(catalog, list, ws.d_attn_in.addr, ws.d_qkv.addr, p.m)?;
    nc.dsa_kv_scatter(
        list,
        &DsaKvScatterArgs {
            qkv_in: ws.d_qkv.addr,
            k_cache: dsa.k_cache.addr,
            v_cache: dsa.v_cache.addr,
            m: p.m,
            q_dim,
            head_dim: p.head_dim,
            qkv_stride,
            start_pos: p.pos_start,
        },
        None,
        &[],
    )?;

    // 2. Always populate indexer key cache `ik_cache[pos_start..total_len, idx_dim]` so
    //    future tokens crossing `dsa_topk` have full historical indexer keys.
    dsa.idx_wk
        .linear_f16(catalog, list, ws.d_attn_in.addr, ws.d_idx_k_raw.addr, p.m)?;
    let ik_dst = dsa
        .ik_cache
        .offset_bytes((p.pos_start as usize) * (p.idx_dim as usize) * 2)
        .addr;
    nc.layernorm_f16(
        list,
        &LayerNormF16Args {
            x: ws.d_idx_k_raw.addr,
            w: dsa.idx_k_norm_w.addr,
            b: dsa.idx_k_norm_b.addr,
            out: ik_dst,
            m: p.m,
            dim: p.idx_dim,
            eps: p.idx_eps,
        },
        None,
        &[],
    )?;
    Ok(())
}

fn run_dsa_indexer_topk(
    catalog: &KernelCatalog,
    list: &mut ImmediateList,
    dsa: &DsaWeights,
    ws: &NemoChonkWorkspace,
    p: &DsaMixerParams,
) -> Result<Option<u64>, EngineError> {
    let total_len = p.pos_start + p.m;
    if total_len <= p.dsa_topk {
        return Ok(None);
    }
    let nc = NemoChonkKernels::new(catalog);
    nc.layernorm_f16(
        list,
        &LayerNormF16Args {
            x: ws.d_attn_in.addr,
            w: dsa.idx_q_norm_w.addr,
            b: dsa.idx_q_norm_b.addr,
            out: ws.d_idx_q_norm.addr,
            m: p.m,
            dim: p.dim,
            eps: p.idx_eps,
        },
        None,
        &[],
    )?;
    dsa.idx_wq_b
        .linear_f16(catalog, list, ws.d_idx_q_norm.addr, ws.d_idx_q.addr, p.m)?;
    dsa.idx_weights_proj
        .linear_f16(catalog, list, ws.d_attn_in.addr, ws.d_idx_w.addr, p.m)?;
    let inv_sqrt_hd = ((p.idx_heads * p.idx_dim) as f32).sqrt().recip();
    nc.dsa_indexer_scores(
        list,
        &DsaIndexerScoresArgs {
            iq: ws.d_idx_q.addr,
            ik_cache: dsa.ik_cache.addr,
            iw: ws.d_idx_w.addr,
            scores_out: ws.d_idx_scores.addr,
            q_len: p.m,
            kv_len: total_len,
            start_pos: p.pos_start,
            score_stride: total_len,
            iw_stride: ((p.idx_heads as usize).next_multiple_of(16)) as i32,
            inv_sqrt_hd,
        },
        None,
        &[],
    )?;
    nc.dsa_radix_topk(
        list,
        ws.d_idx_scores.addr,
        ws.d_idx_topk.addr,
        p.m,
        p.pos_start,
        total_len,
        p.dsa_topk,
        None,
        &[],
    )?;
    Ok(Some(ws.d_idx_topk.addr))
}

fn run_dsa_attention_and_out(
    catalog: &KernelCatalog,
    list: &mut ImmediateList,
    dsa: &DsaWeights,
    ws: &NemoChonkWorkspace,
    p: &DsaMixerParams,
    topk_ptr: Option<u64>,
) -> Result<(), EngineError> {
    let nc = NemoChonkKernels::new(catalog);
    let qkv_stride = p.n_heads * p.head_dim + 2 * p.head_dim;
    let eff_len = (p.pos_start + p.m).min(p.dsa_topk);
    let num_splits = if p.m == 1 && eff_len >= 128 {
        ((eff_len + 63) / 64).clamp(2, NEMOCHONK_DSA_MAX_SPLITS as i32)
    } else {
        1
    };
    let (out, partial_o, partial_ml) = if num_splits == 1 {
        (Some(ws.d_mixer_mid.addr), None, None)
    } else {
        (
            None,
            Some(ws.d_dsa_part_o.addr),
            Some(ws.d_dsa_part_ml.addr),
        )
    };
    nc.dsa_mqa256_fwd(
        list,
        &DsaMqa256FwdArgs {
            q_in: ws.d_qkv.addr,
            k_cache: dsa.k_cache.addr,
            v_cache: dsa.v_cache.addr,
            topk_ids: topk_ptr,
            out,
            partial_o,
            partial_ml,
            q_len: p.m,
            start_pos: p.pos_start,
            topk: p.dsa_topk,
            q_stride: qkv_stride,
            n_heads: p.n_heads,
            num_splits,
            scale: (p.head_dim as f32).sqrt().recip(),
        },
        None,
        &[],
    )?;
    if num_splits > 1 {
        nc.dsa_mqa256_split_reduce(
            list,
            ws.d_dsa_part_o.addr,
            ws.d_dsa_part_ml.addr,
            ws.d_mixer_mid.addr,
            p.m,
            p.n_heads,
            num_splits,
            None,
            &[],
        )?;
    }
    dsa.wo
        .linear_f16(catalog, list, ws.d_mixer_mid.addr, ws.d_mixer_out.addr, p.m)?;
    Ok(())
}

pub(super) fn run_dsa_mixer(
    catalog: &KernelCatalog,
    list: &mut ImmediateList,
    dsa: &DsaWeights,
    ws: &NemoChonkWorkspace,
    p: &DsaMixerParams,
) -> Result<(), EngineError> {
    run_dsa_kv_and_indexer_k(catalog, list, dsa, ws, p)?;
    let topk_ptr = run_dsa_indexer_topk(catalog, list, dsa, ws, p)?;
    run_dsa_attention_and_out(catalog, list, dsa, ws, p, topk_ptr)
}

#[derive(Clone, Copy)]
struct Mxfp4LayerStrides {
    w1_qw_u32: usize,
    w1_sc_u8: usize,
    w2_qw_u32: usize,
    w2_sc_u8: usize,
}

impl Mxfp4LayerStrides {
    const fn from_dims(latent: usize, inter: usize) -> Self {
        Self {
            w1_qw_u32: Mxfp4G32Spec::qweight_u32_count(inter, latent),
            w1_sc_u8: Mxfp4G32Spec::scale_u8_count(inter, latent),
            w2_qw_u32: Mxfp4G32Spec::qweight_u32_count(latent, inter),
            w2_sc_u8: Mxfp4G32Spec::scale_u8_count(latent, inter),
        }
    }

    fn expert_view<'a>(&self, cold: &'a ColdMxfp4Layer, eid: usize) -> Mxfp4Relu2ExpertView<'a> {
        Mxfp4Relu2ExpertView {
            w1_qw: &cold.w1_qw[eid * self.w1_qw_u32..(eid + 1) * self.w1_qw_u32],
            w1_sc: &cold.w1_sc[eid * self.w1_sc_u8..(eid + 1) * self.w1_sc_u8],
            w2_qw: &cold.w2_qw[eid * self.w2_qw_u32..(eid + 1) * self.w2_qw_u32],
            w2_sc: &cold.w2_sc[eid * self.w2_sc_u8..(eid + 1) * self.w2_sc_u8],
        }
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
            (max_ctx, chunk_m),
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
        let s = Mxfp4LayerStrides::from_dims(latent, inter);
        let eid = swap.promote_expert as usize;
        let slot = swap.vram_slot as usize;

        let cold = &self.cold_layers[moe_idx];
        let b0: &[u8] = cast_slice(&cold.w1_qw[eid * s.w1_qw_u32..(eid + 1) * s.w1_qw_u32]);
        let b1: &[u8] = &cold.w1_sc[eid * s.w1_sc_u8..(eid + 1) * s.w1_sc_u8];
        let b2: &[u8] = cast_slice(&cold.w2_qw[eid * s.w2_qw_u32..(eid + 1) * s.w2_qw_u32]);
        let b3: &[u8] = &cold.w2_sc[eid * s.w2_sc_u8..(eid + 1) * s.w2_sc_u8];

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

    /// Launches Shortcut MoE router + latent down_proj + async D2H signaling `ev_route` from `ws.d_shortcut_in`.
    pub(super) fn dispatch_shortcut_moe_route(
        &mut self,
        moe: &MoeWeights,
        m: usize,
    ) -> Result<(), EngineError> {
        let nc = self.cfg.nemochonk;
        let dim = self.cfg.hidden_size as i32;
        let latent = nc.moe_latent_dim as usize;
        let top_k = self.cfg.num_experts_per_tok as usize;
        let m_i32 = m as i32;
        let nc_k = NemoChonkKernels::new(&self.catalog);
        let list = self.runtime.compute()?;
        nc_k.router_topk(
            list,
            &NemoChonkRouterArgs {
                x: self.ws.d_shortcut_in.addr,
                router_w: moe.router_w.addr,
                router_bias: moe.router_bias.opt_addr(),
                out_ids: self.ws.d_router_ids.addr,
                out_wts: self.ws.d_router_wts.addr,
                num_experts: self.cfg.num_experts as i32,
                hidden: dim,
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
        Ok(())
    }

    /// Runs shared expert FFN (`w1 -> clamped_relu2 -> w2`) from `ws.d_ffn_in` -> `ws.d_shared_out`.
    pub(super) fn dispatch_shared_expert_ffn(
        &mut self,
        moe: &MoeWeights,
        m: usize,
    ) -> Result<(), EngineError> {
        let moe_inter = self.cfg.moe_intermediate_size as usize;
        let clamp_scale = self.cfg.nemochonk.relu2_clamp_scale;
        let m_i32 = m as i32;
        let nc_k = NemoChonkKernels::new(&self.catalog);
        let list = self.runtime.compute()?;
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
        Ok(())
    }

    fn eval_cold_m1(
        &mut self,
        moe_layer_idx: usize,
        cold_override: Option<&ColdMxfp4Layer>,
        cold_eids: &[usize],
        cold_wts: &[f32],
    ) -> Result<(), EngineError> {
        let latent = self.cfg.nemochonk.moe_latent_dim as usize;
        let inter = self.cfg.moe_intermediate_size as usize;
        let clamp_scale = self.cfg.nemochonk.relu2_clamp_scale;
        let strides = Mxfp4LayerStrides::from_dims(latent, inter);
        let cold = cold_override.unwrap_or_else(|| &self.cold_layers[moe_layer_idx]);
        let views: Vec<Mxfp4Relu2ExpertView<'_>> = cold_eids
            .iter()
            .map(|&eid| strides.expert_view(cold, eid))
            .collect();
        let x_f16: &[u16] = cast_slice(&self.ws.h_latent_in.as_bytes()[..latent * 2]);
        let y_f16: &mut [u16] = cast_slice_mut(&mut self.ws.h_y_cpu.as_bytes_mut()[..latent * 2]);
        self.cpu_engine
            .eval_mxfp4_relu2_experts_f16(
                x_f16,
                &views,
                cold_wts,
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
        Ok(())
    }

    fn eval_hot_m1(
        &mut self,
        moe: &MoeWeights,
        split: &M1RouteSplit,
        signal_hot_for_eplb: bool,
    ) -> Result<(), EngineError> {
        let hot_cnt = split.hot_count();
        let has_cold = split.cold_count() > 0;
        let latent = self.cfg.nemochonk.moe_latent_dim as usize;
        let inter = self.cfg.moe_intermediate_size as usize;
        let clamp_scale = self.cfg.nemochonk.relu2_clamp_scale;

        if signal_hot_for_eplb {
            self.ws.ev_hot_moe.reset()?;
        }
        self.ws.h_hot_ids.as_bytes_mut()[..hot_cnt * 4]
            .copy_from_slice(cast_slice(split.hot_slots()));
        self.ws.h_hot_wts.as_bytes_mut()[..hot_cnt * 4]
            .copy_from_slice(cast_slice(split.hot_wts()));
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
                residual_add: has_cold.then_some(self.ws.d_y_cpu.addr),
            },
            signal_hot_for_eplb.then_some(&self.ws.ev_hot_moe),
            &[],
        )?;
        Ok(())
    }

    fn finish_routed_moe_m1(
        &mut self,
        moe: &MoeWeights,
        cold_override: Option<&ColdMxfp4Layer>,
        has_hot_pool: bool,
        signal_hot_for_eplb: bool,
    ) -> Result<u64, EngineError> {
        let top_k = self.cfg.num_experts_per_tok as usize;
        let ids_all: &[i32] = cast_slice(&self.ws.h_router_ids.as_bytes()[..top_k * 4]);
        let wts_all: &[f32] = cast_slice(&self.ws.h_router_wts.as_bytes()[..top_k * 4]);
        let split = partition_m1_routes(
            &self.residency,
            moe.moe_layer_idx,
            self.cfg.num_experts as usize,
            has_hot_pool,
            ids_all,
            wts_all,
            false,
        )?;
        if split.cold_count() > 0 {
            self.eval_cold_m1(
                moe.moe_layer_idx,
                cold_override,
                split.cold_eids(),
                split.cold_wts(),
            )?;
        }
        let latent_src_addr = if split.hot_count() > 0 {
            self.eval_hot_m1(moe, &split, signal_hot_for_eplb)?;
            self.ws.d_latent_out.addr
        } else {
            self.ws.d_y_cpu.addr
        };
        if has_hot_pool {
            self.maybe_schedule_eplb_swap(
                moe.moe_layer_idx,
                signal_hot_for_eplb && split.hot_count() > 0,
            )?;
        }
        Ok(latent_src_addr)
    }

    fn eval_cold_grouped(
        &mut self,
        moe_layer_idx: usize,
        cold_override: Option<&ColdMxfp4Layer>,
        m: usize,
        cold_by_eid: &BTreeMap<usize, (Vec<usize>, Vec<f32>)>,
    ) -> Result<(), EngineError> {
        let latent = self.cfg.nemochonk.moe_latent_dim as usize;
        let inter = self.cfg.moe_intermediate_size as usize;
        let clamp_scale = self.cfg.nemochonk.relu2_clamp_scale;
        let strides = Mxfp4LayerStrides::from_dims(latent, inter);
        let cold = cold_override.unwrap_or_else(|| &self.cold_layers[moe_layer_idx]);
        let groups: Vec<Mxfp4Relu2Group<'_>> = cold_by_eid
            .iter()
            .map(|(&eid, (toks, wts))| Mxfp4Relu2Group {
                expert: strides.expert_view(cold, eid),
                token_indices: toks,
                route_weights: wts,
            })
            .collect();
        let x_f16: &[u16] = cast_slice(&self.ws.h_latent_in.as_bytes()[..m * latent * 2]);
        let y_f16: &mut [u16] =
            cast_slice_mut(&mut self.ws.h_y_cpu.as_bytes_mut()[..m * latent * 2]);
        self.cpu_engine
            .eval_mxfp4_relu2_grouped_f16(x_f16, m, &groups, latent, inter, clamp_scale, y_f16)
            .map_err(|e| EngineError::Runtime(format!("CPU grouped MXFP4 MoE failed: {e}")))?;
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
        Ok(())
    }

    fn upload_grouped_csr_meta(&mut self, csr: &GroupedHotCsr) -> Result<(), EngineError> {
        let meta_buf = self.ws.h_grp_meta.as_bytes_mut();
        let mut off = 0usize;
        let mut push_slice = |bytes: &[u8]| -> (usize, usize) {
            let start = off;
            meta_buf[start..start + bytes.len()].copy_from_slice(bytes);
            off += bytes.len();
            (start, bytes.len())
        };
        let s_slots = push_slice(cast_slice(&csr.slots));
        let s_cnts = push_slice(cast_slice(&csr.cnts));
        let s_tids = push_slice(cast_slice(&csr.tids));
        let s_pids = push_slice(cast_slice(&csr.pids));
        let s_wts = push_slice(cast_slice(&csr.wts));
        let s_tcnt = push_slice(cast_slice(&csr.tok_cnt));
        let s_tpids = push_slice(cast_slice(&csr.tok_pair_ids));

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
        Ok(())
    }

    fn eval_hot_grouped(
        &mut self,
        moe: &MoeWeights,
        csr: &GroupedHotCsr,
        m: usize,
        has_cold: bool,
        signal_hot_for_eplb: bool,
    ) -> Result<(), EngineError> {
        if signal_hot_for_eplb {
            self.ws.ev_hot_moe.reset()?;
        }
        self.upload_grouped_csr_meta(csr)?;

        let latent = self.cfg.nemochonk.moe_latent_dim as i32;
        let inter = self.cfg.moe_intermediate_size as i32;
        let top_k = self.cfg.num_experts_per_tok as i32;
        let clamp_scale = self.cfg.nemochonk.relu2_clamp_scale;
        let num_groups = csr.slots.len() as i32;
        let stride = m as i32;
        let list = self.runtime.compute()?;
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
                num_groups,
                group_stride: stride,
                inter,
                hidden: latent,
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
                num_groups,
                group_stride: stride,
                hidden: latent,
                inter,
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
                m: m as i32,
                top_k,
                hidden: latent,
                residual_add: has_cold.then_some(self.ws.d_y_cpu.addr),
            },
            None,
            &[],
        )?;
        Ok(())
    }

    fn finish_routed_moe_grouped(
        &mut self,
        moe: &MoeWeights,
        cold_override: Option<&ColdMxfp4Layer>,
        m: usize,
        has_hot_pool: bool,
        signal_hot_for_eplb: bool,
    ) -> Result<u64, EngineError> {
        let top_k = self.cfg.num_experts_per_tok as usize;
        let ids_all: &[i32] = cast_slice(&self.ws.h_router_ids.as_bytes()[..m * top_k * 4]);
        let wts_all: &[f32] = cast_slice(&self.ws.h_router_wts.as_bytes()[..m * top_k * 4]);
        let grouped = GroupedMoeRoutes::partition(
            &self.residency,
            moe.moe_layer_idx,
            has_hot_pool,
            m,
            top_k,
            ids_all,
            wts_all,
        );
        let has_cold = !grouped.cold_by_eid.is_empty();
        if has_cold {
            self.eval_cold_grouped(moe.moe_layer_idx, cold_override, m, &grouped.cold_by_eid)?;
        }
        let has_hot_groups = grouped.hot_csr.is_some();
        let latent_src_addr = if let Some(ref csr) = grouped.hot_csr {
            self.eval_hot_grouped(moe, csr, m, has_cold, signal_hot_for_eplb)?;
            self.ws.d_latent_out.addr
        } else {
            self.ws.d_y_cpu.addr
        };
        if has_hot_pool && m <= 4 {
            self.maybe_schedule_eplb_swap(
                moe.moe_layer_idx,
                signal_hot_for_eplb && has_hot_groups,
            )?;
        }
        Ok(latent_src_addr)
    }

    /// Completes the routed MoE stage after `ev_route` signals, evaluating cold experts on CPU
    /// (overlapped with GPU mixer/shared) and hot experts on GPU, then norm + up_proj -> `d_routed_out`.
    pub(super) fn finish_routed_moe(
        &mut self,
        moe: &MoeWeights,
        cold_override: Option<&ColdMxfp4Layer>,
        m: usize,
        want_probe: bool,
    ) -> Result<Option<MoeRouteProbe>, EngineError> {
        let latent = self.cfg.nemochonk.moe_latent_dim as i32;
        let top_k = self.cfg.num_experts_per_tok as usize;
        let eps = self.cfg.rms_norm_eps;
        let m_i32 = m as i32;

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

        let latent_src_addr = if m == 1 {
            self.finish_routed_moe_m1(moe, cold_override, has_hot_pool, signal_hot_for_eplb)?
        } else {
            self.finish_routed_moe_grouped(
                moe,
                cold_override,
                m,
                has_hot_pool,
                signal_hot_for_eplb,
            )?
        };

        // RMSNorm(latent) -> up_proj [latent -> dim] -> d_routed_out.
        let list = self.runtime.compute()?;
        rmsnorm_f16(
            &self.catalog,
            list,
            latent_src_addr,
            moe.expert_norm.addr,
            self.ws.d_latent_norm.addr,
            m_i32,
            latent,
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

    fn stage_trunk_embeddings(&mut self, tokens: &[i32]) -> Result<(), EngineError> {
        let dim = self.cfg.hidden_size as usize;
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
            tokens.len() as i32,
            dim as i32,
            3,
            None,
            &[],
        )?;
        Ok(())
    }

    fn dispatch_block_pre_mixer(
        &mut self,
        blk: &NemoChonkBlockWeights,
        m: usize,
    ) -> Result<(), EngineError> {
        let dim = self.cfg.hidden_size as i32;
        let eps = self.cfg.rms_norm_eps;
        let m_i32 = m as i32;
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
                    dim,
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
                        dim,
                        eps,
                    },
                    None,
                    &[],
                )?;
            }
        }
        if let Some(moe) = blk.moe {
            self.dispatch_shortcut_moe_route(&moe, m)?;
        }
        Ok(())
    }

    fn dispatch_block_mixer(
        &mut self,
        bid: usize,
        blk: &NemoChonkBlockWeights,
        m: usize,
        pos_start: usize,
        gdp_snap: Option<u64>,
    ) -> Result<(), EngineError> {
        let m_i32 = m as i32;
        let dim = self.cfg.hidden_size as i32;
        let list = self.runtime.compute()?;
        match blk.mixer_kind {
            NemoChonkMixerKind::Gdp => {
                let gdp = blk.gdp.as_ref().ok_or_else(|| {
                    EngineError::Runtime(format!("missing GDP weights on block {bid}"))
                })?;
                let params = GdpMixerParams {
                    m: m_i32,
                    pos_start: pos_start as i32,
                    gdp_heads: self.cfg.nemochonk.gdp_num_heads as i32,
                    norm_eps: self.cfg.rms_norm_eps,
                    state_snaps: gdp_snap,
                };
                run_gdp_mixer(&self.catalog, list, gdp, &self.ws, &params)?;
            }
            NemoChonkMixerKind::Dsa => {
                let dsa = blk.dsa.as_ref().ok_or_else(|| {
                    EngineError::Runtime(format!("missing DSA weights on block {bid}"))
                })?;
                let params = DsaMixerParams::from_config(&self.cfg, m_i32, pos_start as i32);
                run_dsa_mixer(&self.catalog, list, dsa, &self.ws, &params)?;
            }
        }
        NemoChonkKernels::new(&self.catalog).wide_res_write(
            list,
            &WideResWriteArgs {
                streams: self.ws.d_streams.addr,
                u: self.ws.d_mixer_out.addr,
                extra: None,
                ret_w: blk.attn_conn.ret_w.addr,
                write_w: blk.attn_conn.write_w.addr,
                m: m_i32,
                dim,
            },
            None,
            &[],
        )?;
        Ok(())
    }

    fn dispatch_dense_ffn(
        &mut self,
        fc: WideResConn,
        ffn_norm: u64,
        df: &DenseFfnWeights,
        m: usize,
    ) -> Result<(), EngineError> {
        let dim = self.cfg.hidden_size as i32;
        let dense_inter = self.cfg.intermediate_size as usize;
        let m_i32 = m as i32;
        let nc_k = NemoChonkKernels::new(&self.catalog);
        let list = self.runtime.compute()?;
        nc_k.wide_res_read_rmsnorm(
            list,
            &WideResReadRmsNormArgs {
                streams: self.ws.d_streams.addr,
                read_w: fc.read_w.addr,
                norm_w: ffn_norm,
                out: self.ws.d_ffn_in.addr,
                m: m_i32,
                dim,
                eps: self.cfg.rms_norm_eps,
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
            self.cfg.nemochonk.relu2_clamp_scale,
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
                dim,
            },
            None,
            &[],
        )?;
        Ok(())
    }

    fn dispatch_block_ffn_gpu(
        &mut self,
        bid: usize,
        blk: &NemoChonkBlockWeights,
        m: usize,
    ) -> Result<(), EngineError> {
        match blk.ffn_kind {
            NemoChonkFfnKind::None => Ok(()),
            NemoChonkFfnKind::Dense => {
                let fc = blk.ffn_conn.ok_or_else(|| {
                    EngineError::Runtime(format!("missing ffn_conn on block {bid}"))
                })?;
                let df = blk.dense_ffn.as_ref().ok_or_else(|| {
                    EngineError::Runtime(format!("missing dense_ffn on block {bid}"))
                })?;
                self.dispatch_dense_ffn(fc, blk.ffn_norm.addr, df, m)
            }
            NemoChonkFfnKind::Moe => {
                let fc = blk.ffn_conn.ok_or_else(|| {
                    EngineError::Runtime(format!("missing ffn_conn on block {bid}"))
                })?;
                let moe = blk
                    .moe
                    .as_ref()
                    .ok_or_else(|| EngineError::Runtime(format!("missing moe on block {bid}")))?;
                {
                    let list = self.runtime.compute()?;
                    NemoChonkKernels::new(&self.catalog).wide_res_read_rmsnorm(
                        list,
                        &WideResReadRmsNormArgs {
                            streams: self.ws.d_streams.addr,
                            read_w: fc.read_w.addr,
                            norm_w: blk.ffn_norm.addr,
                            out: self.ws.d_ffn_in.addr,
                            m: m as i32,
                            dim: self.cfg.hidden_size as i32,
                            eps: self.cfg.rms_norm_eps,
                        },
                        None,
                        &[],
                    )?;
                }
                self.dispatch_shared_expert_ffn(moe, m)
            }
        }
    }

    fn capture_block_probe(
        &mut self,
        bid: usize,
        m: usize,
        moe_top_ids: Vec<i32>,
        moe_top_wts: Vec<f32>,
    ) -> Result<NemoChonkBlockProbe, EngineError> {
        let dim = self.cfg.hidden_size as usize;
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
        Ok(NemoChonkBlockProbe {
            block_idx: bid,
            moe_top_ids,
            moe_top_wts,
            streams_l2,
        })
    }

    fn run_trunk_block(
        &mut self,
        bid: usize,
        m: usize,
        pos_start: usize,
        gdp_snap: Option<u64>,
        want_probe: bool,
    ) -> Result<Option<NemoChonkBlockProbe>, EngineError> {
        let blk = self.blocks[bid];
        self.dispatch_block_pre_mixer(&blk, m)?;
        self.dispatch_block_mixer(bid, &blk, m, pos_start, gdp_snap)?;
        self.dispatch_block_ffn_gpu(bid, &blk, m)?;

        let mut p_moe_ids = Vec::new();
        let mut p_moe_wts = Vec::new();
        if let Some(moe) = blk.moe {
            let fc = blk
                .ffn_conn
                .ok_or_else(|| EngineError::Runtime(format!("missing ffn_conn on block {bid}")))?;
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
                    m: m as i32,
                    dim: self.cfg.hidden_size as i32,
                },
                None,
                &[],
            )?;
        }

        if want_probe {
            Ok(Some(
                self.capture_block_probe(bid, m, p_moe_ids, p_moe_wts)?,
            ))
        } else {
            Ok(None)
        }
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

        self.stage_trunk_embeddings(tokens)?;

        let mut probes = Vec::new();
        let num_blocks = self.blocks.len();
        let mut gdp_idx = 0usize;
        for bid in 0..num_blocks {
            let gdp_snap = if matches!(self.blocks[bid].mixer_kind, NemoChonkMixerKind::Gdp) {
                let snap = record_gdp_snaps.then(|| self.ws.d_gdp_rec_snaps[gdp_idx].addr);
                gdp_idx += 1;
                snap
            } else {
                None
            };
            if let Some(probe) =
                self.run_trunk_block(bid, m, pos_start, gdp_snap, probe_blocks.contains(&bid))?
            {
                probes.push(probe);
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
                    m: m as i32,
                    dim: self.cfg.hidden_size as i32,
                    eps: self.cfg.rms_norm_eps,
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
}

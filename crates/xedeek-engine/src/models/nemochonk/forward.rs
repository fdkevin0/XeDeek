//! Hybrid GPU-hot + CPU-cold forward pass (decode `M=1`, chunked prefill `M<=128`,
//! Shortcut MoE overlap with GPU mixer, and embedded Depth-3 MoE MTP) for [`NemoChonkTarget`].

use std::time::Instant;

use bytemuck::cast_slice;
use xedeek_core::ModelConfig;
use xedeek_l0::{
    DeviceArena, DsaIndexerScoresArgs, DsaKvScatterArgs, DsaMqa256FwdParams, GdnConv1dArgs,
    GdnKernels, ImmediateList, KernelCatalog, LayerNormF16Args, NemoChonkGdpStepParams,
    NemoChonkKernels, NemoChonkRouterParams, WideResReadRmsNormArgs, WideResWriteArgs,
};

use crate::causal_target::PrefixRestore;
use crate::models::causal::{rmsnorm_f16_typed, run_prefill_chunks, update_l1_cached_tokens};
use crate::models::loader::stage_embed_to_dev;
use crate::models::nvme_cache::l1_lcp_prefix_len;
use crate::moe::{MoeGpuCtx, OwnedLayerExperts, RouteProbe, SplitRoutedStep};
use crate::EngineError;

use super::state::{
    DenseFfnWeights, DsaWeights, GdpWeights, MoeWeights, NemoChonkBlockProbe,
    NemoChonkBlockWeights, NemoChonkFfnWeights, NemoChonkMixerWeights, NemoChonkProbeOutput,
    NemoChonkTarget, NemoChonkWorkspace, WideResConn, NEMOCHONK_DSA_MAX_SPLITS,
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
    weight_arena: &DeviceArena,
    ws_arena: &mut DeviceArena,
    gdp: &GdpWeights,
    ws: &NemoChonkWorkspace,
    p: &GdpMixerParams,
) -> Result<(), EngineError> {
    let gdn = GdnKernels::new(catalog);
    let nc = NemoChonkKernels::new(catalog);
    gdp.wqkv.linear_f16(
        catalog,
        list,
        weight_arena,
        ws_arena,
        (ws.d_attn_in, ws.d_qkv),
        p.m,
    )?;
    gdp.w_dbg.linear_f16(
        catalog,
        list,
        weight_arena,
        ws_arena,
        (ws.d_attn_in, ws.d_dbg),
        p.m,
    )?;
    gdn.gdn_conv1d_silu(
        list,
        &GdnConv1dArgs {
            qkv_in: ws.d_qkv.addr(),
            conv_w: gdp.qkv_conv_w.addr(),
            conv_bias: None,
            conv_state: gdp.conv_state.addr(),
            qkv_out: ws.d_qkv_conv.addr(),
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
        &NemoChonkGdpStepParams {
            qkv_in: ws.d_qkv_conv.addr(),
            dbg_in: ws.d_dbg.addr(),
            a_log: gdp.a_log.addr(),
            dt_bias: gdp.dt_bias.addr(),
            o_norm_w: gdp.o_norm.addr(),
            state: gdp.rec_state.addr(),
            out: ws.d_mixer_mid.addr(),
            state_snaps: p.state_snaps.unwrap_or(0),
            m: p.m,
            n_heads: p.gdp_heads,
            norm_eps: p.norm_eps,
            decay_lb: -1e30,
            ..Default::default()
        },
        None,
        &[],
    )?;
    gdp.wo.linear_f16(
        catalog,
        list,
        weight_arena,
        ws_arena,
        (ws.d_mixer_mid, ws.d_mixer_out),
        p.m,
    )?;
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
    weight_arena: &DeviceArena,
    ws_arena: &mut DeviceArena,
    dsa: &DsaWeights,
    ws: &NemoChonkWorkspace,
    p: &DsaMixerParams,
) -> Result<(), EngineError> {
    let nc = NemoChonkKernels::new(catalog);
    let q_dim = p.n_heads * p.head_dim;
    let qkv_stride = q_dim + 2 * p.head_dim;

    // 1. QKV projection + scatter K/V into planar FP16 KV caches.
    dsa.wqkv.linear_f16(
        catalog,
        list,
        weight_arena,
        ws_arena,
        (ws.d_attn_in, ws.d_qkv),
        p.m,
    )?;
    nc.dsa_kv_scatter(
        list,
        &DsaKvScatterArgs {
            qkv_in: ws.d_qkv.addr(),
            k_cache: dsa.k_cache.addr(),
            v_cache: dsa.v_cache.addr(),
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
    dsa.idx_wk.linear_f16(
        catalog,
        list,
        weight_arena,
        ws_arena,
        (ws.d_attn_in, ws.d_idx_k_raw),
        p.m,
    )?;
    let ik_dst = dsa
        .ik_cache
        .offset_bytes((p.pos_start as usize) * (p.idx_dim as usize) * 2)
        .addr();
    nc.layernorm_f16(
        list,
        &LayerNormF16Args {
            x: ws.d_idx_k_raw.addr(),
            w: dsa.idx_k_norm_w.addr(),
            b: dsa.idx_k_norm_b.addr(),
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
    weight_arena: &DeviceArena,
    ws_arena: &mut DeviceArena,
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
            x: ws.d_attn_in.addr(),
            w: dsa.idx_q_norm_w.addr(),
            b: dsa.idx_q_norm_b.addr(),
            out: ws.d_idx_q_norm.addr(),
            m: p.m,
            dim: p.dim,
            eps: p.idx_eps,
        },
        None,
        &[],
    )?;
    dsa.idx_wq_b.linear_f16(
        catalog,
        list,
        weight_arena,
        ws_arena,
        (ws.d_idx_q_norm, ws.d_idx_q),
        p.m,
    )?;
    dsa.idx_weights_proj.linear_f16(
        catalog,
        list,
        weight_arena,
        ws_arena,
        (ws.d_attn_in, ws.d_idx_w),
        p.m,
    )?;
    let inv_sqrt_hd = ((p.idx_heads * p.idx_dim) as f32).sqrt().recip();
    nc.dsa_indexer_scores(
        list,
        &DsaIndexerScoresArgs {
            iq: ws.d_idx_q.addr(),
            ik_cache: dsa.ik_cache.addr(),
            iw: ws.d_idx_w.addr(),
            scores_out: ws.d_idx_scores.addr(),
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
        ws.d_idx_scores.addr(),
        ws.d_idx_topk.addr(),
        p.m,
        p.pos_start,
        total_len,
        p.dsa_topk,
        None,
        &[],
    )?;
    Ok(Some(ws.d_idx_topk.addr()))
}

#[expect(
    clippy::too_many_arguments,
    reason = "DSA attention + Wo projection helper taking weight/workspace arenas"
)]
fn run_dsa_attention_and_out(
    catalog: &KernelCatalog,
    list: &mut ImmediateList,
    weight_arena: &DeviceArena,
    ws_arena: &mut DeviceArena,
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
        (Some(ws.d_mixer_mid.addr()), None, None)
    } else {
        (
            None,
            Some(ws.d_dsa_part_o.addr()),
            Some(ws.d_dsa_part_ml.addr()),
        )
    };
    nc.dsa_mqa256_fwd(
        list,
        &DsaMqa256FwdParams {
            q_in: ws.d_qkv.addr(),
            k_cache: dsa.k_cache.addr(),
            v_cache: dsa.v_cache.addr(),
            topk_ids: topk_ptr.unwrap_or(0),
            out: out.unwrap_or(0),
            partial_o: partial_o.unwrap_or(0),
            partial_ml: partial_ml.unwrap_or(0),
            q_len: p.m,
            start_pos: p.pos_start,
            topk: p.dsa_topk,
            q_stride: qkv_stride,
            n_heads: p.n_heads,
            num_splits,
            scale: (p.head_dim as f32).sqrt().recip(),
            ..Default::default()
        },
        None,
        &[],
    )?;
    if num_splits > 1 {
        nc.dsa_mqa256_split_reduce(
            list,
            ws.d_dsa_part_o.addr(),
            ws.d_dsa_part_ml.addr(),
            ws.d_mixer_mid.addr(),
            p.m,
            p.n_heads,
            num_splits,
            None,
            &[],
        )?;
    }
    dsa.wo.linear_f16(
        catalog,
        list,
        weight_arena,
        ws_arena,
        (ws.d_mixer_mid, ws.d_mixer_out),
        p.m,
    )?;
    Ok(())
}

pub(super) fn run_dsa_mixer(
    catalog: &KernelCatalog,
    list: &mut ImmediateList,
    weight_arena: &DeviceArena,
    ws_arena: &mut DeviceArena,
    dsa: &DsaWeights,
    ws: &NemoChonkWorkspace,
    p: &DsaMixerParams,
) -> Result<(), EngineError> {
    run_dsa_kv_and_indexer_k(catalog, list, weight_arena, ws_arena, dsa, ws, p)?;
    let topk_ptr = run_dsa_indexer_topk(catalog, list, weight_arena, ws_arena, dsa, ws, p)?;
    run_dsa_attention_and_out(catalog, list, weight_arena, ws_arena, dsa, ws, p, topk_ptr)
}

impl NemoChonkTarget {
    /// Resets all GDP conv/recurrent states and DSA/MTP KV caches to zero.
    pub(crate) fn reset_recurrent_and_kv_state(&mut self) -> Result<(), EngineError> {
        self.moe_exec.drain_pending_promo()?;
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
            let Some(gdp) = blk.gdp() else { continue };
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
            let Some(gdp) = blk.gdp() else { continue };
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
        let num_gdp = self.blocks.iter().filter(|b| b.is_gdp()).count();
        let total_b = num_gdp * (conv_b + rec_b);
        if self.gdp_checkpoint_bytes.len() != total_b {
            self.gdp_checkpoint_bytes.resize(total_b, 0);
        }

        let list = self.runtime.compute()?;
        let mut off = 0usize;
        for blk in &self.blocks {
            let Some(gdp) = blk.gdp() else { continue };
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
            let Some(gdp) = blk.gdp() else { continue };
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

    /// Launches Shortcut MoE router + latent down_proj + async D2H signaling `ev_route` from `ws.d_shortcut_in`.
    pub(super) fn dispatch_shortcut_moe_route(
        &mut self,
        moe: &MoeWeights,
        m: usize,
    ) -> Result<(), EngineError> {
        let nc = self.cfg.nemochonk;
        let dim = self.cfg.hidden_size as i32;
        let top_k = self.cfg.num_experts_per_tok as i32;
        let m_i32 = m as i32;
        let nc_k = NemoChonkKernels::new(&self.catalog);
        let list = self.runtime.compute()?;
        nc_k.router_topk(
            list,
            &NemoChonkRouterParams {
                x: self.ws.d_shortcut_in.addr(),
                router_w: moe.router_w.addr(),
                router_bias: moe.router_bias.opt_addr().unwrap_or(0),
                out_ids: self.ws.moe.d_router_ids.addr(),
                out_wts: self.ws.moe.d_router_wts.addr(),
                num_experts: self.cfg.num_experts as i32,
                hidden: dim,
                top_k,
                routed_scale: self.cfg.route_scale,
                bias_in_score_space: u32::from(!nc.router_bias_on_logits),
                m: m_i32,
                ..Default::default()
            },
            None,
            &[],
        )?;
        moe.down_proj.linear_f16(
            &self.catalog,
            list,
            &self.weight_arena,
            &mut self.ws_arena,
            (self.ws.d_shortcut_in, self.ws.moe.d_x),
            m_i32,
        )?;
        self.moe_exec
            .begin_split_route_d2h(&self.ws_arena, list, &self.ws.moe, m)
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
            &self.weight_arena,
            &mut self.ws_arena,
            (self.ws.d_ffn_in, self.ws.d_shared_mid),
            m_i32,
        )?;
        nc_k.clamped_relu2_inplace(
            list,
            self.ws.d_shared_mid.addr(),
            (m * moe_inter) as i32,
            clamp_scale,
            None,
            &[],
        )?;
        moe.shared_w2.linear_f16(
            &self.catalog,
            list,
            &self.weight_arena,
            &mut self.ws_arena,
            (self.ws.d_shared_mid, self.ws.d_shared_out),
            m_i32,
        )?;
        Ok(())
    }

    /// Completes the routed MoE stage after `ev_route` signals, evaluating cold experts on CPU
    /// (overlapped with GPU mixer/shared) and hot experts on GPU, then norm + up_proj -> `d_routed_out`.
    pub(super) fn finish_routed_moe(
        &mut self,
        moe: &MoeWeights,
        cold_override: Option<&OwnedLayerExperts>,
        m: usize,
        want_probe: bool,
    ) -> Result<Option<RouteProbe>, EngineError> {
        let latent = self.cfg.nemochonk.moe_latent_dim as i32;
        let eps = self.cfg.rms_norm_eps;
        let m_i32 = m as i32;

        let mut gpu = MoeGpuCtx {
            weight_arena: &mut self.weight_arena,
            ws_arena: &mut self.ws_arena,
            runtime: &mut self.runtime,
            catalog: &self.catalog,
        };
        let (latent_src, probe_out) = self.moe_exec.finish_split_routed(
            &SplitRoutedStep {
                moe_layer_idx: moe.moe_layer_idx,
                hot: &moe.hot,
                cold_override,
                sc: &self.ws.moe,
                m,
                want_probe,
            },
            &mut gpu,
        )?;

        // RMSNorm(latent) -> up_proj [latent -> dim] -> d_routed_out.
        let list = self.runtime.compute()?;
        rmsnorm_f16_typed(
            &self.catalog,
            list,
            &mut self.ws_arena,
            &self.weight_arena,
            latent_src,
            moe.expert_norm,
            self.ws.d_latent_norm,
            m_i32,
            latent,
            eps,
        )?;
        moe.up_proj.linear_f16(
            &self.catalog,
            list,
            &self.weight_arena,
            &mut self.ws_arena,
            (self.ws.d_latent_norm, self.ws.d_routed_out),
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
            self.ws.d_embed.addr(),
            self.ws.d_streams.addr(),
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
                    streams: self.ws.d_streams.addr(),
                    read_w: blk.attn_conn.read_w.addr(),
                    norm_w: blk.attn_norm.addr(),
                    out: self.ws.d_attn_in.addr(),
                    m: m_i32,
                    dim,
                    eps,
                },
                None,
                &[],
            )?;
            if let Some(moe) = blk.moe() {
                // Launch Shortcut MoE router + latent down_proj BEFORE mixer so cold CPU
                // MXFP4_G32 evaluation overlaps 100% with the GPU GDP/DSA mixer + shared expert!
                nc_k.wide_res_read_rmsnorm(
                    list,
                    &WideResReadRmsNormArgs {
                        streams: self.ws.d_streams.addr(),
                        read_w: moe.shortcut_read_w.addr(),
                        norm_w: moe.shortcut_norm.addr(),
                        out: self.ws.d_shortcut_in.addr(),
                        m: m_i32,
                        dim,
                        eps,
                    },
                    None,
                    &[],
                )?;
            }
        }
        if let Some(moe) = blk.moe() {
            self.dispatch_shortcut_moe_route(moe, m)?;
        }
        Ok(())
    }

    fn dispatch_block_mixer(
        &mut self,
        blk: &NemoChonkBlockWeights,
        m: usize,
        pos_start: usize,
        gdp_snap: Option<u64>,
    ) -> Result<(), EngineError> {
        let m_i32 = m as i32;
        let dim = self.cfg.hidden_size as i32;
        let list = self.runtime.compute()?;
        match &blk.mixer {
            NemoChonkMixerWeights::Gdp(gdp) => {
                let params = GdpMixerParams {
                    m: m_i32,
                    pos_start: pos_start as i32,
                    gdp_heads: self.cfg.nemochonk.gdp_num_heads as i32,
                    norm_eps: self.cfg.rms_norm_eps,
                    state_snaps: gdp_snap,
                };
                run_gdp_mixer(
                    &self.catalog,
                    list,
                    &self.weight_arena,
                    &mut self.ws_arena,
                    gdp,
                    &self.ws,
                    &params,
                )?;
            }
            NemoChonkMixerWeights::Dsa(dsa) => {
                let params = DsaMixerParams::from_config(&self.cfg, m_i32, pos_start as i32);
                run_dsa_mixer(
                    &self.catalog,
                    list,
                    &self.weight_arena,
                    &mut self.ws_arena,
                    dsa,
                    &self.ws,
                    &params,
                )?;
            }
        }
        NemoChonkKernels::new(&self.catalog).wide_res_write(
            list,
            &WideResWriteArgs {
                streams: self.ws.d_streams.addr(),
                u: self.ws.d_mixer_out.addr(),
                extra: None,
                ret_w: blk.attn_conn.ret_w.addr(),
                write_w: blk.attn_conn.write_w.addr(),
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
                streams: self.ws.d_streams.addr(),
                read_w: fc.read_w.addr(),
                norm_w: ffn_norm,
                out: self.ws.d_ffn_in.addr(),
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
            &self.weight_arena,
            &mut self.ws_arena,
            (self.ws.d_ffn_in, self.ws.d_dense_mid),
            m_i32,
        )?;
        nc_k.clamped_relu2_inplace(
            list,
            self.ws.d_dense_mid.addr(),
            (m * dense_inter) as i32,
            self.cfg.nemochonk.relu2_clamp_scale,
            None,
            &[],
        )?;
        df.w2.linear_f16(
            &self.catalog,
            list,
            &self.weight_arena,
            &mut self.ws_arena,
            (self.ws.d_dense_mid, self.ws.d_routed_out),
            m_i32,
        )?;
        nc_k.wide_res_write(
            list,
            &WideResWriteArgs {
                streams: self.ws.d_streams.addr(),
                u: self.ws.d_routed_out.addr(),
                extra: None,
                ret_w: fc.ret_w.addr(),
                write_w: fc.write_w.addr(),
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
        blk: &NemoChonkBlockWeights,
        m: usize,
    ) -> Result<(), EngineError> {
        match &blk.ffn {
            NemoChonkFfnWeights::None => Ok(()),
            NemoChonkFfnWeights::Dense {
                conn,
                norm,
                weights,
            } => self.dispatch_dense_ffn(*conn, norm.addr(), weights, m),
            NemoChonkFfnWeights::Moe {
                conn,
                norm,
                weights,
            } => {
                {
                    let list = self.runtime.compute()?;
                    NemoChonkKernels::new(&self.catalog).wide_res_read_rmsnorm(
                        list,
                        &WideResReadRmsNormArgs {
                            streams: self.ws.d_streams.addr(),
                            read_w: conn.read_w.addr(),
                            norm_w: norm.addr(),
                            out: self.ws.d_ffn_in.addr(),
                            m: m as i32,
                            dim: self.cfg.hidden_size as i32,
                            eps: self.cfg.rms_norm_eps,
                        },
                        None,
                        &[],
                    )?;
                }
                self.dispatch_shared_expert_ffn(weights, m)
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
        self.dispatch_block_mixer(&blk, m, pos_start, gdp_snap)?;
        self.dispatch_block_ffn_gpu(&blk, m)?;

        let mut p_moe_ids = Vec::new();
        let mut p_moe_wts = Vec::new();
        if let Some((fc, moe)) = blk.moe_with_conn() {
            if let Some((ids, wts)) = self.finish_routed_moe(moe, None, m, want_probe)? {
                p_moe_ids = ids;
                p_moe_wts = wts;
            }
            let list = self.runtime.compute()?;
            NemoChonkKernels::new(&self.catalog).wide_res_write(
                list,
                &WideResWriteArgs {
                    streams: self.ws.d_streams.addr(),
                    u: self.ws.d_routed_out.addr(),
                    extra: Some(self.ws.d_shared_out.addr()),
                    ret_w: fc.ret_w.addr(),
                    write_w: fc.write_w.addr(),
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
            let gdp_snap = if self.blocks[bid].is_gdp() {
                let snap = record_gdp_snaps.then(|| self.ws.d_gdp_rec_snaps[gdp_idx].addr());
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
                    streams: self.ws.d_streams.addr(),
                    read_w: self.readout_w.addr(),
                    norm_w: self.final_norm.addr(),
                    out: self.ws.d_last_h.addr(),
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
                let last_h = self
                    .ws
                    .d_last_h
                    .offset_bytes((m - 1) * dim * 2)
                    .as_typed_ref::<u16>(&self.ws_arena, dim)?;
                self.lm_head
                    .forward_last_token(&self.catalog, list, last_h, want_logits)?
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
        self.moe_exec.drain_pending_promo()?;
        let m = tokens.len();
        if m > 1 {
            self.snapshot_gdp_conv_pre()?;
        }
        let _ = self.run_trunk_and_readout(tokens, pos_start, true, m > 1, &[])?;
        let list = self.runtime.compute()?;
        let dim = self.cfg.hidden_size as usize;
        let last_h = self
            .ws
            .d_last_h
            .as_typed_ref::<u16>(&self.ws_arena, m * dim)?;
        self.lm_head
            .forward_verify_topk64(&self.catalog, list, last_h, m, out_vals, out_ids)
    }
}

//! [`CausalTarget`] implementation, L1/L2 prefix cache save/restore, `Drop`, and `OpProfiler`
//! bandwidth accounting for [`CompiledEngine`].

use std::sync::Arc;
use std::time::Instant;

use xedeek_core::ModelConfig;
use xedeek_runtime::api::{
    GenMetrics, GenerateRequest, MultimodalEmbedding, MultimodalSpanKey, PromptCachePlan,
};
use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::causal_target::{
    CausalTarget, CustomSpecOutput, CustomSpecRunOutcome, DFlashTargetRef, DevSlice,
    ExpertByteLens, ExpertQuant, PrefixRestore,
};
use crate::drafters::qwen4_mtp::spec_decode::SpeculativeDecoder;
use crate::kv::{KV_PAGE_TOKENS, MIN_EXACT_PREFIX_LEN};
use crate::linear_dispatch::LinearWeight;
use crate::lm_head::LmHeadDevice;
use crate::models::causal::run_prefill_chunks;
use crate::moe::{MoePass, PREFILL_CHUNK_M};
use crate::prefix_cache::inkling_l1::LoopedL1RestorePlan;
use crate::prefix_cache::PrefixCacheProbe;
use crate::spec_driver::SpecContinuation;
use crate::state::SnapshotMask;
use crate::telemetry::op_profiler::{OpClass, NUM_OP_CLASSES};
use crate::telemetry::step_metrics::StepEvent;
use crate::EngineError;

use super::ops::dhc_exec::SingleTokenDecodeOpts;
use super::prefix_host::CompiledPrefixHost;
use super::{
    args, evict_snaps, AttnResGlobals, AttnResLayerWeights, ChannelMixerWeights,
    CompiledAttnWindow, CompiledDcBoxState, CompiledEngine, CompiledKvStore, CompiledLayerWeights,
    CompiledProgram, CompiledSlotState, DenseMlpWeights, DynamicHcDeviceWeights, GdnSpecRollback,
    MoeLayerWeights, TokenMixerWeights, MLA_KV_BYTES_PER_TOK_LAYER,
};

const L1_STAGE_BYTES: usize = 4 * 1024 * 1024;

fn add_dhc_op_bytes(dhc: &DynamicHcDeviceWeights, b: &mut [u64; NUM_OP_CLASSES]) {
    if dhc.active {
        b[OpClass::DhcDown as usize] +=
            DevSlice::total_bytes(&[dhc.hc_norm, dhc.inject_w]) + dhc.down.vram_bytes();
        b[OpClass::DhcUp as usize] += dhc.up.vram_bytes();
    }
}

fn add_moe_op_bytes(b: &mut [u64; NUM_OP_CLASSES], mw: &MoeLayerWeights, (ne, tk): (u64, u64)) {
    let (e, db) = (&mw.experts, DevSlice::total_bytes);
    b[OpClass::MoeRouterPack as usize] += db(&[mw.router_w, mw.router_bias]);
    b[OpClass::MoeW3Gu as usize] +=
        (db(&[e.gu_qw, e.gu_sc, e.gu_gs, mw.experts_gu_bias]) / ne) * tk;
    b[OpClass::MoeW4Dn as usize] +=
        (db(&[e.dn_qw, e.dn_sc, e.dn_gs, mw.experts_dn_bias]) / ne) * tk;
    b[OpClass::SharedExpert as usize] += mw
        .shared_mlp
        .as_ref()
        .map_or(0, super::SeparateMlpWeights::vram_bytes);
}

/// Computes per-token memory bandwidth bytes across [`OpClass`] buckets for `OpProfiler`.
#[expect(
    clippy::too_many_lines,
    reason = "per-architecture OpProfiler byte accounting"
)]
pub(crate) fn compute_compiled_op_bytes(
    cfg: &ModelConfig,
    norm_weights: &[DevSlice],
    layers: &[CompiledLayerWeights],
    (lm_b, vram_kv_tokens, kv_paged_pt, gdn_bytes): (u64, usize, Option<u64>, Option<(u64, u64)>),
    pos: usize,
    attn_res: Option<(
        &AttnResGlobals,
        &[AttnResLayerWeights],
        &[usize],
        &CompiledProgram,
    )>,
) -> [u64; NUM_OP_CLASSES] {
    use OpClass as C;
    let mut b = [0u64; NUM_OP_CLASSES];
    let (h, ne, tk, nkv, av) = (
        u64::from(cfg.hidden_size),
        u64::from(cfg.moe.num_experts).max(1),
        u64::from(cfg.moe.num_experts_per_tok).max(1),
        u64::from(cfg.num_key_value_heads),
        u64::from(cfg.active_lm_head_vocab),
    );
    let db = DevSlice::total_bytes;
    let lv = |xs: &[LinearWeight]| xs.iter().map(LinearWeight::vram_bytes).sum::<u64>();
    if let Some((g, ar_ls, kv_slots, prog)) = attn_res {
        let kv_pt = 2 * nkv * (u64::from(cfg.head_dim) + 4);
        prog.for_each_swa_rel_visit(|l, v| {
            let (lw, a) = (&layers[l], &ar_ls[l]);
            if let TokenMixerWeights::Gqa(ref gw) = lw.token_mixer {
                b[C::LoopAttnRes as usize] +=
                    db(&a.in_norms) + db(&a.norms_q) + db(&a.ctrl) + 8 * h;
                b[C::AttnGqa as usize] += lv(&[gw.qkv_as_linear(), a.wk, a.wv, gw.o_proj])
                    + db(&a.rel)
                    + ((pos + 1).min(kv_slots[v]) as u64) * kv_pt;
                b[C::Sconv as usize] += db(&a.sconv);
            }
            if let ChannelMixerWeights::Moe(ref mw) = lw.channel_mixer {
                add_moe_op_bytes(&mut b, mw, (ne, tk));
            }
        });
        b[C::LoopAttnRes as usize] += db(&[g.w[1], g.w[4]]) + 4 * h;
        b[C::LmHeadArgmax as usize] += lm_b + 2 * av;
        return b;
    }
    let kv_pt = 2 * nkv * (u64::from(cfg.head_dim) + 2);
    let mla_kv = (pos + 1).min(vram_kv_tokens.max(1)) as u64 * MLA_KV_BYTES_PER_TOK_LAYER as u64;
    let dsa_kv = ((pos + 1).min(cfg.nemochonk.dsa_topk.max(1) as usize)) as u64
        * (4 * u64::from(cfg.head_dim) + 2 * u64::from(cfg.nemochonk.dsa_idx_head_dim));
    let gdp_st = 2 * u64::from(cfg.nemochonk.gdp_num_heads) * (4 * 704 * 2 + 64 * 128 * 4);
    let nc = ExpertByteLens::compute_non_gated(
        ExpertQuant::Mxfp4G32,
        ExpertQuant::Mxfp4G32,
        cfg.nemochonk.moe_latent_dim as usize,
        cfg.moe.moe_intermediate_size as usize,
    );
    let nw = |i: usize| norm_weights.get(i).copied().unwrap_or_default();
    for (l, lw) in layers.iter().enumerate() {
        b[C::NormResidual as usize] += db(&[nw(l * 2), nw(l * 2 + 1)]) + 8 * h;
        match lw.token_mixer {
            TokenMixerWeights::Gqa(ref gw) => {
                let sp = match gw.window {
                    CompiledAttnWindow::Full => pos + 1,
                    CompiledAttnWindow::Sliding { window, .. } => (pos + 1).min(window as usize),
                } as u64;
                let w = db(&[
                    gw.qkv.w,
                    gw.qkv.s,
                    gw.qkv.bias,
                    gw.qkv_bias,
                    gw.q_norm,
                    gw.k_norm,
                    gw.o_bias,
                    gw.sinks,
                ]);
                let gt = gw.gate.as_ref().map_or(0, LinearWeight::vram_bytes);
                b[C::AttnGqa as usize] +=
                    w + gt + gw.o_proj.vram_bytes() + u64::from(kv_paged_pt.is_none()) * sp * kv_pt;
            }
            TokenMixerWeights::Mla(ref mw) => {
                b[C::NormResidual as usize] += db(&[mw.q_a_norm, mw.kv_a_norm]);
                let kva = u64::from(!mw.qkv_a_fused) * mw.kv_a_proj.vram_bytes();
                b[C::MlaAttn as usize] += lv(&[mw.q_a_proj, mw.q_b_proj, mw.kv_b_proj, mw.o_proj])
                    + kva
                    + db(&[mw.w_uk_t_q8, mw.w_uk_t_sc])
                    + mla_kv;
            }
            TokenMixerWeights::Gdn(ref g) => {
                b[C::GdnQkvZ as usize] += g.qkv.vram_bytes();
                b[C::GdnAbConv as usize] += db(&[g.a_w, g.b_w, g.conv_w]);
                b[C::GdnRecurrent as usize] += db(&[g.a_log, g.dt_bias, g.norm_w]);
                b[C::GdnOut as usize] += g.out.vram_bytes();
            }
            TokenMixerWeights::Gdp(ref g) => {
                b[C::GdpRecurrent as usize] += lv(&[g.wqkv, g.w_dbg, g.wo])
                    + db(&[g.qkv_conv_w, g.a_log, g.dt_bias, g.o_norm])
                    + gdp_st;
            }
            TokenMixerWeights::Dsa(ref d) => {
                b[C::DsaAttn as usize] +=
                    lv(&[d.wqkv, d.wo, d.idx_wq_b, d.idx_wk, d.idx_weights_proj])
                        + db(&[
                            d.idx_q_norm_w,
                            d.idx_q_norm_b,
                            d.idx_k_norm_w,
                            d.idx_k_norm_b,
                        ])
                        + dsa_kv;
            }
            TokenMixerWeights::Qsa(ref qsa) => {
                b[C::QsaAll as usize] += db(&[qsa.qkv_w, qsa.qkv_s, qsa.q_norm, qsa.k_norm])
                    + qsa.o_proj.vram_bytes()
                    + u64::from(!qsa.gate_concat) * db(&[qsa.gate_w, qsa.gate_s])
                    + u64::from(!qsa.idx_concat) * db(&[qsa.idx_qk_w, qsa.idx_qk_s]);
            }
        }
        match lw.channel_mixer {
            ChannelMixerWeights::None => {}
            ChannelMixerWeights::Dense(DenseMlpWeights::Fused { mlp, .. }) => {
                b[C::DenseMlp as usize] +=
                    db(&[mlp.gate_up_w, mlp.gate_up_s, mlp.gate_up_gs]) + mlp.down.vram_bytes();
            }
            ChannelMixerWeights::Dense(DenseMlpWeights::Separate(ref d)) => {
                b[C::DenseMlp as usize] += d.vram_bytes();
            }
            ChannelMixerWeights::Dense(DenseMlpWeights::Relu2 { w1, w2 }) => {
                b[C::DenseMlp as usize] += lv(&[w1, w2]);
            }
            ChannelMixerWeights::Moe(ref mw) => add_moe_op_bytes(&mut b, mw, (ne, tk)),
            ChannelMixerWeights::PackedMoe(ref pm) => {
                let sh = pm.shared_expert();
                let sh_gate = sh.map_or(DevSlice::null(), |s| s.gate_w);
                b[C::MoeRouterPack as usize] += db(&[pm.router_w, pm.router_bias, sh_gate]);
                if let Some(sh) = sh {
                    b[C::SharedExpert as usize] += db(&[sh.gu_w, sh.gu_s]) + sh.dn.vram_bytes();
                }
            }
            ChannelMixerWeights::LatentMoe(ref m) => {
                b[C::MoeRouterPack as usize] +=
                    db(&[m.router_w, m.router_bias, m.shortcut_norm]) + m.down_proj.vram_bytes();
                b[C::SharedExpert as usize] += lv(&[m.shared_w1, m.shared_w2]);
                b[C::MoeW3Gu as usize] += tk * nc.gu_bytes() as u64;
                b[C::MoeW4Dn as usize] +=
                    tk * nc.dn_bytes() as u64 + db(&[m.expert_norm]) + m.up_proj.vram_bytes();
            }
        }
    }
    if let Some(pt) = kv_paged_pt {
        b[C::AttnGqa as usize] += ((pos + 1) as u64) * pt;
    }
    if let Some((cb, rb)) = gdn_bytes {
        b[C::GdnAbConv as usize] += 2 * cb;
        b[C::GdnRecurrent as usize] += 2 * rb;
    }
    b[C::NormResidual as usize] += db(&[norm_weights.last().copied().unwrap_or_default()]) + 4 * h;
    b[C::LmHeadArgmax as usize] += lm_b + 4 * av;
    b
}

impl CompiledEngine {
    pub(crate) fn compute_op_bytes_per_tok(&self, pos: usize) -> [u64; NUM_OP_CLASSES] {
        let lm_b = if self.program.is_dhc() {
            self.dhc_final.lm_head.vram_bytes()
        } else {
            self.lm_head.as_ref().map_or_else(
                || {
                    self.attn_res
                        .as_ref()
                        .map_or(0, |a| a.globals.lm_head.vram_bytes())
                },
                LmHeadDevice::vram_bytes,
            )
        };
        let ar = self.attn_res.as_ref().map(|a| {
            (
                &a.globals,
                a.layers.as_slice(),
                a.visit_kv_slots.as_slice(),
                &self.program,
            )
        });
        let kv_paged_pt = match &self.kv_store {
            CompiledKvStore::Paged(kv) => Some((kv.bytes_per_page() / KV_PAGE_TOKENS) as u64),
            CompiledKvStore::Arena { .. } | CompiledKvStore::Tiered(_) => None,
        };
        let gdn_bytes = self.planes.gdn.and_then(|[c, r]| {
            Some((
                self.state_arena.slot_reserved_bytes(c)? as u64,
                self.state_arena.slot_reserved_bytes(r)? as u64,
            ))
        });
        let mut b = compute_compiled_op_bytes(
            &self.cfg,
            &self.norm_weights,
            &self.layers,
            (lm_b, self.vram_kv_tokens, kv_paged_pt, gdn_bytes),
            pos,
            ar,
        );
        if self.program.is_dhc() {
            let (h, tk) = (
                u64::from(self.cfg.hidden_size),
                u64::from(self.cfg.moe.num_experts_per_tok),
            );
            let lens = self
                .moe
                .exec
                .as_ref()
                .map_or_else(Default::default, crate::moe::MoeExecutor::expert_lens);
            let (gu_b, dn_b) = (lens.gu_bytes() as u64, lens.dn_bytes() as u64);
            for (l, [ahc, mhc]) in self.dhc_hc.iter().enumerate() {
                add_dhc_op_bytes(&ahc.dhc, &mut b);
                add_dhc_op_bytes(&mhc.dhc, &mut b);
                let has_sh = matches!(
                    self.layers[l].channel_mixer,
                    ChannelMixerWeights::PackedMoe(ref pm) if pm.shared_expert().is_some()
                );
                b[OpClass::HcInject as usize] += (18 + 2 * u64::from(has_sh)) * h;
                b[OpClass::MoeW3Gu as usize] += tk * gu_b;
                b[OpClass::MoeW4Dn as usize] += tk * dn_b;
            }
            add_dhc_op_bytes(&self.dhc_final.final_dhc, &mut b);
            if let Some(sb) = self.step_bytes.as_ref() {
                b[OpClass::QsaAll as usize] +=
                    ((pos + 1).min(sb.qsa_budget) as u64) * sb.kv_bytes_per_tok;
            }
            if let Some(rp) = self.ple.as_deref() {
                b[OpClass::PleEmbed as usize] += rp.key_proj.vram_bytes()
                    + rp.val_proj.vram_bytes()
                    + DevSlice::total_bytes(&[
                        rp.norm_key_w,
                        rp.norm_query_w,
                        rp.norm_conv_w,
                        rp.conv_w,
                    ]);
            }
            b[OpClass::NormResidual as usize] = 0;
        }
        b
    }

    fn l1_transfer_wrapping(
        &mut self,
        slot: usize,
        n_toks: usize,
        src: Option<&[u8]>,
    ) -> Result<Vec<u8>, EngineError> {
        let ar = self
            .attn_res
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing AttnRes".into()))?;
        let stage = match self.cache.h_nvme_stage.as_mut() {
            Some(s) => s,
            None => ar
                .h_l1_stage
                .get_or_insert(self.runtime.alloc_pinned_aligned(L1_STAGE_BYTES)?),
        };
        self.state_arena.transfer_snapshot_segments(
            self.runtime.compute()?,
            stage,
            (slot, n_toks, SnapshotMask::WrappingOnly),
            src,
        )
    }

    fn try_restore_attnres_l1(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        max_t: usize,
        need_logits: bool,
    ) -> Result<Option<PrefixRestore>, EngineError> {
        let Some(ar) = self.attn_res.as_mut() else {
            return Ok(None);
        };
        let fp = ar.fingerprint(&self.model_name, &self.cfg, self.max_ctx);
        let plan = ar.l1_slots[slot]
            .0
            .plan_restore(prompt_ids, max_t, need_logits, fp);
        let snap = match plan {
            LoopedL1RestorePlan::SnapshotRestore { id, .. } => {
                ar.l1_slots[slot].1.get(&id).cloned()
            }
            _ => None,
        };
        let restore_ms = match (plan, snap.as_deref()) {
            (LoopedL1RestorePlan::SnapshotRestore { cached_tokens, .. }, Some(bytes)) => {
                let t0 = Instant::now();
                let _ = self.l1_transfer_wrapping(slot, cached_tokens, Some(bytes))?;
                Some(t0.elapsed().as_secs_f64() * 1000.0)
            }
            _ => None,
        };
        let matched = match plan {
            LoopedL1RestorePlan::ExactGreedy {
                cached_tokens,
                next_token,
            } => Some((cached_tokens, Some(next_token), 0.0)),
            LoopedL1RestorePlan::LiveAppend { cached_tokens }
            | LoopedL1RestorePlan::LiveRewind {
                keep_tokens: cached_tokens,
                ..
            } => {
                self.cache.slots[slot].cached_tokens.truncate(cached_tokens);
                Some((cached_tokens, None, 0.0))
            }
            LoopedL1RestorePlan::SnapshotRestore { cached_tokens, .. } if restore_ms.is_some() => {
                self.cache.slots[slot].cached_tokens = prompt_ids[..cached_tokens].to_vec();
                Some((cached_tokens, None, restore_ms.unwrap_or(0.0)))
            }
            _ => None,
        };
        if let Some((n, tok, ms)) = matched {
            if let Some(ar) = self.attn_res.as_mut() {
                let ev = ar.l1_slots[slot].0.commit_restore(plan);
                evict_snaps(&mut ar.l1_slots[slot].1, ev);
            }
            return Ok(Some(
                args!(PrefixRestore; cache_tier: 1, cached_tokens: n, restore_ms: ms, exact_next_token: tok),
            ));
        }
        Ok(None)
    }

    pub(crate) fn try_restore_prefix_for_slot_with_spans(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        multimodal_spans: &[MultimodalSpanKey],
        max_t: usize,
        need_logits: bool,
        allow_l1: bool,
    ) -> Result<PrefixRestore, EngineError> {
        if slot >= self.max_slots {
            return Err(EngineError::Runtime(format!("slot {slot} out of bounds")));
        }
        if self.program.is_wide_res() {
            let (l1_best, cap) = (
                self.wide_l1_restorable_len(prompt_ids, max_t),
                max_t.min(prompt_ids.len().saturating_sub(1)),
            );
            if self.cache.nvme_cache.enabled() && cap >= MIN_EXACT_PREFIX_LEN && l1_best < cap {
                let r = self.try_restore_wide_nvme_prefix(
                    prompt_ids,
                    cap,
                    need_logits,
                    false,
                    l1_best,
                )?;
                if r.cached_tokens > 0 {
                    return Ok(r);
                }
            }
            return self.try_restore_wide_l1_prefix(prompt_ids, max_t);
        }
        if self.attn_res.is_some() {
            if let Some(hit) = self.try_restore_attnres_l1(slot, prompt_ids, max_t, need_logits)? {
                return Ok(hit);
            }
        }
        let capped = if max_t < prompt_ids.len() {
            &prompt_ids[..max_t]
        } else {
            prompt_ids
        };
        let allow_l1_eff = allow_l1 && self.attn_res.is_none();
        let restore = self
            .with_prefix_cache(|e, pc| {
                pc.lookup_and_restore_slot(
                    CompiledPrefixHost(e),
                    slot,
                    capped,
                    multimodal_spans,
                    need_logits,
                    allow_l1_eff,
                )
            })
            .transpose()?
            .unwrap_or_default();
        if restore.cached_tokens > 0 {
            let restored = capped[..restore.cached_tokens].to_vec();
            if let Some(ar) = self.attn_res.as_mut() {
                ar.l1_slots[slot]
                    .0
                    .record_prefill(0, &restored, restore.exact_next_token);
            }
            (
                self.cache.slots[slot].cached_tokens,
                self.cache.slots[slot].kv_high_water,
            ) = (restored, restore.cached_tokens);
        }
        Ok(restore)
    }

    pub(crate) fn save_prefix_checkpoint_for_slot_with_spans(
        &mut self,
        slot: usize,
        tokens: &[i32],
        multimodal_spans: &[MultimodalSpanKey],
        next_tok: Option<i32>,
        cache_plan: &PromptCachePlan,
    ) -> Result<(), EngineError> {
        if slot >= self.max_slots || tokens.is_empty() || tokens.len() > self.max_ctx {
            return Ok(());
        }
        if self.program.is_wide_res() {
            self.save_wide_l1_checkpoint(tokens)?;
            return self.save_wide_nvme_prefix(tokens, false);
        }
        if let Some(ar) = self.attn_res.as_mut() {
            let fp = ar.fingerprint(&self.model_name, &self.cfg, self.max_ctx);
            let ev = ar.l1_slots[slot].0.sync_fingerprint(fp);
            evict_snaps(&mut ar.l1_slots[slot].1, ev);
            if let Some((new_id, ev)) = ar.l1_slots[slot].0.reserve_snapshot(tokens, false) {
                evict_snaps(&mut ar.l1_slots[slot].1, ev);
                let payload = self.l1_transfer_wrapping(slot, tokens.len(), None)?;
                if let Some(ar) = self.attn_res.as_mut() {
                    ar.l1_slots[slot].1.insert(new_id, payload);
                }
            }
        }
        let next_tok = next_tok.or_else(|| {
            self.cache.last_slot_argmax[slot]
                .filter(|&(len, _)| len == tokens.len())
                .map(|(_, t)| t)
        });
        let sys_len = cache_plan.sys_prefix_len;
        if let Some(res) = self.with_prefix_cache(|e, pc| {
            let allow_nvme = pc.effective_allow_nvme(cache_plan);
            if sys_len > 0 && tokens.len() == sys_len {
                pc.pin_root_prefix(tokens, multimodal_spans);
            }
            pc.save_checkpoint_slot(
                CompiledPrefixHost(e),
                slot,
                tokens,
                multimodal_spans,
                next_tok,
                allow_nvme,
            )
        }) {
            res?;
        }
        Ok(())
    }

    pub(crate) fn reset_internal_states(&mut self) -> Result<(), EngineError> {
        if self.program.is_wide_res() {
            return self.reset_wide_state();
        }
        if let Some(mx) = self.moe.exec.as_mut() {
            mx.reset(true)?;
        }
        match &mut self.kv_store {
            CompiledKvStore::Arena { .. } => {}
            CompiledKvStore::Paged(kv) => kv.reset(),
            CompiledKvStore::Tiered(tkv) => {
                tkv.kv_alloc.reset();
                if let Some(pool) = tkv.kv_pool.as_mut() {
                    for s in 0..self.max_slots {
                        pool.pool.reset_slot(s);
                    }
                }
                for hsk in tkv.host_sparse_kv.iter_mut().flatten() {
                    hsk.reset(self.max_ctx, false);
                }
            }
        }
        if let Some(dc) = self.cache.dc_box.as_mut() {
            dc.reset();
        }
        for slot in 0..self.max_slots {
            self.state_arena
                .zero_slot_recurrent(self.runtime.compute()?, slot)?;
            if let Some(ar) = self.attn_res.as_mut() {
                let _ = ar.l1_slots[slot].0.clear_all();
                ar.l1_slots[slot].1.clear();
            }
        }
        self.gdn_rec_swapped = false;
        self.slot_tok_hist.fill([0, 0]);
        self.reset_moe_k_eff_stats()?;
        self.graph_replay.invalidate();
        (self.spec.last_verify_m, self.spec.last_verify_pos_start) = (0, 0);
        self.cache.last_slot_argmax.fill(None);
        self.slot_multimodal.fill_with(|| None);
        if let Some(e) = self.spec.eagle3.as_mut() {
            e.0.reset_kv();
        }
        self.cache.slots.iter_mut().for_each(|s| {
            s.cached_tokens.clear();
            s.kv_high_water = 0;
        });
        Ok(())
    }

    pub(crate) fn reset_internal_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        if slot >= self.max_slots {
            return Err(EngineError::Runtime(format!(
                "reset_slot {slot} out of bounds"
            )));
        }
        if self.program.is_wide_res() {
            return self.reset_wide_state();
        }
        match &mut self.kv_store {
            CompiledKvStore::Arena { .. } => {}
            CompiledKvStore::Paged(kv) => {
                kv.reset_slot(slot);
                if let Some(mx) = self.moe.exec.as_mut() {
                    if slot == 0 {
                        mx.reset(false)?;
                        (self.spec.last_verify_m, self.spec.last_verify_pos_start) = (0, 0);
                    } else {
                        mx.flush_and_save(None)?;
                    }
                }
            }
            CompiledKvStore::Tiered(tkv) => {
                if let Some(pool) = tkv.kv_pool.as_mut() {
                    pool.pool.reset_slot(slot);
                }
                if slot == 0 {
                    tkv.kv_alloc.reset();
                    self.gdn_rec_swapped = false;
                }
                if let Some(hsk) = tkv.host_sparse_kv[slot].as_mut() {
                    hsk.reset(self.max_ctx, false);
                }
                if let Some(mx) = self.moe.exec.as_mut() {
                    mx.wait_pending_promo()?;
                    mx.reset_prefill_window(0);
                }
            }
        }
        self.state_arena
            .zero_slot_recurrent(self.runtime.compute()?, slot)?;
        if let Some(ar) = self.attn_res.as_mut() {
            let _ = ar.l1_slots[slot].0.clear_all();
            ar.l1_slots[slot].1.clear();
        }
        self.slot_tok_hist[slot] = [0, 0];
        (
            self.cache.slots[slot],
            self.cache.last_slot_argmax[slot],
            self.slot_multimodal[slot],
        ) = (CompiledSlotState::default(), None, None);
        if let Some(dc) = self.cache.dc_box.as_mut() {
            dc.clear_slot(slot);
        }
        if slot == 0 {
            if let Some(e) = self.spec.eagle3.as_mut() {
                e.0.reset_kv();
            }
        }
        if self
            .graph_replay
            .recorded_key()
            .is_some_and(|(s, _)| s == slot)
        {
            self.graph_replay.invalidate();
        }
        Ok(())
    }

    fn flush_moe_hot_order(&mut self) -> Result<(), EngineError> {
        let is_wide = self.program.is_wide_res();
        if let Some(mx) = self.moe.exec.as_mut() {
            let path = (!(is_wide && mx.aggregate_stats().0 == 0))
                .then_some(self.moe.hot_order_path.as_deref())
                .flatten();
            mx.flush_and_save(path)?;
        }
        Ok(())
    }
}

impl CausalTarget for CompiledEngine {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        let (hot_cap, moe_vram, mut moe_quant, num_experts) = self.moe.exec.as_ref().map_or_else(
            || (0, 0, self.weight_label.into(), 0),
            |m| {
                let (hc, mv, mq) = m.runtime_meta();
                (hc as i32, mv, mq, self.cfg.moe.num_experts as i32)
            },
        );
        if self.attn_res.is_some() {
            let (nv, w4) =
                self.layers
                    .iter()
                    .fold((false, false), |(nv, w4), l| match l.channel_mixer {
                        ChannelMixerWeights::Moe(ref m) => (
                            nv || m.quants.0 == ExpertQuant::Nvfp4G16,
                            w4 || m.quants.0 == ExpertQuant::W4A16G128,
                        ),
                        _ => (nv, w4),
                    });
            moe_quant = match (nv, w4) {
                (true, true) => "mixed_nvfp4_w4a16",
                (true, false) => "nvfp4_g16",
                _ => "w4a16_g128",
            }
            .into();
        }
        let spec_vram = self
            .spec
            .gdn_rollback
            .as_ref()
            .map_or(0, GdnSpecRollback::vram_bytes)
            + self.spec.eagle3.as_ref().map_or(0, |e| e.0.vram_bytes)
            + self
                .spec
                .qwen4_mtp
                .as_deref()
                .map_or(0, SpeculativeDecoder::vram_bytes);
        let tot = self.vram_used_bytes
            + moe_vram
            + self.spec.aux.vram_bytes()
            + spec_vram
            + self
                .cache
                .dc_box
                .as_ref()
                .map_or(0, CompiledDcBoxState::vram_bytes);
        let cap = if self.vram_cap_bytes > 0 {
            self.vram_cap_bytes
        } else {
            tot
        };
        args!(ModelRuntimeInfo; model_name: self.model_name.clone(), max_ctx: self.max_ctx as i32, hot_cap: hot_cap,
            num_experts: num_experts, moe_quant: moe_quant, vram_used_bytes: tot, vram_cap_bytes: cap,
            dflash2_enabled: self.has_mtp())
    }

    crate::models::causal_target_methods! {
        load_ms(self => self.load_ms);
        max_batch_size(self => self.max_slots);
        decode_one(self, tok, pos, wl => {
            if self.program.is_dhc() {
                self.forward_dhc_single_token_slot(0, tok, pos, SingleTokenDecodeOpts::decode(wl))
            } else {
                self.forward_chunk_slot(0, &[tok], pos, (true, wl, false), MoePass::Decode)
            }
        });
        verify_batch_topk64(self, t, p, a, c, v, i => self.forward_topk64(t, p, MoePass::Verify, a, c, v, i));
        commit_verify(self, n => self.commit_verify(n));
        slot0_prefix_forward;
        profile_decode_ops(self => runtime, Self::compute_op_bytes_per_tok);
    }

    fn prefill(
        &mut self,
        prompt_ids: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        if self.program.is_dhc() {
            return self.prefill_dhc_with_hc(
                prompt_ids,
                pos_start,
                compute_last,
                want_logits,
                |_, _, _| Ok(()),
            );
        }
        run_prefill_chunks(
            "CompiledEngine",
            prompt_ids,
            pos_start,
            (self.max_ctx, self.prefill_chunk_m),
            compute_last,
            want_logits,
            |c, p, cl, wl| self.forward_chunk_slot(0, c, p, (cl, wl, false), MoePass::Prefill),
        )
    }

    fn prefill_chunk_slot(
        &mut self,
        slot: usize,
        chunk_ids: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.run_with_step_delta(&[slot], true, chunk_ids.len(), |e| {
            e.forward_chunk_slot(
                slot,
                chunk_ids,
                pos_start,
                (compute_last, want_logits, false),
                MoePass::Prefill,
            )
        })
    }

    fn decode_batch_topk64(
        &mut self,
        slots: &[usize],
        tokens: &[i32],
        positions: &[usize],
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        self.run_with_step_delta(slots, false, 0, |e| {
            e.forward_batch_decode(slots, tokens, positions, out_topk_vals, out_topk_ids)
        })
    }

    fn try_restore_prefix_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        max_t: usize,
        need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        self.try_restore_prefix_for_slot_with_spans(slot, prompt_ids, &[], max_t, need_logits, true)
    }

    fn save_prefix_checkpoint_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
    ) -> Result<(), EngineError> {
        self.save_prefix_checkpoint_for_slot_with_spans(
            slot,
            tokens,
            &[],
            None,
            &PromptCachePlan::default(),
        )
    }

    fn can_fit_slot(&self, slot: usize, total_tokens: usize) -> bool {
        match &self.kv_store {
            CompiledKvStore::Arena { .. } => slot < self.max_slots && total_tokens <= self.max_ctx,
            CompiledKvStore::Paged(kv) => {
                slot < kv.max_slots() && kv.can_fit_tokens_slot(slot, total_tokens)
            }
            CompiledKvStore::Tiered(tkv) => {
                slot < self.max_slots
                    && total_tokens <= self.max_ctx
                    && tkv.can_fit_slot(slot, total_tokens)
            }
        }
    }

    fn prefill_aux_topk64(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        aux_layer_ids: &[u32],
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<u64, EngineError> {
        self.forward_topk64(
            tokens,
            pos_start,
            MoePass::Prefill,
            aux_layer_ids,
            true,
            out_vals,
            out_ids,
        )
    }

    fn dflash_target_ref(&mut self) -> Option<DFlashTargetRef<'_>> {
        CompiledEngine::dflash_target_ref(self)
    }

    fn set_multimodal_inputs_slot(
        &mut self,
        slot: usize,
        prompt_len: usize,
        max_gen: usize,
        inputs: Vec<MultimodalEmbedding>,
    ) -> Result<(), EngineError> {
        CompiledEngine::set_multimodal_inputs_slot(self, slot, prompt_len, max_gen, inputs)
    }

    fn has_custom_speculative(&self) -> bool {
        self.spec.eagle3.is_some() || self.spec.mtp.is_some() || self.spec.qwen4_mtp.is_some()
    }

    fn supports_slot0_spec_resume(&self) -> bool {
        self.spec.qwen4_mtp.is_some()
    }

    fn generate_custom_speculative(
        &mut self,
        req: &GenerateRequest,
        max_gen: usize,
        on_batch: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<Option<CustomSpecOutput>, EngineError> {
        if self.spec.qwen4_mtp.is_some() {
            return match self.generate_qwen4_mtp_interruptible(req, max_gen, on_batch, &mut || {
                false
            })? {
                Some(CustomSpecRunOutcome::Finished(out)) => Ok(Some(out)),
                Some(CustomSpecRunOutcome::Yielded(_)) => {
                    unreachable!("non-interruptible Qwen4 MTP never yields")
                }
                None => Ok(None),
            };
        }
        if let Some(mut eagle) = self.spec.eagle3.take() {
            let res = crate::drafters::eagle3_spec::run_eagle3_speculative(
                self,
                &mut eagle.0,
                eagle.1,
                req,
                max_gen,
                on_batch,
            );
            self.spec.eagle3 = Some(eagle);
            return res.map(Some);
        }
        if !self.has_mtp() || max_gen <= 1 {
            return Ok(None);
        }
        let (cap, l1_spec) = (
            req.prompt_ids.len().saturating_sub(1),
            self.wide_l1_spec_restorable_len(&req.prompt_ids),
        );
        let nvme =
            if self.cache.nvme_cache.enabled() && cap >= MIN_EXACT_PREFIX_LEN && l1_spec < cap {
                self.try_restore_wide_nvme_prefix(&req.prompt_ids, cap, true, true, l1_spec)?
            } else {
                PrefixRestore::default()
            };
        let mut out = self.generate_spec_mtp(req, max_gen, on_batch)?;
        if nvme.cached_tokens > 0 {
            out.cache_tier = 2;
            out.restore_ms += nvme.restore_ms;
        }
        let _ = self.save_wide_nvme_prefix(&req.prompt_ids, true);
        Ok(Some(out))
    }

    fn generate_custom_speculative_interruptible(
        &mut self,
        req: &GenerateRequest,
        max_gen: usize,
        on_batch: &mut dyn FnMut(&[i32]) -> bool,
        should_yield: &mut dyn FnMut() -> bool,
    ) -> Result<Option<CustomSpecRunOutcome>, EngineError> {
        if self.spec.qwen4_mtp.is_some() {
            return self.generate_qwen4_mtp_interruptible(req, max_gen, on_batch, should_yield);
        }
        Ok(self
            .generate_custom_speculative(req, max_gen, on_batch)?
            .map(CustomSpecRunOutcome::Finished))
    }

    fn resume_custom_speculative_slot0(
        &mut self,
        cont: &mut SpecContinuation,
        req: &GenerateRequest,
        max_gen: usize,
        on_batch: &mut dyn FnMut(&[i32]) -> bool,
        should_yield: &mut dyn FnMut() -> bool,
    ) -> Result<bool, EngineError> {
        self.resume_qwen4_mtp_slot0(cont, req, max_gen, on_batch, should_yield)
    }

    fn enter_idle(&mut self) -> Result<(), EngineError> {
        self.save_hot_order();
        self.flush_moe_hot_order()?;
        self.flush_nvme_cache();
        Ok(self.runtime.enter_idle()?)
    }

    fn reset_state(&mut self) -> Result<(), EngineError> {
        self.invalidate_l1();
        self.reset_internal_states()?;
        self.clear_prefix_cache();
        Ok(())
    }

    fn reset_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        if slot == 0 {
            self.invalidate_l1();
        }
        self.reset_internal_slot(slot)
    }

    fn clear_prefix_cache(&mut self) {
        if let Some(pc) = self.prefix_cache.as_mut() {
            pc.clear_cache_state();
        }
        self.cache.slots.iter_mut().for_each(|s| {
            s.cached_tokens.clear();
            s.kv_high_water = 0;
        });
        (self.cache.gdp_ckpt_len, self.cache.mtp_ckpt_len) = (0, 0);
        if let Some(ar) = self.attn_res.as_mut() {
            ar.l1_slots.iter_mut().for_each(|(i, s)| {
                let _ = i.clear_all();
                s.clear();
            });
        }
    }

    fn set_working_set_frozen(&mut self, frozen: bool) {
        self.set_all_working_sets_frozen(frozen);
    }

    fn prefix_cache_probe(&self) -> Option<Arc<PrefixCacheProbe>> {
        CompiledEngine::prefix_cache_probe(self)
    }

    fn max_prefill_chunk_m(&self) -> usize {
        if self.program.is_dhc() {
            self.prefill_plan.chunk_size()
        } else {
            crate::causal_actor::slot_pool::CB_PREFILL_CHUNK_M
        }
    }

    fn idle_prefill_chunk_m(&self) -> usize {
        if self.program.is_dhc() {
            PREFILL_CHUNK_M
        } else {
            crate::causal_actor::slot_pool::CB_PREFILL_CHUNK_M
        }
    }

    fn save_mid_prefill_checkpoints(&self) -> bool {
        !self.program.is_dhc()
    }

    fn prefill_checkpoints(
        &self,
        prompt_ids: &[i32],
        cached_tokens: usize,
        multimodal_spans: &[MultimodalSpanKey],
        plan: &PromptCachePlan,
    ) -> Vec<usize> {
        let Some(pc) = self.prefix_cache.as_ref() else {
            return crate::kv::build_checkpoints(prompt_ids.len(), cached_tokens, 0, plan);
        };
        let allow_nvme = pc.effective_allow_nvme(plan);
        let prior_lcp = pc.best_recent_lcp(prompt_ids, multimodal_spans);
        self.prefill_plan
            .checkpoints(prompt_ids.len(), cached_tokens, prior_lcp, plan, allow_nvme)
    }

    fn try_restore_prefix_slot_with_spans(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        multimodal_spans: &[MultimodalSpanKey],
        max_restore_tokens: usize,
        need_logits: bool,
        allow_l1: bool,
    ) -> Result<PrefixRestore, EngineError> {
        self.run_with_step_delta(&[slot], true, 0, |e| {
            e.try_restore_prefix_for_slot_with_spans(
                slot,
                prompt_ids,
                multimodal_spans,
                max_restore_tokens,
                need_logits,
                allow_l1,
            )
        })
    }

    fn save_prefix_checkpoint_slot_with_spans(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        multimodal_spans: &[MultimodalSpanKey],
        next_tok: Option<i32>,
        cache_plan: &PromptCachePlan,
    ) -> Result<(), EngineError> {
        self.save_prefix_checkpoint_for_slot_with_spans(
            slot,
            prompt_ids,
            multimodal_spans,
            next_tok,
            cache_plan,
        )
    }

    fn record_l1_resident(
        &mut self,
        prompt_ids: &[i32],
        multimodal_spans: &[MultimodalSpanKey],
        generated: &[i32],
        next_argmax: Option<i32>,
    ) {
        if let Some(pc) = self.prefix_cache.as_mut() {
            pc.record_l1_resident(prompt_ids, multimodal_spans, generated, next_argmax);
        }
    }

    fn record_recent_prompt(
        &mut self,
        prompt_ids: &[i32],
        multimodal_spans: &[MultimodalSpanKey],
    ) {
        if let Some(pc) = self.prefix_cache.as_mut() {
            pc.record_recent_prompt(prompt_ids, multimodal_spans);
        }
    }

    fn invalidate_l1(&mut self) {
        if let Some(pc) = self.prefix_cache.as_mut() {
            pc.invalidate_l1();
        }
    }

    fn decode_single_slot_greedy(
        &mut self,
        slot: usize,
        tok_id: i32,
        pos: usize,
    ) -> Result<Option<i32>, EngineError> {
        if !self.program.is_dhc() {
            return Ok(None);
        }
        self.run_with_step_delta(&[slot], false, 0, |e| {
            e.forward_dhc_single_token_slot(
                slot,
                tok_id,
                pos,
                SingleTokenDecodeOpts::decode_greedy(),
            )
        })
        .map(|(tok, _)| Some(tok))
    }

    fn begin_request_metrics(&mut self) {
        self.begin_request_step_metrics();
    }
    fn finish_request_metrics(&mut self, metrics: &mut GenMetrics, prompt_len: usize) {
        self.finish_request_step_metrics(metrics, prompt_len);
    }
    fn on_prefill_done(&mut self, cached_tokens: usize, new_tokens: usize) {
        if let Some(sb) = self.step_bytes.as_ref() {
            self.step_tracker
                .record(StepEvent::PrefillUntracked(sb, cached_tokens, new_tokens));
        }
    }
    fn on_first_token(&mut self) {
        self.step_tracker.record(StepEvent::FirstToken);
    }
    fn on_step_emitted(&mut self) {
        self.step_tracker.record(StepEvent::StepEmitted);
    }
    fn begin_slot_metrics(&mut self, slot: usize) {
        self.begin_slot_step_metrics(slot);
    }
    fn adopt_slot_metrics(&mut self, slot: usize, prompt_new_tokens: usize) {
        self.adopt_slot_step_metrics(slot, prompt_new_tokens);
    }
    fn restore_slot0_metrics(&mut self) {
        self.restore_slot0_step_metrics();
    }
    fn mark_slot_first_token(&mut self, slot: usize, cached_tokens: usize, new_tokens: usize) {
        self.mark_slot_first_token_metrics(slot, cached_tokens, new_tokens);
    }
    fn mark_slot_step_emitted(&mut self, slot: usize) {
        self.mark_slot_step_emitted_metrics(slot);
    }
    fn finish_slot_metrics(
        &mut self,
        slot: usize,
        metrics: &mut GenMetrics,
        prompt_new_tokens: usize,
    ) {
        self.finish_slot_step_metrics(slot, metrics, prompt_new_tokens);
    }
    fn discard_slot_metrics(&mut self, slot: usize) {
        self.discard_slot_step_metrics(slot);
    }
    fn on_batch_step_done(&mut self) {
        self.maybe_checkpoint_hot_order();
    }
}

impl Drop for CompiledEngine {
    fn drop(&mut self) {
        let _ = self.flush_moe_hot_order();
        self.cache.nvme_cache.flush();
    }
}

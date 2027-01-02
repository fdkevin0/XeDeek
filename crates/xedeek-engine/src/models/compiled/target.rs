//! [`CausalTarget`] implementation, L1/L2 prefix cache save/restore, `Drop`, and `OpProfiler`
//! bandwidth accounting for [`CompiledEngine`].

use std::sync::Arc;
use std::time::{Duration, Instant};

use xedeek_core::ModelConfig;
use xedeek_runtime::api::{
    GenMetrics, GenerateRequest, MultimodalEmbedding, MultimodalSpanKey, PromptCachePlan,
};
use xedeek_runtime::telemetry::{global_host_prober, ModelRuntimeInfo};

use crate::causal_target::{
    run_greedy_decode_steps, CachedParityOutput, CausalTarget, CustomSpecOutput, DFlashTargetRef,
    DevSlice, ExpertByteLens, ExpertQuant, ParityOutput, PrefixMatchProbe, PrefixRestore,
    CB_PREFILL_CHUNK_M,
};
use crate::kv::{KV_PAGE_TOKENS, MIN_EXACT_PREFIX_LEN};
use crate::linear_dispatch::LinearWeight;
use crate::lm_head::LmHeadDevice;
use crate::models::causal::run_prefill_chunks;
use crate::moe::{MoePass, PREFILL_CHUNK_M};
use crate::prefix_cache::state_l1::{StateArenaL1Cache, StateL1RestorePlan};
use crate::state::SnapshotMask;
use crate::telemetry::op_profiler::{OpClass, NUM_OP_CLASSES};
use crate::telemetry::step_metrics::{EngineStepTracker, StepEvent};
use crate::EngineError;

use super::ops::dhc_exec::SingleTokenDecodeOpts;
use super::{
    args, AttnResGlobals, AttnResLayerWeights, ChannelMixerWeights, CompiledAttnWindow,
    CompiledDcBoxState, CompiledEngine, CompiledKvStore, CompiledLayerWeights, CompiledProgram,
    DenseMlpWeights, DynamicHcDeviceWeights, GdnSpecRollback, MoeLayerWeights, TokenMixerWeights,
    MLA_KV_BYTES_PER_TOK_LAYER,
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
        * (2 * (u64::from(cfg.head_dim) + 2) + 2 * u64::from(cfg.nemochonk.dsa_idx_head_dim));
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
            TokenMixerWeights::None => {}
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
            TokenMixerWeights::Mamba2(ref m) => {
                b[C::GdnQkvZ as usize] += m.in_proj.vram_bytes();
                b[C::GdnAbConv as usize] += db(&[m.conv_w, m.conv_bias]);
                b[C::GdnRecurrent as usize] += db(&[m.a_neg, m.dt_bias, m.d_skip, m.norm_w]);
                b[C::GdnOut as usize] += m.out_proj.vram_bytes();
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
        let lm_b = if self.is_dhc() {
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
                self.program(),
            )
        });
        let kv_paged_pt = match &self.kv_store {
            CompiledKvStore::Paged(kv) => Some((kv.bytes_per_page() / KV_PAGE_TOKENS) as u64),
            CompiledKvStore::Arena { .. } | CompiledKvStore::Tiered(_) => None,
        };
        let gdn_bytes = self.planes.gdn.or(self.planes.mamba2).and_then(|[c, r]| {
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
        if self.is_dhc() {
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
                let has_sh = matches!(self.layers[l].channel_mixer, ChannelMixerWeights::PackedMoe(ref pm) if pm.shared_expert().is_some());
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
            StateL1RestorePlan::SnapshotRestore { id, .. } => ar.l1_slots[slot].1.get(&id).cloned(),
            _ => None,
        };
        let restore_ms = match (plan, snap.as_deref()) {
            (StateL1RestorePlan::SnapshotRestore { cached_tokens, .. }, Some(bytes)) => {
                let t0 = Instant::now();
                let _ = self.l1_transfer_wrapping(slot, cached_tokens, Some(bytes))?;
                Some(t0.elapsed().as_secs_f64() * 1000.0)
            }
            _ => None,
        };
        let matched = match plan {
            StateL1RestorePlan::ExactGreedy {
                cached_tokens,
                next_token,
            } => Some((cached_tokens, Some(next_token), 0.0)),
            StateL1RestorePlan::LiveAppend { cached_tokens }
            | StateL1RestorePlan::LiveRewind {
                keep_tokens: cached_tokens,
                ..
            } => {
                self.cache.slots[slot].cached_tokens.truncate(cached_tokens);
                Some((cached_tokens, None, 0.0))
            }
            StateL1RestorePlan::SnapshotRestore { cached_tokens, .. } if restore_ms.is_some() => {
                self.cache.slots[slot].cached_tokens = prompt_ids[..cached_tokens].to_vec();
                Some((cached_tokens, None, restore_ms.unwrap_or(0.0)))
            }
            _ => None,
        };
        if let Some((n, tok, ms)) = matched {
            if let Some(ar) = self.attn_res.as_mut() {
                let ev = ar.l1_slots[slot].0.commit_restore(plan);
                StateArenaL1Cache::evict_payloads(&mut ar.l1_slots[slot].1, ev);
            }
            return Ok(Some(
                args!(PrefixRestore; cache_tier: 1, cached_tokens: n, restore_ms: ms, exact_next_token: tok),
            ));
        }
        Ok(None)
    }

    /// Runs 2-tier (L1/L2 NVMe) prefix-cached prefill + greedy decode, returning full FP32 logits.
    pub fn forward_greedy_parity_cached(
        &mut self,
        prompt_ids: &[i32],
        cache_plan: &PromptCachePlan,
        gen_steps: usize,
    ) -> Result<CachedParityOutput, EngineError> {
        let t_pre = Instant::now();
        let (outcome, allow_nvme, off) = if self.prefix_cache.is_some() {
            let (out, allow, lcp) = self.prefix_begin_spec_slot0(prompt_ids, cache_plan, false)?;
            let o = self.prefill_checkpoints_slot0(
                prompt_ids,
                out.cached_tokens,
                lcp,
                cache_plan,
                allow,
            )?;
            (out, allow, o)
        } else {
            self.reset_state()?;
            (crate::prefix_cache::CacheLookupOutcome::default(), false, 0)
        };
        let (first_tok, logits_opt) = self.prefill(&prompt_ids[off..], off, true, true)?;
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        self.save_prefix_slot0(prompt_ids, Some(first_tok), allow_nvme);
        let (generated_ids, decode_ms) =
            run_greedy_decode_steps(prompt_ids.len(), first_tok, gen_steps, |tok, pos| {
                Ok(self.decode_one(tok, pos, false)?.0)
            })?;
        self.finish_prefix_slot0(prompt_ids, &generated_ids, generated_ids.last().copied());
        Ok(CachedParityOutput {
            parity: ParityOutput {
                prefill_last_logits: logits_opt.unwrap_or_default(),
                generated_ids,
                prefill_ms,
                decode_ms,
            },
            cache_tier: outcome.cache_tier,
            cached_tokens: outcome.cached_tokens,
            restore_ms: outcome.restore_ms,
        })
    }

    /// Effective KV cache quantization format (`"Q8_0"`, `"Q4_0"`, or `"K8V4"`).
    #[must_use]
    pub(crate) fn effective_kv_precision(&self) -> &'static str {
        use xedeek_core::quant::kv_q4::KvQuantMode;
        let q = match &self.kv_store {
            CompiledKvStore::Paged(kv) => kv.view().kv_quant(),
            CompiledKvStore::Tiered(tkv) => tkv.kv_quant,
            CompiledKvStore::Arena { kv_quant, .. } => {
                if self.cfg.has_mla() {
                    KvQuantMode::Q8_0
                } else {
                    *kv_quant
                }
            }
        };
        match q {
            KvQuantMode::Q8_0 => "Q8_0",
            KvQuantMode::Q4_0 => "Q4_0",
            KvQuantMode::K8V4 => "K8V4",
        }
    }

    fn flush_moe_hot_order(&mut self) -> Result<(), EngineError> {
        let is_wide = self.is_wide_res();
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
            let (nv, w4, mx) = self
                .layers
                .iter()
                .fold((false, false, false), |(nv, w4, mx), l| {
                    match l.channel_mixer {
                        ChannelMixerWeights::Moe(ref m) => (
                            nv || m.quants.0 == ExpertQuant::Nvfp4G16,
                            w4 || m.quants.0 == ExpertQuant::W4A16G128,
                            mx || m.quants.0 == ExpertQuant::Mxfp8G32,
                        ),
                        _ => (nv, w4, mx),
                    }
                });
            moe_quant = match (nv, mx, w4) {
                (true, true, _) => "mixed_nvfp4_mxfp8",
                (false, true, false) => "mxfp8_g32",
                (true, false, true) => "mixed_nvfp4_w4a16",
                (true, false, false) => "nvfp4_g16",
                _ => "w4a16_g128",
            }
            .into();
        }
        let spec_vram = self
            .spec
            .gdn_rollback
            .as_ref()
            .map_or(0, GdnSpecRollback::vram_bytes);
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
            num_experts: num_experts, moe_quant: moe_quant,
            weight_precision: self.effective_weight_precision.clone(),
            kv_precision: self.effective_kv_precision().to_owned(),
            vram_used_bytes: tot, vram_cap_bytes: cap,
            dflash2_enabled: self.has_mtp())
    }

    fn load_ms(&self) -> f64 {
        self.load_ms
    }
    fn max_batch_size(&self) -> usize {
        self.max_slots
    }
    fn decode_one(
        &mut self,
        tok: i32,
        pos: usize,
        wl: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        if self.is_dhc() {
            self.forward_dhc_single_token_slot(0, tok, pos, SingleTokenDecodeOpts::decode(wl))
        } else {
            self.forward_chunk_slot(0, &[tok], pos, (true, wl, false), MoePass::Decode)
        }
    }
    fn verify_batch_topk64(
        &mut self,
        t: &[i32],
        p: usize,
        a: &[u32],
        c: bool,
        v: &mut [f32],
        i: &mut [i32],
    ) -> Result<u64, EngineError> {
        self.forward_topk64(t, p, MoePass::Verify, a, c, v, i)
    }
    fn commit_verify(&mut self, n: usize) -> Result<(), EngineError> {
        CompiledEngine::commit_verify(self, n)
    }
    fn try_restore_prefix(
        &mut self,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        self.try_restore_prefix_slot(0, prompt_ids, max_restore_tokens, need_logits)
    }
    fn save_prefix_checkpoint(&mut self, tokens: &[i32]) -> Result<(), EngineError> {
        self.save_prefix_checkpoint_slot(0, tokens)
    }
    fn profile_decode_ops(
        &mut self,
        prompt_ids: &[i32],
        batch_m: usize,
        warmup_steps: usize,
        measure_steps: usize,
        measured_d2d_bw_gb_s: f64,
    ) -> Result<Option<crate::telemetry::op_profiler::OpProfileReport>, EngineError> {
        if batch_m > 1 && self.is_dhc() {
            let mut vws = super::ops::mtp_verify::VerifyWorkspace::new();
            vws.ensure_allocated(self)?;
            let rep = crate::causal_target::profile_causal_target_ops_with(
                self,
                &mut vws,
                prompt_ids,
                batch_m,
                warmup_steps,
                measure_steps,
                measured_d2d_bw_gb_s,
                |t| &mut t.runtime,
                Self::compute_op_bytes_per_tok,
                |t, ws, b, p, v, i| {
                    t.verify_batch_core(ws, b, p, crate::lm_head::BatchLmOut::TopK64(v, i))
                },
                Self::verify_commit,
            )?;
            self.runtime.compute()?.synchronize()?;
            return Ok(Some(rep));
        }
        if batch_m > 1 && self.is_wide_res() {
            return crate::causal_target::profile_causal_target_ops_with(
                self,
                &mut (),
                prompt_ids,
                batch_m,
                warmup_steps,
                measure_steps,
                measured_d2d_bw_gb_s,
                |t| &mut t.runtime,
                Self::compute_op_bytes_per_tok,
                |t, (), b, p, v, i| t.forward_wide_verify_topk64(b, p, v, i),
                |_t, (), _m| Ok(()),
            )
            .map(Some);
        }
        crate::causal_target::profile_causal_target_ops(
            self,
            prompt_ids,
            batch_m,
            warmup_steps,
            measure_steps,
            measured_d2d_bw_gb_s,
            |t| &mut t.runtime,
            Self::compute_op_bytes_per_tok,
        )
        .map(Some)
    }

    fn prefill(
        &mut self,
        prompt_ids: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        if self.is_dhc() {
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

    fn prefill_chunk_slot_masked_topk64(
        &mut self,
        slot: usize,
        chunk_ids: &[i32],
        pos_start: usize,
        prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<bool, EngineError> {
        self.run_with_step_delta(&[slot], false, 0, |e| {
            e.forward_chunk_slot_masked_topk64(
                slot,
                chunk_ids,
                pos_start,
                prepare_mask,
                out_topk_vals,
                out_topk_ids,
            )
        })?;
        Ok(true)
    }

    fn decode_one_masked_topk64(
        &mut self,
        tok: i32,
        pos: usize,
        prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<bool, EngineError> {
        self.run_with_step_delta(&[0], false, 0, |e| {
            e.forward_single_decode_masked_topk64(
                tok,
                pos,
                prepare_mask,
                out_topk_vals,
                out_topk_ids,
            )
        })?;
        Ok(true)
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

    fn decode_batch_topk64_masked(
        &mut self,
        slots: &[usize],
        tokens: &[i32],
        positions: &[usize],
        prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        self.run_with_step_delta(slots, false, 0, |e| {
            e.forward_batch_decode_masked(
                slots,
                tokens,
                positions,
                prepare_mask,
                out_topk_vals,
                out_topk_ids,
            )
        })
    }

    fn try_restore_prefix_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        max_t: usize,
        need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        self.try_restore_prefix_slot_with_spans(slot, prompt_ids, &[], max_t, need_logits, true)
    }

    fn save_prefix_checkpoint_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
    ) -> Result<(), EngineError> {
        self.save_prefix_checkpoint_slot_with_spans(
            slot,
            tokens,
            &[],
            None,
            &PromptCachePlan::default(),
        )
    }

    fn can_fit_slot(&self, slot: usize, total_tokens: usize) -> bool {
        self.can_fit_radix_slot(slot, total_tokens)
    }

    fn can_fit_request_slot(
        &self,
        slot: usize,
        prompt_ids: &[i32],
        multimodal_spans: &[MultimodalSpanKey],
    ) -> bool {
        self.can_fit_radix_request_slot(slot, prompt_ids, multimodal_spans)
    }

    fn align_radix_checkpoint(&self, cp: usize, prompt_len: usize) -> usize {
        self.prefill_plan.checkpoint(cp, prompt_len)
    }

    fn try_share_radix_prefix_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        multimodal_spans: &[MultimodalSpanKey],
        need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        self.run_with_step_delta(&[slot], true, 0, |e| {
            if slot >= e.max_slots {
                return Err(EngineError::Runtime(format!("slot {slot} out of bounds")));
            }
            e.try_restore_radix_slot(
                slot,
                prompt_ids,
                multimodal_spans,
                prompt_ids.len(),
                need_logits,
            )
        })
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
        self.spec.mtp.is_some()
    }

    fn supports_constrained_custom_speculative(&self) -> bool {
        self.has_mtp()
    }

    fn generate_custom_speculative(
        &mut self,
        req: &GenerateRequest,
        max_gen: usize,
        on_batch: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<Option<CustomSpecOutput>, EngineError> {
        self.generate_custom_speculative_constrained(req, max_gen, None, on_batch)
    }

    fn generate_custom_speculative_constrained(
        &mut self,
        req: &GenerateRequest,
        max_gen: usize,
        mask: Option<xedeek_runtime::sampler::StructuredOutputMask>,
        on_batch: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<Option<CustomSpecOutput>, EngineError> {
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
        let mut out = self.generate_spec_mtp_constrained(req, max_gen, mask, on_batch)?;
        if nvme.cached_tokens > 0 {
            out.cache_tier = 2;
            out.restore_ms += nvme.restore_ms;
        }
        let _ = self.save_wide_nvme_prefix(&req.prompt_ids, true);
        Ok(Some(out))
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
        self.clear_radix_prefix();
        self.cache.slots.iter_mut().for_each(|s| {
            s.cached_tokens.clear();
            s.multimodal_spans.clear();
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

    fn prefix_cache_probe(&self) -> Option<Arc<dyn PrefixMatchProbe>> {
        CompiledEngine::prefix_cache_probe(self).map(|p| p as Arc<dyn PrefixMatchProbe>)
    }

    fn max_prefill_chunk_m(&self) -> usize {
        if self.is_dhc() {
            self.prefill_plan.chunk_size()
        } else {
            CB_PREFILL_CHUNK_M
        }
    }

    fn idle_prefill_chunk_m(&self) -> usize {
        if self.is_dhc() {
            PREFILL_CHUNK_M
        } else {
            CB_PREFILL_CHUNK_M
        }
    }

    fn save_mid_prefill_checkpoints(&self) -> bool {
        !self.is_dhc()
    }

    fn prefill_checkpoints(
        &self,
        prompt_ids: &[i32],
        cached_tokens: usize,
        multimodal_spans: &[MultimodalSpanKey],
        plan: &PromptCachePlan,
    ) -> Option<Vec<usize>> {
        let pc = self.prefix_cache.as_ref()?;
        let allow_nvme = pc.effective_allow_nvme(plan);
        let prior_lcp = pc.best_recent_lcp(prompt_ids, multimodal_spans);
        Some(self.prefill_plan.checkpoints(
            prompt_ids.len(),
            cached_tokens,
            prior_lcp,
            plan,
            allow_nvme,
        ))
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
            if slot >= e.max_slots {
                return Err(EngineError::Runtime(format!("slot {slot} out of bounds")));
            }
            if e.is_wide_res() {
                let (l1_best, cap) = (
                    e.wide_l1_restorable_len(prompt_ids, max_restore_tokens),
                    max_restore_tokens.min(prompt_ids.len().saturating_sub(1)),
                );
                if e.cache.nvme_cache.enabled() && cap >= MIN_EXACT_PREFIX_LEN && l1_best < cap {
                    let r = e.try_restore_wide_nvme_prefix(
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
                return e.try_restore_wide_l1_prefix(prompt_ids, max_restore_tokens);
            }
            if let Some(hit) =
                e.try_restore_attnres_l1(slot, prompt_ids, max_restore_tokens, need_logits)?
            {
                return Ok(hit);
            }
            let capped = &prompt_ids[..max_restore_tokens.min(prompt_ids.len())];
            let allow_l1_eff = allow_l1 && e.attn_res.is_none();
            let radix_len = e.peek_radix_match_len(capped, multimodal_spans, need_logits);
            let prefer_radix = radix_len > 0 && {
                let longer_nvme = e.prefix_cache.as_ref().is_some_and(|pc| {
                    pc.has_longer_nvme(
                        e.prefill_plan,
                        capped,
                        multimodal_spans,
                        need_logits,
                        radix_len,
                    )
                });
                let longer_slot0_l1 = allow_l1_eff
                    && slot == 0
                    && e.prefix_cache.as_ref().is_some_and(|pc| {
                        pc.l1_match_len(
                            e.prefill_plan,
                            capped,
                            multimodal_spans,
                            need_logits,
                            |res, keep| e.state_arena.can_rewind_in_place(keep, res),
                        ) > radix_len
                    });
                !longer_nvme && !longer_slot0_l1
            };
            if prefer_radix {
                if allow_l1_eff && slot == 0 {
                    e.invalidate_l1();
                }
                return e.try_restore_radix_slot(
                    slot,
                    capped,
                    multimodal_spans,
                    capped.len(),
                    need_logits,
                );
            }
            let restore = e
                .with_prefix_cache(|e, pc| {
                    pc.lookup_and_restore_slot(
                        e,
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
                if let Some(ar) = e.attn_res.as_mut() {
                    ar.l1_slots[slot]
                        .0
                        .record_prefill(0, &restored, restore.exact_next_token);
                }
                (
                    e.cache.slots[slot].cached_tokens,
                    e.cache.slots[slot].multimodal_spans,
                    e.cache.slots[slot].kv_high_water,
                ) = (restored, multimodal_spans.to_vec(), restore.cached_tokens);
                e.publish_slot_radix_pages(slot);
            }
            Ok(restore)
        })
    }

    fn save_prefix_checkpoint_slot_with_spans(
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
        if self.is_wide_res() {
            self.save_wide_l1_checkpoint(tokens)?;
            return self.save_wide_nvme_prefix(tokens, false);
        }
        if let Some(ar) = self.attn_res.as_mut() {
            let fp = ar.fingerprint(&self.model_name, &self.cfg, self.max_ctx);
            let ev = ar.l1_slots[slot].0.sync_fingerprint(fp);
            StateArenaL1Cache::evict_payloads(&mut ar.l1_slots[slot].1, ev);
            if let Some((new_id, ev)) = ar.l1_slots[slot].0.reserve_snapshot(tokens, false) {
                StateArenaL1Cache::evict_payloads(&mut ar.l1_slots[slot].1, ev);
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
        let _ = self.save_slot_radix_checkpoint(slot, tokens, multimodal_spans, next_tok);
        let sys_len = cache_plan.sys_prefix_len;
        self.with_prefix_cache(|e, pc| {
            let allow_nvme = pc.effective_allow_nvme(cache_plan);
            if sys_len > 0 && tokens.len() == sys_len {
                pc.pin_root_prefix(tokens, multimodal_spans);
            }
            pc.save_checkpoint_slot(e, slot, tokens, multimodal_spans, next_tok, allow_nvme)
        })
        .transpose()?;
        Ok(())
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

    fn record_recent_prompt(&mut self, prompt_ids: &[i32], multimodal_spans: &[MultimodalSpanKey]) {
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
        if !self.is_dhc() {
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
        if self.step_bytes.is_some() {
            let (res, l0, ple) = self.step_counters();
            self.step_tracker.start_live_window(res, l0, ple, None);
        }
    }
    fn finish_request_metrics(&mut self, metrics: &mut GenMetrics, prompt_len: usize) {
        if self.step_bytes.is_some() {
            let prompt_new = prompt_len.saturating_sub(metrics.cached_tokens.max(0) as usize);
            let mut tracker = std::mem::take(&mut self.step_tracker);
            self.finish_tracker_into_metrics(&mut tracker, metrics, prompt_new);
            self.step_tracker = tracker;
        }
        self.maybe_checkpoint_hot_order();
    }
    fn on_prefill_done(&mut self, cached: usize, new_toks: usize) {
        if let Some(sb) = self.step_bytes.as_ref() {
            self.step_tracker
                .record(StepEvent::PrefillUntracked(sb, cached, new_toks));
        }
    }
    fn on_first_token(&mut self) {
        self.step_tracker.record(StepEvent::FirstToken);
    }
    fn on_step_emitted(&mut self) {
        self.step_tracker.record(StepEvent::StepEmitted);
    }
    fn begin_slot_metrics(&mut self, slot: usize) {
        if self.step_bytes.is_some() {
            self.batch_proc_cursor.get_or_insert_with(|| {
                (
                    Instant::now(),
                    global_host_prober().snapshot_request_cached(Duration::ZERO),
                )
            });
            if let Some(e) = self.slot_trackers.get_mut(slot) {
                *e = Some(EngineStepTracker::default());
            }
        }
    }
    fn mark_slot_first_token(&mut self, slot: usize, cached: usize, new_toks: usize) {
        if let (Some(sb), Some(tr)) = (
            self.step_bytes.as_ref(),
            self.slot_trackers.get_mut(slot).and_then(Option::as_mut),
        ) {
            tr.record(StepEvent::PrefillUntracked(sb, cached, new_toks));
            tr.record(StepEvent::FirstToken);
        }
    }
    fn mark_slot_step_emitted(&mut self, slot: usize) {
        if let Some(tr) = self.slot_trackers.get_mut(slot).and_then(Option::as_mut) {
            tr.record(StepEvent::StepEmitted);
        }
    }
    fn finish_slot_metrics(
        &mut self,
        slot: usize,
        metrics: &mut GenMetrics,
        prompt_new_tokens: usize,
    ) {
        if self.step_bytes.is_none() {
            return;
        }
        let active = self.slot_trackers.iter().filter(|t| t.is_some()).count();
        if self
            .slot_trackers
            .get(slot)
            .and_then(Option::as_ref)
            .is_some_and(|tr| !tr.has_proc_sample() || active == 1)
        {
            let _ = self.flush_batch_proc_across_active();
        }
        if let Some(mut tr) = self.slot_trackers.get_mut(slot).and_then(Option::take) {
            self.finish_tracker_into_metrics(&mut tr, metrics, prompt_new_tokens);
        }
        self.clear_proc_cursor_if_idle();
    }
    fn discard_slot_metrics(&mut self, slot: usize) {
        if let Some(entry) = self.slot_trackers.get_mut(slot) {
            *entry = None;
        }
        self.clear_proc_cursor_if_idle();
    }
    fn on_batch_step_done(&mut self) {
        self.maybe_checkpoint_hot_order();
    }
}

impl Drop for CompiledEngine {
    fn drop(&mut self) {
        if let Some(pc) = self.prefix_cache.as_mut() {
            let _ = pc.await_pending_snapshot();
        }
        let _ = self.flush_moe_hot_order();
        self.cache.nvme_cache.flush();
    }
}

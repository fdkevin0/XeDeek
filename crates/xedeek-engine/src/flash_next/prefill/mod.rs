//! Chunked (`m <= 512`) and Layer-by-Layer (`win_m <= 4096`) prefill pipeline with
//! XMX/DPAS attention, GDN chunked WY-form, and heterogeneous PCIe + CPU cold MoE overlap.

pub(crate) mod moe;
mod waves;

use xedeek_l0::{DeviceArena, Event, ImmediateList, PinnedHostBuffer};

use crate::flash_next::decode::{
    attn_hc_fuse_params, dispatch_gqa_decode_256, forward_single_token_slot, run_dense_qsa_kvwrite,
    run_gdn_layer_contiguous, run_layer_attn_norm, run_layer_post_attn, run_ple_at_layer_slot,
    run_qsa_qkv_proj, GdnRecurrentMode,
};
use crate::flash_next::kernels::{
    gqa_prefill_256, qsa_indexer_prep_qk, qsa_indexer_score_topk, QsaIndexerLaunchParams,
};
use crate::flash_next::loader::experts::apply_prompt_hot_fill;
use crate::flash_next::model_types::{DevSlice, LoadedModel};
use crate::flash_next::moe_packs::{MoeMetaMut, MAX_ROUTED_EXPERTS_CAP};
use crate::flash_next::prefill::moe::run_moe_prefill;
use crate::flash_next::prep::budget::{MAX_VERIFY_M, PREFILL_CHUNK_M};
use crate::flash_next::runtime_ops::{
    ensure_kv_backing_for_range_slot, kv_backing_addrs, stage_token_embeddings,
};
use crate::flash_next::runtime_ple_lm::{
    begin_ple_prefetch_slot, run_last_token_lm_head, stage_ple_host_slot,
};
use crate::flash_next::sparse_qsa::{
    run_host_sparse_qsa_rows, run_sparse_qsa_row_slot, sparse_budget_for,
    stage_host_sparse_kv_layer_slot,
};
use crate::flash_next::verify::target_verify::run_target_qsa;
use crate::flash_next::verify::verify_ws::MAX_FUSED_VERIFY_M;
use crate::kv::KV_PAGE_TOKENS;
use crate::EngineError;

const NO_WAIT: &[&Event] = &[];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrefillPlan {
    Chunked(usize),
    /// Use decode reductions in the unfinished KV page, including after a cache hit.
    PageTail,
}

impl PrefillPlan {
    pub(crate) const fn chunk_size(self) -> usize {
        match self {
            Self::Chunked(n) => n,
            Self::PageTail => PREFILL_CHUNK_M,
        }
    }

    fn is_target_tile(self, m: usize) -> bool {
        self == Self::PageTail && m <= MAX_FUSED_VERIFY_M
    }

    pub(crate) const fn wide_end(self, len: usize) -> Option<usize> {
        match self {
            Self::PageTail => Some(len / KV_PAGE_TOKENS * KV_PAGE_TOKENS),
            Self::Chunked(_) => None,
        }
    }
}

/// Returns whether prefill should use Layer-by-Layer (`LBL`) MoE coalescing for the
/// remaining segment. Full-resident models skip LBL because chunked prefill already runs 100% on GPU.
#[must_use]
pub(crate) const fn should_use_lbl_window(
    seg_rem: usize,
    chunk_cap: usize,
    max_lbl_w: usize,
    all_layers_resident: bool,
) -> bool {
    !all_layers_resident && seg_rem > PREFILL_CHUNK_M && max_lbl_w > chunk_cap
}

pub(super) fn h2d_slice(
    a: &mut DeviceArena,
    l: &mut ImmediateList,
    d: DevSlice,
    s: &PinnedHostBuffer,
    o: usize,
    n: usize,
) -> Result<(), EngineError> {
    Ok(d.copy_h2d(a, l, s, o, n, None, NO_WAIT)?)
}

pub(super) fn d2h_slice(
    a: &DeviceArena,
    l: &mut ImmediateList,
    s: DevSlice,
    d: &mut PinnedHostBuffer,
    o: usize,
    n: usize,
) -> Result<(), EngineError> {
    Ok(s.copy_d2h(a, l, d, o, n, None, NO_WAIT)?)
}

pub(super) fn record_meta_pair(m: &mut MoeMetaMut<'_>, g: usize, tok: usize, pid: i32, wt: f32) {
    (m.group_tok_ids[g], m.group_pair_ids[g], m.group_tok_wts[g]) = (tok as i32, pid, wt);
    let th = m.tok_hot_cnt[tok] as usize;
    m.tok_hot_pair_ids[tok * MAX_ROUTED_EXPERTS_CAP + th] = pid;
    m.tok_hot_cnt[tok] = (th + 1) as i32;
}

/// Stages CPU cold-expert output into `ws.y_cpu` or `ws.moe_out`, optionally zeroing `ws.moe_out`.
pub(super) fn stage_cpu_moe_residual(
    model: &mut LoadedModel,
    ext_ycpu: Option<&PinnedHostBuffer>,
    off: usize,
    len: usize,
    has_cpu: bool,
    gpu_wrote: bool,
    zero_if_empty: bool,
) -> Result<(bool, bool), EngineError> {
    let (a, l, ws) = (
        &mut model.workspace_arena,
        model.runtime.compute()?,
        model.ws,
    );
    if has_cpu {
        let dst = if gpu_wrote { ws.y_cpu } else { ws.moe_out };
        let src = ext_ycpu.unwrap_or(&model.h_y_cpu);
        h2d_slice(a, l, dst, src, off, len)?;
        return Ok((true, gpu_wrote));
    }
    if !gpu_wrote && zero_if_empty {
        let d = ws.moe_out;
        let sl = a.slab_mut(d.alloc.slab_idx)?;
        l.fill_zero_at(sl, d.alloc.offset + d.inner_off, len, None, NO_WAIT)?;
        return Ok((true, false));
    }
    Ok((gpu_wrote, false))
}

pub(super) fn advance_tok_hist(model: &mut LoadedModel, slot: usize, toks: &[i32]) {
    model.advance_tok_hist_slot(slot, toks);
}

fn vram_cap_split(model: &LoadedModel, slot: usize, pos: usize, len: usize) -> Option<usize> {
    let cap = model.qsa_vram_cap_tokens;
    (model.host_sparse_kv_slot(slot).is_some_and(|h| !h.migrated) && pos < cap && pos + len > cap)
        .then(|| cap - pos)
}

/// Prefills `token_ids` starting at logical position `pos_start`.
/// Only models that dispatch cold experts on the CPU use layer-by-layer coalescing.
pub fn prefill_tokens(
    model: &mut LoadedModel,
    token_ids: &[i32],
    pos_start: usize,
    compute_logits: bool,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    prefill_with_hc(
        model,
        token_ids,
        pos_start,
        compute_logits,
        want_logits,
        |_, _, _| Ok(()),
    )
}

/// Expose each chunk's final HC rows before the next chunk reuses them.
pub(crate) fn prefill_with_hc(
    model: &mut LoadedModel,
    token_ids: &[i32],
    pos_start: usize,
    compute_logits: bool,
    want_logits: bool,
    mut on_hc: impl FnMut(&mut LoadedModel, usize, &[i32]) -> Result<(), EngineError>,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    if token_ids.is_empty() {
        return Err(EngineError::Runtime(
            "prefill_tokens requires non-empty prompt".into(),
        ));
    }
    let chunk_cap = model.prefill_plan.chunk_size();
    let num_e = model.config.num_experts as usize;
    // The GPU can read indirect slots directly. LBL only amortizes CPU cold dispatches.
    let gpu_only =
        model.has_indirect_experts() || model.layer_hot_caps.iter().all(|&c| (c as usize) >= num_e);
    let max_lbl = if gpu_only {
        0
    } else {
        moe::max_lbl_window_tokens(model)
    };
    // The open page can include tokens generated by an earlier request.
    let wide_end = model.prefill_plan.wide_end(pos_start + token_ids.len());
    let (mut off, mut last_out) = (0usize, (0i32, None));

    while off < token_ids.len() {
        let cur_pos = pos_start + off;
        let rem = token_ids.len() - off;
        let seg_rem = vram_cap_split(model, 0, cur_pos, rem).unwrap_or(rem);
        let use_lbl = should_use_lbl_window(seg_rem, chunk_cap, max_lbl, gpu_only);
        let take = seg_rem.min(match wide_end {
            Some(end) if cur_pos >= end => MAX_FUSED_VERIFY_M,
            Some(end) => chunk_cap.min(end - cur_pos),
            None if use_lbl => max_lbl,
            None => chunk_cap,
        });
        let is_last = off + take == token_ids.len();
        let (comp, want) = (is_last && compute_logits, is_last && want_logits);
        let chunk = &token_ids[off..off + take];
        last_out = if use_lbl {
            moe::run_lbl_window(model, chunk, cur_pos, comp, want, &mut on_hc)?
        } else {
            let output = prefill_chunk_slot(model, 0, chunk, cur_pos, comp, want)?;
            on_hc(model, cur_pos, chunk)?;
            output
        };
        off += take;
    }
    if compute_logits {
        apply_prompt_hot_fill(model, false, pos_start + token_ids.len())?;
    }
    Ok(last_out)
}

fn run_prefill_chunk_slot(
    model: &mut LoadedModel,
    slot: usize,
    toks: &[i32],
    pos_start: usize,
    compute_logits: bool,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    let m = toks.len();
    ensure_kv_backing_for_range_slot(model, slot, pos_start, m)?;
    let hidden = model.config.hidden_size as usize;
    let vmax = model.config.vocab_size.saturating_sub(1) as i32;
    let clamped: Vec<i32> = toks.iter().map(|&t| t.clamp(0, vmax)).collect();
    stage_token_embeddings(model, &clamped, pos_start)?;

    let (nl, ple_l, ple_ov) = (
        model.layers.len(),
        model.config.ple_layer as usize,
        model.ple_overlap_active(),
    );
    if model.ple.is_real() {
        begin_ple_prefetch_slot(model, slot, &clamped, pos_start)?;
    }
    for l in 0..nl {
        let pre = ple_ov && l == ple_l;
        run_layer_pre_moe_slot(model, slot, l, &clamped, pos_start, false, pre)?;
        if model.prefill_plan.is_target_tile(m) {
            model.with_batch_scratch(|model, scratch| {
                scratch.run_target_moe(model, l, m, &mut false, None)
            })?;
        } else {
            run_moe_prefill(model, l, m)?;
        }
        if l == 0 && ple_ov {
            stage_ple_host_slot(model, slot, &clamped, pos_start)?;
        }
    }
    advance_tok_hist(model, slot, &clamped);
    if !compute_logits {
        model.runtime.compute()?.synchronize()?;
        return Ok((0, None));
    }
    let last_hc = model.ws.x_hc.offset_bytes((m - 1) * 8 * hidden);
    run_last_token_lm_head(model, last_hc, want_logits)
}

/// Prefills a single chunk (`1 <= toks.len() <= model.prefill_plan.chunk_size()`)
/// into `slot` starting at `pos_start`.
pub fn prefill_chunk_slot(
    model: &mut LoadedModel,
    slot: usize,
    toks: &[i32],
    pos_start: usize,
    compute_logits: bool,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    let max_c = model.prefill_plan.chunk_size();
    if toks.is_empty() || toks.len() > max_c || slot >= model.max_batch_size {
        return Err(EngineError::Runtime(format!(
            "prefill_chunk_slot invalid args: len={} (1..={max_c}), slot={slot} (<{})",
            toks.len(),
            model.max_batch_size
        )));
    }
    let (comp, want) = (compute_logits, want_logits);
    if toks.len() == 1 {
        let t0 = toks[0];
        return forward_single_token_slot(model, slot, t0, pos_start, comp, want, false, true);
    }
    if let Some(first) = vram_cap_split(model, slot, pos_start, toks.len()) {
        prefill_chunk_slot(model, slot, &toks[..first], pos_start, false, false)?;
        let (rest, next_pos) = (&toks[first..], pos_start + first);
        return prefill_chunk_slot(model, slot, rest, next_pos, comp, want);
    }
    run_prefill_chunk_slot(model, slot, toks, pos_start, comp, want)
}

fn launch_gqa(
    model: &mut LoadedModel,
    kv: (u64, u64, u64, u64, u64),
    has_gate: bool,
    m: i32,
    n_base: i32,
) -> Result<(), EngineError> {
    let (ws, cfg, (kp, ks, vp, vs, pt)) = (model.ws, &model.config, kv);
    let (qr, ao, gate, gt) = (
        ws.q_rot.addr,
        ws.attn_out.addr,
        has_gate.then_some(ws.attn_gate.addr),
        cfg.attn_gate_type,
    );
    if m > 8 {
        let (nh, nkv) = (
            cfg.num_attention_heads as i32,
            cfg.num_key_value_heads as i32,
        );
        let (cat, list) = (&model.catalog, model.runtime.compute()?);
        gqa_prefill_256(
            cat, list, qr, gate, kp, ks, vp, vs, pt, ao, m, n_base, nh, nkv, gt,
        )?;
        return Ok(());
    }
    let kv_bufs = xedeek_l0::PagedKvBufs {
        k_pages: kp,
        k_scales: ks,
        v_pages: vp,
        v_scales: vs,
        page_table: pt,
    };
    dispatch_gqa_decode_256(model, kv_bufs, qr, gate, ao, m, n_base, gt, false)
}

/// Runs pre-MoE layer compute (`PLE -> DHC/HC -> GDN/QSA -> attn inject -> MLP norm`) into `ws.norm`.
pub(super) fn run_layer_pre_moe(
    model: &mut LoadedModel,
    l: usize,
    clamped: &[i32],
    pos_start: usize,
    advance_ple_hist: bool,
) -> Result<(), EngineError> {
    run_layer_pre_moe_slot(model, 0, l, clamped, pos_start, advance_ple_hist, false)
}

fn run_layer_pre_moe_slot(
    model: &mut LoadedModel,
    slot: usize,
    l: usize,
    clamped: &[i32],
    pos_start: usize,
    advance_ple_hist: bool,
    ple_pre_staged: bool,
) -> Result<(), EngineError> {
    let (m, m_i, pos_i) = (clamped.len(), clamped.len() as i32, pos_start as i32);
    let layers = std::sync::Arc::clone(&model.layers);
    let dl = &layers[l];
    let is_ple = l == model.config.ple_layer as usize;

    run_ple_at_layer_slot(model, slot, dl, l, clamped, pos_start, ple_pre_staged)?;
    run_layer_attn_norm(model, dl, m)?;
    if advance_ple_hist && is_ple {
        advance_tok_hist(model, slot, clamped);
    }

    let ws = model.ws;
    let target_tile = model.prefill_plan.is_target_tile(m);
    let fuse_hc = attn_hc_fuse_params(model, dl, target_tile);
    if dl.is_gdn {
        let (conv_s, rec_s) = (
            model.layer_gdn_conv_slot(l, slot).addr,
            model.layer_gdn_rec_addr(l, slot),
        );
        let rec_mode = if m > 1 && !target_tile {
            GdnRecurrentMode::Chunked
        } else {
            GdnRecurrentMode::Standard
        };
        run_gdn_layer_contiguous(
            model,
            dl,
            ws.gdn_qkv.addr,
            ws.gdn_a.addr,
            ws.gdn_b.addr,
            conv_s,
            rec_s,
            m_i,
            pos_i,
            target_tile,
            rec_mode,
            fuse_hc,
        )?;
    } else if target_tile {
        run_target_qsa(model, dl, ws.qsa_idx_qk_f16.addr, m, pos_start, 0, fuse_hc)?;
    } else {
        let (has_g, has_ix) = run_qsa_qkv_proj(model, dl, ws.qsa_idx_qk_f16.addr, m_i, true)?;
        let cfg = &model.config;
        let (q_d, kv_d) = (
            cfg.q_dim() as i32,
            (cfg.qkv_dim() as i32 - cfg.q_dim() as i32) / 2,
        );
        let (gt, eps) = (cfg.attn_gate_type, cfg.rms_norm_eps);
        let idx_d = ((cfg.qsa_indexer_heads + 1) * cfg.qsa_indexer_head_dim) as i32;
        let (k_idx, pt_vram) = (
            model.layer_qsa_k_idx_slot(l, slot),
            model.kv_page_table_addr(slot),
        );
        let q_idx = dl.qsa_idx as usize;
        let kv_l = &model.kv_layers[q_idx];
        let vram_kv = (
            kv_l.k_pages.device_addr(),
            kv_l.k_scales.device_addr(),
            kv_l.v_pages.device_addr(),
            kv_l.v_scales.device_addr(),
            pt_vram,
        );
        if model
            .host_sparse_kv_slot(slot)
            .is_some_and(|hs| hs.migrated)
        {
            if m > MAX_VERIFY_M {
                let pt_b = if slot == 0 {
                    &model.d_kv_page_table
                } else {
                    &model.extra_kv_page_tables[slot - 1]
                };
                let hs = model.host_sparse_kv_slot(slot);
                let (kp, ks, vp, vs, pt) = kv_backing_addrs(hs, &model.kv_layers, pt_b, q_idx);
                let (rc, rs) = model.rope_addrs();
                let (nh, nkv) = (
                    model.config.num_attention_heads as i32,
                    model.config.num_key_value_heads as i32,
                );
                let list = model.runtime.compute()?;
                xedeek_l0::AttnKernels::new(&model.catalog).qknorm_prope_kvwrite(
                    list,
                    &xedeek_l0::QknormPropeKvwriteArgs {
                        qkv: ws.qkv.addr,
                        q_norm: dl.q_norm.opt_addr(),
                        k_norm: dl.k_norm.opt_addr(),
                        rope_cos: rc,
                        rope_sin: rs,
                        q_out: ws.q_rot.addr,
                        kv: xedeek_l0::PagedKvBufs {
                            k_pages: kp,
                            k_scales: ks,
                            v_pages: vp,
                            v_scales: vs,
                            page_table: pt,
                        },
                        m: m_i,
                        pos_start_imm: pos_i,
                        pos_start_dev: None,
                        n_heads: nh,
                        n_kv_heads: nkv,
                        eps,
                    },
                    None,
                    NO_WAIT,
                )?;
                if has_ix {
                    let (budget, comp) = (
                        sparse_budget_for(model) as i32,
                        model.config.qsa_compress as i32,
                    );
                    let (cat, list) = (&model.catalog, model.runtime.compute()?);
                    let (ix, iqn, ikn) = (
                        ws.qsa_idx_qk_f16.addr,
                        dl.idx_q_norm.opt_addr(),
                        dl.idx_k_norm.opt_addr(),
                    );
                    let (qi_o, ki_o) = (Some(ws.qsa_q_idx.addr), k_idx.opt_addr());
                    qsa_indexer_prep_qk(
                        cat, list, ix, iqn, ikn, qi_o, ki_o, m_i, pos_i, None, comp, eps,
                    )?;
                    let lp = QsaIndexerLaunchParams {
                        compress: comp,
                        budget,
                        kv_len: (pos_start + m) as i32,
                        ..Default::default()
                    };
                    let (qi, ki, wt) = (ws.qsa_q_idx.addr, k_idx.addr, dl.idx_wt.opt_addr());
                    let (sc, id, cnt) = (
                        ws.qsa_scores.addr,
                        ws.qsa_indices.addr,
                        Some(ws.qsa_count.addr),
                    );
                    qsa_indexer_score_topk(cat, list, qi, ki, wt, sc, id, cnt, lp, None)?;
                }
                let n_base =
                    stage_host_sparse_kv_layer_slot(model, slot, q_idx, pos_start, m, has_ix)?;
                launch_gqa(model, vram_kv, has_g, m_i, n_base as i32)?;
            } else if slot == 0 && model.kv_pool.is_none() {
                run_host_sparse_qsa_rows(model, dl, ws.qsa_idx_qk_f16.addr, pos_start, m, 0)?;
            } else {
                let (qkv_u, q_u, ix_u) = (
                    (q_d + 2 * kv_d) as usize * 2,
                    q_d as usize * 2,
                    idx_d as usize * 2,
                );
                for ti in 0..m {
                    let g_a = has_g.then_some(ws.attn_gate.offset_bytes(ti * q_u).addr);
                    let (qkv_a, qr_a, ao_a, ix_a, p) = (
                        ws.qkv.offset_bytes(ti * qkv_u).addr,
                        ws.q_rot.offset_bytes(ti * q_u).addr,
                        ws.attn_out.offset_bytes(ti * q_u).addr,
                        ws.qsa_idx_qk_f16.offset_bytes(ti * ix_u).addr,
                        pos_start + ti,
                    );
                    run_sparse_qsa_row_slot(
                        model, slot, dl, qkv_a, qr_a, g_a, ao_a, ix_a, k_idx, p, gt, true,
                    )?;
                }
            }
        } else {
            run_dense_qsa_kvwrite(
                model,
                dl,
                ws.qkv.addr,
                ws.q_rot.addr,
                ws.qsa_idx_qk_f16.addr,
                k_idx,
                pt_vram,
                m_i,
                pos_i,
                has_ix,
                sparse_budget_for(model),
            )?;
            launch_gqa(model, vram_kv, has_g, m_i, pos_i)?;
        }
        let (cat, list) = (&model.catalog, model.runtime.compute()?);
        dl.o_proj
            .linear_f16(cat, list, ws.attn_out.addr, ws.attn_proj.addr, m_i)?;
    }

    run_layer_post_attn(model, dl, m, fuse_hc.0)
}

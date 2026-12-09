//! Chunked (`m <= 512`) and Layer-by-Layer (`win_m <= 4096`) prefill pipeline with
//! XMX/DPAS attention, GDN chunked WY-form, and heterogeneous PCIe + CPU cold MoE overlap.

pub(crate) mod moe;
mod waves;

use xedeek_l0::{AttnGateType, DeviceArena, Event, ImmediateList, PinnedHostBuffer};

use crate::flash_next::decode::{forward_single_token, forward_single_token_slot};
use crate::flash_next::kernels::{
    dispatch_gdn_qkv_z, dispatch_qsa_qkv_gate_idx_arena, gdn_ab_proj_f16, gdn_chunked_prefill,
    gqa_prefill_256, hc_block_inject, hc_dual_block_inject_with_residual, hc_input_mix,
    qsa_indexer_prep_qk, qsa_indexer_score_topk, QsaIndexerLaunchParams,
};
use crate::flash_next::loader::experts::apply_prompt_hot_fill;
use crate::flash_next::model_types::{
    DevSlice, DynamicHcDeviceWeights, LayerDeviceWeights, LoadedModel,
};
use crate::flash_next::moe_packs::{MoeMetaMut, MAX_ROUTED_EXPERTS_CAP};
use crate::flash_next::prefill::moe::run_moe_prefill;
use crate::flash_next::prep::budget::{MAX_VERIFY_M, PREFILL_CHUNK_M};
use crate::flash_next::runtime_ops::{
    ensure_kv_backing_for_range_slot, kv_backing_addrs, run_dynamic_hc_input,
    stage_token_embeddings,
};
use crate::flash_next::runtime_ple_lm::{
    begin_ple_prefetch_slot, launch_ple_gpu_slot, run_last_token_lm_head, run_ple_step_slot,
    stage_ple_host_slot,
};
use crate::flash_next::sparse_qsa::{
    run_host_sparse_qsa_row_slot, run_host_sparse_qsa_rows, sparse_budget_for,
    stage_host_sparse_kv_layer_slot,
};
use crate::EngineError;

const NO_WAIT: &[&Event] = &[];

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
    let mut h = model.tok_hist_slot(slot);
    for &t in toks {
        h = [h[1], t];
    }
    model.set_tok_hist_slot(slot, h);
}

fn vram_cap_split(model: &LoadedModel, slot: usize, pos: usize, len: usize) -> Option<usize> {
    let cap = model.qsa_vram_cap_tokens;
    (model.host_sparse_kv_slot(slot).is_some_and(|h| !h.migrated) && pos < cap && pos + len > cap)
        .then(|| cap - pos)
}

/// Prefills `token_ids` starting at logical position `pos_start`, using 4096-token
/// Layer-by-Layer (`LBL`) MoE coalescing when cold experts exist and `seg_rem > 512`,
/// or chunked prefill otherwise.
pub fn prefill_tokens(
    model: &mut LoadedModel,
    token_ids: &[i32],
    pos_start: usize,
    compute_logits: bool,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    if token_ids.is_empty() {
        return Err(EngineError::Runtime(
            "prefill_tokens requires non-empty prompt".into(),
        ));
    }
    let chunk_cap = model.prefill_chunk_m.clamp(1, PREFILL_CHUNK_M);
    let num_e = model.config.num_experts as usize;
    let all_res = !model.layer_hot_caps.is_empty()
        && model.layer_hot_caps.iter().all(|&c| (c as usize) >= num_e);
    let max_lbl = if all_res {
        0
    } else {
        moe::max_lbl_window_tokens(model)
    };
    let (mut off, mut last_out) = (0usize, (0i32, None));

    while off < token_ids.len() {
        let cur_pos = pos_start + off;
        let rem = token_ids.len() - off;
        let seg_rem = vram_cap_split(model, 0, cur_pos, rem).unwrap_or(rem);
        let use_lbl = should_use_lbl_window(seg_rem, chunk_cap, max_lbl, all_res);
        let take = seg_rem.min(if use_lbl { max_lbl } else { chunk_cap });
        let is_last = off + take == token_ids.len();
        let (comp, want) = (is_last && compute_logits, is_last && want_logits);
        let chunk = &token_ids[off..off + take];
        last_out = if use_lbl {
            moe::run_lbl_window(model, chunk, cur_pos, comp, want)?
        } else if take == 1 {
            forward_single_token(model, chunk[0], cur_pos, comp, want, false, true)?
        } else {
            run_prefill_chunk_slot(model, 0, chunk, cur_pos, comp, want)?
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

    let (nl, ple_l) = (model.layers.len(), model.config.ple_layer as usize);
    let ple_ov =
        ple_l >= 1 && ple_l < nl && model.ple.is_real() && model.layers[ple_l].attn_dhc.active;
    if model.ple.is_real() {
        begin_ple_prefetch_slot(model, slot, &clamped, pos_start)?;
    }
    for l in 0..nl {
        let pre = ple_ov && l == ple_l;
        run_layer_pre_moe_slot(model, slot, l, &clamped, pos_start, false, pre)?;
        run_moe_prefill(model, l, m)?;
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

/// Prefills a single chunk (`1 <= toks.len() <= model.prefill_chunk_m.clamp(1, PREFILL_CHUNK_M)`)
/// into `slot` starting at `pos_start`.
pub fn prefill_chunk_slot(
    model: &mut LoadedModel,
    slot: usize,
    toks: &[i32],
    pos_start: usize,
    compute_logits: bool,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    let max_c = model.prefill_chunk_m.clamp(1, PREFILL_CHUNK_M);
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

fn run_hc_input_norm(
    model: &mut LoadedModel,
    dhc: &DynamicHcDeviceWeights,
    pre: u64,
    res: u64,
    nw: u64,
    m: usize,
) -> Result<(), EngineError> {
    let (ws, m_i) = (model.ws, m as i32);
    if dhc.active {
        let p = Some(ws.hc_post.addr);
        return run_dynamic_hc_input(model, dhc, ws.x_hc, ws.norm, p, m_i);
    }
    let (h, h_i, eps) = (
        model.config.hidden_size as usize,
        model.config.hidden_size as i32,
        model.config.rms_norm_eps,
    );
    let (cat, list) = (&model.catalog, model.runtime.compute()?);
    let r = Some(res);
    for ti in 0..m {
        let (xhc, xin) = (
            ws.x_hc.offset_bytes(ti * 8 * h).addr,
            ws.x_in.offset_bytes(ti * 2 * h).addr,
        );
        let xh = Some(xhc);
        hc_input_mix(cat, list, xhc, pre, xin, h_i, 1, r, xh)?;
    }
    let (xin, nrm) = (ws.x_in.addr, ws.norm.addr);
    Ok(xedeek_l0::MiscKernels::new(cat)
        .rmsnorm(list, xin, nw, nrm, m_i, h_i, eps, None, NO_WAIT)?)
}

fn launch_qsa_kvwrite(
    model: &mut LoadedModel,
    dl: &LayerDeviceWeights,
    kv: (u64, u64, u64, u64, u64),
    k_idx: Option<u64>,
    m: i32,
    pos: i32,
) -> Result<(), EngineError> {
    let (ws, cfg, (rc, rs)) = (model.ws, &model.config, model.rope_addrs());
    let (nh, nkv, eps) = (
        cfg.num_attention_heads as i32,
        cfg.num_key_value_heads as i32,
        cfg.rms_norm_eps,
    );
    let (qn, kn, (kp, ks, vp, vs, pt)) = (dl.q_norm.opt_addr(), dl.k_norm.opt_addr(), kv);
    let (qkv, qr, list) = (ws.qkv.addr, ws.q_rot.addr, model.runtime.compute()?);
    let attn = xedeek_l0::AttnKernels::new(&model.catalog);
    if k_idx.is_some() {
        let (iqn, ikn) = (dl.idx_q_norm.opt_addr(), dl.idx_k_norm.opt_addr());
        let (ix, comp) = (ws.qsa_idx_qk_f16.addr, cfg.qsa_compress as i32);
        attn.qknorm_prope_kvwrite_with_idx(
            list, qkv, qn, kn, rc, rs, qr, kp, ks, vp, vs, pt, ix, iqn, ikn, None, k_idx, comp, m,
            pos, None, nh, nkv, eps, None, NO_WAIT,
        )?;
    } else {
        attn.qknorm_prope_kvwrite(
            list, qkv, qn, kn, rc, rs, qr, kp, ks, vp, vs, pt, m, pos, None, nh, nkv, eps, None,
            NO_WAIT,
        )?;
    }
    Ok(())
}

fn launch_gqa(
    model: &mut LoadedModel,
    kv: (u64, u64, u64, u64, u64),
    has_gate: bool,
    m: i32,
    n_base: i32,
) -> Result<(), EngineError> {
    let (ws, cfg, (kp, ks, vp, vs, pt)) = (model.ws, &model.config, kv);
    let (nh, nkv, gt) = (
        cfg.num_attention_heads as i32,
        cfg.num_key_value_heads as i32,
        cfg.attn_gate_type,
    );
    let (qr, ao, gate) = (
        ws.q_rot.addr,
        ws.attn_out.addr,
        has_gate.then_some(ws.attn_gate.addr),
    );
    let (cat, list) = (&model.catalog, model.runtime.compute()?);
    if m > 8 {
        gqa_prefill_256(
            cat, list, qr, gate, kp, ks, vp, vs, pt, ao, m, n_base, nh, nkv, gt,
        )?;
    } else {
        xedeek_l0::AttnKernels::new(cat).gqa_decode_256(
            list, qr, gate, kp, ks, vp, vs, pt, ao, m, n_base, None, nh, nkv, gt, None, NO_WAIT,
        )?;
    }
    Ok(())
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

    if model.ple.is_real() && dl.attn_dhc.active && is_ple {
        if ple_pre_staged {
            launch_ple_gpu_slot(model, slot, m, pos_start)?;
        } else {
            run_ple_step_slot(model, slot, clamped, pos_start)?;
        }
    }
    let (apre, ares, anrm) = (dl.attn_hc_pre.addr, dl.attn_hc_res.addr, dl.attn_norm.addr);
    run_hc_input_norm(model, &dl.attn_dhc, apre, ares, anrm, m)?;
    if advance_ple_hist && is_ple {
        advance_tok_hist(model, slot, clamped);
    }

    let (ws, h, h_i) = (
        model.ws,
        model.config.hidden_size as usize,
        model.config.hidden_size as i32,
    );
    if dl.is_gdn {
        let cfg = &model.config;
        let (gqkv, gv, gkh, gvh) = (
            cfg.gdn_qkv_dim() as i32,
            cfg.gdn_v_dim() as i32,
            cfg.gdn_num_k_heads as i32,
            cfg.gdn_num_v_heads as i32,
        );
        let q_sc = 1.0f32 / (cfg.gdn_head_dim as f32).sqrt();
        let (gt, eps) = (cfg.effective_gdn_gate_type(), cfg.rms_norm_eps);
        let has_z = dl.gdn_z_w.addr != 0 && gt != AttnGateType::None;
        let (conv_s, rec_s) = (
            model.layer_gdn_conv_slot(l, slot).addr,
            model.layer_gdn_rec_addr(l, slot),
        );
        let (cat, list) = (&model.catalog, model.runtime.compute()?);
        let (nrm, qkv_a, qkv_c, gz, ga, gb, go) = (
            ws.norm.addr,
            ws.gdn_qkv.addr,
            ws.gdn_qkv_conv.addr,
            ws.gdn_z.addr,
            ws.gdn_a.addr,
            ws.gdn_b.addr,
            ws.gdn_out.addr,
        );
        let (aw, bw, cw, al, dt, nw) = (
            dl.gdn_a_w.addr,
            dl.gdn_b_w.addr,
            dl.gdn_conv_w.addr,
            dl.gdn_a_log.addr,
            dl.gdn_dt_bias.addr,
            dl.gdn_norm_w.addr,
        );
        dispatch_gdn_qkv_z(cat, list, dl, nrm, qkv_a, gqkv, gz, gv, has_z, m_i, h_i)?;
        gdn_ab_proj_f16(cat, list, nrm, aw, bw, ga, gb, gvh, h_i, m_i)?;
        let gdn = xedeek_l0::GdnKernels::new(cat);
        gdn.gdn_conv1d_silu(
            list, qkv_a, cw, None, conv_s, qkv_c, m_i, gqkv, pos_i, None, None, NO_WAIT,
        )?;
        let z = has_z.then_some(gz);
        if m > 1 {
            gdn_chunked_prefill(
                cat, list, qkv_c, z, ga, gb, al, dt, nw, rec_s, go, m_i, gkh, gvh, eps, q_sc, gt,
            )?;
        } else {
            gdn.gdn_recurrent_step(
                list, qkv_c, z, ga, gb, al, dt, nw, rec_s, go, m_i, gkh, gvh, eps, q_sc, gt, None,
                NO_WAIT,
            )?;
        }
        dl.gdn_out
            .linear_f16(cat, list, go, ws.attn_proj.addr, m_i)?;
    } else {
        let cfg = &model.config;
        let (q_d, kv_d) = (
            cfg.q_dim() as i32,
            (cfg.qkv_dim() as i32 - cfg.q_dim() as i32) / 2,
        );
        let (gt, eps) = (cfg.attn_gate_type, cfg.rms_norm_eps);
        let idx_d = ((cfg.qsa_indexer_heads + 1) * cfg.qsa_indexer_head_dim) as i32;
        let (has_g, has_ix) = (
            dl.gate_w.addr != 0 && gt != AttnGateType::None,
            dl.idx_qk_w.addr != 0,
        );
        let (k_idx, pt_vram) = (
            model.layer_qsa_k_idx_slot(l, slot),
            model.kv_page_table_addr(slot),
        );
        let planar = (ws.qkv_planar.addr != 0).then_some(ws.qkv_planar);
        {
            let (cat, arena, list) = (
                &model.catalog,
                &mut model.workspace_arena,
                model.runtime.compute()?,
            );
            let (nrm, qkv, ag, ix) = (
                ws.norm.addr,
                ws.qkv,
                ws.attn_gate.addr,
                ws.qsa_idx_qk_f16.addr,
            );
            dispatch_qsa_qkv_gate_idx_arena(
                cat, arena, list, dl, nrm, qkv, planar, ag, ix, has_g, has_ix, m_i, q_d, kv_d,
                idx_d, h_i,
            )?;
        }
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
                let kv = kv_backing_addrs(hs, &model.kv_layers, pt_b, q_idx);
                launch_qsa_kvwrite(model, dl, kv, None, m_i, pos_i)?;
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
                    run_host_sparse_qsa_row_slot(
                        model, slot, dl, qkv_a, qr_a, g_a, ao_a, ix_a, k_idx, p, gt,
                    )?;
                }
            }
        } else {
            let need_ix = has_ix
                && k_idx.addr != 0
                && model.max_ctx > sparse_budget_for(model)
                && model.config.qsa_compress > 0;
            launch_qsa_kvwrite(
                model,
                dl,
                vram_kv,
                need_ix.then_some(k_idx.addr),
                m_i,
                pos_i,
            )?;
            launch_gqa(model, vram_kv, has_g, m_i, pos_i)?;
        }
        let (cat, list) = (&model.catalog, model.runtime.compute()?);
        dl.o_proj
            .linear_f16(cat, list, ws.attn_out.addr, ws.attn_proj.addr, m_i)?;
    }

    let (cat, list) = (&model.catalog, model.runtime.compute()?);
    let (iters, step_m, post) = if dl.attn_dhc.active {
        (1, m_i, ws.hc_post.addr)
    } else {
        (m, 1, dl.attn_hc_post.addr)
    };
    for ti in 0..iters {
        let (xhc, proj) = (
            ws.x_hc.offset_bytes(ti * 8 * h).addr,
            ws.attn_proj.offset_bytes(ti * 2 * h).addr,
        );
        hc_block_inject(cat, list, xhc, proj, post, xhc, h_i, step_m, None)?;
    }
    let (mpre, mres, mnrm) = (dl.mlp_hc_pre.addr, dl.mlp_hc_res.addr, dl.mlp_norm.addr);
    run_hc_input_norm(model, &dl.mlp_dhc, mpre, mres, mnrm, m)
}

/// Injects routed MoE + optional shared expert + optional CPU cold residual back into `ws.x_hc`.
pub(super) fn inject_mlp_hc(
    model: &mut LoadedModel,
    layer: usize,
    m: usize,
    chunk_has_moe: bool,
    y_cpu_add: bool,
    mlp_post: u64,
) -> Result<(), EngineError> {
    let dl = &model.layers[layer];
    let (ws, h, h_i) = (
        model.ws,
        model.config.hidden_size as usize,
        model.config.hidden_size as i32,
    );
    let (has_sh, has_sh_g) = (dl.shared_gu_w.addr != 0, dl.shared_gate_w.addr != 0);
    let (iters, step_m) = if dl.mlp_dhc.active {
        (1, m as i32)
    } else {
        (m, 1)
    };
    let (cat, list) = (&model.catalog, model.runtime.compute()?);
    for ti in 0..iters {
        let (xhc, moe, sh) = (
            ws.x_hc.offset_bytes(ti * 8 * h).addr,
            ws.moe_out.offset_bytes(ti * 2 * h).addr,
            ws.shared_out.offset_bytes(ti * 2 * h).addr,
        );
        let sh_p = if has_sh_g {
            ws.shared_hc_post.offset_bytes(ti * 16).addr
        } else {
            mlp_post
        };
        if chunk_has_moe && (has_sh || y_cpu_add) {
            let (so, sp, yc) = (
                has_sh.then_some(sh),
                has_sh.then_some(sh_p),
                y_cpu_add.then_some(ws.y_cpu.offset_bytes(ti * 2 * h).addr),
            );
            hc_dual_block_inject_with_residual(
                cat, list, xhc, moe, mlp_post, so, sp, xhc, h_i, step_m, yc,
            )?;
        } else if chunk_has_moe {
            hc_block_inject(cat, list, xhc, moe, mlp_post, xhc, h_i, step_m, None)?;
        } else if has_sh {
            hc_block_inject(cat, list, xhc, sh, sh_p, xhc, h_i, step_m, None)?;
        }
    }
    Ok(())
}

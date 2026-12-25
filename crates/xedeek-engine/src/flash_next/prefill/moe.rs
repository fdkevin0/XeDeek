//! Chunked (`M <= 512`) and Layer-by-Layer (`LBL`, `win_m <= 4096`) MoE prefill dispatch
//! with zero-alloc CSR routing, full-resident GPU fast path, and 2-bank PCIe wave overlap.

use xedeek_l0::PinnedHostBuffer;

use super::waves::{align256, run_cold_waves, ColdWaveMode};
use super::{d2h_slice, h2d_slice, run_layer_pre_moe, stage_cpu_moe_residual, NO_WAIT};
use crate::flash_next::decode::moe::{
    default_grouped_io, dispatch_flash_router, dispatch_resident_flash_moe, dispatch_shared_expert,
    inject_moe_residual, make_grouped_moe_dispatch, FlashRouterTarget,
};
use crate::flash_next::decode::with_model_ctx;
use crate::flash_next::model_types::{DevSlice, LblHostWorkspace, LoadedModel};
use crate::flash_next::runtime_ops::ensure_kv_backing_for_range_slot;
use crate::flash_next::runtime_ple_lm::run_last_token_lm_head;
use crate::moe::{
    dispatch_grouped_moe_pair, pack_prefill_chunk_hot_and_cold, pack_prefill_hot_and_cold_groups,
    GroupedHotMeta, LBL_WINDOW_TOKENS, MAX_ROUTED_EXPERTS_CAP, PREFILL_CHUNK_M,
    PREFILL_META_MAX_GROUPS, SIZEOF_LBL_MOE_WAVE_META, SIZEOF_PREFILL_MOE_META,
    SIZEOF_PREFILL_ROUTED_PACK,
};
use crate::EngineError;

fn launch_hot_moe_meta_ng(
    model: &mut LoadedModel,
    layer: usize,
    m: usize,
    ng: usize,
) -> Result<(), EngineError> {
    let meta = GroupedHotMeta::from_prefill_base(
        model.staging.d_prefill_moe_meta.device_addr(),
        PREFILL_META_MAX_GROUPS,
        PREFILL_CHUNK_M,
        ng,
    );
    let d = make_grouped_moe_dispatch(
        &model.config,
        (model.gu_quant, model.dn_quant),
        model.layers[layer].hot_experts.addrs(),
        meta,
        default_grouped_io(&model.ws),
        m,
    );
    Ok(dispatch_grouped_moe_pair(
        &model.catalog,
        model.runtime.compute()?,
        &d,
        None,
    )?)
}

pub(super) fn run_moe_prefill(
    model: &mut LoadedModel,
    layer: usize,
    m: usize,
) -> Result<(), EngineError> {
    let (h, top_k, num_e, lcap) = (
        model.config.hidden_size as usize,
        model.config.num_experts_per_tok as usize,
        model.config.num_experts as usize,
        model.layer_hot_caps[layer],
    );
    let layers = std::sync::Arc::clone(&model.layers);
    let dl = &layers[layer];
    let resident = lcap as usize >= num_e;
    if resident && !model.has_indirect_experts() {
        let p_addrs = (
            model.staging.d_prefill_routed_pack.device_addr(),
            model.staging.d_prefill_moe_meta.device_addr(),
        );
        if with_model_ctx(model, |ctx, list| {
            dispatch_resident_flash_moe(ctx, list, dl, (layer, m), None, p_addrs, (false, false))
        })? {
            return Ok(());
        }
    } else {
        let base = model.staging.d_prefill_routed_pack.device_addr();
        with_model_ctx(model, |ctx, list| {
            dispatch_flash_router(ctx, list, dl, layer, m, FlashRouterTarget::Prefill(base))
        })?;
    }

    {
        let (a, l, ws) = (&model.workspace_arena, model.runtime.compute()?, model.ws);
        model.staging.ev_route.reset()?;
        if !resident && model.expert_banks[layer].host().is_some() {
            d2h_slice(a, l, ws.norm, &mut model.staging.h_x_norm, 0, m * h * 2)?;
        }
        l.copy_d2h(
            &mut model.staging.h_prefill_routed_pack,
            &model.staging.d_prefill_routed_pack,
            SIZEOF_PREFILL_ROUTED_PACK,
            Some(&model.staging.ev_route),
            NO_WAIT,
        )?;
    }
    with_model_ctx(model, |ctx, list| {
        dispatch_shared_expert(ctx, list, dl, m as i32, false, false)
    })?;
    model.staging.ev_route.wait()?;

    let (part, kb) = (
        PREFILL_CHUNK_M * MAX_ROUTED_EXPERTS_CAP * 4,
        PREFILL_CHUNK_M * 4,
    );
    let b = &model.staging.h_prefill_routed_pack.as_bytes()[..SIZEOF_PREFILL_ROUTED_PACK];
    let num_groups = pack_prefill_hot_and_cold_groups(
        &mut model.residency,
        &mut model.moe_scratch,
        model.staging.h_prefill_moe_meta.as_bytes_mut(),
        &model.h_slot_table[layer * num_e..(layer + 1) * num_e],
        (layer, m, num_e, top_k),
        (lcap > 0, true),
        (
            bytemuck::cast_slice(&b[..part]),
            bytemuck::cast_slice(&b[part..part * 2]),
            Some(bytemuck::cast_slice(&b[part * 2..part * 2 + kb])),
        ),
    )?;

    let mut gpu_wrote = false;
    if num_groups > 0 {
        let l = model.runtime.compute()?;
        let (dm, hm) = (
            &mut model.staging.d_prefill_moe_meta,
            &model.staging.h_prefill_moe_meta,
        );
        l.copy_h2d(dm, hm, SIZEOF_PREFILL_MOE_META, None, NO_WAIT)?;
        launch_hot_moe_meta_ng(model, layer, m, num_groups)?;
        gpu_wrote = true;
    }

    let mode = ColdWaveMode::Chunk(m, gpu_wrote, (num_groups as f64) * 1.5);
    let (gpu_cold, has_cpu) = run_cold_waves(model, layer, mode)?;
    gpu_wrote |= gpu_cold;
    let (_, yc) = stage_cpu_moe_residual(model, None, 0, m * h * 2, has_cpu, gpu_wrote, true)?;
    inject_moe_residual(model, layer, m, true, yc)
}

/// Returns the maximum LBL window token count supported by `phase` scratch memory.
pub(super) fn max_lbl_window_tokens(model: &LoadedModel) -> usize {
    let (h, tk, pb) = (
        model.config.hidden_size as usize,
        model.config.num_experts_per_tok as usize,
        model.ws.moe_pair_out.alloc_bytes(),
    );
    if h == 0 || tk == 0 {
        return PREFILL_CHUNK_M;
    }
    let meta_b = usize::from(model.ws.x_hc.alloc_bytes() < SIZEOF_LBL_MOE_WAVE_META)
        * align256(SIZEOF_LBL_MOE_WAVE_META);
    let min_pair = align256(128 * h * 2);
    (1..=LBL_WINDOW_TOKENS / PREFILL_CHUNK_M)
        .rev()
        .map(|k| k * PREFILL_CHUNK_M)
        .find(|&w| 2 * align256(w * h * 2) + meta_b + min_pair <= pb)
        .unwrap_or(PREFILL_CHUNK_M)
}

fn transfer_lbl_chunk(
    model: &mut LoadedModel,
    lbl_ws: &mut LblHostWorkspace,
    (co, cm, has_sh, mlp_dhc): (usize, usize, bool, bool),
    to_dev: bool,
) -> Result<(), EngineError> {
    let (h, ws, a, l) = (
        model.config.hidden_size as usize,
        model.ws,
        &mut model.workspace_arena,
        model.runtime.compute()?,
    );
    let mut xfer = |dev: DevSlice, host: &mut PinnedHostBuffer, st| {
        if to_dev {
            h2d_slice(a, l, dev, host, co * st, cm * st)
        } else {
            d2h_slice(a, l, dev, host, co * st, cm * st)
        }
    };
    xfer(ws.x_hc, &mut lbl_ws.x_hc, 8 * h)?;
    if mlp_dhc {
        xfer(ws.hc_post, &mut lbl_ws.mlp_post, 16)?;
    }
    if has_sh {
        xfer(ws.shared_out, &mut lbl_ws.shared_out, 2 * h)?;
        xfer(ws.shared_hc_post, &mut lbl_ws.shared_hc_post, 16)?;
    }
    Ok(())
}

/// Runs a macro-window (`win_m <= 4096`) in Layer-by-Layer (`for l in 0..n_layers`) order.
pub(super) fn run_lbl_window(
    model: &mut LoadedModel,
    toks: &[i32],
    pos_start: usize,
    compute_logits: bool,
    want_logits: bool,
    on_hc: &mut impl FnMut(&mut LoadedModel, usize, &[i32]) -> Result<(), EngineError>,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    ensure_kv_backing_for_range_slot(model, 0, pos_start, toks.len())?;
    let cap = model.prefill_plan.chunk_size();
    let want = toks
        .len()
        .div_ceil(cap)
        .saturating_mul(cap)
        .clamp(cap, LBL_WINDOW_TOKENS);
    let mut lbl_ws = if let Some(mut ws) = model.lbl_ws.take().filter(|w| w.cap_w >= want) {
        ws.chunk_has_hot.resize(want.div_ceil(cap), false);
        ws
    } else {
        model.runtime.compute()?.synchronize()?;
        LblHostWorkspace::alloc(
            &model.runtime,
            want,
            cap,
            model.config.hidden_size as usize,
            (model.config.num_experts_per_tok as usize).max(1),
        )?
    };
    let win = (toks.len(), cap, pos_start, toks.len().div_ceil(cap));

    let res = (|| -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let (h, nl, ple_l) = (
            model.config.hidden_size as usize,
            model.layers.len(),
            model.config.ple_layer as usize,
        );
        let win_hist = model.slots[0].tok_hist;
        crate::flash_next::runtime_ops::fill_replicated_embeddings(
            &model.embed_tokens_f16,
            &model.config,
            model.active_multimodal.as_ref(),
            toks,
            pos_start,
            lbl_ws.x_hc.as_bytes_mut(),
            Some(&mut lbl_ws.clamped_toks),
        );
        if let Some(rp) = model.ple.as_deref_mut() {
            rp.cache.begin_direct_prefetch_tokens(
                &rp.backing,
                &rp.meta,
                win_hist,
                &lbl_ws.clamped_toks[..toks.len().min(64)],
                pos_start,
            )?;
        }
        if nl > 0 {
            if ple_l == 0 {
                model.slots[0].tok_hist = win_hist;
            }
            model.staging.ev_route.reset()?;
            for c in 0..win.3 {
                lbl_phase_a(model, &mut lbl_ws, win, 0, c, true)?;
            }
        }
        for l in 0..nl {
            lbl_commit_layer(
                model,
                &mut lbl_ws,
                win,
                (l, nl, ple_l, win_hist),
                toks,
                on_hc,
            )?;
        }
        model.slots[0].tok_hist = win_hist;
        model.slots[0].advance_tok_hist(&lbl_ws.clamped_toks[..win.0]);
        if !compute_logits {
            model.runtime.compute()?.synchronize()?;
            return Ok((0, None));
        }
        let last_cm = (win.0 - (win.3 - 1) * cap).min(cap);
        run_last_token_lm_head(
            model,
            model.ws.x_hc.offset_bytes((last_cm - 1) * 8 * h),
            want_logits,
        )
    })();
    model.lbl_ws = Some(lbl_ws);
    res
}

fn lbl_commit_layer(
    model: &mut LoadedModel,
    lbl_ws: &mut LblHostWorkspace,
    win @ (win_m, cap, pos_start, chunks): (usize, usize, usize, usize),
    (l, nl, ple_l, win_hist): (usize, usize, usize, [i32; 2]),
    toks: &[i32],
    on_hc: &mut impl FnMut(&mut LoadedModel, usize, &[i32]) -> Result<(), EngineError>,
) -> Result<(), EngineError> {
    let h = model.config.hidden_size as usize;
    model.staging.ev_route.wait()?;
    let (gpu_wrote, has_cpu) = lbl_phase_b(model, lbl_ws, win, l)?;
    let is_last = l + 1 == nl;
    if !is_last {
        model.staging.ev_route.reset()?;
    }
    let (has_sh, mlp_dhc) = (
        model.layers[l].shared_expert().is_some(),
        model.layers[l].mlp_hc.dhc.active,
    );
    for c in 0..chunks {
        let (co, cm) = (c * cap, (win_m - c * cap).min(cap));
        let gw = gpu_wrote || lbl_ws.chunk_has_hot[c];
        transfer_lbl_chunk(model, lbl_ws, (co, cm, has_sh, mlp_dhc), true)?;
        if gw {
            let (a, li, mo) = (
                &mut model.workspace_arena,
                model.runtime.compute()?,
                model.ws.moe_out,
            );
            h2d_slice(a, li, mo, &lbl_ws.hot_out, co * 2 * h, cm * 2 * h)?;
        }
        let (has_moe, yc_add) = stage_cpu_moe_residual(
            model,
            Some(&lbl_ws.y_cpu),
            co * 2 * h,
            cm * 2 * h,
            has_cpu,
            gw,
            false,
        )?;
        inject_moe_residual(model, l, cm, has_moe, yc_add)?;
        if is_last {
            on_hc(model, pos_start + co, &toks[co..co + cm])?;
        } else {
            if c == 0 && l + 1 == ple_l {
                model.slots[0].tok_hist = win_hist;
            }
            lbl_phase_a(model, lbl_ws, win, l + 1, c, false)?;
        }
    }
    Ok(())
}

fn lbl_phase_a(
    model: &mut LoadedModel,
    lbl_ws: &mut LblHostWorkspace,
    (win_m, cap, pos_start, chunks): (usize, usize, usize, usize),
    layer: usize,
    c: usize,
    upload_xhc: bool,
) -> Result<(), EngineError> {
    let (has_sh, mlp_dhc) = (
        model.layers[layer].shared_expert().is_some(),
        model.layers[layer].mlp_hc.dhc.active,
    );
    let (h, tk, co, ws) = (
        model.config.hidden_size as usize,
        model.config.num_experts_per_tok as usize,
        c * cap,
        model.ws,
    );
    let cm = (win_m - co).min(cap);
    if upload_xhc {
        let (a, l) = (&mut model.workspace_arena, model.runtime.compute()?);
        h2d_slice(a, l, ws.x_hc, &lbl_ws.x_hc, co * 8 * h, cm * 8 * h)?;
    }
    run_layer_pre_moe(
        model,
        layer,
        &lbl_ws.clamped_toks[co..co + cm],
        pos_start + co,
    )?;
    if layer == model.config.ple_layer as usize {
        model.slots[0].advance_tok_hist(&lbl_ws.clamped_toks[co..co + cm]);
    }
    let (base, layers) = (
        model.staging.d_prefill_routed_pack.device_addr(),
        std::sync::Arc::clone(&model.layers),
    );
    with_model_ctx(model, |ctx, list| {
        dispatch_flash_router(
            ctx,
            list,
            &layers[layer],
            layer,
            cm,
            FlashRouterTarget::Prefill(base),
        )?;
        dispatch_shared_expert(ctx, list, &layers[layer], cm as i32, false, false)
    })?;
    transfer_lbl_chunk(model, lbl_ws, (co, cm, has_sh, mlp_dhc), false)?;
    let (a, l) = (&model.workspace_arena, model.runtime.compute()?);
    d2h_slice(a, l, ws.norm, &mut lbl_ws.x_norm, co * 2 * h, cm * 2 * h)?;
    let woff = PREFILL_CHUNK_M * MAX_ROUTED_EXPERTS_CAP * 4;
    let (pk, sig) = (
        &model.staging.d_prefill_routed_pack,
        (c + 1 == chunks).then_some(&model.staging.ev_route),
    );
    for (dst, doff, soff, len, ev) in [
        (&mut lbl_ws.routed_ids, co * tk * 4, 0, cm * tk * 4, None),
        (&mut lbl_ws.routed_wts, co * tk * 4, woff, cm * tk * 4, None),
        (&mut lbl_ws.routed_keff, co * 4, 2 * woff, cm * 4, sig),
    ] {
        l.copy_d2h_at(dst, doff, pk, soff, len, ev, NO_WAIT)?;
    }
    Ok(())
}

fn lbl_phase_b(
    model: &mut LoadedModel,
    lbl_ws: &mut LblHostWorkspace,
    (win_m, cap, _, chunks): (usize, usize, usize, usize),
    layer: usize,
) -> Result<(bool, bool), EngineError> {
    let (h, tk, num_e, lcap) = (
        model.config.hidden_size as usize,
        model.config.num_experts_per_tok as usize,
        model.config.num_experts as usize,
        model.layer_hot_caps[layer],
    );
    let can_hot = lcap > 0 && model.layers[layer].hot_experts.gu_qw.addr() != 0;
    let (mut any_hot, mut hm_used, mut hm_cur) = (false, [false, false], 0usize);

    model.moe_scratch.cold_cnt[..num_e].fill(0);
    model.moe_scratch.cold_pairs.clear();
    for c in 0..chunks {
        lbl_ws.chunk_has_hot[c] = false;
        let (co, cm) = (c * cap, (win_m - c * cap).min(cap));
        let hbank = hm_cur & 1;
        if can_hot && hm_used[hbank] {
            lbl_ws.hot_meta_ev[hbank].wait()?;
            hm_used[hbank] = false;
        }
        let ids: &[i32] = bytemuck::cast_slice(&lbl_ws.routed_ids.as_bytes()[..win_m * tk * 4]);
        let wts: &[f32] = bytemuck::cast_slice(&lbl_ws.routed_wts.as_bytes()[..win_m * tk * 4]);
        let keff: &[i32] = bytemuck::cast_slice(&lbl_ws.routed_keff.as_bytes()[..win_m * 4]);
        let meta_buf = can_hot.then(|| lbl_ws.h_hot_meta[hbank].as_bytes_mut());
        let ng = pack_prefill_chunk_hot_and_cold(
            &mut model.residency,
            &mut model.moe_scratch,
            meta_buf,
            &model.h_slot_table[layer * num_e..(layer + 1) * num_e],
            (layer, co, cm, num_e, tk),
            (can_hot, true),
            (ids, wts, Some(keff)),
        )?;
        if ng == 0 {
            continue;
        }
        hm_cur += 1;
        let (ws, xoff, xlen) = (model.ws, co * 2 * h, cm * 2 * h);
        {
            let (a, l) = (&mut model.workspace_arena, model.runtime.compute()?);
            h2d_slice(a, l, ws.norm, &lbl_ws.x_norm, xoff, xlen)?;
            lbl_ws.hot_meta_ev[hbank].reset()?;
            l.copy_h2d(
                &mut model.staging.d_prefill_moe_meta,
                &lbl_ws.h_hot_meta[hbank],
                SIZEOF_PREFILL_MOE_META,
                Some(&lbl_ws.hot_meta_ev[hbank]),
                NO_WAIT,
            )?;
        }
        hm_used[hbank] = true;
        launch_hot_moe_meta_ng(model, layer, cm, ng)?;
        let (a, l) = (&model.workspace_arena, model.runtime.compute()?);
        d2h_slice(a, l, ws.moe_out, &mut lbl_ws.hot_out, xoff, xlen)?;
        lbl_ws.chunk_has_hot[c] = true;
        any_hot = true;
    }
    model.moe_scratch.build_csr_cold(num_e);

    let mode = ColdWaveMode::Lbl(lbl_ws, win_m, cap, chunks, any_hot);
    let res = run_cold_waves(model, layer, mode)?;
    for (u, ev) in hm_used.into_iter().zip(&lbl_ws.hot_meta_ev) {
        if u {
            ev.wait()?;
        }
    }
    Ok(res)
}

#[cfg(test)]
mod tests {
    use crate::flash_next::prefill::should_use_lbl_window;

    #[test]
    fn should_use_lbl_window_skips_full_resident_and_preserves_cold_expert_lbl() {
        assert!(!should_use_lbl_window(4096, 512, 4096, true));
        assert!(should_use_lbl_window(4096, 512, 4096, false));
        assert!(!should_use_lbl_window(512, 512, 4096, false));
        assert!(!should_use_lbl_window(4096, 512, 512, false));
    }
}

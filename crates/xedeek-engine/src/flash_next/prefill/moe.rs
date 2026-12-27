//! Chunked (`M <= 512`) and Layer-by-Layer (`LBL`, `win_m <= 4096`) MoE prefill orchestration
//! delegating hot/cold wave execution to unified [`crate::moe`].

use xedeek_l0::PinnedHostBuffer;

use crate::flash_next::decode::moe::{dispatch_inject_moe_residual, with_model_moe};
use crate::flash_next::model_types::{DevSlice, LoadedModel};
use crate::flash_next::runtime_ops::{
    ensure_kv_backing_for_range_slot, fill_replicated_embeddings, run_last_token_lm_head,
};
use crate::moe::{LblHostWorkspace, LBL_WINDOW_TOKENS};
use crate::EngineError;

pub(super) fn run_moe_prefill(
    model: &mut LoadedModel,
    layer: usize,
    m: usize,
) -> Result<(), EngineError> {
    let (h, ws) = (model.config.hidden_size as usize, model.ws);
    with_model_moe(model, (layer, m, false), |moe, step, dl, gpu, _| {
        let (gw, yc) = moe.exec_packed_prefill_with_waves(step, &dl.hot_experts, gpu)?;
        dispatch_inject_moe_residual(
            (gpu.catalog, h, &ws),
            gpu.runtime.compute()?,
            dl,
            (m, gw, yc, false),
        )
    })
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
    let mut xfer = |dev: DevSlice, host: &mut PinnedHostBuffer, st| -> Result<(), EngineError> {
        if to_dev {
            dev.copy_h2d(a, l, host, co * st, cm * st, None, &[])?;
        } else {
            dev.copy_d2h(a, l, host, co * st, cm * st, None, &[])?;
        }
        Ok(())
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
    on_pre_moe: &mut impl FnMut(&mut LoadedModel, usize, &[i32], usize) -> Result<(), EngineError>,
    on_hc: &mut impl FnMut(&mut LoadedModel, usize, &[i32]) -> Result<(), EngineError>,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    ensure_kv_backing_for_range_slot(model, 0, pos_start, toks.len())?;
    let cap = model.prefill_plan.chunk_size();
    let want = toks
        .len()
        .div_ceil(cap)
        .saturating_mul(cap)
        .clamp(cap, LBL_WINDOW_TOKENS);
    let mut lbl_ws = if let Some(mut ws) = model.staging.lbl_ws.take().filter(|w| w.cap_w >= want) {
        ws.chunk_has_hot.resize(want.div_ceil(cap), false);
        ws
    } else {
        model.runtime.compute()?.synchronize()?;
        LblHostWorkspace::alloc(
            &model.runtime,
            want,
            cap,
            model.config.hidden_size as usize,
            (model.config.moe.num_experts_per_tok as usize).max(1),
        )?
    };
    let win = (toks.len(), cap, pos_start, toks.len().div_ceil(cap));
    let res = (|| -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let (h, nl, ple_l) = (
            model.config.hidden_size as usize,
            model.layers.len(),
            model.config.residual.ple_layer as usize,
        );
        let win_hist = model.slots[0].tok_hist;
        fill_replicated_embeddings(
            &model.embed_tokens_f16,
            &model.config,
            model.slots[0].active_multimodal.as_ref(),
            toks,
            pos_start,
            lbl_ws.x_hc.as_bytes_mut(),
            Some(&mut lbl_ws.clamped_toks),
        )?;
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
            for c in 0..win.3 {
                lbl_phase_a(model, &mut lbl_ws, win, 0, c, true, on_pre_moe)?;
            }
        }
        for l in 0..nl {
            lbl_commit_layer(
                model,
                &mut lbl_ws,
                win,
                (l, nl, ple_l, win_hist),
                toks,
                on_pre_moe,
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
    model.staging.lbl_ws = Some(lbl_ws);
    res
}

fn lbl_commit_layer(
    model: &mut LoadedModel,
    lbl_ws: &mut LblHostWorkspace,
    win @ (win_m, cap, pos_start, chunks): (usize, usize, usize, usize),
    (l, nl, ple_l, win_hist): (usize, usize, usize, [i32; 2]),
    toks: &[i32],
    on_pre_moe: &mut impl FnMut(&mut LoadedModel, usize, &[i32], usize) -> Result<(), EngineError>,
    on_hc: &mut impl FnMut(&mut LoadedModel, usize, &[i32]) -> Result<(), EngineError>,
) -> Result<(), EngineError> {
    let (h, is_last, ws) = (model.config.hidden_size as usize, l + 1 == nl, model.ws);
    let ((gpu_wrote, has_cpu), has_sh, mlp_dhc) =
        with_model_moe(model, (l, cap, false), |moe, step, dl, gpu, _| {
            let res = moe.run_lbl_phase_b(
                step.cfg,
                l,
                &dl.hot_experts,
                &step.io,
                gpu,
                lbl_ws,
                (win_m, cap, chunks),
            )?;
            Ok((res, dl.shared_expert().is_some(), dl.mlp_hc.dhc.active))
        })?;
    let layers = std::sync::Arc::clone(&model.layers);
    let dl = &layers[l];
    for c in 0..chunks {
        let (co, cm) = (c * cap, (win_m - c * cap).min(cap));
        let gw = gpu_wrote || lbl_ws.chunk_has_hot[c];
        transfer_lbl_chunk(model, lbl_ws, (co, cm, has_sh, mlp_dhc), true)?;
        let (a, cl) = (&mut model.workspace_arena, model.runtime.compute()?);
        if gw {
            ws.moe_out
                .copy_h2d(a, cl, &lbl_ws.hot_out, co * 2 * h, cm * 2 * h, None, &[])?;
        }
        if has_cpu {
            let dst = if gw { ws.y_cpu } else { ws.moe_out };
            dst.copy_h2d(a, cl, &lbl_ws.y_cpu, co * 2 * h, cm * 2 * h, None, &[])?;
        }
        dispatch_inject_moe_residual(
            (&model.catalog, h, &ws),
            cl,
            dl,
            (cm, gw || has_cpu, has_cpu && gw, false),
        )?;
        if is_last {
            on_hc(model, pos_start + co, &toks[co..co + cm])?;
        } else {
            if c == 0 && l + 1 == ple_l {
                model.slots[0].tok_hist = win_hist;
            }
            lbl_phase_a(model, lbl_ws, win, l + 1, c, false, on_pre_moe)?;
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
    on_pre_moe: &mut impl FnMut(&mut LoadedModel, usize, &[i32], usize) -> Result<(), EngineError>,
) -> Result<(), EngineError> {
    let (h, co, ws) = (model.config.hidden_size as usize, c * cap, model.ws);
    let cm = (win_m - co).min(cap);
    if upload_xhc {
        let (a, cl) = (&mut model.workspace_arena, model.runtime.compute()?);
        ws.x_hc
            .copy_h2d(a, cl, &lbl_ws.x_hc, co * 8 * h, cm * 8 * h, None, &[])?;
    }
    on_pre_moe(
        model,
        layer,
        &lbl_ws.clamped_toks[co..co + cm],
        pos_start + co,
    )?;
    if layer == model.config.residual.ple_layer as usize {
        model.slots[0].advance_tok_hist(&lbl_ws.clamped_toks[co..co + cm]);
    }
    let (has_sh, dhc) = with_model_moe(model, (layer, cm, false), |moe, step, dl, gpu, _| {
        moe.lbl_phase_a_route_and_d2h(step, gpu, lbl_ws, (co, c + 1 == chunks))?;
        Ok((dl.shared_expert().is_some(), dl.mlp_hc.dhc.active))
    })?;
    transfer_lbl_chunk(model, lbl_ws, (co, cm, has_sh, dhc), false)
}

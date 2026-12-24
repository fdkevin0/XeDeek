//! Layer-1 PLE N-gram execution and Final LM Head / argmax helpers split from `runtime_ops.rs`.

use xedeek_core::WeightQuant;
use xedeek_l0::{DeviceArena, Event, ImmediateList, MiscKernels, PinnedHostBuffer};

use crate::flash_next::model_config_types::{OP_TAG_LM_HEAD_ARGMAX, OP_TAG_PLE_EMBED};
use crate::flash_next::model_types::{DevSlice, LoadedModel, MAX_FLASH_NEXT_BATCH_SIZE};
use crate::flash_next::prep::ple_table::PleNgramWindow;
use crate::flash_next::runtime_ops::run_dynamic_hc_input;
use crate::EngineError;

const NO_WAIT: &[&Event] = &[];

/// Per-slot token descriptor for batched Layer-1 PLE staging (`M = B` decode).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PleSlotInput {
    /// Physical state slot index (`0..model.max_batch_size`).
    pub slot_id: usize,
    /// Clamped current token ID for this slot.
    pub tok_id: i32,
    /// Logical sequence position of `tok_id` in this slot.
    pub pos: usize,
}

#[inline]
#[must_use]
fn ple_ngram_window_for_slot(tok_cur: i32, hist: [i32; 2], pos: usize) -> PleNgramWindow {
    PleNgramWindow {
        tok_prev2: if pos >= 2 { hist[0] } else { 0 },
        tok_prev1: if pos >= 1 { hist[1] } else { 0 },
        tok_cur,
        pos: pos as i32,
    }
}

fn with_small_buf<T: Copy>(
    model: &mut LoadedModel,
    n: usize,
    init: T,
    mut fill: impl FnMut(&LoadedModel, usize) -> T,
    run: impl FnOnce(&mut LoadedModel, &[T]) -> Result<(), EngineError>,
) -> Result<(), EngineError> {
    if n == 0 {
        return Ok(());
    }
    let (mut stk, mut heap) = ([init; MAX_FLASH_NEXT_BATCH_SIZE], Vec::new());
    let buf = if n <= stk.len() {
        &mut stk[..n]
    } else {
        heap.resize(n, init);
        &mut heap
    };
    for (i, d) in buf.iter_mut().enumerate() {
        *d = fill(model, i);
    }
    run(model, buf)
}

fn with_slot_windows(
    model: &mut LoadedModel,
    slots: &[PleSlotInput],
    f: impl FnOnce(&mut LoadedModel, &[PleNgramWindow]) -> Result<(), EngineError>,
) -> Result<(), EngineError> {
    let mk = |m: &LoadedModel, i: usize| {
        let s = slots[i];
        ple_ngram_window_for_slot(s.tok_id, m.tok_hist_slot(s.slot_id), s.pos)
    };
    let z = PleNgramWindow {
        tok_prev2: 0,
        tok_prev1: 0,
        tok_cur: 0,
        pos: 0,
    };
    with_small_buf(model, slots.len(), z, mk, f)
}

fn launch_ple_gpu_common(
    model: &mut LoadedModel,
    count: usize,
    hist_at: impl Fn(usize) -> u64,
    pos_at: impl Fn(usize) -> i32,
) -> Result<(), EngineError> {
    if count == 0 {
        return Ok(());
    }
    let (h, h_i, ws, eps) = (
        model.config.hidden_size as usize,
        model.config.hidden_size as i32,
        model.ws,
        model.config.rms_norm_eps,
    );
    let rp = model
        .ple
        .real_state()
        .ok_or(EngineError::InvalidPle("missing real_ple state"))?;
    let (kp, vp, nk, nq, nc, cw) = (
        rp.key_proj,
        rp.val_proj,
        rp.norm_key_w.addr,
        rp.norm_query_w.addr,
        rp.norm_conv_w.addr,
        rp.conv_w.addr,
    );
    let (cat, w_arena, arena, l) = (
        &model.catalog,
        &model.weight_arena,
        &mut model.workspace_arena,
        model.runtime.compute()?,
    );
    let (pe, nb) = (&model.h_ple_emb, count * h * 2);
    l.set_profile_tag(OP_TAG_PLE_EMBED);
    ws.ple_emb.copy_h2d(arena, l, pe, 0, nb, None, NO_WAIT)?;
    kp.linear_f16(
        cat,
        l,
        w_arena,
        arena,
        (ws.ple_emb, ws.ple_key),
        count as i32,
    )?;
    vp.linear_f16(
        cat,
        l,
        w_arena,
        arena,
        (ws.ple_emb, ws.ple_val),
        count as i32,
    )?;
    for i in 0..count {
        let (ka, va, xa, ha, pa) = (
            ws.ple_key.offset_bytes(i * 8 * h).addr,
            ws.ple_val.offset_bytes(i * 2 * h).addr,
            ws.x_hc.offset_bytes(i * 8 * h).addr,
            hist_at(i),
            pos_at(i),
        );
        MiscKernels::new(cat).real_ple_gate_conv_add(
            l,
            &xedeek_l0::RealPleGateConvAddParams {
                ple_key: ka,
                ple_val: va,
                x_hc_inout: xa,
                norm_key_w: nk,
                norm_query_w: nq,
                norm_conv_w: nc,
                conv_w: cw,
                conv_hist: ha,
                hidden: h_i,
                eps,
                ..Default::default()
            },
            pa,
        )?;
    }
    Ok(())
}

/// Non-blocking Layer-0 async prefetch for Real Layer-1 PLE for `slot`.
pub fn begin_ple_prefetch_slot(
    model: &mut LoadedModel,
    slot: usize,
    toks: &[i32],
    pos: usize,
) -> Result<(), EngineError> {
    if toks.is_empty() {
        return Ok(());
    }
    let hist = model.tok_hist_slot(slot);
    let Some(rp) = model.ple.real_state_mut() else {
        return Ok(());
    };
    rp.cache
        .begin_direct_prefetch_tokens(&rp.backing, &rp.meta, hist, toks, pos)
}

/// Non-blocking Layer-0 async prefetch for batched (`M = B`) Real Layer-1 PLE across active slots.
pub fn begin_ple_prefetch_batch(
    model: &mut LoadedModel,
    slots: &[PleSlotInput],
) -> Result<(), EngineError> {
    with_slot_windows(model, slots, |m, wins| {
        let Some(rp) = m.ple.real_state_mut() else {
            return Ok(());
        };
        rp.cache
            .begin_direct_prefetch_windows(&rp.backing, &rp.meta, wins)
    })
}

/// Pure-CPU Phase 1 of Real Layer-1 PLE: stages `toks` N-gram FP16 embeddings into `model.h_ple_emb`.
pub fn stage_ple_host_slot(
    model: &mut LoadedModel,
    slot: usize,
    toks: &[i32],
    pos: usize,
) -> Result<(), EngineError> {
    let m = toks.len();
    if m == 0 {
        return Ok(());
    }
    let (h, hist) = (model.config.hidden_size as usize, model.tok_hist_slot(slot));
    let rp = model
        .ple
        .real_state_mut()
        .ok_or(EngineError::InvalidPle("missing real_ple state"))?;
    let out: &mut [u16] = bytemuck::cast_slice_mut(model.h_ple_emb.as_bytes_mut());
    rp.cache
        .stage_batch_f16(&rp.backing, &rp.meta, hist, toks, pos, h, &mut out[..m * h])
}

/// Pure-GPU Phase 2 of Real Layer-1 PLE for `slot`.
pub fn launch_ple_gpu_slot(
    model: &mut LoadedModel,
    slot: usize,
    m: usize,
    pos: usize,
) -> Result<(), EngineError> {
    let hist = model.ple.real_conv_hist_slot(slot).addr;
    launch_ple_gpu_common(model, m, |_| hist, |i| (pos + i) as i32)
}

/// Runs Real Layer-1 PLE N-gram fetch + projection + conv1d + residual add into `ws.x_hc` for `slot`.
pub fn run_ple_step_slot(
    model: &mut LoadedModel,
    slot: usize,
    toks: &[i32],
    pos_start: usize,
) -> Result<(), EngineError> {
    stage_ple_host_slot(model, slot, toks, pos_start)?;
    launch_ple_gpu_slot(model, slot, toks.len(), pos_start)
}

/// Pure-CPU Phase 1 of batched (`M = B`) Real Layer-1 PLE across heterogeneous active slots.
pub fn stage_ple_host_batch(
    model: &mut LoadedModel,
    slots: &[PleSlotInput],
) -> Result<(), EngineError> {
    with_slot_windows(model, slots, |m, wins| {
        let h = m.config.hidden_size as usize;
        let rp = m
            .ple
            .real_state_mut()
            .ok_or(EngineError::InvalidPle("missing real_ple state"))?;
        let out: &mut [u16] = bytemuck::cast_slice_mut(m.h_ple_emb.as_bytes_mut());
        rp.cache
            .stage_windows_f16(&rp.backing, &rp.meta, wins, h, &mut out[..wins.len() * h])
    })
}

/// Pure-GPU Phase 2 of batched (`M = B`) Real Layer-1 PLE across heterogeneous active slots.
pub fn launch_ple_gpu_batch(
    model: &mut LoadedModel,
    slots: &[PleSlotInput],
) -> Result<(), EngineError> {
    let get = |m: &LoadedModel, i: usize| m.ple.real_conv_hist_slot(slots[i].slot_id).addr;
    with_small_buf(model, slots.len(), 0u64, get, |m, a| {
        launch_ple_gpu_common(m, slots.len(), |i| a[i], |i| slots[i].pos as i32)
    })
}

/// Runs batched (`M = B`) Real Layer-1 PLE N-gram staging across heterogeneous active slots.
pub fn run_ple_batch_slots(
    model: &mut LoadedModel,
    slots: &[PleSlotInput],
) -> Result<(), EngineError> {
    stage_ple_host_batch(model, slots)?;
    launch_ple_gpu_batch(model, slots)
}

fn read_dev_i32(
    arena: &DeviceArena,
    list: &mut ImmediateList,
    src: DevSlice,
    stage: &mut PinnedHostBuffer,
) -> Result<i32, EngineError> {
    src.copy_d2h(arena, list, stage, 0, 4, None, NO_WAIT)?;
    list.synchronize()?;
    let b: [u8; 4] = stage.as_bytes()[..4]
        .try_into()
        .map_err(|_| EngineError::Runtime("invalid out_token bytes".into()))?;
    Ok(i32::from_le_bytes(b))
}

#[derive(Clone, Copy)]
pub(crate) enum TargetReadout {
    Argmax,
    TopK64,
    Logits,
}

/// Preserve Q8 and FP16 output precision across single-token, batch and speculative readouts.
pub(crate) fn run_target_lm_head(
    model: &mut LoadedModel,
    m: i32,
    readout: TargetReadout,
) -> Result<(), EngineError> {
    let (lm, ws, cat, list) = (
        model.lm_head,
        model.ws,
        &model.catalog,
        model.runtime.compute()?,
    );
    let (v, x, f32_out, f16_out) = (
        lm.out_features,
        ws.norm.addr,
        ws.logits_f32.addr,
        ws.logits_f16.addr,
    );
    let (out, vals, ids) = (ws.out_token.addr, ws.argmax_vals.addr, ws.argmax_idxs.addr);
    list.set_profile_tag(OP_TAG_LM_HEAD_ARGMAX);
    if matches!(lm.quant, WeightQuant::F16 | WeightQuant::Q8G128) {
        crate::lm_head::dispatch_lm_head_f32(
            cat,
            list,
            lm.quant,
            x,
            lm.w.addr,
            lm.s.addr,
            f32_out,
            (m, v, lm.in_features),
        )?;
        let misc = MiscKernels::new(cat);
        match readout {
            TargetReadout::Argmax if v >= 32_768 => misc
                .gpu_argmax_f32_2stage(list, f32_out, out, None, vals, ids, m, v, None, NO_WAIT)?,
            TargetReadout::Argmax => {
                misc.gpu_argmax_f32_single(list, f32_out, out, None, m, v, None, NO_WAIT)?;
            }
            TargetReadout::TopK64 => {
                misc.gpu_topk64_logits_f32(list, f32_out, vals, ids, m, v, None, NO_WAIT)?;
            }
            TargetReadout::Logits => {}
        }
    } else if matches!(readout, TargetReadout::TopK64) {
        crate::lm_head::dispatch_lm_head_topk64_f16_arena(
            cat,
            list,
            &model.weight_arena,
            &mut model.workspace_arena,
            &lm,
            ws.norm,
            ws.logits_f16,
            vals,
            ids,
            m,
        )?;
    } else {
        lm.linear_f16(
            cat,
            list,
            &model.weight_arena,
            &mut model.workspace_arena,
            (ws.norm, ws.logits_f16),
            m,
        )?;
        if matches!(readout, TargetReadout::Argmax) {
            let mut scope = model.workspace_arena.disjoint_scope();
            let logits_buf = ws
                .logits_f16
                .borrow_ref::<u16>(&mut scope, (m * v) as usize)?;
            let out_buf = ws.out_token.borrow_mut::<i32>(&mut scope, m as usize)?;
            crate::lm_head::dispatch_f16_argmax(
                cat, list, logits_buf, out_buf, None, vals, ids, m, v, false,
            )?;
        } else {
            MiscKernels::new(cat).f16_to_f32(
                list,
                f16_out,
                f32_out,
                m as u64 * v as u64,
                None,
                NO_WAIT,
            )?;
        }
    }
    Ok(())
}

/// Runs Final 4-stream collapse (`final_dhc` or mean `[0.25; 4]`) -> FinalNorm -> LM Head -> Argmax/Logits.
///
/// FP16 and Q8 LM heads emit FP32 logits directly into `ws.logits_f32` (avoiding FP16 rounding ties),
/// matching [`crate::lm_head::LmHeadDevice::forward_last_token`].
pub fn run_last_token_lm_head(
    model: &mut LoadedModel,
    last_x_hc: DevSlice,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    let (ws, h, v, eps) = (
        model.ws,
        model.config.hidden_size as i32,
        model.config.active_lm_head_vocab as i32,
        model.config.rms_norm_eps,
    );
    if model.final_dhc.active {
        let dhc = model.final_dhc;
        run_dynamic_hc_input(model, &dhc, None, last_x_hc, ws.norm, None, 1)?;
    } else {
        let (cat, l) = (&model.catalog, model.runtime.compute()?);
        MiscKernels::new(cat).hc_input_mix(
            l,
            last_x_hc.addr,
            model.mean_hc_weights.addr,
            ws.x_in.addr,
            h,
            1,
            None,
            None,
        )?;
        crate::causal_target::rmsnorm_f16_typed(
            cat,
            l,
            &mut model.workspace_arena,
            &model.weight_arena,
            ws.x_in,
            model.final_norm,
            ws.norm,
            1,
            h,
            eps,
        )?;
    }

    let readout = if want_logits {
        TargetReadout::Logits
    } else {
        TargetReadout::Argmax
    };
    run_target_lm_head(model, 1, readout)?;
    let (arena, l) = (&model.workspace_arena, model.runtime.compute()?);
    if !want_logits {
        return read_dev_i32(arena, l, ws.out_token, &mut model.h_out_tok).map(|t| (t, None));
    }
    let (nb, h_log) = ((v as usize) * 4, &mut model.h_logits);
    ws.logits_f32
        .copy_d2h(arena, l, h_log, 0, nb, None, NO_WAIT)?;
    l.synchronize()?;
    let logits: Vec<f32> = bytemuck::cast_slice(&h_log.as_bytes()[..nb]).to_vec();
    Ok((argmax_tie_smallest(&logits), Some(logits)))
}

pub(crate) use crate::causal_target::argmax_tie_smallest;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_ple_ngram_windows_isolates_per_slot_histories_and_positions() {
        let mk = |p2, p1, c, pos| PleNgramWindow {
            tok_prev2: p2,
            tok_prev1: p1,
            tok_cur: c,
            pos,
        };
        assert_eq!(
            ple_ngram_window_for_slot(101, [999, 888], 0),
            mk(0, 0, 101, 0)
        );
        assert_eq!(
            ple_ngram_window_for_slot(202, [777, 150], 1),
            mk(0, 150, 202, 1)
        );
        assert_eq!(
            ple_ngram_window_for_slot(303, [11, 22], 5),
            mk(11, 22, 303, 5)
        );
        assert_eq!(
            ple_ngram_window_for_slot(404, [33, 44], 128),
            mk(33, 44, 404, 128)
        );
    }
}

//! Layer-1 PLE N-gram execution and Final LM Head / argmax helpers.

use xedeek_core::{ModelConfig, WeightQuant};
use xedeek_l0::{ComputeSink, DeviceArena, Event, KernelCatalog, MiscKernels};

pub(crate) use crate::causal_target::argmax_tie_smallest;
use crate::flash_next::model_config_types::LinearWeight;
use crate::flash_next::model_types::{
    BatchDecodeScratch, DevSlice, LoadedModel, WorkspaceSlices, MAX_FLASH_NEXT_BATCH_SIZE,
};
use crate::flash_next::prep::ple_table::PleNgramWindow;
use crate::flash_next::runtime_ops::run_final_hc_norm;
use crate::moe::GPU_VERIFY_TOPK;
use crate::telemetry::op_profiler::{OP_TAG_LM_HEAD_ARGMAX, OP_TAG_PLE_EMBED};
use crate::telemetry::step_metrics::StepEvent;
use crate::EngineError;

const NO_WAIT: &[&Event] = &[];

/// Per-slot input descriptor for one batched `M = B` (`k = 0`) decode step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeSlotInput {
    /// Physical state slot index (`0..model.max_batch_size`).
    pub slot_id: usize,
    /// Input token ID for this decode step.
    pub tok_id: i32,
    /// Logical sequence position of `tok_id` in this slot.
    pub pos: usize,
}

#[derive(Clone, Copy)]
pub(crate) enum PleTarget<'a> {
    Slot(usize, &'a [i32], usize),
    Batch(&'a [DecodeSlotInput]),
}

#[derive(Clone, Copy)]
pub(crate) enum PleStage {
    Prefetch,
    Host,
    Gpu,
    Full,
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

fn batch_windows(
    model: &LoadedModel,
    slots: &[DecodeSlotInput],
) -> [PleNgramWindow; MAX_FLASH_NEXT_BATCH_SIZE] {
    let vmax = model.config.vocab_size.saturating_sub(1) as i32;
    let mut wins = [PleNgramWindow::default(); MAX_FLASH_NEXT_BATCH_SIZE];
    for (dst, &s) in wins.iter_mut().zip(slots) {
        *dst = ple_ngram_window_for_slot(
            s.tok_id.clamp(0, vmax),
            model.slots[s.slot_id].tok_hist,
            s.pos,
        );
    }
    wins
}

/// GPU-side PLE projection and causal conv-add weights (shared between live runtime and offline tests).
#[derive(Clone, Copy)]
pub(crate) struct PleGpuWeights {
    pub(crate) key_proj: LinearWeight,
    pub(crate) val_proj: LinearWeight,
    pub(crate) norms: [u64; 4], // [norm_key_w, norm_query_w, norm_conv_w, conv_w]
}

/// Dispatches PLE `key_proj`, `val_proj`, and per-token `real_ple_gate_conv_add` on `sink`.
pub(crate) fn dispatch_ple_gpu_kernels<S: ComputeSink + ?Sized>(
    (cat, cfg, w_arena, ws): (&KernelCatalog, &ModelConfig, &DeviceArena, &WorkspaceSlices),
    sink: &mut S,
    ws_arena: &mut DeviceArena,
    w: PleGpuWeights,
    count: usize,
    hist_at: impl Fn(usize) -> u64,
    pos_at: impl Fn(usize) -> i32,
) -> Result<(), EngineError> {
    let (h, eps, [norm_key_w, norm_query_w, norm_conv_w, conv_w]) =
        (cfg.hidden_size as usize, cfg.rms_norm_eps, w.norms);
    sink.set_profile_tag(OP_TAG_PLE_EMBED);
    w.key_proj.linear_f16(
        cat,
        sink,
        w_arena,
        ws_arena,
        (ws.ple_emb, ws.ple_key),
        count as i32,
    )?;
    w.val_proj.linear_f16(
        cat,
        sink,
        w_arena,
        ws_arena,
        (ws.ple_emb, ws.ple_val),
        count as i32,
    )?;
    let misc = MiscKernels::new(cat);
    for i in 0..count {
        let p = xedeek_l0::RealPleGateConvAddParams {
            ple_key: ws.ple_key.offset_bytes(i * 8 * h).addr(),
            ple_val: ws.ple_val.offset_bytes(i * 2 * h).addr(),
            x_hc_inout: ws.x_hc.offset_bytes(i * 8 * h).addr(),
            norm_key_w,
            norm_query_w,
            norm_conv_w,
            conv_w,
            conv_hist: hist_at(i),
            hidden: h as i32,
            eps,
            ..Default::default()
        };
        misc.real_ple_gate_conv_add(sink, &p, pos_at(i))?;
    }
    Ok(())
}

/// Runs Layer-1 Real PLE prefetch, host staging, GPU projection+conv+add, or full host+GPU step.
pub(crate) fn run_ple(
    model: &mut LoadedModel,
    target: PleTarget<'_>,
    stage: PleStage,
) -> Result<(), EngineError> {
    let count = match target {
        PleTarget::Slot(_, toks, _) => toks.len(),
        PleTarget::Batch(slots) => slots.len(),
    };
    if count == 0 {
        return Ok(());
    }
    match stage {
        PleStage::Prefetch | PleStage::Host => {
            let ctx = match target {
                PleTarget::Slot(slot, toks, pos) => Ok((model.slots[slot].tok_hist, toks, pos)),
                PleTarget::Batch(slots) => Err(batch_windows(model, slots)),
            };
            let h = model.config.hidden_size as usize;
            let Some(rp) = model.ple.as_deref_mut() else {
                return if matches!(stage, PleStage::Prefetch) {
                    Ok(())
                } else {
                    Err(EngineError::InvalidPle("missing real_ple state"))
                };
            };
            match (stage, ctx) {
                (PleStage::Prefetch, Ok((hist, toks, pos))) => {
                    rp.cache.begin_direct_prefetch_tokens(
                        &rp.backing,
                        &rp.meta,
                        hist,
                        toks,
                        pos,
                    )?;
                }
                (PleStage::Prefetch, Err(wins)) => {
                    rp.cache.begin_direct_prefetch_windows(
                        &rp.backing,
                        &rp.meta,
                        &wins[..count],
                    )?;
                }
                (_, ctx) => {
                    let out: &mut [u16] =
                        &mut bytemuck::cast_slice_mut(model.staging.h_ple_emb.as_bytes_mut())
                            [..count * h];
                    match ctx {
                        Ok((hist, toks, pos)) => {
                            rp.cache.stage_batch_f16(
                                &rp.backing,
                                &rp.meta,
                                hist,
                                toks,
                                pos,
                                h,
                                out,
                            )?;
                        }
                        Err(wins) => {
                            rp.cache.stage_windows_f16(
                                &rp.backing,
                                &rp.meta,
                                &wins[..count],
                                h,
                                out,
                            )?;
                        }
                    }
                }
            }
        }
        PleStage::Gpu => run_ple_gpu(model, target, count)?,
        PleStage::Full => {
            run_ple(model, target, PleStage::Host)?;
            run_ple_gpu(model, target, count)?;
        }
    }
    Ok(())
}

fn run_ple_gpu(
    model: &mut LoadedModel,
    target: PleTarget<'_>,
    count: usize,
) -> Result<(), EngineError> {
    let (h, ws) = (model.config.hidden_size as usize, model.ws);
    let rp = model
        .ple
        .as_deref()
        .ok_or(EngineError::InvalidPle("missing real_ple state"))?;
    let w = PleGpuWeights {
        key_proj: rp.key_proj,
        val_proj: rp.val_proj,
        norms: [
            rp.norm_key_w.addr(),
            rp.norm_query_w.addr(),
            rp.norm_conv_w.addr(),
            rp.conv_w.addr(),
        ],
    };
    let mut addrs = [0u64; MAX_FLASH_NEXT_BATCH_SIZE];
    let slot_hist = match target {
        PleTarget::Slot(slot, _, _) => model.slots[slot].ple_conv_hist.addr(),
        PleTarget::Batch(slots) => {
            for (dst, &s) in addrs.iter_mut().zip(slots) {
                *dst = model.slots[s.slot_id].ple_conv_hist.addr();
            }
            0
        }
    };
    let l = model.runtime.compute()?;
    l.set_profile_tag(OP_TAG_PLE_EMBED);
    ws.ple_emb.copy_h2d(
        &mut model.workspace_arena,
        l,
        &model.staging.h_ple_emb,
        0,
        count * h * 2,
        None,
        NO_WAIT,
    )?;
    dispatch_ple_gpu_kernels(
        (&model.catalog, &model.config, &model.weight_arena, &ws),
        l,
        &mut model.workspace_arena,
        w,
        count,
        |i| {
            if matches!(target, PleTarget::Slot(..)) {
                slot_hist
            } else {
                addrs[i]
            }
        },
        |i| match target {
            PleTarget::Slot(_, _, pos) => (pos + i) as i32,
            PleTarget::Batch(s) => s[i].pos as i32,
        },
    )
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
    let (v, f32_out, out, vals, ids) = (
        lm.out_features,
        ws.logits_f32.addr(),
        ws.out_token.addr(),
        ws.argmax_vals.addr(),
        ws.argmax_idxs.addr(),
    );
    list.set_profile_tag(OP_TAG_LM_HEAD_ARGMAX);
    let misc = MiscKernels::new(cat);
    if matches!(lm.quant, WeightQuant::F16 | WeightQuant::Q8G128) {
        crate::lm_head::dispatch_lm_head_f32(
            cat,
            list,
            lm.quant,
            ws.norm.addr(),
            lm.w.addr(),
            lm.s.addr(),
            f32_out,
            (m, v, lm.in_features),
        )?;
        match readout {
            TargetReadout::Argmax if v >= 32_768 => {
                misc.gpu_argmax_f32_2stage(
                    list, f32_out, out, None, vals, ids, m, v, None, NO_WAIT,
                )?;
            }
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
            misc.f16_to_f32(
                list,
                ws.logits_f16.addr(),
                f32_out,
                m as u64 * v as u64,
                None,
                NO_WAIT,
            )?;
        }
    }
    Ok(())
}

/// Output destination for [`readout_batch_lm`].
pub(crate) enum BatchLmOut<'a> {
    TopK64(&'a mut [f32], &'a mut [i32]),
    Argmax(&'a mut [i32]),
}

/// Runs target LM head + D2H copy + sync into `out` using `scratch` (shared by batch decode & verify).
pub(crate) fn readout_batch_lm(
    model: &mut LoadedModel,
    scratch: &mut BatchDecodeScratch,
    m: usize,
    record_metrics: bool,
    t_lm: std::time::Instant,
    out: BatchLmOut<'_>,
) -> Result<(), EngineError> {
    let readout = match out {
        BatchLmOut::TopK64(..) => TargetReadout::TopK64,
        BatchLmOut::Argmax(_) => TargetReadout::Argmax,
    };
    run_target_lm_head(model, m as i32, readout)?;
    let (arena, list, ws) = (&model.workspace_arena, model.runtime.compute()?, model.ws);
    match &out {
        BatchLmOut::TopK64(..) => {
            let nb = m * GPU_VERIFY_TOPK * 4;
            ws.argmax_vals
                .copy_d2h(arena, list, &mut scratch.h_topk_vals, 0, nb, None, NO_WAIT)?;
            ws.argmax_idxs
                .copy_d2h(arena, list, &mut scratch.h_topk_ids, 0, nb, None, NO_WAIT)?;
        }
        BatchLmOut::Argmax(_) => {
            ws.out_token.copy_d2h(
                arena,
                list,
                &mut scratch.h_topk_ids,
                0,
                m * 4,
                None,
                NO_WAIT,
            )?;
        }
    }
    list.synchronize()?;
    match out {
        BatchLmOut::TopK64(vals, ids) => scratch.copy_topk64_slices(m, Some(vals), Some(ids)),
        BatchLmOut::Argmax(ids) => {
            ids[..m].copy_from_slice(bytemuck::cast_slice(
                &scratch.h_topk_ids.as_bytes()[..m * 4],
            ));
        }
    }
    if record_metrics {
        model.step_tracker.record(StepEvent::LmHead(t_lm.elapsed()));
    }
    Ok(())
}

/// Runs Final 4-stream collapse (`final_dhc` or mean `[0.25; 4]`) -> FinalNorm -> LM Head -> Argmax/Logits.
pub fn run_last_token_lm_head(
    model: &mut LoadedModel,
    last_x_hc: DevSlice,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    let (ws, v) = (model.ws, model.config.active_lm_head_vocab as usize);
    run_final_hc_norm(model, last_x_hc, 1)?;
    run_target_lm_head(
        model,
        1,
        if want_logits {
            TargetReadout::Logits
        } else {
            TargetReadout::Argmax
        },
    )?;
    let (arena, l) = (&model.workspace_arena, model.runtime.compute()?);
    if !want_logits {
        ws.out_token
            .copy_d2h(arena, l, &mut model.staging.h_out_tok, 0, 4, None, NO_WAIT)?;
        l.synchronize()?;
        let b: [u8; 4] = model.staging.h_out_tok.as_bytes()[..4]
            .try_into()
            .map_err(|_| EngineError::Runtime("invalid out_token bytes".into()))?;
        return Ok((i32::from_le_bytes(b), None));
    }
    let nb = v * 4;
    ws.logits_f32
        .copy_d2h(arena, l, &mut model.staging.h_logits, 0, nb, None, NO_WAIT)?;
    l.synchronize()?;
    let logits: Vec<f32> = bytemuck::cast_slice(&model.staging.h_logits.as_bytes()[..nb]).to_vec();
    Ok((argmax_tie_smallest(&logits), Some(logits)))
}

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

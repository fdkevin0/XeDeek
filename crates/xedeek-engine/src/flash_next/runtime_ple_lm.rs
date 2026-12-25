//! Layer-1 PLE N-gram execution and Final LM Head / argmax helpers.

use xedeek_core::WeightQuant;
use xedeek_l0::{Event, MiscKernels};

pub(crate) use crate::causal_target::argmax_tie_smallest;
use crate::flash_next::model_config_types::{OP_TAG_LM_HEAD_ARGMAX, OP_TAG_PLE_EMBED};
use crate::flash_next::model_types::{DevSlice, LoadedModel, MAX_FLASH_NEXT_BATCH_SIZE};
use crate::flash_next::prep::ple_table::PleNgramWindow;
use crate::flash_next::runtime_ops::run_hc_input_norm;
use crate::EngineError;

const NO_WAIT: &[&Event] = &[];

/// Per-slot token descriptor for batched Layer-1 PLE staging (`M = B` decode).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PleSlotInput {
    pub slot_id: usize,
    pub tok_id: i32,
    pub pos: usize,
}

#[derive(Clone, Copy)]
pub(crate) enum PleTarget<'a> {
    Slot(usize, &'a [i32], usize),
    Batch(&'a [PleSlotInput]),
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
    slots: &[PleSlotInput],
) -> [PleNgramWindow; MAX_FLASH_NEXT_BATCH_SIZE] {
    let mut wins = [PleNgramWindow::default(); MAX_FLASH_NEXT_BATCH_SIZE];
    for (dst, &s) in wins.iter_mut().zip(slots) {
        *dst = ple_ngram_window_for_slot(s.tok_id, model.slots[s.slot_id].tok_hist, s.pos);
    }
    wins
}

fn launch_ple_gpu(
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
        .as_deref()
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
    l.set_profile_tag(OP_TAG_PLE_EMBED);
    ws.ple_emb.copy_h2d(
        arena,
        l,
        &model.staging.h_ple_emb,
        0,
        count * h * 2,
        None,
        NO_WAIT,
    )?;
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
        MiscKernels::new(cat).real_ple_gate_conv_add(
            l,
            &xedeek_l0::RealPleGateConvAddParams {
                ple_key: ws.ple_key.offset_bytes(i * 8 * h).addr,
                ple_val: ws.ple_val.offset_bytes(i * 2 * h).addr,
                x_hc_inout: ws.x_hc.offset_bytes(i * 8 * h).addr,
                norm_key_w: nk,
                norm_query_w: nq,
                norm_conv_w: nc,
                conv_w: cw,
                conv_hist: hist_at(i),
                hidden: h_i,
                eps,
                ..Default::default()
            },
            pos_at(i),
        )?;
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
        PleStage::Prefetch => match target {
            PleTarget::Slot(slot, toks, pos) => {
                let hist = model.slots[slot].tok_hist;
                let Some(rp) = model.ple.as_deref_mut() else {
                    return Ok(());
                };
                rp.cache
                    .begin_direct_prefetch_tokens(&rp.backing, &rp.meta, hist, toks, pos)
            }
            PleTarget::Batch(slots) => {
                let wins = batch_windows(model, slots);
                let Some(rp) = model.ple.as_deref_mut() else {
                    return Ok(());
                };
                rp.cache
                    .begin_direct_prefetch_windows(&rp.backing, &rp.meta, &wins[..count])
            }
        },
        PleStage::Host => {
            let h = model.config.hidden_size as usize;
            let hist_or_wins = match target {
                PleTarget::Slot(slot, _, _) => Ok(model.slots[slot].tok_hist),
                PleTarget::Batch(slots) => Err(batch_windows(model, slots)),
            };
            let rp = model
                .ple
                .as_deref_mut()
                .ok_or(EngineError::InvalidPle("missing real_ple state"))?;
            let out: &mut [u16] =
                &mut bytemuck::cast_slice_mut(model.staging.h_ple_emb.as_bytes_mut())[..count * h];
            match (target, hist_or_wins) {
                (PleTarget::Slot(_, toks, pos), Ok(hist)) => {
                    rp.cache
                        .stage_batch_f16(&rp.backing, &rp.meta, hist, toks, pos, h, out)
                }
                (_, Err(wins)) => {
                    rp.cache
                        .stage_windows_f16(&rp.backing, &rp.meta, &wins[..count], h, out)
                }
                _ => Ok(()),
            }
        }
        PleStage::Gpu => match target {
            PleTarget::Slot(slot, _, pos) => {
                let hist = model.slots[slot].ple_conv_hist.addr;
                launch_ple_gpu(model, count, |_| hist, |i| (pos + i) as i32)
            }
            PleTarget::Batch(slots) => {
                let mut addrs = [0u64; MAX_FLASH_NEXT_BATCH_SIZE];
                for (dst, &s) in addrs.iter_mut().zip(slots) {
                    *dst = model.slots[s.slot_id].ple_conv_hist.addr;
                }
                launch_ple_gpu(model, count, |i| addrs[i], |i| slots[i].pos as i32)
            }
        },
        PleStage::Full => {
            run_ple(model, target, PleStage::Host)?;
            run_ple(model, target, PleStage::Gpu)
        }
    }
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
pub fn run_last_token_lm_head(
    model: &mut LoadedModel,
    last_x_hc: DevSlice,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    let (ws, v, final_dhc) = (
        model.ws,
        model.config.active_lm_head_vocab as usize,
        model.final_dhc,
    );
    run_hc_input_norm(
        model,
        &final_dhc,
        model.mean_hc_weights,
        None,
        model.final_norm,
        last_x_hc,
        1,
        false,
        true,
    )?;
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

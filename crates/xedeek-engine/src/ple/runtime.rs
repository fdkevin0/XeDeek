//! Layer-1 PLE N-gram host prefetch/staging and GPU projection + causal conv-add execution.

use xedeek_core::ModelConfig;
use xedeek_gpu::{
    ComputeSink, DeviceArena, Event, KernelCatalog, L0Runtime, MiscKernels, PinnedHostBuffer,
};

use super::table::{PleNgramWindow, PleTableState};
use crate::causal_target::DevSlice;
use crate::linear_dispatch::LinearWeight;
use crate::telemetry::op_profiler::OP_TAG_PLE_EMBED;
use crate::EngineError;

const NO_WAIT: &[&Event] = &[];
/// Maximum concurrent decode slots supported in one batched PLE step.
pub(crate) const MAX_PLE_BATCH_SLOTS: usize = 8;

/// Per-slot input descriptor for one batched `M = B` (`k = 0`) decode step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeSlotInput {
    /// Physical state slot index (`0..max_batch_size`).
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

/// Workspace device slices required by Layer-1 PLE GPU dispatch.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PleWsSlices {
    pub(crate) ple_emb: DevSlice,
    pub(crate) ple_key: DevSlice,
    pub(crate) ple_val: DevSlice,
    pub(crate) x_hc: DevSlice,
}

/// GPU-side PLE projection and causal conv-add weights (shared between live runtime and offline tests).
#[derive(Clone, Copy)]
pub(crate) struct PleGpuWeights {
    pub(crate) key_proj: LinearWeight,
    pub(crate) val_proj: LinearWeight,
    pub(crate) norms: [u64; 4], // [norm_key_w, norm_query_w, norm_conv_w, conv_w]
}

/// Concrete borrowed execution environment for Layer-1 PLE host staging and GPU dispatch.
pub(crate) struct PleExecEnv<'a> {
    pub(crate) cfg: &'a ModelConfig,
    pub(crate) catalog: &'a KernelCatalog,
    pub(crate) weight_arena: &'a DeviceArena,
    pub(crate) workspace_arena: &'a mut DeviceArena,
    pub(crate) ws: PleWsSlices,
    pub(crate) runtime: &'a mut L0Runtime,
    pub(crate) h_ple_emb: &'a mut PinnedHostBuffer,
    pub(crate) ple: Option<&'a mut PleTableState>,
    pub(crate) slot_tok_hists: [[i32; 2]; MAX_PLE_BATCH_SLOTS],
    pub(crate) slot_conv_addrs: [u64; MAX_PLE_BATCH_SLOTS],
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
    cfg: &ModelConfig,
    slot_tok_hists: &[[i32; 2]; MAX_PLE_BATCH_SLOTS],
    slots: &[DecodeSlotInput],
) -> [PleNgramWindow; MAX_PLE_BATCH_SLOTS] {
    let vmax = cfg.vocab_size.saturating_sub(1) as i32;
    let mut wins = [PleNgramWindow::default(); MAX_PLE_BATCH_SLOTS];
    for (dst, &s) in wins.iter_mut().zip(slots) {
        *dst = ple_ngram_window_for_slot(s.tok_id.clamp(0, vmax), slot_tok_hists[s.slot_id], s.pos);
    }
    wins
}

/// Dispatches PLE `key_proj`, `val_proj`, and per-token `real_ple_gate_conv_add` on `sink`.
pub(crate) fn dispatch_ple_gpu_kernels<S: ComputeSink + ?Sized>(
    (cat, cfg, w_arena, ws): (&KernelCatalog, &ModelConfig, &DeviceArena, PleWsSlices),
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
    sink.append_barrier()?;
    let misc = MiscKernels::new(cat);
    for i in 0..count {
        if i > 0 {
            sink.append_barrier()?;
        }
        let p = xedeek_gpu::RealPleGateConvAddParams {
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

impl PleExecEnv<'_> {
    /// Runs Layer-1 Real PLE prefetch, host staging, GPU projection+conv+add, or full host+GPU step.
    pub(crate) fn run(
        &mut self,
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
            PleStage::Prefetch | PleStage::Host => self.run_host(target, stage, count),
            PleStage::Gpu => self.run_gpu(target, count),
            PleStage::Full => {
                self.run_host(target, PleStage::Host, count)?;
                self.run_gpu(target, count)
            }
        }
    }

    fn run_host(
        &mut self,
        target: PleTarget<'_>,
        stage: PleStage,
        count: usize,
    ) -> Result<(), EngineError> {
        let ctx = match target {
            PleTarget::Slot(slot, toks, pos) => Ok((self.slot_tok_hists[slot], toks, pos)),
            PleTarget::Batch(slots) => Err(batch_windows(self.cfg, &self.slot_tok_hists, slots)),
        };
        let h = self.cfg.hidden_size as usize;
        let Some(rp) = self.ple.as_deref_mut() else {
            return if matches!(stage, PleStage::Prefetch) {
                Ok(())
            } else {
                Err(EngineError::InvalidPle("missing real_ple state"))
            };
        };
        match (stage, ctx) {
            (PleStage::Prefetch, Ok((hist, toks, pos))) => {
                rp.cache
                    .begin_direct_prefetch_tokens(&rp.backing, &rp.meta, hist, toks, pos)?;
            }
            (PleStage::Prefetch, Err(wins)) => {
                rp.cache
                    .begin_direct_prefetch_windows(&rp.backing, &rp.meta, &wins[..count])?;
            }
            (_, ctx) => {
                let out: &mut [u16] =
                    &mut bytemuck::cast_slice_mut(self.h_ple_emb.as_bytes_mut())[..count * h];
                match ctx {
                    Ok((hist, toks, pos)) => {
                        rp.cache
                            .stage_batch_f16(&rp.backing, &rp.meta, hist, toks, pos, h, out)?;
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
        Ok(())
    }

    fn run_gpu(&mut self, target: PleTarget<'_>, count: usize) -> Result<(), EngineError> {
        let (h, ws) = (self.cfg.hidden_size as usize, self.ws);
        let rp = self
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
        let addrs = &self.slot_conv_addrs;
        let l = self.runtime.compute()?;
        l.set_profile_tag(OP_TAG_PLE_EMBED);
        ws.ple_emb.copy_h2d(
            self.workspace_arena,
            l,
            self.h_ple_emb,
            0,
            count * h * 2,
            None,
            NO_WAIT,
        )?;
        dispatch_ple_gpu_kernels(
            (self.catalog, self.cfg, self.weight_arena, ws),
            l,
            self.workspace_arena,
            w,
            count,
            |i| match target {
                PleTarget::Slot(slot, ..) => addrs[slot],
                PleTarget::Batch(s) => addrs[s[i].slot_id],
            },
            |i| match target {
                PleTarget::Slot(_, _, pos) => (pos + i) as i32,
                PleTarget::Batch(s) => s[i].pos as i32,
            },
        )
    }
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

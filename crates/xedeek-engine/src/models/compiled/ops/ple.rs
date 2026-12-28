//! Stateless Per-Layer Embedding (`PLE`) N-gram dispatcher backed directly by
//! [`crate::ple::runtime::PleExecEnv`] and [`crate::state::StateArena`].

use crate::ple::runtime::{PleExecEnv, PleStage, PleTarget, PleWsSlices, MAX_PLE_BATCH_SLOTS};
use crate::EngineError;

use super::super::CompiledEngine;

impl CompiledEngine {
    /// Returns `true` when Layer-1+ PLE host prefetch overlaps Layer-0 compute on DHC-4 models.
    #[inline]
    #[must_use]
    pub(crate) fn ple_overlap_active(&self) -> bool {
        let l = self.cfg.residual.ple_layer as usize;
        l >= 1 && l < self.dhc_hc.len() && self.ple.is_some() && self.dhc_hc[l][0].dhc.active
    }

    /// Runs PLE prefetch, host staging, GPU projection+conv+add, or full step on `self`.
    pub(crate) fn run_ple_stage(
        &mut self,
        target: PleTarget<'_>,
        stage: PleStage,
    ) -> Result<(), EngineError> {
        let Some(h_ple_emb) = self.h_ple_emb.as_mut() else {
            return Ok(());
        };
        let (mut hists, mut addrs) = (
            [[0i32; 2]; MAX_PLE_BATCH_SLOTS],
            [0u64; MAX_PLE_BATCH_SLOTS],
        );
        if let Some(ple_id) = self.planes.ple {
            for slot in 0..self.max_slots.min(MAX_PLE_BATCH_SLOTS) {
                hists[slot] = self.slot_tok_hist[slot];
                if let Some(sl) = self.state_arena.slice(ple_id, slot) {
                    addrs[slot] = sl.addr();
                }
            }
        }
        PleExecEnv {
            cfg: &self.cfg,
            catalog: &self.catalog,
            weight_arena: &self.weight_arena,
            workspace_arena: &mut self.ws_arena,
            ws: PleWsSlices {
                ple_emb: self.ws.d_ple_emb,
                ple_key: self.ws.d_ple_key,
                ple_val: self.ws.d_ple_val,
                x_hc: self.ws.d_xhc,
            },
            runtime: &mut self.runtime,
            h_ple_emb,
            ple: self.ple.as_deref_mut(),
            slot_tok_hists: hists,
            slot_conv_addrs: addrs,
        }
        .run(target, stage)
    }
}

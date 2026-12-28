//! Stateless Per-Layer Embedding (`PLE`) N-gram dispatcher backed directly by
//! [`crate::ple::runtime::PleExecEnv`] and [`crate::state::StateArena`].

use crate::ple::runtime::{PleExecEnv, PleStage, PleTarget, PleWsSlices, MAX_PLE_BATCH_SLOTS};
use crate::EngineError;

use super::super::CompiledEngine;

/// Returns `true` when Layer-1+ PLE host prefetch overlaps Layer-0 compute on DHC-4 models.
#[inline]
#[must_use]
pub(crate) fn ple_overlap_active(engine: &CompiledEngine) -> bool {
    let l = engine.cfg.residual.ple_layer as usize;
    l >= 1
        && l < engine.dhc_hc.len()
        && engine.ple.is_some()
        && engine.dhc_hc[l][0].dhc.active
}

/// Runs PLE prefetch, host staging, GPU projection+conv+add, or full step on `engine`.
pub(crate) fn run_ple_stage(
    engine: &mut CompiledEngine,
    target: PleTarget<'_>,
    stage: PleStage,
) -> Result<(), EngineError> {
    let Some(h_ple_emb) = engine.h_ple_emb.as_mut() else {
        return Ok(());
    };
    let (mut hists, mut addrs) = (
        [[0i32; 2]; MAX_PLE_BATCH_SLOTS],
        [0u64; MAX_PLE_BATCH_SLOTS],
    );
    if let Some(ple_id) = engine.planes.ple {
        for slot in 0..engine.max_slots.min(MAX_PLE_BATCH_SLOTS) {
            hists[slot] = engine.slot_tok_hist[slot];
            if let Some(sl) = engine.state_arena.slice(ple_id, slot) {
                addrs[slot] = sl.addr();
            }
        }
    }
    PleExecEnv {
        cfg: &engine.cfg,
        catalog: &engine.catalog,
        weight_arena: &engine.weight_arena,
        workspace_arena: &mut engine.ws_arena,
        ws: PleWsSlices {
            ple_emb: engine.ws.d_ple_emb,
            ple_key: engine.ws.d_ple_key,
            ple_val: engine.ws.d_ple_val,
            x_hc: engine.ws.d_xhc,
        },
        runtime: &mut engine.runtime,
        h_ple_emb,
        ple: engine.ple.as_deref_mut(),
        slot_tok_hists: hists,
        slot_conv_addrs: addrs,
    }
    .run(target, stage)
}

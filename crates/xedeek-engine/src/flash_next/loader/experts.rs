//! Expert hot/cold staging helpers, prompt hot-fill, and slot table assembly.

use std::path::Path;

use xedeek_hf::PackedExpertBank;
use xedeek_l0::{DeviceArena, Event, EventPool, ImmediateList, L0Context, PinnedHostBuffer};

use crate::causal_target::{split_expert_bank, ExpertByteLens};
use crate::flash_next::model_types::{DevSlice, HostLayerColdExperts, LoadedModel, RoutedExperts};
use crate::flash_next::moe_exec::{
    stage_and_copy_expert_swap, ExpertSwapBuffers, ExpertSwapPayload, HotExpertSlices,
    INDIRECT_SLOT,
};
pub(crate) use crate::flash_next::prep::hot_order::{
    seed_layer_hot_order, try_load_persisted_hot_order, PersistedHotOrder,
};
use crate::policy::residency::{prompt_fill_swap_budget, SwapDecision};
use crate::EngineError;

const NO_WAIT: &[&Event] = &[];

/// Moves packed per-layer MoE expert banks into [`HostLayerColdExperts`] and returns optional NVFP4 scales.
pub(super) fn cold_experts_from_banks(
    gu_bank: PackedExpertBank,
    dn_bank: PackedExpertBank,
    spill_dir: Option<&Path>,
) -> Result<(HostLayerColdExperts, Vec<f32>, Vec<f32>), EngineError> {
    let ((gq, gs, gn, ggs), (dq, ds, dn, dgs)) =
        (split_expert_bank(gu_bank), split_expert_bank(dn_bank));
    let cold = match spill_dir {
        Some(d) => HostLayerColdExperts::from_tmpfile_mmap(d, &gq, &gs, &gn, &dq, &ds, &dn)?,
        None => HostLayerColdExperts::from_heap(gq, gs, gn, dq, ds, dn),
    };
    Ok((cold, ggs, dgs))
}

/// The address table is immutable. Promotions exchange the contents of two physical slots.
pub(super) fn map_cold_slots(
    ctx: &L0Context,
    src: &HostLayerColdExperts,
    row: &mut [i16],
    hot: HotExpertSlices,
    lens: ExpertByteLens,
    hot_slots: usize,
) -> Result<(PinnedHostBuffer, Vec<u64>), EngineError> {
    let n = row.len();
    let mut host = PinnedHostBuffer::alloc_aligned(ctx, (n - hot_slots) * lens.total_bytes())?;
    let mut planes = vec![0u64; 4 * n];
    let mut next = hot_slots;
    let sizes = lens.as_bytes_array();
    for (eid, slot) in row.iter_mut().enumerate() {
        if *slot >= 0 {
            let i = *slot as usize;
            for (k, bytes) in sizes.into_iter().enumerate() {
                planes[k * n + i] = hot.as_swap_array()[k].addr + (i * bytes) as u64;
            }
        } else {
            let mut offset = (next - hot_slots) * lens.total_bytes();
            for (k, bytes) in src.view_raw_bytes(eid, lens)?.into_iter().enumerate() {
                planes[k * n + next] =
                    crate::flash_next::runtime_ops::pinned_addr(&host) + offset as u64;
                host.as_bytes_mut()[offset..offset + bytes.len()].copy_from_slice(bytes);
                offset += bytes.len();
            }
            *slot = next as i16;
            next += 1;
        }
        *slot += INDIRECT_SLOT;
    }
    Ok((host, planes))
}

/// Double-buffered pinned staging + sync events for async per-layer hot expert H2D upload.
pub(super) struct HotUploadBufs([PinnedHostBuffer; 2], [Event; 2], [bool; 2]);

impl HotUploadBufs {
    pub(super) fn new(ctx: &L0Context, max_hot_b: usize) -> Result<Option<Self>, EngineError> {
        if max_hot_b == 0 {
            return Ok(None);
        }
        let p = || PinnedHostBuffer::alloc_aligned(ctx, max_hot_b);
        let pool = EventPool::new(ctx, 2)?;
        let ev = [pool.create_event()?, pool.create_event()?];
        Ok(Some(Self([p()?, p()?], ev, [false, false])))
    }

    pub(super) fn upload_layer(
        &mut self,
        layer: usize,
        owners: &[u32],
        cold: &HostLayerColdExperts,
        lens: ExpertByteLens,
        hot: [DevSlice; 4],
        arena: &mut DeviceArena,
        list: &mut ImmediateList,
    ) -> Result<(), EngineError> {
        let (b, lcap) = (layer & 1, owners.len());
        if self.2[b] {
            self.1[b].wait()?;
            self.1[b].reset()?;
            self.2[b] = false;
        }
        let pl = lens.as_bytes_array();
        let po = [
            0,
            lcap * pl[0],
            lcap * (pl[0] + pl[1]),
            lcap * (pl[0] + pl[1] + pl[2]),
        ];
        let dst = self.0[b].as_bytes_mut();
        for (s, &owner) in owners.iter().enumerate() {
            let raws = cold.view_raw_bytes(owner as usize, lens)?;
            for i in 0..4 {
                let off = po[i] + s * pl[i];
                dst[off..off + pl[i]].copy_from_slice(raws[i]);
            }
        }
        for i in 0..4 {
            let (sig, off, len) = ((i == 3).then_some(&self.1[b]), po[i], lcap * pl[i]);
            hot[i].copy_h2d(arena, list, &self.0[b], off, len, sig, NO_WAIT)?;
        }
        self.2[b] = true;
        Ok(())
    }
}

/// Queue & residency-accounting mode for [`execute_expert_swap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExpertSwapMode {
    /// Prompt hot-fill on the compute queue (`commit_swap(..., true)`).
    PromptFill,
    /// Online decode promotion on the compute queue (`begin_swap` + `finish_swap`).
    DecodeCompute,
    /// Speculative verify promotion on the async copy queue (`begin_swap` + `finish_swap`).
    VerifyCopy,
}

/// Uploads one promoted expert to VRAM, updates `residency` and `h_slot_table`, and stages `d_slot_table` H2D.
pub(crate) fn execute_expert_swap(
    model: &mut LoadedModel,
    dec: &SwapDecision,
    mode: ExpertSwapMode,
    promo_ev_pending: &mut bool,
) -> Result<(), EngineError> {
    if *promo_ev_pending {
        model.ev_promo.wait()?;
        *promo_ev_pending = false;
    }
    let swap = model.residency.prepare_swap(dec)?;
    let (l, eid) = (dec.layer_idx as usize, dec.promote_expert as usize);
    let (hot, payload) = match &mut model.expert_banks[l] {
        RoutedExperts::Hybrid(cpu) => {
            let hot = model.layers[l].hot_slices();
            let raws = cpu.view_raw_bytes(eid, model.expert_lens)?;
            let gu_gs = (hot.gu_gs.addr != 0).then(|| {
                let s = &model.layer_experts_gu_gs[l][2 * eid..2 * eid + 2];
                [s[0], s[1]]
            });
            let dn_gs = (hot.dn_gs.addr != 0).then(|| {
                model.layer_experts_dn_gs[l]
                    .get(eid)
                    .copied()
                    .unwrap_or(0.0)
            });
            (hot, ExpertSwapPayload::Packed { raws, gu_gs, dn_gs })
        }
        RoutedExperts::Direct {
            hot,
            cold,
            hot_slots,
        } => (
            *hot,
            ExpertSwapPayload::Exchange {
                cold,
                hot_slots: *hot_slots,
                lens: model.expert_lens,
            },
        ),
    };
    let list = if mode == ExpertSwapMode::VerifyCopy {
        model.runtime.copy()?
    } else {
        model.runtime.compute()?
    };
    stage_and_copy_expert_swap(
        &swap,
        hot,
        payload,
        &mut ExpertSwapBuffers {
            weight_arena: &mut model.weight_arena,
            list,
            h_promo_stage: &mut model.h_promo_stage,
            h_slot_table: &mut model.h_slot_table,
            d_slot_table: &mut model.d_slot_table,
            ev_promo: &model.ev_promo,
        },
        NO_WAIT,
    )?;
    *promo_ev_pending = true;
    if mode == ExpertSwapMode::PromptFill {
        swap.commit(true);
    } else {
        swap.begin();
        model.residency.finish_swap(dec)?;
    }
    Ok(())
}

/// Promotes hot experts identified during prefill (`from_sketch = false`) or prefix restore (`from_sketch = true`).
pub(crate) fn apply_prompt_hot_fill(
    model: &mut LoadedModel,
    from_sketch: bool,
    prompt_tokens: usize,
) -> Result<(), EngineError> {
    if !model.enable_eplb || !model.residency.has_prompt_hot_fill_candidates(from_sketch) {
        return Ok(());
    }
    let (num_e, mut decisions, mut pend) = (model.config.num_experts as usize, Vec::new(), false);
    let is_cold = !from_sketch && model.residency.is_cold_warmup();
    for l in 0..model.layers.len() {
        let lcap = model.layer_hot_caps[l] as usize;
        let max_sw = if lcap == 0 || lcap >= num_e {
            0
        } else {
            prompt_fill_swap_budget(lcap, prompt_tokens, is_cold)
        };
        if max_sw == 0 {
            continue;
        }
        model
            .residency
            .plan_prompt_hot_fill(l as u32, max_sw, &mut decisions, from_sketch)?;
        for dec in &decisions {
            execute_expert_swap(model, dec, ExpertSwapMode::PromptFill, &mut pend)?;
        }
    }
    if pend {
        model.ev_promo.wait()?;
    }
    Ok(())
}

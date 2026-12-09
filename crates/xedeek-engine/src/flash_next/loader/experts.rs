//! Expert hot/cold staging helpers, prompt hot-fill, and slot table assembly.

use std::path::Path;

use half::f16;
use xedeek_core::TensorDType;
use xedeek_cpu_moe::MoeWeightFormat;
use xedeek_hf::PackedExpertBank;
use xedeek_l0::{DeviceArena, Event, EventPool, ImmediateList, L0Context, PinnedHostBuffer};

use crate::causal_target::ExpertByteLens;
use crate::flash_next::model_types::{DevSlice, HostLayerColdExperts, LoadedModel};
pub(crate) use crate::flash_next::prep::hot_order::{
    resolve_persisted_layer_order, try_load_persisted_hot_order, PersistedHotOrder,
};
use crate::policy::residency::{prompt_fill_swap_budget, SwapDecision};
use crate::policy::ExpertResidencyTracker;
use crate::EngineError;

const NO_WAIT: &[&Event] = &[];

/// Converts [`TensorDType`] into [`MoeWeightFormat`].
pub(crate) fn dtype_to_moe_fmt(dt: TensorDType) -> Result<MoeWeightFormat, EngineError> {
    match dt {
        TensorDType::W3A16G64 => Ok(MoeWeightFormat::W3A16G64),
        TensorDType::W4A16G128 => Ok(MoeWeightFormat::W4A16G128),
        other => Err(EngineError::Runtime(format!(
            "unsupported MoE weight dtype {other:?}"
        ))),
    }
}

/// Seeds initial hot expert ordering from persisted `hot_order_*.bin`, router bias, or router norm.
pub(super) fn seed_layer_hot_order(
    residency: &mut ExpertResidencyTracker,
    layer: usize,
    num_e: usize,
    hidden: usize,
    rw_bytes: &[u8],
    rb_bytes: Option<&[u8]>,
    persisted: Option<&PersistedHotOrder>,
) -> Result<(), EngineError> {
    if let Some(order) = resolve_persisted_layer_order(layer, num_e, persisted) {
        return Ok(residency.init_hot_order(layer as u32, &order)?);
    }
    let scores: Vec<f32> = if let Some(rb) = rb_bytes.filter(|b| b.len() >= num_e * 4) {
        rb.as_chunks::<4>()
            .0
            .iter()
            .take(num_e)
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    } else {
        (0..num_e)
            .map(|e| {
                let r = &rw_bytes[e * hidden * 2..(e + 1) * hidden * 2];
                r.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16::from_bits(u16::from_le_bytes(*c)).to_f32().powi(2))
                    .sum()
            })
            .collect()
    };
    let mut order: Vec<u32> = (0..num_e as u32).collect();
    order.sort_by(|&a, &b| {
        scores[b as usize]
            .total_cmp(&scores[a as usize])
            .then(a.cmp(&b))
    });
    Ok(residency.init_heuristic_hot_order(layer as u32, &order)?)
}

fn unpack_bank(bank: PackedExpertBank) -> (Vec<u32>, Vec<u16>, Vec<u8>, Vec<f32>) {
    match bank {
        PackedExpertBank::W4a16 { qw, sc, .. } | PackedExpertBank::W3a16 { qw, sc, .. } => {
            (qw, sc, Vec::new(), Vec::new())
        }
        PackedExpertBank::Nvfp4 {
            qw,
            sc,
            global_scales,
            ..
        } => (qw, Vec::new(), sc, global_scales),
    }
}

/// Moves packed per-layer MoE expert banks into [`HostLayerColdExperts`] and returns optional NVFP4 scales.
pub(super) fn cold_experts_from_banks(
    gu_bank: PackedExpertBank,
    dn_bank: PackedExpertBank,
    spill_dir: Option<&Path>,
) -> Result<(HostLayerColdExperts, Vec<f32>, Vec<f32>), EngineError> {
    let ((gq, gs, gn, ggs), (dq, ds, dn, dgs)) = (unpack_bank(gu_bank), unpack_bank(dn_bank));
    let cold = match spill_dir {
        Some(d) => HostLayerColdExperts::from_tmpfile_mmap(d, &gq, &gs, &gn, &dq, &ds, &dn)?,
        None => HostLayerColdExperts::from_heap(gq, gs, gn, dq, ds, dn),
    };
    Ok((cold, ggs, dgs))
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
        let pl = [lens.gu_qw, lens.gu_sc, lens.dn_qw, lens.dn_sc];
        let po = [
            0,
            lcap * pl[0],
            lcap * (pl[0] + pl[1]),
            lcap * (pl[0] + pl[1] + pl[2]),
        ];
        let dst = self.0[b].as_bytes_mut();
        for (s, &owner) in owners.iter().enumerate() {
            let raws = cold.view_raw_bytes(owner as usize, pl[0], pl[1], pl[2], pl[3])?;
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
    let (l, num_e, eid) = (
        dec.layer_idx as usize,
        model.config.num_experts as usize,
        dec.promote_expert as usize,
    );
    let pl = [
        model.gu_qw_u32 * 4,
        model.gu_sc_bytes,
        model.dn_qw_u32 * 4,
        model.dn_sc_bytes,
    ];
    let raws = model.host_layers[l].view_raw_bytes(eid, pl[0], pl[1], pl[2], pl[3])?;
    let dl = &model.layers[l];
    let gg: &[u8] = if dl.hot_gu_gs.addr != 0 {
        bytemuck::cast_slice(&model.layer_experts_gu_gs[l][2 * eid..2 * eid + 2])
    } else {
        &[]
    };
    let dg_b = model.layer_experts_dn_gs[l]
        .get(eid)
        .copied()
        .unwrap_or(0.0)
        .to_le_bytes();
    let dg: &[u8] = if dl.hot_dn_gs.addr != 0 { &dg_b } else { &[] };
    let dsts = [
        dl.hot_gu_qw,
        dl.hot_gu_sc,
        dl.hot_dn_qw,
        dl.hot_dn_sc,
        dl.hot_gu_gs,
        dl.hot_dn_gs,
    ];
    let srcs = [raws[0], raws[1], raws[2], raws[3], gg, dg];
    let (mut offs, mut lens, mut used) = ([0usize; 6], [0usize; 6], 0usize);
    let st = model.h_promo_stage.as_bytes_mut();
    for i in 0..6 {
        (offs[i], lens[i]) = (used, srcs[i].len());
        st[used..used + lens[i]].copy_from_slice(srcs[i]);
        used += lens[i];
    }

    let slot = dec.vram_slot as usize;
    let list = if mode == ExpertSwapMode::VerifyCopy {
        model.runtime.copy()?
    } else {
        model.runtime.compute()?
    };
    let (arena, stg) = (&mut model.weight_arena, &model.h_promo_stage);
    for i in 0..6 {
        let (o, n) = (offs[i], lens[i]);
        if n > 0 {
            let d = dsts[i].offset_bytes(slot * n);
            d.copy_h2d(arena, list, stg, o, n, None, NO_WAIT)?;
        }
    }
    if mode == ExpertSwapMode::PromptFill {
        model.residency.commit_swap(dec, true)?;
    } else {
        model.residency.begin_swap(dec)?;
        model.residency.finish_swap(dec)?;
    }

    let (rb, rlen) = (l * num_e, num_e * 2);
    (
        model.h_slot_table[rb + dec.evict_expert as usize],
        model.h_slot_table[rb + eid],
    ) = (-1, dec.vram_slot);
    let roff = if model.h_promo_stage.len() >= used + rlen {
        used
    } else {
        list.synchronize()?;
        0
    };
    let row_b: &[u8] = bytemuck::cast_slice(&model.h_slot_table[rb..rb + num_e]);
    model.h_promo_stage.as_bytes_mut()[roff..roff + rlen].copy_from_slice(row_b);
    model.ev_promo.reset()?;
    let (dst, stg, ev) = (
        &mut model.d_slot_table,
        &model.h_promo_stage,
        Some(&model.ev_promo),
    );
    list.copy_h2d_at(dst, rb * 2, stg, roff, rlen, ev, NO_WAIT)?;
    *promo_ev_pending = true;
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

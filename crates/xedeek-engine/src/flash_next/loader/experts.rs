//! Expert hot/cold staging helpers, prompt hot-fill, and slot table assembly.

use std::path::Path;

use crate::policy::residency::{prompt_fill_swap_budget, SwapDecision};
use crate::policy::ExpertResidencyTracker;
use half::f16;
use xedeek_core::TensorDType;
use xedeek_cpu_moe::MoeWeightFormat;
use xedeek_hf::PackedExpertBank;
use xedeek_l0::{DeviceArena, Event, ImmediateList, PinnedHostBuffer};

use crate::flash_next::model_types::{DevSlice, HostLayerColdExperts, LoadedModel};
pub(crate) use crate::flash_next::prep::hot_order::{
    parse_persisted_hot_order, resolve_persisted_layer_order, PersistedHotOrder,
};
use crate::EngineError;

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
pub(crate) fn seed_layer_hot_order(
    residency: &mut ExpertResidencyTracker,
    layer: usize,
    num_experts: usize,
    hidden: usize,
    rw_bytes: &[u8],
    rb_bytes: Option<&[u8]>,
    persisted: Option<&PersistedHotOrder>,
) -> Result<(), EngineError> {
    if let Some(order) = resolve_persisted_layer_order(layer, num_experts, persisted) {
        residency.init_hot_order(layer as u32, &order)?;
        return Ok(());
    }
    let scores: Vec<f32> = if let Some(rb) = rb_bytes.filter(|b| b.len() >= num_experts * 4) {
        rb.as_chunks::<4>()
            .0
            .iter()
            .take(num_experts)
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    } else {
        (0..num_experts)
            .map(|e| {
                let row = &rw_bytes[e * hidden * 2..(e + 1) * hidden * 2];
                row.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| {
                        let v = f16::from_bits(u16::from_le_bytes(*c)).to_f32();
                        v * v
                    })
                    .sum::<f32>()
            })
            .collect()
    };
    let mut order: Vec<u32> = (0..num_experts as u32).collect();
    order.sort_by(|&a, &b| {
        scores[b as usize]
            .total_cmp(&scores[a as usize])
            .then(a.cmp(&b))
    });
    residency.init_heuristic_hot_order(layer as u32, &order)?;
    Ok(())
}

/// Backing mode selected for `FlashNextMoe` host cold expert weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ColdExpertBacking {
    /// Resident heap `Vec` storage.
    Heap,
    /// Unlinked `O_TMPFILE` read-only file-backed mmap (`MADV_RANDOM`, 0 B persistent residue).
    TmpFileMmap,
}

impl ColdExpertBacking {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Heap => "heap",
            Self::TmpFileMmap => "tmpfile_mmap",
        }
    }
}

/// Optional explicit override parsed from `XEDEEK_COLD_EXPERT_MMAP`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ColdExpertBackingOverride {
    Auto,
    ForceHeap,
    ForceTmpFileMmap,
}

/// Minimum free disk headroom retained beyond the unlinked cold-expert spill size (`4 GiB`).
pub(crate) const COLD_EXPERT_SPILL_DISK_HEADROOM_BYTES: u64 = 4 * 1024 * 1024 * 1024;
/// Auto-mode host RAM threshold (`45%`) when PLE resides in Linux Page Cache (`DirectHfMmap`).
pub(crate) const COLD_EXPERT_RAM_PCT_WITH_PLE_PAGE_CACHE: u64 = 45;
/// Auto-mode host RAM threshold (`75%`) when PLE bypasses Linux Page Cache (`DirectIoUring` or no PLE).
pub(crate) const COLD_EXPERT_RAM_PCT_WITHOUT_PLE_PAGE_CACHE: u64 = 75;

/// Parses `XEDEEK_COLD_EXPERT_MMAP` (`"0"`/`"false"`/`"heap"` vs `"1"`/`"true"`/`"mmap"`/`"tmpfile"`).
#[must_use]
pub(crate) fn parse_cold_expert_backing_override(raw: Option<&str>) -> ColdExpertBackingOverride {
    match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("0" | "false" | "heap") => ColdExpertBackingOverride::ForceHeap,
        Some("1" | "true" | "mmap" | "tmpfile") => ColdExpertBackingOverride::ForceTmpFileMmap,
        _ => ColdExpertBackingOverride::Auto,
    }
}

/// Selects cold-expert host backing (`Heap` vs `TmpFileMmap`) from total cold-expert size,
/// available host RAM, available disk space on the spill filesystem, whether PLE uses Linux
/// Page Cache, and optional env override.
///
/// Auto mode selects `TmpFileMmap` when `total_cold_bytes` exceeds `45%` of `avail_ram`
/// (`ple_uses_page_cache == true`) or `75%` of `avail_ram` (`ple_uses_page_cache == false`, e.g.
/// `O_DIRECT` + `io_uring` PLE or no PLE) and the spill filesystem has at least
/// `total_cold_bytes + 4 GiB` available.
#[must_use]
pub(crate) fn select_cold_expert_backing(
    total_cold_bytes: u64,
    avail_ram_bytes: Option<u64>,
    avail_disk_bytes: Option<u64>,
    ple_uses_page_cache: bool,
    override_mode: ColdExpertBackingOverride,
) -> (ColdExpertBacking, &'static str) {
    if total_cold_bytes == 0 {
        return (ColdExpertBacking::Heap, "empty");
    }
    let required_disk = total_cold_bytes.saturating_add(COLD_EXPERT_SPILL_DISK_HEADROOM_BYTES);
    let has_enough_disk = avail_disk_bytes.is_none_or(|free| free >= required_disk);

    match override_mode {
        ColdExpertBackingOverride::ForceHeap => (ColdExpertBacking::Heap, "env_override_heap"),
        ColdExpertBackingOverride::ForceTmpFileMmap => {
            if has_enough_disk {
                (ColdExpertBacking::TmpFileMmap, "env_override_tmpfile_mmap")
            } else {
                (ColdExpertBacking::Heap, "env_override_insufficient_disk")
            }
        }
        ColdExpertBackingOverride::Auto => {
            let ram_pct = if ple_uses_page_cache {
                COLD_EXPERT_RAM_PCT_WITH_PLE_PAGE_CACHE
            } else {
                COLD_EXPERT_RAM_PCT_WITHOUT_PLE_PAGE_CACHE
            };
            let exceeds_ram_threshold = avail_ram_bytes.is_some_and(|ram| {
                let threshold = (ram / 100) * ram_pct + ((ram % 100) * ram_pct) / 100;
                total_cold_bytes > threshold
            });
            if exceeds_ram_threshold {
                if has_enough_disk {
                    (ColdExpertBacking::TmpFileMmap, "ram_threshold_exceeded")
                } else {
                    (ColdExpertBacking::Heap, "insufficient_disk_fallback")
                }
            } else {
                (ColdExpertBacking::Heap, "fits_in_ram")
            }
        }
    }
}

/// Moves packed per-layer MoE expert banks into [`HostLayerColdExperts`] (either owned heap
/// vectors or an unlinked `O_TMPFILE` mmap inside `spill_dir`) and returns optional NVFP4
/// per-expert global scale vectors.
pub(crate) fn cold_experts_from_banks(
    gu_bank: PackedExpertBank,
    dn_bank: PackedExpertBank,
    spill_dir: Option<&Path>,
) -> Result<(HostLayerColdExperts, Vec<f32>, Vec<f32>), EngineError> {
    let (gu_qw, gu_sc, gu_nv_sc, gu_gs) = match gu_bank {
        PackedExpertBank::W4a16 { qw, sc, .. } | PackedExpertBank::W3a16 { qw, sc, .. } => {
            (qw, sc, Vec::new(), Vec::new())
        }
        PackedExpertBank::Nvfp4 {
            qw,
            sc,
            global_scales,
            ..
        } => (qw, Vec::new(), sc, global_scales),
    };
    let (dn_qw, dn_sc, dn_nv_sc, dn_gs) = match dn_bank {
        PackedExpertBank::W4a16 { qw, sc, .. } | PackedExpertBank::W3a16 { qw, sc, .. } => {
            (qw, sc, Vec::new(), Vec::new())
        }
        PackedExpertBank::Nvfp4 {
            qw,
            sc,
            global_scales,
            ..
        } => (qw, Vec::new(), sc, global_scales),
    };
    let cold = if let Some(dir) = spill_dir {
        // Stream this layer directly into an unlinked `O_TMPFILE` mapping so transient heap
        // vectors drop immediately before the next layer loads.
        HostLayerColdExperts::from_tmpfile_mmap(
            dir, &gu_qw, &gu_sc, &gu_nv_sc, &dn_qw, &dn_sc, &dn_nv_sc,
        )?
    } else {
        HostLayerColdExperts::from_heap(gu_qw, gu_sc, gu_nv_sc, dn_qw, dn_sc, dn_nv_sc)
    };
    Ok((cold, gu_gs, dn_gs))
}

/// Expert payload byte counts shared during hot expert packing.
#[derive(Clone, Copy)]
pub(crate) struct ExpertByteLens {
    pub(crate) gu_qw: usize,
    pub(crate) gu_sc: usize,
    pub(crate) dn_qw: usize,
    pub(crate) dn_sc: usize,
}

/// Packs one layer's hot expert slots into double-buffered pinned host memory and issues async H2D.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors double-buffered async H2D hot-slot staging state"
)]
pub(crate) fn upload_layer_hot_experts(
    layer: usize,
    lcap: usize,
    owners: &[u32],
    cold: &HostLayerColdExperts,
    lens: ExpertByteLens,
    hot_slices: [DevSlice; 4],
    weight_arena: &mut DeviceArena,
    list: &mut ImmediateList,
    stages: &mut [PinnedHostBuffer; 2],
    promo_events: &[Event; 2],
    promo_pending: &mut [bool; 2],
) -> Result<(), EngineError> {
    let b_idx = layer & 1;
    if promo_pending[b_idx] {
        promo_events[b_idx].wait()?;
        promo_events[b_idx].reset()?;
        promo_pending[b_idx] = false;
    }
    let off_gu_qw = 0usize;
    let off_gu_sc = lcap * lens.gu_qw;
    let off_dn_qw = off_gu_sc + lcap * lens.gu_sc;
    let off_dn_sc = off_dn_qw + lcap * lens.dn_qw;

    let dst = stages[b_idx].as_bytes_mut();
    for (s, &owner) in owners.iter().take(lcap).enumerate() {
        let [gu_qw_raw, gu_sc_raw, dn_qw_raw, dn_sc_raw] = cold.view_raw_bytes(
            owner as usize,
            lens.gu_qw,
            lens.gu_sc,
            lens.dn_qw,
            lens.dn_sc,
        )?;
        dst[off_gu_qw + s * lens.gu_qw..off_gu_qw + (s + 1) * lens.gu_qw]
            .copy_from_slice(gu_qw_raw);
        dst[off_gu_sc + s * lens.gu_sc..off_gu_sc + (s + 1) * lens.gu_sc]
            .copy_from_slice(gu_sc_raw);
        dst[off_dn_qw + s * lens.dn_qw..off_dn_qw + (s + 1) * lens.dn_qw]
            .copy_from_slice(dn_qw_raw);
        dst[off_dn_sc + s * lens.dn_sc..off_dn_sc + (s + 1) * lens.dn_sc]
            .copy_from_slice(dn_sc_raw);
    }
    hot_slices[0].copy_h2d(
        weight_arena,
        list,
        &stages[b_idx],
        off_gu_qw,
        lcap * lens.gu_qw,
        None,
        &[],
    )?;
    hot_slices[1].copy_h2d(
        weight_arena,
        list,
        &stages[b_idx],
        off_gu_sc,
        lcap * lens.gu_sc,
        None,
        &[],
    )?;
    hot_slices[2].copy_h2d(
        weight_arena,
        list,
        &stages[b_idx],
        off_dn_qw,
        lcap * lens.dn_qw,
        None,
        &[],
    )?;
    hot_slices[3].copy_h2d(
        weight_arena,
        list,
        &stages[b_idx],
        off_dn_sc,
        lcap * lens.dn_sc,
        Some(&promo_events[b_idx]),
        &[],
    )?;
    promo_pending[b_idx] = true;
    Ok(())
}

/// Uploads one promoted expert to VRAM, updates `residency` and `h_slot_table`, and stages `d_slot_table` H2D.
pub(crate) fn execute_expert_swap(
    model: &mut LoadedModel,
    dec: &SwapDecision,
    is_prompt_fill: bool,
    promo_ev_pending: &mut bool,
) -> Result<(), EngineError> {
    if *promo_ev_pending {
        model.ev_promo.wait()?;
        *promo_ev_pending = false;
    }
    let layer = dec.layer_idx as usize;
    let num_e = model.config.num_experts as usize;
    let (gu_qw_b, gu_sc_b, dn_qw_b, dn_sc_b) = (
        model.gu_qw_u32 * 4,
        model.gu_sc_bytes,
        model.dn_qw_u32 * 4,
        model.dn_sc_bytes,
    );
    let (expert_bytes, row_bytes_len) = (gu_qw_b + gu_sc_b + dn_qw_b + dn_sc_b, num_e * 2);
    let promote_eid = dec.promote_expert as usize;
    let [gu_qw_raw, gu_sc_raw, dn_qw_raw, dn_sc_raw] =
        model.host_layers[layer].view_raw_bytes(promote_eid, gu_qw_b, gu_sc_b, dn_qw_b, dn_sc_b)?;
    let st = model.h_promo_stage.as_bytes_mut();
    st[..gu_qw_b].copy_from_slice(gu_qw_raw);
    st[gu_qw_b..gu_qw_b + gu_sc_b].copy_from_slice(gu_sc_raw);
    st[gu_qw_b + gu_sc_b..gu_qw_b + gu_sc_b + dn_qw_b].copy_from_slice(dn_qw_raw);
    st[gu_qw_b + gu_sc_b + dn_qw_b..expert_bytes].copy_from_slice(dn_sc_raw);
    let mut stage_used = expert_bytes;
    let gu_gs_off = if model.layers[layer].hot_gu_gs.addr != 0 {
        let off = stage_used;
        let g = &model.layer_experts_gu_gs[layer];
        st[off..off + 4].copy_from_slice(&g[2 * promote_eid].to_le_bytes());
        st[off + 4..off + 8].copy_from_slice(&g[2 * promote_eid + 1].to_le_bytes());
        stage_used += 8;
        Some(off)
    } else {
        None
    };
    let dn_gs_off = if model.layers[layer].hot_dn_gs.addr != 0 {
        let off = stage_used;
        let d = &model.layer_experts_dn_gs[layer];
        st[off..off + 4].copy_from_slice(&d[promote_eid].to_le_bytes());
        stage_used += 4;
        Some(off)
    } else {
        None
    };

    let (slot, dl) = (dec.vram_slot as usize, &model.layers[layer]);
    let list = if is_prompt_fill {
        model.runtime.compute()?
    } else {
        model.runtime.copy()?
    };
    dl.hot_gu_qw.offset_bytes(slot * gu_qw_b).copy_h2d(
        &mut model.weight_arena,
        list,
        &model.h_promo_stage,
        0,
        gu_qw_b,
        None,
        &[],
    )?;
    dl.hot_gu_sc.offset_bytes(slot * gu_sc_b).copy_h2d(
        &mut model.weight_arena,
        list,
        &model.h_promo_stage,
        gu_qw_b,
        gu_sc_b,
        None,
        &[],
    )?;
    dl.hot_dn_qw.offset_bytes(slot * dn_qw_b).copy_h2d(
        &mut model.weight_arena,
        list,
        &model.h_promo_stage,
        gu_qw_b + gu_sc_b,
        dn_qw_b,
        None,
        &[],
    )?;
    dl.hot_dn_sc.offset_bytes(slot * dn_sc_b).copy_h2d(
        &mut model.weight_arena,
        list,
        &model.h_promo_stage,
        gu_qw_b + gu_sc_b + dn_qw_b,
        dn_sc_b,
        None,
        &[],
    )?;
    if let Some(off) = gu_gs_off {
        dl.hot_gu_gs.offset_bytes(slot * 8).copy_h2d(
            &mut model.weight_arena,
            list,
            &model.h_promo_stage,
            off,
            8,
            None,
            &[],
        )?;
    }
    if let Some(off) = dn_gs_off {
        dl.hot_dn_gs.offset_bytes(slot * 4).copy_h2d(
            &mut model.weight_arena,
            list,
            &model.h_promo_stage,
            off,
            4,
            None,
            &[],
        )?;
    }

    if is_prompt_fill {
        model.residency.commit_swap(dec, true)?;
    } else {
        model.residency.begin_swap(dec)?;
        model.residency.finish_swap(dec)?;
    }

    let row_base = layer * num_e;
    model.h_slot_table[row_base + (dec.evict_expert as usize)] = -1;
    model.h_slot_table[row_base + (dec.promote_expert as usize)] = dec.vram_slot;
    let row_off = if model.h_promo_stage.len() >= stage_used + row_bytes_len {
        stage_used
    } else {
        list.synchronize()?;
        0
    };
    let row_bytes: &[u8] = bytemuck::cast_slice(&model.h_slot_table[row_base..row_base + num_e]);
    model.h_promo_stage.as_bytes_mut()[row_off..row_off + row_bytes_len].copy_from_slice(row_bytes);
    model.ev_promo.reset()?;
    list.copy_h2d_at(
        &mut model.d_slot_table,
        row_base * 2,
        &model.h_promo_stage,
        row_off,
        row_bytes_len,
        Some(&model.ev_promo),
        &[],
    )?;
    *promo_ev_pending = true;
    Ok(())
}

/// Promotes hot experts identified during prefill (`from_sketch = false`) or prefix restore
/// (`from_sketch = true`) before decode begins.
pub(crate) fn apply_prompt_hot_fill(
    model: &mut LoadedModel,
    from_sketch: bool,
    prompt_tokens: usize,
) -> Result<(), EngineError> {
    if !model.enable_eplb || !model.residency.has_prompt_hot_fill_candidates(from_sketch) {
        return Ok(());
    }
    let num_e = model.config.num_experts as usize;
    let mut decisions: Vec<SwapDecision> = Vec::new();
    let mut promo_pending = false;
    let is_cold_start = !from_sketch && model.residency.is_cold_warmup();
    for l in 0..model.layers.len() {
        let lcap = model.layer_hot_caps[l] as usize;
        if lcap == 0 || lcap >= num_e {
            continue;
        }
        let max_swaps = prompt_fill_swap_budget(lcap, prompt_tokens, is_cold_start);
        if max_swaps == 0 {
            continue;
        }
        model
            .residency
            .plan_prompt_hot_fill(l as u32, max_swaps, &mut decisions, from_sketch)?;
        for dec in &decisions {
            execute_expert_swap(model, dec, true, &mut promo_pending)?;
        }
    }
    if promo_pending {
        model.ev_promo.wait()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        parse_cold_expert_backing_override, select_cold_expert_backing, ColdExpertBacking,
        ColdExpertBackingOverride,
    };

    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn select_cold_expert_backing_auto_threshold_disk_headroom_and_overrides() {
        // 180B cold experts (~58 GiB) with O_DIRECT PLE (ple_uses_page_cache = false, 75% threshold):
        // - 91.7 GiB host (~85 GiB avail -> 75% = 63.75 GiB >= 58 GiB) -> Heap!
        assert_eq!(
            select_cold_expert_backing(
                58 * GIB,
                Some(85 * GIB),
                Some(100 * GIB),
                false,
                ColdExpertBackingOverride::Auto,
            ),
            (ColdExpertBacking::Heap, "fits_in_ram")
        );
        // - 64 GiB host (~58 GiB avail -> 75% = 43.5 GiB < 58 GiB) -> TmpFileMmap!
        assert_eq!(
            select_cold_expert_backing(
                58 * GIB,
                Some(58 * GIB),
                Some(100 * GIB),
                false,
                ColdExpertBackingOverride::Auto,
            ),
            (ColdExpertBacking::TmpFileMmap, "ram_threshold_exceeded")
        );
        // - 192 GiB EPYC (~184 GiB avail, ple_uses_page_cache = true -> 45% = 82.8 GiB >= 58 GiB) -> Heap!
        assert_eq!(
            select_cold_expert_backing(
                58 * GIB,
                Some(184 * GIB),
                Some(100 * GIB),
                true,
                ColdExpertBackingOverride::Auto,
            ),
            (ColdExpertBacking::Heap, "fits_in_ram")
        );

        // With Linux Page Cache PLE (ple_uses_page_cache = true, 45% threshold):
        // 58 GiB on 90 GiB available RAM (> 45% = 40.5 GiB) with 100 GiB disk -> TmpFileMmap.
        assert_eq!(
            select_cold_expert_backing(
                58 * GIB,
                Some(90 * GIB),
                Some(100 * GIB),
                true,
                ColdExpertBackingOverride::Auto,
            ),
            (ColdExpertBacking::TmpFileMmap, "ram_threshold_exceeded")
        );

        // Qwen4-35B-A3B (~15 GiB) on 90 GiB available RAM (<= 45% = 40.5 GiB) -> Heap.
        assert_eq!(
            select_cold_expert_backing(
                15 * GIB,
                Some(90 * GIB),
                Some(100 * GIB),
                true,
                ColdExpertBackingOverride::Auto,
            ),
            (ColdExpertBacking::Heap, "fits_in_ram")
        );

        // Exact boundaries on 100 GiB RAM (45% when PLE uses page cache, 75% when O_DIRECT/no PLE).
        assert_eq!(
            select_cold_expert_backing(
                45 * GIB,
                Some(100 * GIB),
                Some(100 * GIB),
                true,
                ColdExpertBackingOverride::Auto,
            ),
            (ColdExpertBacking::Heap, "fits_in_ram")
        );
        assert_eq!(
            select_cold_expert_backing(
                45 * GIB + 1,
                Some(100 * GIB),
                Some(100 * GIB),
                true,
                ColdExpertBackingOverride::Auto,
            ),
            (ColdExpertBacking::TmpFileMmap, "ram_threshold_exceeded")
        );
        assert_eq!(
            select_cold_expert_backing(
                75 * GIB,
                Some(100 * GIB),
                Some(100 * GIB),
                false,
                ColdExpertBackingOverride::Auto,
            ),
            (ColdExpertBacking::Heap, "fits_in_ram")
        );
        assert_eq!(
            select_cold_expert_backing(
                75 * GIB + 1,
                Some(100 * GIB),
                Some(100 * GIB),
                false,
                ColdExpertBackingOverride::Auto,
            ),
            (ColdExpertBacking::TmpFileMmap, "ram_threshold_exceeded")
        );

        // Insufficient disk headroom (< total + 4 GiB) falls back safely to Heap.
        assert_eq!(
            select_cold_expert_backing(
                58 * GIB,
                Some(58 * GIB),
                Some(60 * GIB),
                false,
                ColdExpertBackingOverride::Auto,
            ),
            (ColdExpertBacking::Heap, "insufficient_disk_fallback")
        );

        // Explicit env overrides.
        assert_eq!(
            select_cold_expert_backing(
                58 * GIB,
                Some(58 * GIB),
                Some(100 * GIB),
                false,
                ColdExpertBackingOverride::ForceHeap,
            ),
            (ColdExpertBacking::Heap, "env_override_heap")
        );
        assert_eq!(
            select_cold_expert_backing(
                15 * GIB,
                Some(90 * GIB),
                Some(100 * GIB),
                true,
                ColdExpertBackingOverride::ForceTmpFileMmap,
            ),
            (ColdExpertBacking::TmpFileMmap, "env_override_tmpfile_mmap")
        );
        assert_eq!(
            select_cold_expert_backing(
                58 * GIB,
                Some(90 * GIB),
                Some(50 * GIB),
                true,
                ColdExpertBackingOverride::ForceTmpFileMmap,
            ),
            (ColdExpertBacking::Heap, "env_override_insufficient_disk")
        );
        assert_eq!(
            select_cold_expert_backing(
                0,
                Some(90 * GIB),
                Some(100 * GIB),
                true,
                ColdExpertBackingOverride::ForceTmpFileMmap,
            ),
            (ColdExpertBacking::Heap, "empty")
        );

        // Env parser cases.
        assert_eq!(
            parse_cold_expert_backing_override(None),
            ColdExpertBackingOverride::Auto
        );
        assert_eq!(
            parse_cold_expert_backing_override(Some("0")),
            ColdExpertBackingOverride::ForceHeap
        );
        assert_eq!(
            parse_cold_expert_backing_override(Some("heap")),
            ColdExpertBackingOverride::ForceHeap
        );
        assert_eq!(
            parse_cold_expert_backing_override(Some("1")),
            ColdExpertBackingOverride::ForceTmpFileMmap
        );
        assert_eq!(
            parse_cold_expert_backing_override(Some("tmpfile")),
            ColdExpertBackingOverride::ForceTmpFileMmap
        );
    }
}

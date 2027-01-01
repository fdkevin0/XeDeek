//! Unified MoE routed-expert two-pass loader, initial hot-slot uploader, indirect slot table
//! mapper, and per-layer cold bank ownership (`Hybrid` host vs `Direct` indirect pinned host).

use std::path::Path;

use bytemuck::cast_slice;
use xedeek_core::ModelConfig;
use xedeek_cpu::CpuMoeEngine;
use xedeek_gpu::{
    ComputeSink, DeviceArena, DeviceBuffer, Event, EventPool, ImmediateList, KernelCatalog,
    L0Context, L0Runtime, MiscKernels, PinnedHostBuffer,
};
use xedeek_model_io::mone::MoneLayerMap;
use xedeek_model_io::PackedExpertBank;

use crate::arena_upload::WeightPass;
use crate::causal_target::{
    split_expert_bank, upload_bytes_arena, upload_f32_arena, DevSlice, ExpertByteLens, ExpertQuant,
    UploadStagingRing, MAX_VERIFY_M,
};
use crate::policy::hot_order::{seed_layer_hot_order, PersistedHotOrder};
use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker};
use crate::EngineError;

use super::cold::{
    populate_slot_table, run_cold_eval_upload, ColdEvalWork, ColdMoeSpec, ExpertSwapPayload,
    HostColdLayerSource, HostLayerColdExperts, HotExpertSlices, MoneLayerCold, INDIRECT_SLOT,
};
use super::kernels::{
    dispatch_grouped_moe_pair, dispatch_m1_moe_pair, GroupedMoeDispatch, GroupedMoeIo,
    HotExpertBiases, M1MoeDispatch, MoeActivation, PackedLayerStep, Router512Dispatch,
    RouterTarget,
};
use super::meta::{
    build_batch_hot_meta_dev, try_build_resident_prefill_meta_dev, GroupedHotMeta, MoeMetaTarget,
    MoePass,
};
use super::packs::{
    DEV_HOT_META_SIZE_BYTES, SIZEOF_BATCH_ROUTED_PACK, SIZEOF_PREFILL_MOE_META,
    SIZEOF_PREFILL_ROUTED_PACK,
};

/// Borrowed GPU arenas, runtime queues, and kernel catalog for [`super::MoeExecutor`] dispatch.
pub(crate) struct MoeGpuCtx<'a> {
    pub(crate) weight_arena: &'a mut DeviceArena,
    pub(crate) ws_arena: &'a mut DeviceArena,
    pub(crate) runtime: &'a mut L0Runtime,
    pub(crate) catalog: &'a KernelCatalog,
}

impl MoeGpuCtx<'_> {
    pub(super) fn d2h(
        &mut self,
        src: DevSlice,
        dst: &mut PinnedHostBuffer,
        off: usize,
        len: usize,
        sig: Option<&Event>,
    ) -> Result<(), EngineError> {
        let l = self.runtime.compute()?;
        Ok(src.copy_d2h(self.ws_arena, l, dst, off, len, sig, &[])?)
    }
    pub(super) fn h2d(
        &mut self,
        dst: DevSlice,
        src: &PinnedHostBuffer,
        off: usize,
        len: usize,
    ) -> Result<(), EngineError> {
        let l = self.runtime.compute()?;
        Ok(dst.copy_h2d(self.ws_arena, l, src, off, len, None, &[])?)
    }
    pub(super) fn zero(&mut self, dst: DevSlice, len: usize) -> Result<(), EngineError> {
        let l = self.runtime.compute()?;
        Ok(dst.fill_zero(self.ws_arena, l, len)?)
    }
}

/// Owned per-layer host cold-expert buffers (`W3A16`, `W4A16`, `NVFP4`, `MXFP4`, and optional MoNE novices).
#[derive(Default)]
pub(crate) struct OwnedLayerExperts {
    cold: HostLayerColdExperts,
    gu_nv_gs: Vec<f32>,
    dn_nv_gs: Vec<f32>,
    mone: Option<MoneLayerCold>,
}

impl OwnedLayerExperts {
    pub(crate) fn from_banks(
        gu: PackedExpertBank,
        dn: PackedExpertBank,
        spill_dir: Option<&Path>,
    ) -> Result<Self, EngineError> {
        let ((gq, gs, gn, gu_nv_gs), (dq, ds, dn, dn_nv_gs)) =
            (split_expert_bank(gu), split_expert_bank(dn));
        let cold = match spill_dir {
            Some(d) => HostLayerColdExperts::from_tmpfile_mmap(d, &gq, &gs, &gn, &dq, &ds, &dn)?,
            None => HostLayerColdExperts::from_heap(gq, gs, gn, dq, ds, dn),
        };
        Ok(Self {
            cold,
            gu_nv_gs,
            dn_nv_gs,
            mone: None,
        })
    }

    pub(crate) fn from_mone_novices(mone: MoneLayerCold) -> Self {
        Self {
            mone: Some(mone),
            ..Self::default()
        }
    }

    pub(crate) fn with_mone(mut self, mone: Option<MoneLayerCold>) -> Self {
        self.mone = mone;
        self
    }

    pub(crate) fn from_mxfp4(
        w1_qw: Vec<u32>,
        w1_sc: Vec<u8>,
        w2_qw: Vec<u32>,
        w2_sc: Vec<u8>,
    ) -> Self {
        Self {
            cold: HostLayerColdExperts::from_mxfp4(w1_qw, w1_sc, w2_qw, w2_sc),
            ..Self::default()
        }
    }

    pub(crate) fn source(&self, lens: ExpertByteLens) -> HostColdLayerSource<'_> {
        HostColdLayerSource::new(&self.cold, lens, &self.gu_nv_gs, &self.dn_nv_gs)
            .with_mone(self.mone.as_ref())
    }
    pub(crate) const fn host(&self) -> &HostLayerColdExperts {
        &self.cold
    }
    pub(crate) fn nvfp4_scales(&self) -> (&[f32], &[f32]) {
        (&self.gu_nv_gs, &self.dn_nv_gs)
    }
    pub(crate) const fn mone(&self) -> Option<&MoneLayerCold> {
        self.mone.as_ref()
    }
}

/// Per-layer cold-expert backing: CPU-evaluated `Hybrid` bank or GPU-readable indirect `Direct` bank.
pub(crate) enum LayerColdBank {
    Hybrid(OwnedLayerExperts),
    Direct {
        hot: HotExpertSlices,
        cold: PinnedHostBuffer,
    },
}

impl Default for LayerColdBank {
    fn default() -> Self {
        Self::Hybrid(OwnedLayerExperts::default())
    }
}

impl From<OwnedLayerExperts> for LayerColdBank {
    fn from(owned: OwnedLayerExperts) -> Self {
        Self::Hybrid(owned)
    }
}

impl LayerColdBank {
    pub(crate) const fn owned(&self) -> Option<&OwnedLayerExperts> {
        match self {
            Self::Hybrid(o) => Some(o),
            Self::Direct { .. } => None,
        }
    }
    pub(crate) const fn is_direct(&self) -> bool {
        matches!(self, Self::Direct { .. })
    }
    pub(crate) fn swap_target(
        &mut self,
        layer_hot: &HotExpertSlices,
        eid: usize,
        hot_slots: usize,
        lens: ExpertByteLens,
        nvfp4: (usize, bool),
    ) -> Result<(HotExpertSlices, ExpertSwapPayload<'_>), EngineError> {
        match self {
            Self::Hybrid(o) => Ok((
                *layer_hot,
                o.source(lens).swap_payload(eid, nvfp4.0, nvfp4.1)?,
            )),
            Self::Direct { hot, cold } => Ok((
                *hot,
                ExpertSwapPayload::Exchange {
                    cold,
                    hot_slots,
                    lens,
                },
            )),
        }
    }
}

/// Allocates [`HotExpertSlices`] in `p` for `hot_cap` hot experts (0-byte null slices when `hot_cap == 0`).
pub(crate) fn alloc_hot_experts(
    p: &mut WeightPass<'_>,
    hot_cap: usize,
    lens: ExpertByteLens,
    (gu_q, dn_q): (ExpertQuant, ExpertQuant),
) -> Result<HotExpertSlices, EngineError> {
    alloc_hot_experts_with_gs_stride(p, hot_cap, lens, (gu_q, dn_q), 2)
}

pub(crate) fn alloc_hot_experts_with_gs_stride(
    p: &mut WeightPass<'_>,
    hot_cap: usize,
    lens: ExpertByteLens,
    (gu_q, dn_q): (ExpertQuant, ExpertQuant),
    gu_gs_stride: usize,
) -> Result<HotExpertSlices, EngineError> {
    let b = |c, per| if c { hot_cap * per } else { 0 };
    let h = hot_cap > 0;
    let has_gs = |q: ExpertQuant| {
        q.to_tensor_dtype()
            .quant_spec()
            .is_some_and(|s| s.has_global_scale)
    };
    Ok(HotExpertSlices {
        gu_qw: p.alloc_slice(b(h, lens.gu_qw))?,
        gu_sc: p.alloc_slice(b(h, lens.gu_sc))?,
        dn_qw: p.alloc_slice(b(h, lens.dn_qw))?,
        dn_sc: p.alloc_slice(b(h, lens.dn_sc))?,
        gu_gs: p.alloc_slice(b(h && has_gs(gu_q), gu_gs_stride * 4))?,
        dn_gs: p.alloc_slice(b(h && has_gs(dn_q), 4))?,
    })
}

/// Uploads 4 packed expert planes `[gu_qw, gu_sc, dn_qw, dn_sc]` into `hot`, either contiguously
/// (when `owners` is `None` or identity `0..bank_e`) or per-slot according to `owners`.
#[expect(clippy::too_many_arguments, reason = "shared 4-plane expert uploader")]
pub(crate) fn upload_expert_planes(
    arena: &mut DeviceArena,
    list: &mut ImmediateList,
    ring: &mut UploadStagingRing,
    hot: &HotExpertSlices,
    planes: [&[u8]; 4],
    lens: ExpertByteLens,
    owners: Option<&[u32]>,
    bank_e: usize,
) -> Result<bool, EngineError> {
    let streams = [
        (hot.gu_qw, planes[0], lens.gu_qw),
        (hot.gu_sc, planes[1], lens.gu_sc),
        (hot.dn_qw, planes[2], lens.dn_qw),
        (hot.dn_sc, planes[3], lens.dn_sc),
    ];
    let is_id = owners
        .is_none_or(|o| o.len() == bank_e && o.iter().enumerate().all(|(s, &e)| e as usize == s));
    if is_id {
        for (dst, bytes, _) in streams {
            upload_bytes_arena(arena, list, ring, dst, bytes)?;
        }
    } else if let Some(o) = owners {
        for (slot, &e) in o.iter().enumerate() {
            for (dst, all, st) in streams {
                let s = e as usize * st;
                upload_bytes_arena(
                    arena,
                    list,
                    ring,
                    dst.offset_bytes(slot * st),
                    &all[s..s + st],
                )?;
            }
        }
    }
    Ok(is_id)
}

fn upload_initial_hot_experts(
    (arena, list, ring): (&mut DeviceArena, &mut ImmediateList, &mut UploadStagingRing),
    hot: &HotExpertSlices,
    hot_eids: &[u32],
    (gu_bank, dn_bank): (&PackedExpertBank, &PackedExpertBank),
    lens: ExpertByteLens,
    mone: Option<&MoneLayerMap>,
) -> Result<(), EngineError> {
    let bank_e = gu_bank.num_experts();
    let compact_owners: Vec<u32> = match mone {
        Some(m) => hot_eids
            .iter()
            .map(|&e| {
                m.compact_of(e as usize).map(|c| c as u32).ok_or_else(|| {
                    EngineError::Runtime(format!("MoNE hot slot assigned to pruned expert {e}"))
                })
            })
            .collect::<Result<_, _>>()?,
        None => hot_eids.to_vec(),
    };
    let planes = [
        gu_bank.qweight_bytes(),
        gu_bank.scale_bytes(),
        dn_bank.qweight_bytes(),
        dn_bank.scale_bytes(),
    ];
    let is_id = upload_expert_planes(
        arena,
        list,
        ring,
        hot,
        planes,
        lens,
        Some(&compact_owners),
        bank_e,
    )?;
    let gu_stride = if gu_bank.global_scales().len() == bank_e {
        1usize
    } else {
        2usize
    };
    for (dst, bank, stride) in [
        (hot.gu_gs, gu_bank, gu_stride),
        (hot.dn_gs, dn_bank, 1usize),
    ] {
        let PackedExpertBank::Nvfp4 {
            global_scales: all, ..
        } = bank
        else {
            continue;
        };
        if all.is_empty() {
            continue;
        }
        if is_id {
            upload_f32_arena(arena, list, ring, dst, all)?;
        } else {
            let g: Vec<f32> = compact_owners
                .iter()
                .flat_map(|&e| &all[e as usize * stride..(e as usize + 1) * stride])
                .copied()
                .collect();
            upload_f32_arena(arena, list, ring, dst, &g)?;
        }
    }
    Ok(())
}

/// Builds an immutable GPU/Host-USM address table for indirect cold-expert access.
fn map_cold_slots(
    ctx: &L0Context,
    src: &HostLayerColdExperts,
    row: &mut [i16],
    hot: &HotExpertSlices,
    lens: ExpertByteLens,
    hot_slots: usize,
) -> Result<(PinnedHostBuffer, Vec<u64>), EngineError> {
    let n = row.len();
    let mut host = PinnedHostBuffer::alloc_aligned(ctx, (n - hot_slots) * lens.total_bytes())?;
    let (host_base, sizes) = (
        (host.as_bytes().as_ptr() as usize) as u64,
        lens.as_bytes_array(),
    );
    let (mut planes, mut next) = (vec![0u64; 4 * n], hot_slots);
    let addrs = [
        hot.gu_qw.addr(),
        hot.gu_sc.addr(),
        hot.dn_qw.addr(),
        hot.dn_sc.addr(),
    ];
    for (eid, slot) in row.iter_mut().enumerate() {
        if *slot >= 0 {
            let i = *slot as usize;
            for (k, bytes) in sizes.into_iter().enumerate() {
                planes[k * n + i] = addrs[k] + (i * bytes) as u64;
            }
        } else {
            let mut off = (next - hot_slots) * lens.total_bytes();
            for (k, bytes) in src.view_raw_bytes(eid, lens)?.into_iter().enumerate() {
                planes[k * n + next] = host_base + off as u64;
                host.as_bytes_mut()[off..off + bytes.len()].copy_from_slice(bytes);
                off += bytes.len();
            }
            (*slot, next) = (next as i16, next + 1);
        }
        *slot += INDIRECT_SLOT;
    }
    Ok((host, planes))
}

/// Initial hot-order seeding policy for [`load_routed_experts_pass`].
pub(crate) enum ExpertSeedPolicy<'a> {
    Identity,
    Residency {
        residency: &'a mut ExpertResidencyTracker,
        moe_layer_idx: usize,
        router_w_f16: &'a [u8],
        router_bias: Option<&'a [f32]>,
        persisted: Option<&'a PersistedHotOrder>,
        identity_if_full: bool,
    },
}

/// Geometry and backing specification for [`load_routed_experts_pass`].
pub(crate) struct RoutedExpertPassSpec<'a> {
    pub(crate) num_experts: usize,
    pub(crate) hidden: usize,
    pub(crate) hot_cap: usize,
    pub(crate) quants: (ExpertQuant, ExpertQuant),
    pub(crate) lens: ExpertByteLens,
    pub(crate) spill_dir: Option<&'a Path>,
    pub(crate) indirect_ctx: Option<&'a L0Context>,
    pub(crate) retain_cold_when_full: bool,
    pub(crate) is_relu2: bool,
    pub(crate) mone: Option<(&'a MoneLayerMap, Option<&'a [f32]>)>,
}

impl RoutedExpertPassSpec<'_> {
    pub(crate) const fn new(
        num_experts: usize,
        hidden: usize,
        hot_cap: usize,
        quants: (ExpertQuant, ExpertQuant),
        lens: ExpertByteLens,
    ) -> Self {
        Self {
            num_experts,
            hidden,
            hot_cap,
            quants,
            lens,
            spill_dir: None,
            indirect_ctx: None,
            retain_cold_when_full: false,
            is_relu2: false,
            mone: None,
        }
    }
}

fn resolve_hot_owners_and_slots(
    spec: &RoutedExpertPassSpec<'_>,
    seed: ExpertSeedPolicy<'_>,
    need_row: bool,
) -> Result<(Vec<u32>, Vec<i16>), EngineError> {
    let mone_map = spec.mone.map(|(m, _)| m);
    match seed {
        ExpertSeedPolicy::Identity => match mone_map {
            Some(m) => Ok((m.retained_ids()[..spec.hot_cap].to_vec(), Vec::new())),
            None => Ok(((0..spec.hot_cap as u32).collect(), Vec::new())),
        },
        ExpertSeedPolicy::Residency {
            residency,
            moe_layer_idx: ml,
            router_w_f16,
            router_bias,
            persisted,
            identity_if_full,
        } => {
            if let Some(m) = mone_map {
                residency.set_non_promotable(ml as u32, m.pruned_ids())?;
            }
            let effective_full = mone_map.map_or(spec.num_experts, MoneLayerMap::retained_count);
            if identity_if_full && spec.hot_cap == effective_full {
                let id: Vec<u32> = match mone_map {
                    Some(m) => m.retained_ids().to_vec(),
                    None => (0..spec.num_experts as u32).collect(),
                };
                residency.init_hot_order(ml as u32, &id)?;
            } else {
                seed_layer_hot_order(
                    residency,
                    ml,
                    spec.num_experts,
                    spec.hidden,
                    router_w_f16,
                    router_bias,
                    persisted,
                )?;
            }
            let own = residency.slot_owner(ml as u32)?[..spec.hot_cap].to_vec();
            let row = if need_row {
                (0..spec.num_experts)
                    .map(|e| Ok(residency.slot_of(ml as u32, e as u32)?))
                    .collect::<Result<_, EngineError>>()?
            } else {
                Vec::new()
            };
            Ok((own, row))
        }
    }
}

/// Unified two-pass routed-expert reserve + initial hot upload + optional cold bank builder
/// shared across `flash_next` and `compiled`.
pub(crate) fn load_routed_experts_pass(
    p: &mut WeightPass<'_>,
    spec: &RoutedExpertPassSpec<'_>,
    seed: ExpertSeedPolicy<'_>,
    out_slots: Option<&mut Vec<i16>>,
    load_banks: impl FnOnce() -> Result<(PackedExpertBank, PackedExpertBank), EngineError>,
) -> Result<(HotExpertSlices, Option<LayerColdBank>), EngineError> {
    let mone_map = spec.mone.map(|(m, _)| m);
    let indirect = spec
        .indirect_ctx
        .filter(|_| mone_map.is_none() && spec.hot_cap < spec.num_experts);
    let mut hot = alloc_hot_experts_with_gs_stride(
        p,
        spec.hot_cap,
        spec.lens,
        spec.quants,
        if spec.is_relu2 { 1 } else { 2 },
    )?;
    let tbl_alloc = p.step_alloc(usize::from(indirect.is_some()) * 4 * spec.num_experts * 8)?;
    if !p.is_upload() {
        return Ok((hot, None));
    }
    let (owners, mut row) =
        resolve_hot_owners_and_slots(spec, seed, out_slots.is_some() || indirect.is_some())?;
    let (gu_b, dn_b) = load_banks()?;
    if spec.hot_cap > 0 {
        p.upload_with(|a, l, r| {
            upload_initial_hot_experts(
                (a, l, r),
                &hot,
                &owners,
                (&gu_b, &dn_b),
                spec.lens,
                mone_map,
            )
        })?;
    }
    let bank = if let Some(ctx) = indirect {
        let owned = OwnedLayerExperts::from_banks(gu_b, dn_b, spec.spill_dir)?;
        let phys_hot = hot;
        let (cold, planes) = map_cold_slots(
            ctx,
            owned.host(),
            &mut row,
            &phys_hot,
            spec.lens,
            spec.hot_cap,
        )?;
        let tbl = p.upload_alloc(tbl_alloc, cast_slice(&planes))?;
        [hot.gu_qw, hot.gu_sc, hot.dn_qw, hot.dn_sc] =
            std::array::from_fn(|k| tbl.offset_bytes(k * spec.num_experts * 8));
        Some(LayerColdBank::Direct {
            hot: phys_hot,
            cold,
        })
    } else if let Some((m, nov)) = spec.mone {
        let mone_cold = MoneLayerCold::new(m, nov.map(<[f32]>::to_vec), spec.hidden)?;
        if spec.hot_cap >= m.retained_count() {
            // All retained experts fit in VRAM; only keep the compact novice vectors on host.
            Some(LayerColdBank::Hybrid(OwnedLayerExperts::from_mone_novices(
                mone_cold,
            )))
        } else {
            Some(LayerColdBank::Hybrid(
                OwnedLayerExperts::from_banks(gu_b, dn_b, spec.spill_dir)?
                    .with_mone(Some(mone_cold)),
            ))
        }
    } else if spec.retain_cold_when_full || spec.hot_cap < spec.num_experts {
        Some(LayerColdBank::Hybrid(OwnedLayerExperts::from_banks(
            gu_b,
            dn_b,
            spec.spill_dir,
        )?))
    } else {
        None
    };
    if let Some(slots) = out_slots {
        slots.extend_from_slice(&row);
    }
    Ok((hot, bank))
}

/// Initializes an identity-ordered residency tracker (`0..num_experts`) and flat slot table.
pub(crate) fn init_default_residency(
    num_moe_layers: usize,
    num_experts: usize,
    hot_cap: usize,
) -> Result<(ExpertResidencyTracker, Vec<u32>, Vec<i16>), EngineError> {
    let mut residency = ExpertResidencyTracker::new(ExpertResidencyConfig {
        num_layers: num_moe_layers.max(1) as u32,
        num_experts: num_experts as u32,
        hot_capacity: hot_cap as u32,
        ..ExpertResidencyConfig::default()
    })?;
    let init_order: Vec<u32> = (0..num_experts as u32).collect();
    for ml in 0..num_moe_layers {
        residency.init_hot_order(ml as u32, &init_order)?;
    }
    let h_slot_table = populate_slot_table(&residency, num_moe_layers, num_experts)?;
    Ok((residency, init_order, h_slot_table))
}

pub(super) struct PackedWaveStaging {
    pub(super) d_pref_pack: DeviceBuffer,
    pub(super) d_batch_pack: Option<DeviceBuffer>,
    pub(super) h_batch_pack: Option<PinnedHostBuffer>,
    pub(super) h_pcie_stage: PinnedHostBuffer,
    pub(super) h_wave_meta: [PinnedHostBuffer; 2],
    pub(super) ev_dma: [Event; 2],
    pub(super) ev_wc: [Event; 2],
    pub(super) ev_wm: [Event; 2],
    pub(super) pcie_miss_cap: usize,
}

impl PackedWaveStaging {
    pub(super) fn alloc(
        ctx: &L0Context,
        ev_pool: &EventPool,
        exp_b: usize,
        pcie_miss_cap: usize,
        alloc_batch: bool,
    ) -> Result<(Self, Option<DeviceBuffer>, u64), EngineError> {
        let pin = |b: usize| PinnedHostBuffer::alloc_aligned(ctx, b.max(64));
        let ev = || ev_pool.create_event();
        let d_pref_pack = DeviceBuffer::alloc_aligned(ctx, SIZEOF_PREFILL_ROUTED_PACK)?;
        let (d_batch_pack, h_batch_pack, d_batch_meta) = if alloc_batch {
            (
                Some(DeviceBuffer::alloc_aligned(ctx, SIZEOF_BATCH_ROUTED_PACK)?),
                Some(pin(SIZEOF_BATCH_ROUTED_PACK)?),
                Some(DeviceBuffer::alloc_aligned(ctx, DEV_HOT_META_SIZE_BYTES)?),
            )
        } else {
            (None, None, None)
        };
        let extra = d_pref_pack.len() as u64 + d_batch_pack.as_ref().map_or(0, |b| b.len() as u64);
        let msz = SIZEOF_PREFILL_MOE_META;
        let pk = Self {
            d_pref_pack,
            d_batch_pack,
            h_batch_pack,
            h_pcie_stage: pin(pcie_miss_cap * (exp_b + 12))?,
            h_wave_meta: [pin(msz)?, pin(msz)?],
            ev_dma: [ev()?, ev()?],
            ev_wc: [ev()?, ev()?],
            ev_wm: [ev()?, ev()?],
            pcie_miss_cap,
        };
        Ok((pk, d_batch_meta, extra))
    }
}

/// Device scratch slices owned by standard callers (`compiled`).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct MoeDeviceScratch {
    pub(crate) d_moe_mid: DevSlice,
    pub(crate) d_moe_pair_out: DevSlice,
    pub(crate) d_y_cpu: DevSlice,
    pub(crate) d_router_ids: DevSlice,
    pub(crate) d_router_wts: DevSlice,
    pub(crate) d_router_keff: DevSlice,
    pub(crate) d_hot_slots: DevSlice,
    pub(crate) d_hot_wts: DevSlice,
    pub(crate) d_hot_cnt: DevSlice,
}

/// Device scratch slices for split-phase host-CSR MoE (`nemochonk`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct SplitMoeScratch {
    pub(crate) d_x: DevSlice,
    pub(crate) d_out: DevSlice,
    pub(crate) d_y_cpu: DevSlice,
    pub(crate) d_router_ids: DevSlice,
    pub(crate) d_router_wts: DevSlice,
    pub(crate) d_hot_ids: DevSlice,
    pub(crate) d_hot_wts: DevSlice,
    pub(crate) d_moe_mid: DevSlice,
    pub(crate) d_moe_pair_out: DevSlice,
    pub(crate) d_grp: [DevSlice; 7],
}

/// Per-layer operands for `MoeExecutor::exec_routed`.
#[derive(Clone, Copy)]
pub(crate) struct RoutedStep<'a> {
    pub(crate) moe_idx: usize,
    pub(crate) m: usize,
    pub(crate) hot: &'a HotExpertSlices,
    pub(crate) sc: &'a MoeDeviceScratch,
    pub(crate) d_norm: DevSlice,
    pub(crate) d_res: DevSlice,
    /// When `true`, accumulates MoE output onto `d_res`; when `false`, writes fresh output into `d_res`.
    pub(crate) accumulate_out: bool,
    pub(crate) pass: MoePass,
}

impl RoutedStep<'_> {
    pub(super) const fn grouped_io(&self) -> GroupedMoeIo {
        GroupedMoeIo {
            x: self.d_norm.addr(),
            mid: self.sc.d_moe_mid.addr(),
            pair_out: self.sc.d_moe_pair_out.addr(),
            y: self.d_res.addr(),
            residual_add: if self.accumulate_out {
                Some(self.d_res.addr())
            } else {
                None
            },
        }
    }
}

/// Per-layer operands for `MoeExecutor::finish_split_routed`.
#[derive(Clone, Copy)]
pub(crate) struct SplitRoutedStep<'a> {
    pub(crate) moe_layer_idx: Option<usize>,
    pub(crate) hot: &'a HotExpertSlices,
    pub(crate) cold_override: Option<&'a OwnedLayerExperts>,
    pub(crate) sc: &'a SplitMoeScratch,
    pub(crate) m: usize,
    pub(crate) want_probe: bool,
}

/// Execution and metadata layout mode for `MoeExecutor`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MoeExecMode {
    Standard {
        use_dynamic_keff: bool,
        enable_verify_batch: bool,
    },
    SplitPhase {
        max_groups: usize,
        eplb_max_m: usize,
    },
}

/// Static configuration for `MoeExecutor`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MoeExecConfig {
    pub(crate) num_moe_layers: usize,
    pub(crate) num_experts: usize,
    pub(crate) hot_cap: usize,
    pub(crate) top_k: usize,
    pub(crate) hidden: usize,
    pub(crate) inter: usize,
    pub(crate) max_chunk_m: usize,
    pub(crate) gu_quant: ExpertQuant,
    pub(crate) dn_quant: ExpertQuant,
    pub(crate) activation: MoeActivation,
    pub(crate) enable_eplb: bool,
    pub(crate) dn_split_k: i32,
    pub(crate) mode: MoeExecMode,
}

impl MoeExecConfig {
    /// Computes per-expert packed byte lengths for `(gq, dq)` matching `self.activation`.
    #[must_use]
    pub(crate) fn lens_for(&self, gq: ExpertQuant, dq: ExpertQuant) -> ExpertByteLens {
        let gated = !matches!(self.activation, MoeActivation::ClampedRelu2 { .. });
        ExpertByteLens::compute_with_gated(gq, dq, self.hidden, self.inter, gated)
    }

    /// Returns `(gu_gs_floats, has_dn_gs)` for NVFP4 global-scale swaps on a `(gq, dq)` layer.
    #[must_use]
    pub(crate) const fn swap_nvfp4_flags(&self, gq: ExpertQuant, dq: ExpertQuant) -> (usize, bool) {
        let gu_f = if matches!(gq, ExpertQuant::Nvfp4G16) {
            self.activation.nvfp4_gu_gs_floats()
        } else {
            0
        };
        (gu_f, matches!(dq, ExpertQuant::Nvfp4G16))
    }

    /// Per-expert NVFP4 `gate_up`/`up` global scale byte stride (`4` or `8`).
    #[must_use]
    pub(crate) const fn nvfp4_gu_gs_bytes(&self) -> usize {
        self.activation.nvfp4_gu_gs_bytes()
    }

    #[must_use]
    pub(crate) fn from_model_cfg(
        cfg: &ModelConfig,
        hot_cap: usize,
        (gu_quant, dn_quant): (ExpertQuant, ExpertQuant),
        max_chunk_m: usize,
        enable_eplb: bool,
    ) -> Self {
        Self {
            num_moe_layers: cfg.num_hidden_layers as usize,
            num_experts: cfg.moe.num_experts as usize,
            hot_cap,
            top_k: cfg.moe.num_experts_per_tok as usize,
            hidden: cfg.hidden_size as usize,
            inter: cfg.moe.moe_intermediate_size as usize,
            max_chunk_m,
            gu_quant,
            dn_quant,
            activation: MoeActivation::SwiGlu {
                gate_cap: cfg.moe.swiglu_gate_cap,
                up_cap: cfg.moe.swiglu_up_cap,
            },
            enable_eplb,
            dn_split_k: 0,
            mode: MoeExecMode::Standard {
                use_dynamic_keff: false,
                enable_verify_batch: false,
            },
        }
    }

    pub(super) const fn cold_moe_spec(&self) -> super::cold::ColdMoeSpec {
        super::cold::ColdMoeSpec {
            gu_quant: self.gu_quant,
            dn_quant: self.dn_quant,
            hidden: self.hidden,
            inter: self.inter,
            activation: self.activation,
        }
    }

    pub(super) const fn m1_dispatch(
        &self,
        hot: &HotExpertSlices,
        biases: HotExpertBiases,
        (x, mid, y, residual_add): (u64, u64, u64, Option<u64>),
        (active_ids, active_wts, num_active): (u64, u64, i32),
    ) -> M1MoeDispatch {
        M1MoeDispatch {
            quants: (self.gu_quant, self.dn_quant),
            activation: self.activation,
            weights: hot.addrs(),
            biases,
            x,
            mid,
            y,
            active_ids,
            active_wts,
            num_active,
            hidden: self.hidden as i32,
            inter: self.inter as i32,
            residual_add,
            w4_split_k: self.dn_split_k,
        }
    }

    pub(super) const fn grouped_dispatch(
        &self,
        hot: &HotExpertSlices,
        biases: HotExpertBiases,
        (meta, io, m): (GroupedHotMeta, GroupedMoeIo, usize),
    ) -> GroupedMoeDispatch {
        GroupedMoeDispatch {
            quants: (self.gu_quant, self.dn_quant),
            activation: self.activation,
            weights: hot.addrs(),
            biases,
            meta,
            io,
            m: m as i32,
            hidden: self.hidden as i32,
            inter: self.inter as i32,
        }
    }

    pub(super) fn expert_lens(&self) -> ExpertByteLens {
        match self.activation {
            MoeActivation::ClampedRelu2 { .. } => ExpertByteLens::compute_non_gated(
                self.gu_quant,
                self.dn_quant,
                self.hidden,
                self.inter,
            ),
            MoeActivation::SwiGlu { .. } | MoeActivation::GptOssSwiGlu { .. } => {
                ExpertByteLens::compute(self.gu_quant, self.dn_quant, self.hidden, self.inter)
            }
        }
    }
}

/// Device metadata addresses for fully GPU-resident MoE dispatch (`hot_cap == num_experts`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResidentMoeBufs {
    pub(crate) d_slot_row: u64,
    pub(crate) d_batch_meta: Option<u64>,
    pub(crate) prefill_target: MoeMetaTarget,
    pub(crate) biases: HotExpertBiases,
}

/// Dispatches a GPU-resident routed MoE step (`m == 1`, `2..=8` batch, or `m > 8` prefill).
pub(crate) fn dispatch_resident_moe_step<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    cfg: &MoeExecConfig,
    s: &RoutedStep<'_>,
    bufs: ResidentMoeBufs,
) -> Result<bool, EngineError> {
    if s.m == 1 {
        let io = (
            s.d_norm.addr(),
            s.sc.d_moe_mid.addr(),
            s.d_res.addr(),
            s.accumulate_out.then_some(s.d_res.addr()),
        );
        let act = (
            s.sc.d_router_ids.addr(),
            s.sc.d_router_wts.addr(),
            cfg.top_k as i32,
        );
        dispatch_m1_moe_pair(
            cat,
            sink,
            &cfg.m1_dispatch(s.hot, bufs.biases, io, act),
            None,
        )?;
        return Ok(true);
    }
    let r = (
        s.sc.d_router_ids.addr(),
        s.sc.d_router_wts.addr(),
        s.sc.d_router_keff.opt_addr(),
    );
    sink.set_profile_tag(crate::telemetry::op_profiler::OP_TAG_MOE_ROUTER_PACK);
    let meta = if let (true, Some(dm)) = (s.m <= MAX_VERIFY_M, bufs.d_batch_meta) {
        build_batch_hot_meta_dev(cat, sink, r, bufs.d_slot_row, dm, (s.m, cfg.top_k))?
    } else if let Some(m) = try_build_resident_prefill_meta_dev(
        cat,
        sink,
        r,
        bufs.d_slot_row,
        bufs.prefill_target,
        (s.m, cfg.num_experts, cfg.top_k),
    )? {
        m
    } else {
        return Ok(false);
    };
    sink.append_barrier()?;
    let d = cfg.grouped_dispatch(s.hot, bufs.biases, (meta, s.grouped_io(), s.m));
    dispatch_grouped_moe_pair(cat, sink, &d, None)?;
    Ok(true)
}

/// Queue and residency-commit policy for [`super::MoeExecutor::submit_swap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SwapExecMode {
    PromptFill,
    DecodeCompute,
    VerifyCopy,
    DeferredCopy {
        wait_hot_moe: bool,
        emit_barrier: bool,
    },
}

pub(crate) fn route_slices<'a>(
    ids: &'a PinnedHostBuffer,
    wts: &'a PinnedHostBuffer,
    n: usize,
) -> (&'a [i32], &'a [f32]) {
    (
        cast_slice(&ids.as_bytes()[..n * 4]),
        cast_slice(&wts.as_bytes()[..n * 4]),
    )
}

pub(crate) fn dev_addr(opt: Option<&DeviceBuffer>, name: &str) -> Result<u64, EngineError> {
    opt.map(DeviceBuffer::device_addr)
        .ok_or_else(|| EngineError::Runtime(format!("missing {name}")))
}

pub(crate) fn dispatch_prefill_route_and_shared(
    s: &PackedLayerStep<'_>,
    gpu: &mut MoeGpuCtx<'_>,
    d_slot_row: u64,
    d_pref_pack_addr: u64,
) -> Result<(), EngineError> {
    let l = gpu.runtime.compute()?;
    let t = RouterTarget::Prefill(d_pref_pack_addr);
    Router512Dispatch::dispatch_routed(gpu.catalog, l, s, d_slot_row, t)?;
    if let Some(sh) = s.shared {
        let g = (gpu.catalog, &*gpu.weight_arena, &mut *gpu.ws_arena);
        sh.dispatch(g, l, s, (false, false))?;
    }
    Ok(())
}

pub(crate) fn copy_prefill_pack_d2h(
    list: &mut ImmediateList,
    d_pref_pack: &DeviceBuffer,
    dsts: (
        &mut PinnedHostBuffer,
        &mut PinnedHostBuffer,
        &mut PinnedHostBuffer,
    ),
    (co, m, tk): (usize, usize, usize),
    sig: Option<&Event>,
) -> Result<(), EngineError> {
    let woff = super::packs::PREFILL_CHUNK_M * super::packs::MAX_ROUTED_EXPERTS_CAP * 4;
    for (dst, doff, soff, len, ev) in [
        (dsts.0, co * tk * 4, 0, m * tk * 4, None),
        (dsts.1, co * tk * 4, woff, m * tk * 4, None),
        (dsts.2, co * 4, 2 * woff, m * 4, sig),
    ] {
        list.copy_d2h_at(dst, doff, d_pref_pack, soff, len, ev, &[])?;
    }
    Ok(())
}

pub(crate) fn try_build_prefill_hot_on_dev(
    gpu: &mut MoeGpuCtx<'_>,
    s: &RoutedStep<'_>,
    d_slot_row: u64,
    pref_base: u64,
    (num_e, tk): (usize, usize),
) -> Result<Option<GroupedHotMeta>, EngineError> {
    let list = gpu.runtime.compute()?;
    let r = (
        s.sc.d_router_ids.addr(),
        s.sc.d_router_wts.addr(),
        s.sc.d_router_keff.opt_addr(),
    );
    let Some(meta) = try_build_resident_prefill_meta_dev(
        gpu.catalog,
        list,
        r,
        d_slot_row,
        MoeMetaTarget::flat_prefill(pref_base),
        (s.m, num_e, tk),
    )?
    else {
        return Ok(None);
    };
    list.barrier(None, &[])?;
    Ok(Some(meta))
}

pub(crate) fn run_cold_work(
    (cpu, h_x, h_y): (&CpuMoeEngine, &PinnedHostBuffer, &mut PinnedHostBuffer),
    owned: &OwnedLayerExperts,
    (lens, spec): (ExpertByteLens, ColdMoeSpec),
    work: ColdEvalWork<'_>,
    d_dst: DevSlice,
    (check_hot, accum_res): (Option<&Event>, Option<DevSlice>),
    gpu: &mut MoeGpuCtx<'_>,
) -> Result<(std::time::Duration, bool), EngineError> {
    let m = match &work {
        ColdEvalWork::M1(_) => 1,
        ColdEvalWork::Batch { m, .. } | ColdEvalWork::Prefill { m, .. } => *m,
    };
    let (src, list) = (owned.source(lens), gpu.runtime.compute()?);
    let out = run_cold_eval_upload(
        cpu,
        h_x,
        h_y,
        check_hot,
        (gpu.ws_arena, list, d_dst),
        &src,
        spec,
        work,
    )?;
    if let Some(d_res) = accum_res {
        let (mut scope, n) = (gpu.ws_arena.disjoint_scope(), m * spec.hidden);
        MiscKernels::new(gpu.catalog).residual_add_f16_inplace(
            list,
            d_res.borrow_mut::<u16>(&mut scope, n)?,
            d_dst.borrow_ref::<u16>(&mut scope, n)?,
            m as i32,
            spec.hidden as i32,
            None,
            &[],
        )?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::cold::{
        eval_cold_experts_m1, ColdMoeSpec, HostColdLayerSource, HostLayerColdExperts,
        MoneLayerCold, PreparedColdPrefill,
    };
    use crate::causal_target::{ExpertByteLens, ExpertQuant};
    use xedeek_core::quant::nvfp4::{interleave_nvfp4_gate_up, quantize_pack_nvfp4_g16};
    use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};
    use xedeek_cpu::{CpuIsa, CpuMoeEngine};
    use xedeek_model_io::mone::MoneLayerMap;

    fn make_mone_nvfp4_fixture(
        h: usize,
        i: usize,
    ) -> (
        HostLayerColdExperts,
        [f32; 4],
        [f32; 2],
        ExpertByteLens,
        ColdMoeSpec,
    ) {
        let gu_src: Vec<f32> = (0..(2 * i * h))
            .map(|k| ((k % 15) as f32 - 7.0) * 0.02)
            .collect();
        let dn_src: Vec<f32> = (0..(h * i))
            .map(|k| ((k % 11) as f32 - 5.0) * 0.02)
            .collect();
        let (g_qw, g_sc, g_s2) = quantize_pack_nvfp4_g16(&gu_src[..i * h], i, h).unwrap();
        let (u_qw, u_sc, u_s2) = quantize_pack_nvfp4_g16(&gu_src[i * h..], i, h).unwrap();
        let (gu_qw, gu_sc) = interleave_nvfp4_gate_up(&g_qw, &g_sc, &u_qw, &u_sc, i, h).unwrap();
        let (dn_qw, dn_sc, d_s2) = quantize_pack_nvfp4_g16(&dn_src, h, i).unwrap();
        let pad_u32 = |v: &[u32]| [vec![0u32; v.len()], v.to_vec()].concat();
        let pad_u8 = |v: &[u8]| [vec![0u8; v.len()], v.to_vec()].concat();
        let cold = HostLayerColdExperts::from_heap(
            pad_u32(&gu_qw),
            Vec::new(),
            pad_u8(&gu_sc),
            pad_u32(&dn_qw),
            Vec::new(),
            pad_u8(&dn_sc),
        );
        let lens = ExpertByteLens::compute(ExpertQuant::Nvfp4G16, ExpertQuant::Nvfp4G16, h, i);
        let spec = ColdMoeSpec {
            gu_quant: ExpertQuant::Nvfp4G16,
            dn_quant: ExpertQuant::Nvfp4G16,
            hidden: h,
            inter: i,
            activation: crate::moe::MoeActivation::SwiGlu {
                gate_cap: 7.0,
                up_cap: 7.0,
            },
        };
        (cold, [1.0, 1.0, g_s2, u_s2], [1.0, d_s2], lens, spec)
    }

    #[test]
    fn mone_cold_eval_mixes_retained_experts_novices_and_zero_novice_parity() {
        let engine = CpuMoeEngine::with_isa(1, CpuIsa::Scalar);
        let (h, i) = (64usize, 64usize);
        let x: Vec<u16> = (0..(2 * h))
            .map(|k| f32_to_f16_bits(((k % 9) as f32 - 4.0) * 0.1))
            .collect();
        let map = MoneLayerMap::from_retained(4, vec![1, 3]).unwrap();
        let (cold, gu_gs, dn_gs, lens, spec) = make_mone_nvfp4_fixture(h, i);
        let novices = [vec![0.5f32; h], vec![-0.25f32; h]].concat();
        let mone = MoneLayerCold::new(&map, Some(novices), h).unwrap();
        let src = HostColdLayerSource::new(&cold, lens, &gu_gs, &dn_gs).with_mone(Some(&mone));

        let mut ref_e3 = vec![0u16; h];
        eval_cold_experts_m1(&engine, &src, spec, &[3], &[0.6], &x[..h], &mut ref_e3).unwrap();
        let mut y_m1 = vec![0u16; h];
        eval_cold_experts_m1(
            &engine,
            &src,
            spec,
            &[3, 0],
            &[0.6, 0.4],
            &x[..h],
            &mut y_m1,
        )
        .unwrap();
        let m1_err = y_m1
            .iter()
            .zip(&ref_e3)
            .map(|(&got, &base)| (f16_bits_to_f32(got) - (f16_bits_to_f32(base) + 0.2)).abs())
            .fold(0.0f32, f32::max);
        assert!(m1_err <= 2e-3, "MoNE M=1 mix max_err={m1_err}");

        let prep = PreparedColdPrefill::build(
            &src,
            spec,
            [
                (3usize, &[0usize][..], &[0.6f32][..]),
                (0usize, &[0usize][..], &[0.4f32][..]),
                (2usize, &[1usize][..], &[0.8f32][..]),
            ],
        )
        .unwrap()
        .expect("non-empty prepared prefill");
        let mut y_pre = vec![0x7E00u16; 2 * h];
        prep.eval(&engine, spec, 2, &x, &mut y_pre).unwrap();
        assert_eq!(&y_pre[..h], &y_m1[..]);
        let tok1_err = y_pre[h..]
            .iter()
            .map(|&got| (f16_bits_to_f32(got) - (-0.2)).abs())
            .fold(0.0f32, f32::max);
        assert!(
            tok1_err <= 1e-3,
            "MoNE novice-only token max_err={tok1_err}"
        );

        let zero_mone = MoneLayerCold::new(&map, None, h).unwrap();
        let zero_src =
            HostColdLayerSource::new(&cold, lens, &gu_gs, &dn_gs).with_mone(Some(&zero_mone));
        let mut y_zero = vec![0x7E00u16; h];
        eval_cold_experts_m1(
            &engine,
            &zero_src,
            spec,
            &[0, 2],
            &[0.5, 0.5],
            &x[..h],
            &mut y_zero,
        )
        .unwrap();
        assert_eq!(y_zero, vec![0u16; h]);
    }
}

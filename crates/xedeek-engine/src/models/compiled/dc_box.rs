//! Opt-in `DC-Box` sparse decoding state (`Gqa` and `MlaAbsorbed`) and zero-Host-USM direct NVMe
//! cold spilling for [`super::CompiledEngine`].

use std::path::Path;

use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_cpu::dc_box::DcBoxScores;
use xedeek_gpu::{DeviceBuffer, ImmediateList, L0Context, PinnedHostBuffer};

use crate::kv::cold_store::{
    ColdBlockKey, ColdBlockRequest, ColdBlockStore, ColdPageGeometry, DcBoxLayout, PreIoReadPlan,
};
use crate::kv::dc_box::{
    compact_sparse_page_table, select_pages_dual_channel, DcBoxConfig, DcBoxIndex,
};
use crate::kv::working_set::step_freeze_depth;
use crate::kv::{validate_zero_host_spill_dir, KV_PAGE_TOKENS};
use crate::EngineError;

use super::{args, CompiledLoadOptions};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CompiledSparseOverride {
    pub(crate) page_table_addr: u64,
    pub(crate) sparse_pos: i32,
}

#[derive(Clone, Copy)]
pub(crate) enum SparseOverrideSource<'a> {
    None,
    DcBox(&'a CompiledDcBoxState),
    #[cfg(test)]
    Slice(&'a [Option<CompiledSparseOverride>], usize),
}

impl SparseOverrideSource<'_> {
    pub(crate) fn get(self, visit: usize, slot: usize) -> Option<CompiledSparseOverride> {
        match self {
            Self::None => None,
            Self::DcBox(dc) => dc.sparse_override(visit, slot),
            #[cfg(test)]
            Self::Slice(s, ms) => s.get(visit * ms + slot).copied().flatten(),
        }
    }
}

pub(crate) fn plan_zero_host_kv_window(
    opts: &CompiledLoadOptions,
    max_ctx: usize,
) -> Result<(Option<DcBoxConfig>, usize), EngineError> {
    if !opts.zero_host_kv {
        if let Some(c) = opts.dc_box {
            c.validate()?;
        }
        return Ok((opts.dc_box, max_ctx));
    }
    let _ = validate_zero_host_spill_dir(opts.kv_cache_dir.as_deref())?;
    let c = opts.dc_box.unwrap_or_default();
    c.validate()?;
    let min_p = c.sink_pages.saturating_add(c.local_window_pages);
    let p = c.max_selected_pages().max(min_p).max(1);
    let t = (p * KV_PAGE_TOKENS)
        .min(max_ctx)
        .max(KV_PAGE_TOKENS.min(max_ctx));
    Ok((Some(c), t))
}

/// Result of one absorbed MLA `DC-Box` cold-page selection and `DirectBlockIo` fetch step.
#[derive(Debug, Clone)]
pub struct MlaDcBoxSelection {
    /// Selected logical page indices (`L0 ∪ top_k_ub ∪ top_k_mid ∪ L1_hot`).
    pub selected_pages: Vec<usize>,
    /// Verified cold page payloads fetched via `PreIoReadPlan` + `DirectBlockIo`.
    pub fetched_cold_pages: Vec<Vec<u8>>,
}

/// Opt-in `DC-Box` sparse decode state for [`super::CompiledEngine`] (`Gqa` & `MlaAbsorbed`).
pub struct CompiledDcBoxState {
    cfg: DcBoxConfig,
    zero_host_kv: bool,
    vram_hot_pages: usize,
    pub(crate) index: DcBoxIndex,
    pub(crate) cold_archive: Option<ColdBlockStore>,
    num_visits: usize,
    max_slots: usize,
    sparse_pts: Vec<(DeviceBuffer, PinnedHostBuffer)>,
    active: Vec<Option<CompiledSparseOverride>>,
    frozen_selected: Vec<Vec<usize>>,
    pub(crate) vram_resident: Vec<Vec<bool>>,
    freeze_depth: u32,
}

/// Target KV geometry for [`CompiledDcBoxState::new`].
#[derive(Clone, Copy)]
pub(crate) enum CompiledDcBoxTarget<'a> {
    Gqa {
        ctx: &'a L0Context,
        kv_quant: KvQuantMode,
        num_kv_heads: usize,
        head_dim: usize,
    },
    Mla(DcBoxLayout),
}

impl CompiledDcBoxState {
    pub(crate) fn new(
        target: CompiledDcBoxTarget<'_>,
        cfg: DcBoxConfig,
        (nv, mp, ms): (usize, usize, usize),
        spill_root: Option<&Path>,
        zero_host_kv: bool,
    ) -> Result<Self, EngineError> {
        cfg.validate()?;
        if zero_host_kv {
            let _ = validate_zero_host_spill_dir(spill_root)?;
        }
        let ms = ms.max(1);
        let (index, geom, sparse_pts) = match target {
            CompiledDcBoxTarget::Gqa {
                ctx,
                kv_quant,
                num_kv_heads: n_kv,
                head_dim: hd,
            } => {
                let b = mp.max(1) * 4;
                let pts: Vec<_> = (0..nv * ms)
                    .map(|_| {
                        Ok::<_, EngineError>((
                            DeviceBuffer::alloc_aligned(ctx, b)?,
                            PinnedHostBuffer::alloc_aligned(ctx, b)?,
                        ))
                    })
                    .collect::<Result<_, _>>()?;
                let g = args!(ColdPageGeometry::Gqa; kv_quant: kv_quant, num_kv_heads: n_kv, head_dim: hd);
                (DcBoxIndex::new_gqa(nv, n_kv, hd, mp)?, g, pts)
            }
            CompiledDcBoxTarget::Mla(layout) => (
                DcBoxIndex::new_mla(nv, mp, layout)?,
                ColdPageGeometry::MlaAbsorbed(layout),
                Vec::new(),
            ),
        };
        let cold_archive = spill_root
            .map(|r| ColdBlockStore::new_temp(r, geom, mp))
            .transpose()?;
        let hot_p = if zero_host_kv {
            cfg.max_selected_pages().min(mp).max(1)
        } else {
            mp
        };
        let tot = nv * ms;
        Ok(
            args!(Self; cfg: cfg, zero_host_kv: zero_host_kv, vram_hot_pages: hot_p, index: index,
            cold_archive: cold_archive, num_visits: nv, max_slots: ms, sparse_pts: sparse_pts,
            active: vec![None; tot], frozen_selected: vec![Vec::new(); tot],
            vram_resident: vec![vec![true; mp]; nv], freeze_depth: 0),
        )
    }

    /// Configured [`DcBoxConfig`].
    #[must_use]
    pub const fn config(&self) -> DcBoxConfig {
        self.cfg
    }
    /// `true` when zero-Host-USM direct-to-NVMe cold KV spilling is active.
    #[must_use]
    pub const fn is_zero_host_kv(&self) -> bool {
        self.zero_host_kv
    }
    /// Maximum VRAM-resident KV pages allowed under this plan.
    #[must_use]
    pub const fn vram_hot_pages(&self) -> usize {
        self.vram_hot_pages
    }
    /// Persistent Host-USM KV cache bytes (`0 B`).
    #[must_use]
    pub const fn host_usm_kv_bytes(&self) -> usize {
        0
    }
    /// Re-entrantly freezes or unfreezes `DC-Box` cold-page refreshes.
    pub fn set_working_set_frozen(&mut self, frozen: bool) {
        if step_freeze_depth(&mut self.freeze_depth, frozen) == 0 {
            self.frozen_selected.iter_mut().for_each(Vec::clear);
        }
    }
    /// Current re-entrant freeze depth (`0` = unfrozen).
    #[must_use]
    pub const fn freeze_depth(&self) -> u32 {
        self.freeze_depth
    }
    /// Total VRAM consumed by per-`(visit, slot)` compacted sparse page tables.
    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        self.sparse_pts.iter().map(|(d, _)| d.len() as u64).sum()
    }

    pub(crate) fn truncate_and_clear(&mut self, valid_tokens: usize) {
        let keep_pages = valid_tokens.div_ceil(KV_PAGE_TOKENS);
        self.active.fill(None);
        for sel in &mut self.frozen_selected {
            sel.retain(|&p| p < keep_pages);
        }
    }

    pub(crate) fn clear_slot(&mut self, slot: usize) {
        if slot < self.max_slots {
            for v in 0..self.num_visits {
                let i = v * self.max_slots + slot;
                self.active[i] = None;
                self.frozen_selected[i].clear();
            }
        }
    }

    pub(crate) fn reset(&mut self) {
        self.index.reset();
        self.active.fill(None);
        self.frozen_selected.iter_mut().for_each(Vec::clear);
        self.freeze_depth = 0;
        self.vram_resident.iter_mut().for_each(|r| r.fill(true));
    }

    pub(crate) fn sparse_override(&self, v: usize, s: usize) -> Option<CompiledSparseOverride> {
        (v < self.num_visits && s < self.max_slots)
            .then(|| self.active[v * self.max_slots + s])
            .flatten()
    }

    pub(crate) fn spill_cold_page_direct(
        &mut self,
        l: usize,
        p: usize,
        planes: [&[u8]; 3],
    ) -> Result<(), EngineError> {
        let cell = self
            .vram_resident
            .get_mut(l)
            .and_then(|r| r.get_mut(p))
            .ok_or(EngineError::InvalidKvPlan("MLA spill OOB"))?;
        let ar = self
            .cold_archive
            .as_mut()
            .ok_or(EngineError::InvalidKvPlan("missing DcBoxColdArchive"))?;
        ar.write_mla_page(ColdBlockKey::new(l as u16, 0, p as u32), planes)?;
        *cell = false;
        Ok(())
    }

    fn select_for_step(
        &mut self,
        (v, s, pos, m): (usize, usize, usize, usize),
        score_fn: impl FnOnce(&DcBoxIndex, usize) -> Result<Vec<DcBoxScores>, EngineError>,
    ) -> Result<Option<(usize, MlaDcBoxSelection)>, EngineError> {
        let (entry, tot) = (v * self.max_slots + s, pos + m);
        if !self.cfg.is_active(tot) {
            self.active[entry] = None;
            return Ok(None);
        }
        let frozen = self.freeze_depth > 0;
        if frozen && !self.frozen_selected[entry].is_empty() {
            let sel = self.frozen_selected[entry].clone();
            return Ok(Some((
                entry,
                args!(MlaDcBoxSelection; selected_pages: sel, fetched_cold_pages: Vec::new()),
            )));
        }
        let tp = tot.div_ceil(KV_PAGE_TOKENS);
        let selected_pages = select_pages_dual_channel(&score_fn(&self.index, tp)?, tp, &self.cfg);
        let fetched_cold_pages = match self.cold_archive.as_mut() {
            Some(ar) if !frozen => {
                let reqs: Vec<ColdBlockRequest> = selected_pages
                    .iter()
                    .map(|&p| ar.make_request(s, ColdBlockKey::new(v as u16, s as u16, p as u32)))
                    .collect();
                let res = &self.vram_resident[v];
                ar.fetch_plan(&PreIoReadPlan::build(&reqs, |k| {
                    res.get(k.page_id as usize).copied().unwrap_or(true)
                }))?
            }
            _ => Vec::new(),
        };
        if frozen {
            self.frozen_selected[entry].clone_from(&selected_pages);
        }
        Ok(Some((
            entry,
            args!(MlaDcBoxSelection; selected_pages: selected_pages, fetched_cold_pages: fetched_cold_pages),
        )))
    }

    pub(crate) fn prepare_visit_slot(
        &mut self,
        list: &mut ImmediateList,
        step: (usize, usize, usize, usize),
        q_heads: &[f32],
        full_pt: &[i32],
    ) -> Result<Option<Vec<Vec<u8>>>, EngineError> {
        let Some((entry, out)) =
            self.select_for_step(step, |i, tp| Ok(i.score_gqa_pages(step.0, q_heads, tp)?))?
        else {
            return Ok(None);
        };
        let comp = compact_sparse_page_table(full_pt, &out.selected_pages, step.2, step.3)?;
        let (d_pt, h_pt) = self
            .sparse_pts
            .get_mut(entry)
            .ok_or(EngineError::InvalidKvPlan("requires GQA DC-Box"))?;
        let b = bytemuck::cast_slice(&comp.physical_page_table);
        h_pt.as_bytes_mut()[..b.len()].copy_from_slice(b);
        list.copy_h2d(d_pt, h_pt, b.len(), None, &[])?;
        self.active[entry] = Some(
            args!(CompiledSparseOverride; page_table_addr: d_pt.device_addr(), sparse_pos: comp.sparse_pos_start as i32),
        );
        Ok(Some(out.fetched_cold_pages))
    }

    pub(crate) fn prepare_mla_visit_slot(
        &mut self,
        step: (usize, usize, usize, usize),
        q_nope: &[f32],
        q_pe: &[f32],
    ) -> Result<Option<MlaDcBoxSelection>, EngineError> {
        let Some((entry, out)) = self.select_for_step(step, |i, tp| {
            Ok(i.score_mla_pages(step.0, q_nope, q_pe, tp)?)
        })?
        else {
            return Ok(None);
        };
        let pfx = out
            .selected_pages
            .iter()
            .filter(|&&p| p < step.2 / KV_PAGE_TOKENS)
            .count();
        let sp = (pfx * KV_PAGE_TOKENS + (step.2 % KV_PAGE_TOKENS)) as i32;
        self.active[entry] =
            Some(args!(CompiledSparseOverride; page_table_addr: 0, sparse_pos: sp));
        Ok(Some(out))
    }
}

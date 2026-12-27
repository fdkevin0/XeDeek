//! Opt-in `DC-Box` sparse decoding state and per-`(visit, slot)` page-table overrides for [`super::CompiledEngine`].

use std::path::Path;

use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_l0::{DeviceBuffer, ImmediateList, L0Context, PinnedHostBuffer};

use crate::kv::dc_box::working_set::step_freeze_depth;
use crate::kv::dc_box::{
    compact_sparse_page_table, select_pages_dual_channel, ColdBlockKey, ColdBlockRequest,
    DcBoxColdArchive, DcBoxConfig, DcBoxIndex, DcBoxPageGeometry, PreIoReadPlan,
};
use crate::kv::KV_PAGE_TOKENS;
use crate::EngineError;

use super::args;

/// Active per-`(visit, slot)` compacted sparse page-table override prepared by `DC-Box`.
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
            Self::Slice(s, max_slots) => s.get(visit * max_slots + slot).copied().flatten(),
        }
    }
}

/// Opt-in `DC-Box` sparse decode state for [`super::CompiledEngine`].
pub struct CompiledDcBoxState {
    cfg: DcBoxConfig,
    index: DcBoxIndex,
    cold_archive: Option<DcBoxColdArchive>,
    num_visits: usize,
    max_slots: usize,
    sparse_pts: Vec<(DeviceBuffer, PinnedHostBuffer)>,
    active: Vec<Option<CompiledSparseOverride>>,
    frozen_selected: Vec<Vec<usize>>,
    vram_resident: Vec<Vec<bool>>,
    freeze_depth: u32,
}

impl CompiledDcBoxState {
    pub(crate) fn allocate(
        ctx: &L0Context,
        cfg: DcBoxConfig,
        kv_quant: KvQuantMode,
        (nv, n_kv, hd, max_pages, max_slots): (usize, usize, usize, usize, usize),
        spill_root: Option<&Path>,
    ) -> Result<Self, EngineError> {
        cfg.validate()?;
        let index = DcBoxIndex::new_gqa(nv, n_kv, hd, max_pages)?;
        let geom = DcBoxPageGeometry::Gqa {
            kv_quant,
            num_kv_heads: n_kv,
            head_dim: hd,
        };
        let cold_archive = spill_root
            .map(|r| DcBoxColdArchive::new_temp(r, geom, max_pages))
            .transpose()?;
        let (pt_b, tot) = (max_pages.max(1) * 4, nv * max_slots);
        let sparse_pts = (0..tot)
            .map(|_| {
                Ok::<_, EngineError>((
                    DeviceBuffer::alloc_aligned(ctx, pt_b)?,
                    PinnedHostBuffer::alloc_aligned(ctx, pt_b)?,
                ))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(args!(Self;
            cfg: cfg, index: index, cold_archive: cold_archive, num_visits: nv, max_slots: max_slots,
            sparse_pts: sparse_pts, active: vec![None; tot], frozen_selected: vec![Vec::new(); tot],
            vram_resident: vec![vec![true; max_pages]; nv], freeze_depth: 0
        ))
    }

    /// Returns the configured [`DcBoxConfig`].
    #[must_use]
    pub const fn config(&self) -> DcBoxConfig {
        self.cfg
    }

    /// Re-entrantly freezes (`true`) or unfreezes (`false`) `DC-Box` cold-page selection refreshes.
    pub fn set_working_set_frozen(&mut self, frozen: bool) {
        if step_freeze_depth(&mut self.freeze_depth, frozen) == 0 {
            self.frozen_selected.iter_mut().for_each(Vec::clear);
        }
    }

    /// Returns the current re-entrant freeze depth (`0` = unfrozen).
    #[must_use]
    pub const fn freeze_depth(&self) -> u32 {
        self.freeze_depth
    }

    /// Total VRAM consumed by per-`(visit, slot)` compacted sparse page tables.
    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        self.sparse_pts.iter().map(|(d, _)| d.len() as u64).sum()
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

    pub(crate) fn sparse_override(
        &self,
        visit: usize,
        slot: usize,
    ) -> Option<CompiledSparseOverride> {
        (visit < self.num_visits && slot < self.max_slots)
            .then(|| self.active[visit * self.max_slots + slot])
            .flatten()
    }

    pub(crate) fn prepare_visit_slot(
        &mut self,
        list: &mut ImmediateList,
        (visit, slot, pos_start, m): (usize, usize, usize, usize),
        q_heads: &[f32],
        full_pt: &[i32],
    ) -> Result<Option<Vec<Vec<u8>>>, EngineError> {
        let (entry, tot) = (visit * self.max_slots + slot, pos_start + m);
        if !self.cfg.is_active(tot) {
            self.active[entry] = None;
            return Ok(None);
        }
        let frozen = self.freeze_depth > 0;
        let (sel, fetched) = if frozen && !self.frozen_selected[entry].is_empty() {
            (self.frozen_selected[entry].clone(), Vec::new())
        } else {
            let tp = tot.div_ceil(KV_PAGE_TOKENS);
            let sel = select_pages_dual_channel(
                &self.index.score_gqa_pages(visit, q_heads, tp)?,
                tp,
                &self.cfg,
            );
            let fetched = match self.cold_archive.as_mut() {
                Some(ar) if !frozen => {
                    let reqs: Vec<ColdBlockRequest> = sel
                        .iter()
                        .map(|&p| {
                            ar.make_request(
                                slot,
                                ColdBlockKey::new(visit as u16, slot as u16, p as u32),
                            )
                        })
                        .collect();
                    let res = &self.vram_resident[visit];
                    ar.fetch_plan(&PreIoReadPlan::build(&reqs, |k| {
                        res.get(k.page_id as usize).copied().unwrap_or(true)
                    }))?
                }
                _ => Vec::new(),
            };
            if frozen {
                self.frozen_selected[entry].clone_from(&sel);
            }
            (sel, fetched)
        };
        let comp = compact_sparse_page_table(full_pt, &sel, pos_start, m)?;
        let (d_pt, h_pt) = &mut self.sparse_pts[entry];
        let b = bytemuck::cast_slice(&comp.physical_page_table);
        h_pt.as_bytes_mut()[..b.len()].copy_from_slice(b);
        list.copy_h2d(d_pt, h_pt, b.len(), None, &[])?;
        self.active[entry] = Some(args!(CompiledSparseOverride;
            page_table_addr: d_pt.device_addr(), sparse_pos: comp.sparse_pos_start as i32
        ));
        Ok(Some(fetched))
    }
}

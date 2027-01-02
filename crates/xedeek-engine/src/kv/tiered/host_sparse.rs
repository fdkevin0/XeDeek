//! Host-pinned sparse KV planning, backing action decisions, USM mirrors, and D2H transfer helpers.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use crate::causal_target::{upload_buf, MAX_VERIFY_M};
use crate::kv::cold_pool::{
    ColdBlockPool, ColdPoolConfig, DEFAULT_COLD_NVME_THRESHOLD_TOKENS, DEFAULT_COLD_WINDOW_PAGES,
    DEFAULT_COLD_WRITE_RING_PAGES,
};
use crate::kv::cold_store::unpack_quad_payload;
use crate::kv::mflashkv::MFlashKvOverlay;
use crate::kv::nvme::{ColdBoxDirectory, ColdExtentPayload, MountedCheckpointGuard, PrefixHash};
use crate::kv::paged::{
    kv_page_byte_strides, KvPageLayout, KvSlotAllocator, MultiSlotPagePool, QsaLayerKvBuffers,
};
use crate::kv::working_set::{HostSparseKvSlotCache, L4WorkingSetConfig};
use crate::kv::KV_PAGE_TOKENS;
use crate::EngineError;
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::ModelConfig;
use xedeek_gpu::{
    DeviceBuffer, ImmediateList, L0Context, L0Runtime, PagedKvBufs, PinnedHostBuffer,
};

use super::lookahead::QsaLookaheadScheduler;

/// Maximum KV tokens retained in VRAM when `host_sparse_kv` is enabled (`16,384`).
pub const HOST_SPARSE_KV_VRAM_CAP_TOKENS: usize = 16_384;

/// Returns the VRAM KV token cap for `num_kv_layers` QSA layers (`32,768` when `<= 7`, `16,384` otherwise).
#[must_use]
pub const fn host_sparse_kv_vram_cap_for_layers(num_kv_layers: usize) -> usize {
    if num_kv_layers <= 7 {
        HOST_SPARSE_KV_VRAM_CAP_TOKENS * 2
    } else {
        HOST_SPARSE_KV_VRAM_CAP_TOKENS
    }
}

/// Computes the effective sparse QSA/DSA token budget clamped to `cap_tokens`.
#[inline]
#[must_use]
pub(crate) fn sparse_budget(cfg: &ModelConfig, cap_tokens: usize) -> usize {
    let b = if cfg.mixer.qsa_budget > 0 {
        cfg.mixer.qsa_budget as usize
    } else if cfg.nemochonk.dsa_topk > 0 {
        cfg.nemochonk.dsa_topk as usize
    } else {
        2048
    };
    b.min(cap_tokens).max(1)
}

/// Combined VRAM + pinned-host sparse KV plan for long-context QSA layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostSparseKvPlan {
    /// True when KV spills to host DDR5 beyond the VRAM residency window.
    pub host_sparse_kv: bool,
    /// VRAM KV token capacity (`min(max_ctx, max(qsa_budget, 16384))` when sparse).
    pub vram_cap_tokens: usize,
    /// VRAM L1 KV page layout.
    pub vram_layout: KvPageLayout,
    /// Optional host DDR5 full-context KV page layout.
    pub host_layout: Option<KvPageLayout>,
    /// Optional host->VRAM staging buffer page layout (`qsa_budget` tokens).
    pub stage_layout: Option<KvPageLayout>,
    /// Start slot of the upper sparse KV cache region (typically `qsa_budget = 2048`).
    pub slot_cache_begin: usize,
    /// Number of slots in the upper sparse KV cache region (typically `14,336`).
    pub slot_cache_cap: usize,
}

impl HostSparseKvPlan {
    /// Computes the VRAM, host, staging, and sparse-slot window plan for `max_ctx`.
    pub fn plan(
        cfg: &ModelConfig,
        max_ctx: usize,
        host_sparse_kv: bool,
    ) -> Result<Self, EngineError> {
        Self::plan_with_layers(
            cfg,
            (cfg.num_full_attn_layers() as usize).max(1),
            max_ctx,
            host_sparse_kv,
        )
    }

    /// Computes the VRAM, host, staging, and sparse-slot window plan for an explicit `num_kv_layers` slice.
    pub fn plan_with_layers(
        cfg: &ModelConfig,
        num_kv_layers: usize,
        max_ctx: usize,
        host_sparse_kv: bool,
    ) -> Result<Self, EngineError> {
        Self::plan_with_layers_quant(
            cfg,
            num_kv_layers,
            max_ctx,
            host_sparse_kv,
            KvQuantMode::Q8_0,
        )
    }

    /// Computes the VRAM, host, staging, and sparse-slot window plan with explicit [`KvQuantMode`].
    pub fn plan_with_layers_quant(
        cfg: &ModelConfig,
        num_kv_layers: usize,
        max_ctx: usize,
        host_sparse_kv: bool,
        kv_quant: KvQuantMode,
    ) -> Result<Self, EngineError> {
        cfg.validate()?;
        let (max_ctx, qsa_budget) = (max_ctx.max(1), sparse_budget(cfg, usize::MAX));
        let plan_kv = |tokens| KvPageLayout::plan_with_layers(cfg, num_kv_layers, tokens, kv_quant);
        if !host_sparse_kv {
            return Ok(Self {
                host_sparse_kv: false,
                vram_cap_tokens: max_ctx,
                vram_layout: plan_kv(max_ctx)?,
                host_layout: None,
                stage_layout: None,
                slot_cache_begin: 0,
                slot_cache_cap: 0,
            });
        }
        let vram_cap_tokens =
            max_ctx.min(qsa_budget.max(host_sparse_kv_vram_cap_for_layers(num_kv_layers)));
        let slot_cache_begin = qsa_budget.min(vram_cap_tokens);
        Ok(Self {
            host_sparse_kv: true,
            vram_cap_tokens,
            vram_layout: plan_kv(vram_cap_tokens)?,
            host_layout: Some(plan_kv(max_ctx)?),
            stage_layout: Some(plan_kv(vram_cap_tokens.min(qsa_budget))?),
            slot_cache_begin,
            slot_cache_cap: vram_cap_tokens.saturating_sub(slot_cache_begin),
        })
    }
}

/// Decision produced by [`plan_kv_backing_action`] for a target token range `[pos_start..pos_start + m)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvBackingAction {
    /// Ensure VRAM KV pages exist through `end_pos`.
    EnsureVram {
        /// End logical token position (`pos_start + m`).
        end_pos: usize,
    },
    /// Migrate `[0..copy_tokens)` from VRAM KV to pinned host KV, then serve from host.
    MigrateVramToHost {
        /// Number of existing tokens to copy from VRAM to pinned host KV.
        copy_tokens: usize,
    },
    /// Host pinned KV is already active (`migrated == true`).
    UseHost,
}

/// Computes whether `[pos_start..pos_start + m)` fits in VRAM, requires VRAM->Host migration, or uses Host KV.
pub fn plan_kv_backing_action(
    max_ctx: usize,
    vram_cap_tokens: usize,
    has_host_sparse: bool,
    migrated: bool,
    allocated_vram_tokens: usize,
    pos_start: usize,
    m: usize,
) -> Result<KvBackingAction, EngineError> {
    let end_pos = pos_start
        .checked_add(m)
        .filter(|&e| e <= max_ctx)
        .ok_or(EngineError::InvalidKvPlan("KV page capacity exhausted"))?;
    if !has_host_sparse || (!migrated && end_pos <= vram_cap_tokens) {
        Ok(KvBackingAction::EnsureVram { end_pos })
    } else if migrated {
        Ok(KvBackingAction::UseHost)
    } else {
        let copy_tokens = pos_start.max(allocated_vram_tokens).min(vram_cap_tokens);
        Ok(KvBackingAction::MigrateVramToHost { copy_tokens })
    }
}

/// Returns the GPU-visible virtual address of a USM pinned host buffer.
#[inline]
pub(crate) fn pinned_addr(buf: &PinnedHostBuffer) -> u64 {
    (buf.as_bytes().as_ptr() as usize) as u64
}

/// Copies 4 KV planes (`k_pages`, `v_pages`, `k_scales`, `v_scales`) D2H into `hsk` for QSA layer `qi`.
pub(crate) fn copy_kv_quad_d2h(
    list: &mut ImmediateList,
    hsk: &mut QsaHostSparseKv,
    kv: &QsaLayerKvBuffers,
    qi: usize,
    [dk, sk, kb]: [usize; 3],
    [ds, ss, sb]: [usize; 3],
) -> Result<(), EngineError> {
    for (dst, src, doff, soff, n) in [
        (&mut hsk.host_k_pages[qi], &kv.k_pages, dk, sk, kb),
        (&mut hsk.host_v_pages[qi], &kv.v_pages, dk, sk, kb),
        (&mut hsk.host_k_scales[qi], &kv.k_scales, ds, ss, sb),
        (&mut hsk.host_v_scales[qi], &kv.v_scales, ds, ss, sb),
    ] {
        list.copy_d2h_at(dst, doff, src, soff, n, None, &[])?;
    }
    Ok(())
}

/// Uploads any newly allocated physical page IDs for `slot` from `pool` into `d_pt`.
pub(crate) fn sync_pool_page_table(
    pool: &mut MultiSlotPagePool,
    slot: usize,
    stage: &mut PinnedHostBuffer,
    d_pt: &mut DeviceBuffer,
    list: &mut ImmediateList,
) -> Result<(), EngineError> {
    pool.sync_unsynced(slot, |synced, entries| {
        let (off, bytes): (usize, &[u8]) = (synced * 4, bytemuck::cast_slice(entries));
        let end = off
            .checked_add(bytes.len())
            .filter(|&e| e <= stage.len())
            .ok_or(EngineError::InvalidKvPlan("KV page table staging overflow"))?;
        stage.as_bytes_mut()[off..end].copy_from_slice(bytes);
        list.copy_h2d_at(d_pt, off, stage, off, bytes.len(), None, &[])?;
        Ok(())
    })
}

/// Shared multi-slot VRAM KV page allocator + per-slot pinned staging mirror (`max_batch_size > 1`).
pub(crate) struct FlashNextKvPool {
    pub(crate) pool: MultiSlotPagePool,
    pub(crate) h_pt_stage: Vec<PinnedHostBuffer>,
}

impl FlashNextKvPool {
    pub(crate) fn new(
        ctx: &L0Context,
        total_pages: usize,
        per_slot_max_pages: usize,
        max_slots: usize,
    ) -> Result<Self, EngineError> {
        let stage_bytes = (per_slot_max_pages * 4).max(64);
        let h_pt_stage = (0..max_slots)
            .map(|_| PinnedHostBuffer::alloc_aligned(ctx, stage_bytes))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            pool: MultiSlotPagePool::new(total_pages, per_slot_max_pages, max_slots)?,
            h_pt_stage,
        })
    }

    pub(crate) fn sync_page_table_slot(
        &mut self,
        slot: usize,
        d_pt: &mut DeviceBuffer,
        list: &mut ImmediateList,
    ) -> Result<(), EngineError> {
        let stage = self
            .h_pt_stage
            .get_mut(slot)
            .ok_or(EngineError::InvalidKvPlan(
                "KV page table slot out of range",
            ))?;
        sync_pool_page_table(&mut self.pool, slot, stage, d_pt, list)
    }
}

/// Lazily mounted cold NVMe session extents attached by reference to a [`QsaHostSparseKv`] slot.
///
/// Dropping this struct drops [`MountedCheckpointGuard`], releasing its GC pin in `NvmePrefixStore`.
pub(crate) struct MountedColdSession {
    dir: ColdBoxDirectory,
    guard: MountedCheckpointGuard,
    page_index: HashMap<(u16, u32), usize>,
    page_k_b: usize,
    page_s_b: usize,
}

impl MountedColdSession {
    pub(crate) fn new(
        dir: ColdBoxDirectory,
        guard: MountedCheckpointGuard,
        page_k_b: usize,
        page_s_b: usize,
    ) -> Result<Self, EngineError> {
        let expected_pb = 2 * (page_k_b + page_s_b);
        if !dir.cold_entries.is_empty() && guard.cold_kv_page_bytes() != expected_pb {
            return Err(EngineError::InvalidKvPlan(
                "mounted cold extent page_bytes mismatches QSA layer geometry",
            ));
        }
        if dir.cold_entries.len() != guard.cold_kv_block_hashes().len() {
            return Err(EngineError::InvalidKvPlan(
                "mounted ColdBoxDirectory entry count mismatches cold_kv_block_hashes",
            ));
        }
        let page_index = dir
            .cold_entries
            .iter()
            .copied()
            .enumerate()
            .map(|(idx, coord)| (coord, idx))
            .collect();
        Ok(Self {
            dir,
            guard,
            page_index,
            page_k_b,
            page_s_b,
        })
    }

    pub(crate) fn extent_hash(&self, qi: usize, lpage: usize) -> Option<PrefixHash> {
        let &idx = self.page_index.get(&(qi as u16, lpage as u32))?;
        self.guard.cold_kv_block_hashes().get(idx).copied()
    }

    pub(crate) fn read_page_into(
        &self,
        qi: usize,
        lpage: usize,
        dst_page_idx: usize,
        dst: &mut [&mut [u8]; 4],
    ) -> Result<bool, EngineError> {
        let Some(&idx) = self.page_index.get(&(qi as u16, lpage as u32)) else {
            return Ok(false);
        };
        let raw = self.guard.read_cold_kv_block(idx)?;
        let (pk, ps) = (self.page_k_b, self.page_s_b);
        if raw.len() != 2 * (pk + ps) {
            return Err(EngineError::InvalidKvPlan(
                "mounted cold KV block payload length mismatch",
            ));
        }
        unpack_quad_payload(&raw, [pk, pk, ps, ps], dst_page_idx, dst);
        Ok(true)
    }

    pub(crate) fn invalidate_from(&mut self, valid_end: usize) {
        let keep_pages = valid_end.div_ceil(KV_PAGE_TOKENS) as u32;
        self.page_index.retain(|&(_, lp), _| lp < keep_pages);
        self.dir.total_pages = self.dir.total_pages.min(keep_pages);
    }
}

/// Optional host-pinned sparse KV mirror used when `max_ctx > qsa_vram_cap_tokens`.
pub struct QsaHostSparseKv {
    pub(crate) host_layout: KvPageLayout,
    pub(crate) host_cap_tokens: usize,
    pub(crate) host_k_pages: Vec<PinnedHostBuffer>,
    pub(crate) host_v_pages: Vec<PinnedHostBuffer>,
    pub(crate) host_k_scales: Vec<PinnedHostBuffer>,
    pub(crate) host_v_scales: Vec<PinnedHostBuffer>,
    pub(crate) d_host_page_table: DeviceBuffer,
    pub(crate) d_read_page_table: Option<DeviceBuffer>,
    pub(crate) cold_pool: Option<ColdBlockPool>,
    pub(crate) mounted_cold: Option<MountedColdSession>,
    pub(crate) stage_k_pages: PinnedHostBuffer,
    pub(crate) stage_v_pages: PinnedHostBuffer,
    pub(crate) stage_k_scales: PinnedHostBuffer,
    pub(crate) stage_v_scales: PinnedHostBuffer,
    pub(crate) h_qsa_indices: PinnedHostBuffer,
    pub(crate) h_qsa_count: PinnedHostBuffer,
    pub(crate) h_qsa_upload_buf: Option<PinnedHostBuffer>,
    pub(crate) qsa_sel_scratch: Vec<i32>,
    pub(crate) slot_caches: Vec<HostSparseKvSlotCache>,
    pub(crate) slot_cache_begin: usize,
    pub(crate) lookahead: Option<QsaLookaheadScheduler>,
    pub(crate) working_set_freeze_depth: u32,
    pub(crate) decode_step: u64,
    pub(crate) migrated: bool,
}

impl QsaHostSparseKv {
    /// Minimum demand-sized host KV allocation floor (`65,536` tokens).
    pub(crate) const MIN_HOST_BACKING_TOKENS: usize = 65_536;

    pub(crate) fn target_host_backing_tokens(needed_tokens: usize, max_tokens: usize) -> usize {
        let desired = needed_tokens.max(Self::MIN_HOST_BACKING_TOKENS.min(max_tokens));
        desired
            .checked_next_power_of_two()
            .unwrap_or(max_tokens)
            .min(max_tokens)
            .max(1)
    }

    #[inline]
    #[must_use]
    pub(crate) fn is_nvme_streaming(&self) -> bool {
        self.cold_pool.is_some()
    }

    /// Re-entrantly freezes (`true`) or unfreezes (`false`) the `L4` working set for speculative
    /// decoding rounds. Drains any in-flight lookahead prefetch on `0 -> 1` freeze transition.
    pub(crate) fn set_working_set_frozen(&mut self, frozen: bool) {
        if frozen {
            if self.working_set_freeze_depth == 0 {
                self.cancel_lookahead();
            }
            self.working_set_freeze_depth = self.working_set_freeze_depth.saturating_add(1);
        } else {
            self.working_set_freeze_depth = self.working_set_freeze_depth.saturating_sub(1);
        }
        if let Some(ref mut la) = self.lookahead {
            la.set_working_set_frozen(frozen);
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_working_set_frozen(&self) -> bool {
        self.working_set_freeze_depth > 0
    }

    /// Attaches a lazily mounted cold NVMe session checkpoint by reference (zero full-KV reload).
    pub(crate) fn mount_cold_session(
        &mut self,
        dir: ColdBoxDirectory,
        guard: MountedCheckpointGuard,
    ) -> Result<(), EngineError> {
        let (pk, ps) = kv_page_byte_strides(
            self.host_layout.kv_quant,
            self.host_layout.num_kv_heads,
            self.host_layout.head_dim,
        );
        self.mounted_cold = Some(MountedColdSession::new(dir, guard, pk, ps)?);
        Ok(())
    }

    /// Captures cold NVMe `.blk` extent refs and `.box` directory metadata for `num_tokens`
    /// without reloading all cold pages into the hot `state_slab`.
    pub(crate) fn capture_cold_extents(
        &mut self,
        num_tokens: usize,
        hot_sink_pages: usize,
        hot_tail_pages: usize,
    ) -> Result<Option<(usize, usize, usize, ColdExtentPayload)>, EngineError> {
        if !self.migrated || !self.is_nvme_streaming() {
            return Ok(None);
        }
        let total_pages = num_tokens.div_ceil(KV_PAGE_TOKENS);
        let sink_pages = hot_sink_pages.min(total_pages);
        let tail_start = total_pages.saturating_sub(hot_tail_pages).max(sink_pages);
        let tail_pages = total_pages.saturating_sub(tail_start);
        if sink_pages >= tail_start {
            return Ok(None);
        }
        let (pk, ps) = kv_page_byte_strides(
            self.host_layout.kv_quant,
            self.host_layout.num_kv_heads,
            self.host_layout.head_dim,
        );
        let page_bytes = 2 * (pk + ps);
        let n_kv = self.host_layout.num_kv_layers;
        let (mut existing_entries, mut existing_hashes, mut new_entries, mut new_pages) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut dk, mut dv, mut dks, mut dvs) =
            (vec![0u8; pk], vec![0u8; pk], vec![0u8; ps], vec![0u8; ps]);
        for qi in 0..n_kv {
            for lp in sink_pages..tail_start {
                if self
                    .cold_pool
                    .as_ref()
                    .is_none_or(|p| p.resident_slot_of(qi, lp).is_none())
                {
                    if let Some(bh) = self
                        .mounted_cold
                        .as_ref()
                        .and_then(|mc| mc.extent_hash(qi, lp))
                    {
                        existing_entries.push((qi as u16, lp as u32));
                        existing_hashes.push(bh);
                        continue;
                    }
                }
                self.read_logical_kv_pages(qi, lp, 1, &mut [&mut dk, &mut dv, &mut dks, &mut dvs])?;
                let mut packed = Vec::with_capacity(page_bytes);
                for plane in [&dk, &dv, &dks, &dvs] {
                    packed.extend_from_slice(plane);
                }
                new_entries.push((qi as u16, lp as u32));
                new_pages.push(packed);
            }
        }
        existing_entries.extend(new_entries);
        let dir = ColdBoxDirectory {
            num_kv_layers: n_kv as u32,
            total_pages: total_pages as u32,
            hot_sink_pages: sink_pages as u32,
            hot_tail_start_page: tail_start as u32,
            hot_tail_pages: tail_pages as u32,
            cold_entries: existing_entries,
            dc_box_summary: Vec::new(),
        };
        let payload = ColdExtentPayload {
            box_payload: dir.encode(),
            cold_kv_page_bytes: page_bytes as u32,
            cold_kv_page_count: (n_kv * (tail_start - sink_pages)) as u32,
            existing_cold_kv_hashes: existing_hashes,
            cold_kv_pages: new_pages,
        };
        Ok(Some((sink_pages, tail_start, tail_pages, payload)))
    }

    #[inline]
    #[must_use]
    pub(crate) fn has_active_lookahead(&self) -> bool {
        self.migrated
            && self.cold_pool.is_some()
            && !self.is_working_set_frozen()
            && self
                .lookahead
                .as_ref()
                .is_some_and(QsaLookaheadScheduler::is_overlay_active)
    }

    pub(crate) fn cancel_lookahead(&mut self) {
        if let (Some(la), Some(pool)) = (self.lookahead.as_mut(), self.cold_pool.as_mut()) {
            la.cancel_and_drain(pool);
        }
    }

    #[inline]
    pub(crate) fn planes(&self, qi: Option<usize>) -> [&PinnedHostBuffer; 4] {
        match qi {
            Some(q) => [
                &self.host_k_pages[q],
                &self.host_v_pages[q],
                &self.host_k_scales[q],
                &self.host_v_scales[q],
            ],
            None => [
                &self.stage_k_pages,
                &self.stage_v_pages,
                &self.stage_k_scales,
                &self.stage_v_scales,
            ],
        }
    }

    /// Returns GPU-visible [`PagedKvBufs`] pointing to either layer `qi`'s host buffers or staging buffers.
    #[inline]
    pub(crate) fn kv_bufs(
        &self,
        qi: Option<usize>,
        read_pt: bool,
    ) -> Result<PagedKvBufs, EngineError> {
        let page_table = if read_pt {
            self.d_read_page_table
                .as_ref()
                .ok_or_else(|| EngineError::Runtime("missing d_read_page_table".into()))?
                .device_addr()
        } else {
            self.d_host_page_table.device_addr()
        };
        let [kp, vp, ks, vs] = self.planes(qi);
        Ok(PagedKvBufs {
            k_pages: pinned_addr(kp),
            k_scales: pinned_addr(ks),
            v_pages: pinned_addr(vp),
            v_scales: pinned_addr(vs),
            page_table,
        })
    }

    /// Lazily allocates or grows pinned Host-USM KV backing buffers to cover `needed_tokens`.
    pub(crate) fn ensure_host_backing_capacity(
        &mut self,
        ctx: &L0Context,
        needed_tokens: usize,
    ) -> Result<(), EngineError> {
        let n_kv = self.host_layout.num_kv_layers;
        if n_kv == 0 {
            return Ok(());
        }
        let (target_pages, new_cap_tokens) = if let Some(ref pool) = self.cold_pool {
            if self.host_k_pages.len() == n_kv {
                return Ok(());
            }
            (pool.window_pages(), self.host_layout.max_tokens)
        } else {
            if self.host_k_pages.len() == n_kv && needed_tokens <= self.host_cap_tokens {
                return Ok(());
            }
            let pages =
                Self::target_host_backing_tokens(needed_tokens, self.host_layout.max_tokens)
                    .div_ceil(KV_PAGE_TOKENS)
                    .min(self.host_layout.max_pages)
                    .max(1);
            (pages, pages * KV_PAGE_TOKENS)
        };
        let page_stride = target_pages * self.host_layout.num_kv_heads * KV_PAGE_TOKENS;
        let (data_b, scale_b) = (
            page_stride * self.host_layout.data_bytes_per_ht,
            page_stride * self.host_layout.scale_halves_per_ht * 2,
        );
        for (vec, bytes) in [
            (&mut self.host_k_pages, data_b),
            (&mut self.host_v_pages, data_b),
            (&mut self.host_k_scales, scale_b),
            (&mut self.host_v_scales, scale_b),
        ] {
            if vec.is_empty() {
                *vec = (0..n_kv)
                    .map(|_| Ok(PinnedHostBuffer::alloc_aligned(ctx, bytes)?))
                    .collect::<Result<_, EngineError>>()?;
            } else {
                for slot in vec.iter_mut() {
                    let mut next = PinnedHostBuffer::alloc_aligned(ctx, bytes)?;
                    let n = slot.len().min(bytes);
                    next.as_bytes_mut()[..n].copy_from_slice(&slot.as_bytes()[..n]);
                    *slot = next;
                }
            }
        }
        self.host_cap_tokens = new_cap_tokens;
        Ok(())
    }

    pub(crate) fn prepare_cold_write_range(
        &mut self,
        pos_start: usize,
        m: usize,
    ) -> Result<usize, EngineError> {
        let Some(ref mut pool) = self.cold_pool else {
            return Ok(0);
        };
        let mut pl = [
            &mut self.host_k_pages,
            &mut self.host_v_pages,
            &mut self.host_k_scales,
            &mut self.host_v_scales,
        ]
        .map(|v| v.iter_mut().map(PinnedHostBuffer::as_bytes_mut).collect());
        pool.prepare_write_range(pos_start, m, &mut pl)
    }

    pub(crate) fn read_logical_kv_pages(
        &mut self,
        qi: usize,
        start_page: usize,
        num_pages: usize,
        dst: &mut [&mut [u8]; 4],
    ) -> Result<(), EngineError> {
        if num_pages == 0 {
            return Ok(());
        }
        let host = [
            self.host_k_pages[qi].as_bytes(),
            self.host_v_pages[qi].as_bytes(),
            self.host_k_scales[qi].as_bytes(),
            self.host_v_scales[qi].as_bytes(),
        ];
        if let Some(ref mut pool) = self.cold_pool {
            pool.read_logical_planes(qi, start_page, num_pages, host, dst)?;
            if let Some(ref mounted) = self.mounted_cold {
                for i in 0..num_pages {
                    let lp = start_page + i;
                    if pool.resident_slot_of(qi, lp).is_none() {
                        let _ = mounted.read_page_into(qi, lp, i, dst)?;
                    }
                }
            }
            return Ok(());
        }
        let (pk, ps) = kv_page_byte_strides(
            self.host_layout.kv_quant,
            self.host_layout.num_kv_heads,
            self.host_layout.head_dim,
        );
        for (i, st) in [pk, pk, ps, ps].into_iter().enumerate() {
            dst[i][..num_pages * st]
                .copy_from_slice(&host[i][start_page * st..(start_page + num_pages) * st]);
        }
        Ok(())
    }

    pub(crate) fn invalidate_from(&mut self, valid_end: usize) {
        for sc in &mut self.slot_caches {
            sc.invalidate_from(valid_end as i32);
        }
        if let Some(ref mut la) = self.lookahead {
            la.invalidate_from(valid_end, self.cold_pool.as_mut());
        }
        if let Some(ref mut pool) = self.cold_pool {
            pool.invalidate_from_pos(valid_end);
        }
        if let Some(ref mut mounted) = self.mounted_cold {
            mounted.invalidate_from(valid_end);
        }
    }

    pub(crate) fn reset(&mut self, max_ctx: usize, migrated: bool) {
        self.migrated = migrated;
        self.decode_step = 0;
        self.working_set_freeze_depth = 0;
        self.mounted_cold = None;
        if let Some(ref mut la) = self.lookahead {
            la.reset(self.cold_pool.as_mut());
        }
        if let Some(ref mut pool) = self.cold_pool {
            pool.reset();
        }
        let cap = self
            .slot_caches
            .first()
            .map_or(0, HostSparseKvSlotCache::slot_cap);
        for sc in &mut self.slot_caches {
            sc.ensure_initialized(max_ctx, self.slot_cache_begin, cap);
            sc.reset();
        }
    }
}

impl Drop for QsaHostSparseKv {
    fn drop(&mut self) {
        self.cancel_lookahead();
    }
}

/// Allocates one slot's host-pinned sparse KV mirror and optional NVMe cold block pool.
#[expect(
    clippy::too_many_arguments,
    reason = "constructs host-pinned sparse KV mirror and optional NVMe block pool from plan"
)]
pub(crate) fn alloc_host_sparse_kv_slot(
    cfg: &ModelConfig,
    ctx: &L0Context,
    list: &mut ImmediateList,
    plan: &HostSparseKvPlan,
    max_ctx: usize,
    spill_root: &Path,
    nvme_threshold_tokens: Option<usize>,
    cold_window_pages: Option<usize>,
    l4_working_set: Option<L4WorkingSetConfig>,
    mflashkv_overlay: Option<Arc<MFlashKvOverlay>>,
) -> Result<QsaHostSparseKv, EngineError> {
    let (Some(hl), Some(sl)) = (plan.host_layout, plan.stage_layout) else {
        return Err(EngineError::Runtime(
            "missing host/stage KV layout for sparse mode".into(),
        ));
    };
    let nvme_th = nvme_threshold_tokens.unwrap_or(DEFAULT_COLD_NVME_THRESHOLD_TOKENS);
    let qsa_b = sparse_budget(cfg, plan.vram_cap_tokens);
    let pin = |n| PinnedHostBuffer::alloc_aligned(ctx, n);
    let up_i32 = |l: &mut ImmediateList, v: &[i32]| upload_buf(ctx, l, bytemuck::cast_slice(v));
    let (cold_pool, d_host_page_table, d_read_page_table) = if max_ctx > nvme_th
        && hl.num_kv_layers > 0
    {
        let (pkb, psb) = (
            hl.num_kv_heads * KV_PAGE_TOKENS * hl.data_bytes_per_ht,
            hl.num_kv_heads * KV_PAGE_TOKENS * hl.scale_halves_per_ht * 2,
        );
        let window_pages = cold_window_pages
            .unwrap_or(DEFAULT_COLD_WINDOW_PAGES)
            .max(sl.max_pages);
        let mut pool = ColdBlockPool::new(
            &ColdPoolConfig {
                spill_root: spill_root.to_path_buf(),
                num_kv_layers: hl.num_kv_layers,
                max_pages: hl.max_pages,
                page_k_b: pkb,
                page_s_b: psb,
                vram_cap_pages: plan.vram_cap_tokens.div_ceil(KV_PAGE_TOKENS),
                write_ring_pages: DEFAULT_COLD_WRITE_RING_PAGES,
                window_pages,
            },
            false,
        )?;
        if let Some(ws_cfg) = l4_working_set {
            let _ = pool.enable_apst_keepalive(ws_cfg.apst_keepalive)?;
        }
        let (d_w, d_r) = (
            up_i32(list, &pool.build_write_page_table())?,
            up_i32(list, &pool.build_read_page_table())?,
        );
        let mib = (pool.window_pages() * hl.num_kv_layers * 2 * (pkb + psb)) as f64 / 1_048_576.0;
        tracing::info!(
            max_ctx,
            nvme_threshold = nvme_th,
            window_pages = pool.window_pages(),
            write_ring_pages = pool.write_ring_pages(),
            host_usm_mib = format_args!("{mib:.1}"),
            "QSA NVMe cold sparse KV block streaming enabled"
        );
        (Some(pool), d_w, Some(d_r))
    } else {
        let pt: Vec<i32> = (0..hl.max_pages as i32).collect();
        (None, up_i32(list, &pt)?, None)
    };
    let lookahead = (l4_working_set.is_some() || mflashkv_overlay.is_some())
        .then(|| {
            QsaLookaheadScheduler::from_model_config(
                cfg,
                l4_working_set.unwrap_or_default(),
                mflashkv_overlay,
            )
        })
        .transpose()?;
    let slot_caches = (0..hl.num_kv_layers)
        .map(|_| {
            let mut sc = HostSparseKvSlotCache::default();
            sc.ensure_initialized(max_ctx, plan.slot_cache_begin, plan.slot_cache_cap);
            sc
        })
        .collect();
    Ok(QsaHostSparseKv {
        host_layout: hl,
        host_cap_tokens: 0,
        host_k_pages: Vec::new(),
        host_v_pages: Vec::new(),
        host_k_scales: Vec::new(),
        host_v_scales: Vec::new(),
        d_host_page_table,
        d_read_page_table,
        cold_pool,
        mounted_cold: None,
        stage_k_pages: pin(sl.data_bytes_per_layer)?,
        stage_v_pages: pin(sl.data_bytes_per_layer)?,
        stage_k_scales: pin(sl.scale_elems_per_layer * 2)?,
        stage_v_scales: pin(sl.scale_elems_per_layer * 2)?,
        h_qsa_indices: pin(MAX_VERIFY_M * qsa_b * 4)?,
        h_qsa_count: pin(MAX_VERIFY_M * 4)?,
        h_qsa_upload_buf: None,
        qsa_sel_scratch: Vec::with_capacity(qsa_b),
        slot_caches,
        slot_cache_begin: plan.slot_cache_begin,
        lookahead,
        working_set_freeze_depth: 0,
        decode_step: 0,
        migrated: false,
    })
}

/// Copies `[0..n_tok)` VRAM KV pages into `hsk` (spilling to NVMe when active) and marks migrated.
fn migrate_vram_kv_to_host(
    hsk: &mut QsaHostSparseKv,
    kv_layers: &[QsaLayerKvBuffers],
    (pt, no_pool): (&[i32], bool),
    (pk_b, ps_b): (usize, usize),
    runtime: &mut L0Runtime,
    (n_tok, needed_tokens): (usize, usize),
) -> Result<(), EngineError> {
    let mut is_id = false;
    if n_tok > 0 {
        let n_pages = n_tok.div_ceil(KV_PAGE_TOKENS);
        is_id = no_pool
            && pt.len() >= n_pages
            && pt[..n_pages]
                .iter()
                .enumerate()
                .all(|(l, &p)| p == l as i32);
        let win = hsk
            .cold_pool
            .as_ref()
            .map_or(n_pages, ColdBlockPool::window_pages);
        let list = runtime.compute()?;
        for (qi, kv) in kv_layers.iter().enumerate() {
            for p_off in (0..n_pages).step_by(win) {
                let chunk = (n_pages - p_off).min(win);
                if is_id {
                    copy_kv_quad_d2h(
                        list,
                        hsk,
                        kv,
                        qi,
                        [0, p_off * pk_b, chunk * pk_b],
                        [0, p_off * ps_b, chunk * ps_b],
                    )?;
                } else {
                    for (c, &phys) in pt[p_off..p_off + chunk].iter().enumerate() {
                        let p = usize::try_from(phys).map_err(|_| {
                            EngineError::InvalidKvPlan("negative physical KV page id")
                        })?;
                        copy_kv_quad_d2h(
                            list,
                            hsk,
                            kv,
                            qi,
                            [c * pk_b, p * pk_b, pk_b],
                            [c * ps_b, p * ps_b, ps_b],
                        )?;
                    }
                }
                if let Some(ref mut pool) = hsk.cold_pool {
                    list.synchronize()?;
                    let (kb, sb) = (chunk * pk_b, chunk * ps_b);
                    let pl = [
                        &hsk.host_k_pages[qi].as_bytes()[..kb],
                        &hsk.host_v_pages[qi].as_bytes()[..kb],
                        &hsk.host_k_scales[qi].as_bytes()[..sb],
                        &hsk.host_v_scales[qi].as_bytes()[..sb],
                    ];
                    pool.spill_layer_contiguous_pages(qi, p_off, chunk, pl)?;
                }
            }
        }
        if !hsk.is_nvme_streaming() {
            list.synchronize()?;
        }
    }
    if hsk.is_nvme_streaming() && needed_tokens > n_tok {
        hsk.prepare_cold_write_range(n_tok, needed_tokens - n_tok)?;
    }
    for sc in &mut hsk.slot_caches {
        if is_id {
            sc.seed_identity_prefix(n_tok);
        } else {
            sc.reset();
        }
    }
    hsk.migrated = true;
    Ok(())
}

fn copy_qsa_page_cow(
    list: &mut ImmediateList,
    kv_layers: &mut [QsaLayerKvBuffers],
    scratch: &mut DeviceBuffer,
    (pk, ps): (usize, usize),
    src_phys: i32,
    dst_phys: i32,
) -> Result<(), EngineError> {
    let (sp, dp) = (
        usize::try_from(src_phys).map_err(|_| EngineError::InvalidKvPlan("negative src_phys"))?,
        usize::try_from(dst_phys).map_err(|_| EngineError::InvalidKvPlan("negative dst_phys"))?,
    );
    for layer in kv_layers {
        for (buf, n) in [
            (&mut layer.k_pages, pk),
            (&mut layer.v_pages, pk),
            (&mut layer.k_scales, ps),
            (&mut layer.v_scales, ps),
        ] {
            list.copy_d2d_at(scratch, 0, buf, sp * n, n, None, &[])?;
            list.copy_d2d_at(buf, dp * n, scratch, 0, n, None, &[])?;
        }
    }
    Ok(())
}

/// Ensures VRAM KV pages cover `[write_start..end_pos)` for `slot`, performing single-page D2D COW
/// when mutating a shared tail page and syncing multi-slot page tables when pooled.
#[expect(
    clippy::too_many_arguments,
    reason = "coordinates pooled COW page copy and page-table sync for TieredKvDevice"
)]
fn ensure_vram_kv_tokens_slot(
    kv_layers: &mut [QsaLayerKvBuffers],
    cow_scratch: &mut Option<DeviceBuffer>,
    strides: (usize, usize),
    kv_pool: Option<&mut FlashNextKvPool>,
    kv_alloc: &mut KvSlotAllocator,
    d_pt: &mut DeviceBuffer,
    runtime: &mut L0Runtime,
    slot: usize,
    (write_start, end_pos): (usize, usize),
) -> Result<(), EngineError> {
    if let Some(pool) = kv_pool {
        let copies = pool.pool.prepare_write_tokens(slot, write_start, end_pos)?;
        if !copies.is_empty() {
            let need = strides.0.max(strides.1).max(64);
            if cow_scratch.as_ref().is_none_or(|b| b.len() < need) {
                let ctx = runtime.context().clone();
                *cow_scratch = Some(DeviceBuffer::alloc_aligned(&ctx, need)?);
            }
            let scratch = cow_scratch.as_mut().expect("cow_scratch initialized");
            let list = runtime.compute()?;
            for copy in copies {
                copy_qsa_page_cow(
                    list,
                    kv_layers,
                    scratch,
                    strides,
                    copy.src_phys,
                    copy.dst_phys,
                )?;
            }
        }
        if slot == 0 {
            let _ = kv_alloc.ensure_tokens(end_pos);
        }
        return pool.sync_page_table_slot(slot, d_pt, runtime.compute()?);
    }
    kv_alloc.ensure_tokens(end_pos)?;
    Ok(())
}

/// Ensures VRAM or host-sparse KV backing covers `[pos_start..pos_start + m)` for `slot`,
/// migrating from VRAM to host (and spilling to NVMe) when crossing `vram_cap_tokens`.
#[expect(
    clippy::too_many_arguments,
    reason = "coordinates VRAM allocation, host backing growth, and VRAM->Host KV migration for one slot"
)]
pub(crate) fn ensure_slot_kv_backing(
    cfg: &ModelConfig,
    kv_quant: KvQuantMode,
    (max_ctx, vram_cap_tokens): (usize, usize),
    kv_layers: &mut [QsaLayerKvBuffers],
    cow_scratch: &mut Option<DeviceBuffer>,
    mut kv_pool: Option<&mut FlashNextKvPool>,
    kv_alloc: &mut KvSlotAllocator,
    d_pt: &mut DeviceBuffer,
    mut host_sparse_kv: Option<&mut QsaHostSparseKv>,
    runtime: &mut L0Runtime,
    slot: usize,
    (pos_start, m): (usize, usize),
) -> Result<(), EngineError> {
    let alloc_toks = kv_pool.as_deref().map_or_else(
        || kv_alloc.allocated_tokens(),
        |p| p.pool.allocated_tokens(slot),
    );
    let act = plan_kv_backing_action(
        max_ctx,
        vram_cap_tokens,
        host_sparse_kv.is_some(),
        host_sparse_kv.as_deref().is_some_and(|h| h.migrated),
        alloc_toks,
        pos_start,
        m,
    )?;
    let strides = kv_page_byte_strides(
        kv_quant,
        cfg.num_key_value_heads as usize,
        cfg.head_dim as usize,
    );
    let needed = pos_start + m;
    match act {
        KvBackingAction::EnsureVram { end_pos } => ensure_vram_kv_tokens_slot(
            kv_layers,
            cow_scratch,
            strides,
            kv_pool,
            kv_alloc,
            d_pt,
            runtime,
            slot,
            (pos_start.min(end_pos), end_pos),
        ),
        KvBackingAction::MigrateVramToHost { copy_tokens } => {
            let n_tok = copy_tokens.min(vram_cap_tokens);
            runtime.synchronize_active()?;
            let ctx = runtime.context().clone();
            let hsk = host_sparse_kv
                .as_deref_mut()
                .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
            hsk.ensure_host_backing_capacity(&ctx, needed.max(n_tok))?;
            if n_tok > 0 {
                ensure_vram_kv_tokens_slot(
                    kv_layers,
                    cow_scratch,
                    strides,
                    kv_pool.as_deref_mut(),
                    kv_alloc,
                    d_pt,
                    runtime,
                    slot,
                    (pos_start.min(n_tok), n_tok),
                )?;
            }
            let pt = kv_pool
                .as_deref()
                .map_or_else(|| kv_alloc.page_table(), |p| p.pool.page_table(slot));
            migrate_vram_kv_to_host(
                hsk,
                kv_layers,
                (pt, kv_pool.is_none()),
                strides,
                runtime,
                (n_tok, needed),
            )
        }
        KvBackingAction::UseHost => {
            let Some(hsk) = host_sparse_kv else {
                return Ok(());
            };
            let need_alloc = hsk.host_k_pages.is_empty()
                || (!hsk.is_nvme_streaming() && needed > hsk.host_cap_tokens);
            let need_sync = hsk
                .cold_pool
                .as_ref()
                .is_some_and(|p| p.needs_sync_before_write(pos_start, m));
            if need_alloc || need_sync {
                runtime.synchronize_active()?;
                if need_alloc {
                    let ctx = runtime.context().clone();
                    hsk.ensure_host_backing_capacity(&ctx, needed)?;
                }
            }
            if hsk.is_nvme_streaming() {
                hsk.prepare_cold_write_range(pos_start, m)?;
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::KvBackingAction::{EnsureVram, MigrateVramToHost, UseHost};
    use super::*;

    #[test]
    fn kv_backing_action_covers_vram_straddle_migration_and_max_ctx_bounds() {
        let (vc, mc) = (16_384, 262_144);
        let p = plan_kv_backing_action;
        let tgt = QsaHostSparseKv::target_host_backing_tokens;
        let ev = |end_pos| EnsureVram { end_pos };
        let mv = |copy_tokens| MigrateVramToHost { copy_tokens };
        let oom = "KV page capacity exhausted";
        assert_eq!(p(4096, 4096, false, false, 0, 4090, 6).unwrap(), ev(4096));
        assert!(p(4096, 4096, false, false, 4090, 4090, 7)
            .unwrap_err()
            .to_string()
            .contains(oom));
        assert_eq!(
            p(mc, vc, true, false, 16_380, 16_380, 4).unwrap(),
            ev(16_384)
        );
        assert_eq!(
            p(mc, vc, true, false, 16_380, 16_380, 8).unwrap(),
            mv(16_380)
        );
        assert_eq!(
            p(mc, vc, true, false, 16_384, 16_384, 1).unwrap(),
            mv(16_384)
        );
        assert_eq!(p(mc, vc, true, false, 0, 16_384, 512).unwrap(), mv(16_384));
        assert_eq!(p(mc, vc, true, true, 16_384, 16_382, 6).unwrap(), UseHost);
        assert_eq!(p(mc, vc, true, true, 16_384, 20_000, 1).unwrap(), UseHost);
        assert!(p(mc, vc, true, true, 16_384, 262_140, 5)
            .unwrap_err()
            .to_string()
            .contains(oom));
        assert!(p(mc, vc, true, false, 16_384, usize::MAX, 1).is_err());
        assert_eq!(tgt(20_480, mc), 65_536);
        assert_eq!(tgt(65_536, mc), 65_536);
        assert_eq!(tgt(65_537, mc), 131_072);
        assert_eq!(tgt(200_000, mc), mc);
        assert_eq!(tgt(20_000, 32_768), 32_768);
    }
}

//! Host-pinned sparse KV planning, backing action decisions, USM mirrors, and D2H transfer helpers.

use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::ModelConfig;
use xedeek_l0::{DeviceBuffer, ImmediateList, L0Context, L0Runtime, PagedKvBufs, PinnedHostBuffer};

use crate::kv::paged::{kv_page_byte_strides, KvPageLayout, MultiSlotPagePool, QsaLayerKvBuffers};
use crate::kv::KV_PAGE_TOKENS;
use crate::EngineError;

use super::qsa_cold_pool::QsaColdBlockPool;
use super::sparse_slot_cache::HostSparseKvSlotCache;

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

/// Computes the effective sparse QSA token budget clamped to `cap_tokens`.
#[inline]
#[must_use]
pub(crate) fn sparse_budget(cfg: &ModelConfig, cap_tokens: usize) -> usize {
    let b = if cfg.qsa_budget > 0 {
        cfg.qsa_budget as usize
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
        cfg.validate()?;
        let (max_ctx, qsa_budget) = (max_ctx.max(1), sparse_budget(cfg, usize::MAX));
        let plan_q8 =
            |tokens| KvPageLayout::plan_with_layers(cfg, num_kv_layers, tokens, KvQuantMode::Q8_0);
        if !host_sparse_kv {
            return Ok(Self {
                host_sparse_kv: false,
                vram_cap_tokens: max_ctx,
                vram_layout: plan_q8(max_ctx)?,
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
            vram_layout: plan_q8(vram_cap_tokens)?,
            host_layout: Some(plan_q8(max_ctx)?),
            stage_layout: Some(plan_q8(vram_cap_tokens.min(qsa_budget))?),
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
    pub(crate) cold_pool: Option<QsaColdBlockPool>,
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
            let target_tokens =
                Self::target_host_backing_tokens(needed_tokens, self.host_layout.max_tokens);
            let pages = target_tokens
                .div_ceil(KV_PAGE_TOKENS)
                .min(self.host_layout.max_pages)
                .max(1);
            (pages, pages * KV_PAGE_TOKENS)
        };
        let page_stride = target_pages * self.host_layout.num_kv_heads * KV_PAGE_TOKENS;
        let data_bytes = page_stride * self.host_layout.data_bytes_per_ht;
        let scale_bytes = page_stride * self.host_layout.scale_halves_per_ht * 2;
        for (vec, new_bytes) in [
            (&mut self.host_k_pages, data_bytes),
            (&mut self.host_v_pages, data_bytes),
            (&mut self.host_k_scales, scale_bytes),
            (&mut self.host_v_scales, scale_bytes),
        ] {
            if vec.is_empty() {
                *vec = (0..n_kv)
                    .map(|_| Ok(PinnedHostBuffer::alloc_aligned(ctx, new_bytes)?))
                    .collect::<Result<Vec<_>, EngineError>>()?;
            } else {
                for slot in vec.iter_mut() {
                    let mut next = PinnedHostBuffer::alloc_aligned(ctx, new_bytes)?;
                    let copy_len = slot.len().min(new_bytes);
                    next.as_bytes_mut()[..copy_len].copy_from_slice(&slot.as_bytes()[..copy_len]);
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
            &self.host_k_pages[qi],
            &self.host_v_pages[qi],
            &self.host_k_scales[qi],
            &self.host_v_scales[qi],
        ]
        .map(PinnedHostBuffer::as_bytes);
        if let Some(ref mut pool) = self.cold_pool {
            return pool.read_logical_planes(qi, start_page, num_pages, host, dst);
        }
        let (pk, ps) = kv_page_byte_strides(
            self.host_layout.kv_quant,
            self.host_layout.num_kv_heads,
            self.host_layout.head_dim,
        );
        for (i, st) in [pk, pk, ps, ps].into_iter().enumerate() {
            let (off, len) = (start_page * st, num_pages * st);
            dst[i][..len].copy_from_slice(&host[i][off..off + len]);
        }
        Ok(())
    }

    pub(crate) fn invalidate_from(&mut self, valid_end: usize) {
        for sc in &mut self.slot_caches {
            sc.invalidate_from(valid_end as i32);
        }
        if let Some(ref mut pool) = self.cold_pool {
            pool.invalidate_from_pos(valid_end);
        }
    }

    pub(crate) fn reset(&mut self, max_ctx: usize, migrated: bool) {
        self.migrated = migrated;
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

/// Copies `[0..n_tok)` VRAM KV pages into `hsk` (spilling to NVMe when active) and marks migrated.
pub(crate) fn migrate_vram_kv_to_host(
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
        let is_nvme = hsk.is_nvme_streaming();
        let win = hsk
            .cold_pool
            .as_ref()
            .map_or(n_pages, QsaColdBlockPool::window_pages);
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
        if !is_nvme {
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

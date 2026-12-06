//! Shared device paged KV cache (`head_dim=128` `Q8_0`/`Q4_0` and `head_dim=256` `Q8_0`)
//! with multi-slot physical page pooling and optional host RAM [`RadixPrefixIndex`] L2 prefix pool.

use crate::kv::{RadixPrefixIndex, KV_PAGE_TOKENS};
use xedeek_core::quant::kv_q4::{KvQ4G32Spec, KvQuantMode};
use xedeek_core::ModelConfig;
use xedeek_l0::{
    ComputeSink, DeviceArena, DeviceBuffer, GroupCount, GroupSize, HotKernel, ImmediateList,
    KernelCatalog, KernelUnit, L0Context, L0Error, L0Result, LaunchArgs, PinnedHostBuffer,
};

use crate::causal_target::DevSlice;
use crate::kv::KvError;

/// Geometry and quantization configuration for [`PagedKvDevice`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedKvConfig {
    /// Number of attention layers backed by paged KV (`num_hidden_layers` for dense/MoE,
    /// `num_full_attn_layers()` for Qwen3.8).
    pub num_kv_layers: usize,
    /// Number of KV heads per layer.
    pub num_kv_heads: usize,
    /// Per-head dimension (`128` or `256`).
    pub head_dim: usize,
    /// Maximum logical context length in tokens per sequence slot.
    pub max_ctx: usize,
    /// KV quantization format (`Q8_0` or `Q4_0`; `Q4_0` requires `head_dim == 128`).
    pub kv_quant: KvQuantMode,
    /// Host RAM L2 radix prefix cache budget in MiB (`0` disables L2).
    pub l2_cache_mb: usize,
}

impl PagedKvConfig {
    /// Validates KV geometry and returns `(per_slot_max_pages, page_data_bytes, page_scale_bytes)`.
    pub fn validate(&self) -> Result<(usize, usize, usize), KvError> {
        if self.num_kv_layers == 0 || self.num_kv_heads == 0 || self.max_ctx == 0 {
            return Err(KvError::InvalidPlan(
                "num_kv_layers, num_kv_heads, and max_ctx must be > 0",
            ));
        }
        if self.head_dim != 128 && self.head_dim != 256 {
            return Err(KvError::InvalidPlan("head_dim must be 128 or 256"));
        }
        if self.kv_quant == KvQuantMode::Q4_0 && self.head_dim != KvQ4G32Spec::HEAD_DIM {
            return Err(KvError::InvalidPlan("KV Q4_0 requires head_dim == 128"));
        }
        let max_pages = self.max_ctx.div_ceil(KV_PAGE_TOKENS);
        let data_ht = KvQ4G32Spec::data_bytes_per_head_token(self.kv_quant, self.head_dim);
        let scale_ht = KvQ4G32Spec::scale_halves_per_head_token(self.kv_quant, self.head_dim);
        Ok((
            max_pages,
            self.num_kv_heads * KV_PAGE_TOKENS * data_ht,
            self.num_kv_heads * KV_PAGE_TOKENS * scale_ht * 2,
        ))
    }

    /// Derives [`PagedKvConfig`] from a validated [`ModelConfig`].
    pub fn from_qwen3_config(
        cfg: &ModelConfig,
        max_ctx: usize,
        kv_quant: KvQuantMode,
        l2_cache_mb: usize,
    ) -> Result<Self, KvError> {
        cfg.validate()?;
        let out = Self {
            num_kv_layers: (cfg.num_full_attn_layers() as usize).max(1),
            num_kv_heads: cfg.num_key_value_heads as usize,
            head_dim: cfg.head_dim as usize,
            max_ctx,
            kv_quant,
            l2_cache_mb,
        };
        out.validate()?;
        Ok(out)
    }
}

#[derive(Debug, Clone, Default)]
struct SlotKvMeta {
    page_table: Vec<i32>,
    allocated_tokens: usize,
    synced_pages: usize,
}

/// Hardware-independent multi-slot physical KV page allocator backing [`PagedKvDevice`].
///
/// Manages a shared free-list of physical 64-token pages across `max_slots` independent
/// sequence page tables so resetting or truncating one slot reclaims its pages without
/// disturbing any other active slot.
#[derive(Debug, Clone)]
pub struct MultiSlotPagePool {
    per_slot_max_pages: usize,
    free_pages: Vec<i32>,
    slots: Vec<SlotKvMeta>,
}

impl MultiSlotPagePool {
    /// Creates a shared pool of `max_pages` physical pages serving `max_slots` sequences
    /// (each bounded to `per_slot_max_pages` logical pages).
    pub fn new(
        max_pages: usize,
        per_slot_max_pages: usize,
        max_slots: usize,
    ) -> Result<Self, KvError> {
        if max_pages == 0 || per_slot_max_pages == 0 || max_slots == 0 {
            return Err(KvError::InvalidPlan(
                "max_pages, per_slot_max_pages, and max_slots must be > 0",
            ));
        }
        let max_pages_i32 = i32::try_from(max_pages)
            .map_err(|_| KvError::InvalidPlan("max_pages exceeds i32::MAX"))?;
        let free_pages: Vec<i32> = (0..max_pages_i32).rev().collect();
        Ok(Self {
            per_slot_max_pages,
            free_pages,
            slots: vec![SlotKvMeta::default(); max_slots],
        })
    }

    /// Number of concurrent sequence slots managed by this pool.
    #[inline]
    #[must_use]
    pub fn max_slots(&self) -> usize {
        self.slots.len()
    }
    /// Number of currently unallocated physical pages.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub fn free_pages(&self) -> usize {
        self.free_pages.len()
    }

    /// Returns `true` if `slot` can allocate enough physical pages to hold `new_total_tokens`.
    #[must_use]
    pub fn can_fit_tokens(&self, slot: usize, new_total_tokens: usize) -> bool {
        let Some(meta) = self.slots.get(slot) else {
            return false;
        };
        let need_pages = new_total_tokens.div_ceil(KV_PAGE_TOKENS);
        if need_pages > self.per_slot_max_pages {
            return false;
        }
        need_pages.saturating_sub(meta.page_table.len()) <= self.free_pages.len()
    }

    /// Allocates physical pages for `slot` up to `new_total_tokens`, returning its logical page count.
    pub fn ensure_tokens(
        &mut self,
        slot: usize,
        new_total_tokens: usize,
    ) -> Result<usize, KvError> {
        let meta = self
            .slots
            .get_mut(slot)
            .ok_or(KvError::InvalidPlan("KV slot index out of bounds"))?;
        let need_pages = new_total_tokens.div_ceil(KV_PAGE_TOKENS);
        if need_pages > self.per_slot_max_pages {
            return Err(KvError::InvalidPlan(
                "KV token count exceeds per-slot max_ctx",
            ));
        }
        let cur_pages = meta.page_table.len();
        if need_pages > cur_pages {
            let delta = need_pages - cur_pages;
            if delta > self.free_pages.len() {
                return Err(KvError::InvalidPlan(
                    "shared KV physical page pool exhausted",
                ));
            }
            for _ in 0..delta {
                let phys = self.free_pages.pop().expect("checked free_pages >= delta");
                meta.page_table.push(phys);
            }
        }
        if new_total_tokens > meta.allocated_tokens {
            meta.allocated_tokens = new_total_tokens;
        }
        Ok(meta.page_table.len())
    }

    /// Rolls back `slot` to `valid_tokens`, returning any freed tail physical pages to the shared pool.
    pub fn truncate_to_tokens(&mut self, slot: usize, valid_tokens: usize) {
        let Some(meta) = self.slots.get_mut(slot) else {
            return;
        };
        let keep_pages = valid_tokens.div_ceil(KV_PAGE_TOKENS);
        while meta.page_table.len() > keep_pages {
            if let Some(phys) = meta.page_table.pop() {
                self.free_pages.push(phys);
            }
        }
        meta.allocated_tokens = meta.allocated_tokens.min(valid_tokens);
        meta.synced_pages = meta.synced_pages.min(meta.page_table.len());
    }

    /// Resets `slot` to 0 tokens, returning all its physical pages to the shared pool without
    /// affecting any other slot.
    pub fn reset_slot(&mut self, slot: usize) {
        let Some(meta) = self.slots.get_mut(slot) else {
            return;
        };
        self.free_pages.append(&mut meta.page_table);
        meta.allocated_tokens = 0;
        meta.synced_pages = 0;
    }

    /// Returns allocated logical token count for `slot`.
    #[inline]
    #[must_use]
    pub fn allocated_tokens(&self, slot: usize) -> usize {
        self.slots.get(slot).map_or(0, |m| m.allocated_tokens)
    }

    /// Returns logical-to-physical page mapping slice for `slot`.
    #[inline]
    #[must_use]
    pub fn page_table(&self, slot: usize) -> &[i32] {
        self.slots
            .get(slot)
            .map_or(&[], |m| m.page_table.as_slice())
    }

    /// Returns `(start_logical_page, newly_appended_phys_pages)` if `slot` has unsynced entries.
    fn unsynced_entries(&mut self, slot: usize) -> Option<(usize, &[i32])> {
        let meta = self.slots.get_mut(slot)?;
        let len = meta.page_table.len();
        if len == meta.synced_pages {
            return None;
        }
        if len < meta.synced_pages {
            meta.synced_pages = len;
            return None;
        }
        Some((meta.synced_pages, &meta.page_table[meta.synced_pages..]))
    }

    fn mark_synced(&mut self, slot: usize, total_synced: usize) {
        if let Some(meta) = self.slots.get_mut(slot) {
            meta.synced_pages = total_synced;
        }
    }
}

/// Device slices for one full-attention layer in [`PagedKvDevice`], backed by its contiguous
/// [`DeviceArena`].
pub struct PagedKvLayer {
    k_pages: DevSlice,
    v_pages: DevSlice,
    k_scales: DevSlice,
    v_scales: DevSlice,
}

impl PagedKvLayer {
    /// Device address of `k_pages`.
    #[inline]
    #[must_use]
    pub const fn k_pages_addr(&self) -> u64 {
        self.k_pages.addr
    }
    /// Device address of `v_pages`.
    #[inline]
    #[must_use]
    pub const fn v_pages_addr(&self) -> u64 {
        self.v_pages.addr
    }
    /// Device address of `k_scales`.
    #[inline]
    #[must_use]
    pub const fn k_scales_addr(&self) -> u64 {
        self.k_scales.addr
    }
    /// Device address of `v_scales`.
    #[inline]
    #[must_use]
    pub const fn v_scales_addr(&self) -> u64 {
        self.v_scales.addr
    }
}

struct L2KvPool {
    radix: RadixPrefixIndex,
    pages: Vec<Vec<u8>>,
    stage: PinnedHostBuffer,
    bytes_per_page: usize,
    hits: u64,
}

impl L2KvPool {
    fn new(
        ctx: &L0Context,
        l2_cache_mb: usize,
        num_layers: usize,
        pd: usize,
        ps: usize,
    ) -> Result<Option<Self>, KvError> {
        if l2_cache_mb == 0 {
            return Ok(None);
        }
        let bytes_per_page = num_layers * 2 * (pd + ps);
        let max_pages = l2_cache_mb.saturating_mul(1024 * 1024) / bytes_per_page.max(1);
        if max_pages == 0 {
            return Ok(None);
        }
        Ok(Some(Self {
            radix: RadixPrefixIndex::new(max_pages)?,
            pages: vec![Vec::new(); max_pages],
            stage: PinnedHostBuffer::alloc_aligned(ctx, pd.max(ps))?,
            bytes_per_page,
            hits: 0,
        }))
    }
}

/// Device paged KV cache + per-slot dynamic page tables + optional shared L2 radix pool.
pub struct PagedKvDevice {
    cfg: PagedKvConfig,
    page_data_bytes: usize,
    page_scale_bytes: usize,
    kv_arena: DeviceArena,
    layers: Vec<PagedKvLayer>,
    d_page_tables: Vec<DeviceBuffer>,
    h_page_tables: Vec<PinnedHostBuffer>,
    pool: MultiSlotPagePool,
    vram_bytes: u64,
    l2: Option<L2KvPool>,
}

impl PagedKvDevice {
    /// Allocates VRAM KV buffers, single-slot page table, and optional L2 radix pool for `cfg`.
    pub fn new(ctx: &L0Context, cfg: PagedKvConfig) -> Result<Self, KvError> {
        Self::new_with_slots(ctx, cfg, 1)
    }

    /// Allocates a shared physical KV pool sized for `max_slots` concurrent sequences (each up to
    /// `cfg.max_ctx` tokens) inside a contiguous [`DeviceArena`] with one device page table per slot.
    pub fn new_with_slots(
        ctx: &L0Context,
        cfg: PagedKvConfig,
        max_slots: usize,
    ) -> Result<Self, KvError> {
        let slots = max_slots.max(1);
        let (per_slot_pages, _, _) = cfg.validate()?;
        let total_pages = per_slot_pages
            .checked_mul(slots)
            .ok_or(KvError::InvalidPlan("total KV pages overflow"))?;
        Self::new_with_shared_pool(ctx, cfg, slots, total_pages)
    }

    /// Allocates a shared physical KV pool of `total_pages` pages shared dynamically across
    /// `max_slots` concurrent sequence page tables (each bounded to `cfg.max_ctx` logical tokens).
    pub fn new_with_shared_pool(
        ctx: &L0Context,
        cfg: PagedKvConfig,
        max_slots: usize,
        total_pages: usize,
    ) -> Result<Self, KvError> {
        let slots = max_slots.max(1);
        let (per_slot_pages, page_data_bytes, page_scale_bytes) = cfg.validate()?;
        let max_pool_pages = per_slot_pages
            .checked_mul(slots)
            .ok_or(KvError::InvalidPlan("total KV pages overflow"))?;
        if total_pages == 0 || total_pages > max_pool_pages {
            return Err(KvError::InvalidPlan(
                "shared KV total_pages must be in 1..=per_slot_pages*max_slots",
            ));
        }
        let (data_bytes_layer, scale_bytes_layer) = (
            total_pages * page_data_bytes,
            total_pages * page_scale_bytes,
        );
        let mut kv_arena = DeviceArena::for_device(ctx);
        let mut layer_allocs = Vec::with_capacity(cfg.num_kv_layers);
        for _ in 0..cfg.num_kv_layers {
            layer_allocs.push((
                kv_arena.reserve(data_bytes_layer)?,
                kv_arena.reserve(data_bytes_layer)?,
                kv_arena.reserve(scale_bytes_layer)?,
                kv_arena.reserve(scale_bytes_layer)?,
            ));
        }
        kv_arena.materialize(ctx)?;
        let mut layers = Vec::with_capacity(cfg.num_kv_layers);
        for (kp, vp, ks, vs) in layer_allocs {
            layers.push(PagedKvLayer {
                k_pages: DevSlice::from_alloc(&kv_arena, kp)?,
                v_pages: DevSlice::from_alloc(&kv_arena, vp)?,
                k_scales: DevSlice::from_alloc(&kv_arena, ks)?,
                v_scales: DevSlice::from_alloc(&kv_arena, vs)?,
            });
        }
        let pt_bytes = per_slot_pages * 4;
        let mut d_page_tables = Vec::with_capacity(slots);
        let mut h_page_tables = Vec::with_capacity(slots);
        for _ in 0..slots {
            d_page_tables.push(DeviceBuffer::alloc_aligned(ctx, pt_bytes)?);
            h_page_tables.push(PinnedHostBuffer::alloc_aligned(ctx, pt_bytes)?);
        }
        let vram_bytes = (kv_arena.total_allocated_bytes() + pt_bytes * slots) as u64;
        let l2 = L2KvPool::new(
            ctx,
            cfg.l2_cache_mb,
            cfg.num_kv_layers,
            page_data_bytes,
            page_scale_bytes,
        )?;
        let pool = MultiSlotPagePool::new(total_pages, per_slot_pages, slots)?;
        Ok(Self {
            cfg,
            page_data_bytes,
            page_scale_bytes,
            kv_arena,
            layers,
            d_page_tables,
            h_page_tables,
            pool,
            vram_bytes,
            l2,
        })
    }

    /// Allocates multi-slot [`PagedKvDevice`] directly from a validated [`ModelConfig`].
    pub fn from_qwen3_config_with_slots(
        cfg: &ModelConfig,
        ctx: &L0Context,
        max_ctx: usize,
        kv_quant: KvQuantMode,
        l2_cache_mb: usize,
        max_slots: usize,
    ) -> Result<Self, KvError> {
        Self::new_with_slots(
            ctx,
            PagedKvConfig::from_qwen3_config(cfg, max_ctx, kv_quant, l2_cache_mb)?,
            max_slots,
        )
    }

    /// Returns `true` when using `Q4_0` KV quantization.
    #[inline]
    #[must_use]
    pub const fn is_q4(&self) -> bool {
        matches!(self.cfg.kv_quant, KvQuantMode::Q4_0)
    }
    /// Returns number of concurrent sequence slots.
    #[inline]
    #[must_use]
    pub fn max_slots(&self) -> usize {
        self.pool.max_slots()
    }
    /// Returns `true` if `slot` can fit `new_total_tokens` in the shared physical pool.
    #[inline]
    #[must_use]
    pub fn can_fit_tokens_slot(&self, slot: usize, new_total_tokens: usize) -> bool {
        self.pool.can_fit_tokens(slot, new_total_tokens)
    }
    /// Returns total device VRAM footprint in bytes.
    #[inline]
    #[must_use]
    pub const fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }
    /// Returns device address of `d_page_table` for slot 0.
    #[inline]
    #[must_use]
    pub fn page_table_addr(&self) -> u64 {
        self.page_table_addr_slot(0)
    }
    /// Returns device address of `d_page_table` for `slot`.
    #[inline]
    #[must_use]
    pub fn page_table_addr_slot(&self, slot: usize) -> u64 {
        self.d_page_tables[slot].device_addr()
    }
    /// Returns `true` if the host L2 radix pool is enabled.
    #[inline]
    #[must_use]
    pub const fn l2_enabled(&self) -> bool {
        self.l2.is_some()
    }

    /// Returns `(capacity_pages, cached_blocks, l2_hits)`.
    #[must_use]
    pub fn l2_stats(&self) -> (usize, usize, u64) {
        self.l2.as_ref().map_or((0, 0, 0), |p| {
            (p.radix.capacity(), p.radix.cached_blocks(), p.hits)
        })
    }

    /// Borrows VRAM buffers for KV layer `kv_layer_idx`.
    pub fn layer(&self, kv_layer_idx: usize) -> Result<&PagedKvLayer, KvError> {
        self.layers
            .get(kv_layer_idx)
            .ok_or(KvError::InvalidPlan("kv_layer_idx out of bounds"))
    }

    /// Ensures physical pages exist for `new_total_tokens` on slot 0 and syncs H2D.
    pub fn ensure_tokens(
        &mut self,
        list: &mut ImmediateList,
        new_total_tokens: usize,
    ) -> Result<usize, KvError> {
        self.ensure_tokens_slot(0, list, new_total_tokens)
    }

    /// Ensures physical pages exist for `new_total_tokens` on `slot` and syncs any new page-table entries H2D.
    pub fn ensure_tokens_slot(
        &mut self,
        slot: usize,
        list: &mut ImmediateList,
        new_total_tokens: usize,
    ) -> Result<usize, KvError> {
        let pages = self.pool.ensure_tokens(slot, new_total_tokens)?;
        self.sync_page_table_slot(slot, list)?;
        Ok(pages)
    }

    /// Uploads newly appended `page_table` entries for `slot` into `d_page_tables[slot]` if needed.
    pub fn sync_page_table_slot(
        &mut self,
        slot: usize,
        list: &mut ImmediateList,
    ) -> Result<(), KvError> {
        let Some((start_page, new_entries)) = self.pool.unsynced_entries(slot) else {
            return Ok(());
        };
        let byte_off = start_page * 4;
        let byte_len = new_entries.len() * 4;
        let total_pages = start_page + new_entries.len();
        self.h_page_tables[slot].as_bytes_mut()[byte_off..byte_off + byte_len]
            .copy_from_slice(bytemuck::cast_slice(new_entries));
        list.copy_h2d_at(
            &mut self.d_page_tables[slot],
            byte_off,
            &self.h_page_tables[slot],
            byte_off,
            byte_len,
            None,
            &[],
        )?;
        self.pool.mark_synced(slot, total_pages);
        Ok(())
    }

    /// Rolls back logical sequence length on slot 0 to `valid_tokens` (used on speculative mismatch).
    pub fn truncate_to_tokens(&mut self, valid_tokens: usize) {
        self.truncate_to_tokens_slot(0, valid_tokens);
    }

    /// Rolls back logical sequence length on `slot` to `valid_tokens`, reclaiming freed tail pages.
    pub fn truncate_to_tokens_slot(&mut self, slot: usize, valid_tokens: usize) {
        self.pool.truncate_to_tokens(slot, valid_tokens);
    }

    /// Resets active logical KV allocation on slot 0 to 0 tokens (preserves L2 radix pool).
    pub fn reset(&mut self) {
        self.reset_slot(0);
    }

    /// Resets active logical KV allocation on `slot` to 0 tokens without disturbing other slots.
    pub fn reset_slot(&mut self, slot: usize) {
        self.pool.reset_slot(slot);
    }

    /// Clears all cached L2 radix pages.
    pub fn clear_l2(&mut self) {
        if let Some(pool) = self.l2.as_mut() {
            if let Ok(fresh) = RadixPrefixIndex::new(pool.radix.capacity()) {
                pool.radix = fresh;
            }
            for p in &mut pool.pages {
                p.clear();
            }
            pool.hits = 0;
        }
    }

    /// Matches the longest cached 64-token block prefix up to `max_tokens` in L2.
    pub fn match_l2_prefix(&mut self, prompt_ids: &[i32], max_tokens: usize) -> Vec<usize> {
        let Some(pool) = self.l2.as_mut() else {
            return Vec::new();
        };
        let cap = max_tokens.min(prompt_ids.len());
        if cap < KV_PAGE_TOKENS {
            return Vec::new();
        }
        pool.radix.match_prefix(&prompt_ids[..cap]).l2_page_ids
    }

    /// Restores matched `l2_page_ids` from host RAM into freshly allocated VRAM pages on slot 0.
    pub fn restore_l2_pages(
        &mut self,
        list: &mut ImmediateList,
        l2_page_ids: &[usize],
    ) -> Result<usize, KvError> {
        self.restore_l2_pages_slot(0, list, l2_page_ids)
    }

    /// Restores matched `l2_page_ids` from host RAM into freshly allocated VRAM pages on `slot`
    /// without disturbing any other active slot.
    pub fn restore_l2_pages_slot(
        &mut self,
        slot: usize,
        list: &mut ImmediateList,
        l2_page_ids: &[usize],
    ) -> Result<usize, KvError> {
        if l2_page_ids.is_empty() {
            return Ok(0);
        }
        let tokens = l2_page_ids.len() * KV_PAGE_TOKENS;
        self.reset_slot(slot);
        self.ensure_tokens_slot(slot, list, tokens)?;
        let Some(pool) = self.l2.as_mut() else {
            return Ok(0);
        };
        let (pd, ps) = (self.page_data_bytes, self.page_scale_bytes);
        for (logical_p, &l2_pid) in l2_page_ids.iter().enumerate() {
            let phys_p = self.pool.page_table(slot)[logical_p] as usize;
            let host_blob = &pool.pages[l2_pid];
            if host_blob.len() != pool.bytes_per_page {
                return Err(KvError::InvalidPlan("corrupted L2 page blob size"));
            }
            let (d_off, s_off, mut cur) = (phys_p * pd, phys_p * ps, 0usize);
            for layer in &self.layers {
                for (dst, off, len) in [
                    (layer.k_pages, d_off, pd),
                    (layer.k_scales, s_off, ps),
                    (layer.v_pages, d_off, pd),
                    (layer.v_scales, s_off, ps),
                ] {
                    pool.stage.as_bytes_mut()[..len].copy_from_slice(&host_blob[cur..cur + len]);
                    dst.offset_bytes(off).copy_h2d(
                        &mut self.kv_arena,
                        list,
                        &pool.stage,
                        0,
                        len,
                        None,
                        &[],
                    )?;
                    list.synchronize()?;
                    cur += len;
                }
            }
        }
        pool.hits += 1;
        Ok(tokens)
    }

    /// Captures full 64-token prefix blocks from slot 0 VRAM into the host L2 radix pool.
    pub fn save_l2_pages(
        &mut self,
        list: &mut ImmediateList,
        token_ids: &[i32],
    ) -> Result<usize, KvError> {
        self.save_l2_pages_slot(0, list, token_ids)
    }

    /// Captures full 64-token prefix blocks from `slot` VRAM into the host L2 radix pool.
    pub fn save_l2_pages_slot(
        &mut self,
        slot: usize,
        list: &mut ImmediateList,
        token_ids: &[i32],
    ) -> Result<usize, KvError> {
        let Some(pool) = self.l2.as_mut() else {
            return Ok(0);
        };
        let max_blocks = token_ids.len().min(self.pool.allocated_tokens(slot)) / KV_PAGE_TOKENS;
        let (pd, ps) = (self.page_data_bytes, self.page_scale_bytes);
        let (mut parent_h, mut saved) = (0u64, 0usize);
        for (logical_p, block) in token_ids
            .as_chunks::<KV_PAGE_TOKENS>()
            .0
            .iter()
            .take(max_blocks)
            .enumerate()
        {
            let Ok(ins) = pool.radix.insert_block(parent_h, block) else {
                break;
            };
            parent_h = ins.self_hash;
            if !ins.inserted_new {
                continue;
            }
            let phys_p = self.pool.page_table(slot)[logical_p] as usize;
            let (d_off, s_off, mut cur) = (phys_p * pd, phys_p * ps, 0usize);
            let host_blob = &mut pool.pages[ins.l2_page_id];
            host_blob.resize(pool.bytes_per_page, 0);
            for layer in &self.layers {
                for (src, off, len) in [
                    (layer.k_pages, d_off, pd),
                    (layer.k_scales, s_off, ps),
                    (layer.v_pages, d_off, pd),
                    (layer.v_scales, s_off, ps),
                ] {
                    src.offset_bytes(off).copy_d2h(
                        &self.kv_arena,
                        list,
                        &mut pool.stage,
                        0,
                        len,
                        None,
                        &[],
                    )?;
                    list.synchronize()?;
                    host_blob[cur..cur + len].copy_from_slice(&pool.stage.as_bytes()[..len]);
                    cur += len;
                }
            }
            saved += 1;
        }
        Ok(saved)
    }

    /// Returns total host snapshot bytes for one logical KV page across all KV layers (`K+V` data + scales).
    #[inline]
    #[must_use]
    pub const fn bytes_per_page(&self) -> usize {
        self.layers.len() * 2 * (self.page_data_bytes + self.page_scale_bytes)
    }

    /// Captures all `ceil(num_tokens / KV_PAGE_TOKENS)` active pages for `slot` from VRAM into a
    /// contiguous host byte buffer using batched D2H copies through `stage`.
    pub fn capture_slot_pages_d2h(
        &self,
        slot: usize,
        list: &mut ImmediateList,
        stage: &mut PinnedHostBuffer,
        num_tokens: usize,
    ) -> Result<Vec<u8>, KvError> {
        let num_pages = num_tokens.div_ceil(KV_PAGE_TOKENS);
        if num_pages == 0 {
            return Ok(Vec::new());
        }
        let pt = self.pool.page_table(slot);
        if num_pages > pt.len() {
            return Err(KvError::InvalidPlan(
                "capture_slot_pages_d2h exceeds allocated pages for slot",
            ));
        }
        let page_bytes = self.bytes_per_page();
        if stage.len() < page_bytes {
            return Err(KvError::InvalidPlan(
                "pinned staging buffer smaller than one KV page",
            ));
        }
        let (pd, ps) = (self.page_data_bytes, self.page_scale_bytes);
        let pages_per_batch = (stage.len() / page_bytes).max(1);
        let mut out = vec![0u8; num_pages * page_bytes];
        let mut p_off = 0usize;
        while p_off < num_pages {
            let batch = (num_pages - p_off).min(pages_per_batch);
            let mut stage_cur = 0usize;
            for &phys_raw in &pt[p_off..p_off + batch] {
                let phys_p = phys_raw as usize;
                let (d_off, s_off) = (phys_p * pd, phys_p * ps);
                for layer in &self.layers {
                    for (src, off, len) in [
                        (layer.k_pages, d_off, pd),
                        (layer.k_scales, s_off, ps),
                        (layer.v_pages, d_off, pd),
                        (layer.v_scales, s_off, ps),
                    ] {
                        src.offset_bytes(off).copy_d2h(
                            &self.kv_arena,
                            list,
                            stage,
                            stage_cur,
                            len,
                            None,
                            &[],
                        )?;
                        stage_cur += len;
                    }
                }
            }
            list.synchronize()?;
            let dst_off = p_off * page_bytes;
            out[dst_off..dst_off + stage_cur].copy_from_slice(&stage.as_bytes()[..stage_cur]);
            p_off += batch;
        }
        Ok(out)
    }

    /// Resets `slot`, allocates `num_tokens` logical tokens, and restores all `ceil(num_tokens / KV_PAGE_TOKENS)`
    /// pages from `src_bytes` into VRAM using batched H2D copies through `stage`.
    pub fn restore_slot_pages_h2d(
        &mut self,
        slot: usize,
        list: &mut ImmediateList,
        stage: &mut PinnedHostBuffer,
        num_tokens: usize,
        src_bytes: &[u8],
    ) -> Result<(), KvError> {
        let num_pages = num_tokens.div_ceil(KV_PAGE_TOKENS);
        let page_bytes = self.bytes_per_page();
        if src_bytes.len() != num_pages * page_bytes {
            return Err(KvError::InvalidPlan("corrupted KV snapshot byte length"));
        }
        if num_pages > 0 && stage.len() < page_bytes {
            return Err(KvError::InvalidPlan(
                "pinned staging buffer smaller than one KV page",
            ));
        }
        self.reset_slot(slot);
        if num_tokens == 0 {
            return Ok(());
        }
        self.ensure_tokens_slot(slot, list, num_tokens)?;
        let (pd, ps) = (self.page_data_bytes, self.page_scale_bytes);
        let pages_per_batch = (stage.len() / page_bytes).max(1);
        let mut p_off = 0usize;
        while p_off < num_pages {
            let batch = (num_pages - p_off).min(pages_per_batch);
            let batch_bytes = batch * page_bytes;
            let src_off = p_off * page_bytes;
            stage.as_bytes_mut()[..batch_bytes]
                .copy_from_slice(&src_bytes[src_off..src_off + batch_bytes]);
            let mut stage_cur = 0usize;
            for lp in p_off..p_off + batch {
                let phys_p = self.pool.page_table(slot)[lp] as usize;
                let (d_off, s_off) = (phys_p * pd, phys_p * ps);
                for layer in &self.layers {
                    for (dst, off, len) in [
                        (layer.k_pages, d_off, pd),
                        (layer.k_scales, s_off, ps),
                        (layer.v_pages, d_off, pd),
                        (layer.v_scales, s_off, ps),
                    ] {
                        dst.offset_bytes(off).copy_h2d(
                            &mut self.kv_arena,
                            list,
                            stage,
                            stage_cur,
                            len,
                            None,
                            &[],
                        )?;
                        stage_cur += len;
                    }
                }
            }
            list.synchronize()?;
            p_off += batch;
        }
        Ok(())
    }
}

const DENSE_HEAD_DIM: i32 = 128;

/// Fused Q/K RMSNorm (optional), RoPE, and paged KV write (`head_dim == 128`, `Q8_0` or `Q4_0`).
pub fn fused_qknorm_rope_kvwrite<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    qkv: u64,
    q_norm: Option<u64>,
    k_norm: Option<u64>,
    rope_cos: u64,
    rope_sin: u64,
    q_out: u64,
    k_pages: u64,
    k_scales: u64,
    v_pages: u64,
    v_scales: u64,
    page_table: u64,
    m: i32,
    pos_start_imm: i32,
    pos_start_dev: Option<u64>,
    n_heads: i32,
    n_kv_heads: i32,
    eps: f32,
    is_q4: bool,
) -> L0Result<()> {
    if m <= 0 || n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0 {
        return Err(L0Error::InvalidArgument(format!(
            "fused_qknorm_rope_kvwrite invalid dims: m={m}, n_heads={n_heads}, n_kv_heads={n_kv_heads}"
        )));
    }
    let has_qk_norm = q_norm.is_some() && k_norm.is_some();
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::FusedQknormRopeKvwrite { has_qk_norm, is_q4 }),
        KernelUnit::NormsRope,
        || {
            format!(
                "launch_fused_qknorm_rope_kvwrite_implILb0ELb{}ELb{}EE",
                usize::from(has_qk_norm),
                usize::from(is_q4)
            )
        },
    )?;

    const LOCAL: i32 = 8;
    let total_heads = n_heads + 2 * n_kv_heads;
    let q_dim = n_heads * DENSE_HEAD_DIM;
    let kv_dim = n_kv_heads * DENSE_HEAD_DIM;
    let qkv_dim = q_dim + 2 * kv_dim;
    let head_wgs = (total_heads + LOCAL - 1) / LOCAL;

    let mut args = LaunchArgs::new()
        .scalar_i32(total_heads)
        .device_addr(pos_start_dev.unwrap_or(0))
        .scalar_i32(pos_start_imm)
        .device_addr(qkv)
        .scalar_i32(qkv_dim)
        .scalar_i32(n_heads);
    if has_qk_norm {
        args = args.device_addr(q_norm.unwrap_or(0));
    }
    args = args.device_addr(rope_cos).device_addr(rope_sin);
    if has_qk_norm {
        args = args.scalar_f32(eps);
    }
    args = args
        .device_addr(q_out)
        .scalar_i32(q_dim)
        .scalar_i32(n_kv_heads);
    if has_qk_norm {
        args = args.device_addr(k_norm.unwrap_or(0));
    }
    // `Q8_0` (`!is_q4`) ODR-captures `k_scales`/`v_scales` before `k_pages`/`v_pages`,
    // whereas `Q4_0` passes `(k_pages, k_scales, v_pages, v_scales)` to `quantize_store_kv_q4_head128`.
    let (k0, k1, v0, v1) = if is_q4 {
        (k_pages, k_scales, v_pages, v_scales)
    } else {
        (k_scales, k_pages, v_scales, v_pages)
    };
    args = args
        .device_addr(page_table)
        .device_addr(k0)
        .device_addr(k1)
        .scalar_i32(kv_dim)
        .device_addr(v0)
        .device_addr(v1);

    sink.launch_kernel(
        kernel,
        GroupSize::new(LOCAL as u32, 1, 1),
        GroupCount::new(head_wgs as u32, m as u32, 1),
        &args,
        None,
        &[],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paged_kv_config_validates_hd128_q8_q4_and_hd256_q8() {
        let q8_128 = PagedKvConfig {
            num_kv_layers: 36,
            num_kv_heads: 8,
            head_dim: 128,
            max_ctx: 2048,
            kv_quant: KvQuantMode::Q8_0,
            l2_cache_mb: 256,
        };
        assert_eq!(q8_128.validate().unwrap(), (32, 8 * 64 * 128, 8 * 64 * 2));
        let q4_128 = PagedKvConfig {
            kv_quant: KvQuantMode::Q4_0,
            ..q8_128
        };
        assert_eq!(q4_128.validate().unwrap(), (32, 8 * 64 * 64, 8 * 64 * 16));
        let q8_256 = PagedKvConfig {
            head_dim: 256,
            ..q8_128
        };
        assert_eq!(q8_256.validate().unwrap(), (32, 8 * 64 * 256, 8 * 64 * 2));
        assert!(PagedKvConfig {
            kv_quant: KvQuantMode::Q4_0,
            ..q8_256
        }
        .validate()
        .is_err());
    }

    #[test]
    fn multi_slot_page_pool_isolates_slots_and_reclaims_pages() {
        let mut pool = MultiSlotPagePool::new(4, 3, 2).unwrap();
        assert_eq!(pool.free_pages(), 4);

        // Slot 0 allocates 2 pages (128 tokens), slot 1 allocates 2 pages (100 tokens).
        assert_eq!(pool.ensure_tokens(0, 128).unwrap(), 2);
        assert_eq!(pool.ensure_tokens(1, 100).unwrap(), 2);
        assert_eq!(pool.free_pages(), 0);
        assert_eq!(pool.page_table(0), &[0, 1]);
        assert_eq!(pool.page_table(1), &[2, 3]);

        // Pool exhausted: slot 0 cannot grow to 3 pages until pages are reclaimed.
        assert!(!pool.can_fit_tokens(0, 192));
        assert!(pool.ensure_tokens(0, 192).is_err());

        // Truncating slot 1 to 64 tokens reclaims 1 page without touching slot 0.
        pool.truncate_to_tokens(1, 64);
        assert_eq!(pool.free_pages(), 1);
        assert_eq!(pool.page_table(0), &[0, 1]);
        assert_eq!(pool.page_table(1), &[2]);

        // Slot 0 can now grow to 3 pages using the reclaimed physical page 3.
        assert!(pool.can_fit_tokens(0, 192));
        assert_eq!(pool.ensure_tokens(0, 192).unwrap(), 3);
        assert_eq!(pool.page_table(0), &[0, 1, 3]);
        assert_eq!(pool.free_pages(), 0);

        // Resetting slot 0 reclaims all 3 of its pages without disturbing slot 1.
        pool.reset_slot(0);
        assert_eq!(pool.allocated_tokens(0), 0);
        assert_eq!(pool.page_table(0), &[] as &[i32]);
        assert_eq!(pool.page_table(1), &[2]);
        assert_eq!(pool.free_pages(), 3);
    }
}

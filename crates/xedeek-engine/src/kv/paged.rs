//! Shared device paged KV cache (`head_dim=128/256` `Q8_0`/`Q4_0`/`K8V4`)
//! with multi-slot physical page pooling and batched pinned-host D2H/H2D snapshot transfer.

use crate::causal_target::DevSlice;
use crate::kv::{KvError, KV_PAGE_TOKENS};
use crate::EngineError;
use xedeek_core::quant::kv_q4::{KvQ4G32Spec, KvQuantMode};
use xedeek_core::ModelConfig;
use xedeek_gpu::{DeviceArena, DeviceBuffer, Event, ImmediateList, L0Context, PinnedHostBuffer};

macro_rules! ensure_plan {
    ($c:expr, $m:expr) => {
        if !($c) {
            return Err(KvError::InvalidPlan($m));
        }
    };
}

/// Byte sizes `(data_bytes, scale_bytes)` of one 64-token KV page for one layer (exact for
/// symmetric `Q8_0`/`Q4_0`; per-plane upper bound for asymmetric `K8V4`).
#[inline]
#[must_use]
pub(crate) fn kv_page_byte_strides(
    kv_quant: KvQuantMode,
    num_kv_heads: usize,
    head_dim: usize,
) -> (usize, usize) {
    let nh_tok = num_kv_heads * KV_PAGE_TOKENS;
    (
        nh_tok * KvQ4G32Spec::data_bytes_per_head_token(kv_quant, head_dim),
        nh_tok * KvQ4G32Spec::scale_halves_per_head_token(kv_quant, head_dim) * 2,
    )
}

/// Exact per-plane byte sizes `[k_data, k_scale, v_data, v_scale]` of one 64-token KV page.
#[inline]
#[must_use]
pub(crate) const fn kv_page_plane_byte_strides(
    kv_quant: KvQuantMode,
    num_kv_heads: usize,
    head_dim: usize,
) -> [usize; 4] {
    let nh_tok = num_kv_heads * KV_PAGE_TOKENS;
    [
        nh_tok * KvQ4G32Spec::k_data_bytes_per_head_token(kv_quant, head_dim),
        nh_tok * KvQ4G32Spec::k_scale_halves_per_head_token(kv_quant, head_dim) * 2,
        nh_tok * KvQ4G32Spec::v_data_bytes_per_head_token(kv_quant, head_dim),
        nh_tok * KvQ4G32Spec::v_scale_halves_per_head_token(kv_quant, head_dim) * 2,
    ]
}

/// Paged L1/host KV cache geometry and exact byte/element offset helpers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvPageLayout {
    /// KV quantization mode (`Q8_0`, `Q4_0`, or `K8V4`).
    pub kv_quant: KvQuantMode,
    /// Number of full/QSA attention layers carrying KV state.
    pub num_kv_layers: usize,
    /// Number of KV heads per layer.
    pub num_kv_heads: usize,
    /// Dimension per head.
    pub head_dim: usize,
    /// Maximum logical token slots covered (`max_pages * 64`).
    pub max_tokens: usize,
    /// Total allocated 64-token pages.
    pub max_pages: usize,
    /// Quantized K-plane data bytes per `(head, token)`.
    pub data_bytes_per_ht: usize,
    /// FP16 K-plane scale/zero half-words per `(head, token)`.
    pub scale_halves_per_ht: usize,
    /// Quantized V-plane data bytes per `(head, token)`.
    pub v_data_bytes_per_ht: usize,
    /// FP16 V-plane scale/zero half-words per `(head, token)`.
    pub v_scale_halves_per_ht: usize,
    /// `k_pages` byte count per layer.
    pub data_bytes_per_layer: usize,
    /// `k_scales` `u16` element count per layer.
    pub scale_elems_per_layer: usize,
    /// `v_pages` byte count per layer.
    pub v_data_bytes_per_layer: usize,
    /// `v_scales` `u16` element count per layer.
    pub v_scale_elems_per_layer: usize,
    /// Device page-table byte count (`max_pages * 4`).
    pub page_table_bytes: usize,
    /// Total VRAM bytes across all layers (`K+V` data, scales, and page table).
    pub total_vram_bytes: usize,
}

impl KvPageLayout {
    /// Computes exact [`KvPageLayout`] for `num_kv_layers` full-attention layers and `max_tokens`.
    pub fn plan(
        cfg: &ModelConfig,
        max_tokens: usize,
        kv_quant: KvQuantMode,
    ) -> Result<Self, EngineError> {
        Self::plan_with_layers(
            cfg,
            (cfg.num_full_attn_layers() as usize).max(1),
            max_tokens,
            kv_quant,
        )
    }

    /// Computes exact [`KvPageLayout`] for an explicit `num_kv_layers` slice (may be `0`).
    pub fn plan_with_layers(
        cfg: &ModelConfig,
        num_kv_layers: usize,
        max_tokens: usize,
        kv_quant: KvQuantMode,
    ) -> Result<Self, EngineError> {
        cfg.validate()?;
        Self::from_parts(
            num_kv_layers,
            cfg.num_key_value_heads as usize,
            cfg.head_dim as usize,
            max_tokens,
            kv_quant,
        )
        .map_err(|e| match e {
            KvError::InvalidPlan(m) => EngineError::InvalidKvPlan(m),
            other => EngineError::from(other),
        })
    }

    fn from_parts(
        num_kv_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
        max_tokens: usize,
        kv_quant: KvQuantMode,
    ) -> Result<Self, KvError> {
        ensure_plan!(max_tokens > 0, "max_tokens must be > 0");
        ensure_plan!(
            kv_quant == KvQuantMode::Q8_0
                || head_dim == KvQ4G32Spec::HEAD_DIM
                || head_dim == KvQ4G32Spec::HEAD_DIM_256,
            "KV Q4_0 and K8V4 require head_dim == 128 or 256"
        );
        let max_pages = max_tokens.div_ceil(KV_PAGE_TOKENS);
        let data_bytes_per_ht = KvQ4G32Spec::k_data_bytes_per_head_token(kv_quant, head_dim);
        let scale_halves_per_ht = KvQ4G32Spec::k_scale_halves_per_head_token(kv_quant, head_dim);
        let v_data_bytes_per_ht = KvQ4G32Spec::v_data_bytes_per_head_token(kv_quant, head_dim);
        let v_scale_halves_per_ht = KvQ4G32Spec::v_scale_halves_per_head_token(kv_quant, head_dim);
        let head_tok_slots = max_pages * num_kv_heads * KV_PAGE_TOKENS;
        let data_bytes_per_layer = head_tok_slots * data_bytes_per_ht;
        let scale_elems_per_layer = head_tok_slots * scale_halves_per_ht;
        let v_data_bytes_per_layer = head_tok_slots * v_data_bytes_per_ht;
        let v_scale_elems_per_layer = head_tok_slots * v_scale_halves_per_ht;
        let page_table_bytes = max_pages * 4;
        let per_layer_bytes = data_bytes_per_layer
            + scale_elems_per_layer * 2
            + v_data_bytes_per_layer
            + v_scale_elems_per_layer * 2;
        let total_vram_bytes = num_kv_layers * per_layer_bytes + page_table_bytes;
        Ok(Self {
            kv_quant,
            num_kv_layers,
            num_kv_heads,
            head_dim,
            max_tokens: max_pages * KV_PAGE_TOKENS,
            max_pages,
            data_bytes_per_ht,
            scale_halves_per_ht,
            v_data_bytes_per_ht,
            v_scale_halves_per_ht,
            data_bytes_per_layer,
            scale_elems_per_layer,
            v_data_bytes_per_layer,
            v_scale_elems_per_layer,
            page_table_bytes,
            total_vram_bytes,
        })
    }

    /// Maps a token position to `(page_idx, slot_in_page)`.
    #[must_use]
    pub const fn token_page_slot(pos: usize) -> (usize, usize) {
        (pos / KV_PAGE_TOKENS, pos % KV_PAGE_TOKENS)
    }

    /// Linear head-token index inside a layer's `k_pages` / `k_scales` layout.
    #[must_use]
    pub const fn head_token_index(&self, page: usize, kv_head: usize, slot: usize) -> usize {
        (page * self.num_kv_heads + kv_head) * KV_PAGE_TOKENS + slot
    }

    /// Byte offset inside a layer's `k_pages` buffer (also `v_pages` for symmetric modes).
    #[must_use]
    pub const fn data_byte_offset(&self, page: usize, kv_head: usize, slot: usize) -> usize {
        self.head_token_index(page, kv_head, slot) * self.data_bytes_per_ht
    }

    /// Byte offset inside a layer's `v_pages` buffer.
    #[must_use]
    pub const fn v_data_byte_offset(&self, page: usize, kv_head: usize, slot: usize) -> usize {
        self.head_token_index(page, kv_head, slot) * self.v_data_bytes_per_ht
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedKvConfig {
    pub num_kv_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub max_ctx: usize,
    pub kv_quant: KvQuantMode,
}

impl PagedKvConfig {
    pub fn validate(&self) -> Result<(usize, [usize; 4]), KvError> {
        let pos = self.num_kv_layers > 0 && self.num_kv_heads > 0 && self.max_ctx > 0;
        ensure_plan!(pos, "num_kv_layers, num_kv_heads, and max_ctx must be > 0");
        ensure_plan!(
            self.head_dim == 128 || self.head_dim == 256,
            "head_dim must be 128 or 256"
        );
        let lay = KvPageLayout::from_parts(
            self.num_kv_layers,
            self.num_kv_heads,
            self.head_dim,
            self.max_ctx,
            self.kv_quant,
        )?;
        Ok((
            lay.max_pages,
            kv_page_plane_byte_strides(self.kv_quant, self.num_kv_heads, self.head_dim),
        ))
    }

    pub fn from_qwen3_config(
        cfg: &ModelConfig,
        max_ctx: usize,
        kv_quant: KvQuantMode,
    ) -> Result<Self, KvError> {
        cfg.validate()?;
        let out = Self {
            num_kv_layers: (cfg.num_full_attn_layers() as usize).max(1),
            num_kv_heads: cfg.num_key_value_heads as usize,
            head_dim: cfg.head_dim as usize,
            max_ctx,
            kv_quant,
        };
        out.validate()?;
        Ok(out)
    }
}

/// Single-page copy-on-write directive produced by [`MultiSlotPagePool::prepare_write_tokens`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CowPageCopy {
    /// Logical page index inside the slot's page table.
    pub logical_page: usize,
    /// Source shared physical page ID (still live with `refcount >= 1` for D2D copy).
    pub src_phys: i32,
    /// Newly allocated exclusive physical page ID (`refcount == 1`).
    pub dst_phys: i32,
}

/// Physical KV page reference-counting and COW sharing statistics for [`MultiSlotPagePool`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PagePoolStats {
    /// Total physical KV pages managed by the pool.
    pub total_pages: usize,
    /// Currently unallocated (`refcount == 0`) physical pages.
    pub free_pages: usize,
    /// Currently live unique physical pages (`refcount >= 1`).
    pub live_unique_pages: usize,
    /// Live physical pages currently shared by 2+ holders (`refcount > 1`).
    pub shared_pages: usize,
    /// Cumulative page mappings attached via zero-copy prefix sharing.
    pub zero_copy_pages_attached: u64,
    /// Cumulative single-page COW forks performed before mutating a shared page.
    pub cow_forks: u64,
}

/// Physical KV page reference-counting pool seam shared by [`MultiSlotPagePool`] and
/// `PagedKvDevice` without exposing internal allocator fields.
pub trait KvPagePool {
    /// Total physical KV pages managed by this pool.
    fn total_pages(&self) -> usize;
    /// Maximum concurrent slots managed by this pool.
    fn max_slots(&self) -> usize;
    /// Maximum logical pages permitted per slot.
    fn per_slot_max_pages(&self) -> usize;
    /// Number of currently unallocated (`refcount == 0`) physical pages.
    fn free_pages(&self) -> usize;
    /// Current reference count of physical page `phys` (`0` if free or out of bounds).
    fn page_refcount(&self, phys: i32) -> u32;
    /// Active logical-to-physical page mapping slice for `slot`.
    fn page_table(&self, slot: usize) -> &[i32];
    /// Logical token count currently allocated on `slot`.
    fn allocated_tokens(&self, slot: usize) -> usize;
    /// Increments the reference count of an already-live physical page `phys`.
    fn retain_page(&mut self, phys: i32) -> Result<u32, KvError>;
    /// Decrements the reference count of `phys`, returning `true` if freed back to pool.
    fn release_page(&mut self, phys: i32) -> bool;
    /// Aggregate reference-counting and COW telemetry snapshot.
    fn stats(&self) -> PagePoolStats;
    /// Returns `true` when `slot` can fit writing `[write_start..new_total_tokens)` given
    /// `reclaimable_free` additional evictable unpinned pages.
    fn can_fit_write(
        &self,
        slot: usize,
        write_start: usize,
        new_total_tokens: usize,
        reclaimable_free: usize,
    ) -> bool;
    /// Returns physical pages required to write `[write_start..new_total_tokens)` on `slot`.
    fn required_pages_for_write(
        &self,
        slot: usize,
        write_start: usize,
        new_total_tokens: usize,
    ) -> Result<usize, KvError>;
}

#[derive(Debug, Clone, Default)]
struct SlotKvMeta {
    page_table: Vec<i32>,
    allocated_tokens: usize,
    synced_pages: usize,
}

/// Shared multi-slot physical KV page allocator (`0..max_slots`) with per-page reference counting
/// and Copy-on-Write (COW) isolation backing paged L1 KV caches.
#[derive(Debug, Clone)]
pub struct MultiSlotPagePool {
    per_slot_max_pages: usize,
    free_pages: Vec<i32>,
    refcounts: Vec<u32>,
    slots: Vec<SlotKvMeta>,
    zero_copy_pages_attached: u64,
    cow_forks: u64,
}

impl MultiSlotPagePool {
    /// Creates a physical page pool with `max_pages` shared pages and `per_slot_max_pages` cap per slot.
    pub fn new(
        max_pages: usize,
        per_slot_max_pages: usize,
        max_slots: usize,
    ) -> Result<Self, KvError> {
        let ok = max_pages > 0 && per_slot_max_pages > 0 && max_slots > 0;
        ensure_plan!(
            ok,
            "max_pages, per_slot_max_pages, and max_slots must be > 0"
        );
        let max_i32 = i32::try_from(max_pages)
            .map_err(|_| KvError::InvalidPlan("max_pages exceeds i32::MAX"))?;
        Ok(Self {
            per_slot_max_pages,
            free_pages: (0..max_i32).rev().collect(),
            refcounts: vec![0u32; max_pages],
            slots: vec![SlotKvMeta::default(); max_slots],
            zero_copy_pages_attached: 0,
            cow_forks: 0,
        })
    }

    /// Maximum number of concurrent slots managed by this pool.
    #[must_use]
    pub fn max_slots(&self) -> usize {
        self.slots.len()
    }
    /// Total physical page capacity managed by this pool.
    #[must_use]
    pub fn total_pages(&self) -> usize {
        self.refcounts.len()
    }
    /// Maximum logical pages permitted on a single slot.
    #[must_use]
    pub const fn per_slot_max_pages(&self) -> usize {
        self.per_slot_max_pages
    }
    /// Number of currently unallocated (`refcount == 0`) physical pages.
    #[must_use]
    pub fn free_pages(&self) -> usize {
        self.free_pages.len()
    }
    /// Number of currently live unique (`refcount >= 1`) physical pages.
    #[must_use]
    pub fn live_unique_pages(&self) -> usize {
        self.refcounts.len().saturating_sub(self.free_pages.len())
    }
    /// Number of live physical pages currently shared by 2+ holders (`refcount > 1`).
    #[must_use]
    pub fn shared_pages(&self) -> usize {
        self.refcounts.iter().filter(|&&r| r > 1).count()
    }
    /// Current reference count of physical page `phys` (`0` if free or out of bounds).
    #[must_use]
    pub fn page_refcount(&self, phys: i32) -> u32 {
        usize::try_from(phys)
            .ok()
            .and_then(|i| self.refcounts.get(i))
            .copied()
            .unwrap_or(0)
    }
    /// Returns `true` when physical page `phys` is shared (`refcount > 1`) and thus read-only.
    #[must_use]
    pub fn is_page_shared(&self, phys: i32) -> bool {
        self.page_refcount(phys) > 1
    }
    /// Aggregate reference-counting and COW telemetry snapshot.
    #[must_use]
    pub fn stats(&self) -> PagePoolStats {
        PagePoolStats {
            total_pages: self.total_pages(),
            free_pages: self.free_pages(),
            live_unique_pages: self.live_unique_pages(),
            shared_pages: self.shared_pages(),
            zero_copy_pages_attached: self.zero_copy_pages_attached,
            cow_forks: self.cow_forks,
        }
    }
    /// Logical token count currently allocated on `slot`.
    #[must_use]
    pub fn allocated_tokens(&self, slot: usize) -> usize {
        self.slots.get(slot).map_or(0, |m| m.allocated_tokens)
    }
    /// Active logical-to-physical page mapping slice for `slot`.
    #[must_use]
    pub fn page_table(&self, slot: usize) -> &[i32] {
        self.slots.get(slot).map_or(&[], |m| &m.page_table)
    }

    fn alloc_page_unchecked(&mut self) -> i32 {
        let phys = self.free_pages.pop().expect("checked free_pages capacity");
        let idx = phys as usize;
        debug_assert_eq!(self.refcounts[idx], 0);
        self.refcounts[idx] = 1;
        phys
    }

    fn validate_live_page(&self, phys: i32) -> Result<usize, KvError> {
        let idx = usize::try_from(phys)
            .ok()
            .filter(|&i| i < self.refcounts.len())
            .ok_or(KvError::InvalidPlan("KV physical page ID out of bounds"))?;
        ensure_plan!(
            self.refcounts[idx] > 0,
            "cannot retain unallocated KV physical page"
        );
        ensure_plan!(
            self.refcounts[idx] < u32::MAX,
            "KV physical page refcount overflow"
        );
        Ok(idx)
    }

    /// Increments the reference count of an already-live physical page `phys`.
    pub fn retain_page(&mut self, phys: i32) -> Result<u32, KvError> {
        let idx = self.validate_live_page(phys)?;
        self.refcounts[idx] += 1;
        Ok(self.refcounts[idx])
    }

    /// Atomically validates and increments reference counts for all live `pages`.
    pub fn retain_pages(&mut self, pages: &[i32]) -> Result<(), KvError> {
        for &p in pages {
            let _ = self.validate_live_page(p)?;
        }
        for &p in pages {
            self.refcounts[p as usize] += 1;
        }
        Ok(())
    }

    /// Decrements the reference count of `phys`, returning it to the free pool strictly when `0`.
    pub fn release_page(&mut self, phys: i32) -> bool {
        let Ok(idx) = usize::try_from(phys) else {
            return false;
        };
        let Some(rc) = self.refcounts.get_mut(idx) else {
            return false;
        };
        debug_assert!(*rc > 0, "double-free of KV physical page {phys}");
        if *rc == 0 {
            return false;
        }
        *rc -= 1;
        if *rc == 0 {
            self.free_pages.push(phys);
            return true;
        }
        false
    }

    /// Releases every page in `pages` (in reverse order), returning the count reclaimed to free.
    pub fn release_pages(&mut self, pages: &[i32]) -> usize {
        let mut freed = 0;
        for &p in pages.iter().rev() {
            freed += usize::from(self.release_page(p));
        }
        freed
    }

    /// Maps an immutable slice of already-live physical `phys_pages` directly onto `slot` with
    /// zero KV data copy, incrementing refcounts and releasing any previous pages held by `slot`.
    pub fn attach_shared_prefix(
        &mut self,
        slot: usize,
        phys_pages: &[i32],
        valid_tokens: usize,
    ) -> Result<usize, KvError> {
        ensure_plan!(slot < self.slots.len(), "KV slot index out of bounds");
        let expected_pages = valid_tokens.div_ceil(KV_PAGE_TOKENS);
        ensure_plan!(
            phys_pages.len() == expected_pages && phys_pages.len() <= self.per_slot_max_pages,
            "shared prefix page count mismatches valid_tokens or exceeds per-slot cap"
        );
        // Retain before releasing old pages so overlapping self-reattach never drops refcount to 0.
        self.retain_pages(phys_pages)?;
        let old = std::mem::replace(&mut self.slots[slot].page_table, phys_pages.to_vec());
        self.release_pages(&old);
        self.slots[slot].allocated_tokens = valid_tokens;
        self.slots[slot].synced_pages = 0;
        self.zero_copy_pages_attached += phys_pages.len() as u64;
        Ok(phys_pages.len())
    }

    fn plan_write(
        &self,
        slot: usize,
        write_start: usize,
        new_total_tokens: usize,
    ) -> Result<(usize, Vec<usize>), KvError> {
        let meta = self
            .slots
            .get(slot)
            .ok_or(KvError::InvalidPlan("KV slot index out of bounds"))?;
        let need = new_total_tokens.div_ceil(KV_PAGE_TOKENS);
        ensure_plan!(
            need <= self.per_slot_max_pages,
            "KV token count exceeds per-slot max_ctx"
        );
        let grow = need.saturating_sub(meta.page_table.len());
        let mut cow_lps = Vec::new();
        if new_total_tokens > write_start {
            let first_lp = write_start / KV_PAGE_TOKENS;
            let cow_end = need.min(meta.page_table.len());
            for (lp, &phys) in meta
                .page_table
                .iter()
                .enumerate()
                .take(cow_end)
                .skip(first_lp)
            {
                if self.is_page_shared(phys) {
                    cow_lps.push(lp);
                }
            }
        }
        Ok((grow, cow_lps))
    }

    /// Returns `true` when `slot` can fit writing `[write_start..new_total_tokens)` given
    /// `reclaimable_free` additional evictable unpinned pages.
    #[must_use]
    pub fn can_fit_write(
        &self,
        slot: usize,
        write_start: usize,
        new_total_tokens: usize,
        reclaimable_free: usize,
    ) -> bool {
        self.plan_write(slot, write_start, new_total_tokens)
            .is_ok_and(|(grow, cow)| {
                grow + cow.len() <= self.free_pages.len().saturating_add(reclaimable_free)
            })
    }

    /// Returns the number of physical pages required to write `[write_start..new_total_tokens)` on `slot`.
    pub fn required_pages_for_write(
        &self,
        slot: usize,
        write_start: usize,
        new_total_tokens: usize,
    ) -> Result<usize, KvError> {
        let (grow, cow) = self.plan_write(slot, write_start, new_total_tokens)?;
        Ok(grow + cow.len())
    }

    /// Returns `true` when `slot` can fit `n` total logical tokens within remaining free pages
    /// (accounting for any single-page COW required on a shared partial tail page).
    #[must_use]
    pub fn can_fit_tokens(&self, slot: usize, n: usize) -> bool {
        self.can_fit_write(slot, self.allocated_tokens(slot), n, 0)
    }

    /// Prepares `slot` to write `[write_start..new_total_tokens)`:
    /// - Any existing logical page in `[write_start..new_total_tokens)` with `refcount > 1` is
    ///   COW-forked to a newly allocated exclusive page (`refcount == 1`), returning its
    ///   [`CowPageCopy`] so the caller D2D-copies only that page before writing.
    /// - Any newly needed logical pages beyond `page_table.len()` are allocated exclusively.
    pub fn prepare_write_tokens(
        &mut self,
        slot: usize,
        write_start: usize,
        new_total_tokens: usize,
    ) -> Result<Vec<CowPageCopy>, KvError> {
        let (grow, cow_lps) = self.plan_write(slot, write_start, new_total_tokens)?;
        ensure_plan!(
            grow + cow_lps.len() <= self.free_pages.len(),
            "shared KV physical page pool exhausted"
        );
        let mut copies = Vec::with_capacity(cow_lps.len());
        for lp in cow_lps {
            let dst_phys = self.alloc_page_unchecked();
            let src_phys = self.slots[slot].page_table[lp];
            debug_assert!(self.refcounts[src_phys as usize] > 1);
            self.refcounts[src_phys as usize] -= 1;
            self.slots[slot].page_table[lp] = dst_phys;
            self.slots[slot].synced_pages = self.slots[slot].synced_pages.min(lp);
            self.cow_forks += 1;
            copies.push(CowPageCopy {
                logical_page: lp,
                src_phys,
                dst_phys,
            });
        }
        for _ in 0..grow {
            let p = self.alloc_page_unchecked();
            self.slots[slot].page_table.push(p);
        }
        let m = &mut self.slots[slot];
        m.allocated_tokens = m.allocated_tokens.max(new_total_tokens);
        Ok(copies)
    }

    /// Ensures physical pages exist on `slot` for at least `n` logical tokens.
    /// Rejects mutating into an existing shared (`refcount > 1`) tail page without COW.
    pub fn ensure_tokens(&mut self, slot: usize, n: usize) -> Result<usize, KvError> {
        let (grow, cow_lps) = self.plan_write(slot, self.allocated_tokens(slot), n)?;
        ensure_plan!(
            cow_lps.is_empty(),
            "cannot append into shared KV page without COW"
        );
        ensure_plan!(
            grow <= self.free_pages.len(),
            "shared KV physical page pool exhausted"
        );
        for _ in 0..grow {
            let p = self.alloc_page_unchecked();
            self.slots[slot].page_table.push(p);
        }
        let meta = &mut self.slots[slot];
        meta.allocated_tokens = meta.allocated_tokens.max(n);
        Ok(meta.page_table.len())
    }

    /// Truncates `slot` to `valid_tokens`, decrementing refcounts of tail pages and returning
    /// pages to the shared free list strictly when `refcount == 0`.
    pub fn truncate_to_tokens(&mut self, slot: usize, valid_tokens: usize) {
        let keep = valid_tokens.div_ceil(KV_PAGE_TOKENS);
        let dropped = match self.slots.get_mut(slot) {
            Some(m) => {
                let tail: Vec<i32> = if m.page_table.len() > keep {
                    m.page_table.drain(keep..).collect()
                } else {
                    Vec::new()
                };
                m.allocated_tokens = m.allocated_tokens.min(valid_tokens);
                m.synced_pages = m.synced_pages.min(m.page_table.len());
                tail
            }
            None => return,
        };
        self.release_pages(&dropped);
    }

    /// Reclaims `slot`'s references to its physical pages (freeing those whose refcount hits `0`)
    /// and resets its logical length to `0`.
    pub fn reset_slot(&mut self, slot: usize) {
        let dropped = match self.slots.get_mut(slot) {
            Some(m) => {
                (m.allocated_tokens, m.synced_pages) = (0, 0);
                std::mem::take(&mut m.page_table)
            }
            None => return,
        };
        for p in dropped {
            self.release_page(p);
        }
    }

    /// Verifies pool conservation, non-aliased free list, and per-slot refcount invariants.
    pub fn check_invariants(&self) -> Result<(), &'static str> {
        let n = self.refcounts.len();
        let mut in_free = vec![false; n];
        for &p in &self.free_pages {
            let Ok(idx) = usize::try_from(p) else {
                return Err("negative page ID in free_pages");
            };
            if idx >= n || in_free[idx] || self.refcounts[idx] != 0 {
                return Err("corrupted free_pages entry or nonzero refcount on free page");
            }
            in_free[idx] = true;
        }
        let live_rc = self.refcounts.iter().filter(|&&r| r > 0).count();
        if live_rc + self.free_pages.len() != n {
            return Err("KV page pool conservation violated (leak or double-free)");
        }
        let mut slot_refs = vec![0u32; n];
        for m in &self.slots {
            if m.page_table.len() != m.allocated_tokens.div_ceil(KV_PAGE_TOKENS) {
                return Err("slot page_table length mismatches allocated_tokens");
            }
            for &p in &m.page_table {
                let Ok(idx) = usize::try_from(p) else {
                    return Err("negative page ID in slot page_table");
                };
                if idx >= n || self.refcounts[idx] == 0 {
                    return Err("dangling physical KV page reference in slot page_table");
                }
                slot_refs[idx] += 1;
            }
        }
        if slot_refs
            .iter()
            .zip(&self.refcounts)
            .any(|(&sr, &rc)| sr > rc)
        {
            return Err("slot reference count exceeds physical page refcount");
        }
        Ok(())
    }

    fn reset_canonical_slot0(&mut self) {
        self.reset_slot(0);
        debug_assert!(self.refcounts.iter().all(|&r| r == 0));
        self.free_pages.clear();
        self.free_pages
            .extend((0..self.per_slot_max_pages as i32).rev());
    }

    pub(crate) fn sync_unsynced<E>(
        &mut self,
        slot: usize,
        upload: impl FnOnce(usize, &[i32]) -> Result<(), E>,
    ) -> Result<(), E> {
        let Some(m) = self.slots.get_mut(slot) else {
            return Ok(());
        };
        m.synced_pages = m.synced_pages.min(m.page_table.len());
        if m.synced_pages < m.page_table.len() {
            upload(m.synced_pages, &m.page_table[m.synced_pages..])?;
            m.synced_pages = m.page_table.len();
        }
        Ok(())
    }
}

impl KvPagePool for MultiSlotPagePool {
    fn total_pages(&self) -> usize {
        Self::total_pages(self)
    }
    fn max_slots(&self) -> usize {
        Self::max_slots(self)
    }
    fn per_slot_max_pages(&self) -> usize {
        Self::per_slot_max_pages(self)
    }
    fn free_pages(&self) -> usize {
        Self::free_pages(self)
    }
    fn page_refcount(&self, phys: i32) -> u32 {
        Self::page_refcount(self, phys)
    }
    fn page_table(&self, slot: usize) -> &[i32] {
        Self::page_table(self, slot)
    }
    fn allocated_tokens(&self, slot: usize) -> usize {
        Self::allocated_tokens(self, slot)
    }
    fn retain_page(&mut self, phys: i32) -> Result<u32, KvError> {
        Self::retain_page(self, phys)
    }
    fn release_page(&mut self, phys: i32) -> bool {
        Self::release_page(self, phys)
    }
    fn stats(&self) -> PagePoolStats {
        Self::stats(self)
    }
    fn can_fit_write(
        &self,
        slot: usize,
        write_start: usize,
        new_total_tokens: usize,
        reclaimable_free: usize,
    ) -> bool {
        Self::can_fit_write(self, slot, write_start, new_total_tokens, reclaimable_free)
    }
    fn required_pages_for_write(
        &self,
        slot: usize,
        write_start: usize,
        new_total_tokens: usize,
    ) -> Result<usize, KvError> {
        Self::required_pages_for_write(self, slot, write_start, new_total_tokens)
    }
}

/// Logical-to-physical single-slot KV page table backed by `MultiSlotPagePool`.
#[derive(Debug, Clone)]
pub struct KvSlotAllocator {
    pool: MultiSlotPagePool,
}

impl KvSlotAllocator {
    /// Creates an allocator managing `max_pages` 64-token physical pages.
    pub fn new(max_pages: usize) -> Result<Self, EngineError> {
        let pool = MultiSlotPagePool::new(max_pages, max_pages, 1)
            .map_err(|_| EngineError::InvalidKvPlan("max_pages out of valid range"))?;
        Ok(Self { pool })
    }

    /// Total physical page capacity.
    #[must_use]
    pub const fn max_pages(&self) -> usize {
        self.pool.per_slot_max_pages
    }
    /// Number of currently free physical pages.
    #[must_use]
    pub fn free_page_count(&self) -> usize {
        self.pool.free_pages()
    }
    /// Current logical sequence length in tokens.
    #[must_use]
    pub fn allocated_tokens(&self) -> usize {
        self.pool.allocated_tokens(0)
    }
    /// Active logical-to-physical page mapping slice.
    #[must_use]
    pub fn page_table(&self) -> &[i32] {
        self.pool.page_table(0)
    }

    /// Ensures physical pages exist for `[0 .. new_total_tokens)` and returns the physical slot for `new_total_tokens - 1`.
    pub fn ensure_tokens(&mut self, new_total_tokens: usize) -> Result<usize, EngineError> {
        self.pool
            .ensure_tokens(0, new_total_tokens)
            .map_err(|_| EngineError::InvalidKvPlan("KV page capacity exhausted"))?;
        if new_total_tokens == 0 {
            return Ok(0);
        }
        let (lpage, slot) = KvPageLayout::token_page_slot(new_total_tokens - 1);
        Ok(self.pool.page_table(0)[lpage] as usize * KV_PAGE_TOKENS + slot)
    }

    /// Rolls back logical sequence length to `valid_tokens`, returning newly freed pages to the pool.
    pub fn truncate_to_tokens(&mut self, valid_tokens: usize) {
        self.pool.truncate_to_tokens(0, valid_tokens);
    }

    /// Resets all logical mappings and restores the canonical identity free-page stack.
    pub fn reset(&mut self) {
        self.pool.reset_canonical_slot0();
    }
}

/// `[k_pages, k_scales, v_pages, v_scales]` device slices for one attention layer.
pub struct PagedKvLayer([DevSlice; 4]);

/// Per-layer owned VRAM paged KV cache buffers (`k_pages`, `v_pages`, `k_scales`, `v_scales`).
pub struct QsaLayerKvBuffers {
    pub(crate) k_pages: DeviceBuffer,
    pub(crate) v_pages: DeviceBuffer,
    pub(crate) k_scales: DeviceBuffer,
    pub(crate) v_scales: DeviceBuffer,
}

impl QsaLayerKvBuffers {
    pub(crate) fn paged_bufs(&self, page_table: u64) -> xedeek_gpu::PagedKvBufs {
        xedeek_gpu::PagedKvBufs {
            k_pages: self.k_pages.device_addr(),
            k_scales: self.k_scales.device_addr(),
            v_pages: self.v_pages.device_addr(),
            v_scales: self.v_scales.device_addr(),
            page_table,
        }
    }
}

impl PagedKvLayer {
    pub const fn from_slices(slices: [DevSlice; 4]) -> Self {
        Self(slices)
    }
    pub const fn k_pages_addr(&self) -> u64 {
        self.0[0].addr()
    }
    pub const fn k_scales_addr(&self) -> u64 {
        self.0[1].addr()
    }
    pub const fn v_pages_addr(&self) -> u64 {
        self.0[2].addr()
    }
    pub const fn v_scales_addr(&self) -> u64 {
        self.0[3].addr()
    }
}

/// Per-layer compacted sparse page-table override for opt-in `DC-Box` GQA decode/verify.
/// Borrowed read-only view of paged KV layers and per-slot page-table device addresses,
/// shared by live [`PagedKvDevice`] and synthetic offline arena tests.
#[derive(Clone, Copy)]
pub struct PagedKvView<'a> {
    layers: &'a [PagedKvLayer],
    page_table_addrs: &'a [u64],
    kv_quant: KvQuantMode,
}

impl<'a> PagedKvView<'a> {
    #[must_use]
    pub const fn from_parts(
        layers: &'a [PagedKvLayer],
        page_table_addrs: &'a [u64],
        kv_quant: KvQuantMode,
    ) -> Self {
        Self {
            layers,
            page_table_addrs,
            kv_quant,
        }
    }

    #[must_use]
    pub const fn kv_quant(&self) -> KvQuantMode {
        self.kv_quant
    }

    pub fn layer(&self, idx: usize) -> Result<&'a PagedKvLayer, KvError> {
        self.layers
            .get(idx)
            .ok_or(KvError::InvalidPlan("kv_layer_idx out of bounds"))
    }

    pub fn page_table_addr_slot(&self, slot: usize) -> Result<u64, KvError> {
        self.page_table_addrs
            .get(slot)
            .copied()
            .ok_or(KvError::InvalidPlan("KV slot index out of bounds"))
    }
}

/// Visits each coalesced `(layer_plane_slice, stage_offset, byte_len)` across contiguous runs
/// of physical page IDs inside `chunk`.
fn try_for_each_run_plane(
    layers: &[PagedKvLayer],
    plane_bytes: [usize; 4],
    chunk: &[i32],
    mut f: impl FnMut(DevSlice, usize, usize) -> Result<(), KvError>,
) -> Result<usize, KvError> {
    let mut cur = 0;
    let mut idx = 0;
    while idx < chunk.len() {
        let start_phys = chunk[idx];
        let mut run = 1;
        while idx + run < chunk.len() && chunk[idx + run] == start_phys + run as i32 {
            run += 1;
        }
        for l in layers {
            for (slice, n) in l.0.into_iter().zip(plane_bytes) {
                let len = run * n;
                f(slice.offset_bytes(start_phys as usize * n), cur, len)?;
                cur += len;
            }
        }
        idx += run;
    }
    Ok(cur)
}

/// Maps every `(stage_off, snap_off, plane_len)` pair between `(run, layer, plane, page_in_run)`
/// coalesced DMA layout and canonical `[page][layer][kd, ks, vd, vs]` snapshot layout.
fn for_each_run_plane_page(
    chunk: &[i32],
    num_layers: usize,
    plane_bytes: [usize; 4],
    mut f: impl FnMut(usize, usize, usize),
) {
    let layer_bytes: usize = plane_bytes.iter().sum();
    let page_bytes = num_layers * layer_bytes;
    let mut cur = 0;
    let mut idx = 0;
    while idx < chunk.len() {
        let start_phys = chunk[idx];
        let mut run = 1;
        while idx + run < chunk.len() && chunk[idx + run] == start_phys + run as i32 {
            run += 1;
        }
        for layer_idx in 0..num_layers {
            let mut plane_off = 0;
            for n in plane_bytes {
                for r in 0..run {
                    let snap = (idx + r) * page_bytes + layer_idx * layer_bytes + plane_off;
                    f(cur, snap, n);
                    cur += n;
                }
                plane_off += n;
            }
        }
        idx += run;
    }
}

/// Deferred CPU de-interleave descriptor for coalesced physical-run Paged KV D2H captures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PagedDeinterleaveSpec {
    pub(crate) page_table: Vec<i32>,
    pub(crate) num_layers: usize,
    pub(crate) plane_bytes: [usize; 4],
}

impl PagedDeinterleaveSpec {
    /// De-interleaves `(run, layer, plane, page_in_run)` staged D2H bytes into canonical
    /// `[page][layer][kd, ks, vd, vs]` snapshot layout.
    pub(crate) fn deinterleave(&self, staged: &[u8], out: &mut [u8]) {
        deinterleave_page_runs(
            &self.page_table,
            self.num_layers,
            self.plane_bytes,
            staged,
            out,
        );
    }
}

/// De-interleaves `(run, layer, plane, page_in_run)` staged D2H bytes into the canonical
/// `[page][layer][kd, ks, vd, vs]` KV snapshot layout.
fn deinterleave_page_runs(
    chunk: &[i32],
    num_layers: usize,
    plane_bytes: [usize; 4],
    stage: &[u8],
    out: &mut [u8],
) {
    for_each_run_plane_page(chunk, num_layers, plane_bytes, |st, sn, n| {
        out[sn..sn + n].copy_from_slice(&stage[st..st + n]);
    });
}

/// Interleaves canonical `[page][layer][kd, ks, vd, vs]` KV snapshot bytes into
/// `(run, layer, plane, page_in_run)` order for coalesced H2D DMA uploads.
fn interleave_page_runs(
    chunk: &[i32],
    num_layers: usize,
    plane_bytes: [usize; 4],
    src: &[u8],
    stage: &mut [u8],
) {
    for_each_run_plane_page(chunk, num_layers, plane_bytes, |st, sn, n| {
        stage[st..st + n].copy_from_slice(&src[sn..sn + n]);
    });
}

fn batch_pages_for_stage(stage: &PinnedHostBuffer, page_bytes: usize) -> Result<usize, KvError> {
    ensure_plan!(
        stage.len() >= page_bytes,
        "pinned staging buffer smaller than one KV page"
    );
    Ok((stage.len() / page_bytes).max(1))
}

pub struct PagedKvDevice {
    cfg: PagedKvConfig,
    /// Per-page byte sizes `[k_data, k_scale, v_data, v_scale]`.
    plane_bytes: [usize; 4],
    kv_arena: DeviceArena,
    layers: Vec<PagedKvLayer>,
    page_tables: Vec<(DeviceBuffer, PinnedHostBuffer)>,
    page_table_addrs: Vec<u64>,
    pool: MultiSlotPagePool,
    vram_bytes: u64,
}

impl PagedKvDevice {
    pub fn new(ctx: &L0Context, cfg: PagedKvConfig) -> Result<Self, KvError> {
        Self::new_with_shared_pool(ctx, cfg, 1, cfg.max_ctx.div_ceil(KV_PAGE_TOKENS))
    }

    pub fn new_with_shared_pool(
        ctx: &L0Context,
        cfg: PagedKvConfig,
        max_slots: usize,
        total_pages: usize,
    ) -> Result<Self, KvError> {
        let slots = max_slots.max(1);
        let (per_slot, plane_bytes) = cfg.validate()?;
        let max_pool = per_slot
            .checked_mul(slots)
            .ok_or(KvError::InvalidPlan("total KV pages overflow"))?;
        let ok = total_pages > 0 && total_pages <= max_pool;
        ensure_plan!(
            ok,
            "shared KV total_pages must be in 1..=per_slot_pages*max_slots"
        );
        let layer_bytes = plane_bytes.map(|b| total_pages * b);
        let mut kv_arena = DeviceArena::for_device(ctx);
        let mut allocs = Vec::with_capacity(cfg.num_kv_layers);
        for _ in 0..cfg.num_kv_layers {
            allocs.push([
                kv_arena.reserve(layer_bytes[0])?,
                kv_arena.reserve(layer_bytes[1])?,
                kv_arena.reserve(layer_bytes[2])?,
                kv_arena.reserve(layer_bytes[3])?,
            ]);
        }
        kv_arena.materialize(ctx)?;
        let mut layers = Vec::with_capacity(cfg.num_kv_layers);
        for [kp, ks, vp, vs] in allocs {
            layers.push(PagedKvLayer::from_slices([
                DevSlice::from_alloc(&kv_arena, kp)?,
                DevSlice::from_alloc(&kv_arena, ks)?,
                DevSlice::from_alloc(&kv_arena, vp)?,
                DevSlice::from_alloc(&kv_arena, vs)?,
            ]));
        }
        let pt_bytes = per_slot * 4;
        let mut page_tables = Vec::with_capacity(slots);
        let mut page_table_addrs = Vec::with_capacity(slots);
        for _ in 0..slots {
            let d_pt = DeviceBuffer::alloc_aligned(ctx, pt_bytes)?;
            page_table_addrs.push(d_pt.device_addr());
            page_tables.push((d_pt, PinnedHostBuffer::alloc_aligned(ctx, pt_bytes)?));
        }
        let vram_bytes = (kv_arena.total_allocated_bytes() + pt_bytes * slots) as u64;
        let pool = MultiSlotPagePool::new(total_pages, per_slot, slots)?;
        Ok(Self {
            cfg,
            plane_bytes,
            kv_arena,
            layers,
            page_tables,
            page_table_addrs,
            pool,
            vram_bytes,
        })
    }

    #[must_use]
    pub fn view(&self) -> PagedKvView<'_> {
        PagedKvView::from_parts(&self.layers, &self.page_table_addrs, self.kv_quant())
    }

    pub const fn kv_quant(&self) -> KvQuantMode {
        self.cfg.kv_quant
    }
    pub fn can_fit_tokens_slot(&self, slot: usize, n: usize) -> bool {
        self.pool.can_fit_tokens(slot, n)
    }
    pub const fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }
    pub fn page_table_addr(&self) -> u64 {
        self.page_table_addr_slot(0)
    }
    pub fn page_table_addr_slot(&self, slot: usize) -> u64 {
        self.page_tables[slot].0.device_addr()
    }
    pub fn page_table_slot(&self, slot: usize) -> &[i32] {
        self.pool.page_table(slot)
    }
    pub fn layer(&self, idx: usize) -> Result<&PagedKvLayer, KvError> {
        self.layers
            .get(idx)
            .ok_or(KvError::InvalidPlan("kv_layer_idx out of bounds"))
    }
    pub const fn bytes_per_page(&self) -> usize {
        let [kd, ks, vd, vs] = self.plane_bytes;
        self.layers.len() * (kd + ks + vd + vs)
    }
    pub fn truncate_to_tokens(&mut self, n: usize) {
        self.pool.truncate_to_tokens(0, n);
    }
    pub fn reset(&mut self) {
        self.reset_slot(0);
    }
    pub fn reset_slot(&mut self, slot: usize) {
        self.pool.reset_slot(slot);
    }

    pub fn sync_page_table_slot(
        &mut self,
        slot: usize,
        list: &mut ImmediateList,
    ) -> Result<(), KvError> {
        let (d_pt, h_pt) = &mut self.page_tables[slot];
        self.pool.sync_unsynced(slot, |start, entries| {
            let (off, len) = (start * 4, entries.len() * 4);
            h_pt.as_bytes_mut()[off..off + len].copy_from_slice(bytemuck::cast_slice(entries));
            list.copy_h2d_at(d_pt, off, h_pt, off, len, None, &[])?;
            Ok::<(), KvError>(())
        })
    }

    /// Enqueues a single physical page D2D copy (`src_phys -> dst_phys`) across all layers and planes.
    pub fn copy_physical_page_d2d(
        &mut self,
        list: &mut ImmediateList,
        src_phys: i32,
        dst_phys: i32,
    ) -> Result<(), KvError> {
        let (sp, dp) = (
            usize::try_from(src_phys).map_err(|_| KvError::InvalidPlan("negative src_phys"))?,
            usize::try_from(dst_phys).map_err(|_| KvError::InvalidPlan("negative dst_phys"))?,
        );
        for layer in &self.layers {
            for (slice, n) in layer.0.into_iter().zip(self.plane_bytes) {
                let src = slice.offset_bytes(sp * n);
                let dst = slice.offset_bytes(dp * n);
                src.copy_d2d_same_arena(&mut self.kv_arena, dst, list, n, None, &[])?;
            }
        }
        Ok(())
    }

    /// Maps immutable shared `phys_pages` directly into `slot`'s page table with zero KV data copy.
    pub fn attach_shared_prefix_slot(
        &mut self,
        slot: usize,
        list: &mut ImmediateList,
        phys_pages: &[i32],
        valid_tokens: usize,
    ) -> Result<usize, KvError> {
        let pages = self
            .pool
            .attach_shared_prefix(slot, phys_pages, valid_tokens)?;
        self.sync_page_table_slot(slot, list)?;
        Ok(pages)
    }

    /// Ensures `slot` can safely write `[write_start..new_total_tokens)`, performing single-page
    /// D2D COW on any shared (`refcount > 1`) page touched by the write range and syncing page tables.
    pub fn prepare_write_slot(
        &mut self,
        slot: usize,
        list: &mut ImmediateList,
        write_start: usize,
        new_total_tokens: usize,
    ) -> Result<usize, KvError> {
        let copies = self
            .pool
            .prepare_write_tokens(slot, write_start, new_total_tokens)?;
        for copy in copies {
            self.copy_physical_page_d2d(list, copy.src_phys, copy.dst_phys)?;
        }
        self.sync_page_table_slot(slot, list)?;
        Ok(self.pool.page_table(slot).len())
    }

    pub fn ensure_tokens(&mut self, list: &mut ImmediateList, n: usize) -> Result<usize, KvError> {
        self.ensure_tokens_slot(0, list, n)
    }

    pub fn ensure_tokens_slot(
        &mut self,
        slot: usize,
        list: &mut ImmediateList,
        n: usize,
    ) -> Result<usize, KvError> {
        let write_start = self.pool.allocated_tokens(slot);
        self.prepare_write_slot(slot, list, write_start, n)
    }

    pub(crate) fn deinterleave_spec(
        &self,
        slot: usize,
        num_pages: usize,
    ) -> Result<PagedDeinterleaveSpec, KvError> {
        let pt = self.pool.page_table(slot);
        ensure_plan!(
            num_pages <= pt.len(),
            "deinterleave_spec exceeds allocated pages for slot"
        );
        Ok(PagedDeinterleaveSpec {
            page_table: pt[..num_pages].to_vec(),
            num_layers: self.layers.len(),
            plane_bytes: self.plane_bytes,
        })
    }

    /// Enqueues a tiny CCS D2D copy of ONLY the single partial tail KV page (`tokens % 64 != 0`)
    /// into `dst_gpu[dst_off..]` in canonical `[layer][kd, ks, vd, vs]` order.
    pub(crate) fn stage_partial_tail_page_d2d(
        &self,
        slot: usize,
        list: &mut ImmediateList,
        dst_gpu: &mut DeviceBuffer,
        dst_off: usize,
        num_tokens: usize,
    ) -> Result<usize, KvError> {
        if num_tokens == 0 || num_tokens.is_multiple_of(KV_PAGE_TOKENS) {
            return Ok(0);
        }
        let tail_logical = num_tokens / KV_PAGE_TOKENS;
        let pt = self.pool.page_table(slot);
        ensure_plan!(
            tail_logical < pt.len(),
            "stage_partial_tail_page_d2d exceeds allocated pages for slot"
        );
        let phys = usize::try_from(pt[tail_logical])
            .map_err(|_| KvError::InvalidPlan("negative physical KV page id"))?;
        let mut cur = dst_off;
        for layer in &self.layers {
            for (slice, n) in layer.0.into_iter().zip(self.plane_bytes) {
                slice.offset_bytes(phys * n).copy_d2d_to_buf(
                    &self.kv_arena,
                    list,
                    dst_gpu,
                    cur,
                    n,
                    None,
                    &[],
                )?;
                cur += n;
            }
        }
        Ok(cur - dst_off)
    }

    /// Enqueues coalesced BCS D2H copies of immutable full pages `pt[page_start..page_start + num_pages]`
    /// into `stage[stage_off..]`, applying `wait` to the first DMA packet only (zero host sync).
    pub(crate) fn enqueue_full_pages_d2h(
        &self,
        slot: usize,
        list: &mut ImmediateList,
        stage: &mut PinnedHostBuffer,
        stage_off: usize,
        (page_start, num_pages): (usize, usize),
        wait: &[&Event],
    ) -> Result<usize, KvError> {
        if num_pages == 0 {
            return Ok(0);
        }
        let pt = self.pool.page_table(slot);
        let page_end = page_start + num_pages;
        ensure_plan!(
            page_end <= pt.len(),
            "enqueue_full_pages_d2h exceeds allocated pages for slot"
        );
        let mut first_wait = wait;
        try_for_each_run_plane(
            &self.layers,
            self.plane_bytes,
            &pt[page_start..page_end],
            |slice, rel_off, len| {
                slice.copy_d2h(
                    &self.kv_arena,
                    list,
                    stage,
                    stage_off + rel_off,
                    len,
                    None,
                    first_wait,
                )?;
                first_wait = &[];
                Ok(())
            },
        )
    }

    pub fn capture_slot_pages_d2h(
        &self,
        slot: usize,
        list: &mut ImmediateList,
        stage: &mut PinnedHostBuffer,
        num_tokens: usize,
    ) -> Result<Vec<u8>, KvError> {
        let (num_pages, page_bytes) = (num_tokens.div_ceil(KV_PAGE_TOKENS), self.bytes_per_page());
        if num_pages == 0 {
            return Ok(Vec::new());
        }
        let pt = self.pool.page_table(slot);
        ensure_plan!(
            num_pages <= pt.len(),
            "capture_slot_pages_d2h exceeds allocated pages for slot"
        );
        let batch_pages = batch_pages_for_stage(stage, page_bytes)?;
        let mut out = vec![0u8; num_pages * page_bytes];
        for (bi, chunk) in pt[..num_pages].chunks(batch_pages).enumerate() {
            let cur = try_for_each_run_plane(
                &self.layers,
                self.plane_bytes,
                chunk,
                |slice, off, len| {
                    slice.copy_d2h(&self.kv_arena, list, stage, off, len, None, &[])?;
                    Ok(())
                },
            )?;
            list.synchronize()?;
            let dst_off = bi * batch_pages * page_bytes;
            deinterleave_page_runs(
                chunk,
                self.layers.len(),
                self.plane_bytes,
                &stage.as_bytes()[..cur],
                &mut out[dst_off..dst_off + cur],
            );
        }
        Ok(out)
    }

    pub fn restore_slot_pages_h2d(
        &mut self,
        slot: usize,
        list: &mut ImmediateList,
        stage: &mut PinnedHostBuffer,
        num_tokens: usize,
        src_bytes: &[u8],
    ) -> Result<(), KvError> {
        let (num_pages, page_bytes) = (num_tokens.div_ceil(KV_PAGE_TOKENS), self.bytes_per_page());
        ensure_plan!(
            src_bytes.len() == num_pages * page_bytes,
            "corrupted KV snapshot byte length"
        );
        let batch_pages = if num_pages > 0 {
            batch_pages_for_stage(stage, page_bytes)?
        } else {
            1
        };
        self.reset_slot(slot);
        if num_tokens == 0 {
            return Ok(());
        }
        self.ensure_tokens_slot(slot, list, num_tokens)?;
        for (bi, src_chunk) in src_bytes.chunks(batch_pages * page_bytes).enumerate() {
            let p_off = bi * batch_pages;
            let chunk_pages = src_chunk.len() / page_bytes;
            let chunk = &self.pool.page_table(slot)[p_off..p_off + chunk_pages];
            interleave_page_runs(
                chunk,
                self.layers.len(),
                self.plane_bytes,
                src_chunk,
                &mut stage.as_bytes_mut()[..src_chunk.len()],
            );
            try_for_each_run_plane(&self.layers, self.plane_bytes, chunk, |slice, off, len| {
                slice.copy_h2d(&mut self.kv_arena, list, stage, off, len, None, &[])?;
                Ok(())
            })?;
            list.synchronize()?;
        }
        Ok(())
    }
}

impl KvPagePool for PagedKvDevice {
    fn total_pages(&self) -> usize {
        self.pool.total_pages()
    }
    fn max_slots(&self) -> usize {
        self.pool.max_slots()
    }
    fn per_slot_max_pages(&self) -> usize {
        self.pool.per_slot_max_pages()
    }
    fn free_pages(&self) -> usize {
        self.pool.free_pages()
    }
    fn page_refcount(&self, phys: i32) -> u32 {
        self.pool.page_refcount(phys)
    }
    fn page_table(&self, slot: usize) -> &[i32] {
        self.pool.page_table(slot)
    }
    fn allocated_tokens(&self, slot: usize) -> usize {
        self.pool.allocated_tokens(slot)
    }
    fn retain_page(&mut self, phys: i32) -> Result<u32, KvError> {
        self.pool.retain_page(phys)
    }
    fn release_page(&mut self, phys: i32) -> bool {
        self.pool.release_page(phys)
    }
    fn stats(&self) -> PagePoolStats {
        self.pool.stats()
    }
    fn can_fit_write(
        &self,
        slot: usize,
        write_start: usize,
        new_total_tokens: usize,
        reclaimable_free: usize,
    ) -> bool {
        self.pool
            .can_fit_write(slot, write_start, new_total_tokens, reclaimable_free)
    }
    fn required_pages_for_write(
        &self,
        slot: usize,
        write_start: usize,
        new_total_tokens: usize,
    ) -> Result<usize, KvError> {
        self.pool
            .required_pages_for_write(slot, write_start, new_total_tokens)
    }
}

/// Dispatches `qknorm_prope_kvwrite` (or fused `qknorm_prope_kvwrite_with_idx` when `idx` is `Some`).
#[expect(
    clippy::too_many_arguments,
    reason = "shared QKNorm + RoPE + paged KV-write helper across FlashNext and PagedCausal"
)]
pub(crate) fn dispatch_qknorm_prope_kvwrite<S: xedeek_gpu::ComputeSink + ?Sized>(
    cat: &xedeek_gpu::KernelCatalog,
    sink: &mut S,
    w: &DeviceArena,
    cfg: &xedeek_core::ModelConfig,
    (q_norm, k_norm): (DevSlice, DevSlice),
    (rope_cos, rope_sin): (u64, u64),
    (qkv, q_out): (u64, u64),
    (kv, kv_quant): (xedeek_gpu::PagedKvBufs, KvQuantMode),
    idx: Option<(u64, DevSlice, DevSlice, DevSlice)>,
    (m, pos_start): (i32, i32),
) -> xedeek_gpu::L0Result<()> {
    let (n_heads, n_kv_heads, eps) = (
        cfg.num_attention_heads as i32,
        cfg.num_key_value_heads as i32,
        cfg.rms_norm_eps,
    );
    let chk = |s: DevSlice, n| {
        s.is_null()
            .then_some(0)
            .map_or_else(|| s.checked_addr(w, n), Ok)
    };
    let (qn, kn, attn) = (
        chk(q_norm, 1024)?,
        chk(k_norm, 1024)?,
        xedeek_gpu::AttnKernels::new(cat),
    );
    macro_rules! kv_p {
        ($ty:ident { $($tt:tt)* }) => {
            xedeek_gpu::$ty {
                qkv,
                q_norm: qn,
                k_norm: kn,
                rope_cos,
                rope_sin,
                q_out,
                k_pages: kv.k_pages,
                k_scales: kv.k_scales,
                v_pages: kv.v_pages,
                v_scales: kv.v_scales,
                page_table: kv.page_table,
                pos_start_imm: pos_start,
                n_heads,
                n_kv_heads,
                eps,
                $($tt)*
            }
        };
    }
    if let Some((idx_qk_f16, iqn, ikn, k_idx)) = idx {
        let p = kv_p!(QknormPropeKvwriteWithIdxParams {
            idx_qk_f16,
            idx_q_norm: chk(iqn, 128 * 4)?,
            idx_k_norm: chk(ikn, 128 * 4)?,
            k_idx_cache: k_idx.addr(),
            m,
            idx_compress: cfg.mixer.qsa_compress as i32,
            ..Default::default()
        });
        attn.qknorm_prope_kvwrite_with_idx(sink, &p, kv_quant, None, &[])
    } else {
        let p = kv_p!(FusedQknormRopeKvwriteParams {
            ..Default::default()
        });
        attn.qknorm_prope_kvwrite(sink, &p, m, kv_quant, None, &[])
    }
}

/// Dispatches `gqa_prefill_256` (`m > 8`) or `gqa_decode_256[_split]` (`m <= 8`) against `kv`.
#[expect(
    clippy::too_many_arguments,
    reason = "shared GQA-256 prefill/decode dispatch helper across FlashNext and PagedCausal"
)]
pub(crate) fn dispatch_gqa_256<S: xedeek_gpu::ComputeSink + ?Sized>(
    cat: &xedeek_gpu::KernelCatalog,
    sink: &mut S,
    cfg: &xedeek_core::ModelConfig,
    (kv, kv_quant): (xedeek_gpu::PagedKvBufs, KvQuantMode),
    (q_rot, attn_gate, attn_out, split_scratch): (u64, Option<u64>, u64, u64),
    (m, pos_start): (i32, i32),
    gate_type: xedeek_core::AttnGateType,
    use_split: bool,
) -> xedeek_gpu::L0Result<()> {
    let attn = xedeek_gpu::AttnKernels::new(cat);
    let params = xedeek_gpu::Gqa256Params {
        q_rot,
        attn_gate: attn_gate.unwrap_or(0),
        k_pages: kv.k_pages,
        k_scales: kv.k_scales,
        v_pages: kv.v_pages,
        v_scales: kv.v_scales,
        page_table: kv.page_table,
        out: attn_out,
        m,
        pos_start_imm: pos_start,
        n_heads: cfg.num_attention_heads as i32,
        n_kv_heads: cfg.num_key_value_heads as i32,
        ..Default::default()
    };
    if m > 8 {
        attn.gqa_prefill_256(sink, &params, gate_type, kv_quant)
    } else if use_split {
        attn.gqa_decode_256_split(
            sink,
            &params,
            gate_type,
            kv_quant,
            split_scratch,
            None,
            None,
            &[],
        )
    } else {
        attn.gqa_decode_256(sink, &params, gate_type, kv_quant, None, &[])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires an Intel GPU and the XeDeek kernel pack"]
    fn q8_kv_page_table_and_key_scale_live() -> Result<(), Box<dyn std::error::Error>> {
        use crate::causal_target::upload_buf;
        use crate::model_loader::upload_rope_tables_buf;
        use half::f16;
        use xedeek_gpu::KernelCatalog;

        let ctx = L0Context::new()?;
        let catalog = KernelCatalog::load_from_dir(&ctx, xedeek_gpu::resolve_kernels_path())?;
        let mut rt = xedeek_gpu::L0Runtime::new(ctx.clone());
        let list = rt.compute()?;
        let mut kv = PagedKvDevice::new(
            &ctx,
            PagedKvConfig {
                num_kv_layers: 1,
                num_kv_heads: 1,
                head_dim: 128,
                max_ctx: KV_PAGE_TOKENS,
                kv_quant: KvQuantMode::Q8_0,
            },
        )?;
        kv.ensure_tokens(list, 1)?;
        let layer = kv.layer(0)?;
        // At position zero RoPE is identity. Unit inputs and norm weight 127 give K scale 1.
        let qkv = upload_buf(&ctx, list, bytemuck::cast_slice(&[f16::ONE; 3 * 128]))?;
        let norm = upload_buf(&ctx, list, bytemuck::cast_slice(&[127.0f32; 128]))?;
        let (cos, sin) = upload_rope_tables_buf(&ctx, list, 1, 128, 1e6, None, None, None)?;
        let out = DeviceBuffer::alloc_aligned(&ctx, 256)?;
        xedeek_gpu::AttnKernels::new(&catalog).fused_qknorm_rope_kvwrite(
            list,
            &xedeek_gpu::FusedQknormRopeKvwriteParams {
                qkv: qkv.device_addr(),
                q_norm: norm.device_addr(),
                k_norm: norm.device_addr(),
                rope_cos: cos.device_addr(),
                rope_sin: sin.device_addr(),
                q_out: out.device_addr(),
                page_table: kv.page_table_addr(),
                k_pages: layer.k_pages_addr(),
                k_scales: layer.k_scales_addr(),
                v_pages: layer.v_pages_addr(),
                v_scales: layer.v_scales_addr(),
                pos_start_imm: 0,
                n_heads: 1,
                n_kv_heads: 1,
                eps: 1e-6,
                ..Default::default()
            },
            1,
            KvQuantMode::Q8_0,
        )?;
        let mut stage = PinnedHostBuffer::alloc_aligned(&ctx, kv.bytes_per_page())?;
        let page = kv.capture_slot_pages_d2h(0, list, &mut stage, 1)?;
        assert_eq!(
            &page[kv.plane_bytes[0]..kv.plane_bytes[0] + 2],
            &f16::ONE.to_le_bytes()
        );
        assert_eq!(&page[..128], &[127; 128]);
        list.copy_d2h(&mut stage, &kv.page_tables[0].0, 4, None, &[])?;
        list.synchronize()?;
        assert_eq!(&stage.as_bytes()[..4], &0i32.to_le_bytes());
        Ok(())
    }

    #[test]
    fn paged_kv_config_validates_hd128_and_hd256_for_q8_q4_k8v4() {
        let mk = |head_dim, kv_quant| PagedKvConfig {
            num_kv_layers: 36,
            num_kv_heads: 8,
            head_dim,
            max_ctx: 2048,
            kv_quant,
        };
        assert_eq!(
            mk(128, KvQuantMode::Q8_0).validate().unwrap(),
            (32, [8 * 64 * 128, 8 * 64 * 2, 8 * 64 * 128, 8 * 64 * 2])
        );
        assert_eq!(
            mk(128, KvQuantMode::Q4_0).validate().unwrap(),
            (32, [8 * 64 * 64, 8 * 64 * 16, 8 * 64 * 64, 8 * 64 * 16])
        );
        assert_eq!(
            mk(128, KvQuantMode::K8V4).validate().unwrap(),
            (32, [8 * 64 * 128, 8 * 64 * 2, 8 * 64 * 64, 8 * 64 * 16])
        );
        assert_eq!(
            mk(256, KvQuantMode::Q8_0).validate().unwrap(),
            (32, [8 * 64 * 256, 8 * 64 * 2, 8 * 64 * 256, 8 * 64 * 2])
        );
        assert_eq!(
            mk(256, KvQuantMode::Q4_0).validate().unwrap(),
            (32, [8 * 64 * 128, 8 * 64 * 32, 8 * 64 * 128, 8 * 64 * 32])
        );
        assert_eq!(
            mk(256, KvQuantMode::K8V4).validate().unwrap(),
            (32, [8 * 64 * 256, 8 * 64 * 2, 8 * 64 * 128, 8 * 64 * 32])
        );
        assert!(mk(64, KvQuantMode::Q4_0).validate().is_err());
        assert!(mk(64, KvQuantMode::K8V4).validate().is_err());

        let lay_k8v4 = KvPageLayout::from_parts(4, 2, 256, 128, KvQuantMode::K8V4).unwrap();
        assert_eq!(lay_k8v4.data_byte_offset(1, 0, 1), (2 * 64 + 1) * 256);
        assert_eq!(lay_k8v4.v_data_byte_offset(1, 0, 1), (2 * 64 + 1) * 128);
        assert_eq!(
            lay_k8v4.total_vram_bytes,
            4 * 2 * 2 * 64 * (258 + 160) + 2 * 4
        );
    }

    #[test]
    fn multi_slot_page_pool_isolates_slots_and_reclaims_pages() {
        let mut p = MultiSlotPagePool::new(4, 3, 2).unwrap();
        assert_eq!(p.free_pages(), 4);
        assert_eq!(p.ensure_tokens(0, 128).unwrap(), 2);
        assert_eq!(p.ensure_tokens(1, 100).unwrap(), 2);
        assert_eq!(p.free_pages(), 0);
        assert_eq!(p.page_table(0), &[0, 1]);
        assert_eq!(p.page_table(1), &[2, 3]);
        assert!(!p.can_fit_tokens(0, 192) && p.ensure_tokens(0, 192).is_err());

        p.truncate_to_tokens(1, 64);
        assert_eq!(p.free_pages(), 1);
        assert_eq!(p.page_table(0), &[0, 1]);
        assert_eq!(p.page_table(1), &[2]);

        assert!(p.can_fit_tokens(0, 192) && p.ensure_tokens(0, 192).unwrap() == 3);
        assert_eq!((p.free_pages(), p.page_table(0)), (0, &[0, 1, 3][..]));

        p.reset_slot(0);
        assert_eq!((p.allocated_tokens(0), p.free_pages()), (0, 3));
        assert_eq!((p.page_table(0), p.page_table(1)), (&[][..], &[2][..]));
    }

    #[test]
    fn coalesced_page_runs_interleave_and_deinterleave_roundtrip() {
        let plane_bytes = [4, 2, 4, 2];
        let num_layers = 2;
        let page_bytes = num_layers * plane_bytes.iter().sum::<usize>();
        let pages = [5i32, 6, 2, 9, 10];
        let canonical: Vec<u8> = (0..(pages.len() * page_bytes) as u8).collect();
        let mut staged = vec![0u8; canonical.len()];
        let mut restored = vec![0u8; canonical.len()];

        interleave_page_runs(&pages, num_layers, plane_bytes, &canonical, &mut staged);
        // First contiguous run [5, 6] groups layer 0 plane 0 of pages 0 and 1 back-to-back.
        assert_eq!(&staged[0..4], &canonical[0..4]);
        assert_eq!(&staged[4..8], &canonical[page_bytes..page_bytes + 4]);
        // Second contiguous run [2] starts immediately after run 0 (2 pages * 24 B = 48 B).
        assert_eq!(
            &staged[2 * page_bytes..2 * page_bytes + 4],
            &canonical[2 * page_bytes..2 * page_bytes + 4]
        );
        deinterleave_page_runs(&pages, num_layers, plane_bytes, &staged, &mut restored);
        assert_eq!(restored, canonical);
    }

    #[test]
    fn multi_slot_page_pool_refcount_zero_copy_share_and_single_tail_cow() {
        let mut p = MultiSlotPagePool::new(6, 4, 3).unwrap();
        assert_eq!(p.ensure_tokens(0, 150).unwrap(), 3);
        let s0_pages = p.page_table(0).to_vec();
        assert_eq!(
            (p.free_pages(), p.live_unique_pages(), p.shared_pages()),
            (3, 3, 0)
        );

        // Zero-copy attach all 3 pages (2 full + 1 partial tail) to slot 1.
        assert_eq!(p.attach_shared_prefix(1, &s0_pages, 150).unwrap(), 3);
        assert_eq!(p.page_table(1), s0_pages.as_slice());
        assert_eq!(
            (p.free_pages(), p.live_unique_pages(), p.shared_pages()),
            (3, 3, 3)
        );
        assert_eq!(p.stats().zero_copy_pages_attached, 3);
        assert!(p.check_invariants().is_ok());

        // Appending into shared tail page without COW MUST fail.
        assert!(p.ensure_tokens(1, 160).is_err());

        // COW-preparing write [150..160) forks ONLY logical page 2 while pages 0..1 stay shared.
        let copies = p.prepare_write_tokens(1, 150, 160).unwrap();
        assert_eq!(copies.len(), 1);
        assert_eq!(
            (copies[0].logical_page, copies[0].src_phys),
            (2, s0_pages[2])
        );
        let cow_dst = copies[0].dst_phys;
        assert_ne!(cow_dst, s0_pages[2]);
        assert_eq!(p.page_table(0), s0_pages.as_slice());
        assert_eq!(p.page_table(1), &[s0_pages[0], s0_pages[1], cow_dst]);
        assert_eq!(
            (
                p.page_refcount(s0_pages[0]),
                p.page_refcount(s0_pages[1]),
                p.page_refcount(s0_pages[2]),
                p.page_refcount(cow_dst),
            ),
            (2, 2, 1, 1)
        );
        assert_eq!(
            (p.free_pages(), p.shared_pages(), p.stats().cow_forks),
            (2, 2, 1)
        );
        assert!(p.check_invariants().is_ok());

        // Early reset of slot 1 frees ONLY its exclusive COW page and decrements shared refs.
        p.reset_slot(1);
        assert_eq!(p.page_refcount(cow_dst), 0);
        assert_eq!(
            (
                p.page_refcount(s0_pages[0]),
                p.page_refcount(s0_pages[1]),
                p.page_refcount(s0_pages[2]),
            ),
            (1, 1, 1)
        );
        assert_eq!((p.free_pages(), p.shared_pages()), (3, 0));
        assert!(p.check_invariants().is_ok());

        // Resetting slot 0 drops final refs and restores full pool capacity.
        p.reset_slot(0);
        assert_eq!(
            (p.free_pages(), p.live_unique_pages(), p.shared_pages()),
            (6, 0, 0)
        );
        assert!(p.check_invariants().is_ok());
    }
}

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

#[derive(Debug, Clone, Default)]
struct SlotKvMeta {
    page_table: Vec<i32>,
    allocated_tokens: usize,
    synced_pages: usize,
}

/// Shared multi-slot physical KV page allocator (`0..max_slots`) backing paged L1 KV caches.
#[derive(Debug, Clone)]
pub struct MultiSlotPagePool {
    per_slot_max_pages: usize,
    free_pages: Vec<i32>,
    slots: Vec<SlotKvMeta>,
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
            slots: vec![SlotKvMeta::default(); max_slots],
        })
    }

    /// Maximum number of concurrent slots managed by this pool.
    #[must_use]
    pub fn max_slots(&self) -> usize {
        self.slots.len()
    }
    /// Number of currently unallocated physical pages.
    #[must_use]
    pub fn free_pages(&self) -> usize {
        self.free_pages.len()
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

    /// Returns `true` when `slot` can fit `n` total logical tokens within remaining free pages.
    #[must_use]
    pub fn can_fit_tokens(&self, slot: usize, n: usize) -> bool {
        self.slots.get(slot).is_some_and(|m| {
            let need = n.div_ceil(KV_PAGE_TOKENS);
            need <= self.per_slot_max_pages
                && need.saturating_sub(m.page_table.len()) <= self.free_pages.len()
        })
    }

    /// Ensures physical pages exist on `slot` for at least `n` logical tokens.
    pub fn ensure_tokens(&mut self, slot: usize, n: usize) -> Result<usize, KvError> {
        let meta = self
            .slots
            .get_mut(slot)
            .ok_or(KvError::InvalidPlan("KV slot index out of bounds"))?;
        let need = n.div_ceil(KV_PAGE_TOKENS);
        ensure_plan!(
            need <= self.per_slot_max_pages,
            "KV token count exceeds per-slot max_ctx"
        );
        let delta = need.saturating_sub(meta.page_table.len());
        if delta > 0 {
            let cut = self
                .free_pages
                .len()
                .checked_sub(delta)
                .ok_or(KvError::InvalidPlan(
                    "shared KV physical page pool exhausted",
                ))?;
            meta.page_table.extend(self.free_pages.drain(cut..).rev());
        }
        meta.allocated_tokens = meta.allocated_tokens.max(n);
        Ok(meta.page_table.len())
    }

    /// Truncates `slot` to `valid_tokens`, returning freed tail pages to the shared free list.
    pub fn truncate_to_tokens(&mut self, slot: usize, valid_tokens: usize) {
        if let Some(m) = self.slots.get_mut(slot) {
            let keep = valid_tokens.div_ceil(KV_PAGE_TOKENS);
            if m.page_table.len() > keep {
                self.free_pages.extend(m.page_table.drain(keep..).rev());
            }
            m.allocated_tokens = m.allocated_tokens.min(valid_tokens);
            m.synced_pages = m.synced_pages.min(m.page_table.len());
        }
    }

    /// Reclaims all physical pages held by `slot` and resets its logical length to `0`.
    pub fn reset_slot(&mut self, slot: usize) {
        if let Some(m) = self.slots.get_mut(slot) {
            self.free_pages.append(&mut m.page_table);
            (m.allocated_tokens, m.synced_pages) = (0, 0);
        }
    }

    fn reset_canonical_slot0(&mut self) {
        self.reset_slot(0);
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
    pub fn max_slots(&self) -> usize {
        self.pool.max_slots()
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

    pub fn ensure_tokens(&mut self, list: &mut ImmediateList, n: usize) -> Result<usize, KvError> {
        self.ensure_tokens_slot(0, list, n)
    }

    pub fn ensure_tokens_slot(
        &mut self,
        slot: usize,
        list: &mut ImmediateList,
        n: usize,
    ) -> Result<usize, KvError> {
        let pages = self.pool.ensure_tokens(slot, n)?;
        let (d_pt, h_pt) = &mut self.page_tables[slot];
        self.pool.sync_unsynced(slot, |start, entries| {
            let (off, len) = (start * 4, entries.len() * 4);
            h_pt.as_bytes_mut()[off..off + len].copy_from_slice(bytemuck::cast_slice(entries));
            list.copy_h2d_at(d_pt, off, h_pt, off, len, None, &[])?;
            Ok::<(), KvError>(())
        })?;
        Ok(pages)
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
}

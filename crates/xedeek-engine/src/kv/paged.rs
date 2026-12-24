//! Shared device paged KV cache (`head_dim=128` `Q8_0`/`Q4_0` and `head_dim=256` `Q8_0`)
//! with multi-slot physical page pooling and batched pinned-host D2H/H2D snapshot transfer.

use crate::causal_target::DevSlice;
use crate::kv::{KvError, KV_PAGE_TOKENS};
use crate::EngineError;
use xedeek_core::quant::kv_q4::{KvQ4G32Spec, KvQuantMode};
use xedeek_core::ModelConfig;
use xedeek_l0::{
    ComputeSink, DeviceArena, DeviceBuffer, HotKernel, ImmediateList, KernelCatalog, L0Context,
    L0Result, PinnedHostBuffer,
};

macro_rules! ensure_plan {
    ($c:expr, $m:expr) => {
        if !($c) {
            return Err(KvError::InvalidPlan($m));
        }
    };
}

/// Byte sizes `(data_bytes, scale_bytes)` of one 64-token KV page for one layer.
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

/// Paged L1/host KV cache geometry and exact byte/element offset helpers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvPageLayout {
    /// KV quantization mode (`Q8_0` or `Q4_0`).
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
    /// Quantized data bytes per `(head, token)`.
    pub data_bytes_per_ht: usize,
    /// FP16 scale/zero half-words per `(head, token)`.
    pub scale_halves_per_ht: usize,
    /// `k_pages` (or `v_pages`) byte count per layer.
    pub data_bytes_per_layer: usize,
    /// `k_scales` (or `v_scales`) `u16` element count per layer.
    pub scale_elems_per_layer: usize,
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
            kv_quant != KvQuantMode::Q4_0 || head_dim == KvQ4G32Spec::HEAD_DIM,
            "KV Q4_0 requires head_dim == 128"
        );
        let max_pages = max_tokens.div_ceil(KV_PAGE_TOKENS);
        let data_bytes_per_ht = KvQ4G32Spec::data_bytes_per_head_token(kv_quant, head_dim);
        let scale_halves_per_ht = KvQ4G32Spec::scale_halves_per_head_token(kv_quant, head_dim);
        let head_tok_slots = max_pages * num_kv_heads * KV_PAGE_TOKENS;
        let data_bytes_per_layer = head_tok_slots * data_bytes_per_ht;
        let scale_elems_per_layer = head_tok_slots * scale_halves_per_ht;
        let page_table_bytes = max_pages * 4;
        let total_vram_bytes =
            num_kv_layers * 2 * (data_bytes_per_layer + scale_elems_per_layer * 2)
                + page_table_bytes;
        Ok(Self {
            kv_quant,
            num_kv_layers,
            num_kv_heads,
            head_dim,
            max_tokens: max_pages * KV_PAGE_TOKENS,
            max_pages,
            data_bytes_per_ht,
            scale_halves_per_ht,
            data_bytes_per_layer,
            scale_elems_per_layer,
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

    /// Byte offset inside a layer's `k_pages` / `v_pages` buffer.
    #[must_use]
    pub const fn data_byte_offset(&self, page: usize, kv_head: usize, slot: usize) -> usize {
        self.head_token_index(page, kv_head, slot) * self.data_bytes_per_ht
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
    pub fn validate(&self) -> Result<(usize, usize, usize), KvError> {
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
        let nh_tok = self.num_kv_heads * KV_PAGE_TOKENS;
        Ok((
            lay.max_pages,
            nh_tok * lay.data_bytes_per_ht,
            nh_tok * lay.scale_halves_per_ht * 2,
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

#[derive(Debug, Clone)]
pub struct MultiSlotPagePool {
    per_slot_max_pages: usize,
    free_pages: Vec<i32>,
    slots: Vec<SlotKvMeta>,
}

impl MultiSlotPagePool {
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

    pub fn max_slots(&self) -> usize {
        self.slots.len()
    }
    pub fn free_pages(&self) -> usize {
        self.free_pages.len()
    }
    pub fn allocated_tokens(&self, slot: usize) -> usize {
        self.slots.get(slot).map_or(0, |m| m.allocated_tokens)
    }
    pub fn page_table(&self, slot: usize) -> &[i32] {
        self.slots.get(slot).map_or(&[], |m| &m.page_table)
    }

    pub fn can_fit_tokens(&self, slot: usize, n: usize) -> bool {
        self.slots.get(slot).is_some_and(|m| {
            let need = n.div_ceil(KV_PAGE_TOKENS);
            need <= self.per_slot_max_pages
                && need.saturating_sub(m.page_table.len()) <= self.free_pages.len()
        })
    }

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

impl PagedKvLayer {
    pub const fn k_pages_addr(&self) -> u64 {
        self.0[0].addr
    }
    pub const fn k_scales_addr(&self) -> u64 {
        self.0[1].addr
    }
    pub const fn v_pages_addr(&self) -> u64 {
        self.0[2].addr
    }
    pub const fn v_scales_addr(&self) -> u64 {
        self.0[3].addr
    }
}

fn iter_page_slices(
    layers: &[PagedKvLayer],
    phys: usize,
    pd: usize,
    ps: usize,
) -> impl Iterator<Item = (DevSlice, usize)> + '_ {
    let lens = [pd, ps, pd, ps];
    layers.iter().flat_map(move |l| {
        l.0.into_iter()
            .zip(lens)
            .map(move |(s, n)| (s.offset_bytes(phys * n), n))
    })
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
    pd: usize,
    ps: usize,
    kv_arena: DeviceArena,
    layers: Vec<PagedKvLayer>,
    page_tables: Vec<(DeviceBuffer, PinnedHostBuffer)>,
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
        let (per_slot, pd, ps) = cfg.validate()?;
        let max_pool = per_slot
            .checked_mul(slots)
            .ok_or(KvError::InvalidPlan("total KV pages overflow"))?;
        let ok = total_pages > 0 && total_pages <= max_pool;
        ensure_plan!(
            ok,
            "shared KV total_pages must be in 1..=per_slot_pages*max_slots"
        );
        let (dl, sl) = (total_pages * pd, total_pages * ps);
        let mut kv_arena = DeviceArena::for_device(ctx);
        let mut allocs = Vec::with_capacity(cfg.num_kv_layers);
        for _ in 0..cfg.num_kv_layers {
            allocs.push([
                kv_arena.reserve(dl)?,
                kv_arena.reserve(sl)?,
                kv_arena.reserve(dl)?,
                kv_arena.reserve(sl)?,
            ]);
        }
        kv_arena.materialize(ctx)?;
        let mut layers = Vec::with_capacity(cfg.num_kv_layers);
        for [kp, ks, vp, vs] in allocs {
            layers.push(PagedKvLayer([
                DevSlice::from_alloc(&kv_arena, kp)?,
                DevSlice::from_alloc(&kv_arena, ks)?,
                DevSlice::from_alloc(&kv_arena, vp)?,
                DevSlice::from_alloc(&kv_arena, vs)?,
            ]));
        }
        let pt_bytes = per_slot * 4;
        let mut page_tables = Vec::with_capacity(slots);
        for _ in 0..slots {
            page_tables.push((
                DeviceBuffer::alloc_aligned(ctx, pt_bytes)?,
                PinnedHostBuffer::alloc_aligned(ctx, pt_bytes)?,
            ));
        }
        let vram_bytes = (kv_arena.total_allocated_bytes() + pt_bytes * slots) as u64;
        let pool = MultiSlotPagePool::new(total_pages, per_slot, slots)?;
        Ok(Self {
            cfg,
            pd,
            ps,
            kv_arena,
            layers,
            page_tables,
            pool,
            vram_bytes,
        })
    }

    pub fn from_qwen3_config_with_slots(
        cfg: &ModelConfig,
        ctx: &L0Context,
        max_ctx: usize,
        kv_quant: KvQuantMode,
        max_slots: usize,
    ) -> Result<Self, KvError> {
        let kv_cfg = PagedKvConfig::from_qwen3_config(cfg, max_ctx, kv_quant)?;
        let slots = max_slots.max(1);
        let total = max_ctx
            .div_ceil(KV_PAGE_TOKENS)
            .checked_mul(slots)
            .ok_or(KvError::InvalidPlan("total KV pages overflow"))?;
        Self::new_with_shared_pool(ctx, kv_cfg, slots, total)
    }

    pub const fn is_q4(&self) -> bool {
        matches!(self.cfg.kv_quant, KvQuantMode::Q4_0)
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
    pub fn layer(&self, idx: usize) -> Result<&PagedKvLayer, KvError> {
        self.layers
            .get(idx)
            .ok_or(KvError::InvalidPlan("kv_layer_idx out of bounds"))
    }
    pub const fn bytes_per_page(&self) -> usize {
        self.layers.len() * 2 * (self.pd + self.ps)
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
            let mut cur = 0;
            for &phys in chunk {
                for (src, len) in iter_page_slices(&self.layers, phys as usize, self.pd, self.ps) {
                    src.copy_d2h(&self.kv_arena, list, stage, cur, len, None, &[])?;
                    cur += len;
                }
            }
            list.synchronize()?;
            let dst_off = bi * batch_pages * page_bytes;
            out[dst_off..dst_off + cur].copy_from_slice(&stage.as_bytes()[..cur]);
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
            stage.as_bytes_mut()[..src_chunk.len()].copy_from_slice(src_chunk);
            let p_off = bi * batch_pages;
            let mut cur = 0;
            for &phys in &self.pool.page_table(slot)[p_off..p_off + src_chunk.len() / page_bytes] {
                for (dst, len) in iter_page_slices(&self.layers, phys as usize, self.pd, self.ps) {
                    dst.copy_h2d(&mut self.kv_arena, list, stage, cur, len, None, &[])?;
                    cur += len;
                }
            }
            list.synchronize()?;
        }
        Ok(())
    }
}

const DENSE_HEAD_DIM: i32 = 128;

#[expect(
    clippy::too_many_arguments,
    reason = "thin Level Zero kernel dispatch wrapper mirroring fused QK-norm/RoPE/KV-write ABI"
)]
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
    xedeek_l0::ensure_l0_arg!(
        m > 0 && n_heads > 0 && n_kv_heads > 0 && (n_heads % n_kv_heads) == 0,
        "fused_qknorm_rope_kvwrite invalid dims: m={m}, n_heads={n_heads}, n_kv_heads={n_kv_heads}"
    );
    let has_qk_norm = q_norm.is_some() && k_norm.is_some();
    let kernel = catalog.hot_kernel(HotKernel::FusedQknormRopeKvwrite { has_qk_norm, is_q4 })?;
    let (total_heads, q_dim, kv_dim) = (
        n_heads + 2 * n_kv_heads,
        n_heads * DENSE_HEAD_DIM,
        n_kv_heads * DENSE_HEAD_DIM,
    );
    let params = xedeek_l0::FusedQknormRopeKvwriteParams {
        qkv,
        q_norm: if has_qk_norm { q_norm.unwrap_or(0) } else { 0 },
        k_norm: if has_qk_norm { k_norm.unwrap_or(0) } else { 0 },
        rope_cos,
        rope_sin,
        q_out,
        page_table,
        k_pages,
        k_scales,
        v_pages,
        v_scales,
        pos_start_dev: pos_start_dev.unwrap_or(0),
        total_heads,
        pos_start_imm,
        qkv_dim: q_dim + 2 * kv_dim,
        n_heads,
        q_dim,
        n_kv_heads,
        kv_dim,
        eps: if has_qk_norm { eps } else { 0.0 },
    };
    let args = xedeek_l0::launch_args![pod: &params.to_le_bytes()];
    sink.exec_2d(
        kernel,
        (8, 1),
        (((total_heads + 7) / 8) as u32, m as u32),
        &args,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires an Intel GPU and the XeDeek kernel pack"]
    fn q8_kv_page_table_and_key_scale_live() -> Result<(), Box<dyn std::error::Error>> {
        use crate::causal_target::upload_buf;
        use crate::models::loader::upload_rope_tables_buf;
        use half::f16;

        let ctx = L0Context::new()?;
        let catalog = KernelCatalog::load_from_dir(&ctx, xedeek_l0::resolve_kernels_path())?;
        let mut rt = xedeek_l0::L0Runtime::new(ctx.clone());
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
        fused_qknorm_rope_kvwrite(
            &catalog,
            list,
            qkv.device_addr(),
            Some(norm.device_addr()),
            Some(norm.device_addr()),
            cos.device_addr(),
            sin.device_addr(),
            out.device_addr(),
            layer.k_pages_addr(),
            layer.k_scales_addr(),
            layer.v_pages_addr(),
            layer.v_scales_addr(),
            kv.page_table_addr(),
            1,
            0,
            None,
            1,
            1,
            1e-6,
            false,
        )?;
        let mut stage = PinnedHostBuffer::alloc_aligned(&ctx, kv.bytes_per_page())?;
        let page = kv.capture_slot_pages_d2h(0, list, &mut stage, 1)?;
        assert_eq!(&page[kv.pd..kv.pd + 2], &f16::ONE.to_le_bytes());
        assert_eq!(&page[..128], &[127; 128]);
        list.copy_d2h(&mut stage, &kv.page_tables[0].0, 4, None, &[])?;
        list.synchronize()?;
        assert_eq!(&stage.as_bytes()[..4], &0i32.to_le_bytes());
        Ok(())
    }

    #[test]
    fn paged_kv_config_validates_hd128_q8_q4_and_hd256_q8() {
        let mk = |head_dim, kv_quant| PagedKvConfig {
            num_kv_layers: 36,
            num_kv_heads: 8,
            head_dim,
            max_ctx: 2048,
            kv_quant,
        };
        assert_eq!(
            mk(128, KvQuantMode::Q8_0).validate().unwrap(),
            (32, 8 * 64 * 128, 8 * 64 * 2)
        );
        assert_eq!(
            mk(128, KvQuantMode::Q4_0).validate().unwrap(),
            (32, 8 * 64 * 64, 8 * 64 * 16)
        );
        assert_eq!(
            mk(256, KvQuantMode::Q8_0).validate().unwrap(),
            (32, 8 * 64 * 256, 8 * 64 * 2)
        );
        assert!(mk(256, KvQuantMode::Q4_0).validate().is_err());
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
}

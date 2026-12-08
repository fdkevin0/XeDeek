//! Shared device paged KV cache (`head_dim=128` `Q8_0`/`Q4_0` and `head_dim=256` `Q8_0`)
//! with multi-slot physical page pooling and optional host RAM [`RadixPrefixIndex`] L2 prefix pool.

use crate::causal_target::DevSlice;
use crate::kv::{KvError, RadixPrefixIndex, KV_PAGE_TOKENS};
use xedeek_core::quant::kv_q4::{KvQ4G32Spec, KvQuantMode};
use xedeek_core::ModelConfig;
use xedeek_l0::{
    ComputeSink, DeviceArena, DeviceBuffer, HotKernel, ImmediateList, KernelCatalog, KernelUnit,
    L0Context, L0Result, PinnedHostBuffer,
};

macro_rules! ensure_plan {
    ($c:expr, $m:expr) => {
        if !($c) {
            return Err(KvError::InvalidPlan($m));
        }
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedKvConfig {
    pub num_kv_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub max_ctx: usize,
    pub kv_quant: KvQuantMode,
    pub l2_cache_mb: usize,
}

impl PagedKvConfig {
    pub fn validate(&self) -> Result<(usize, usize, usize), KvError> {
        let pos = self.num_kv_layers > 0 && self.num_kv_heads > 0 && self.max_ctx > 0;
        ensure_plan!(pos, "num_kv_layers, num_kv_heads, and max_ctx must be > 0");
        ensure_plan!(
            self.head_dim == 128 || self.head_dim == 256,
            "head_dim must be 128 or 256"
        );
        let q4_ok = self.kv_quant != KvQuantMode::Q4_0 || self.head_dim == KvQ4G32Spec::HEAD_DIM;
        ensure_plan!(q4_ok, "KV Q4_0 requires head_dim == 128");
        let data_ht = KvQ4G32Spec::data_bytes_per_head_token(self.kv_quant, self.head_dim);
        let scale_ht = KvQ4G32Spec::scale_halves_per_head_token(self.kv_quant, self.head_dim);
        let nh_tok = self.num_kv_heads * KV_PAGE_TOKENS;
        Ok((
            self.max_ctx.div_ceil(KV_PAGE_TOKENS),
            nh_tok * data_ht,
            nh_tok * scale_ht * 2,
        ))
    }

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
    #[cfg(test)]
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

    fn sync_unsynced(
        &mut self,
        slot: usize,
        upload: impl FnOnce(usize, &[i32]) -> Result<(), KvError>,
    ) -> Result<(), KvError> {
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

struct L2KvPool {
    radix: RadixPrefixIndex,
    pages: Vec<Vec<u8>>,
    stage: PinnedHostBuffer,
    hits: u64,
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
    l2: Option<L2KvPool>,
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
        let max_l2 = cfg.l2_cache_mb.saturating_mul(1024 * 1024)
            / (cfg.num_kv_layers * 2 * (pd + ps)).max(1);
        let l2 = if max_l2 > 0 {
            Some(L2KvPool {
                radix: RadixPrefixIndex::new(max_l2)?,
                pages: vec![Vec::new(); max_l2],
                stage: PinnedHostBuffer::alloc_aligned(ctx, pd.max(ps))?,
                hits: 0,
            })
        } else {
            None
        };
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
            l2,
        })
    }

    pub fn from_qwen3_config_with_slots(
        cfg: &ModelConfig,
        ctx: &L0Context,
        max_ctx: usize,
        kv_quant: KvQuantMode,
        l2_cache_mb: usize,
        max_slots: usize,
    ) -> Result<Self, KvError> {
        let kv_cfg = PagedKvConfig::from_qwen3_config(cfg, max_ctx, kv_quant, l2_cache_mb)?;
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
    pub const fn l2_enabled(&self) -> bool {
        self.l2.is_some()
    }
    pub fn l2_stats(&self) -> (usize, usize, u64) {
        self.l2.as_ref().map_or((0, 0, 0), |p| {
            (p.radix.capacity(), p.radix.cached_blocks(), p.hits)
        })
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
            Ok(())
        })?;
        Ok(pages)
    }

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

    pub fn match_l2_prefix(&mut self, prompt_ids: &[i32], max_tokens: usize) -> Vec<usize> {
        let cap = max_tokens.min(prompt_ids.len());
        self.l2
            .as_mut()
            .filter(|_| cap >= KV_PAGE_TOKENS)
            .map_or_else(Vec::new, |p| {
                p.radix.match_prefix(&prompt_ids[..cap]).l2_page_ids
            })
    }

    pub fn restore_l2_pages(
        &mut self,
        list: &mut ImmediateList,
        ids: &[usize],
    ) -> Result<usize, KvError> {
        self.restore_l2_pages_slot(0, list, ids)
    }

    pub fn restore_l2_pages_slot(
        &mut self,
        slot: usize,
        list: &mut ImmediateList,
        ids: &[usize],
    ) -> Result<usize, KvError> {
        if ids.is_empty() {
            return Ok(0);
        }
        let (tokens, page_bytes) = (ids.len() * KV_PAGE_TOKENS, self.bytes_per_page());
        self.reset_slot(slot);
        self.ensure_tokens_slot(slot, list, tokens)?;
        let Some(pool) = self.l2.as_mut() else {
            return Ok(0);
        };
        for (lp, &l2_pid) in ids.iter().enumerate() {
            let blob = &pool.pages[l2_pid];
            ensure_plan!(blob.len() == page_bytes, "corrupted L2 page blob size");
            let phys = self.pool.page_table(slot)[lp] as usize;
            let mut cur = 0;
            for (dst, len) in iter_page_slices(&self.layers, phys, self.pd, self.ps) {
                pool.stage.as_bytes_mut()[..len].copy_from_slice(&blob[cur..cur + len]);
                dst.copy_h2d(&mut self.kv_arena, list, &pool.stage, 0, len, None, &[])?;
                list.synchronize()?;
                cur += len;
            }
        }
        pool.hits += 1;
        Ok(tokens)
    }

    pub fn save_l2_pages(
        &mut self,
        list: &mut ImmediateList,
        token_ids: &[i32],
    ) -> Result<usize, KvError> {
        self.save_l2_pages_slot(0, list, token_ids)
    }

    pub fn save_l2_pages_slot(
        &mut self,
        slot: usize,
        list: &mut ImmediateList,
        token_ids: &[i32],
    ) -> Result<usize, KvError> {
        let page_bytes = self.bytes_per_page();
        let Some(pool) = self.l2.as_mut() else {
            return Ok(0);
        };
        let max_blocks = token_ids.len().min(self.pool.allocated_tokens(slot)) / KV_PAGE_TOKENS;
        let (mut parent_h, mut saved) = (0u64, 0usize);
        for (lp, block) in token_ids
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
            let phys = self.pool.page_table(slot)[lp] as usize;
            let blob = &mut pool.pages[ins.l2_page_id];
            blob.resize(page_bytes, 0);
            let mut cur = 0;
            for (src, len) in iter_page_slices(&self.layers, phys, self.pd, self.ps) {
                src.copy_d2h(&self.kv_arena, list, &mut pool.stage, 0, len, None, &[])?;
                list.synchronize()?;
                blob[cur..cur + len].copy_from_slice(&pool.stage.as_bytes()[..len]);
                cur += len;
            }
            saved += 1;
        }
        Ok(saved)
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
    let (qk, q4) = (usize::from(has_qk_norm), usize::from(is_q4));
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::FusedQknormRopeKvwrite { has_qk_norm, is_q4 }),
        KernelUnit::NormsRope,
        || format!("launch_fused_qknorm_rope_kvwrite_implILb0ELb{qk}ELb{q4}EE"),
    )?;
    let (total_heads, q_dim, kv_dim) = (
        n_heads + 2 * n_kv_heads,
        n_heads * DENSE_HEAD_DIM,
        n_kv_heads * DENSE_HEAD_DIM,
    );
    // `Q8_0` (`!is_q4`) ODR-captures `k_scales`/`v_scales` before `k_pages`/`v_pages`,
    // whereas `Q4_0` passes `(k_pages, k_scales, v_pages, v_scales)` to `quantize_store_kv_q4_head128`.
    let (k0, k1, v0, v1) = if is_q4 {
        (k_pages, k_scales, v_pages, v_scales)
    } else {
        (k_scales, k_pages, v_scales, v_pages)
    };
    let args = xedeek_l0::launch_args![
        i32: total_heads, opt: pos_start_dev, i32: pos_start_imm, ptr: qkv, i32: q_dim + 2 * kv_dim,
        i32: n_heads, if has_qk_norm => { opt: q_norm }, ptr: rope_cos, ptr: rope_sin,
        if has_qk_norm => { f32: eps }, ptr: q_out, i32: q_dim, i32: n_kv_heads,
        if has_qk_norm => { opt: k_norm }, ptr: page_table, ptr: k0, ptr: k1, i32: kv_dim, ptr: v0, ptr: v1,
    ];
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
    fn paged_kv_config_validates_hd128_q8_q4_and_hd256_q8() {
        let mk = |head_dim, kv_quant| PagedKvConfig {
            num_kv_layers: 36,
            num_kv_heads: 8,
            head_dim,
            max_ctx: 2048,
            kv_quant,
            l2_cache_mb: 256,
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

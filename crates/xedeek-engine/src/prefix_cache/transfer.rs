//! GPU/host prefix state D2H snapshot capture, H2D restoration, and DFlash2 aux tail replay.

use std::sync::Arc;

use xedeek_core::quant::kv_q4::KvQ4G32Spec;
use xedeek_l0::{DeviceArena, DeviceBuffer, ImmediateList, L0Result, L0Runtime, PinnedHostBuffer};

use super::store::{
    compute_state_layout, AuxTailSnapshot, PrefixSnapshot, StagedPayload, StagedSnapshot,
    StateLayout, SKETCH_TOP_K,
};
use crate::dflash2::DFlash2Runner;
use crate::flash_next::loader::experts::apply_prompt_hot_fill;
use crate::flash_next::model_types::{align64, DevSlice, LoadedModel, QsaHostSparseKv};
use crate::flash_next::prep::budget::MAX_VERIFY_M;
use crate::flash_next::prep::kv_paged::KV_PAGE_TOKENS;
use crate::flash_next::prep::sparse_slot_cache::HostSparseKvSlotCache;
use crate::flash_next::verify::VerifyWorkspace;
use crate::EngineError;

const STAGE_CAP_BYTES: usize = 256 * 1024 * 1024;
const LARGE_STAGE_HEADROOM_BYTES: usize = 48 * 1024 * 1024;

pub(crate) fn ensure_stage_buf<'a>(
    stage: &'a mut Option<PinnedHostBuffer>,
    model: &mut LoadedModel,
    want_bytes: usize,
) -> Result<&'a mut PinnedHostBuffer, EngineError> {
    let capped = want_bytes.clamp(4096, STAGE_CAP_BYTES);
    if stage.as_ref().is_none_or(|b| b.len() < capped) {
        let alloc_bytes = if let Some(prev) = stage.as_ref() {
            (prev.len() * 2).max(capped).min(STAGE_CAP_BYTES)
        } else if capped >= 64 * 1024 * 1024 {
            (capped + LARGE_STAGE_HEADROOM_BYTES).min(STAGE_CAP_BYTES)
        } else {
            capped
        };
        model.runtime.synchronize_active()?;
        *stage = Some(model.runtime.alloc_pinned_aligned(alloc_bytes)?);
    }
    Ok(stage.as_mut().expect("stage buffer initialized"))
}

struct KvPairPlan<'a> {
    page_table: &'a [i32],
    vram_pages: usize,
    page_bytes: usize,
    vram_bytes: usize,
    use_paged: bool,
}

fn kv_page_dims(
    model: &LoadedModel,
    layout: StateLayout,
    skip_vram: bool,
) -> (usize, usize, usize, usize, usize) {
    let n_kvh = model.config.num_key_value_heads as usize;
    let hd = model.config.head_dim as usize;
    let page_k =
        n_kvh * KV_PAGE_TOKENS * KvQ4G32Spec::data_bytes_per_head_token(model.kv_quant, hd);
    let page_s =
        n_kvh * KV_PAGE_TOKENS * KvQ4G32Spec::scale_halves_per_head_token(model.kv_quant, hd) * 2;
    let vram_pages = model
        .qsa_vram_cap_tokens
        .div_ceil(KV_PAGE_TOKENS)
        .min(layout.qsa_num_pages);
    let (vk, vs) = if skip_vram {
        (0, 0)
    } else {
        (vram_pages * page_k, vram_pages * page_s)
    };
    (vram_pages, page_k, page_s, vk, vs)
}

fn make_kv_plans(
    page_table: &[i32],
    use_paged: bool,
    dims: (usize, usize, usize, usize, usize),
) -> (KvPairPlan<'_>, KvPairPlan<'_>) {
    let (vram_pages, page_k, page_s, vk, vs) = dims;
    (
        KvPairPlan {
            page_table,
            vram_pages,
            page_bytes: page_k,
            vram_bytes: vk,
            use_paged,
        },
        KvPairPlan {
            page_table,
            vram_pages,
            page_bytes: page_s,
            vram_bytes: vs,
            use_paged,
        },
    )
}

struct D2hBatch<'a> {
    rt: &'a mut L0Runtime,
    st: &'a mut PinnedHostBuffer,
    total_bytes: usize,
    stage_off: usize,
    regions: Vec<(usize, usize, usize)>,
    host_copies: Vec<(usize, Vec<u8>)>,
    overflow: Option<Vec<u8>>,
}

impl<'a> D2hBatch<'a> {
    fn new(rt: &'a mut L0Runtime, st: &'a mut PinnedHostBuffer, total_bytes: usize) -> Self {
        Self {
            rt,
            st,
            total_bytes,
            stage_off: 0,
            regions: Vec::with_capacity(80),
            host_copies: Vec::new(),
            overflow: None,
        }
    }

    fn flush_stage(&mut self) -> Result<(), EngineError> {
        if self.regions.is_empty() {
            return Ok(());
        }
        self.rt.copy()?.synchronize()?;
        let dst = self
            .overflow
            .get_or_insert_with(|| vec![0u8; self.total_bytes]);
        let src = self.st.as_bytes();
        for (buf_off, st_off, len) in self.regions.drain(..) {
            dst[buf_off..buf_off + len].copy_from_slice(&src[st_off..st_off + len]);
        }
        self.stage_off = 0;
        Ok(())
    }

    fn queue_d2h(
        &mut self,
        buf_off: usize,
        len: usize,
        mut append: impl FnMut(
            &mut ImmediateList,
            &mut PinnedHostBuffer,
            usize,
            usize,
            usize,
        ) -> L0Result<()>,
    ) -> Result<(), EngineError> {
        let cap = self.st.len();
        let mut done = 0usize;
        while done < len {
            let take = (len - done).min(cap);
            if self.stage_off + take > cap {
                self.flush_stage()?;
            }
            let st_off = self.stage_off;
            append(self.rt.copy()?, self.st, st_off, done, take)?;
            self.regions.push((buf_off + done, st_off, take));
            self.stage_off = align64(st_off + take);
            done += take;
        }
        Ok(())
    }

    fn queue_slice(
        &mut self,
        arena: &DeviceArena,
        src: DevSlice,
        buf_off: usize,
        len: usize,
    ) -> Result<(), EngineError> {
        if len == 0 {
            return Ok(());
        }
        self.queue_d2h(buf_off, len, |l, s, so, d, t| {
            src.offset_bytes(d).copy_d2h(arena, l, s, so, t, None, &[])
        })
    }

    fn queue_buf_at(
        &mut self,
        src: &DeviceBuffer,
        dev_off: usize,
        buf_off: usize,
        len: usize,
    ) -> Result<(), EngineError> {
        self.queue_d2h(buf_off, len, |l, s, so, d, t| {
            l.copy_d2h_at(s, so, src, dev_off + d, t, None, &[])
        })
    }

    fn queue_kv_pair_vram(
        &mut self,
        k_buf: &DeviceBuffer,
        v_buf: &DeviceBuffer,
        plan: &KvPairPlan<'_>,
        k_off: usize,
        v_off: usize,
    ) -> Result<(), EngineError> {
        if plan.vram_bytes == 0 {
            return Ok(());
        }
        if plan.use_paged {
            for (lp, &phys_i32) in plan.page_table.iter().take(plan.vram_pages).enumerate() {
                let phys = usize::try_from(phys_i32)
                    .map_err(|_| EngineError::InvalidKvPlan("negative physical KV page id"))?;
                let pb = plan.page_bytes;
                self.queue_buf_at(k_buf, phys * pb, k_off + lp * pb, pb)?;
                self.queue_buf_at(v_buf, phys * pb, v_off + lp * pb, pb)?;
            }
        } else {
            self.queue_buf_at(k_buf, 0, k_off, plan.vram_bytes)?;
            self.queue_buf_at(v_buf, 0, v_off, plan.vram_bytes)?;
        }
        Ok(())
    }

    fn push_host(&mut self, buf_off: usize, data: &[u8]) {
        if let Some(dst) = self.overflow.as_mut() {
            dst[buf_off..buf_off + data.len()].copy_from_slice(data);
        } else {
            self.host_copies.push((buf_off, data.to_vec()));
        }
    }

    fn finish(self) -> Result<StagedPayload, EngineError> {
        if !self.regions.is_empty() {
            self.rt.copy()?.synchronize()?;
        }
        if let Some(mut buf) = self.overflow {
            let src = self.st.as_bytes();
            for (buf_off, st_off, len) in self.regions {
                buf[buf_off..buf_off + len].copy_from_slice(&src[st_off..st_off + len]);
            }
            for (buf_off, data) in self.host_copies {
                buf[buf_off..buf_off + data.len()].copy_from_slice(&data);
            }
            return Ok(StagedPayload::Assembled(buf));
        }
        Ok(StagedPayload::Staged {
            regions: self.regions,
            host_copies: self.host_copies,
        })
    }
}

fn slice_h2d(
    rt: &mut L0Runtime,
    arena: &mut DeviceArena,
    st: &mut PinnedHostBuffer,
    dst: DevSlice,
    src: &[u8],
) -> Result<(), EngineError> {
    let cap = st.len();
    for (i, chunk) in src.chunks(cap).enumerate() {
        st.write_bytes(chunk)?;
        let list = rt.compute()?;
        dst.offset_bytes(i * cap)
            .copy_h2d(arena, list, st, 0, chunk.len(), None, &[])?;
        list.synchronize()?;
    }
    Ok(())
}

fn buf_h2d_at(
    rt: &mut L0Runtime,
    st: &mut PinnedHostBuffer,
    dst: &mut DeviceBuffer,
    dev_off: usize,
    src: &[u8],
) -> Result<(), EngineError> {
    let cap = st.len();
    for (i, chunk) in src.chunks(cap).enumerate() {
        st.write_bytes(chunk)?;
        let list = rt.compute()?;
        list.copy_h2d_at(dst, dev_off + i * cap, st, 0, chunk.len(), None, &[])?;
        list.synchronize()?;
    }
    Ok(())
}

fn restore_kv_pair_vram(
    rt: &mut L0Runtime,
    st: &mut PinnedHostBuffer,
    k_buf: &mut DeviceBuffer,
    v_buf: &mut DeviceBuffer,
    buf: &[u8],
    plan: &KvPairPlan<'_>,
    k_off: usize,
    v_off: usize,
) -> Result<(), EngineError> {
    if plan.vram_bytes == 0 {
        return Ok(());
    }
    if plan.use_paged {
        for (lp, &phys_i32) in plan.page_table.iter().take(plan.vram_pages).enumerate() {
            let phys = usize::try_from(phys_i32)
                .map_err(|_| EngineError::InvalidKvPlan("negative physical KV page id"))?;
            let pb = plan.page_bytes;
            let (ks, vs) = (k_off + lp * pb, v_off + lp * pb);
            buf_h2d_at(rt, st, k_buf, phys * pb, &buf[ks..ks + pb])?;
            buf_h2d_at(rt, st, v_buf, phys * pb, &buf[vs..vs + pb])?;
        }
    } else {
        buf_h2d_at(rt, st, k_buf, 0, &buf[k_off..k_off + plan.vram_bytes])?;
        buf_h2d_at(rt, st, v_buf, 0, &buf[v_off..v_off + plan.vram_bytes])?;
    }
    Ok(())
}

/// Captures GPU/host state of `slot` into `stage` via a single batched BCS D2H `synchronize()`.
pub(crate) fn stage_snapshot_d2h_slot(
    model: &mut LoadedModel,
    slot: usize,
    stage: &mut Option<PinnedHostBuffer>,
    tokens: &[i32],
    next_token: Option<i32>,
    aux_tail: Option<AuxTailSnapshot>,
    lru_tick: u64,
    allow_l3: bool,
) -> Result<StagedSnapshot, EngineError> {
    let layout = compute_state_layout(model, tokens.len());
    let migrated = model.host_sparse_kv_slot(slot).is_some_and(|h| h.migrated);
    let dims = kv_page_dims(model, layout, migrated);
    let (vram_pages, page_k_b, page_s_b, vram_k_b, vram_s_b) = dims;
    let use_paged_vram = model.kv_pool.is_some();
    let page_table: Vec<i32> = if use_paged_vram && !migrated {
        model.kv_page_table_host_slot(slot).to_vec()
    } else {
        Vec::new()
    };

    let mut d2h_bytes = align64(layout.gdn_conv_bytes) + align64(layout.gdn_rec_bytes);
    for (l, _dl) in model.layers.iter().enumerate().filter(|(_, dl)| !dl.is_gdn) {
        d2h_bytes += if vram_k_b > 0 {
            2 * align64(vram_k_b)
        } else {
            0
        };
        d2h_bytes += if vram_s_b > 0 {
            2 * align64(vram_s_b)
        } else {
            0
        };
        if model.layer_qsa_k_idx_slot(l, slot).addr != 0 && layout.qsa_idx_bytes_per_layer > 0 {
            d2h_bytes += align64(layout.qsa_idx_bytes_per_layer);
        }
    }
    if layout.ple_hist_bytes > 0 && model.ple.is_real() {
        d2h_bytes += align64(layout.ple_hist_bytes);
    }

    if slot == 0 && layout.gdn_rec_bytes > 0 {
        model.sync_gdn_rec_to_primary()?;
    }
    let stage_buf = ensure_stage_buf(stage, model, d2h_bytes.max(4096))?;
    if d2h_bytes > 0 || migrated {
        model.runtime.compute()?.synchronize()?;
    }

    let gdn_conv = model.gdn_conv_all_slot(slot);
    let gdn_rec = model.gdn_rec_all_slot(slot);
    let ple_hist = model.ple.real_conv_hist_slot(slot);
    let slot_tok_hist = model.tok_hist_slot(slot);
    let ple_is_real = model.ple.is_real();
    let k_idx_slices: Vec<DevSlice> = (0..model.layers.len())
        .map(|l| model.layer_qsa_k_idx_slot(l, slot))
        .collect();
    let (k_plan, s_plan) = make_kv_plans(&page_table, use_paged_vram, dims);

    let mut batch = D2hBatch::new(&mut model.runtime, stage_buf, layout.total_bytes);
    let arena = &model.state_arena;
    let mut cur = 0usize;
    batch.queue_slice(arena, gdn_conv, cur, layout.gdn_conv_bytes)?;
    cur = align64(cur + layout.gdn_conv_bytes);
    batch.queue_slice(arena, gdn_rec, cur, layout.gdn_rec_bytes)?;
    cur = align64(cur + layout.gdn_rec_bytes);

    let mut hsk_opt = if slot == 0 {
        model.host_sparse_kv.as_mut()
    } else {
        model
            .extra_host_sparse_kv
            .get_mut(slot - 1)
            .and_then(Option::as_mut)
    };
    let host_start_page = if migrated { 0 } else { vram_pages };
    let host_pages = layout.qsa_num_pages.saturating_sub(host_start_page);

    for (l, dl) in model.layers.iter().enumerate().filter(|(_, dl)| !dl.is_gdn) {
        let qi = dl.qsa_idx as usize;
        let (k_len, s_len) = (layout.qsa_k_bytes_per_layer, layout.qsa_s_bytes_per_layer);
        let streamed = if (k_len > vram_k_b || s_len > vram_s_b)
            && hsk_opt
                .as_deref()
                .is_some_and(QsaHostSparseKv::is_nvme_streaming)
        {
            let hsk = hsk_opt
                .as_deref_mut()
                .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
            let (mut dk, mut dv) = (
                vec![0u8; host_pages * page_k_b],
                vec![0u8; host_pages * page_k_b],
            );
            let (mut dks, mut dvs) = (
                vec![0u8; host_pages * page_s_b],
                vec![0u8; host_pages * page_s_b],
            );
            hsk.read_logical_kv_pages(
                qi,
                host_start_page,
                host_pages,
                &mut dk,
                &mut dv,
                &mut dks,
                &mut dvs,
            )?;
            Some((dk, dv, dks, dvs))
        } else {
            None
        };

        let kv = &model.kv_layers[qi];
        let v_off = align64(cur + k_len);
        batch.queue_kv_pair_vram(&kv.k_pages, &kv.v_pages, &k_plan, cur, v_off)?;
        if k_len > vram_k_b {
            if let Some((ref dk, ref dv, _, _)) = streamed {
                batch.push_host(cur + vram_k_b, &dk[..k_len - vram_k_b]);
                batch.push_host(v_off + vram_k_b, &dv[..k_len - vram_k_b]);
            } else {
                let hsk = hsk_opt
                    .as_deref()
                    .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
                batch.push_host(
                    cur + vram_k_b,
                    &hsk.host_k_pages[qi].as_bytes()[vram_k_b..k_len],
                );
                batch.push_host(
                    v_off + vram_k_b,
                    &hsk.host_v_pages[qi].as_bytes()[vram_k_b..k_len],
                );
            }
        }
        cur = align64(v_off + k_len);

        let vs_off = align64(cur + s_len);
        batch.queue_kv_pair_vram(&kv.k_scales, &kv.v_scales, &s_plan, cur, vs_off)?;
        if s_len > vram_s_b {
            if let Some((_, _, ref dks, ref dvs)) = streamed {
                batch.push_host(cur + vram_s_b, &dks[..s_len - vram_s_b]);
                batch.push_host(vs_off + vram_s_b, &dvs[..s_len - vram_s_b]);
            } else {
                let hsk = hsk_opt
                    .as_deref()
                    .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
                batch.push_host(
                    cur + vram_s_b,
                    &hsk.host_k_scales[qi].as_bytes()[vram_s_b..s_len],
                );
                batch.push_host(
                    vs_off + vram_s_b,
                    &hsk.host_v_scales[qi].as_bytes()[vram_s_b..s_len],
                );
            }
        }
        cur = align64(vs_off + s_len);

        if k_idx_slices[l].addr != 0 && layout.qsa_idx_bytes_per_layer > 0 {
            batch.queue_slice(arena, k_idx_slices[l], cur, layout.qsa_idx_bytes_per_layer)?;
            cur = align64(cur + layout.qsa_idx_bytes_per_layer);
        }
    }

    if ple_is_real {
        batch.queue_slice(arena, ple_hist, cur, layout.ple_hist_bytes)?;
    }

    let payload = batch.finish()?;
    let mut hot_expert_sketch = Vec::new();
    model
        .residency
        .extract_hot_sketch(&mut hot_expert_sketch, SKETCH_TOP_K);
    Ok(StagedSnapshot {
        tokens: tokens.to_vec(),
        next_token,
        tok_hist: slot_tok_hist,
        layout,
        payload,
        aux_tail,
        hot_expert_sketch,
        lru_tick,
        allow_l3,
    })
}

/// Restores a [`PrefixSnapshot`] into `slot`'s GPU/host state (+ optional DFlash2 ring KV on slot `0`),
/// leaving all other active slots untouched.
pub(crate) fn restore_snapshot_slot(
    model: &mut LoadedModel,
    slot: usize,
    stage: &mut Option<PinnedHostBuffer>,
    snap: &PrefixSnapshot,
    dflash2_ctx: Option<(&mut DFlash2Runner, &mut VerifyWorkspace)>,
) -> Result<(), EngineError> {
    let layout = snap.layout;
    let max_xfer = layout
        .gdn_rec_bytes
        .max(layout.gdn_conv_bytes)
        .max(layout.qsa_k_bytes_per_layer)
        .max(layout.qsa_idx_bytes_per_layer)
        .max(layout.ple_hist_bytes);
    let stage_buf = ensure_stage_buf(stage, model, max_xfer)?;
    let buf = snap.state_bytes.as_slice();
    let mut cur = 0usize;

    if slot == 0 {
        model.reset_gdn_rec_pingpong();
    }
    let gdn_conv = model.gdn_conv_all_slot(slot);
    let gdn_rec = model.gdn_rec_all_slot(slot);
    let ple_hist = model.ple.real_conv_hist_slot(slot);
    let k_idx_slices: Vec<_> = (0..model.layers.len())
        .map(|l| model.layer_qsa_k_idx_slot(l, slot))
        .collect();

    if layout.gdn_conv_bytes > 0 {
        slice_h2d(
            &mut model.runtime,
            &mut model.state_arena,
            stage_buf,
            gdn_conv,
            &buf[cur..cur + layout.gdn_conv_bytes],
        )?;
    }
    cur = align64(cur + layout.gdn_conv_bytes);
    if layout.gdn_rec_bytes > 0 {
        slice_h2d(
            &mut model.runtime,
            &mut model.state_arena,
            stage_buf,
            gdn_rec,
            &buf[cur..cur + layout.gdn_rec_bytes],
        )?;
    }
    cur = align64(cur + layout.gdn_rec_bytes);

    let restore_to_host =
        model.host_sparse_kv_slot(slot).is_some() && snap.tokens.len() > model.qsa_vram_cap_tokens;
    let dims = kv_page_dims(model, layout, restore_to_host);
    let (_, page_k_b, _, vram_k_b, vram_s_b) = dims;
    let (ctx, max_ctx) = (model.runtime.context().clone(), model.max_ctx);
    if model.host_sparse_kv_slot(slot).is_some() {
        if restore_to_host {
            model.runtime.synchronize_active()?;
        }
        if let Some(hsk) = model.host_sparse_kv_slot_mut(slot) {
            if let Some(ref mut pool) = hsk.cold_pool {
                pool.reset();
            }
            if restore_to_host {
                hsk.ensure_host_backing_capacity(&ctx, None, snap.tokens.len())?;
            }
            hsk.migrated = restore_to_host;
            let cap = hsk
                .slot_caches
                .first()
                .map_or(0, HostSparseKvSlotCache::slot_cap);
            for sc in &mut hsk.slot_caches {
                sc.ensure_initialized(max_ctx, hsk.slot_cache_begin, cap);
                sc.reset();
            }
        }
    }

    let use_paged_vram = model.kv_pool.is_some();
    let page_table: Vec<i32> = if use_paged_vram {
        let vram_toks = snap.tokens.len().min(model.qsa_vram_cap_tokens);
        if let Some(pool) = model.kv_pool.as_mut() {
            pool.reset_slot(slot);
            if !restore_to_host && vram_toks > 0 {
                pool.pool.ensure_tokens(slot, vram_toks)?;
            }
        }
        if slot == 0 {
            model.kv_alloc.reset();
            if !restore_to_host && vram_toks > 0 {
                model.kv_alloc.ensure_tokens(vram_toks)?;
            }
        }
        if !restore_to_host && vram_toks > 0 {
            crate::flash_next::runtime_ops::sync_kv_page_table_slot(model, slot)?;
        }
        model.kv_page_table_host_slot(slot).to_vec()
    } else {
        Vec::new()
    };

    let (k_plan, s_plan) = make_kv_plans(&page_table, use_paged_vram, dims);
    for l in 0..model.layers.len() {
        if model.layers[l].is_gdn {
            continue;
        }
        let qi = model.layers[l].qsa_idx as usize;
        let (k_len, s_len) = (layout.qsa_k_bytes_per_layer, layout.qsa_s_bytes_per_layer);
        let (k_cur, v_off) = (cur, align64(cur + k_len));
        let kv = &mut model.kv_layers[qi];
        restore_kv_pair_vram(
            &mut model.runtime,
            stage_buf,
            &mut kv.k_pages,
            &mut kv.v_pages,
            buf,
            &k_plan,
            cur,
            v_off,
        )?;
        if k_len > vram_k_b {
            let hsk = model
                .host_sparse_kv_slot_mut(slot)
                .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
            if !hsk.is_nvme_streaming() {
                hsk.host_k_pages[qi].as_bytes_mut()[vram_k_b..k_len]
                    .copy_from_slice(&buf[cur + vram_k_b..cur + k_len]);
                hsk.host_v_pages[qi].as_bytes_mut()[vram_k_b..k_len]
                    .copy_from_slice(&buf[v_off + vram_k_b..v_off + k_len]);
            }
        }
        cur = align64(v_off + k_len);

        let vs_off = align64(cur + s_len);
        let kv = &mut model.kv_layers[qi];
        restore_kv_pair_vram(
            &mut model.runtime,
            stage_buf,
            &mut kv.k_scales,
            &mut kv.v_scales,
            buf,
            &s_plan,
            cur,
            vs_off,
        )?;
        if s_len > vram_s_b {
            let hsk = model
                .host_sparse_kv_slot_mut(slot)
                .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
            if let Some(ref mut pool) = hsk.cold_pool {
                pool.spill_layer_contiguous_pages(
                    qi,
                    vram_k_b / page_k_b,
                    (k_len - vram_k_b) / page_k_b,
                    &buf[k_cur + vram_k_b..k_cur + k_len],
                    &buf[v_off + vram_k_b..v_off + k_len],
                    &buf[cur + vram_s_b..cur + s_len],
                    &buf[vs_off + vram_s_b..vs_off + s_len],
                )?;
            } else {
                hsk.host_k_scales[qi].as_bytes_mut()[vram_s_b..s_len]
                    .copy_from_slice(&buf[cur + vram_s_b..cur + s_len]);
                hsk.host_v_scales[qi].as_bytes_mut()[vram_s_b..s_len]
                    .copy_from_slice(&buf[vs_off + vram_s_b..vs_off + s_len]);
            }
        }
        cur = align64(vs_off + s_len);

        let k_idx = k_idx_slices[l];
        if k_idx.addr != 0 {
            let copy_b = layout.qsa_idx_bytes_per_layer.min(k_idx.alloc.size);
            if copy_b > 0 {
                slice_h2d(
                    &mut model.runtime,
                    &mut model.state_arena,
                    stage_buf,
                    k_idx,
                    &buf[cur..cur + copy_b],
                )?;
            }
            if k_idx.alloc.size > copy_b {
                let slab = model.state_arena.slab_mut(k_idx.alloc.slab_idx)?;
                let list = model.runtime.compute()?;
                list.fill_zero_at(
                    slab,
                    k_idx.alloc.offset + k_idx.inner_off + copy_b,
                    k_idx.alloc.size - copy_b,
                    None,
                    &[],
                )?;
                list.synchronize()?;
            }
            if layout.qsa_idx_bytes_per_layer > 0 {
                cur = align64(cur + layout.qsa_idx_bytes_per_layer);
            }
        }
    }

    if layout.ple_hist_bytes > 0 && model.ple.is_real() {
        slice_h2d(
            &mut model.runtime,
            &mut model.state_arena,
            stage_buf,
            ple_hist,
            &buf[cur..cur + layout.ple_hist_bytes],
        )?;
    }

    model.set_tok_hist_slot(slot, snap.tok_hist);
    if !use_paged_vram {
        model.kv_alloc.reset();
        model
            .kv_alloc
            .ensure_tokens(snap.tokens.len().min(model.qsa_vram_cap_tokens))?;
    }
    model
        .residency
        .reset_prefill_window(snap.tokens.len() as u32);
    if model.enable_eplb
        && !snap.hot_expert_sketch.is_empty()
        && model
            .residency
            .seed_hot_sketch(&snap.hot_expert_sketch, SKETCH_TOP_K)
            > 0
    {
        apply_prompt_hot_fill(model, true, snap.tokens.len())?;
    }
    if let Some((df2, vws)) = dflash2_ctx {
        df2.reset_context();
        if let Some(aux) = snap.aux_tail.as_ref() {
            restore_dflash2_aux(model, stage_buf, df2, vws, aux)?;
        }
    }
    let aux_bytes = snap
        .aux_tail
        .as_ref()
        .map_or(0, |a| (a.data.len() * 2) as u64);
    model
        .step_tracker
        .record_kv_restore((snap.state_bytes.len() as u64) + aux_bytes);
    Ok(())
}

/// Captures the final `rows` (`<= 8`) aux hidden-state rows left in `vws.gpu.d_aux_hidden`.
pub(crate) fn capture_tail_aux(
    model: &mut LoadedModel,
    stage: &mut Option<PinnedHostBuffer>,
    vws: &VerifyWorkspace,
    dflash2: &DFlash2Runner,
    start_pos: usize,
    rows: usize,
) -> Result<Option<AuxTailSnapshot>, EngineError> {
    if rows == 0 || rows > MAX_VERIFY_M {
        return Ok(None);
    }
    let num_aux = dflash2.aux_layer_ids().len();
    let n_bytes = rows * num_aux * (model.config.hidden_size as usize) * 2;
    let stage_buf = ensure_stage_buf(stage, model, n_bytes)?;
    if !vws.copy_aux_hidden_d2h(model, stage_buf, n_bytes)? {
        return Ok(None);
    }
    Ok(Some(AuxTailSnapshot {
        data: Arc::from(bytemuck::cast_slice::<u8, u16>(
            &stage_buf.as_bytes()[..n_bytes],
        )),
        start_pos: start_pos as i32,
        rows: rows as u32,
        num_aux_layers: num_aux as u32,
    }))
}

/// Replays saved `AuxTailSnapshot` rows into `dflash2` in `MAX_VERIFY_M` (`<= 8`) chunks.
pub(crate) fn restore_dflash2_aux(
    model: &mut LoadedModel,
    stage: &mut PinnedHostBuffer,
    dflash2: &mut DFlash2Runner,
    vws: &mut VerifyWorkspace,
    aux: &AuxTailSnapshot,
) -> Result<(), EngineError> {
    let rows = aux.rows as usize;
    let aux_ids = dflash2.aux_layer_ids();
    let row_elems = (aux.num_aux_layers as usize) * (model.config.hidden_size as usize);
    if rows == 0
        || aux.start_pos < 0
        || aux.num_aux_layers as usize != aux_ids.len()
        || row_elems == 0
        || aux.data.len() != rows * row_elems
    {
        return Ok(());
    }
    vws.ensure_allocated(model, &aux_ids)?;
    for off in (0..rows).step_by(MAX_VERIFY_M) {
        let cm = (rows - off).min(MAX_VERIFY_M);
        stage.write_bytes(bytemuck::cast_slice(
            &aux.data[off * row_elems..(off + cm) * row_elems],
        ))?;
        vws.restore_aux_hidden_chunk(
            model,
            stage,
            dflash2,
            cm * row_elems * 2,
            cm,
            (aux.start_pos as usize) + off,
        )?;
    }
    Ok(())
}

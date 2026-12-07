//! Device/host state layout and snapshot capture (D2H) covering GDN conv/rec,
//! QSA KV + indexer cache, Real/Synth PLE history, and TinyLFU expert sketches.

use xedeek_core::quant::kv_q4::KvQ4G32Spec;
use xedeek_l0::{DeviceArena, DeviceBuffer, L0Runtime, PinnedHostBuffer};

use super::types::{
    compute_state_layout, AuxTailSnapshot, PrefixSnapshot, StagedPayload, StagedSnapshot,
    SKETCH_TOP_K,
};
use crate::flash_next::model_types::{align64, DevSlice, LoadedModel};
use crate::flash_next::prep::kv_paged::KV_PAGE_TOKENS;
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
            // Pre-size large models with KV headroom so Turn 1 never re-pins `stage_buf`.
            (capped + LARGE_STAGE_HEADROOM_BYTES).min(STAGE_CAP_BYTES)
        } else {
            capped
        };
        // Drain active compute & copy lists before dropping any previously pinned buffer.
        model.runtime.synchronize_active()?;
        *stage = Some(model.runtime.alloc_pinned_aligned(alloc_bytes)?);
    }
    Ok(stage.as_mut().expect("stage buffer initialized"))
}

pub(crate) fn slice_h2d(
    rt: &mut L0Runtime,
    arena: &mut DeviceArena,
    st: &mut PinnedHostBuffer,
    dst: DevSlice,
    src: &[u8],
) -> Result<(), EngineError> {
    let cap = st.len();
    for (off, chunk) in src.chunks(cap).enumerate() {
        st.write_bytes(chunk)?;
        let list = rt.compute()?;
        dst.offset_bytes(off * cap)
            .copy_h2d(arena, list, st, 0, chunk.len(), None, &[])?;
        list.synchronize()?;
    }
    Ok(())
}

pub(crate) fn buf_h2d(
    rt: &mut L0Runtime,
    st: &mut PinnedHostBuffer,
    dst: &mut DeviceBuffer,
    src: &[u8],
) -> Result<(), EngineError> {
    let cap = st.len();
    for (i, chunk) in src.chunks(cap).enumerate() {
        st.write_bytes(chunk)?;
        let list = rt.compute()?;
        list.copy_h2d_at(dst, i * cap, st, 0, chunk.len(), None, &[])?;
        list.synchronize()?;
    }
    Ok(())
}

pub(crate) fn kv_page_strides(model: &LoadedModel) -> (usize, usize) {
    let n_kvh = model.config.num_key_value_heads as usize;
    let hd = model.config.head_dim as usize;
    let data_ht = KvQ4G32Spec::data_bytes_per_head_token(model.kv_quant, hd);
    let scale_ht = KvQ4G32Spec::scale_halves_per_head_token(model.kv_quant, hd);
    (
        n_kvh * KV_PAGE_TOKENS * data_ht,
        n_kvh * KV_PAGE_TOKENS * scale_ht * 2,
    )
}

struct D2hBatch {
    total_bytes: usize,
    stage_off: usize,
    regions: Vec<(usize, usize, usize)>,
    host_copies: Vec<(usize, Vec<u8>)>,
    overflow: Option<Vec<u8>>,
}

impl D2hBatch {
    fn new(total_bytes: usize) -> Self {
        Self {
            total_bytes,
            stage_off: 0,
            regions: Vec::with_capacity(80),
            host_copies: Vec::new(),
            overflow: None,
        }
    }

    fn flush_stage(
        &mut self,
        rt: &mut L0Runtime,
        st: &PinnedHostBuffer,
    ) -> Result<(), EngineError> {
        if self.regions.is_empty() {
            return Ok(());
        }
        rt.copy()?.synchronize()?;
        let dst = self
            .overflow
            .get_or_insert_with(|| vec![0u8; self.total_bytes]);
        let src = st.as_bytes();
        for (buf_off, st_off, len) in self.regions.drain(..) {
            dst[buf_off..buf_off + len].copy_from_slice(&src[st_off..st_off + len]);
        }
        self.stage_off = 0;
        Ok(())
    }

    fn queue_d2h(
        &mut self,
        rt: &mut L0Runtime,
        st: &mut PinnedHostBuffer,
        buf_off: usize,
        len: usize,
        mut append: impl FnMut(
            &mut xedeek_l0::ImmediateList,
            &mut PinnedHostBuffer,
            usize,
            usize,
            usize,
        ) -> xedeek_l0::L0Result<()>,
    ) -> Result<(), EngineError> {
        let cap = st.len();
        let mut done = 0usize;
        while done < len {
            let take = (len - done).min(cap);
            if self.stage_off + take > cap {
                self.flush_stage(rt, st)?;
            }
            let st_off = self.stage_off;
            append(rt.copy()?, st, st_off, done, take)?;
            self.regions.push((buf_off + done, st_off, take));
            self.stage_off = align64(st_off + take);
            done += take;
        }
        Ok(())
    }

    fn queue_slice(
        &mut self,
        rt: &mut L0Runtime,
        arena: &DeviceArena,
        st: &mut PinnedHostBuffer,
        src: DevSlice,
        buf_off: usize,
        len: usize,
    ) -> Result<(), EngineError> {
        self.queue_d2h(rt, st, buf_off, len, |l, s, so, d, t| {
            src.offset_bytes(d).copy_d2h(arena, l, s, so, t, None, &[])
        })
    }

    fn queue_buf(
        &mut self,
        rt: &mut L0Runtime,
        st: &mut PinnedHostBuffer,
        src: &DeviceBuffer,
        buf_off: usize,
        len: usize,
    ) -> Result<(), EngineError> {
        self.queue_d2h(rt, st, buf_off, len, |l, s, so, d, t| {
            l.copy_d2h_at(s, so, src, d, t, None, &[])
        })
    }

    fn queue_buf_at(
        &mut self,
        rt: &mut L0Runtime,
        st: &mut PinnedHostBuffer,
        src: &DeviceBuffer,
        dev_off: usize,
        buf_off: usize,
        len: usize,
    ) -> Result<(), EngineError> {
        self.queue_d2h(rt, st, buf_off, len, |l, s, so, d, t| {
            l.copy_d2h_at(s, so, src, dev_off + d, t, None, &[])
        })
    }

    fn push_host(&mut self, buf_off: usize, data: &[u8]) {
        if let Some(dst) = self.overflow.as_mut() {
            dst[buf_off..buf_off + data.len()].copy_from_slice(data);
        } else {
            self.host_copies.push((buf_off, data.to_vec()));
        }
    }

    fn finish(
        self,
        rt: &mut L0Runtime,
        st: &PinnedHostBuffer,
    ) -> Result<StagedPayload, EngineError> {
        if !self.regions.is_empty() {
            rt.copy()?.synchronize()?;
        }
        if let Some(mut buf) = self.overflow {
            let src = st.as_bytes();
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

/// Captures GPU state of slot `0` into `stage` via a single batched BCS D2H `synchronize()`.
pub(crate) fn stage_snapshot_d2h(
    model: &mut LoadedModel,
    stage: &mut Option<PinnedHostBuffer>,
    tokens: &[i32],
    next_token: Option<i32>,
    aux_tail: Option<AuxTailSnapshot>,
    lru_tick: u64,
    allow_l3: bool,
) -> Result<StagedSnapshot, EngineError> {
    stage_snapshot_d2h_slot(
        model, 0, stage, tokens, next_token, aux_tail, lru_tick, allow_l3,
    )
}

/// Captures GPU state of `slot` into `stage` via a single batched BCS D2H `synchronize()`.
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
    let vram_pages = model
        .qsa_vram_cap_tokens
        .div_ceil(KV_PAGE_TOKENS)
        .min(layout.qsa_num_pages);
    let (page_k_b, page_s_b) = kv_page_strides(model);
    let migrated = model.host_sparse_kv_slot(slot).is_some_and(|h| h.migrated);
    let (vram_k_b, vram_s_b) = if migrated {
        (0, 0)
    } else {
        (vram_pages * page_k_b, vram_pages * page_s_b)
    };
    let use_paged_vram = model.kv_pool.is_some();
    let page_table: Vec<i32> = if use_paged_vram && !migrated {
        model.kv_page_table_host_slot(slot).to_vec()
    } else {
        Vec::new()
    };

    let mut d2h_bytes = align64(layout.gdn_conv_bytes) + align64(layout.gdn_rec_bytes);
    for (l, dl) in model.layers.iter().enumerate() {
        if dl.is_gdn {
            continue;
        }
        if vram_k_b > 0 {
            d2h_bytes += 2 * align64(vram_k_b);
        }
        if vram_s_b > 0 {
            d2h_bytes += 2 * align64(vram_s_b);
        }
        let k_idx = model.layer_qsa_k_idx_slot(l, slot);
        if k_idx.addr != 0 && layout.qsa_idx_bytes_per_layer > 0 {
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
    let n_layers = model.layers.len();
    let k_idx_slices: Vec<DevSlice> = (0..n_layers)
        .map(|l| model.layer_qsa_k_idx_slot(l, slot))
        .collect();

    let mut batch = D2hBatch::new(layout.total_bytes);
    let arena = &model.state_arena;
    let mut cur = 0usize;
    if layout.gdn_conv_bytes > 0 {
        batch.queue_slice(
            &mut model.runtime,
            arena,
            stage_buf,
            gdn_conv,
            cur,
            layout.gdn_conv_bytes,
        )?;
    }
    cur = align64(cur + layout.gdn_conv_bytes);
    if layout.gdn_rec_bytes > 0 {
        batch.queue_slice(
            &mut model.runtime,
            arena,
            stage_buf,
            gdn_rec,
            cur,
            layout.gdn_rec_bytes,
        )?;
    }
    cur = align64(cur + layout.gdn_rec_bytes);

    let mut hsk_opt = if slot == 0 {
        model.host_sparse_kv.as_mut()
    } else {
        model
            .extra_host_sparse_kv
            .get_mut(slot - 1)
            .and_then(Option::as_mut)
    };
    let host_pages = layout
        .qsa_num_pages
        .saturating_sub(if migrated { 0 } else { vram_pages });
    let host_start_page = if migrated { 0 } else { vram_pages };
    for (l, dl) in model.layers.iter().enumerate() {
        if dl.is_gdn {
            continue;
        }
        let qi = dl.qsa_idx as usize;
        let (k_len, s_len) = (layout.qsa_k_bytes_per_layer, layout.qsa_s_bytes_per_layer);
        let v_off = align64(cur + k_len);
        type StreamedHostKv = (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>);
        let mut streamed_host_kv: Option<StreamedHostKv> = None;
        if (k_len > vram_k_b || s_len > vram_s_b)
            && hsk_opt
                .as_deref()
                .is_some_and(crate::flash_next::model_types::QsaHostSparseKv::is_nvme_streaming)
        {
            let hsk = hsk_opt
                .as_deref_mut()
                .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
            let hk_len = host_pages * page_k_b;
            let hs_len = host_pages * page_s_b;
            let mut dk = vec![0u8; hk_len];
            let mut dv = vec![0u8; hk_len];
            let mut dks = vec![0u8; hs_len];
            let mut dvs = vec![0u8; hs_len];
            hsk.read_logical_kv_pages(
                qi,
                host_start_page,
                host_pages,
                &mut dk,
                &mut dv,
                &mut dks,
                &mut dvs,
            )?;
            streamed_host_kv = Some((dk, dv, dks, dvs));
        }
        if vram_k_b > 0 {
            let kv = &model.kv_layers[qi];
            if use_paged_vram {
                for (lp, &phys_i32) in page_table.iter().take(vram_pages).enumerate() {
                    let phys = usize::try_from(phys_i32)
                        .map_err(|_| EngineError::InvalidKvPlan("negative physical KV page id"))?;
                    batch.queue_buf_at(
                        &mut model.runtime,
                        stage_buf,
                        &kv.k_pages,
                        phys * page_k_b,
                        cur + lp * page_k_b,
                        page_k_b,
                    )?;
                    batch.queue_buf_at(
                        &mut model.runtime,
                        stage_buf,
                        &kv.v_pages,
                        phys * page_k_b,
                        v_off + lp * page_k_b,
                        page_k_b,
                    )?;
                }
            } else {
                batch.queue_buf(&mut model.runtime, stage_buf, &kv.k_pages, cur, vram_k_b)?;
                batch.queue_buf(&mut model.runtime, stage_buf, &kv.v_pages, v_off, vram_k_b)?;
            }
        }
        if k_len > vram_k_b {
            if let Some((ref dk, ref dv, _, _)) = streamed_host_kv {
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
        if vram_s_b > 0 {
            let kv = &model.kv_layers[qi];
            if use_paged_vram {
                for (lp, &phys_i32) in page_table.iter().take(vram_pages).enumerate() {
                    let phys = usize::try_from(phys_i32)
                        .map_err(|_| EngineError::InvalidKvPlan("negative physical KV page id"))?;
                    batch.queue_buf_at(
                        &mut model.runtime,
                        stage_buf,
                        &kv.k_scales,
                        phys * page_s_b,
                        cur + lp * page_s_b,
                        page_s_b,
                    )?;
                    batch.queue_buf_at(
                        &mut model.runtime,
                        stage_buf,
                        &kv.v_scales,
                        phys * page_s_b,
                        vs_off + lp * page_s_b,
                        page_s_b,
                    )?;
                }
            } else {
                batch.queue_buf(&mut model.runtime, stage_buf, &kv.k_scales, cur, vram_s_b)?;
                batch.queue_buf(
                    &mut model.runtime,
                    stage_buf,
                    &kv.v_scales,
                    vs_off,
                    vram_s_b,
                )?;
            }
        }
        if s_len > vram_s_b {
            if let Some((_, _, ref dks, ref dvs)) = streamed_host_kv {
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
            batch.queue_slice(
                &mut model.runtime,
                arena,
                stage_buf,
                k_idx_slices[l],
                cur,
                layout.qsa_idx_bytes_per_layer,
            )?;
            cur = align64(cur + layout.qsa_idx_bytes_per_layer);
        }
    }

    if layout.ple_hist_bytes > 0 && model.ple.is_real() {
        batch.queue_slice(
            &mut model.runtime,
            arena,
            stage_buf,
            ple_hist,
            cur,
            layout.ple_hist_bytes,
        )?;
    }

    let payload = batch.finish(&mut model.runtime, stage_buf)?;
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

/// Captures full Target (+ optional DFlash2 tail aux) state of `slot` into a [`PrefixSnapshot`].
pub(crate) fn capture_snapshot_slot(
    model: &mut LoadedModel,
    slot: usize,
    stage: &mut Option<PinnedHostBuffer>,
    tokens: &[i32],
    next_token: Option<i32>,
    aux_tail: Option<AuxTailSnapshot>,
    lru_tick: u64,
    allow_l3: bool,
) -> Result<PrefixSnapshot, EngineError> {
    let staged = stage_snapshot_d2h_slot(
        model, slot, stage, tokens, next_token, aux_tail, lru_tick, allow_l3,
    )?;
    Ok(staged.into_snapshot(stage.as_ref()))
}

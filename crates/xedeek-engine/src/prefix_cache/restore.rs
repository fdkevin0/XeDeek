//! State restoration (H2D) and DFlash2 auxiliary hidden-state tail capture/replay.

use std::sync::Arc;

use xedeek_l0::PinnedHostBuffer;

use super::snapshot::{buf_h2d, ensure_stage_buf, kv_page_strides, slice_h2d};
use super::types::{AuxTailSnapshot, PrefixSnapshot, SKETCH_TOP_K};
use crate::dflash2::DFlash2Runner;
use crate::flash_next::loader::experts::apply_prompt_hot_fill;
use crate::flash_next::model_types::{align64, LoadedModel};
use crate::flash_next::prep::budget::MAX_VERIFY_M;
use crate::flash_next::prep::kv_paged::KV_PAGE_TOKENS;
use crate::flash_next::verify::VerifyWorkspace;
use crate::EngineError;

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
    let buf = &snap.state_bytes;
    let mut cur = 0usize;

    if slot == 0 {
        model.reset_gdn_rec_pingpong();
    }
    let gdn_conv = model.gdn_conv_all_slot(slot);
    let gdn_rec = model.gdn_rec_all_slot(slot);
    let ple_hist = model.ple.real_conv_hist_slot(slot);
    let n_layers = model.layers.len();
    let k_idx_slices: Vec<_> = (0..n_layers)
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
    let vram_pages = model
        .qsa_vram_cap_tokens
        .div_ceil(KV_PAGE_TOKENS)
        .min(layout.qsa_num_pages);
    let (page_k_b, page_s_b) = kv_page_strides(model);
    let (vram_k_b, vram_s_b) = if restore_to_host {
        (0, 0)
    } else {
        (vram_pages * page_k_b, vram_pages * page_s_b)
    };
    let ctx = model.runtime.context().clone();
    let max_ctx = model.max_ctx;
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
            let cap = hsk.slot_caches.first().map_or(
                0,
                super::super::flash_next::prep::sparse_slot_cache::HostSparseKvSlotCache::slot_cap,
            );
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

    for (l, dl) in model.layers.iter().enumerate() {
        if dl.is_gdn {
            continue;
        }
        let qi = dl.qsa_idx as usize;
        let (k_len, s_len) = (layout.qsa_k_bytes_per_layer, layout.qsa_s_bytes_per_layer);
        let v_off = align64(cur + k_len);
        if vram_k_b > 0 {
            let kv = &mut model.kv_layers[qi];
            if use_paged_vram {
                for (lp, &phys_i32) in page_table.iter().take(vram_pages).enumerate() {
                    let phys = usize::try_from(phys_i32)
                        .map_err(|_| EngineError::InvalidKvPlan("negative physical KV page id"))?;
                    buf_h2d_at(
                        &mut model.runtime,
                        stage_buf,
                        &mut kv.k_pages,
                        phys * page_k_b,
                        &buf[cur + lp * page_k_b..cur + (lp + 1) * page_k_b],
                    )?;
                    buf_h2d_at(
                        &mut model.runtime,
                        stage_buf,
                        &mut kv.v_pages,
                        phys * page_k_b,
                        &buf[v_off + lp * page_k_b..v_off + (lp + 1) * page_k_b],
                    )?;
                }
            } else {
                buf_h2d(
                    &mut model.runtime,
                    stage_buf,
                    &mut kv.k_pages,
                    &buf[cur..cur + vram_k_b],
                )?;
                buf_h2d(
                    &mut model.runtime,
                    stage_buf,
                    &mut kv.v_pages,
                    &buf[v_off..v_off + vram_k_b],
                )?;
            }
        }
        let k_cur = cur;
        if k_len > vram_k_b {
            let hsk = if slot == 0 {
                model.host_sparse_kv.as_mut()
            } else {
                model
                    .extra_host_sparse_kv
                    .get_mut(slot - 1)
                    .and_then(Option::as_mut)
            }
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
        if vram_s_b > 0 {
            let kv = &mut model.kv_layers[qi];
            if use_paged_vram {
                for (lp, &phys_i32) in page_table.iter().take(vram_pages).enumerate() {
                    let phys = usize::try_from(phys_i32)
                        .map_err(|_| EngineError::InvalidKvPlan("negative physical KV page id"))?;
                    buf_h2d_at(
                        &mut model.runtime,
                        stage_buf,
                        &mut kv.k_scales,
                        phys * page_s_b,
                        &buf[cur + lp * page_s_b..cur + (lp + 1) * page_s_b],
                    )?;
                    buf_h2d_at(
                        &mut model.runtime,
                        stage_buf,
                        &mut kv.v_scales,
                        phys * page_s_b,
                        &buf[vs_off + lp * page_s_b..vs_off + (lp + 1) * page_s_b],
                    )?;
                }
            } else {
                buf_h2d(
                    &mut model.runtime,
                    stage_buf,
                    &mut kv.k_scales,
                    &buf[cur..cur + vram_s_b],
                )?;
                buf_h2d(
                    &mut model.runtime,
                    stage_buf,
                    &mut kv.v_scales,
                    &buf[vs_off..vs_off + vram_s_b],
                )?;
            }
        }
        if s_len > vram_s_b {
            let hsk = if slot == 0 {
                model.host_sparse_kv.as_mut()
            } else {
                model
                    .extra_host_sparse_kv
                    .get_mut(slot - 1)
                    .and_then(Option::as_mut)
            }
            .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
            if let Some(ref mut pool) = hsk.cold_pool {
                let start_page = vram_k_b / page_k_b;
                let num_pages = (k_len - vram_k_b) / page_k_b;
                pool.spill_layer_contiguous_pages(
                    qi,
                    start_page,
                    num_pages,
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
    if model.enable_eplb && !snap.hot_expert_sketch.is_empty() {
        let cold = model
            .residency
            .seed_hot_sketch(&snap.hot_expert_sketch, SKETCH_TOP_K);
        if cold > 0 {
            apply_prompt_hot_fill(model, true, snap.tokens.len())?;
        }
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

fn buf_h2d_at(
    rt: &mut xedeek_l0::L0Runtime,
    st: &mut PinnedHostBuffer,
    dst: &mut xedeek_l0::DeviceBuffer,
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
        let bytes = cm * row_elems * 2;
        stage.write_bytes(bytemuck::cast_slice(
            &aux.data[off * row_elems..(off + cm) * row_elems],
        ))?;
        vws.restore_aux_hidden_chunk(
            model,
            stage,
            dflash2,
            bytes,
            cm,
            (aux.start_pos as usize) + off,
        )?;
    }
    Ok(())
}

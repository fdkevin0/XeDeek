//! Shared device execution primitives used by both `M=1` decode and chunked prefill.

use xedeek_core::quant::kv_q4::KvQ4G32Spec;
use xedeek_l0::{DeviceBuffer, PinnedHostBuffer};

use crate::flash_next::kernels::{dhc_4stream_rmsnorm_inject_post, dhc_gated_mix, dhc_silu_pad};
use crate::flash_next::model_config_types::OP_TAG_DHC;
use crate::flash_next::model_types::{
    DevSlice, DynamicHcDeviceWeights, LoadedModel, QsaHostSparseKv, QsaLayerKvBuffers,
};
use crate::flash_next::prep::kv_paged::KV_PAGE_TOKENS;
use crate::EngineError;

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
        .ok_or(EngineError::InvalidKvPlan("KV page capacity exhausted"))?;
    if end_pos > max_ctx {
        return Err(EngineError::InvalidKvPlan("KV page capacity exhausted"));
    }
    if !has_host_sparse {
        return Ok(KvBackingAction::EnsureVram { end_pos });
    }
    if migrated {
        return Ok(KvBackingAction::UseHost);
    }
    if end_pos <= vram_cap_tokens {
        return Ok(KvBackingAction::EnsureVram { end_pos });
    }
    let copy_tokens = pos_start.max(allocated_vram_tokens).min(vram_cap_tokens);
    Ok(KvBackingAction::MigrateVramToHost { copy_tokens })
}

/// Uploads any newly allocated physical page IDs for `slot` into its device page table.
///
/// Writes into the slot's dedicated pinned mirror at `[synced * 4 .. pt.len() * 4]` and enqueues
/// an async in-order `compute()` H2D copy (no `list.synchronize()?` stall): subsequent appends
/// write to disjoint offsets, other slots use separate staging buffers, and `reset_slot_state` /
/// `reset_states` synchronize `compute()` before resetting `synced_pages`.
pub(crate) fn sync_kv_page_table_slot(
    model: &mut LoadedModel,
    slot: usize,
) -> Result<(), EngineError> {
    let Some(pool) = model.kv_pool.as_mut() else {
        return Ok(());
    };
    let pt = pool.pool.page_table(slot);
    let synced = pool.synced_pages.get(slot).copied().unwrap_or(0);
    if pt.len() <= synced {
        if let Some(s) = pool.synced_pages.get_mut(slot) {
            *s = pt.len();
        }
        return Ok(());
    }
    let delta = &pt[synced..];
    let byte_off = synced * 4;
    let bytes: &[u8] = bytemuck::cast_slice(delta);
    let stage = pool
        .h_pt_stage
        .get_mut(slot)
        .ok_or(EngineError::InvalidKvPlan(
            "KV page table staging slot out of range",
        ))?;
    let end_off = byte_off
        .checked_add(bytes.len())
        .filter(|&end| end <= stage.len())
        .ok_or(EngineError::InvalidKvPlan("KV page table staging overflow"))?;
    stage.as_bytes_mut()[byte_off..end_off].copy_from_slice(bytes);
    let list = model.runtime.compute()?;
    let dst = if slot == 0 {
        &mut model.d_kv_page_table
    } else {
        &mut model.extra_kv_page_tables[slot - 1]
    };
    list.copy_h2d_at(dst, byte_off, stage, byte_off, bytes.len(), None, &[])?;
    pool.synced_pages[slot] = pt.len();
    Ok(())
}

/// Ensures KV backing storage covers `[pos_start..pos_start + m)` for `slot`, triggering one-time
/// VRAM->Host migration when crossing `qsa_vram_cap_tokens`.
pub(crate) fn ensure_kv_backing_for_range_slot(
    model: &mut LoadedModel,
    slot: usize,
    pos_start: usize,
    m: usize,
) -> Result<(), EngineError> {
    let has_hsk = model.host_sparse_kv_slot(slot).is_some();
    let migrated = model.host_sparse_kv_slot(slot).is_some_and(|h| h.migrated);
    let allocated = model.kv_allocated_tokens_slot(slot);
    let action = plan_kv_backing_action(
        model.max_ctx,
        model.qsa_vram_cap_tokens,
        has_hsk,
        migrated,
        allocated,
        pos_start,
        m,
    )?;
    match action {
        KvBackingAction::EnsureVram { end_pos } => {
            if let Some(pool) = model.kv_pool.as_mut() {
                pool.pool.ensure_tokens(slot, end_pos)?;
                if slot == 0 {
                    let _ = model.kv_alloc.ensure_tokens(end_pos);
                }
                sync_kv_page_table_slot(model, slot)?;
            } else {
                model.kv_alloc.ensure_tokens(end_pos)?;
            }
            Ok(())
        }
        KvBackingAction::MigrateVramToHost { copy_tokens } => {
            migrate_vram_kv_to_host_slot(model, slot, copy_tokens, pos_start + m)
        }
        KvBackingAction::UseHost => {
            let needed = pos_start + m;
            let need_alloc = model.host_sparse_kv_slot(slot).is_some_and(|h| {
                h.host_k_pages.is_empty() || (!h.is_nvme_streaming() && needed > h.host_cap_tokens)
            });
            let need_cold_sync = model
                .host_sparse_kv_slot(slot)
                .and_then(|h| h.cold_pool.as_ref())
                .is_some_and(|p| p.needs_sync_before_write(pos_start, m));
            if need_alloc || need_cold_sync {
                let ctx = model.runtime.context().clone();
                model.runtime.synchronize_active()?;
                if let Some(hsk) = model.host_sparse_kv_slot_mut(slot) {
                    if need_alloc {
                        hsk.ensure_host_backing_capacity(&ctx, None, needed)?;
                    }
                }
            }
            if let Some(hsk) = model.host_sparse_kv_slot_mut(slot) {
                if hsk.is_nvme_streaming() {
                    hsk.prepare_cold_write_range(pos_start, m)?;
                }
            }
            Ok(())
        }
    }
}

/// Ensures KV backing storage covers `[pos_start..pos_start + m)` for slot `0`.
pub(crate) fn ensure_kv_backing_for_range(
    model: &mut LoadedModel,
    pos_start: usize,
    m: usize,
) -> Result<(), EngineError> {
    ensure_kv_backing_for_range_slot(model, 0, pos_start, m)
}

/// Copies all currently populated VRAM KV pages `[0..allocated_pages)` of `slot` to pinned host KV
/// and marks `hsk.migrated = true`.
pub(crate) fn migrate_vram_kv_to_host_slot(
    model: &mut LoadedModel,
    slot: usize,
    existing_tokens: usize,
    needed_tokens: usize,
) -> Result<(), EngineError> {
    if model.host_sparse_kv_slot(slot).is_none_or(|h| h.migrated) {
        return Ok(());
    }
    let n_tok = existing_tokens.min(model.qsa_vram_cap_tokens);
    let mut is_identity = false;
    let ctx = model.runtime.context().clone();
    model.runtime.synchronize_active()?;
    if let Some(hsk) = model.host_sparse_kv_slot_mut(slot) {
        hsk.ensure_host_backing_capacity(&ctx, None, needed_tokens.max(n_tok))?;
    } else {
        return Err(EngineError::Runtime("missing host_sparse_kv".into()));
    }
    if n_tok > 0 {
        if let Some(pool) = model.kv_pool.as_mut() {
            pool.pool.ensure_tokens(slot, n_tok)?;
            sync_kv_page_table_slot(model, slot)?;
        } else {
            model.kv_alloc.ensure_tokens(n_tok)?;
        }
        let n_pages = n_tok.div_ceil(KV_PAGE_TOKENS);
        let n_kvh = model.config.num_key_value_heads as usize;
        let hd = model.config.head_dim as usize;
        let data_ht = KvQ4G32Spec::data_bytes_per_head_token(model.kv_quant, hd);
        let scale_ht = KvQ4G32Spec::scale_halves_per_head_token(model.kv_quant, hd);
        let page_k_b = n_kvh * KV_PAGE_TOKENS * data_ht;
        let page_s_b = n_kvh * KV_PAGE_TOKENS * scale_ht * 2;
        let page_table: Vec<i32> = model.kv_page_table_host_slot(slot).to_vec();
        is_identity = model.kv_pool.is_none()
            && page_table.len() >= n_pages
            && page_table[..n_pages]
                .iter()
                .enumerate()
                .all(|(logical, &phys)| phys >= 0 && (phys as usize) == logical);

        let is_nvme_streaming = model
            .host_sparse_kv_slot(slot)
            .is_some_and(super::model_types::QsaHostSparseKv::is_nvme_streaming);
        let runtime = &mut model.runtime;
        let kv_layers = &model.kv_layers;
        let hsk = if slot == 0 {
            model.host_sparse_kv.as_mut()
        } else {
            model
                .extra_host_sparse_kv
                .get_mut(slot - 1)
                .and_then(Option::as_mut)
        }
        .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
        let list = runtime.compute()?;

        if is_nvme_streaming {
            let win_pages = hsk.cold_pool.as_ref().map_or(
                n_pages,
                super::prep::qsa_cold_pool::QsaColdBlockPool::window_pages,
            );
            for (qi, kv) in kv_layers.iter().enumerate() {
                let mut p_off = 0usize;
                while p_off < n_pages {
                    let chunk = (n_pages - p_off).min(win_pages);
                    if is_identity {
                        let k_bytes = chunk * page_k_b;
                        let s_bytes = chunk * page_s_b;
                        list.copy_d2h_at(
                            &mut hsk.host_k_pages[qi],
                            0,
                            &kv.k_pages,
                            p_off * page_k_b,
                            k_bytes,
                            None,
                            &[],
                        )?;
                        list.copy_d2h_at(
                            &mut hsk.host_v_pages[qi],
                            0,
                            &kv.v_pages,
                            p_off * page_k_b,
                            k_bytes,
                            None,
                            &[],
                        )?;
                        list.copy_d2h_at(
                            &mut hsk.host_k_scales[qi],
                            0,
                            &kv.k_scales,
                            p_off * page_s_b,
                            s_bytes,
                            None,
                            &[],
                        )?;
                        list.copy_d2h_at(
                            &mut hsk.host_v_scales[qi],
                            0,
                            &kv.v_scales,
                            p_off * page_s_b,
                            s_bytes,
                            None,
                            &[],
                        )?;
                    } else {
                        for (c, &phys_i32) in page_table[p_off..p_off + chunk].iter().enumerate() {
                            let phys = usize::try_from(phys_i32).map_err(|_| {
                                EngineError::InvalidKvPlan("negative physical KV page id")
                            })?;
                            list.copy_d2h_at(
                                &mut hsk.host_k_pages[qi],
                                c * page_k_b,
                                &kv.k_pages,
                                phys * page_k_b,
                                page_k_b,
                                None,
                                &[],
                            )?;
                            list.copy_d2h_at(
                                &mut hsk.host_v_pages[qi],
                                c * page_k_b,
                                &kv.v_pages,
                                phys * page_k_b,
                                page_k_b,
                                None,
                                &[],
                            )?;
                            list.copy_d2h_at(
                                &mut hsk.host_k_scales[qi],
                                c * page_s_b,
                                &kv.k_scales,
                                phys * page_s_b,
                                page_s_b,
                                None,
                                &[],
                            )?;
                            list.copy_d2h_at(
                                &mut hsk.host_v_scales[qi],
                                c * page_s_b,
                                &kv.v_scales,
                                phys * page_s_b,
                                page_s_b,
                                None,
                                &[],
                            )?;
                        }
                    }
                    list.synchronize()?;
                    if let Some(ref mut pool) = hsk.cold_pool {
                        pool.spill_layer_contiguous_pages(
                            qi,
                            p_off,
                            chunk,
                            &hsk.host_k_pages[qi].as_bytes()[..chunk * page_k_b],
                            &hsk.host_v_pages[qi].as_bytes()[..chunk * page_k_b],
                            &hsk.host_k_scales[qi].as_bytes()[..chunk * page_s_b],
                            &hsk.host_v_scales[qi].as_bytes()[..chunk * page_s_b],
                        )?;
                    }
                    p_off += chunk;
                }
            }
        } else {
            for (qi, kv) in kv_layers.iter().enumerate() {
                if is_identity {
                    let k_bytes = n_pages * page_k_b;
                    let s_bytes = n_pages * page_s_b;
                    list.copy_d2h_at(
                        &mut hsk.host_k_pages[qi],
                        0,
                        &kv.k_pages,
                        0,
                        k_bytes,
                        None,
                        &[],
                    )?;
                    list.copy_d2h_at(
                        &mut hsk.host_v_pages[qi],
                        0,
                        &kv.v_pages,
                        0,
                        k_bytes,
                        None,
                        &[],
                    )?;
                    list.copy_d2h_at(
                        &mut hsk.host_k_scales[qi],
                        0,
                        &kv.k_scales,
                        0,
                        s_bytes,
                        None,
                        &[],
                    )?;
                    list.copy_d2h_at(
                        &mut hsk.host_v_scales[qi],
                        0,
                        &kv.v_scales,
                        0,
                        s_bytes,
                        None,
                        &[],
                    )?;
                } else {
                    for (lpage, &phys_i32) in page_table.iter().take(n_pages).enumerate() {
                        let phys = usize::try_from(phys_i32).map_err(|_| {
                            EngineError::InvalidKvPlan("negative physical KV page id")
                        })?;
                        let dst_k = lpage * page_k_b;
                        let src_k = phys * page_k_b;
                        let dst_s = lpage * page_s_b;
                        let src_s = phys * page_s_b;
                        list.copy_d2h_at(
                            &mut hsk.host_k_pages[qi],
                            dst_k,
                            &kv.k_pages,
                            src_k,
                            page_k_b,
                            None,
                            &[],
                        )?;
                        list.copy_d2h_at(
                            &mut hsk.host_v_pages[qi],
                            dst_k,
                            &kv.v_pages,
                            src_k,
                            page_k_b,
                            None,
                            &[],
                        )?;
                        list.copy_d2h_at(
                            &mut hsk.host_k_scales[qi],
                            dst_s,
                            &kv.k_scales,
                            src_s,
                            page_s_b,
                            None,
                            &[],
                        )?;
                        list.copy_d2h_at(
                            &mut hsk.host_v_scales[qi],
                            dst_s,
                            &kv.v_scales,
                            src_s,
                            page_s_b,
                            None,
                            &[],
                        )?;
                    }
                }
            }
            list.synchronize()?;
        }
    }
    if let Some(hsk) = model.host_sparse_kv_slot_mut(slot) {
        if hsk.is_nvme_streaming() && needed_tokens > n_tok {
            hsk.prepare_cold_write_range(n_tok, needed_tokens - n_tok)?;
        }
        for sc in &mut hsk.slot_caches {
            if is_identity {
                sc.seed_identity_prefix(n_tok);
            } else {
                sc.reset();
            }
        }
        hsk.migrated = true;
    }
    Ok(())
}

/// Returns active `(k_pages, k_scales, v_pages, v_scales, page_table)` GPU-visible addresses for QSA layer `q_idx`.
#[inline]
pub(crate) fn kv_backing_addrs(
    host_sparse_kv: Option<&QsaHostSparseKv>,
    kv_layers: &[QsaLayerKvBuffers],
    d_kv_page_table: &DeviceBuffer,
    q_idx: usize,
) -> (u64, u64, u64, u64, u64) {
    if let Some(hsk) = host_sparse_kv.filter(|h| h.migrated) {
        (
            pinned_addr(&hsk.host_k_pages[q_idx]),
            pinned_addr(&hsk.host_k_scales[q_idx]),
            pinned_addr(&hsk.host_v_pages[q_idx]),
            pinned_addr(&hsk.host_v_scales[q_idx]),
            hsk.d_host_page_table.device_addr(),
        )
    } else {
        let kv_buf = &kv_layers[q_idx];
        (
            kv_buf.k_pages.device_addr(),
            kv_buf.k_scales.device_addr(),
            kv_buf.v_pages.device_addr(),
            kv_buf.v_scales.device_addr(),
            d_kv_page_table.device_addr(),
        )
    }
}

/// Returns the GPU-visible virtual address of a USM pinned host buffer.
#[inline]
pub(crate) fn pinned_addr(buf: &PinnedHostBuffer) -> u64 {
    (buf.as_bytes().as_ptr() as usize) as u64
}

/// Clears persistent sequence state ONLY for `slot`, returning its KV pages to the shared pool
/// without disturbing any other active slot.
pub fn reset_slot_state(model: &mut LoadedModel, slot: usize) -> Result<(), EngineError> {
    if model.max_batch_size <= 1 && slot == 0 {
        return reset_states(model);
    }
    if slot == 0 {
        model.reset_gdn_rec_pingpong();
    }
    let gdn_conv = model.gdn_conv_all_slot(slot);
    let gdn_rec = model.gdn_rec_all_slot(slot);
    let ple_hist = model.ple.real_conv_hist_slot(slot);
    let n_layers = model.layers.len();
    let k_idx_slices: Vec<DevSlice> = (0..n_layers)
        .filter_map(|l| {
            let s = model.layer_qsa_k_idx_slot(l, slot);
            (s.addr != 0 && s.alloc.size > 0).then_some(s)
        })
        .collect();

    let list = model.runtime.compute()?;
    let zero_slice = |arena: &mut xedeek_l0::DeviceArena,
                      list: &mut xedeek_l0::ImmediateList,
                      slice: DevSlice|
     -> Result<(), EngineError> {
        if slice.addr != 0 && slice.alloc.size > 0 {
            let slab = arena.slab_mut(slice.alloc.slab_idx)?;
            list.fill_zero_at(
                slab,
                slice.alloc.offset + slice.inner_off,
                slice.alloc.size,
                None,
                &[],
            )?;
        }
        Ok(())
    };
    zero_slice(&mut model.state_arena, list, gdn_conv)?;
    zero_slice(&mut model.state_arena, list, gdn_rec)?;
    zero_slice(&mut model.state_arena, list, ple_hist)?;
    for s in k_idx_slices {
        zero_slice(&mut model.state_arena, list, s)?;
    }
    model.runtime.synchronize_active()?;

    if let Some(pool) = model.kv_pool.as_mut() {
        pool.reset_slot(slot);
    }
    if slot == 0 {
        model.kv_alloc.reset();
    }
    model.set_tok_hist_slot(slot, [0, 0]);
    let max_ctx = model.max_ctx;
    if let Some(hsk) = model.host_sparse_kv_slot_mut(slot) {
        hsk.migrated = false;
        if let Some(ref mut pool) = hsk.cold_pool {
            pool.reset();
        }
        let cap = hsk.slot_caches.first().map_or(
            0,
            super::prep::sparse_slot_cache::HostSparseKvSlotCache::slot_cap,
        );
        for sc in &mut hsk.slot_caches {
            sc.ensure_initialized(max_ctx, hsk.slot_cache_begin, cap);
            sc.reset();
        }
    }
    Ok(())
}

/// Clears all persistent sequence state across all slots (GDN states, QSA indexer cache, KV pages, PLE history).
pub fn reset_states(model: &mut LoadedModel) -> Result<(), EngineError> {
    model.clear_multimodal_inputs();
    model.reset_gdn_rec_pingpong();
    let list = model.runtime.compute()?;
    model
        .state_arena
        .for_each_slab_mut(|slab| list.fill_zero_at(slab, 0, slab.len(), None, &[]))?;
    model.runtime.synchronize_active()?;
    model.kv_alloc.reset();
    if let Some(pool) = model.kv_pool.as_mut() {
        for s in 0..model.max_batch_size {
            pool.reset_slot(s);
        }
    }
    model.residency.reset_prefill_window(0);
    model.tok_hist = [0, 0];
    model.extra_tok_hist.fill([0, 0]);
    let max_ctx = model.max_ctx;
    for s in 0..model.max_batch_size {
        if let Some(hsk) = model.host_sparse_kv_slot_mut(s) {
            hsk.migrated = false;
            if let Some(ref mut pool) = hsk.cold_pool {
                pool.reset();
            }
            let cap = hsk.slot_caches.first().map_or(
                0,
                super::prep::sparse_slot_cache::HostSparseKvSlotCache::slot_cap,
            );
            for sc in &mut hsk.slot_caches {
                sc.ensure_initialized(max_ctx, hsk.slot_cache_begin, cap);
                sc.reset();
            }
        }
    }
    Ok(())
}

/// Stages `[m, 4, hidden]` FP16 replicated embeddings into `ws.x_hc`,
/// overlaying active multimodal visual embeddings for any overlapping positions.
pub fn stage_token_embeddings(
    model: &mut LoadedModel,
    toks: &[i32],
    pos_start: usize,
) -> Result<(), EngineError> {
    let m = toks.len();
    if m == 0 || m > model.prefill_chunk_m {
        return Err(EngineError::Runtime(format!(
            "stage_token_embeddings invalid batch size {m}"
        )));
    }
    let hidden = model.config.hidden_size as usize;
    model
        .step_tracker
        .record_embed_read((m * hidden * 2) as u64);
    let vocab_max = model.config.vocab_size.saturating_sub(1) as i32;
    let emb_bytes = hidden * 2;
    let raw = model.embed_tokens_f16.as_slice();
    let dst = model.h_embed_stage.as_bytes_mut();
    for (ti, &tok) in toks.iter().enumerate() {
        let clamped = tok.clamp(0, vocab_max) as usize;
        let src_off = clamped * emb_bytes;
        let src = &raw[src_off..src_off + emb_bytes];
        let base = ti * 4 * emb_bytes;
        for s in 0..4 {
            dst[base + s * emb_bytes..base + (s + 1) * emb_bytes].copy_from_slice(src);
        }
    }
    if let Some(ref mm) = model.active_multimodal {
        mm.overlay_embeddings(pos_start, m, hidden, dst);
    }
    let list = model.runtime.compute()?;
    model.ws.x_hc.copy_h2d(
        &mut model.workspace_arena,
        list,
        &model.h_embed_stage,
        0,
        m * 4 * emb_bytes,
        None,
        &[],
    )?;
    Ok(())
}

/// Runs Dynamic Hyper-Connections input mix (`dhc4_fused_2k` for `m <= 8`, generic 5-step for `m > 8`).
pub fn run_dynamic_hc_input(
    model: &mut LoadedModel,
    dhc: &DynamicHcDeviceWeights,
    x_hc: DevSlice,
    out_mixed: DevSlice,
    out_post: Option<u64>,
    m: i32,
) -> Result<(), EngineError> {
    let hidden = model.config.hidden_size as i32;
    let eps = model.config.rms_norm_eps;
    let list = model.runtime.compute()?;
    list.set_profile_tag(OP_TAG_DHC);
    let ws = &model.ws;
    let inj = dhc.inject_w.opt_addr();

    if dhc.supports_fused_2k(hidden, m) {
        return dhc
            .fused_2k(
                &model.catalog,
                list,
                x_hc.addr,
                ws.hc_normed.addr,
                ws.hc_mid_pad.addr,
                out_mixed.addr,
                out_post,
                hidden,
                eps,
                m,
            )
            .map_err(EngineError::from);
    }

    dhc_4stream_rmsnorm_inject_post(
        &model.catalog,
        list,
        x_hc.addr,
        dhc.hc_norm.addr,
        inj,
        ws.hc_normed.addr,
        out_post,
        hidden,
        eps,
        m,
    )?;
    dhc.down_linear_f16(&model.catalog, list, ws.hc_normed.addr, ws.hc_mid.addr, m)?;
    dhc_silu_pad(
        &model.catalog,
        list,
        ws.hc_mid.addr,
        ws.hc_mid_pad.addr,
        dhc.lowrank,
        dhc.up_k_pad,
        m,
    )?;
    dhc.up_linear_f16(&model.catalog, list, ws.hc_mid_pad.addr, ws.hc_gate.addr, m)?;
    dhc_gated_mix(
        &model.catalog,
        list,
        ws.hc_gate.addr,
        ws.hc_normed.addr,
        out_mixed.addr,
        hidden,
        m,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_backing_action_covers_vram_straddle_migration_and_max_ctx_bounds() {
        let vram_cap = 16_384;
        let max_ctx = 262_144;

        // Non-sparse (max_ctx <= 16K): stays in VRAM up to max_ctx, errors past max_ctx.
        assert_eq!(
            plan_kv_backing_action(4096, 4096, false, false, 0, 4090, 6).unwrap(),
            KvBackingAction::EnsureVram { end_pos: 4096 }
        );
        assert!(matches!(
            plan_kv_backing_action(4096, 4096, false, false, 4090, 4090, 7),
            Err(EngineError::InvalidKvPlan("KV page capacity exhausted"))
        ));

        // Host-sparse pre-migration: stays in VRAM up to exact 16,384 cap.
        assert_eq!(
            plan_kv_backing_action(max_ctx, vram_cap, true, false, 16_380, 16_380, 4).unwrap(),
            KvBackingAction::EnsureVram { end_pos: 16_384 }
        );

        // Straddling 16,384 (e.g. M=8 verify batch at pos=16,380) triggers migration of [0..16,380).
        assert_eq!(
            plan_kv_backing_action(max_ctx, vram_cap, true, false, 16_380, 16_380, 8).unwrap(),
            KvBackingAction::MigrateVramToHost {
                copy_tokens: 16_380
            }
        );

        // Exact crossing at pos=16,384 triggers migration of all 16,384 VRAM tokens.
        assert_eq!(
            plan_kv_backing_action(max_ctx, vram_cap, true, false, 16_384, 16_384, 1).unwrap(),
            KvBackingAction::MigrateVramToHost {
                copy_tokens: 16_384
            }
        );

        // Direct >16K jump before any prior kv_alloc tracking still migrates up to pos_start.
        assert_eq!(
            plan_kv_backing_action(max_ctx, vram_cap, true, false, 0, 16_384, 512).unwrap(),
            KvBackingAction::MigrateVramToHost {
                copy_tokens: 16_384
            }
        );

        // Once migrated, remains on Host KV even if speculative rollback returns <= 16,384.
        assert_eq!(
            plan_kv_backing_action(max_ctx, vram_cap, true, true, 16_384, 16_382, 6).unwrap(),
            KvBackingAction::UseHost
        );
        assert_eq!(
            plan_kv_backing_action(max_ctx, vram_cap, true, true, 16_384, 20_000, 1).unwrap(),
            KvBackingAction::UseHost
        );

        // Exceeding max_ctx (or usize overflow) always returns InvalidKvPlan("KV page capacity exhausted").
        assert!(matches!(
            plan_kv_backing_action(max_ctx, vram_cap, true, true, 16_384, 262_140, 5),
            Err(EngineError::InvalidKvPlan("KV page capacity exhausted"))
        ));
        assert!(
            plan_kv_backing_action(max_ctx, vram_cap, true, false, 16_384, usize::MAX, 1).is_err()
        );

        assert_eq!(
            QsaHostSparseKv::target_host_backing_tokens(20_480, 262_144),
            65_536
        );
        assert_eq!(
            QsaHostSparseKv::target_host_backing_tokens(65_536, 262_144),
            65_536
        );
        assert_eq!(
            QsaHostSparseKv::target_host_backing_tokens(65_537, 262_144),
            131_072
        );
        assert_eq!(
            QsaHostSparseKv::target_host_backing_tokens(200_000, 262_144),
            262_144
        );
        assert_eq!(
            QsaHostSparseKv::target_host_backing_tokens(20_000, 32_768),
            32_768
        );
    }
}

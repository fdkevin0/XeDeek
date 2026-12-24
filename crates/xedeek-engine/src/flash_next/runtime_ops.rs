//! Shared device execution primitives used by both `M=1` decode and chunked prefill.

use xedeek_core::quant::kv_q4::KvQ4G32Spec;
use xedeek_l0::{DeviceBuffer, ImmediateList, MiscKernels, PinnedHostBuffer};

use crate::flash_next::model_config_types::{DhcFusedLaunchArgs, OP_TAG_DHC};
use crate::flash_next::model_types::{
    DevSlice, DynamicHcDeviceWeights, LoadedModel, QsaHostSparseKv, QsaLayerKvBuffers,
};
use crate::flash_next::prep::kv_paged::KV_PAGE_TOKENS;
use crate::flash_next::prep::qsa_cold_pool::QsaColdBlockPool;
use crate::flash_next::prep::sparse_slot_cache::HostSparseKvSlotCache;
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

/// Uploads any newly allocated physical page IDs for `slot` into its device page table.
pub(crate) fn sync_kv_page_table_slot(
    model: &mut LoadedModel,
    slot: usize,
) -> Result<(), EngineError> {
    let Some(pool) = model.kv_pool.as_mut() else {
        return Ok(());
    };
    let stage = pool
        .h_pt_stage
        .get_mut(slot)
        .ok_or(EngineError::InvalidKvPlan(
            "KV page table slot out of range",
        ))?;
    let list = model.runtime.compute()?;
    let dst = if slot == 0 {
        &mut model.d_kv_page_table
    } else {
        &mut model.extra_kv_page_tables[slot - 1]
    };
    pool.pool.sync_unsynced(slot, |synced, entries| {
        let (off, bytes): (usize, &[u8]) = (synced * 4, bytemuck::cast_slice(entries));
        let end = off
            .checked_add(bytes.len())
            .filter(|&e| e <= stage.len())
            .ok_or(EngineError::InvalidKvPlan("KV page table staging overflow"))?;
        stage.as_bytes_mut()[off..end].copy_from_slice(bytes);
        list.copy_h2d_at(dst, off, stage, off, bytes.len(), None, &[])?;
        Ok(())
    })
}

fn ensure_vram_kv_tokens(
    model: &mut LoadedModel,
    slot: usize,
    end_pos: usize,
) -> Result<(), EngineError> {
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

/// Ensures KV backing storage covers `[pos_start..pos_start + m)` for `slot`.
pub(crate) fn ensure_kv_backing_for_range_slot(
    model: &mut LoadedModel,
    slot: usize,
    pos_start: usize,
    m: usize,
) -> Result<(), EngineError> {
    let hsk = model.host_sparse_kv_slot(slot);
    let mig = hsk.is_some_and(|h| h.migrated);
    let alloc = model.kv_allocated_tokens_slot(slot);
    let act = plan_kv_backing_action(
        model.max_ctx,
        model.qsa_vram_cap_tokens,
        hsk.is_some(),
        mig,
        alloc,
        pos_start,
        m,
    )?;
    match act {
        KvBackingAction::EnsureVram { end_pos } => ensure_vram_kv_tokens(model, slot, end_pos),
        KvBackingAction::MigrateVramToHost { copy_tokens } => {
            migrate_vram_kv_to_host_slot(model, slot, copy_tokens, pos_start + m)
        }
        KvBackingAction::UseHost => {
            let needed = pos_start + m;
            let h = model.host_sparse_kv_slot(slot);
            let need_alloc = h.is_some_and(|h| {
                h.host_k_pages.is_empty() || (!h.is_nvme_streaming() && needed > h.host_cap_tokens)
            });
            let need_sync = h
                .and_then(|h| h.cold_pool.as_ref())
                .is_some_and(|p| p.needs_sync_before_write(pos_start, m));
            if need_alloc || need_sync {
                let ctx = model.runtime.context().clone();
                model.runtime.synchronize_active()?;
                if need_alloc {
                    if let Some(hsk) = model.host_sparse_kv_slot_mut(slot) {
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

fn copy_kv_quad_d2h(
    list: &mut ImmediateList,
    hsk: &mut QsaHostSparseKv,
    kv: &QsaLayerKvBuffers,
    qi: usize,
    [dk, sk, kb]: [usize; 3],
    [ds, ss, sb]: [usize; 3],
) -> Result<(), EngineError> {
    let mut cp = |d: &mut PinnedHostBuffer, doff, s: &DeviceBuffer, soff, n| {
        list.copy_d2h_at(d, doff, s, soff, n, None, &[])
    };
    cp(&mut hsk.host_k_pages[qi], dk, &kv.k_pages, sk, kb)?;
    cp(&mut hsk.host_v_pages[qi], dk, &kv.v_pages, sk, kb)?;
    cp(&mut hsk.host_k_scales[qi], ds, &kv.k_scales, ss, sb)?;
    cp(&mut hsk.host_v_scales[qi], ds, &kv.v_scales, ss, sb)?;
    Ok(())
}

/// Copies populated VRAM KV pages `[0..n_tok)` of `slot` to pinned host KV (and NVMe if active),
/// returning whether the source VRAM page table was an identity prefix.
fn copy_vram_kv_layers_to_host(
    model: &mut LoadedModel,
    slot: usize,
    n_tok: usize,
) -> Result<bool, EngineError> {
    ensure_vram_kv_tokens(model, slot, n_tok)?;
    let n_pages = n_tok.div_ceil(KV_PAGE_TOKENS);
    let n_kvh = model.config.num_key_value_heads as usize;
    let hd = model.config.head_dim as usize;
    let pk_b = n_kvh * KV_PAGE_TOKENS * KvQ4G32Spec::data_bytes_per_head_token(model.kv_quant, hd);
    let ps_b =
        n_kvh * KV_PAGE_TOKENS * KvQ4G32Spec::scale_halves_per_head_token(model.kv_quant, hd) * 2;
    let pt = model.kv_page_table_host_slot(slot).to_vec();
    let is_id = model.kv_pool.is_none()
        && pt.len() >= n_pages
        && pt[..n_pages]
            .iter()
            .enumerate()
            .all(|(l, &p)| p == l as i32);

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
    let is_nvme = hsk.is_nvme_streaming();
    let win = if is_nvme {
        hsk.cold_pool
            .as_ref()
            .map_or(n_pages, QsaColdBlockPool::window_pages)
    } else {
        n_pages
    };
    let list = model.runtime.compute()?;

    for (qi, kv) in kv_layers.iter().enumerate() {
        let mut p_off = 0usize;
        while p_off < n_pages {
            let chunk = (n_pages - p_off).min(win);
            if is_id {
                let k = [0, p_off * pk_b, chunk * pk_b];
                let s = [0, p_off * ps_b, chunk * ps_b];
                copy_kv_quad_d2h(list, hsk, kv, qi, k, s)?;
            } else {
                for (c, &phys) in pt[p_off..p_off + chunk].iter().enumerate() {
                    let p = usize::try_from(phys)
                        .map_err(|_| EngineError::InvalidKvPlan("negative physical KV page id"))?;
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
            if is_nvme {
                list.synchronize()?;
                if let Some(ref mut pool) = hsk.cold_pool {
                    let (kb, sb) = (chunk * pk_b, chunk * ps_b);
                    let kp = &hsk.host_k_pages[qi].as_bytes()[..kb];
                    let vp = &hsk.host_v_pages[qi].as_bytes()[..kb];
                    let ks = &hsk.host_k_scales[qi].as_bytes()[..sb];
                    let vs = &hsk.host_v_scales[qi].as_bytes()[..sb];
                    pool.spill_layer_contiguous_pages(qi, p_off, chunk, kp, vp, ks, vs)?;
                }
            }
            p_off += chunk;
        }
    }
    if !is_nvme {
        list.synchronize()?;
    }
    Ok(is_id)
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
    let ctx = model.runtime.context().clone();
    model.runtime.synchronize_active()?;
    let hsk = model
        .host_sparse_kv_slot_mut(slot)
        .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
    hsk.ensure_host_backing_capacity(&ctx, None, needed_tokens.max(n_tok))?;

    let is_id = n_tok > 0 && copy_vram_kv_layers_to_host(model, slot, n_tok)?;

    if let Some(hsk) = model.host_sparse_kv_slot_mut(slot) {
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
    if let Some(h) = host_sparse_kv.filter(|h| h.migrated) {
        (
            pinned_addr(&h.host_k_pages[q_idx]),
            pinned_addr(&h.host_k_scales[q_idx]),
            pinned_addr(&h.host_v_pages[q_idx]),
            pinned_addr(&h.host_v_scales[q_idx]),
            h.d_host_page_table.device_addr(),
        )
    } else {
        let kv = &kv_layers[q_idx];
        (
            kv.k_pages.device_addr(),
            kv.k_scales.device_addr(),
            kv.v_pages.device_addr(),
            kv.v_scales.device_addr(),
            d_kv_page_table.device_addr(),
        )
    }
}

/// Returns the GPU-visible virtual address of a USM pinned host buffer.
#[inline]
pub(crate) fn pinned_addr(buf: &PinnedHostBuffer) -> u64 {
    (buf.as_bytes().as_ptr() as usize) as u64
}

fn reset_host_sparse_kv(hsk: &mut QsaHostSparseKv, max_ctx: usize) {
    hsk.migrated = false;
    if let Some(ref mut pool) = hsk.cold_pool {
        pool.reset();
    }
    let cap = hsk
        .slot_caches
        .first()
        .map_or(0, HostSparseKvSlotCache::slot_cap);
    for sc in &mut hsk.slot_caches {
        sc.ensure_initialized(max_ctx, hsk.slot_cache_begin, cap);
        sc.reset();
    }
}

/// Clears persistent sequence state ONLY for `slot`, returning its KV pages to the shared pool.
pub fn reset_slot_state(model: &mut LoadedModel, slot: usize) -> Result<(), EngineError> {
    if model.max_batch_size <= 1 && slot == 0 {
        return reset_states(model);
    }
    if slot == 0 {
        model.gdn_rec_swapped = false;
    }
    let mut slices = vec![
        model.gdn_conv_all_slot(slot),
        model.gdn_rec_all_slot(slot),
        model.ple.real_conv_hist_slot(slot),
    ];
    slices.extend(
        model
            .layers
            .iter()
            .enumerate()
            .filter_map(|(l, dl)| dl.qsa().map(|qsa| model.qsa_k_idx_slot(l, qsa, slot))),
    );
    let list = model.runtime.compute()?;
    for s in slices {
        if s.addr != 0 && s.alloc.size > 0 {
            let slab = model.state_arena.slab_mut(s.alloc.slab_idx)?;
            list.fill_zero_at(slab, s.alloc.offset + s.inner_off, s.alloc.size, None, &[])?;
        }
    }
    model.runtime.synchronize_active()?;
    if let Some(pool) = model.kv_pool.as_mut() {
        pool.pool.reset_slot(slot);
    }
    if slot == 0 {
        model.kv_alloc.reset();
    }
    model.set_tok_hist_slot(slot, [0, 0]);
    let max_ctx = model.max_ctx;
    if let Some(hsk) = model.host_sparse_kv_slot_mut(slot) {
        reset_host_sparse_kv(hsk, max_ctx);
    }
    Ok(())
}

/// Clears all persistent sequence state across all slots.
pub fn reset_states(model: &mut LoadedModel) -> Result<(), EngineError> {
    model.active_multimodal = None;
    model.gdn_rec_swapped = false;
    let list = model.runtime.compute()?;
    model
        .state_arena
        .for_each_slab_mut(|s| list.fill_zero_at(s, 0, s.len(), None, &[]))?;
    model.runtime.synchronize_active()?;
    model.kv_alloc.reset();
    if let Some(pool) = model.kv_pool.as_mut() {
        for s in 0..model.max_batch_size {
            pool.pool.reset_slot(s);
        }
    }
    model.residency.reset_prefill_window(0);
    model.tok_hist = [0, 0];
    model.extra_tok_hist.fill([0, 0]);
    let max_ctx = model.max_ctx;
    for s in 0..model.max_batch_size {
        if let Some(hsk) = model.host_sparse_kv_slot_mut(s) {
            reset_host_sparse_kv(hsk, max_ctx);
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
    if m == 0 || m > model.prefill_plan.chunk_size() {
        return Err(EngineError::Runtime(format!(
            "stage_token_embeddings invalid batch size {m}"
        )));
    }
    let hidden = model.config.hidden_size as usize;
    let emb_b = hidden * 2;
    model.step_tracker.record_embed_read((m * emb_b) as u64);
    let vmax = model.config.vocab_size.saturating_sub(1) as i32;
    let raw = model.embed_tokens_f16.as_slice();
    let dst = model.h_embed_stage.as_bytes_mut();
    for (ti, &tok) in toks.iter().enumerate() {
        let src_off = (tok.clamp(0, vmax) as usize) * emb_b;
        let src = &raw[src_off..src_off + emb_b];
        let base = ti * 4 * emb_b;
        for s in 0..4 {
            dst[base + s * emb_b..base + (s + 1) * emb_b].copy_from_slice(src);
        }
    }
    if let Some(ref mm) = model.active_multimodal {
        mm.overlay_embeddings(pos_start, m, hidden, dst);
    }
    let list = model.runtime.compute()?;
    let arena = &mut model.workspace_arena;
    model.ws.x_hc.copy_h2d(
        arena,
        list,
        &model.h_embed_stage,
        0,
        m * 4 * emb_b,
        None,
        &[],
    )?;
    Ok(())
}

/// Runs Dynamic Hyper-Connections input mix (`dhc4_fused_2k` for `m <= 8`, generic 5-step for `m > 8`).
pub fn run_dynamic_hc_input(
    model: &mut LoadedModel,
    dhc: &DynamicHcDeviceWeights,
    weight_arena: Option<&xedeek_l0::DeviceArena>,
    x_hc: DevSlice,
    out_mixed: DevSlice,
    out_post: Option<u64>,
    m: i32,
) -> Result<(), EngineError> {
    let h = model.config.hidden_size as i32;
    let eps = model.config.rms_norm_eps;
    let cat = &model.catalog;
    let ws = model.ws;
    let w_arena = weight_arena.unwrap_or(&model.weight_arena);
    let ws_arena = &mut model.workspace_arena;
    let list = model.runtime.compute()?;
    list.set_profile_tag(OP_TAG_DHC);
    let (normed, mid, mid_pad, gate) = (
        ws.hc_normed.addr,
        ws.hc_mid.addr,
        ws.hc_mid_pad.addr,
        ws.hc_gate.addr,
    );
    if dhc.supports_fused_2k(h, m) {
        return dhc
            .fused_2k(
                cat,
                list,
                DhcFusedLaunchArgs {
                    x_hc: x_hc.addr,
                    hc_normed_scratch: normed,
                    hc_mid_pad_scratch: mid_pad,
                    out_mixed: out_mixed.addr,
                    out_post,
                    hidden: h,
                    eps,
                    m,
                },
            )
            .map_err(EngineError::from);
    }
    let (nw, inj) = (dhc.hc_norm.addr, dhc.inject_w.opt_addr());
    let misc = MiscKernels::new(cat);
    misc.dhc_4stream_rmsnorm_inject_post(list, x_hc.addr, nw, inj, normed, out_post, h, eps, m)?;
    dhc.down_linear_f16(cat, list, w_arena, ws_arena, (ws.hc_normed, ws.hc_mid), m)?;
    misc.dhc_silu_pad(list, mid, mid_pad, dhc.lowrank, dhc.up_k_pad, m)?;
    dhc.up_linear_f16(cat, list, w_arena, ws_arena, (ws.hc_mid_pad, ws.hc_gate), m)?;
    misc.dhc_gated_mix(list, gate, normed, out_mixed.addr, h, m)?;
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

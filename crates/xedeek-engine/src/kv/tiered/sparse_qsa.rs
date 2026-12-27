//! Native `> qsa_vram_cap_tokens` zero-sync USM sparse QSA execution and straddle migration helpers.

use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::ModelConfig;
use xedeek_l0::{
    AttnKernels, DeviceBuffer, Gqa256Params, GqaSparseDecode256Params, ImmediateList,
    KernelCatalog, PagedKvBufs, PinnedHostBuffer,
};

use crate::causal_target::MAX_VERIFY_M;
use crate::kv::paged::MultiSlotPagePool;
use crate::kv::KV_PAGE_TOKENS;
use crate::EngineError;

use super::host_sparse::{copy_kv_quad_d2h, sparse_budget, sync_pool_page_table};
use super::qsa_cold_pool::QsaColdBlockPool;
use super::sparse_qsa_nvme::{
    copy_kv_h2d_pages, dispatch_nvme_sparse_decode, dispatch_usm_sparse_decode,
    ensure_qsa_upload_buf, env_kv_strides, env_vram_bufs, gather_host_kv_for_layer,
    split_upload_i32_mut, sync_qsa_indexer_d2h, upload_and_dispatch_usm, upload_vram_prefix_layer,
    SparseAttnRow, TieredKvEnv, ROW_COUNTS_ALIGNED_BYTES,
};
use super::sparse_slot_cache::HostSparseKvSlotCache;

/// Slot page-table backing for [`stage_host_sparse_kv_layer`].
pub(crate) enum SlotPageTable<'a> {
    Contiguous,
    Pooled {
        pool: &'a mut MultiSlotPagePool,
        stage: &'a mut PinnedHostBuffer,
        d_pt: &'a mut DeviceBuffer,
        slot: usize,
    },
    HostSlice(&'a [i32]),
}

/// Copies newly written VRAM KV pages `[pos_start..pos_start + vram_m)` to host DDR5 on straddle batches.
pub(crate) fn mirror_vram_kv_pages_to_host(
    env: &mut TieredKvEnv<'_>,
    qi: usize,
    pos_start: usize,
    vram_m: usize,
) -> Result<(), EngineError> {
    if vram_m == 0 {
        return Ok(());
    }
    let (pk, ps) = env_kv_strides(env);
    let (p0, p1) = (
        pos_start / KV_PAGE_TOKENS,
        (pos_start + vram_m - 1) / KV_PAGE_TOKENS,
    );
    if env
        .hsk
        .cold_pool
        .as_ref()
        .is_some_and(|p| p.needs_sync_before_write(pos_start, vram_m))
    {
        env.runtime.synchronize_active()?;
    }
    if env.hsk.is_nvme_streaming() {
        env.hsk.prepare_cold_write_range(pos_start, vram_m)?;
    }
    let list = env.runtime.compute()?;
    let kv = &env.kv_layers[qi];
    if let Some(ring) = env
        .hsk
        .cold_pool
        .as_ref()
        .map(QsaColdBlockPool::write_ring_pages)
    {
        for p in p0..=p1 {
            copy_kv_quad_d2h(
                list,
                env.hsk,
                kv,
                qi,
                [(p % ring) * pk, p * pk, pk],
                [(p % ring) * ps, p * ps, ps],
            )?;
        }
    } else {
        let n = p1 - p0 + 1;
        copy_kv_quad_d2h(
            list,
            env.hsk,
            kv,
            qi,
            [p0 * pk, p0 * pk, n * pk],
            [p0 * ps, p0 * ps, n * ps],
        )?;
    }
    Ok(())
}

/// Restores lower VRAM staging pages from host KV on straddle rollback (`valid_end <= qsa_vram_cap_tokens`)
/// and resets `migrated = false` + slot caches.
pub(crate) fn restore_vram_kv_prefix_from_host(
    env: &mut TieredKvEnv<'_>,
    max_vram_pages: usize,
    valid_end: usize,
) -> Result<(), EngineError> {
    let max_restore = if env
        .hsk
        .slot_caches
        .first()
        .is_none_or(|sc| sc.max_cached_pos() < 0)
    {
        max_vram_pages
    } else {
        sparse_budget(env.cfg, env.qsa_vram_cap_tokens).div_ceil(KV_PAGE_TOKENS)
    };
    let (n_pages, is_nvme) = (
        valid_end.div_ceil(KV_PAGE_TOKENS).min(max_restore),
        env.hsk.is_nvme_streaming(),
    );
    if n_pages > 0 && (is_nvme || env.hsk.host_k_pages.len() == env.kv_layers.len()) {
        for qi in 0..env.kv_layers.len() {
            upload_vram_prefix_layer(env, qi, n_pages)?;
        }
    }
    env.hsk
        .slot_caches
        .iter_mut()
        .for_each(HostSparseKvSlotCache::reset);
    if let Some(ref mut pool) = env.hsk.cold_pool {
        pool.invalidate_from_pos(valid_end);
    }
    env.hsk.migrated = false;
    Ok(())
}

/// Runs in-VRAM sparse QSA attention using a caller-supplied monomorphic KV-write + indexer closure.
pub(crate) fn run_in_vram_sparse_qsa(
    (catalog, cfg, kv_quant): (&KernelCatalog, &ModelConfig, KvQuantMode),
    list: &mut ImmediateList,
    vram: PagedKvBufs,
    (qsa_indices, qsa_count, gqa_split_scratch): (u64, u64, u64),
    row: SparseAttnRow,
    budget: usize,
    kvwrite_and_index: impl FnOnce(
        &mut ImmediateList,
        PagedKvBufs,
        bool,
        usize,
    ) -> Result<(), EngineError>,
) -> Result<(), EngineError> {
    kvwrite_and_index(list, vram, true, budget)?;
    Ok(AttnKernels::new(catalog).gqa_sparse_decode_256_split(
        list,
        &GqaSparseDecode256Params {
            q_rot: row.q_rot,
            attn_gate: row.gate.unwrap_or(0),
            k_pages: vram.k_pages,
            k_scales: vram.k_scales,
            v_pages: vram.v_pages,
            v_scales: vram.v_scales,
            page_table: vram.page_table,
            row_slots: qsa_indices,
            row_counts: qsa_count,
            out: row.attn_out,
            m: row.m as i32,
            n_heads: cfg.num_attention_heads as i32,
            n_kv_heads: cfg.num_key_value_heads as i32,
            row_slot_stride: budget as i32,
            ..Default::default()
        },
        cfg.mixer.attn_gate_type,
        kv_quant,
        gqa_split_scratch,
        None,
        &[],
    )?)
}

/// Runs zero-sync USM host-sparse QSA attention for `row.m` rows (`1 <= row.m <= 8`) when `hsk.migrated` is true.
pub(crate) fn run_host_sparse_qsa(
    env: &mut TieredKvEnv<'_>,
    qi: usize,
    row: SparseAttnRow,
    has_idx: bool,
    use_vram_prefix: bool,
    kvwrite_and_index: impl FnOnce(
        &mut ImmediateList,
        PagedKvBufs,
        bool,
        usize,
    ) -> Result<(), EngineError>,
) -> Result<(), EngineError> {
    if row.m == 0 {
        return Ok(());
    }
    if row.m > MAX_VERIFY_M {
        return Err(EngineError::Runtime(format!(
            "run_host_sparse_qsa m_sparse={} > {MAX_VERIFY_M}",
            row.m
        )));
    }
    let budget = sparse_budget(env.cfg, env.qsa_vram_cap_tokens);
    let (host, is_nvme) = (
        env.hsk.kv_bufs(Some(qi), false)?,
        env.hsk.is_nvme_streaming(),
    );
    kvwrite_and_index(env.runtime.compute()?, host, has_idx, budget)?;
    let vram_cap = if use_vram_prefix {
        let prefix = env.qsa_vram_cap_tokens.min(row.pos_start);
        let sc = &env.hsk.slot_caches[qi];
        let (cap_ok, uncached) = (
            prefix > env.hsk.slot_cache_begin && sc.slot_cap() > 0,
            sc.max_cached_pos() < 0,
        );
        if cap_ok && uncached {
            upload_vram_prefix_layer(env, qi, prefix.div_ceil(KV_PAGE_TOKENS))?;
            env.hsk.slot_caches[qi].seed_identity_prefix(prefix);
        }
        if cap_ok || !uncached {
            prefix
        } else {
            0
        }
    } else {
        0
    };
    let vram = env_vram_bufs(env, qi);
    if is_nvme {
        return dispatch_nvme_sparse_decode(env, (qi, budget, vram_cap), row, has_idx);
    }
    if has_idx {
        let (di, dc) = (env.scratch[0].addr(), env.scratch[1].addr());
        return dispatch_usm_sparse_decode(
            env,
            (row, vram_cap, 0),
            (vram, host),
            (di, dc, budget, row.m),
        );
    }
    if !use_vram_prefix {
        return Ok(AttnKernels::new(env.catalog).gqa_decode_256(
            env.runtime.compute()?,
            &Gqa256Params {
                q_rot: row.q_rot,
                attn_gate: row.gate.unwrap_or(0),
                k_pages: host.k_pages,
                k_scales: host.k_scales,
                v_pages: host.v_pages,
                v_scales: host.v_scales,
                page_table: host.page_table,
                out: row.attn_out,
                m: 1,
                pos_start_imm: row.pos_start as i32,
                n_heads: env.cfg.num_attention_heads as i32,
                n_kv_heads: env.cfg.num_key_value_heads as i32,
                ..Default::default()
            },
            env.cfg.mixer.attn_gate_type,
            env.kv_quant,
            None,
            &[],
        )?);
    }
    let stride = (budget + 15) & !15;
    let row_slots_bytes = row.m * stride * 4;
    ensure_qsa_upload_buf(env, row_slots_bytes + ROW_COUNTS_ALIGNED_BYTES, true)?;
    {
        let h_up = env
            .hsk
            .h_qsa_upload_buf
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("h_qsa_upload_buf not initialized".into()))?;
        let (h_slots, h_counts) = split_upload_i32_mut(h_up, row_slots_bytes, row.m)?;
        let max_hist = budget.saturating_sub(1);
        for (s, row_cnt) in h_counts.iter_mut().enumerate().take(row.m) {
            let (pt, hb) = (
                row.pos_start + s,
                (row.pos_start + s).saturating_sub(max_hist),
            );
            for (j, p) in (hb..=pt).enumerate() {
                h_slots[s * stride + j] = p as i32;
            }
            *row_cnt = (pt - hb + 1) as i32;
        }
    }
    upload_and_dispatch_usm(
        env,
        (row, vram_cap, 0),
        (vram, host),
        (row_slots_bytes, stride, row.m),
    )
}

/// Stages `<= sparse_budget` selected tokens from host DDR5 into VRAM pages using `page_table`.
pub(crate) fn stage_host_sparse_kv_layer(
    env: &mut TieredKvEnv<'_>,
    qi: usize,
    pos_start: usize,
    m: usize,
    use_idx: bool,
    page_table: SlotPageTable<'_>,
) -> Result<usize, EngineError> {
    let (budget, strides) = (
        sparse_budget(env.cfg, env.qsa_vram_cap_tokens),
        env_kv_strides(env),
    );
    let (max_hist, dims) = (
        budget.saturating_sub(m),
        (
            env.cfg.num_key_value_heads as usize,
            env.cfg.head_dim as usize,
        ),
    );
    sync_qsa_indexer_d2h(env, 1, budget, use_idx)?;
    let (n_base, n_total) = {
        let h = &mut *env.hsk;
        h.slot_caches[qi].reset();
        h.qsa_sel_scratch.clear();
        if use_idx {
            let cnt_b: [u8; 4] = h.h_qsa_count.as_bytes()[..4]
                .try_into()
                .map_err(|_| EngineError::SparseSlotCache("short h_qsa_count read"))?;
            let raw_n = i32::from_le_bytes(cnt_b).clamp(0, budget as i32) as usize;
            let idxs: &[i32] =
                bytemuck::try_cast_slice(&h.h_qsa_indices.as_bytes()[..raw_n * 4])
                    .map_err(|_| EngineError::SparseSlotCache("unaligned h_qsa_indices"))?;
            h.qsa_sel_scratch.extend(
                idxs.iter()
                    .copied()
                    .filter(|&i| i >= 0 && (i as usize) < pos_start)
                    .take(max_hist),
            );
        } else {
            h.qsa_sel_scratch
                .extend((pos_start.saturating_sub(max_hist)..pos_start).map(|p| p as i32));
        }
        let n_base = h.qsa_sel_scratch.len();
        h.qsa_sel_scratch
            .extend((0..m).map(|t| (pos_start + t) as i32));
        gather_host_kv_for_layer(h, qi, dims)?;
        (n_base, h.qsa_sel_scratch.len())
    };
    let n_pages = n_total.div_ceil(KV_PAGE_TOKENS);
    let list = env.runtime.compute()?;
    let (stage, kv) = (env.hsk.planes(None), &mut env.kv_layers[qi]);
    let pt: Option<&[i32]> = match page_table {
        SlotPageTable::Contiguous => {
            copy_kv_h2d_pages(list, kv, stage, (0, 0, n_pages), strides)?;
            None
        }
        SlotPageTable::Pooled {
            pool,
            stage: pt_stage,
            d_pt,
            slot,
        } => {
            pool.ensure_tokens(slot, n_total)?;
            sync_pool_page_table(pool, slot, pt_stage, d_pt, list)?;
            Some(pool.page_table(slot))
        }
        SlotPageTable::HostSlice(pt) => Some(pt),
    };
    if let Some(pt) = pt {
        for (lp, &phys_i32) in pt.iter().take(n_pages).enumerate() {
            let p = usize::try_from(phys_i32)
                .map_err(|_| EngineError::InvalidKvPlan("negative physical KV page id"))?;
            copy_kv_h2d_pages(list, kv, stage, (p, lp, 1), strides)?;
        }
    }
    Ok(n_base)
}

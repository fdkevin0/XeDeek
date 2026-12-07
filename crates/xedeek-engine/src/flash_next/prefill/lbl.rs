//! 4096-token Layer-by-Layer (`LBL`) prefill window execution (`Phase A` -> `Phase B` -> `Phase C`).
//!
//! Coalesces MoE routing across `win_m <= 4096` tokens (`8 x 512` chunks) per layer so each
//! unique cold expert is streamed/read from DDR5 at most once per 4096-token window.

use super::moe::{launch_hot_moe_chunk, launch_router_and_shared};
use super::waves::{partition_cold_experts, run_cold_waves_core, ColdWaveTargets, MetaDst};
use super::{inject_mlp_hc, run_layer_pre_moe};
use crate::flash_next::model_types::LoadedModel;
use crate::flash_next::moe_packs::{
    ChunkHotHit, GpuColdEntry, LblHostWorkspace, MoeMetaMut, LBL_META_MAX_GROUPS,
    LBL_WINDOW_TOKENS, MAX_ROUTED_EXPERTS_CAP, PREFILL_META_GROUP_STRIDE, PREFILL_META_MAX_GROUPS,
    SIZEOF_LBL_MOE_WAVE_META, SIZEOF_PREFILL_MOE_META,
};
use crate::flash_next::prep::budget::{PREFILL_CHUNK_M, VRAM_ARENA_ALIGN};
use crate::flash_next::runtime_ops::ensure_kv_backing_for_range;
use crate::flash_next::runtime_ple_lm::run_last_token_lm_head;
use crate::EngineError;

#[inline]
const fn align256(n: usize) -> usize {
    (n + VRAM_ARENA_ALIGN - 1) & !(VRAM_ARENA_ALIGN - 1)
}

fn ensure_lbl_ws(
    model: &mut LoadedModel,
    win_m: usize,
    chunk_cap: usize,
) -> Result<LblHostWorkspace, EngineError> {
    let hidden = model.config.hidden_size as usize;
    let top_k = (model.config.num_experts_per_tok as usize).max(1);
    let want_w = win_m
        .div_ceil(chunk_cap)
        .saturating_mul(chunk_cap)
        .clamp(chunk_cap, LBL_WINDOW_TOKENS);
    if let Some(mut ws) = model.lbl_ws.take().filter(|w| w.cap_w >= want_w) {
        ws.chunk_has_hot.resize(want_w.div_ceil(chunk_cap), false);
        return Ok(ws);
    }
    model.runtime.compute()?.synchronize()?;
    LblHostWorkspace::alloc(&model.runtime, want_w, chunk_cap, hidden, top_k)
}

/// Returns the maximum LBL window token count supported by `phase` scratch memory.
pub(crate) fn max_lbl_window_tokens(model: &LoadedModel) -> usize {
    let (h, top_k, phase_bytes) = (
        model.config.hidden_size as usize,
        model.config.num_experts_per_tok as usize,
        model.ws.moe_pair_out.alloc.size,
    );
    if h == 0 || top_k == 0 {
        return PREFILL_CHUNK_M;
    }
    let meta_b = if model.ws.x_hc.alloc.size >= SIZEOF_LBL_MOE_WAVE_META {
        0
    } else {
        align256(SIZEOF_LBL_MOE_WAVE_META)
    };
    let min_pair_b = align256(128 * h * 2);
    let mut w = LBL_WINDOW_TOKENS;
    while w > PREFILL_CHUNK_M {
        if 2 * align256(w * h * 2) + meta_b + min_pair_b <= phase_bytes {
            return w;
        }
        w -= PREFILL_CHUNK_M;
    }
    PREFILL_CHUNK_M
}

/// Runs a macro-window (`win_m <= 4096`) in Layer-by-Layer (`for l in 0..n_layers`) order.
pub(crate) fn run_lbl_window(
    model: &mut LoadedModel,
    toks: &[i32],
    pos_start: usize,
    compute_logits: bool,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    ensure_kv_backing_for_range(model, pos_start, toks.len())?;
    let chunk_cap = model.prefill_chunk_m.clamp(1, PREFILL_CHUNK_M);
    let mut lbl_ws = ensure_lbl_ws(model, toks.len(), chunk_cap)?;
    let res = run_lbl_inner(
        model,
        &mut lbl_ws,
        toks,
        pos_start,
        chunk_cap,
        compute_logits,
        want_logits,
    );
    model.lbl_ws = Some(lbl_ws);
    res
}

fn run_lbl_inner(
    model: &mut LoadedModel,
    lbl_ws: &mut LblHostWorkspace,
    toks: &[i32],
    pos_start: usize,
    chunk_cap: usize,
    compute_logits: bool,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    let (win_m, hidden) = (toks.len(), model.config.hidden_size as usize);
    let (n_layers, ple_layer) = (model.layers.len(), model.config.ple_layer as usize);
    let num_chunks = win_m.div_ceil(chunk_cap);
    let vocab_max = model.config.vocab_size.saturating_sub(1) as i32;

    {
        let (raw, emb_bytes, dst) = (
            model.embed_tokens_f16.as_slice(),
            hidden * 2,
            lbl_ws.x_hc.as_bytes_mut(),
        );
        for (t, &tok) in toks.iter().enumerate() {
            let clamped = tok.clamp(0, vocab_max);
            lbl_ws.clamped_toks[t] = clamped;
            let src_off = (clamped as usize) * emb_bytes;
            let src = &raw[src_off..src_off + emb_bytes];
            let base = t * 4 * emb_bytes;
            for s in 0..4 {
                dst[base + s * emb_bytes..base + (s + 1) * emb_bytes].copy_from_slice(src);
            }
        }
        if let Some(ref mm) = model.active_multimodal {
            mm.overlay_embeddings(pos_start, win_m, hidden, dst);
        }
    }
    let lbl_tok_hist = model.tok_hist;
    if let Some(rp) = model.ple.real_state_mut() {
        rp.cache.begin_direct_prefetch_tokens(
            &rp.backing,
            &rp.meta,
            lbl_tok_hist,
            &lbl_ws.clamped_toks[..win_m.min(64)],
            pos_start,
        )?;
    }

    let win_tok_hist = model.tok_hist;
    if n_layers > 0 {
        if ple_layer == 0 {
            model.tok_hist = win_tok_hist;
        }
        model.ev_route.reset()?;
        for c in 0..num_chunks {
            enqueue_chunk_phase_a(
                model,
                lbl_ws,
                0,
                c,
                chunk_cap,
                win_m,
                pos_start,
                true,
                c + 1 == num_chunks,
            )?;
        }
    }

    for l in 0..n_layers {
        model.ev_route.wait()?;
        let (gpu_wrote_lbl_out, has_cpu_cold) =
            run_lbl_phase_b(model, lbl_ws, l, win_m, num_chunks, chunk_cap)?;
        let is_last_layer = l + 1 == n_layers;
        if !is_last_layer {
            model.ev_route.reset()?;
        }
        for c in 0..num_chunks {
            run_lbl_phase_c_chunk(
                model,
                lbl_ws,
                l,
                c,
                chunk_cap,
                win_m,
                gpu_wrote_lbl_out,
                has_cpu_cold,
            )?;
            if !is_last_layer {
                if c == 0 && l + 1 == ple_layer {
                    model.tok_hist = win_tok_hist;
                }
                enqueue_chunk_phase_a(
                    model,
                    lbl_ws,
                    l + 1,
                    c,
                    chunk_cap,
                    win_m,
                    pos_start,
                    false,
                    c + 1 == num_chunks,
                )?;
            }
        }
    }

    let mut hist = win_tok_hist;
    for &t in &lbl_ws.clamped_toks[..win_m] {
        hist = [hist[1], t];
    }
    model.tok_hist = hist;
    if !compute_logits {
        model.runtime.compute()?.synchronize()?;
        return Ok((0, None));
    }
    let cm_last = win_m - (num_chunks - 1) * chunk_cap;
    run_last_token_lm_head(
        model,
        model.ws.x_hc.offset_bytes((cm_last - 1) * 4 * hidden * 2),
        want_logits,
    )
}

fn enqueue_chunk_phase_a(
    model: &mut LoadedModel,
    lbl_ws: &mut LblHostWorkspace,
    layer: usize,
    c: usize,
    chunk_cap: usize,
    win_m: usize,
    win_pos: usize,
    upload_xhc: bool,
    signal_route: bool,
) -> Result<(), EngineError> {
    let layers = std::sync::Arc::clone(&model.layers);
    let dl = &layers[layer];
    let (hidden, top_k) = (
        model.config.hidden_size as usize,
        model.config.num_experts_per_tok as usize,
    );
    let has_shared = dl.shared_gu_w.addr != 0;
    let c_off = c * chunk_cap;
    let cm = (win_m - c_off).min(chunk_cap);

    if upload_xhc {
        let list = model.runtime.compute()?;
        model.ws.x_hc.copy_h2d(
            &mut model.workspace_arena,
            list,
            &lbl_ws.x_hc,
            c_off * 4 * hidden * 2,
            cm * 4 * hidden * 2,
            None,
            &[],
        )?;
    }
    run_layer_pre_moe(
        model,
        layer,
        &lbl_ws.clamped_toks[c_off..c_off + cm],
        win_pos + c_off,
        layer == model.config.ple_layer as usize,
    )?;
    launch_router_and_shared(model, layer, cm)?;

    let list = model.runtime.compute()?;
    model.ws.x_hc.copy_d2h(
        &model.workspace_arena,
        list,
        &mut lbl_ws.x_hc,
        c_off * 4 * hidden * 2,
        cm * 4 * hidden * 2,
        None,
        &[],
    )?;
    model.ws.norm.copy_d2h(
        &model.workspace_arena,
        list,
        &mut lbl_ws.x_norm,
        c_off * hidden * 2,
        cm * hidden * 2,
        None,
        &[],
    )?;
    if dl.mlp_dhc.active {
        model.ws.hc_post.copy_d2h(
            &model.workspace_arena,
            list,
            &mut lbl_ws.mlp_post,
            c_off * 4 * 4,
            cm * 4 * 4,
            None,
            &[],
        )?;
    }
    if has_shared {
        model.ws.shared_out.copy_d2h(
            &model.workspace_arena,
            list,
            &mut lbl_ws.shared_out,
            c_off * hidden * 2,
            cm * hidden * 2,
            None,
            &[],
        )?;
        model.ws.shared_hc_post.copy_d2h(
            &model.workspace_arena,
            list,
            &mut lbl_ws.shared_hc_post,
            c_off * 4 * 4,
            cm * 4 * 4,
            None,
            &[],
        )?;
    }
    let wts_off = PREFILL_CHUNK_M * MAX_ROUTED_EXPERTS_CAP * 4;
    list.copy_d2h_at(
        &mut lbl_ws.routed_ids,
        c_off * top_k * 4,
        &model.d_prefill_routed_pack,
        0,
        cm * top_k * 4,
        None,
        &[],
    )?;
    list.copy_d2h_at(
        &mut lbl_ws.routed_wts,
        c_off * top_k * 4,
        &model.d_prefill_routed_pack,
        wts_off,
        cm * top_k * 4,
        None,
        &[],
    )?;
    list.copy_d2h_at(
        &mut lbl_ws.routed_keff,
        c_off * 4,
        &model.d_prefill_routed_pack,
        2 * wts_off,
        cm * 4,
        signal_route.then_some(&model.ev_route),
        &[],
    )?;
    Ok(())
}

fn run_lbl_phase_b(
    model: &mut LoadedModel,
    lbl_ws: &mut LblHostWorkspace,
    layer: usize,
    win_m: usize,
    num_chunks: usize,
    chunk_cap: usize,
) -> Result<(bool, bool), EngineError> {
    let layers = std::sync::Arc::clone(&model.layers);
    let dl = &layers[layer];
    let hidden = model.config.hidden_size as usize;
    let inter = model.config.moe_intermediate_size as usize;
    let top_k = model.config.num_experts_per_tok as usize;
    let num_e = model.config.num_experts as usize;
    let lcap = model.layer_hot_caps[layer];
    let (mut any_hot_wrote, mut hot_meta_used, mut hot_meta_cursor) =
        (false, [false, false], 0usize);

    {
        let sc = &mut model.moe_scratch;
        sc.cold_cnt[..num_e].fill(0);
        sc.cold_pairs.clear();
        let slot_row = &model.h_slot_table[layer * num_e..(layer + 1) * num_e];
        let ids_all: &[i32] =
            bytemuck::cast_slice(&lbl_ws.routed_ids.as_bytes()[..win_m * top_k * 4]);
        let wts_all: &[f32] =
            bytemuck::cast_slice(&lbl_ws.routed_wts.as_bytes()[..win_m * top_k * 4]);
        let keff_all: &[i32] = bytemuck::cast_slice(&lbl_ws.routed_keff.as_bytes()[..win_m * 4]);

        for c in 0..num_chunks {
            lbl_ws.chunk_has_hot[c] = false;
            let c_off = c * chunk_cap;
            let cm = (win_m - c_off).min(chunk_cap);
            sc.chunk_hot_cnt[..num_e].fill(0);
            sc.chunk_hot_hits.clear();

            for tl in 0..cm {
                let t = c_off + tl;
                let k_eff = (keff_all[t].max(0) as usize)
                    .min(top_k)
                    .min(MAX_ROUTED_EXPERTS_CAP);
                let row = t * top_k;
                model.residency.record_prefill_token(
                    layer as u32,
                    &ids_all[row..row + k_eff],
                    top_k as u32,
                )?;
                for j in 0..k_eff {
                    let eid = ids_all[row + j];
                    if eid < 0 || eid >= num_e as i32 {
                        continue;
                    }
                    let (eu, wt) = (eid as usize, wts_all[row + j]);
                    if lcap > 0 && slot_row[eu] >= 0 {
                        sc.chunk_hot_cnt[eu] += 1;
                        sc.chunk_hot_hits.push(ChunkHotHit {
                            tok: tl as u16,
                            eid: eu as u16,
                            wt,
                        });
                    } else {
                        sc.cold_cnt[eu] += 1;
                        sc.cold_pairs.push((t, eid, wt));
                    }
                }
            }

            if !sc.chunk_hot_hits.is_empty() && dl.hot_gu_qw.addr != 0 {
                let hbank = hot_meta_cursor & 1;
                hot_meta_cursor += 1;
                if hot_meta_used[hbank] {
                    lbl_ws.hot_meta_ev[hbank].wait()?;
                }
                let meta = MoeMetaMut::from_bytes_mut(
                    &mut lbl_ws.h_hot_meta[hbank].as_bytes_mut()[..SIZEOF_PREFILL_MOE_META],
                    PREFILL_META_MAX_GROUPS,
                    PREFILL_CHUNK_M,
                    cm,
                );
                let (mut n_hot_groups, mut next_pid) = (0usize, 0i32);
                for e in 0..num_e {
                    let cnt = sc.chunk_hot_cnt[e];
                    if cnt <= 0 || slot_row[e] < 0 {
                        continue;
                    }
                    sc.hot_grp_base[e] = n_hot_groups as i32;
                    sc.hot_pair_base[e] = next_pid;
                    sc.hot_cur[e] = 0;
                    for p in (0..cnt as usize).step_by(PREFILL_META_GROUP_STRIDE) {
                        if n_hot_groups >= PREFILL_META_MAX_GROUPS {
                            break;
                        }
                        meta.group_slots[n_hot_groups] = i32::from(slot_row[e]);
                        meta.group_tok_cnt[n_hot_groups] =
                            (cnt as usize - p).min(PREFILL_META_GROUP_STRIDE) as i32;
                        n_hot_groups += 1;
                    }
                    next_pid += cnt;
                }
                for &hh in &sc.chunk_hot_hits {
                    let eu = hh.eid as usize;
                    let pos_in_e = sc.hot_cur[eu] as usize;
                    sc.hot_cur[eu] += 1;
                    let g = (sc.hot_grp_base[eu] as usize) + pos_in_e / PREFILL_META_GROUP_STRIDE;
                    if g >= n_hot_groups {
                        continue;
                    }
                    let pid = sc.hot_pair_base[eu] + (pos_in_e as i32);
                    let goff =
                        g * PREFILL_META_GROUP_STRIDE + (pos_in_e % PREFILL_META_GROUP_STRIDE);
                    meta.group_tok_ids[goff] = i32::from(hh.tok);
                    meta.group_pair_ids[goff] = pid;
                    meta.group_tok_wts[goff] = hh.wt;
                    let tok_u = hh.tok as usize;
                    let th = meta.tok_hot_cnt[tok_u] as usize;
                    meta.tok_hot_pair_ids[tok_u * MAX_ROUTED_EXPERTS_CAP + th] = pid;
                    meta.tok_hot_cnt[tok_u] = (th + 1) as i32;
                }

                if n_hot_groups > 0 {
                    let list = model.runtime.compute()?;
                    model.ws.norm.copy_h2d(
                        &mut model.workspace_arena,
                        list,
                        &lbl_ws.x_norm,
                        c_off * hidden * 2,
                        cm * hidden * 2,
                        None,
                        &[],
                    )?;
                    lbl_ws.hot_meta_ev[hbank].reset()?;
                    list.copy_h2d(
                        &mut model.d_prefill_moe_meta,
                        &lbl_ws.h_hot_meta[hbank],
                        SIZEOF_PREFILL_MOE_META,
                        Some(&lbl_ws.hot_meta_ev[hbank]),
                        &[],
                    )?;
                    hot_meta_used[hbank] = true;
                    launch_hot_moe_chunk(
                        &model.catalog,
                        list,
                        dl,
                        &model.ws,
                        &model.d_prefill_moe_meta,
                        &model.config,
                        model.gu_quant,
                        model.dn_quant,
                        cm,
                        n_hot_groups,
                    )?;
                    model.ws.moe_out.copy_d2h(
                        &model.workspace_arena,
                        list,
                        &mut lbl_ws.hot_out,
                        c_off * hidden * 2,
                        cm * hidden * 2,
                        None,
                        &[],
                    )?;
                    lbl_ws.chunk_has_hot[c] = true;
                    any_hot_wrote = true;
                }
            }
        }
        sc.build_csr_cold(num_e);
    }

    let bank_experts = (model.pcie_miss_cap / 2).max(1);
    let lbl_io_us =
        (2.0 + if any_hot_wrote { 1.0 } else { 0.0 }) * ((win_m * hidden * 2) as f64) / 22950.0;
    partition_cold_experts(model, layer, lbl_io_us, bank_experts)?;
    {
        let sc = &mut model.moe_scratch;
        sc.gpu_cold_list.clear();
        for e in 0..num_e {
            let c = sc.cold_cnt[e];
            if c > 0 && sc.gpu_cold_mask[e] != 0 {
                sc.gpu_cold_list.push(GpuColdEntry {
                    eid: e,
                    off: sc.cold_off[e] as usize,
                    cnt: c as usize,
                });
            }
        }
        if any_hot_wrote && !sc.gpu_cold_list.is_empty() {
            let hot_bytes = lbl_ws.hot_out.as_bytes_mut();
            for (c, &has_hot) in lbl_ws.chunk_has_hot[..num_chunks].iter().enumerate() {
                if !has_hot {
                    let c_off = c * chunk_cap;
                    let cm = (win_m - c_off).min(chunk_cap);
                    hot_bytes[c_off * hidden * 2..(c_off + cm) * hidden * 2].fill(0);
                }
            }
        }
    }

    let io_slice_bytes = align256(win_m * hidden * 2);
    let meta_in_xhc = model.ws.x_hc.alloc.size >= SIZEOF_LBL_MOE_WAVE_META;
    let off_pair = 2 * io_slice_bytes
        + if meta_in_xhc {
            0
        } else {
            align256(SIZEOF_LBL_MOE_WAVE_META)
        };
    let mut max_wave_pairs = (chunk_cap * top_k)
        .min((model.ws.moe_pair_out.alloc.size - off_pair) / (hidden * 2))
        .min(LBL_META_MAX_GROUPS * PREFILL_META_GROUP_STRIDE);
    if max_wave_pairs >= 16 {
        max_wave_pairs &= !7;
    }

    let (gpu_wrote_lbl_out, has_cpu_cold) = run_cold_waves_core(
        &model.cpu_engine,
        &model.catalog,
        &mut model.runtime,
        &mut model.workspace_arena,
        &model.host_layers[layer],
        &model.moe_scratch,
        [
            model.ws.pcie_gu_qw,
            model.ws.pcie_gu_sc,
            model.ws.pcie_dn_qw,
            model.ws.pcie_dn_sc,
        ],
        [model.ws.pcie_gu_gs, model.ws.pcie_dn_gs],
        (
            &model.layer_experts_gu_gs[layer],
            &model.layer_experts_dn_gs[layer],
        ),
        model.ws.moe_mid,
        &mut model.h_pcie_stage,
        &model.ev_dma,
        &model.ev_wave_compute,
        &model.ev_wave_meta,
        model.gu_quant,
        model.dn_quant,
        [
            model.gu_qw_u32 * 4,
            model.gu_sc_bytes,
            model.dn_qw_u32 * 4,
            model.dn_sc_bytes,
        ],
        (model.config.swiglu_gate_cap, model.config.swiglu_up_cap),
        (hidden, inter, num_e, bank_experts),
        ColdWaveTargets {
            total_m: win_m,
            chunk_cap,
            top_k,
            prior_wrote_initial: any_hot_wrote,
            upload_x_norm: true,
            upload_hot_out: any_hot_wrote,
            download_moe_out: true,
            d_x_norm: model.ws.moe_pair_out,
            d_moe_out: model.ws.moe_pair_out.offset_bytes(io_slice_bytes),
            d_pair_out: model.ws.moe_pair_out.offset_bytes(off_pair),
            d_meta: MetaDst::ArenaSlice(if meta_in_xhc {
                model.ws.x_hc
            } else {
                model.ws.moe_pair_out.offset_bytes(2 * io_slice_bytes)
            }),
            max_groups: LBL_META_MAX_GROUPS,
            max_m: LBL_WINDOW_TOKENS,
            meta_bytes: SIZEOF_LBL_MOE_WAVE_META,
            max_wave_pairs,
            x_norm_buf: &lbl_ws.x_norm,
            y_cpu_buf: &mut lbl_ws.y_cpu,
            hot_out_buf: Some(&mut lbl_ws.hot_out),
            h_wave_meta: &mut lbl_ws.h_wave_meta,
        },
    )?;

    for b in 0..2 {
        if hot_meta_used[b] {
            lbl_ws.hot_meta_ev[b].wait()?;
        }
    }
    Ok((gpu_wrote_lbl_out, has_cpu_cold))
}

fn run_lbl_phase_c_chunk(
    model: &mut LoadedModel,
    lbl_ws: &LblHostWorkspace,
    layer: usize,
    c: usize,
    chunk_cap: usize,
    win_m: usize,
    gpu_wrote_lbl_out: bool,
    has_cpu_cold: bool,
) -> Result<(), EngineError> {
    let dl = &model.layers[layer];
    let hidden = model.config.hidden_size as usize;
    let has_shared = dl.shared_gu_w.addr != 0;
    let c_off = c * chunk_cap;
    let cm = (win_m - c_off).min(chunk_cap);
    let list = model.runtime.compute()?;

    model.ws.x_hc.copy_h2d(
        &mut model.workspace_arena,
        list,
        &lbl_ws.x_hc,
        c_off * 4 * hidden * 2,
        cm * 4 * hidden * 2,
        None,
        &[],
    )?;
    let mlp_post = if dl.mlp_dhc.active {
        model.ws.hc_post.copy_h2d(
            &mut model.workspace_arena,
            list,
            &lbl_ws.mlp_post,
            c_off * 4 * 4,
            cm * 4 * 4,
            None,
            &[],
        )?;
        model.ws.hc_post.addr
    } else {
        dl.mlp_hc_post.addr
    };
    if has_shared {
        model.ws.shared_out.copy_h2d(
            &mut model.workspace_arena,
            list,
            &lbl_ws.shared_out,
            c_off * hidden * 2,
            cm * hidden * 2,
            None,
            &[],
        )?;
        model.ws.shared_hc_post.copy_h2d(
            &mut model.workspace_arena,
            list,
            &lbl_ws.shared_hc_post,
            c_off * 4 * 4,
            cm * 4 * 4,
            None,
            &[],
        )?;
    }
    let mut chunk_has_moe = gpu_wrote_lbl_out || lbl_ws.chunk_has_hot[c];
    if chunk_has_moe {
        model.ws.moe_out.copy_h2d(
            &mut model.workspace_arena,
            list,
            &lbl_ws.hot_out,
            c_off * hidden * 2,
            cm * hidden * 2,
            None,
            &[],
        )?;
    }
    let y_cpu_add = if has_cpu_cold {
        if chunk_has_moe {
            model.ws.y_cpu.copy_h2d(
                &mut model.workspace_arena,
                list,
                &lbl_ws.y_cpu,
                c_off * hidden * 2,
                cm * hidden * 2,
                None,
                &[],
            )?;
            true
        } else {
            model.ws.moe_out.copy_h2d(
                &mut model.workspace_arena,
                list,
                &lbl_ws.y_cpu,
                c_off * hidden * 2,
                cm * hidden * 2,
                None,
                &[],
            )?;
            chunk_has_moe = true;
            false
        }
    } else {
        false
    };
    inject_mlp_hc(model, layer, cm, chunk_has_moe, y_cpu_add, mlp_post)
}

//! Chunked (`M <= 512`) and Layer-by-Layer (`LBL`, `win_m <= 4096`) MoE prefill dispatch
//! with zero-alloc CSR routing, full-resident GPU fast path, and 2-bank PCIe wave overlap.

use xedeek_core::ModelConfig;
use xedeek_l0::{ImmediateList, PinnedHostBuffer};

use super::waves::{align256, dispatch_grouped_moe, run_cold_waves, ColdWaveMode, MoeLaunchCtx};
use super::{
    advance_tok_hist, d2h_slice, h2d_slice, inject_mlp_hc, record_meta_pair, run_layer_pre_moe,
    stage_cpu_moe_residual, NO_WAIT,
};
use crate::flash_next::kernels::{moe_router_512_topk, moe_router_512_topk_prefill};
use crate::flash_next::model_types::{DevSlice, LoadedModel};
use crate::flash_next::moe_packs::{
    moe_meta_addrs, routed_pack_slices, ChunkHotHit, LblHostWorkspace, MoeMetaMut,
    PrefillMoeScratch, LBL_WINDOW_TOKENS, MAX_ROUTED_EXPERTS_CAP, PREFILL_META_GROUP_STRIDE,
    PREFILL_META_MAX_GROUPS, SIZEOF_LBL_MOE_WAVE_META, SIZEOF_PREFILL_MOE_META,
    SIZEOF_PREFILL_ROUTED_PACK,
};
use crate::flash_next::prep::budget::PREFILL_CHUNK_M;
use crate::flash_next::runtime_ops::ensure_kv_backing_for_range;
use crate::flash_next::runtime_ple_lm::run_last_token_lm_head;
use crate::lm_head::dispatch_shared_gu_silu;
use crate::policy::ExpertResidencyTracker;
use crate::EngineError;

/// Tight pigeonhole upper bound on 8-token MoE groups when routing `m` tokens across
/// `num_experts` with `top_k` selections per token:
/// `sum_e ceil(c_e / 8) <= floor((7 * min(num_experts, m * top_k) + m * top_k) / 8)`.
#[must_use]
pub(crate) fn resident_prefill_max_groups(m: usize, top_k: usize, num_experts: usize) -> usize {
    let total_pairs = m.saturating_mul(top_k);
    if total_pairs == 0 || num_experts == 0 {
        return 0;
    }
    let active_e = num_experts.min(total_pairs);
    ((7 * active_e + total_pairs) / PREFILL_META_GROUP_STRIDE).clamp(1, PREFILL_META_MAX_GROUPS)
}

#[inline]
fn routed_pack_addrs(model: &LoadedModel) -> (u64, u64, u64) {
    let stride = (PREFILL_CHUNK_M * MAX_ROUTED_EXPERTS_CAP * 4) as u64;
    let base = model.d_prefill_routed_pack.device_addr();
    (base, base + stride, base + 2 * stride)
}

fn launch_hot_moe_chunk(
    model: &mut LoadedModel,
    layer: usize,
    m: usize,
    ng: usize,
) -> Result<(), EngineError> {
    let (dl, ws) = (&model.layers[layer], model.ws);
    let q = (model.gu_quant, model.dn_quant);
    let ctx = MoeLaunchCtx::new(&model.catalog, &model.config, q, ws.moe_mid.addr);
    let w = [
        dl.hot_gu_qw.addr,
        dl.hot_gu_sc.addr,
        dl.hot_gu_gs.addr,
        dl.hot_dn_qw.addr,
        dl.hot_dn_sc.addr,
        dl.hot_dn_gs.addr,
    ];
    let io = [ws.norm.addr, ws.moe_pair_out.addr, ws.moe_out.addr];
    let md = model.d_prefill_moe_meta.device_addr();
    let meta = (md, PREFILL_META_MAX_GROUPS, PREFILL_CHUNK_M);
    let cnt = (m as i32, ng as i32, false);
    dispatch_grouped_moe(&ctx, model.runtime.compute()?, w, io, meta, cnt)
}

fn route_chunk_tokens<F>(
    residency: &mut ExpertResidencyTracker,
    sc: &mut PrefillMoeScratch,
    slot_row: &[i16],
    cfg: &ModelConfig,
    spec: (usize, bool, usize, usize),
    pack: (&[i32], &[f32], &[i32]),
    mut on_hot: F,
) -> Result<(), EngineError>
where
    F: FnMut(&mut PrefillMoeScratch, usize, usize, i16, f32),
{
    let ((layer, can_hot, tok_base, cm), (ids, wts, keff)) = (spec, pack);
    let (num_e, top_k) = (cfg.num_experts as usize, cfg.num_experts_per_tok as usize);
    for tl in 0..cm {
        let t = tok_base + tl;
        let k_eff = (keff[t].max(0) as usize)
            .min(top_k)
            .min(MAX_ROUTED_EXPERTS_CAP);
        let row = t * top_k;
        residency.record_prefill_token(layer as u32, &ids[row..row + k_eff], top_k as u32)?;
        for j in 0..k_eff {
            let eid = ids[row + j];
            if eid < 0 || eid >= num_e as i32 {
                continue;
            }
            let (eu, wt) = (eid as usize, wts[row + j]);
            let slot = if can_hot { slot_row[eu] } else { -1 };
            if slot >= 0 {
                on_hot(sc, tl, eu, slot, wt);
            } else {
                sc.cold_cnt[eu] += 1;
                sc.cold_pairs.push((t, eid, wt));
            }
        }
    }
    Ok(())
}

fn launch_router_only(model: &mut LoadedModel, layer: usize, m: usize) -> Result<(), EngineError> {
    let layers = std::sync::Arc::clone(&model.layers);
    let (dl, cfg, ws) = (&layers[layer], &model.config, model.ws);
    let (h, h_i, tk, tk_i, ne) = (
        cfg.hidden_size as usize,
        cfg.hidden_size as i32,
        cfg.num_experts_per_tok as usize,
        cfg.num_experts_per_tok as i32,
        cfg.num_experts as i32,
    );
    let (has_sh, dhc) = (dl.shared_gu_w.addr != 0, dl.mlp_dhc.active);
    let mlp_post = if dhc {
        ws.hc_post.addr
    } else {
        dl.mlp_hc_post.addr
    };
    let (b_ids, b_wts, b_keff) = routed_pack_addrs(model);
    let (cat, list) = (&model.catalog, model.runtime.compute()?);
    let prefill = m > 8 && m <= PREFILL_CHUNK_M;
    let step = if prefill { m } else { 8 };
    let router_fn = if prefill {
        moe_router_512_topk_prefill::<ImmediateList>
    } else {
        moe_router_512_topk::<ImmediateList>
    };
    let (rw, rb, rl, sg, sig, nrm, rsc, bcast) = (
        dl.router_w.addr,
        dl.router_bias.opt_addr(),
        ws.router_logits.addr,
        dl.shared_gate_w.opt_addr(),
        cfg.router_use_sigmoid,
        cfg.norm_topk_prob,
        cfg.route_scale,
        !dhc,
    );
    for off in (0..m).step_by(step) {
        let sm = (m - off).min(step) as i32;
        let x = ws.norm.offset_bytes(off * h * 2).addr;
        let (oi, ow, ok) = (
            b_ids + (off * tk * 4) as u64,
            b_wts + (off * tk * 4) as u64,
            Some(b_keff + (off * 4) as u64),
        );
        let po = Some(if dhc {
            mlp_post + (off * 16) as u64
        } else {
            mlp_post
        });
        let sp = has_sh.then_some(ws.shared_hc_post.offset_bytes(off * 16).addr);
        router_fn(
            cat, list, x, rw, rb, rl, oi, ow, ok, ne, h_i, tk_i, sig, nrm, rsc, 1.0, tk_i, sg, po,
            sp, sm, bcast,
        )?;
    }
    Ok(())
}

fn launch_shared_only(model: &mut LoadedModel, layer: usize, m: usize) -> Result<(), EngineError> {
    let dl = &model.layers[layer];
    if dl.shared_gu_w.addr == 0 {
        return Ok(());
    }
    let (cat, ws, list, seq) = (
        &model.catalog,
        model.ws,
        model.runtime.compute()?,
        model.nvfp4_seq.as_ref(),
    );
    let (q, x, w, s, gs, mid, out) = (
        dl.shared_gu_quant,
        ws.norm.addr,
        dl.shared_gu_w.addr,
        dl.shared_gu_s.addr,
        dl.shared_gu_gs.addr,
        ws.shared_mid.addr,
        ws.shared_out.addr,
    );
    let (m_i, si, hi) = (
        m as i32,
        model.config.shared_inter.max(128) as i32,
        model.config.hidden_size as i32,
    );
    dispatch_shared_gu_silu(cat, list, q, x, w, s, gs, seq, mid, m_i, si, hi)?;
    Ok(dl.shared_dn.linear_f16(cat, list, mid, out, m_i)?)
}

pub(super) fn run_moe_prefill(
    model: &mut LoadedModel,
    layer: usize,
    m: usize,
) -> Result<(), EngineError> {
    let (h, top_k, num_e, lcap) = (
        model.config.hidden_size as usize,
        model.config.num_experts_per_tok as usize,
        model.config.num_experts as usize,
        model.layer_hot_caps[layer],
    );
    let mlp_post = if model.layers[layer].mlp_dhc.active {
        model.ws.hc_post.addr
    } else {
        model.layers[layer].mlp_hc_post.addr
    };

    // Zero-sync full-resident fast path: build `PrefillMoeMeta` on GPU directly from router outputs.
    if (lcap as usize) >= num_e
        && m <= PREFILL_CHUNK_M
        && num_e <= 512
        && top_k <= MAX_ROUTED_EXPERTS_CAP
    {
        let max_g = resident_prefill_max_groups(m, top_k, num_e);
        if max_g > 0 {
            launch_router_only(model, layer, m)?;
            launch_shared_only(model, layer, m)?;
            let (bi, bw, bk) = routed_pack_addrs(model);
            let sr = model.d_slot_table.device_addr() + (layer * num_e * 2) as u64;
            let a = moe_meta_addrs(
                model.d_prefill_moe_meta.device_addr(),
                PREFILL_META_MAX_GROUPS,
                PREFILL_CHUNK_M,
            );
            {
                let (l, ok) = (model.runtime.compute()?, Some(bk));
                let (sl, cn, ti, pi, wt, hc, hp) =
                    (a.slots, a.cnt, a.tids, a.pids, a.wts, a.hcnt, a.hpids);
                let (mi, nei, tki, mgi) = (m as i32, num_e as i32, top_k as i32, max_g as i32);
                xedeek_l0::MoeKernels::new(&model.catalog).moe_build_prefill_hot_meta_dev(
                    l, bi, bw, ok, sr, sl, cn, ti, pi, wt, hc, hp, mi, nei, tki, mgi, None, NO_WAIT,
                )?;
            }
            launch_hot_moe_chunk(model, layer, m, max_g)?;
            return inject_mlp_hc(model, layer, m, true, false, mlp_post);
        }
    }

    launch_router_only(model, layer, m)?;
    {
        let (a, l, ws) = (&model.workspace_arena, model.runtime.compute()?, model.ws);
        model.ev_route.reset()?;
        d2h_slice(a, l, ws.norm, &mut model.h_x_norm, 0, m * h * 2)?;
        let (hp, dp, ev) = (
            &mut model.h_prefill_routed_pack,
            &model.d_prefill_routed_pack,
            Some(&model.ev_route),
        );
        l.copy_d2h(hp, dp, SIZEOF_PREFILL_ROUTED_PACK, ev, NO_WAIT)?;
    }
    launch_shared_only(model, layer, m)?;
    model.ev_route.wait()?;

    let num_groups = {
        let pack = routed_pack_slices(
            &model.h_prefill_routed_pack.as_bytes()[..SIZEOF_PREFILL_ROUTED_PACK],
        );
        let mb = &mut model.h_prefill_moe_meta.as_bytes_mut()[..SIZEOF_PREFILL_MOE_META];
        let mut meta = MoeMetaMut::from_bytes_mut(mb, PREFILL_META_MAX_GROUPS, PREFILL_CHUNK_M, m);
        model.moe_scratch.hot_eid_to_grp[..num_e].fill(-1);
        model.moe_scratch.cold_cnt[..num_e].fill(0);
        model.moe_scratch.cold_pairs.clear();
        let (mut ng, mut pair_cur) = (0usize, 0i32);
        let (sr, spec) = (
            &model.h_slot_table[layer * num_e..(layer + 1) * num_e],
            (layer, lcap > 0, 0, m),
        );
        let on_hot = |sc: &mut PrefillMoeScratch, tl, eu, slot, wt| {
            let mut g = sc.hot_eid_to_grp[eu];
            if g < 0 || meta.group_tok_cnt[g as usize] >= PREFILL_META_GROUP_STRIDE as i32 {
                if ng >= PREFILL_META_MAX_GROUPS {
                    return;
                }
                g = ng as i16;
                ng += 1;
                sc.hot_eid_to_grp[eu] = g;
                (meta.group_slots[g as usize], meta.group_tok_cnt[g as usize]) =
                    (i32::from(slot), 0);
            }
            let gu = g as usize;
            let pos = meta.group_tok_cnt[gu] as usize;
            meta.group_tok_cnt[gu] = (pos + 1) as i32;
            record_meta_pair(
                &mut meta,
                gu * PREFILL_META_GROUP_STRIDE + pos,
                tl,
                pair_cur,
                wt,
            );
            pair_cur += 1;
        };
        route_chunk_tokens(
            &mut model.residency,
            &mut model.moe_scratch,
            sr,
            &model.config,
            spec,
            pack,
            on_hot,
        )?;
        model.moe_scratch.build_csr_cold(num_e);
        ng
    };

    let mut gpu_wrote = false;
    if num_groups > 0 {
        {
            let l = model.runtime.compute()?;
            let (dm, hm) = (&mut model.d_prefill_moe_meta, &model.h_prefill_moe_meta);
            l.copy_h2d(dm, hm, SIZEOF_PREFILL_MOE_META, None, NO_WAIT)?;
        }
        launch_hot_moe_chunk(model, layer, m, num_groups)?;
        gpu_wrote = true;
    }

    let mode = ColdWaveMode::Chunk(m, gpu_wrote, (num_groups as f64) * 1.5);
    let (gpu_cold, has_cpu) = run_cold_waves(model, layer, mode)?;
    gpu_wrote |= gpu_cold;
    let (_, yc) = stage_cpu_moe_residual(model, None, 0, m * h * 2, has_cpu, gpu_wrote, true)?;
    inject_mlp_hc(model, layer, m, true, yc, mlp_post)
}

#[derive(Clone, Copy)]
struct LblWin {
    m: usize,
    cap: usize,
    pos: usize,
    chunks: usize,
}

impl LblWin {
    #[inline]
    fn slice(self, c: usize) -> (usize, usize) {
        let o = c * self.cap;
        (o, (self.m - o).min(self.cap))
    }
}

/// Returns the maximum LBL window token count supported by `phase` scratch memory.
pub(super) fn max_lbl_window_tokens(model: &LoadedModel) -> usize {
    let (h, tk, pb) = (
        model.config.hidden_size as usize,
        model.config.num_experts_per_tok as usize,
        model.ws.moe_pair_out.alloc.size,
    );
    if h == 0 || tk == 0 {
        return PREFILL_CHUNK_M;
    }
    let meta_b = usize::from(model.ws.x_hc.alloc.size < SIZEOF_LBL_MOE_WAVE_META)
        * align256(SIZEOF_LBL_MOE_WAVE_META);
    let min_pair = align256(128 * h * 2);
    (1..=LBL_WINDOW_TOKENS / PREFILL_CHUNK_M)
        .rev()
        .map(|k| k * PREFILL_CHUNK_M)
        .find(|&w| 2 * align256(w * h * 2) + meta_b + min_pair <= pb)
        .unwrap_or(PREFILL_CHUNK_M)
}

/// Runs a macro-window (`win_m <= 4096`) in Layer-by-Layer (`for l in 0..n_layers`) order.
pub(super) fn run_lbl_window(
    model: &mut LoadedModel,
    toks: &[i32],
    pos_start: usize,
    compute_logits: bool,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    ensure_kv_backing_for_range(model, pos_start, toks.len())?;
    let cap = model.prefill_chunk_m.clamp(1, PREFILL_CHUNK_M);
    let want = toks
        .len()
        .div_ceil(cap)
        .saturating_mul(cap)
        .clamp(cap, LBL_WINDOW_TOKENS);
    let mut lbl_ws = if let Some(mut ws) = model.lbl_ws.take().filter(|w| w.cap_w >= want) {
        ws.chunk_has_hot.resize(want.div_ceil(cap), false);
        ws
    } else {
        model.runtime.compute()?.synchronize()?;
        let (h, tk) = (
            model.config.hidden_size as usize,
            (model.config.num_experts_per_tok as usize).max(1),
        );
        LblHostWorkspace::alloc(&model.runtime, want, cap, h, tk)?
    };
    let win = LblWin {
        m: toks.len(),
        cap,
        pos: pos_start,
        chunks: toks.len().div_ceil(cap),
    };

    let res = (|| -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let (h, nl, ple_l) = (
            model.config.hidden_size as usize,
            model.layers.len(),
            model.config.ple_layer as usize,
        );
        let vmax = model.config.vocab_size.saturating_sub(1) as i32;
        {
            let (raw, emb_b, dst) = (
                model.embed_tokens_f16.as_slice(),
                h * 2,
                lbl_ws.x_hc.as_bytes_mut(),
            );
            for (t, &tok) in toks.iter().enumerate() {
                let c = tok.clamp(0, vmax);
                lbl_ws.clamped_toks[t] = c;
                let src = &raw[(c as usize) * emb_b..(c as usize + 1) * emb_b];
                for s in 0..4 {
                    let b = (t * 4 + s) * emb_b;
                    dst[b..b + emb_b].copy_from_slice(src);
                }
            }
            if let Some(ref mm) = model.active_multimodal {
                mm.overlay_embeddings(pos_start, win.m, h, dst);
            }
        }
        let win_hist = model.tok_hist;
        if let Some(rp) = model.ple.real_state_mut() {
            let ct = &lbl_ws.clamped_toks[..win.m.min(64)];
            rp.cache.begin_direct_prefetch_tokens(
                &rp.backing,
                &rp.meta,
                win_hist,
                ct,
                pos_start,
            )?;
        }
        if nl > 0 {
            if ple_l == 0 {
                model.tok_hist = win_hist;
            }
            model.ev_route.reset()?;
            for c in 0..win.chunks {
                lbl_phase_a(model, &mut lbl_ws, win, 0, c, true)?;
            }
        }
        for l in 0..nl {
            model.ev_route.wait()?;
            let (gpu_wrote, has_cpu) = lbl_phase_b(model, &mut lbl_ws, win, l)?;
            let is_last = l + 1 == nl;
            if !is_last {
                model.ev_route.reset()?;
            }
            for c in 0..win.chunks {
                let (dl, (co, cm), ws) = (&model.layers[l], win.slice(c), model.ws);
                let (has_sh, mlp_dhc, static_post) = (
                    dl.shared_gu_w.addr != 0,
                    dl.mlp_dhc.active,
                    dl.mlp_hc_post.addr,
                );
                let gw = gpu_wrote || lbl_ws.chunk_has_hot[c];
                let mlp_post = {
                    let (a, li) = (&mut model.workspace_arena, model.runtime.compute()?);
                    let mut h2d = |d: DevSlice, s: &PinnedHostBuffer, st| {
                        h2d_slice(a, li, d, s, co * st, cm * st)
                    };
                    h2d(ws.x_hc, &lbl_ws.x_hc, 8 * h)?;
                    let post = if mlp_dhc {
                        h2d(ws.hc_post, &lbl_ws.mlp_post, 16)?;
                        ws.hc_post.addr
                    } else {
                        static_post
                    };
                    if has_sh {
                        h2d(ws.shared_out, &lbl_ws.shared_out, 2 * h)?;
                        h2d(ws.shared_hc_post, &lbl_ws.shared_hc_post, 16)?;
                    }
                    if gw {
                        h2d(ws.moe_out, &lbl_ws.hot_out, 2 * h)?;
                    }
                    post
                };
                let (yc, xoff, xlen) = (Some(&lbl_ws.y_cpu), co * 2 * h, cm * 2 * h);
                let (has_moe, yc_add) =
                    stage_cpu_moe_residual(model, yc, xoff, xlen, has_cpu, gw, false)?;
                inject_mlp_hc(model, l, cm, has_moe, yc_add, mlp_post)?;
                if !is_last {
                    if c == 0 && l + 1 == ple_l {
                        model.tok_hist = win_hist;
                    }
                    lbl_phase_a(model, &mut lbl_ws, win, l + 1, c, false)?;
                }
            }
        }
        model.tok_hist = win_hist;
        advance_tok_hist(model, 0, &lbl_ws.clamped_toks[..win.m]);
        if !compute_logits {
            model.runtime.compute()?.synchronize()?;
            return Ok((0, None));
        }
        let last_hc = model
            .ws
            .x_hc
            .offset_bytes((win.slice(win.chunks - 1).1 - 1) * 8 * h);
        run_last_token_lm_head(model, last_hc, want_logits)
    })();
    model.lbl_ws = Some(lbl_ws);
    res
}

fn lbl_phase_a(
    model: &mut LoadedModel,
    lbl_ws: &mut LblHostWorkspace,
    win: LblWin,
    layer: usize,
    c: usize,
    upload_xhc: bool,
) -> Result<(), EngineError> {
    let dl = &model.layers[layer];
    let (has_sh, mlp_dhc) = (dl.shared_gu_w.addr != 0, dl.mlp_dhc.active);
    let (h, tk, (co, cm), ws) = (
        model.config.hidden_size as usize,
        model.config.num_experts_per_tok as usize,
        win.slice(c),
        model.ws,
    );

    if upload_xhc {
        let (a, l) = (&mut model.workspace_arena, model.runtime.compute()?);
        h2d_slice(a, l, ws.x_hc, &lbl_ws.x_hc, co * 8 * h, cm * 8 * h)?;
    }
    let adv = layer == model.config.ple_layer as usize;
    run_layer_pre_moe(
        model,
        layer,
        &lbl_ws.clamped_toks[co..co + cm],
        win.pos + co,
        adv,
    )?;
    launch_router_only(model, layer, cm)?;
    launch_shared_only(model, layer, cm)?;

    let (a, l) = (&model.workspace_arena, model.runtime.compute()?);
    let mut d2h =
        |s: DevSlice, d: &mut PinnedHostBuffer, st| d2h_slice(a, l, s, d, co * st, cm * st);
    d2h(ws.x_hc, &mut lbl_ws.x_hc, 8 * h)?;
    d2h(ws.norm, &mut lbl_ws.x_norm, 2 * h)?;
    if mlp_dhc {
        d2h(ws.hc_post, &mut lbl_ws.mlp_post, 16)?;
    }
    if has_sh {
        d2h(ws.shared_out, &mut lbl_ws.shared_out, 2 * h)?;
        d2h(ws.shared_hc_post, &mut lbl_ws.shared_hc_post, 16)?;
    }
    let woff = PREFILL_CHUNK_M * MAX_ROUTED_EXPERTS_CAP * 4;
    let (pk, sig) = (
        &model.d_prefill_routed_pack,
        (c + 1 == win.chunks).then_some(&model.ev_route),
    );
    for (dst, doff, soff, len, ev) in [
        (&mut lbl_ws.routed_ids, co * tk * 4, 0, cm * tk * 4, None),
        (&mut lbl_ws.routed_wts, co * tk * 4, woff, cm * tk * 4, None),
        (&mut lbl_ws.routed_keff, co * 4, 2 * woff, cm * 4, sig),
    ] {
        l.copy_d2h_at(dst, doff, pk, soff, len, ev, NO_WAIT)?;
    }
    Ok(())
}

fn lbl_phase_b(
    model: &mut LoadedModel,
    lbl_ws: &mut LblHostWorkspace,
    win: LblWin,
    layer: usize,
) -> Result<(bool, bool), EngineError> {
    let (h, tk, num_e, lcap) = (
        model.config.hidden_size as usize,
        model.config.num_experts_per_tok as usize,
        model.config.num_experts as usize,
        model.layer_hot_caps[layer],
    );
    let can_hot = lcap > 0 && model.layers[layer].hot_gu_qw.addr != 0;
    let (mut any_hot, mut hm_used, mut hm_cur) = (false, [false, false], 0usize);

    model.moe_scratch.cold_cnt[..num_e].fill(0);
    model.moe_scratch.cold_pairs.clear();
    let pack = (
        bytemuck::cast_slice::<u8, i32>(&lbl_ws.routed_ids.as_bytes()[..win.m * tk * 4]),
        bytemuck::cast_slice::<u8, f32>(&lbl_ws.routed_wts.as_bytes()[..win.m * tk * 4]),
        bytemuck::cast_slice::<u8, i32>(&lbl_ws.routed_keff.as_bytes()[..win.m * 4]),
    );
    for c in 0..win.chunks {
        lbl_ws.chunk_has_hot[c] = false;
        let (co, cm) = win.slice(c);
        model.moe_scratch.chunk_hot_cnt[..num_e].fill(0);
        model.moe_scratch.chunk_hot_hits.clear();
        let sr = &model.h_slot_table[layer * num_e..(layer + 1) * num_e];
        let spec = (layer, lcap > 0, co, cm);
        let on_hot = |sc: &mut PrefillMoeScratch, tl, eu, _, wt| {
            sc.chunk_hot_cnt[eu] += 1;
            sc.chunk_hot_hits.push(ChunkHotHit {
                tok: tl as u16,
                eid: eu as u16,
                wt,
            });
        };
        let (res, sc, cfg) = (&mut model.residency, &mut model.moe_scratch, &model.config);
        route_chunk_tokens(res, sc, sr, cfg, spec, pack, on_hot)?;
        if !can_hot || model.moe_scratch.chunk_hot_hits.is_empty() {
            continue;
        }
        let hbank = hm_cur & 1;
        hm_cur += 1;
        if hm_used[hbank] {
            lbl_ws.hot_meta_ev[hbank].wait()?;
        }
        let sc = &mut model.moe_scratch;
        let mb = &mut lbl_ws.h_hot_meta[hbank].as_bytes_mut()[..SIZEOF_PREFILL_MOE_META];
        let mut meta = MoeMetaMut::from_bytes_mut(mb, PREFILL_META_MAX_GROUPS, PREFILL_CHUNK_M, cm);
        let (mut ng, mut next_pid) = (0usize, 0i32);
        for (e, (&cnt, &slot)) in sc.chunk_hot_cnt[..num_e]
            .iter()
            .zip(&sr[..num_e])
            .enumerate()
        {
            if cnt <= 0 || slot < 0 {
                continue;
            }
            (sc.hot_grp_base[e], sc.hot_pair_base[e], sc.hot_cur[e]) = (ng as i32, next_pid, 0);
            for p in (0..cnt as usize).step_by(PREFILL_META_GROUP_STRIDE) {
                if ng >= PREFILL_META_MAX_GROUPS {
                    break;
                }
                meta.group_slots[ng] = i32::from(slot);
                meta.group_tok_cnt[ng] = (cnt as usize - p).min(PREFILL_META_GROUP_STRIDE) as i32;
                ng += 1;
            }
            next_pid += cnt;
        }
        for &hh in &sc.chunk_hot_hits {
            let (eu, pos) = (hh.eid as usize, sc.hot_cur[hh.eid as usize] as usize);
            sc.hot_cur[eu] += 1;
            let g = (sc.hot_grp_base[eu] as usize) + pos / PREFILL_META_GROUP_STRIDE;
            if g < ng {
                let goff = g * PREFILL_META_GROUP_STRIDE + (pos % PREFILL_META_GROUP_STRIDE);
                let pid = sc.hot_pair_base[eu] + pos as i32;
                record_meta_pair(&mut meta, goff, hh.tok as usize, pid, hh.wt);
            }
        }
        if ng > 0 {
            let (ws, xoff, xlen) = (model.ws, co * 2 * h, cm * 2 * h);
            {
                let (a, l) = (&mut model.workspace_arena, model.runtime.compute()?);
                h2d_slice(a, l, ws.norm, &lbl_ws.x_norm, xoff, xlen)?;
                lbl_ws.hot_meta_ev[hbank].reset()?;
                let (dm, hm, ev) = (
                    &mut model.d_prefill_moe_meta,
                    &lbl_ws.h_hot_meta[hbank],
                    Some(&lbl_ws.hot_meta_ev[hbank]),
                );
                l.copy_h2d(dm, hm, SIZEOF_PREFILL_MOE_META, ev, NO_WAIT)?;
            }
            hm_used[hbank] = true;
            launch_hot_moe_chunk(model, layer, cm, ng)?;
            let (a, l) = (&model.workspace_arena, model.runtime.compute()?);
            d2h_slice(a, l, ws.moe_out, &mut lbl_ws.hot_out, xoff, xlen)?;
            lbl_ws.chunk_has_hot[c] = true;
            any_hot = true;
        }
    }
    model.moe_scratch.build_csr_cold(num_e);

    let mode = ColdWaveMode::Lbl(lbl_ws, win.m, win.cap, win.chunks, any_hot);
    let res = run_cold_waves(model, layer, mode)?;
    for (u, ev) in hm_used.into_iter().zip(&lbl_ws.hot_meta_ev) {
        if u {
            ev.wait()?;
        }
    }
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flash_next::prefill::should_use_lbl_window;

    #[test]
    fn resident_prefill_max_groups_matches_exact_pigeonhole_bounds() {
        assert_eq!(resident_prefill_max_groups(512, 8, 256), 736);
        assert_eq!(resident_prefill_max_groups(8, 8, 256), 64);
        assert_eq!(resident_prefill_max_groups(1, 8, 256), 8);
        assert_eq!(resident_prefill_max_groups(512, 8, 512), 960);
        assert_eq!(resident_prefill_max_groups(0, 8, 256), 0);
    }

    #[test]
    fn should_use_lbl_window_skips_full_resident_and_preserves_cold_expert_lbl() {
        assert!(!should_use_lbl_window(4096, 512, 4096, true));
        assert!(should_use_lbl_window(4096, 512, 4096, false));
        assert!(!should_use_lbl_window(512, 512, 4096, false));
        assert!(!should_use_lbl_window(4096, 512, 512, false));
    }
}

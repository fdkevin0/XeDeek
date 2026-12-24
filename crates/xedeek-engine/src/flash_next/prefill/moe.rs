//! Chunked (`M <= 512`) and Layer-by-Layer (`LBL`, `win_m <= 4096`) MoE prefill dispatch
//! with zero-alloc CSR routing, full-resident GPU fast path, and 2-bank PCIe wave overlap.

use xedeek_core::ModelConfig;
use xedeek_l0::PinnedHostBuffer;

use super::waves::{align256, dispatch_grouped_moe, run_cold_waves, ColdWaveMode, MoeLaunchCtx};
use super::{
    advance_tok_hist, d2h_slice, h2d_slice, record_meta_pair, run_layer_pre_moe,
    stage_cpu_moe_residual, NO_WAIT,
};
use crate::flash_next::decode::moe::{inject_moe_residual, launch_shared_expert};
use crate::flash_next::kernels::{moe_router_512_topk_prefill, moe_router_512_topk_with_hot_pack};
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
    let (hot, ws) = (model.layers[layer].hot_experts, model.ws);
    let q = (model.gu_quant, model.dn_quant);
    let ctx = MoeLaunchCtx::new(&model.catalog, &model.config, q, ws.moe_mid.addr);
    let w = [
        hot.gu_qw.addr,
        hot.gu_sc.addr,
        hot.gu_gs.addr,
        hot.dn_qw.addr,
        hot.dn_sc.addr,
        hot.dn_gs.addr,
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

/// Launches `moe_build_prefill_hot_meta_dev` for 100%-resident zero-sync GPU prefill MoE.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors GPU prefill hot-meta builder kernel arguments shared by flash_next and hybrid_moe_exec"
)]
pub(crate) fn launch_build_prefill_hot_meta_dev(
    catalog: &xedeek_l0::KernelCatalog,
    list: &mut xedeek_l0::ImmediateList,
    d_routed_ids: u64,
    d_routed_wts: u64,
    d_k_eff: Option<u64>,
    d_slot_table_layer: u64,
    d_prefill_moe_meta: u64,
    m: usize,
    num_e: usize,
    top_k: usize,
    max_groups: usize,
) -> Result<(), EngineError> {
    let a = moe_meta_addrs(d_prefill_moe_meta, PREFILL_META_MAX_GROUPS, PREFILL_CHUNK_M);
    xedeek_l0::MoeKernels::new(catalog).moe_build_prefill_hot_meta_dev(
        list,
        &xedeek_l0::MoeBuildPrefillHotMetaArgs {
            d_routed_ids,
            d_routed_wts,
            d_k_eff,
            d_slot_table_layer,
            groups: xedeek_l0::MoeGroupBufs {
                slots: a.slots,
                tok_cnt: a.cnt,
                tok_ids: a.tids,
                pair_ids: a.pids,
                tok_wts: a.wts,
            },
            tok_hot_cnt: a.hcnt,
            tok_hot_pair_ids: a.hpids,
            m: m as i32,
            num_experts: num_e as i32,
            top_k: top_k as i32,
            max_groups_bound: max_groups as i32,
        },
        None,
        NO_WAIT,
    )?;
    Ok(())
}

/// Packs routed prefill tokens into `MoeMetaMut` hot groups (8 tokens/group) and builds
/// flat CSR cold-expert arrays in `sc`. Shared by `flash_next` and `HybridMoeExec`.
#[expect(
    clippy::too_many_arguments,
    reason = "shared host prefill hot-group + cold-CSR packer across flash_next and hybrid_moe_exec"
)]
pub(crate) fn pack_prefill_hot_and_cold_groups(
    residency: &mut ExpertResidencyTracker,
    sc: &mut PrefillMoeScratch,
    meta_bytes: &mut [u8],
    slot_row: &[i16],
    layer: usize,
    m: usize,
    num_e: usize,
    top_k: usize,
    can_hot: bool,
    record_residency: bool,
    ids: &[i32],
    wts: &[f32],
    keff: Option<&[i32]>,
) -> Result<usize, EngineError> {
    let mut meta = MoeMetaMut::from_bytes_mut(
        &mut meta_bytes[..SIZEOF_PREFILL_MOE_META],
        PREFILL_META_MAX_GROUPS,
        PREFILL_CHUNK_M,
        m,
    );
    sc.hot_eid_to_grp[..num_e].fill(-1);
    sc.cold_cnt[..num_e].fill(0);
    sc.cold_pairs.clear();
    let (mut ng, mut pair_cur) = (0usize, 0i32);
    for ti in 0..m {
        let k_eff = keff
            .map_or(top_k, |ks| ks[ti].max(0) as usize)
            .min(top_k)
            .min(MAX_ROUTED_EXPERTS_CAP);
        let row = ti * top_k;
        if record_residency {
            residency.record_prefill_token(layer as u32, &ids[row..row + k_eff], top_k as u32)?;
        }
        for j in 0..k_eff {
            let eid = ids[row + j];
            if eid < 0 || (eid as usize) >= num_e {
                continue;
            }
            let (eu, wt) = (eid as usize, wts[row + j]);
            let slot = if can_hot { slot_row[eu] } else { -1 };
            if slot >= 0 {
                let mut g = sc.hot_eid_to_grp[eu];
                if g < 0 || meta.group_tok_cnt[g as usize] >= PREFILL_META_GROUP_STRIDE as i32 {
                    if ng >= PREFILL_META_MAX_GROUPS {
                        continue;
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
                    ti,
                    pair_cur,
                    wt,
                );
                pair_cur += 1;
            } else {
                sc.cold_cnt[eu] += 1;
                sc.cold_pairs.push((ti, eid, wt));
            }
        }
    }
    sc.build_csr_cold(num_e);
    Ok(ng)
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
    let shared = dl.shared_expert();
    let (has_sh, dhc) = (shared.is_some(), dl.mlp_hc.is_dhc_active());
    let mlp_post = dl.mlp_hc.post_addr(ws.hc_post);
    let (b_ids, b_wts, b_keff) = routed_pack_addrs(model);
    let (cat, list) = (&model.catalog, model.runtime.compute()?);
    let prefill = m > 8 && m <= PREFILL_CHUNK_M;
    let step = if prefill { m } else { 8 };
    let (rw, rb, rl, sg, sig, nrm, rsc, bcast) = (
        dl.router_w.addr,
        dl.router_bias.opt_addr(),
        ws.router_logits.addr,
        shared.and_then(|sh| sh.gate_w.opt_addr()),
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
        if prefill {
            moe_router_512_topk_prefill(
                cat,
                list,
                x,
                rw,
                rb,
                rl,
                oi,
                ow,
                ok,
                ne,
                h_i,
                tk_i,
                sig,
                nrm,
                rsc,
                model.moe_top_p,
                model.moe_min_k,
                sg,
                po,
                sp,
                sm,
                bcast,
            )?;
        } else {
            moe_router_512_topk_with_hot_pack(
                cat,
                list,
                x,
                rw,
                rb,
                rl,
                oi,
                ow,
                ok,
                ne,
                h_i,
                tk_i,
                sig,
                nrm,
                rsc,
                model.moe_top_p,
                model.moe_min_k,
                sg,
                po,
                sp,
                sm,
                bcast,
                None,
                None,
                None,
                None,
            )?;
        }
    }
    Ok(())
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

    // Waterfilling can fill one layer. Keep its token order consistent with the mixed
    // layers: the GPU builder assigns rows to full and partial groups by atomic arrival.
    let resident = lcap as usize >= num_e;
    if resident
        && !model.has_indirect_experts()
        && m <= PREFILL_CHUNK_M
        && num_e <= 512
        && top_k <= MAX_ROUTED_EXPERTS_CAP
    {
        let max_g = resident_prefill_max_groups(m, top_k, num_e);
        if max_g > 0 {
            launch_router_only(model, layer, m)?;
            launch_shared_expert(model, layer, m as i32, false, false)?;
            let (bi, bw, bk) = routed_pack_addrs(model);
            let sr = model.d_slot_table.device_addr() + (layer * num_e * 2) as u64;
            let md = model.d_prefill_moe_meta.device_addr();
            let l = model.runtime.compute()?;
            launch_build_prefill_hot_meta_dev(
                &model.catalog,
                l,
                bi,
                bw,
                Some(bk),
                sr,
                md,
                m,
                num_e,
                top_k,
                max_g,
            )?;
            launch_hot_moe_chunk(model, layer, m, max_g)?;
            return inject_moe_residual(model, layer, m, true, false);
        }
    }

    launch_router_only(model, layer, m)?;
    {
        let (a, l, ws) = (&model.workspace_arena, model.runtime.compute()?, model.ws);
        model.ev_route.reset()?;
        if !resident && model.expert_banks[layer].host().is_some() {
            d2h_slice(a, l, ws.norm, &mut model.h_x_norm, 0, m * h * 2)?;
        }
        let (hp, dp, ev) = (
            &mut model.h_prefill_routed_pack,
            &model.d_prefill_routed_pack,
            Some(&model.ev_route),
        );
        l.copy_d2h(hp, dp, SIZEOF_PREFILL_ROUTED_PACK, ev, NO_WAIT)?;
    }
    launch_shared_expert(model, layer, m as i32, false, false)?;
    model.ev_route.wait()?;

    let num_groups = {
        let (ids, wts, keff) = routed_pack_slices(
            &model.h_prefill_routed_pack.as_bytes()[..SIZEOF_PREFILL_ROUTED_PACK],
        );
        pack_prefill_hot_and_cold_groups(
            &mut model.residency,
            &mut model.moe_scratch,
            model.h_prefill_moe_meta.as_bytes_mut(),
            &model.h_slot_table[layer * num_e..(layer + 1) * num_e],
            layer,
            m,
            num_e,
            top_k,
            lcap > 0,
            true,
            ids,
            wts,
            Some(keff),
        )?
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
    inject_moe_residual(model, layer, m, true, yc)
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

fn stage_lbl_window_embeddings(
    model: &mut LoadedModel,
    lbl_ws: &mut LblHostWorkspace,
    toks: &[i32],
    pos_start: usize,
) -> Result<(), EngineError> {
    let h = model.config.hidden_size as usize;
    let vmax = model.config.vocab_size.saturating_sub(1) as i32;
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
        mm.overlay_embeddings(pos_start, toks.len(), h, dst);
    }
    let win_hist = model.tok_hist;
    if let Some(rp) = model.ple.real_state_mut() {
        let ct = &lbl_ws.clamped_toks[..toks.len().min(64)];
        rp.cache
            .begin_direct_prefetch_tokens(&rp.backing, &rp.meta, win_hist, ct, pos_start)?;
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct LblLayerFinish {
    layer: usize,
    gpu_wrote: bool,
    has_cpu: bool,
    is_last: bool,
    win_hist: [i32; 2],
}

fn finish_lbl_layer_chunks(
    model: &mut LoadedModel,
    lbl_ws: &mut LblHostWorkspace,
    win: LblWin,
    toks: &[i32],
    fin: LblLayerFinish,
    on_hc: &mut impl FnMut(&mut LoadedModel, usize, &[i32]) -> Result<(), EngineError>,
) -> Result<(), EngineError> {
    let (h, ple_l) = (
        model.config.hidden_size as usize,
        model.config.ple_layer as usize,
    );
    for c in 0..win.chunks {
        let (dl, (co, cm), ws) = (&model.layers[fin.layer], win.slice(c), model.ws);
        let (has_sh, mlp_dhc) = (dl.shared_expert().is_some(), dl.mlp_hc.is_dhc_active());
        let gw = fin.gpu_wrote || lbl_ws.chunk_has_hot[c];
        {
            let (a, li) = (&mut model.workspace_arena, model.runtime.compute()?);
            let mut h2d =
                |d: DevSlice, s: &PinnedHostBuffer, st| h2d_slice(a, li, d, s, co * st, cm * st);
            h2d(ws.x_hc, &lbl_ws.x_hc, 8 * h)?;
            if mlp_dhc {
                h2d(ws.hc_post, &lbl_ws.mlp_post, 16)?;
            }
            if has_sh {
                h2d(ws.shared_out, &lbl_ws.shared_out, 2 * h)?;
                h2d(ws.shared_hc_post, &lbl_ws.shared_hc_post, 16)?;
            }
            if gw {
                h2d(ws.moe_out, &lbl_ws.hot_out, 2 * h)?;
            }
        }
        let (yc, xoff, xlen) = (Some(&lbl_ws.y_cpu), co * 2 * h, cm * 2 * h);
        let (has_moe, yc_add) =
            stage_cpu_moe_residual(model, yc, xoff, xlen, fin.has_cpu, gw, false)?;
        inject_moe_residual(model, fin.layer, cm, has_moe, yc_add)?;
        if fin.is_last {
            on_hc(model, win.pos + co, &toks[co..co + cm])?;
        } else {
            if c == 0 && fin.layer + 1 == ple_l {
                model.tok_hist = fin.win_hist;
            }
            lbl_phase_a(model, lbl_ws, win, fin.layer + 1, c, false)?;
        }
    }
    Ok(())
}

/// Runs a macro-window (`win_m <= 4096`) in Layer-by-Layer (`for l in 0..n_layers`) order.
pub(super) fn run_lbl_window(
    model: &mut LoadedModel,
    toks: &[i32],
    pos_start: usize,
    compute_logits: bool,
    want_logits: bool,
    on_hc: &mut impl FnMut(&mut LoadedModel, usize, &[i32]) -> Result<(), EngineError>,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    ensure_kv_backing_for_range(model, pos_start, toks.len())?;
    let cap = model.prefill_plan.chunk_size();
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
        let win_hist = model.tok_hist;
        stage_lbl_window_embeddings(model, &mut lbl_ws, toks, pos_start)?;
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
            finish_lbl_layer_chunks(
                model,
                &mut lbl_ws,
                win,
                toks,
                LblLayerFinish {
                    layer: l,
                    gpu_wrote,
                    has_cpu,
                    is_last,
                    win_hist,
                },
                on_hc,
            )?;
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
    let (has_sh, mlp_dhc) = (dl.shared_expert().is_some(), dl.mlp_hc.is_dhc_active());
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
    launch_shared_expert(model, layer, cm as i32, false, false)?;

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

fn dispatch_lbl_hot_chunk(
    model: &mut LoadedModel,
    lbl_ws: &mut LblHostWorkspace,
    layer: usize,
    (co, cm): (usize, usize),
    hbank: usize,
    hm_used: &mut [bool; 2],
) -> Result<bool, EngineError> {
    let (h, num_e) = (
        model.config.hidden_size as usize,
        model.config.num_experts as usize,
    );
    if hm_used[hbank] {
        lbl_ws.hot_meta_ev[hbank].wait()?;
    }
    let sr = &model.h_slot_table[layer * num_e..(layer + 1) * num_e];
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
    if ng == 0 {
        return Ok(false);
    }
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
    Ok(true)
}

fn lbl_phase_b(
    model: &mut LoadedModel,
    lbl_ws: &mut LblHostWorkspace,
    win: LblWin,
    layer: usize,
) -> Result<(bool, bool), EngineError> {
    let (tk, num_e, lcap) = (
        model.config.num_experts_per_tok as usize,
        model.config.num_experts as usize,
        model.layer_hot_caps[layer],
    );
    let can_hot = lcap > 0 && model.layers[layer].hot_experts.gu_qw.addr != 0;
    let (mut any_hot, mut hm_used, mut hm_cur) = (false, [false, false], 0usize);

    model.moe_scratch.cold_cnt[..num_e].fill(0);
    model.moe_scratch.cold_pairs.clear();
    for c in 0..win.chunks {
        lbl_ws.chunk_has_hot[c] = false;
        let (co, cm) = win.slice(c);
        model.moe_scratch.chunk_hot_cnt[..num_e].fill(0);
        model.moe_scratch.chunk_hot_hits.clear();
        {
            let pack = (
                bytemuck::cast_slice::<u8, i32>(&lbl_ws.routed_ids.as_bytes()[..win.m * tk * 4]),
                bytemuck::cast_slice::<u8, f32>(&lbl_ws.routed_wts.as_bytes()[..win.m * tk * 4]),
                bytemuck::cast_slice::<u8, i32>(&lbl_ws.routed_keff.as_bytes()[..win.m * 4]),
            );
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
        }
        if !can_hot || model.moe_scratch.chunk_hot_hits.is_empty() {
            continue;
        }
        let hbank = hm_cur & 1;
        hm_cur += 1;
        if dispatch_lbl_hot_chunk(model, lbl_ws, layer, (co, cm), hbank, &mut hm_used)? {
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

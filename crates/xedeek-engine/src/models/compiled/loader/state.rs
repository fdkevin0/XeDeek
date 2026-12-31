//! Unified algebraic [`StateLayout`] builder for [`super::super::CompiledEngine`] covering
//! GQA-64/128/256, MLA, GDN, `AttnRes`, and WideResidual (`GDP` + `DSA` + embedded MTP).

use xedeek_core::arch::{ModelPlan, ResidualSpec, TokenMixerSpec};
use xedeek_core::quant::kv_q4::{KvQ4G32Spec, KvQuantMode};
use xedeek_core::ModelConfig;
use xedeek_gpu::INKLING_SCONV_RING_SLOTS;

use crate::gdn::gdn_layer_state_bytes;
use crate::kv::tiered::host_sparse::host_sparse_kv_vram_cap_for_layers;
use crate::kv::KV_PAGE_TOKENS;
use crate::state::{RingGeom, RollbackKind, StateKind, StateLayout};
use crate::EngineError;

use super::super::ops::mamba2::mamba2_layer_state_bytes;
use super::super::{
    args, compiled_layer_window, expand_plan_visits, CompiledAttnWindow, CompiledQuadIds,
    MLA_KV_GROUPS, MLA_KV_LORA_RANK, MLA_ROPE_DIM,
};

pub(crate) struct CompiledStateBuild {
    pub(crate) layout: StateLayout,
    pub(crate) kv_planes: Vec<CompiledQuadIds>,
    pub(crate) ring_planes: Vec<CompiledQuadIds>,
    pub(crate) gdn_planes: Option<[usize; 2]>,
    pub(crate) mamba2_planes: Option<[usize; 2]>,
    pub(crate) ple_plane: Option<usize>,
    pub(crate) qsa_k_idx_planes: Vec<usize>,
    pub(crate) gdp_planes: Vec<[usize; 2]>,
    pub(crate) dsa_planes: Vec<usize>,
    pub(crate) mtp_dsa_plane: Option<usize>,
    pub(crate) visit_kv_slots: Vec<usize>,
    pub(crate) windows: Vec<CompiledAttnWindow>,
    pub(crate) swa_ring_cap: i32,
}

fn build_dhc_state_layout(
    plan: &ModelPlan,
    cfg: &ModelConfig,
    max_ctx: usize,
    max_slots: usize,
    windows: Vec<CompiledAttnWindow>,
) -> Result<CompiledStateBuild, EngineError> {
    let mut layout = StateLayout::new(max_ctx, max_slots)?;
    let num_gdn = plan
        .layers
        .iter()
        .filter(|l| matches!(l.token_mixer, TokenMixerSpec::Gdn { .. }))
        .count();
    let num_qsa = plan.layers.len().saturating_sub(num_gdn);
    let gdn_planes = (num_gdn > 0).then(|| {
        let (c1, r1) = gdn_layer_state_bytes(cfg);
        let mk = |b| args!(StateKind::RecurrentFixed; byte_len: b, ring: None, rollback: RollbackKind::PingPong);
        [
            layout.push("gdn.conv", mk(num_gdn * c1), true, None),
            layout.push("gdn.rec", mk(num_gdn * r1), true, None),
        ]
    });
    let ple_plane = (!plan.ple_layers.is_empty()).then(|| {
        let b = 160 * cfg.hidden_size as usize;
        layout.push(
            "ple.conv_hist",
            args!(StateKind::RecurrentFixed; byte_len: b, ring: None, rollback: RollbackKind::PingPong),
            true,
            plan.ple_layers.first().map(|&l| l as usize),
        )
    });
    let mut qsa_k_idx_planes = Vec::with_capacity(num_qsa);
    if cfg.mixer.qsa_indexer_heads > 0 && cfg.mixer.qsa_compress > 0 {
        let comp = cfg.mixer.qsa_compress as usize;
        let blk_b = (cfg.mixer.qsa_indexer_head_dim as usize) * 4;
        let bpt = blk_b.div_ceil(comp);
        for qi in 0..num_qsa {
            let k = args!(StateKind::AppendOnlyPaged; page_tokens: comp, bytes_per_tok: bpt, ring_cap: None, window: None, token_bias: 0);
            qsa_k_idx_planes.push(layout.push(format!("qsa.k_idx.{qi}"), k, true, Some(qi)));
        }
    }
    Ok(args!(CompiledStateBuild;
        layout: layout, kv_planes: Vec::new(), ring_planes: Vec::new(), gdn_planes: gdn_planes,
        mamba2_planes: None, ple_plane: ple_plane, qsa_k_idx_planes: qsa_k_idx_planes,
        gdp_planes: Vec::new(), dsa_planes: Vec::new(), mtp_dsa_plane: None,
        visit_kv_slots: Vec::new(), windows: windows, swa_ring_cap: 0))
}

fn build_wide_res_state_layout(
    plan: &ModelPlan,
    cfg: &ModelConfig,
    max_ctx: usize,
    has_mtp: bool,
    live_tiered_kv: bool,
    windows: Vec<CompiledAttnWindow>,
) -> Result<CompiledStateBuild, EngineError> {
    let mut layout = StateLayout::new(max_ctx, 1)?;
    let (mut gdp_planes, mut dsa_planes, mut kv_planes) = (Vec::new(), Vec::new(), Vec::new());
    let (gh, hd, idim) = (
        cfg.nemochonk.gdp_num_heads as usize,
        cfg.head_dim as usize,
        cfg.nemochonk.dsa_idx_head_dim as usize,
    );
    let num_dsa = plan
        .layers
        .iter()
        .filter(|l| matches!(l.token_mixer, TokenMixerSpec::Gqa { .. }))
        .count();
    let total_dsa = num_dsa + usize::from(has_mtp);
    let vram_cap = max_ctx
        .min((cfg.nemochonk.dsa_topk as usize).max(host_sparse_kv_vram_cap_for_layers(total_dsa)));
    let kv_rc = (vram_cap < max_ctx).then_some(vram_cap);
    let (conv_b, rec_b) = (4 * gh * 704 * 2, gh * 64 * 128 * 4);
    let mk_rec = |b| args!(StateKind::RecurrentFixed; byte_len: b, ring: None, rollback: RollbackKind::PreStepSnapshots);
    let mk_ik = |b, bias| args!(StateKind::AppendOnlyPaged; page_tokens: 1, bytes_per_tok: b, ring_cap: None, window: None, token_bias: bias);
    let mk_kv = |b, bias| args!(StateKind::AppendOnlyPaged; page_tokens: KV_PAGE_TOKENS, bytes_per_tok: b, ring_cap: kv_rc, window: None, token_bias: bias);
    let q8_kd = KvQ4G32Spec::k_data_bytes_per_head_token(KvQuantMode::Q8_0, hd);
    let q8_ks = KvQ4G32Spec::k_scale_halves_per_head_token(KvQuantMode::Q8_0, hd) * 2;
    for (vi, lp) in plan.layers.iter().enumerate() {
        match lp.token_mixer {
            TokenMixerSpec::Gdp { .. } => gdp_planes.push([
                layout.push(format!("gdp.v{vi}.conv"), mk_rec(conv_b), true, Some(vi)),
                layout.push(format!("gdp.v{vi}.rec"), mk_rec(rec_b), true, Some(vi)),
            ]),
            TokenMixerSpec::Gqa { .. } => {
                if !live_tiered_kv {
                    kv_planes.push(CompiledQuadIds([
                        layout.push(format!("dsa.v{vi}.kp"), mk_kv(q8_kd, 0), true, Some(vi)),
                        layout.push(format!("dsa.v{vi}.ks"), mk_kv(q8_ks, 0), true, Some(vi)),
                        layout.push(format!("dsa.v{vi}.vp"), mk_kv(q8_kd, 0), true, Some(vi)),
                        layout.push(format!("dsa.v{vi}.vs"), mk_kv(q8_ks, 0), true, Some(vi)),
                    ]));
                }
                dsa_planes.push(layout.push(
                    format!("dsa.v{vi}.ik"),
                    mk_ik(idim * 2, 0),
                    true,
                    Some(vi),
                ));
            }
            ref o => {
                return Err(EngineError::Runtime(format!(
                    "WideResidual layer {vi} unsupported mixer {o:?}"
                )))
            }
        }
    }
    let mtp_dsa_plane = has_mtp.then(|| {
        if !live_tiered_kv {
            kv_planes.push(CompiledQuadIds([
                layout.push("mtp.dsa.kp", mk_kv(q8_kd, -1), true, None),
                layout.push("mtp.dsa.ks", mk_kv(q8_ks, -1), true, None),
                layout.push("mtp.dsa.vp", mk_kv(q8_kd, -1), true, None),
                layout.push("mtp.dsa.vs", mk_kv(q8_ks, -1), true, None),
            ]));
        }
        layout.push("mtp.dsa.ik", mk_ik(idim * 2, -1), true, None)
    });
    Ok(args!(CompiledStateBuild;
        layout: layout, kv_planes: kv_planes, ring_planes: Vec::new(), gdn_planes: None,
        mamba2_planes: None, ple_plane: None, qsa_k_idx_planes: Vec::new(),
        gdp_planes: gdp_planes, dsa_planes: dsa_planes, mtp_dsa_plane: mtp_dsa_plane,
        visit_kv_slots: Vec::new(), windows: windows, swa_ring_cap: 0))
}

#[expect(
    clippy::too_many_lines,
    reason = "single unified StateLayout builder for GQA, MLA, GDN, DHC/QSA/PLE, AttnRes, and WideResidual planes"
)]
pub(crate) fn build_compiled_state_layout_with_mtp(
    plan: &ModelPlan,
    cfg: &ModelConfig,
    max_ctx: usize,
    prefill_chunk_m: usize,
    max_slots: usize,
    has_mtp: bool,
) -> Result<CompiledStateBuild, EngineError> {
    let is_ar = matches!(plan.residual, ResidualSpec::AttnRes { .. });
    let is_wide = matches!(plan.residual, ResidualSpec::WideResidual { .. });
    let is_dhc = matches!(plan.residual, ResidualSpec::DynamicHc { .. });
    let swa_ring_cap = if is_wide || is_dhc {
        0
    } else if is_ar {
        cfg.mixer.swa_window_size as i32
    } else {
        ((cfg.mixer.swa_window_size as usize + prefill_chunk_m.max(512))
            .div_ceil(KV_PAGE_TOKENS)
            .max(1)
            * KV_PAGE_TOKENS) as i32
    };
    let windows: Vec<_> = plan
        .layers
        .iter()
        .map(|lp| compiled_layer_window(lp, swa_ring_cap))
        .collect();
    if is_wide {
        return build_wide_res_state_layout(plan, cfg, max_ctx, has_mtp, true, windows);
    }
    if is_dhc {
        return build_dhc_state_layout(plan, cfg, max_ctx, max_slots, windows);
    }
    let (h, n_kv, hd) = (
        cfg.hidden_size as usize,
        cfg.num_key_value_heads as usize,
        cfg.head_dim as usize,
    );
    let (mut layout, visits) = (
        StateLayout::new(max_ctx, max_slots)?,
        expand_plan_visits(plan),
    );
    let (mut kv_planes, mut ring_planes, mut visit_kv_slots) = (
        Vec::with_capacity(visits.len()),
        Vec::new(),
        Vec::with_capacity(visits.len()),
    );
    let num_gdn = plan
        .layers
        .iter()
        .filter(|l| matches!(l.token_mixer, TokenMixerSpec::Gdn { .. }))
        .count();
    let num_mamba2 = plan
        .layers
        .iter()
        .filter(|l| matches!(l.token_mixer, TokenMixerSpec::Mamba2 { .. }))
        .count();
    if !is_ar
        && !plan.has_mla()
        && plan.layers.iter().any(|l| {
            matches!(
                l.token_mixer,
                TokenMixerSpec::Gqa {
                    head_dim: 128 | 256,
                    ..
                }
            )
        })
    {
        let gdn_planes = (num_gdn > 0).then(|| {
            let (c1, r1) = gdn_layer_state_bytes(cfg);
            let mk = |b| args!(StateKind::RecurrentFixed; byte_len: b, ring: None, rollback: RollbackKind::SnapshotReplay);
            [
                layout.push("gdn.conv", mk(num_gdn * c1), true, None),
                layout.push("gdn.rec", mk(num_gdn * r1), true, None),
            ]
        });
        let mamba2_planes = (num_mamba2 > 0).then(|| {
            let (c1, s1) = mamba2_layer_state_bytes(cfg);
            let mk = |b| args!(StateKind::RecurrentFixed; byte_len: b, ring: None, rollback: RollbackKind::SnapshotReplay);
            [
                layout.push("mamba2.conv", mk(num_mamba2 * c1), true, None),
                layout.push("mamba2.ssm", mk(num_mamba2 * s1), true, None),
            ]
        });
        return Ok(args!(CompiledStateBuild;
            layout: layout, kv_planes: kv_planes, ring_planes: ring_planes, gdn_planes: gdn_planes,
            mamba2_planes: mamba2_planes, ple_plane: None, qsa_k_idx_planes: Vec::new(),
            gdp_planes: Vec::new(), dsa_planes: Vec::new(), mtp_dsa_plane: None,
            visit_kv_slots: visit_kv_slots, windows: windows, swa_ring_cap: swa_ring_cap));
    }
    let (pt, sc_bpt) = if is_ar {
        (1, n_kv * 4)
    } else {
        (KV_PAGE_TOKENS, n_kv * 2)
    };
    let rg = RingGeom {
        slots: INKLING_SCONV_RING_SLOTS,
        taps: plan.sconv_taps.max(4) as usize,
    };
    for (vi, pl) in visits.into_iter().enumerate() {
        let mut push_kv = |pt, rc, win, s, b| {
            let k = args!(StateKind::AppendOnlyPaged; page_tokens: pt, bytes_per_tok: b, ring_cap: rc, window: win, token_bias: 0);
            layout.push(format!("kv.v{vi}.{s}"), k, true, Some(vi))
        };
        if matches!(plan.layers[pl].token_mixer, TokenMixerSpec::Mla { .. }) {
            visit_kv_slots.push(max_ctx);
            let q = [
                push_kv(1, None, None, "c_i8", MLA_KV_LORA_RANK),
                push_kv(1, None, None, "c_sc", MLA_KV_GROUPS * 2),
                push_kv(1, None, None, "k_pe", MLA_ROPE_DIM * 2),
                usize::MAX,
            ];
            kv_planes.push(CompiledQuadIds(q));
            continue;
        }
        let (rc, win) = match windows[pl] {
            CompiledAttnWindow::Full => (None, None),
            CompiledAttnWindow::Sliding { window, ring_cap } => {
                (Some(ring_cap as usize), Some(window as usize))
            }
        };
        visit_kv_slots.push(rc.unwrap_or(max_ctx));
        kv_planes.push(CompiledQuadIds(
            [
                ("kp", n_kv * hd),
                ("ks", sc_bpt),
                ("vp", n_kv * hd),
                ("vs", sc_bpt),
            ]
            .map(|(s, b)| push_kv(pt, rc, win, s, b)),
        ));
        if is_ar {
            let (rb, kb) = (
                INKLING_SCONV_RING_SLOTS * h * 2,
                INKLING_SCONV_RING_SLOTS * n_kv * hd * 2,
            );
            let mr = |b| args!(StateKind::RecurrentFixed; byte_len: b, ring: Some(rg), rollback: RollbackKind::RingCursor);
            ring_planes.push(CompiledQuadIds(
                [("a", rb), ("m", rb), ("k", kb), ("v", kb)]
                    .map(|(s, b)| layout.push(format!("ring.v{vi}.{s}"), mr(b), true, Some(vi))),
            ));
        }
    }
    Ok(args!(CompiledStateBuild;
        layout: layout, kv_planes: kv_planes, ring_planes: ring_planes, gdn_planes: None,
        mamba2_planes: None, ple_plane: None, qsa_k_idx_planes: Vec::new(),
        gdp_planes: Vec::new(), dsa_planes: Vec::new(), mtp_dsa_plane: None,
        visit_kv_slots: visit_kv_slots, windows: windows, swa_ring_cap: swa_ring_cap))
}

#[cfg(test)]
pub(crate) fn build_compiled_state_layout(
    plan: &ModelPlan,
    cfg: &ModelConfig,
    max_ctx: usize,
    prefill_chunk_m: usize,
    max_slots: usize,
) -> Result<CompiledStateBuild, EngineError> {
    if matches!(plan.residual, ResidualSpec::WideResidual { .. }) {
        let windows = plan
            .layers
            .iter()
            .map(|lp| compiled_layer_window(lp, 0))
            .collect();
        return build_wide_res_state_layout(plan, cfg, max_ctx, false, false, windows);
    }
    build_compiled_state_layout_with_mtp(plan, cfg, max_ctx, prefill_chunk_m, max_slots, false)
}

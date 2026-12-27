//! 2-pass [`ModelPlan`]-driven loader for [`CompiledEngine`] (`CheckpointSource`, `StateArena`,
//! `PagedKvDevice`, `MoeExecutor`, `CompiledProgram`) covering GQA-64/128/256, GDN, MLA,
//! DenseMlp, HybridMoE, and looped `AttnRes`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use bytemuck::cast_slice;
use xedeek_core::arch::{
    ChannelMixerSpec, EngineRoute, LayerPlan, ModelPlan, ResidualSpec, TokenMixerSpec,
};
use xedeek_core::model_registry::WeightPrecision;
use xedeek_core::rope::build_rope_cos_sin_f16_with_freqs;
use xedeek_core::{AttnGateType, MemoryClass, ModelConfig, TensorDType};
use xedeek_hf::{
    concat_packed_linears, f32_slice_to_f16_bits, inspect_model_path, CheckpointSource,
    HfDirManifest, MoeQuantMode,
};
use xedeek_l0::{
    DeviceArena, DeviceBuffer, HotKernel, ImmediateList, KernelCatalog, KernelUnit, L0Context,
    L0Runtime, PinnedHostBuffer, DEFAULT_ARENA_ALIGNMENT, INKLING_SCONV_RING_SLOTS,
};

use crate::arena_upload::{
    check_packed_shape, probe_pass, run_two_pass, ArenaLayout, ArenaPlanner, WeightPass,
};
use crate::causal_target::{
    qkv_scales_equal, upload_buf, AuxCaptureBuf, CausalTarget, DenseNvfp4SeqBuf, DevSlice,
    ExpertByteLens, ExpertQuant, MAX_VERIFY_M,
};
use crate::gdn::{gdn_layer_state_bytes, load_gdn_layer_pass};
use crate::kv::nvme_cache::{NvmeStateCache, NVME_STAGE_CAP_BYTES};
use crate::kv::paged::{PagedKvConfig, PagedKvDevice};
use crate::kv::tiered::qsa_cold_pool::validate_zero_host_spill_dir;
use crate::kv::KV_PAGE_TOKENS;
use crate::linear_dispatch::{upload_packed_linear_arena, LinearWeight, WeightQuant};
use crate::lm_head::LmHeadDevice;
use crate::model_loader::{
    embed_and_lm_keys, load_embed_and_lm_head, plan_moe_vram_budget, upload_rope_tables_buf,
    DenseMlpWeights as FusedDenseMlpWeights, QkvWeight,
};
use crate::moe::{
    alloc_hot_experts, init_default_residency, load_routed_experts_pass, populate_slot_table,
    upload_expert_planes, ExpertSeedPolicy, LayerColdBank, MoeActivation, MoeExecConfig,
    MoeExecMode, MoeExecutor, RoutedExpertPassSpec, PREFILL_CHUNK_M, SIZEOF_PREFILL_MOE_META,
};
use crate::policy::hot_order::{
    hot_order_cache_path, init_eplb_residency, try_load_persisted_hot_order, PersistedHotOrder,
};
use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker};
use crate::prefix_cache::inkling_l1::{LoopedAttnResFingerprint, LoopedL1PrefixIndex};
use crate::state::{RingGeom, RollbackKind, StateKind, StateLayout};
use crate::EngineError;

use super::attnres::{load_attnres_embed_host, load_attnres_weights, ATTNRES_KERNEL_UNITS};
use super::budget::{projection_bytes, resolve_vram_budget};
use super::program::{plan_to_compiled_config, CompiledPlanMeta};
use super::{
    args, compiled_layer_window, compiled_ws_spec_full, compiled_ws_spec_with_flags,
    expand_plan_visits, plan_zero_host_kv_window, pod, AttnResRuntime, ChannelMixerWeights,
    CompiledAttnWindow, CompiledDcBoxState, CompiledEngine, CompiledGraphReplay, CompiledKvStore,
    CompiledLayerWeights, CompiledLoadOptions, CompiledProgram, CompiledQuadIds, CompiledSlotState,
    CompiledWsSlices, DenseMlpWeights, GqaLayerWeights, LowerConfig, MlaAttnWeights,
    MoeLayerWeights, SeparateMlpWeights, TokenMixerWeights, COMPILED_HEAD_DIM_GQA64,
    COMPILED_PREFILL_CHUNK_M, GPT_OSS_SWIGLU_ALPHA, MAX_COMPILED_BATCH_SIZE, MAX_GDN_BATCH_SIZE,
    MLA_KV_GROUPS, MLA_KV_LORA_RANK, MLA_ROPE_DIM, WS_GDN, WS_GQA256_GATE, WS_MLP_UP, WS_MOE,
    WS_QKV_PLANAR, WS_ROUTER512,
};

const STD_KERNEL_UNITS: &[KernelUnit] = &[
    KernelUnit::NormsRope,
    KernelUnit::EmbedSample,
    KernelUnit::MoeW4a16,
    KernelUnit::Dflash2,
    KernelUnit::Mxfp4,
    KernelUnit::Gqa64Sink,
];

fn lin_bytes(dt: TensorDType, rows: usize, cols: usize) -> (usize, usize) {
    let q = WeightQuant::from_tensor_dtype(dt).unwrap_or(WeightQuant::W4A16G128);
    (q.qweight_bytes(rows, cols), q.scale_bytes(rows, cols))
}

fn validate_options(opts: &CompiledLoadOptions) -> Result<(), EngineError> {
    if opts.max_ctx == 0 || opts.prefill_chunk_m == 0 || !(0.0..=1.0).contains(&opts.moe_top_p) {
        return Err(EngineError::InvalidInput(
            "invalid CompiledLoadOptions bounds".into(),
        ));
    }
    if let Some(dc) = opts.dc_box {
        dc.validate()?;
    }
    if opts.zero_host_kv {
        let _ = validate_zero_host_spill_dir(opts.kv_cache_dir.as_deref())?;
    }
    Ok(())
}

fn upload_rope_bufs(
    ctx: &L0Context,
    list: &mut ImmediateList,
    cfg: &ModelConfig,
    max_ctx: usize,
    rot_dim: usize,
) -> Result<Vec<DeviceBuffer>, EngineError> {
    let m = &cfg.mixer;
    let (rc, rs) = build_rope_cos_sin_f16_with_freqs(
        max_ctx,
        rot_dim,
        cfg.rope_theta,
        m.rope_yarn,
        m.rope_llama3,
        m.rope_freqs.as_deref(),
    )?;
    Ok(vec![
        upload_buf(ctx, list, &rc)?,
        upload_buf(ctx, list, &rs)?,
    ])
}

pub(crate) struct CompiledStateBuild {
    pub(crate) layout: StateLayout,
    pub(crate) kv_planes: Vec<CompiledQuadIds>,
    pub(crate) ring_planes: Vec<CompiledQuadIds>,
    pub(crate) gdn_planes: Option<[usize; 2]>,
    pub(crate) visit_kv_slots: Vec<usize>,
    pub(crate) windows: Vec<CompiledAttnWindow>,
    pub(crate) swa_ring_cap: i32,
}

#[expect(
    clippy::too_many_lines,
    reason = "single unified StateLayout builder for GQA, MLA, GDN, and AttnRes planes"
)]
pub(crate) fn build_compiled_state_layout(
    plan: &ModelPlan,
    cfg: &ModelConfig,
    max_ctx: usize,
    prefill_chunk_m: usize,
    max_slots: usize,
) -> Result<CompiledStateBuild, EngineError> {
    let is_ar = matches!(plan.residual, ResidualSpec::AttnRes { .. });
    let (h, n_kv, hd) = (
        cfg.hidden_size as usize,
        cfg.num_key_value_heads as usize,
        cfg.head_dim as usize,
    );
    let swa_ring_cap = if is_ar {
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
        .collect::<Result<_, _>>()?;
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
            [layout.push("gdn.conv", mk(num_gdn * c1), true, None), layout.push("gdn.rec", mk(num_gdn * r1), true, None)]
        });
        return Ok(
            args!(CompiledStateBuild; layout: layout, kv_planes: kv_planes, ring_planes: ring_planes,
            gdn_planes: gdn_planes, visit_kv_slots: visit_kv_slots, windows: windows, swa_ring_cap: swa_ring_cap),
        );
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
    Ok(
        args!(CompiledStateBuild; layout: layout, kv_planes: kv_planes, ring_planes: ring_planes,
        gdn_planes: None, visit_kv_slots: visit_kv_slots, windows: windows, swa_ring_cap: swa_ring_cap),
    )
}

struct LoadCtx<'a> {
    ctx: &'a L0Context,
    src: &'a CheckpointSource,
    layer_prefix: &'a str,
    fp8_block: (usize, usize),
    moe_quant: MoeQuantMode,
    lm_head_dtype: TensorDType,
    plan: &'a ModelPlan,
    cfg: &'a ModelConfig,
    opts: &'a CompiledLoadOptions,
    sb: &'a CompiledStateBuild,
    model_name: &'a str,
    hot_path: Option<&'a Path>,
    max_ctx: usize,
    chunk_m: usize,
    max_slots: usize,
}

fn load_std_layer(
    p: &mut WeightPass<'_>,
    lc: &LoadCtx<'_>,
    (l, win, pad_k, lens): (usize, CompiledAttnWindow, usize, ExpertByteLens),
) -> Result<(DevSlice, DevSlice, CompiledLayerWeights), EngineError> {
    let (src, cfg, lpfx) = (lc.src, lc.cfg, lc.layer_prefix);
    let (h, qd, qkvd, nh) = (
        cfg.hidden_size as usize,
        cfg.q_dim() as usize,
        cfg.qkv_dim() as usize,
        cfg.num_attention_heads as usize,
    );
    let (ne, inter, lp) = (
        cfg.moe.num_experts as usize,
        cfg.moe.moe_intermediate_size as usize,
        format!("{lpfx}{l}"),
    );
    let (qp, kp, vp) = (
        format!("{lp}.self_attn.q_proj"),
        format!("{lp}.self_attn.k_proj"),
        format!("{lp}.self_attn.v_proj"),
    );
    let has_qkv_b = [&qp, &kp, &vp]
        .iter()
        .any(|k| src.has(&format!("{k}.bias")));
    let has = |r: &str| src.has(&format!("{lp}.{r}"));
    p.with_prefix(&lp, |p| {
        let (in_ln, post_ln) = (p.norm("input_layernorm.weight", false, h)?, p.norm("post_attention_layernorm.weight", false, h)?);
        let qkv = p.custom_packed(WeightQuant::Q8G128, qkvd, pad_k, || Ok(src.load_fused_qkv_q8_padded_k(&qp, &kp, &vp, pad_k)?))?;
        let qkv_bias = p.custom_bytes(usize::from(has_qkv_b) * qkvd * 2, || Ok(src.load_fused_qkv_bias_f16(&qp, &kp, &vp)?.unwrap_or_default()))?;
        let o_proj = p.custom_packed(WeightQuant::Q8G128, h, qd, || Ok(src.load_linear_q8_padded_k(&format!("{lp}.self_attn.o_proj"), qd)?))?;
        let (o_bias, sinks) = (p.f16_if(has("self_attn.o_proj.bias"), "self_attn.o_proj.bias", h)?, p.f32_if(has("self_attn.sinks"), "self_attn.sinks", nh)?);
        let (rw, rb) = (p.f16("mlp.router.weight", ne * h)?, p.f16_if(has("mlp.router.bias"), "mlp.router.bias", ne)?);
        let ep = format!("{lp}.mlp.experts");
        let hot = alloc_hot_experts(p, ne, lens, (ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32))?;
        let (a_gu, a_dn) = (p.step_alloc(usize::from(src.has(&format!("{ep}.gate_up_proj_bias"))) * ne * inter * 4)?, p.step_alloc(usize::from(src.has(&format!("{ep}.down_proj_bias"))) * ne * h * 2)?);
        let (mut gu_b, mut dn_b) = (DevSlice::null(), DevSlice::null());
        if p.is_upload() {
            let ex = src.load_mxfp4_experts_layer(lpfx, l, ne, inter, h)?;
            let planes = [cast_slice(&ex.gu_qw), ex.gu_sc.as_slice(), cast_slice(&ex.dn_qw), ex.dn_sc.as_slice()];
            p.upload_with(|a, l, r| upload_expert_planes(a, l, r, &hot, planes, lens, None, ne))?;
            gu_b = ex.gu_bias_f16.as_deref().map(|b| p.upload_alloc(a_gu, b)).transpose()?.unwrap_or_default();
            dn_b = ex.dn_bias_f16.as_deref().map(|b| p.upload_alloc(a_dn, b)).transpose()?.unwrap_or_default();
        }
        Ok((in_ln, post_ln, CompiledLayerWeights {
            token_mixer: TokenMixerWeights::Gqa(GqaLayerWeights::from_linear_qkv(qkv, qkv_bias, o_proj, o_bias, sinks, win)),
            channel_mixer: ChannelMixerWeights::Moe(args!(MoeLayerWeights; router_w: rw, router_bias: rb,
                quants: (ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32), experts: hot, experts_gu_bias: gu_b, experts_dn_bias: dn_b, shared_mlp: None)),
        }))
    })
}

fn load_sep_mlp(
    p: &mut WeightPass<'_>,
    pfx: &str,
    inter: usize,
    h: usize,
) -> Result<SeparateMlpWeights, EngineError> {
    let (q8, k) = (TensorDType::Q8_0, |r| format!("{pfx}.{r}"));
    Ok(args!(SeparateMlpWeights;
        gate: p.linear_probed(&k("gate_proj"), q8, inter, h)?,
        up: p.linear_probed(&k("up_proj"), q8, inter, h)?,
        down: p.linear_probed(&k("down_proj"), q8, h, inter)?))
}

fn upload_packed_at(
    p: &mut WeightPass<'_>,
    aw: xedeek_l0::ArenaAlloc,
    as_: xedeek_l0::ArenaAlloc,
    pk: &xedeek_hf::PackedLinear,
) -> Result<LinearWeight, EngineError> {
    Ok(p.upload_with(|ar, l, r| {
        upload_packed_linear_arena(
            ar,
            l,
            r,
            pk,
            DevSlice::from_alloc(ar, aw)?,
            DevSlice::from_alloc(ar, as_)?,
        )
    })?
    .unwrap_or_default())
}

fn load_mla_attn_pass(
    p: &mut WeightPass<'_>,
    src: &CheckpointSource,
    cfg: &ModelConfig,
    fp8: (usize, usize),
    lp: &str,
) -> Result<(DevSlice, DevSlice, MlaAttnWeights), EngineError> {
    let (q8, k, m) = (TensorDType::Q8_0, |r| format!("{lp}.{r}"), &cfg.mixer);
    let (h, q_l, kv_l) = (
        cfg.hidden_size as usize,
        m.q_lora_rank as usize,
        m.kv_lora_rank as usize,
    );
    let (nh, dn, dv) = (
        cfg.num_attention_heads as usize,
        m.qk_nope_head_dim as usize,
        m.v_head_dim as usize,
    );
    let in_ln = p.norm(&k("input_layernorm.weight"), false, h)?;
    let (qa_k, kva_k) = (k("self_attn.q_a_proj"), k("self_attn.kv_a_proj_with_mqa"));
    let (qa_dt, kva_dt) = (
        src.probe_linear_dtype(&qa_k, q8)?,
        src.probe_linear_dtype(&kva_k, q8)?,
    );
    let ((qa_wb, qa_sb), (kva_wb, kva_sb)) = (
        lin_bytes(qa_dt, q_l, h),
        lin_bytes(kva_dt, kv_l + MLA_ROPE_DIM, h),
    );
    let can_fuse = qa_dt == TensorDType::W4A16G128
        && kva_dt == TensorDType::W4A16G128
        && qa_wb.is_multiple_of(DEFAULT_ARENA_ALIGNMENT)
        && qa_sb.is_multiple_of(DEFAULT_ARENA_ALIGNMENT);
    let (q_a_proj, kv_a_proj) = if can_fuse {
        let a = [
            p.step_alloc(qa_wb)?,
            p.step_alloc(kva_wb)?,
            p.step_alloc(qa_sb)?,
            p.step_alloc(kva_sb)?,
        ];
        if p.is_upload() {
            let qa = src.load_linear(&qa_k, qa_dt, fp8)?;
            let kva = src.load_linear(&kva_k, kva_dt, fp8)?;
            (
                upload_packed_at(p, a[0], a[2], &qa)?,
                upload_packed_at(p, a[1], a[3], &kva)?,
            )
        } else {
            Default::default()
        }
    } else {
        (
            p.linear_probed(&qa_k, q8, q_l, h)?,
            p.linear_probed(&kva_k, q8, kv_l + MLA_ROPE_DIM, h)?,
        )
    };
    let qkv_a_fused = q_a_proj.quant == WeightQuant::W4A16G128
        && kv_a_proj.quant == WeightQuant::W4A16G128
        && q_a_proj.w.addr() + qa_wb as u64 == kv_a_proj.w.addr()
        && q_a_proj.s.addr() + qa_sb as u64 == kv_a_proj.s.addr();
    let q_a_norm = p.norm(&k("self_attn.q_a_layernorm.weight"), false, q_l)?;
    let q_b_proj = p.linear_probed(&k("self_attn.q_b_proj"), q8, nh * (dn + MLA_ROPE_DIM), q_l)?;
    let kv_a_norm = p.custom_bytes(kv_l * 2, || {
        let f = src.load_norm_f32(&k("self_attn.kv_a_layernorm.weight"), false)?;
        Ok(cast_slice::<u16, u8>(&f32_slice_to_f16_bits(&f)).to_vec())
    })?;
    let kvb_k = k("self_attn.kv_b_proj");
    let kvb_dt = src.probe_mla_kv_b_dtype(&kvb_k, q8)?;
    let (kvb_w, kvb_s) = lin_bytes(kvb_dt, nh * (dn + dv), kv_l);
    let a = [
        p.step_alloc(kvb_w)?,
        p.step_alloc(kvb_s)?,
        p.step_alloc(nh * kv_l * dn)?,
        p.step_alloc(nh * kv_l * (dn / 64) * 2)?,
    ];
    let (kv_b_proj, w_uk_t_q8, w_uk_t_sc) = if p.is_upload() {
        let pk = src.load_mla_kv_b_proj(&kvb_k, kvb_dt, fp8, nh, dn, dv, kv_l)?;
        (
            upload_packed_at(p, a[0], a[1], &pk.kv_b)?,
            p.upload_alloc(a[2], cast_slice(&pk.w_uk_t_q8))?,
            p.upload_alloc(a[3], cast_slice(&pk.w_uk_t_sc))?,
        )
    } else {
        (
            LinearWeight {
                quant: WeightQuant::from_tensor_dtype(kvb_dt)?,
                ..Default::default()
            },
            DevSlice::null(),
            DevSlice::null(),
        )
    };
    let o_proj = p.linear_probed(&k("self_attn.o_proj"), q8, h, nh * dv)?;
    let post_ln = p.norm(&k("post_attention_layernorm.weight"), false, h)?;
    Ok((
        in_ln,
        post_ln,
        args!(MlaAttnWeights; q_a_proj: q_a_proj, q_a_norm: q_a_norm, q_b_proj: q_b_proj,
        kv_a_proj: kv_a_proj, qkv_a_fused: qkv_a_fused, kv_a_norm: kv_a_norm, kv_b_proj: kv_b_proj,
        w_uk_t_q8: w_uk_t_q8, w_uk_t_sc: w_uk_t_sc, o_proj: o_proj),
    ))
}

fn load_mla_layer_pass(
    p: &mut WeightPass<'_>,
    src: &CheckpointSource,
    (cfg, lpfx, fp8, mq): (&ModelConfig, &str, (usize, usize), MoeQuantMode),
    layer: &LayerPlan,
    (quants, lens, hot_cap): ((ExpertQuant, ExpertQuant), ExpertByteLens, usize),
    host_layers: &mut Vec<LayerColdBank>,
) -> Result<(DevSlice, DevSlice, CompiledLayerWeights), EngineError> {
    let (l, h) = (layer.layer_idx as usize, cfg.hidden_size as usize);
    let lp = format!("{lpfx}{l}");
    let (in_ln, post_ln, mla_w) = load_mla_attn_pass(p, src, cfg, fp8, &lp)?;
    let channel_mixer = match layer.channel_mixer {
        ChannelMixerSpec::DenseMlp {
            intermediate_size, ..
        } => ChannelMixerWeights::Dense(DenseMlpWeights::Separate(load_sep_mlp(
            p,
            &format!("{lp}.mlp"),
            intermediate_size as usize,
            h,
        )?)),
        ChannelMixerSpec::SparseMoe { .. } => {
            let sh_ok = cfg.moe.num_shared_experts > 0
                && cfg.moe.shared_inter > 0
                && ["weight", "qweight", "weight_packed"]
                    .iter()
                    .any(|s| src.has(&format!("{lp}.mlp.shared_experts.gate_proj.{s}")));
            let shared_mlp = sh_ok
                .then(|| {
                    load_sep_mlp(
                        p,
                        &format!("{lp}.mlp.shared_experts"),
                        cfg.moe.shared_inter as usize,
                        h,
                    )
                })
                .transpose()?;
            let (ne, moe_i) = (
                cfg.moe.num_experts as usize,
                cfg.moe.moe_intermediate_size as usize,
            );
            let eb_k = format!("{lp}.mlp.gate.e_score_correction_bias");
            let (rw, rb) = (
                p.f16(&format!("{lp}.mlp.gate.weight"), ne * h)?,
                p.norm_if(src.has(&eb_k), &eb_k, false, ne)?,
            );
            let spec = RoutedExpertPassSpec::new(ne, h, hot_cap, quants, lens);
            let (experts, bank) =
                load_routed_experts_pass(p, &spec, ExpertSeedPolicy::Identity, None, || {
                    Ok(src.load_moe_experts_layer(lpfx, l, ne, moe_i, h, mq, fp8)?)
                })?;
            host_layers.extend(bank);
            ChannelMixerWeights::Moe(
                args!(MoeLayerWeights; router_w: rw, router_bias: rb, quants: quants,
                experts: experts, experts_gu_bias: DevSlice::null(), experts_dn_bias: DevSlice::null(), shared_mlp: shared_mlp),
            )
        }
        ChannelMixerSpec::None => {
            return Err(EngineError::Runtime(format!("MLA layer {l} missing FFN")))
        }
    };
    Ok((
        in_ln,
        post_ln,
        CompiledLayerWeights {
            token_mixer: TokenMixerWeights::Mla(mla_w),
            channel_mixer,
        },
    ))
}

fn init_moe_exec(
    lc: &LoadCtx<'_>,
    list: &mut ImmediateList,
    (num_moe, hot_cap, quants, act, dn_sk, eplb): (
        usize,
        usize,
        (ExpertQuant, ExpertQuant),
        MoeActivation,
        i32,
        bool,
    ),
    host_layers: Vec<LayerColdBank>,
) -> Result<MoeExecutor, EngineError> {
    let ne = lc.cfg.moe.num_experts as usize;
    let (mut res, _, h_slot_table) = init_default_residency(num_moe, ne, hot_cap)?;
    if let Some(c) = lc
        .hot_path
        .and_then(|p| try_load_persisted_hot_order(p, num_moe, ne))
        .and_then(|p| p.counts_by_eid)
    {
        res.seed_lifetime_counts(&c, u64::MAX);
    }
    let mcfg = MoeExecConfig {
        activation: act,
        num_moe_layers: num_moe.max(1),
        dn_split_k: dn_sk,
        ..MoeExecConfig::from_model_cfg(lc.cfg, hot_cap, quants, lc.chunk_m, eplb)
    };
    let hl = if host_layers.is_empty() && hot_cap == ne {
        (0..num_moe).map(|_| LayerColdBank::default()).collect()
    } else {
        host_layers
    };
    MoeExecutor::new(
        lc.ctx,
        list,
        mcfg,
        res,
        hl,
        lc.opts.cpu_threads,
        h_slot_table,
    )
}

struct BackendParts {
    weight_arena: DeviceArena,
    norm_weights: Vec<DevSlice>,
    layers: Vec<CompiledLayerWeights>,
    lm_head: Option<LmHeadDevice>,
    embed_tokens_f16: Vec<u8>,
    kv_store: CompiledKvStore,
    static_bufs: Vec<DeviceBuffer>,
    nvfp4_seq: Option<DenseNvfp4SeqBuf>,
    qkv_rows: usize,
    ws_flags: Option<u8>,
    attn_res: Option<AttnResRuntime>,
    moe_exec: Option<MoeExecutor>,
    hot_order_path: Option<PathBuf>,
    weight_label: &'static str,
    hf_fingerprint: String,
    nvme_fp: String,
    nvme_stage_bytes: usize,
    vram_cap_bytes: u64,
}

fn load_layers_two_pass(
    lc: &LoadCtx<'_>,
    list: &mut ImmediateList,
    fp8: (usize, usize),
    mut load_one: impl FnMut(
        &mut WeightPass<'_>,
        usize,
    ) -> Result<(DevSlice, DevSlice, CompiledLayerWeights), EngineError>,
) -> Result<(DeviceArena, Vec<DevSlice>, Vec<CompiledLayerWeights>, bool), EngineError> {
    let (h, nl) = (lc.cfg.hidden_size as usize, lc.plan.layers.len());
    let mpfx = lc.layer_prefix.strip_suffix("layers.").unwrap_or("model.");
    let weights = DeviceArena::new_with_class(MemoryClass::StreamingWeight);
    let tp = run_two_pass(lc.ctx, list, weights, Some(lc.src), fp8, |p| {
        let (mut nw, mut ls) = (Vec::with_capacity(nl * 2 + 1), Vec::with_capacity(nl));
        for l in 0..nl {
            let (in_ln, post_ln, lw) = load_one(p, l)?;
            nw.extend_from_slice(&[in_ln, post_ln]);
            ls.push(lw);
        }
        nw.push(p.norm(&format!("{mpfx}norm.weight"), false, h)?);
        Ok((nw, ls))
    })?;
    Ok((tp.arena, tp.value.0, tp.value.1, tp.need_f16_dense))
}

fn arena_parts(
    lc: &LoadCtx<'_>,
    (weight_arena, norm_weights, layers, lm_head, embed_tokens_f16): (
        DeviceArena,
        Vec<DevSlice>,
        Vec<CompiledLayerWeights>,
        Option<LmHeadDevice>,
        Vec<u8>,
    ),
    (static_bufs, full_pt, qkv_rows, attn_res, moe_exec, vram_cap_bytes): (
        Vec<DeviceBuffer>,
        Vec<i32>,
        usize,
        Option<AttnResRuntime>,
        Option<MoeExecutor>,
        u64,
    ),
    (fp, nvme_fp): (String, String),
) -> BackendParts {
    let kv_store = CompiledKvStore::Arena {
        kv_planes: lc.sb.kv_planes.clone(),
        full_page_table_host: full_pt,
        kv_quant: lc.opts.kv_quant,
    };
    args!(BackendParts; weight_arena: weight_arena, norm_weights: norm_weights, layers: layers, lm_head: lm_head,
        embed_tokens_f16: embed_tokens_f16, kv_store: kv_store, static_bufs: static_bufs, nvfp4_seq: None,
        qkv_rows: qkv_rows, ws_flags: None, attn_res: attn_res, moe_exec: moe_exec,
        hot_order_path: lc.hot_path.map(Path::to_path_buf), weight_label: "compiled", hf_fingerprint: fp,
        nvme_fp: nvme_fp, nvme_stage_bytes: NVME_STAGE_CAP_BYTES, vram_cap_bytes: vram_cap_bytes)
}

fn load_std_parts(
    lc: &LoadCtx<'_>,
    list: &mut ImmediateList,
    pad_k: usize,
    full_pages: usize,
    fps: (String, String),
) -> Result<BackendParts, EngineError> {
    let (cfg, h, inter) = (
        lc.cfg,
        lc.cfg.hidden_size as usize,
        lc.cfg.moe.moe_intermediate_size as usize,
    );
    let (_, embed) = lc.src.load_embed_tokens_f16()?;
    let lm_p = lc.src.load_lm_head(
        cfg.tie_word_embeddings,
        TensorDType::Q8_0,
        (1, 1),
        Some(pad_k),
    )?;
    let av = (cfg.active_lm_head_vocab as usize).min(lm_p.rows());
    let lm_head =
        LmHeadDevice::load_from_packed_with_active_vocab(lc.ctx, list, &lm_p, av, lc.max_slots)?;
    let eq = (ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32);
    let lens = ExpertByteLens::compute(eq.0, eq.1, h, inter);
    let (arena, nw, ls, _) = load_layers_two_pass(lc, list, (1, 1), |p, l| {
        load_std_layer(p, lc, (l, lc.sb.windows[l], pad_k, lens))
    })?;
    let mut sbufs = upload_rope_bufs(lc.ctx, list, cfg, lc.max_ctx, COMPILED_HEAD_DIM_GQA64)?;
    let full_pt: Vec<i32> = (0..full_pages as i32).collect();
    sbufs.push(upload_buf(lc.ctx, list, cast_slice(&full_pt))?);
    let (nl, ne) = (cfg.num_hidden_layers as usize, cfg.moe.num_experts as usize);
    let act = MoeActivation::GptOssSwiGlu {
        alpha: GPT_OSS_SWIGLU_ALPHA,
        limit: cfg.moe.swiglu_limit,
    };
    let mx = init_moe_exec(lc, list, (nl, ne, eq, act, 0, false), Vec::new())?;
    Ok(arena_parts(
        lc,
        (arena, nw, ls, Some(lm_head), embed),
        (sbufs, full_pt, cfg.qkv_dim() as usize, None, Some(mx), 0),
        fps,
    ))
}

fn load_mla_parts(
    lc: &LoadCtx<'_>,
    list: &mut ImmediateList,
    catalog: &KernelCatalog,
    (quants, bb, kv_bytes): ((ExpertQuant, ExpertQuant), usize, usize),
    fps: (String, String),
) -> Result<BackendParts, EngineError> {
    let (cfg, opts) = (lc.cfg, lc.opts);
    let (h, ne, inter) = (
        cfg.hidden_size as usize,
        cfg.moe.num_experts as usize,
        cfg.moe.moe_intermediate_size as usize,
    );
    let moe_ls = lc
        .plan
        .layers
        .iter()
        .filter(|l| matches!(l.channel_mixer, ChannelMixerSpec::SparseMoe { .. }))
        .count();
    let lens = ExpertByteLens::compute(quants.0, quants.1, h, inter);
    let mut ws_p = ArenaPlanner::default_arena();
    let _ = ws_p
        .reserve_layout::<CompiledWsSlices>(compiled_ws_spec_full(cfg, 0, lc.chunk_m, 0, false))?;
    let fixed =
        (bb + kv_bytes + ws_p.total_reserved_bytes() + SIZEOF_PREFILL_MOE_META + 64 * 1024 * 1024)
            as u64;
    let slot_b: usize = [lens.gu_qw, lens.gu_sc, lens.dn_qw, lens.dn_sc]
        .iter()
        .map(|v| v.next_multiple_of(DEFAULT_ARENA_ALIGNMENT))
        .sum();
    let (vram_cap, hot_cap) = plan_moe_vram_budget(
        lc.ctx,
        fixed,
        (moe_ls * slot_b) as u64,
        ne,
        opts.hot_experts_per_layer,
        opts.vram_cap_bytes,
        opts.vram_headroom_bytes,
        opts.vram_extra_reserve_bytes,
    );
    let (embed, lm_head) = load_embed_and_lm_head(
        lc.src,
        lc.ctx,
        list,
        None,
        lc.lm_head_dtype,
        lc.fp8_block,
        cfg,
        lc.max_slots,
    )?;
    let mut hl = Vec::with_capacity(usize::from(hot_cap < ne) * moe_ls);
    let mla_ctx = (cfg, lc.layer_prefix, lc.fp8_block, lc.moe_quant);
    let (arena, nw, ls, need_f16) = load_layers_two_pass(lc, list, lc.fp8_block, |p, l| {
        load_mla_layer_pass(
            p,
            lc.src,
            mla_ctx,
            &lc.plan.layers[l],
            (quants, lens, hot_cap),
            &mut hl,
        )
    })?;
    if need_f16 || lm_head.dtype() == TensorDType::F16 {
        catalog.hot_kernel(HotKernel::DenseF16)?;
    }
    let sbufs = upload_rope_bufs(lc.ctx, list, cfg, lc.max_ctx, MLA_ROPE_DIM)?;
    let dn_sk = i32::from((inter / 128).is_multiple_of(4)) * 4;
    let act = MoeActivation::SwiGlu {
        gate_cap: 0.0,
        up_cap: 0.0,
    };
    let mx = init_moe_exec(
        lc,
        list,
        (moe_ls, hot_cap, quants, act, dn_sk, opts.enable_eplb),
        hl,
    )?;
    Ok(arena_parts(
        lc,
        (arena, nw, ls, Some(lm_head), embed),
        (sbufs, Vec::new(), 0, None, Some(mx), vram_cap),
        fps,
    ))
}

fn load_attnres_parts(
    lc: &LoadCtx<'_>,
    list: &mut ImmediateList,
    (block_size, moe_top_p, moe_min_k): (usize, f32, usize),
    fps: (String, String),
) -> Result<BackendParts, EngineError> {
    let ld = lc
        .src
        .as_safetensors()
        .ok_or_else(|| EngineError::Runtime("AttnRes requires Safetensors".into()))?;
    let llm = lc.layer_prefix.strip_suffix(".layers.").unwrap_or("model");
    if !ld.has(&format!("{llm}.embed_norm.weight")) {
        return Err(EngineError::Runtime(
            "AttnRes requires embed_norm.weight".into(),
        ));
    }
    let (ek, h_embed_tokens) = load_attnres_embed_host(lc.ctx, ld, llm)?;
    let loaded = load_attnres_weights(
        lc.ctx,
        list,
        lc.src,
        ld,
        lc.cfg,
        (llm, lc.layer_prefix, ek),
        &lc.sb.windows,
    )?;
    let dims = (
        lc.max_ctx,
        lc.sb.ring_planes.len(),
        INKLING_SCONV_RING_SLOTS,
    );
    let l1_fp = LoopedAttnResFingerprint::from_plan(
        lc.model_name,
        lc.plan,
        lc.cfg,
        dims,
        (moe_top_p, moe_min_k),
    );
    let l1_slots = (0..lc.max_slots)
        .map(|_| (LoopedL1PrefixIndex::new(l1_fp), HashMap::new()))
        .collect();
    let h_logits_f32 =
        PinnedHostBuffer::alloc_aligned(lc.ctx, (lc.cfg.active_lm_head_vocab as usize) * 4)?;
    let ar = args!(AttnResRuntime; schedule: lc.plan.schedule, block_size: block_size, globals: loaded.globals, layers: loaded.ar_layers,
        ring_planes: lc.sb.ring_planes.clone(), visit_kv_slots: lc.sb.visit_kv_slots.clone(), h_embed_tokens: h_embed_tokens, h_logits_f32: h_logits_f32,
        h_l1_stage: None, moe_top_p: moe_top_p, moe_min_k: moe_min_k, moe_k_eff_calls: 0, l1_slots: l1_slots);
    let (nl, ne) = (
        lc.cfg.num_hidden_layers as usize,
        lc.cfg.moe.num_experts as usize,
    );
    let mq = if loaded.layers.iter().any(|l| matches!(l.channel_mixer, ChannelMixerWeights::Moe(ref m) if m.quants.0 == ExpertQuant::Nvfp4G16)) {
        ExpertQuant::Nvfp4G16
    } else {
        ExpertQuant::W4A16G128
    };
    let act = MoeActivation::SwiGlu {
        gate_cap: lc.cfg.moe.swiglu_gate_cap,
        up_cap: lc.cfg.moe.swiglu_up_cap,
    };
    let mx = init_moe_exec(lc, list, (nl, ne, (mq, mq), act, 0, false), Vec::new())?;
    Ok(arena_parts(
        lc,
        (loaded.arena, Vec::new(), loaded.layers, None, Vec::new()),
        (
            Vec::new(),
            Vec::new(),
            loaded.max_qrgs.max(6560),
            Some(ar),
            Some(mx),
            0,
        ),
        fps,
    ))
}

type MlaProbe = ((ExpertQuant, ExpertQuant), usize, Vec<KernelUnit>);

fn probe_mla_units(
    src: &CheckpointSource,
    plan: &ModelPlan,
    man: &HfDirManifest,
) -> Result<MlaProbe, EngineError> {
    let cfg = &man.config;
    let q = (
        ExpertQuant::from_tensor_dtype(man.gu_dtype)?,
        ExpertQuant::from_tensor_dtype(man.dn_dtype)?,
    );
    let (h, mpfx) = (
        cfg.hidden_size as usize,
        man.layer_prefix.strip_suffix("layers.").unwrap_or("model."),
    );
    let lens = ExpertByteLens::compute(q.0, q.1, h, cfg.moe.moe_intermediate_size as usize);
    let (mut dummy, mut w4) = (Vec::new(), man.lm_head_dtype == TensorDType::W4A16G32Asym);
    let mla_ctx = (
        cfg,
        man.layer_prefix.as_str(),
        man.fp8_block_size,
        man.moe_quant,
    );
    let layer_b = probe_pass(Some(src), man.fp8_block_size, |p| {
        for layer in &plan.layers {
            w4 |= load_mla_layer_pass(p, src, mla_ctx, layer, (q, lens, 0), &mut dummy)?
                .2
                .uses_w4_g32();
        }
        let _ = p.norm(&format!("{mpfx}norm.weight"), false, h)?;
        Ok(())
    })?;
    let v = cfg.vocab_size as usize;
    let (lm_w, lm_s) = lin_bytes(
        man.lm_head_dtype,
        if src.is_gguf() {
            v.next_multiple_of(64)
        } else {
            v
        },
        h,
    );
    let bb = layer_b
        + lm_w.next_multiple_of(DEFAULT_ARENA_ALIGNMENT)
        + lm_s.next_multiple_of(DEFAULT_ARENA_ALIGNMENT);
    let mut u = vec![
        KernelUnit::W4a16Gemv,
        KernelUnit::MoeW4a16,
        KernelUnit::MoeW3a16,
        KernelUnit::NormsRope,
        KernelUnit::EmbedSample,
        KernelUnit::Mla,
    ];
    let g32_e = q.0 == ExpertQuant::W4A16G32Asym || q.1 == ExpertQuant::W4A16G32Asym;
    for (on, ku) in [
        (w4, KernelUnit::W4a16G32Asym),
        (g32_e, KernelUnit::MoeW4a16G32Asym),
        (
            matches!(man.lm_head_dtype, TensorDType::F16 | TensorDType::Q8_0),
            KernelUnit::Dflash2,
        ),
    ] {
        if on {
            u.push(ku);
        }
    }
    Ok((q, bb, u))
}

struct ProbedMoeLayout {
    quants: (ExpertQuant, ExpertQuant),
    lens: ExpertByteLens,
    projections: usize,
    expert_total_bytes: usize,
}

fn moe_quant_from_plan(plan: &ModelPlan) -> MoeQuantMode {
    use ChannelMixerSpec::SparseMoe as Sm;
    use TensorDType::{W4A16G32Asym as G32, W3A16G64 as W3};
    plan.layers
        .iter()
        .find_map(|l| match l.channel_mixer {
            Sm {
                gu_dtype: W3,
                dn_dtype: W3,
                ..
            } => Some(MoeQuantMode::W3a16G64),
            Sm { gu_dtype: W3, .. } => Some(MoeQuantMode::W3GuW4Dn),
            Sm { gu_dtype: G32, .. } | Sm { dn_dtype: G32, .. } => Some(MoeQuantMode::W4a16G32Asym),
            Sm { .. } => Some(MoeQuantMode::W4a16G128),
            _ => None,
        })
        .unwrap_or(MoeQuantMode::W4a16G128)
}

#[expect(
    clippy::too_many_lines,
    reason = "probing per-layer dtypes, MoE expert sizing, and required kernel units"
)]
fn probe_paged_layout(
    src: &CheckpointSource,
    plan: &ModelPlan,
    cfg: &ModelConfig,
    meta: &CompiledPlanMeta,
    mq: MoeQuantMode,
    opts: &CompiledLoadOptions,
) -> Result<
    (
        TensorDType,
        TensorDType,
        Vec<KernelUnit>,
        Option<ProbedMoeLayout>,
    ),
    EngineError,
> {
    let (pfb, hfb) = if meta.num_gdn_layers > 0 {
        let fb = if opts.weight_precision == WeightPrecision::W4 {
            TensorDType::W4A16G128
        } else {
            TensorDType::F16
        };
        (fb, fb)
    } else {
        xedeek_hf::precision::dense_targets(opts.weight_precision)
    };
    let lm_pfx = plan
        .tensor_map
        .lm_head_key
        .as_deref()
        .unwrap_or(&plan.tensor_map.embed_key)
        .trim_end_matches(".weight");
    let lm_dt = if src.is_gguf() {
        plan.quant.lm_head
    } else {
        src.probe_linear_dtype(lm_pfx, hfb)?
    };
    let is_g32 = |dt| dt == TensorDType::W4A16G32Asym;
    let (mut g32, mut q8_mlp, mut attn_dts, mut bias_b) =
        (is_g32(lm_dt), false, Vec::new(), 0usize);
    let (qkvd, ne) = (cfg.qkv_dim() as usize, cfg.moe.num_experts as usize);
    for layer in &plan.layers {
        let lp = format!("{}{}", plan.tensor_map.layer_prefix, layer.layer_idx);
        match layer.token_mixer {
            TokenMixerSpec::Gqa {
                interleaved_q_gate, ..
            } => {
                let (qp, kp, vp) = (
                    format!("{lp}.self_attn.q_proj"),
                    format!("{lp}.self_attn.k_proj"),
                    format!("{lp}.self_attn.v_proj"),
                );
                let (qdt, odt) = (
                    src.probe_qkv_dtype(&qp, &kp, &vp, pfb)?,
                    src.probe_linear_dtype(&format!("{lp}.self_attn.o_proj"), pfb)?,
                );
                g32 |= is_g32(qdt)
                    || is_g32(odt)
                    || (interleaved_q_gate && is_g32(src.probe_linear_dtype(&qp, pfb)?));
                if meta.num_moe_layers > 0 {
                    let hb = [&qp, &kp, &vp]
                        .iter()
                        .any(|k| src.has(&format!("{k}.bias")));
                    bias_b += usize::from(hb) * qkvd * 2
                        + usize::from(src.has(&format!("{lp}.mlp.gate.bias"))) * ne * 4;
                    attn_dts.push((qdt, odt));
                }
            }
            TokenMixerSpec::Gdn { .. } => {
                let zp = format!("{lp}.linear_attn.in_proj_z");
                g32 |=
                    is_g32(src.probe_linear_dtype(&format!("{lp}.linear_attn.in_proj_qkv"), pfb)?)
                        || is_g32(
                            src.probe_linear_dtype(&format!("{lp}.linear_attn.out_proj"), pfb)?,
                        )
                        || (["weight", "qweight", "weight_packed"]
                            .iter()
                            .any(|s| src.has(&format!("{zp}.{s}")))
                            && is_g32(src.probe_linear_dtype(&zp, pfb)?));
            }
            _ => {}
        }
        if matches!(layer.channel_mixer, ChannelMixerSpec::DenseMlp { .. }) {
            let gdt = src.probe_gate_up_dtype(
                &format!("{lp}.mlp.gate_proj"),
                &format!("{lp}.mlp.up_proj"),
                pfb,
            )?;
            g32 |=
                is_g32(gdt) || is_g32(src.probe_linear_dtype(&format!("{lp}.mlp.down_proj"), pfb)?);
            q8_mlp |= gdt == TensorDType::Q8_0;
        }
    }
    let moe = (meta.num_moe_layers > 0).then(|| -> Result<ProbedMoeLayout, EngineError> {
        let m0 = plan.layers.iter().position(|l| matches!(l.channel_mixer, ChannelMixerSpec::SparseMoe { .. })).unwrap_or(0);
        let (gdt, ddt) = src.probe_expert_dtypes(&plan.tensor_map.layer_prefix, m0, mq)?;
        let quants = (ExpertQuant::from_tensor_dtype(gdt)?, ExpertQuant::from_tensor_dtype(ddt)?);
        let lens = ExpertByteLens::compute(quants.0, quants.1, cfg.hidden_size as usize, cfg.moe.moe_intermediate_size as usize);
        let gs = usize::from(quants.0 == ExpertQuant::Nvfp4G16) * 8 + usize::from(quants.1 == ExpertQuant::Nvfp4G16) * 4;
        let rows = if src.is_gguf() { (cfg.vocab_size as usize).next_multiple_of(64) } else { cfg.vocab_size as usize };
        Ok(args!(ProbedMoeLayout; quants: quants, lens: lens, projections: projection_bytes(cfg, rows, lm_dt, attn_dts)? + bias_b, expert_total_bytes: lens.total_bytes() + gs))
    }).transpose()?;
    let has_eq = |eq| {
        moe.as_ref()
            .is_some_and(|m| m.quants.0 == eq || m.quants.1 == eq)
    };
    let mut u = vec![
        KernelUnit::W4a16Gemv,
        KernelUnit::NormsRope,
        KernelUnit::EmbedSample,
        KernelUnit::FlashAttn,
        KernelUnit::Nvfp4,
    ];
    for (on, ku) in [
        (
            meta.num_gdn_layers > 0 || moe.is_some(),
            KernelUnit::HcQsaPle,
        ),
        (meta.num_gdn_layers > 0, KernelUnit::GatedDeltanet),
        (meta.num_gdn_layers > 0, KernelUnit::GqaRope),
        (moe.is_some(), KernelUnit::MoeW4a16),
        (
            has_eq(ExpertQuant::W4A16G32Asym),
            KernelUnit::MoeW4a16G32Asym,
        ),
        (has_eq(ExpertQuant::W3A16G64), KernelUnit::MoeW3a16),
        (g32, KernelUnit::W4a16G32Asym),
        (q8_mlp, KernelUnit::Mla),
        (
            matches!(lm_dt, TensorDType::F16 | TensorDType::Q8_0) || opts.max_batch_size > 1,
            KernelUnit::Dflash2,
        ),
    ] {
        if on {
            u.push(ku);
        }
    }
    Ok((pfb, hfb, u, moe))
}

fn load_paged_gqa_pass(
    p: &mut WeightPass<'_>,
    src: &CheckpointSource,
    cfg: &ModelConfig,
    fb: TensorDType,
    lp: &str,
    (hd, qk_norm, add1, interleaved, gt): (usize, bool, bool, bool, AttnGateType),
) -> Result<TokenMixerWeights, EngineError> {
    let (h, qd, qkvd, z) = (
        cfg.hidden_size as usize,
        cfg.q_dim() as usize,
        cfg.qkv_dim() as usize,
        DevSlice::null(),
    );
    let (qkv, gate) = if interleaved {
        let (qp, kp, vp) = (
            format!("{lp}.self_attn.q_proj"),
            format!("{lp}.self_attn.k_proj"),
            format!("{lp}.self_attn.v_proj"),
        );
        let (qdt, gdt) = (
            src.probe_qkv_dtype(&qp, &kp, &vp, fb)?,
            src.probe_linear_dtype(&qp, fb)?,
        );
        let (qq, gq) = (
            WeightQuant::from_tensor_dtype(qdt)?,
            WeightQuant::from_tensor_dtype(gdt)?,
        );
        let (w, s) = (
            p.alloc_slice(qq.qweight_bytes(qkvd, h))?,
            p.alloc_slice(qq.scale_bytes(qkvd, h))?,
        );
        let (gw, gs) = (
            p.alloc_slice(gq.qweight_bytes(qd, h))?,
            p.alloc_slice(gq.scale_bytes(qd, h))?,
        );
        let (mut qkv, mut ag) = (QkvWeight::default(), LinearWeight::default());
        if p.is_upload() {
            let (q_p, gate_p) = src.load_deinterleaved_q_gate(
                &qp,
                cfg.num_attention_heads as usize,
                hd,
                h,
                qdt,
                gdt,
            )?;
            let qkv_p = concat_packed_linears(&[
                q_p,
                src.load_linear_with_target_dtype(&kp, qdt, p.fp8_block())?,
                src.load_linear_with_target_dtype(&vp, qdt, p.fp8_block())?,
            ])?;
            check_packed_shape(&format!("{lp}.self_attn.qkv"), &qkv_p, qkvd, h)?;
            check_packed_shape(&format!("{lp}.self_attn.attn_gate"), &gate_p, qd, h)?;
            let (quant, _) = p.packed_at(w, s, &qkv_p)?;
            let qgs = qkv_p.qkv_global_scales();
            p.need_qkv_planar |= quant == WeightQuant::Nvfp4G16 && !qkv_scales_equal(qgs);
            qkv = args!(QkvWeight; quant: quant, w: w, s: s, bias: z, gs: qgs);
            let (gq, ggs) = p.packed_at(gw, gs, &gate_p)?;
            ag = args!(LinearWeight; quant: gq, w: gw, s: gs, global_scale: ggs, out_features: qd as i32, in_features: h as i32);
        }
        (qkv, Some(ag))
    } else {
        (QkvWeight::load_pass(p, lp, qkvd, h, fb)?, None)
    };
    Ok(TokenMixerWeights::Gqa(args!(GqaLayerWeights;
        qkv: qkv, qkv_out: qkvd as i32, qkv_in: h as i32, qkv_bias: z,
        q_norm: p.norm_if(qk_norm, &format!("{lp}.self_attn.q_norm.weight"), add1, hd)?,
        k_norm: p.norm_if(qk_norm, &format!("{lp}.self_attn.k_norm.weight"), add1, hd)?,
        gate: gate, gate_type: gt, o_proj: p.linear_probed(&format!("{lp}.self_attn.o_proj"), fb, h, qd)?,
        o_bias: z, sinks: z, window: CompiledAttnWindow::Full)))
}

#[expect(
    clippy::too_many_lines,
    reason = "two-pass layer weight sizing and upload across GQA/GDN/DenseMlp/SparseMoe"
)]
fn load_paged_layer_pass(
    p: &mut WeightPass<'_>,
    lc: &LoadCtx<'_>,
    (meta, pfb, ml, hot_cap, persisted): (
        &CompiledPlanMeta,
        TensorDType,
        Option<&ProbedMoeLayout>,
        usize,
        Option<&PersistedHotOrder>,
    ),
    layer: &LayerPlan,
    (gdn_seq, moe_seq): (&mut usize, &mut usize),
    residency: Option<&mut ExpertResidencyTracker>,
    host_layers: &mut Vec<LayerColdBank>,
) -> Result<(DevSlice, DevSlice, CompiledLayerWeights), EngineError> {
    let (h, z, lp) = (
        lc.cfg.hidden_size as usize,
        DevSlice::null(),
        format!("{}{}", lc.layer_prefix, layer.layer_idx),
    );
    let in_ln = p.norm(
        &format!("{lp}.input_layernorm.weight"),
        meta.norm_add_one,
        h,
    )?;
    let token_mixer = match layer.token_mixer {
        TokenMixerSpec::Gqa {
            head_dim,
            qk_norm,
            interleaved_q_gate,
            output_gate,
            ..
        } if head_dim == 128 || head_dim == 256 => load_paged_gqa_pass(
            p,
            lc.src,
            lc.cfg,
            pfb,
            &lp,
            (
                head_dim as usize,
                qk_norm,
                meta.norm_add_one,
                interleaved_q_gate && head_dim == 256,
                output_gate,
            ),
        )?,
        TokenMixerSpec::Gdn { .. } => {
            let gi = *gdn_seq;
            *gdn_seq += 1;
            TokenMixerWeights::Gdn(p.with_prefix(&lp, |p| load_gdn_layer_pass(p, lc.cfg, pfb, gi))?)
        }
        ref o => {
            return Err(EngineError::InvalidInput(format!(
                "unsupported token mixer: {o:?}"
            )))
        }
    };
    let post_ln = p.norm(
        &format!("{lp}.post_attention_layernorm.weight"),
        meta.norm_add_one,
        h,
    )?;
    let channel_mixer = match layer.channel_mixer {
        ChannelMixerSpec::DenseMlp {
            intermediate_size, ..
        } => ChannelMixerWeights::Dense(DenseMlpWeights::Fused {
            mlp: FusedDenseMlpWeights::load_pass(
                p,
                &format!("{lp}.mlp"),
                intermediate_size as usize,
                h,
                pfb,
            )?,
            inter: intermediate_size as i32,
        }),
        ChannelMixerSpec::SparseMoe { .. } => {
            let ml = ml.ok_or_else(|| EngineError::Runtime("missing probed MoE layout".into()))?;
            let (mi, ne) = (*moe_seq, lc.cfg.moe.num_experts as usize);
            *moe_seq += 1;
            let (rw, rw_f16) = p.f16_and_keep(&format!("{lp}.mlp.gate.weight"), ne * h)?;
            let (rb, rb_v) = p.f32_and_keep_if(
                lc.src.has(&format!("{lp}.mlp.gate.bias")),
                &format!("{lp}.mlp.gate.bias"),
                ne,
            )?;
            let spec = RoutedExpertPassSpec::new(ne, h, hot_cap, ml.quants, ml.lens);
            let seed = if p.is_upload() {
                ExpertSeedPolicy::Residency {
                    residency: residency
                        .ok_or_else(|| EngineError::Runtime("missing MoE residency".into()))?,
                    moe_layer_idx: mi,
                    router_w_f16: &rw_f16,
                    router_bias: rb_v.as_deref(),
                    persisted,
                    identity_if_full: true,
                }
            } else {
                ExpertSeedPolicy::Identity
            };
            let (experts, bank) = load_routed_experts_pass(p, &spec, seed, None, || {
                Ok(lc.src.load_moe_experts_layer(
                    lc.layer_prefix,
                    layer.layer_idx as usize,
                    ne,
                    lc.cfg.moe.moe_intermediate_size as usize,
                    h,
                    lc.moe_quant,
                    lc.fp8_block,
                )?)
            })?;
            if p.is_upload() {
                host_layers.push(bank.unwrap_or_default());
            }
            ChannelMixerWeights::Moe(
                args!(MoeLayerWeights; router_w: rw, router_bias: rb, quants: ml.quants, experts: experts, experts_gu_bias: z, experts_dn_bias: z, shared_mlp: None),
            )
        }
        ChannelMixerSpec::None => {
            return Err(EngineError::InvalidInput(
                "unsupported ChannelMixerSpec::None".into(),
            ))
        }
    };
    Ok((
        in_ln,
        post_ln,
        CompiledLayerWeights {
            token_mixer,
            channel_mixer,
        },
    ))
}

#[expect(
    clippy::too_many_lines,
    reason = "paged GQA-128/256 + GDN + HybridMoE weight/KV/MoE assembly"
)]
fn load_paged_parts(
    lc: &LoadCtx<'_>,
    list: &mut ImmediateList,
    catalog: &KernelCatalog,
    (meta, pfb, hfb, ml, fp_in): (
        &CompiledPlanMeta,
        TensorDType,
        TensorDType,
        Option<&ProbedMoeLayout>,
        Option<&str>,
    ),
) -> Result<BackendParts, EngineError> {
    let (cfg, opts, h) = (lc.cfg, lc.opts, lc.cfg.hidden_size as usize);
    let base_fp = format!(
        "{}|weights={}",
        fp_in.unwrap_or_default(),
        opts.weight_precision
    );
    let hot_dir = opts
        .hot_order_cache_dir
        .as_deref()
        .or(opts.kv_cache_dir.as_deref());
    let mut moe_init = ml.map(|m| -> Result<_, EngineError> {
        let b = resolve_vram_budget(cfg, opts, m.projections, m.expert_total_bytes, lc.max_ctx, lc.ctx.device_info().total_vram_bytes)?;
        let (nl, ne) = (cfg.num_hidden_layers as usize, cfg.moe.num_experts as usize);
        let rcfg = pod!(ExpertResidencyConfig; num_layers = cfg.num_hidden_layers, num_experts = cfg.moe.num_experts, hot_capacity = b.hot_cap as u32, max_swaps_per_rebalance = 1);
        let (hp, per, res) = init_eplb_residency(hot_dir.filter(|_| b.hot_cap < ne), &base_fp, nl, ne, rcfg)?;
        Ok((b, hp, per, res))
    }).transpose()?;
    let (hot_cap, persisted, mut res_ref) = match moe_init.as_mut() {
        Some((b, _, p, r)) => (b.hot_cap, p.take(), Some(r)),
        None => (0, None, None),
    };
    let mut hl = Vec::with_capacity(meta.num_moe_layers);
    let tp = run_two_pass(
        lc.ctx,
        list,
        DeviceArena::for_device_with_class(lc.ctx, MemoryClass::StreamingWeight),
        Some(lc.src),
        lc.fp8_block,
        |p| {
            let (mut nw, mut ls, mut gs, mut ms) = (
                Vec::with_capacity(lc.plan.layers.len() * 2 + 1),
                Vec::with_capacity(lc.plan.layers.len()),
                0,
                0,
            );
            for layer in &lc.plan.layers {
                let (i, o, lw) = load_paged_layer_pass(
                    p,
                    lc,
                    (meta, pfb, ml, hot_cap, persisted.as_ref()),
                    layer,
                    (&mut gs, &mut ms),
                    res_ref.as_deref_mut(),
                    &mut hl,
                )?;
                nw.extend_from_slice(&[i, o]);
                ls.push(lw);
            }
            nw.push(p.norm(&lc.plan.tensor_map.final_norm_key, meta.norm_add_one, h)?);
            Ok((nw, ls))
        },
    )?;
    let (norm_weights, layers) = tp.value;
    let (embed, lm_head) = load_embed_and_lm_head(
        lc.src,
        lc.ctx,
        list,
        Some(&lc.plan.tensor_map),
        hfb,
        lc.fp8_block,
        cfg,
        MAX_VERIFY_M,
    )?;
    let head_q = WeightQuant::from_tensor_dtype(lm_head.dtype())?;
    if tp.need_f16_dense || head_q == WeightQuant::F16 {
        catalog.hot_kernel(HotKernel::DenseF16)?;
    }
    let kv_pages = moe_init.as_ref().map_or_else(
        || lc.max_ctx.div_ceil(KV_PAGE_TOKENS) * lc.max_slots,
        |(b, ..)| b.shared_kv_pages,
    );
    let kv = PagedKvDevice::new_with_shared_pool(
        lc.ctx,
        args!(PagedKvConfig; num_kv_layers: meta.num_kv_layers.max(1), num_kv_heads: cfg.num_key_value_heads as usize, head_dim: cfg.head_dim as usize, max_ctx: lc.max_ctx, kv_quant: opts.kv_quant),
        lc.max_slots,
        kv_pages,
    )?;
    let rot_dim = super::paged_rotary_dim(cfg, meta.num_gdn_layers);
    let (d_rc, d_rs) = upload_rope_tables_buf(
        lc.ctx,
        list,
        lc.max_ctx,
        rot_dim,
        cfg.rope_theta,
        cfg.mixer.rope_yarn,
        cfg.mixer.rope_llama3,
        cfg.mixer.rope_freqs.as_deref(),
    )?;
    let nvfp4_seq = tp
        .need_nvfp4_seq
        .then(|| DenseNvfp4SeqBuf::allocate(lc.ctx, list, lc.chunk_m.max(MAX_VERIFY_M)))
        .transpose()?;
    let moe_exec = match (moe_init.as_mut(), ml) {
        (Some((b, _, _, res)), Some(m)) => {
            let h_st = populate_slot_table(res, meta.num_moe_layers, cfg.moe.num_experts as usize)?;
            let taken = std::mem::replace(
                res,
                ExpertResidencyTracker::new(ExpertResidencyConfig::default())?,
            );
            let mc = MoeExecConfig {
                dn_split_k: 1,
                mode: MoeExecMode::Standard {
                    use_dynamic_keff: true,
                    enable_verify_batch: true,
                },
                ..MoeExecConfig::from_model_cfg(
                    cfg,
                    b.hot_cap,
                    m.quants,
                    lc.chunk_m,
                    opts.enable_eplb,
                )
            };
            Some(MoeExecutor::new(
                lc.ctx,
                list,
                mc,
                taken,
                hl,
                opts.cpu_threads,
                h_st,
            )?)
        }
        _ => None,
    };
    let weight_label = compute_weight_label(head_q, &layers);
    let hf_fp = format!("{base_fp}|actual={weight_label}|head={}", head_q.label());
    let nvme_fp = format!(
        "{}|fp={hf_fp}|paged-kv-v2={:?}|ctx={}|l={}|h={}",
        opts.kv_quant,
        cfg.family.as_str(),
        lc.max_ctx,
        cfg.num_hidden_layers,
        cfg.hidden_size
    );
    let gdn_sb = if meta.num_gdn_layers > 0 {
        let (c1, r1) = gdn_layer_state_bytes(cfg);
        (meta.num_gdn_layers * c1)
            .min(NVME_STAGE_CAP_BYTES)
            .max((meta.num_gdn_layers * r1).min(NVME_STAGE_CAP_BYTES))
            .max(64 * 1024)
    } else {
        NVME_STAGE_CAP_BYTES
    };
    let nvme_stage_bytes = kv.bytes_per_page().max(gdn_sb);
    let mut fl = 0u8;
    for (on, bit) in [
        (tp.need_mlp_up, WS_MLP_UP),
        (tp.need_qkv_planar, WS_QKV_PLANAR),
        (meta.has_gqa256_gate, WS_GQA256_GATE),
        (meta.num_gdn_layers > 0, WS_GDN),
        (meta.num_moe_layers > 0, WS_MOE | WS_ROUTER512),
    ] {
        if on {
            fl |= bit;
        }
    }
    let (vram_cap_bytes, hot_order_path) =
        moe_init.map_or((0, None), |(b, hp, ..)| (b.vram_cap_bytes, hp));
    Ok(
        args!(BackendParts; weight_arena: tp.arena, norm_weights: norm_weights, layers: layers, lm_head: Some(lm_head),
        embed_tokens_f16: embed, kv_store: CompiledKvStore::Paged(Box::new(kv)), static_bufs: vec![d_rc, d_rs], nvfp4_seq: nvfp4_seq,
        qkv_rows: cfg.qkv_dim() as usize, ws_flags: Some(fl), attn_res: None, moe_exec: moe_exec, hot_order_path: hot_order_path,
        weight_label: weight_label, hf_fingerprint: hf_fp, nvme_fp: nvme_fp, nvme_stage_bytes: nvme_stage_bytes, vram_cap_bytes: vram_cap_bytes),
    )
}

fn compute_weight_label(head: WeightQuant, layers: &[CompiledLayerWeights]) -> &'static str {
    let mut projs = Vec::with_capacity(layers.len() * 5);
    for lw in layers {
        lw.push_projection_quants(&mut projs);
    }
    let mut iter = projs.into_iter();
    let body = iter.next().filter(|first| iter.all(|q| q == *first));
    use WeightQuant::{Nvfp4G16 as Nv, W4A16G32Asym as W4G32, F16, Q8G128 as Q8, W4A16G128 as W4};
    match (head, body) {
        (F16, Some(F16)) => "dense_f16",
        (Q8, Some(Q8)) => "dense_q8",
        (W4, Some(W4)) => "dense_w4a16",
        (W4G32, Some(W4G32)) => "dense_w4a16_g32_asym",
        (Q8, Some(W4G32)) => "dense_w4a16_g32_asym_head_q8",
        (Nv, Some(Nv)) => "dense_nvfp4",
        (Q8, Some(W4)) => "dense_w4a16_head_q8",
        (F16, Some(W4)) => "dense_w4a16_head_f16",
        _ => "dense_mixed",
    }
}

fn enrich_plan_tensor_map(
    plan: &mut ModelPlan,
    src: &CheckpointSource,
    man: &HfDirManifest,
) -> Result<(), EngineError> {
    plan.tensor_map.layer_prefix.clone_from(&man.layer_prefix);
    let (ek, lk) = match src.as_safetensors() {
        Some(ld) => {
            let (e, l) = embed_and_lm_keys(ld, &man.config)?;
            (e.to_owned(), l.map(str::to_owned))
        }
        None => (
            "token_embd.weight".into(),
            (!man.config.tie_word_embeddings).then(|| "output.weight".into()),
        ),
    };
    let nc = if man.layer_prefix.starts_with("model.language_model.") {
        ["model.language_model.norm.weight", "model.norm.weight"]
    } else {
        ["model.norm.weight", "model.language_model.norm.weight"]
    };
    plan.tensor_map.final_norm_key = src
        .find_first(&nc)
        .map(str::to_owned)
        .ok_or_else(|| EngineError::Runtime("missing final norm.weight".into()))?;
    (plan.tensor_map.embed_key, plan.tensor_map.lm_head_key) = (ek, lk);
    (plan.quant.lm_head, plan.quant.fp8_block_size) =
        (man.lm_head_dtype, Some(man.fp8_block_size.0 as u32));
    for l in &mut plan.layers {
        if let TokenMixerSpec::Gqa {
            ref mut qk_norm, ..
        } = l.token_mixer
        {
            let lp = format!("{}{}", plan.tensor_map.layer_prefix, l.layer_idx);
            *qk_norm = src.has(&format!("{lp}.self_attn.q_norm.weight"))
                && src.has(&format!("{lp}.self_attn.k_norm.weight"));
        }
    }
    Ok(())
}

impl CompiledEngine {
    /// Loads any linear standard-residual [`ModelPlan`] (GQA-128, GDN + GQA-256, DenseMlp, or SparseMoE).
    pub fn load_from_plan(
        model_path: &Path,
        plan: &ModelPlan,
        fingerprint: Option<&str>,
        opts: &CompiledLoadOptions,
    ) -> Result<Self, EngineError> {
        validate_options(opts)?;
        let src = CheckpointSource::open(model_path)?;
        let (cfg, meta) = plan_to_compiled_config(plan)?;
        let fp8 = plan
            .quant
            .fp8_block_size
            .map_or((128, 128), |b| (b as usize, b as usize));
        Self::load_inner(
            model_path,
            &src,
            plan,
            &cfg,
            (
                fingerprint,
                fp8,
                moe_quant_from_plan(plan),
                plan.quant.lm_head,
            ),
            None,
            Some(&meta),
            opts,
        )
    }

    /// Loads any [`EngineRoute::Compiled`] checkpoint (Safetensors or GGUF) via [`CheckpointSource`].
    pub fn load(model_path: &Path, opts: &CompiledLoadOptions) -> Result<Self, EngineError> {
        validate_options(opts)?;
        let mut man = inspect_model_path(model_path)?;
        man.config.normalize_active_vocab();
        let mut plan = ModelPlan::from_config(&man.config)?;
        if plan.route() != EngineRoute::Compiled {
            return Err(EngineError::Runtime(format!(
                "expected EngineRoute::Compiled (got {:?})",
                plan.route()
            )));
        }
        let src = CheckpointSource::open(model_path)?;
        let is_paged = !matches!(plan.residual, ResidualSpec::AttnRes { .. })
            && !plan.has_mla()
            && man.config.head_dim as usize != COMPILED_HEAD_DIM_GQA64;
        let meta = if is_paged {
            enrich_plan_tensor_map(&mut plan, &src, &man)?;
            Some(plan_to_compiled_config(&plan)?)
        } else {
            None
        };
        let (cfg, pm, man_opt) = match meta.as_ref() {
            Some((c, m)) => (*c, Some(m), None),
            None => (man.config, None, Some(&man)),
        };
        Self::load_inner(
            model_path,
            &src,
            &plan,
            &cfg,
            (
                Some(&man.fingerprint),
                man.fp8_block_size,
                man.moe_quant,
                man.lm_head_dtype,
            ),
            man_opt,
            pm,
            opts,
        )
    }

    #[expect(
        clippy::too_many_lines,
        clippy::too_many_arguments,
        reason = "single unified CompiledEngine assembly pipeline"
    )]
    fn load_inner(
        model_path: &Path,
        src: &CheckpointSource,
        plan: &ModelPlan,
        cfg: &ModelConfig,
        (fp_in, fp8_block, moe_quant, lm_head_dtype): (
            Option<&str>,
            (usize, usize),
            MoeQuantMode,
            TensorDType,
        ),
        man: Option<&HfDirManifest>,
        paged_meta: Option<&CompiledPlanMeta>,
        opts: &CompiledLoadOptions,
    ) -> Result<Self, EngineError> {
        let t0 = Instant::now();
        let ar_block = match plan.residual {
            ResidualSpec::AttnRes { block_size } => Some((block_size as usize).max(1)),
            _ => None,
        };
        let (is_ar, is_mla, is_paged) = (ar_block.is_some(), plan.has_mla(), paged_meta.is_some());
        if let Some(m) = paged_meta {
            xedeek_hf::precision::validate_precision(cfg.family, opts.weight_precision)?;
            if m.num_moe_layers > 0 && opts.weight_precision == WeightPrecision::Native {
                if let Some(ld) = src.as_safetensors() {
                    xedeek_hf::require_packed_experts(
                        ld,
                        &plan.tensor_map.layer_prefix,
                        cfg.num_hidden_layers as usize,
                        cfg.moe.num_experts as usize,
                    )?;
                }
            }
        }
        let (h, n_kv, hd) = (
            cfg.hidden_size as usize,
            cfg.num_key_value_heads as usize,
            cfg.head_dim as usize,
        );
        let pad_k = if is_ar || is_mla || is_paged {
            0
        } else {
            h.next_multiple_of(128)
        };
        let max_ctx = opts.max_ctx.clamp(1, cfg.max_position_embeddings as usize);
        let (dc_cfg, z_toks) = plan_zero_host_kv_window(opts, max_ctx)?;
        let vram_kv_tokens = if is_mla { z_toks } else { max_ctx };
        let chunk_m = opts.prefill_chunk_m.clamp(
            1,
            if is_paged {
                PREFILL_CHUNK_M
            } else {
                COMPILED_PREFILL_CHUNK_M
            },
        );
        let num_gdn = paged_meta.as_ref().map_or(0, |m| m.num_gdn_layers);
        let max_slots = opts.max_batch_size.clamp(
            1,
            if num_gdn > 0 {
                MAX_GDN_BATCH_SIZE
            } else {
                MAX_COMPILED_BATCH_SIZE
            },
        );
        let sb = build_compiled_state_layout(plan, cfg, vram_kv_tokens, chunk_m, max_slots)?;
        let lcfg = args!(LowerConfig; pad_k: pad_k.max(h), swa_ring_cap: sb.swa_ring_cap, kv_quant: opts.kv_quant, use_gpt_oss_swiglu: !is_ar && !is_mla && !is_paged && cfg.moe.swiglu_limit > 0.0);
        let program = CompiledProgram::compile(plan, &lcfg)?;
        let paged_probe = paged_meta
            .map(|m| probe_paged_layout(src, plan, cfg, m, moe_quant, opts))
            .transpose()?;
        let mla_probe = man
            .filter(|_| is_mla)
            .map(|m| probe_mla_units(src, plan, m))
            .transpose()?;
        let units: &[KernelUnit] = paged_probe
            .as_ref()
            .map(|x| x.2.as_slice())
            .or_else(|| mla_probe.as_ref().map(|x| x.2.as_slice()))
            .unwrap_or(if is_ar {
                ATTNRES_KERNEL_UNITS
            } else {
                STD_KERNEL_UNITS
            });
        let ctx = L0Context::new()?;
        let mut runtime = L0Runtime::new(ctx.clone());
        let catalog = KernelCatalog::load_units_from_dir(&ctx, &opts.kernels_dir, units)?;
        let mut state_arena = sb.layout.materialize(&ctx)?;
        if sb.gdn_planes.is_some() {
            let list = runtime.compute()?;
            for s in 0..max_slots {
                state_arena.zero_slot_recurrent(list, s)?;
            }
            list.synchronize()?;
        }
        let moe_top_p = if is_paged {
            opts.moe_top_p
        } else {
            opts.moe_top_p.clamp(0.01, 1.0)
        };
        let moe_min_k = if is_paged {
            opts.moe_min_k
        } else {
            opts.moe_min_k
                .clamp(1, cfg.moe.num_experts_per_tok.max(1) as usize)
        };
        let model_name = model_path.file_name().map_or_else(
            || cfg.family.as_str().into(),
            |s| s.to_string_lossy().into_owned(),
        );
        let fp_str = fp_in.unwrap_or_default().to_owned();
        let hot_path = opts
            .hot_order_cache_dir
            .as_deref()
            .map(|d| hot_order_cache_path(d, &fp_str));
        let lpfx = man.map_or(plan.tensor_map.layer_prefix.as_str(), |m| {
            m.layer_prefix.as_str()
        });
        let lc = args!(LoadCtx; ctx: &ctx, src: src, layer_prefix: lpfx, fp8_block: fp8_block, moe_quant: moe_quant,
            lm_head_dtype: lm_head_dtype, plan: plan, cfg: cfg, opts: opts, sb: &sb, model_name: &model_name,
            hot_path: hot_path.as_deref(), max_ctx: max_ctx, chunk_m: chunk_m, max_slots: max_slots);
        let arena_nvme_fp = format!(
            "compiled:{fp_str}:ctx={max_ctx}:swa={}:q={:?}:tp={}:mk={moe_min_k}",
            sb.swa_ring_cap,
            opts.kv_quant,
            moe_top_p.to_bits()
        );
        let parts =
            if let (Some(m), Some((pfb, hfb, _, ref ml))) = (paged_meta, paged_probe.as_ref()) {
                load_paged_parts(
                    &lc,
                    runtime.compute()?,
                    &catalog,
                    (m, *pfb, *hfb, ml.as_ref(), fp_in),
                )?
            } else if let Some((q, bb, _)) = mla_probe {
                load_mla_parts(
                    &lc,
                    runtime.compute()?,
                    &catalog,
                    (q, bb, state_arena.total_allocated_bytes()),
                    (fp_str, arena_nvme_fp),
                )?
            } else if let Some(bs) = ar_block {
                load_attnres_parts(
                    &lc,
                    runtime.compute()?,
                    (bs, moe_top_p, moe_min_k),
                    (fp_str, arena_nvme_fp),
                )?
            } else {
                load_std_parts(
                    &lc,
                    runtime.compute()?,
                    pad_k,
                    max_ctx.div_ceil(KV_PAGE_TOKENS).max(1),
                    (fp_str, arena_nvme_fp),
                )?
            };
        let ws_init = if is_ar || is_paged {
            DeviceArena::for_device_with_class(&ctx, MemoryClass::L3ResidentScratch)
        } else {
            DeviceArena::new_with_class(MemoryClass::L3ResidentScratch)
        };
        let spec = parts.ws_flags.map_or_else(
            || compiled_ws_spec_full(cfg, pad_k, chunk_m, parts.qkv_rows, is_ar),
            |fl| compiled_ws_spec_with_flags(cfg, pad_k, chunk_m, parts.qkv_rows, fl),
        );
        let (mut ws_arena, ws) = CompiledWsSlices::allocate(&ctx, ws_init, spec)?;
        let mut h_embed_stage = PinnedHostBuffer::alloc_aligned(
            &ctx,
            if is_ar {
                (COMPILED_PREFILL_CHUNK_M + 2) * 4
            } else {
                (chunk_m * h * 2).max(pad_k * 2)
            },
        )?;
        if pad_k > 0 {
            h_embed_stage.as_bytes_mut()[..pad_k * 2].fill(0);
            let list = runtime.compute()?;
            ws.d_norm_pad_m1.copy_h2d(
                &mut ws_arena,
                list,
                &h_embed_stage,
                0,
                pad_k * 2,
                None,
                &[],
            )?;
            list.synchronize()?;
        }
        let (nvme_cache, h_nvme_stage) = NvmeStateCache::open_staged(
            (
                opts.kv_cache_dir.as_deref(),
                opts.kv_cache_disk_gb,
                opts.kv_cache_ttl_hours,
            ),
            parts.nvme_fp,
            &ctx,
            parts.nvme_stage_bytes,
        )?;
        let dc_box = dc_cfg
            .filter(|_| !is_ar)
            .map(|c| {
                let gqa = (!is_mla).then_some((
                    &ctx,
                    opts.kv_quant,
                    n_kv,
                    if is_paged {
                        hd
                    } else {
                        COMPILED_HEAD_DIM_GQA64
                    },
                ));
                let nv = paged_meta.map_or(program.num_visits(), |m| m.num_kv_layers.max(1));
                CompiledDcBoxState::new(
                    gqa,
                    c,
                    (nv, max_ctx.div_ceil(KV_PAGE_TOKENS).max(1), max_slots),
                    opts.kv_cache_dir.as_deref(),
                    opts.zero_host_kv,
                )
            })
            .transpose()?;
        let static_b: usize = parts.static_bufs.iter().map(DeviceBuffer::len).sum();
        let vram_used_bytes = (parts.weight_arena.total_allocated_bytes()
            + state_arena.total_allocated_bytes()
            + ws_arena.total_allocated_bytes()
            + static_b) as u64
            + parts
                .nvfp4_seq
                .as_ref()
                .map_or(0, DenseNvfp4SeqBuf::vram_bytes)
            + match &parts.kv_store {
                CompiledKvStore::Paged(kv) => kv.vram_bytes(),
                CompiledKvStore::Arena { .. } => 0,
            }
            + parts.lm_head.as_ref().map_or(0, LmHeadDevice::vram_bytes);
        let moe_layer_indices = parts
            .layers
            .iter()
            .enumerate()
            .filter_map(|(i, l)| {
                matches!(l.channel_mixer, ChannelMixerWeights::Moe(_)).then_some(i)
            })
            .collect();
        let mut engine = args!(Self; model_name: model_name, weight_label: parts.weight_label, hf_fingerprint: parts.hf_fingerprint,
            cfg: *cfg, runtime: runtime, catalog: catalog, program: program, embed_tokens_f16: parts.embed_tokens_f16,
            max_ctx: max_ctx, vram_kv_tokens: vram_kv_tokens, zero_host_kv: opts.zero_host_kv, prefill_chunk_m: chunk_m,
            max_slots: max_slots, pad_k: pad_k, num_gdn_layers: num_gdn, weight_arena: parts.weight_arena, state_arena: state_arena,
            ws_arena: ws_arena, norm_weights: parts.norm_weights, lm_head: parts.lm_head, layers: parts.layers, kv_store: parts.kv_store,
            gdn_planes: sb.gdn_planes, ws: ws, nvfp4_seq: parts.nvfp4_seq, static_bufs: parts.static_bufs, h_embed_stage: h_embed_stage,
            moe_exec: parts.moe_exec, moe_layer_indices: moe_layer_indices, moe_top_p: moe_top_p, moe_min_k: moe_min_k as i32,
            total_layer_tokens: 0, hot_order_path: parts.hot_order_path, nvme_cache: nvme_cache, eagle3_nvme: None, eagle3: None,
            h_nvme_stage: h_nvme_stage, dc_box: dc_box, aux: AuxCaptureBuf::new(), spec_rollback: None,
            slot_multimodal: (0..max_slots).map(|_| None).collect(), last_slot_argmax: vec![None; max_slots],
            last_verify_pos_start: 0, last_verify_m: 0, graph_replay: CompiledGraphReplay::with_policy(opts.graph_replay_policy),
            rewind_keep: opts.rewind_keep, slots: vec![CompiledSlotState::default(); max_slots], attn_res: parts.attn_res,
            vram_used_bytes: vram_used_bytes, vram_cap_bytes: parts.vram_cap_bytes, load_ms: 0.0);
        if engine.attn_res.is_some() {
            engine.reset_state()?;
        }
        engine.load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(engine)
    }
}

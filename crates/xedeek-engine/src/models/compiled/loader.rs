//! 2-pass [`ModelPlan`]-driven loader for [`CompiledEngine`] (`CheckpointSource`, `StateArena`, `MoeExecutor`, `CompiledProgram`).

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use bytemuck::cast_slice;
use xedeek_core::arch::{
    ChannelMixerSpec, EngineRoute, LayerPlan, ModelPlan, ResidualSpec, TokenMixerSpec,
};
use xedeek_core::rope::build_rope_cos_sin_f16_with_freqs;
use xedeek_core::{ModelConfig, TensorDType};
use xedeek_hf::{f32_slice_to_f16_bits, CheckpointSource, HfDirManifest};
use xedeek_l0::{
    DeviceArena, DeviceBuffer, HotKernel, ImmediateList, KernelCatalog, KernelUnit, L0Context,
    L0Runtime, PinnedHostBuffer, DEFAULT_ARENA_ALIGNMENT, INKLING_SCONV_RING_SLOTS,
};

use crate::arena_upload::{probe_pass, run_two_pass, ArenaLayout, ArenaPlanner, WeightPass};
use crate::causal_target::{
    upload_buf, CausalTarget, DevSlice, ExpertByteLens, ExpertQuant, MAX_VERIFY_M,
};
use crate::kv::nvme_cache::{NvmeStateCache, NVME_STAGE_CAP_BYTES};
use crate::kv::KV_PAGE_TOKENS;
use crate::linear_dispatch::{upload_packed_linear_arena, LinearWeight, WeightQuant};
use crate::lm_head::LmHeadDevice;
use crate::model_loader::{load_embed_and_lm_head, open_routed_checkpoint, plan_moe_vram_budget};
use crate::moe::{
    alloc_hot_experts, init_default_residency, load_routed_experts_pass, upload_expert_planes,
    ExpertSeedPolicy, LayerColdBank, MoeActivation, MoeExecConfig, MoeExecutor,
    RoutedExpertPassSpec, SIZEOF_PREFILL_MOE_META,
};
use crate::policy::hot_order::{hot_order_cache_path, try_load_persisted_hot_order};
use crate::prefix_cache::inkling_l1::{LoopedAttnResFingerprint, LoopedL1PrefixIndex};
use crate::state::{RingGeom, RollbackKind, StateKind, StateLayout};
use crate::EngineError;

use super::attnres::{load_attnres_embed_host, load_attnres_weights, ATTNRES_KERNEL_UNITS};
use super::{
    args, compiled_layer_window, compiled_ws_spec_full, expand_plan_visits,
    plan_zero_host_kv_window, AttnResRuntime, ChannelMixerWeights, CompiledAttnWindow,
    CompiledDcBoxState, CompiledEngine, CompiledGraphReplay, CompiledLayerWeights,
    CompiledLoadOptions, CompiledProgram, CompiledQuadIds, CompiledSlotState, CompiledWsSlices,
    DenseMlpWeights, GqaLayerWeights, LowerConfig, MlaAttnWeights, MoeLayerWeights,
    SeparateMlpWeights, TokenMixerWeights, COMPILED_HEAD_DIM_GQA64, COMPILED_PREFILL_CHUNK_M,
    GPT_OSS_SWIGLU_ALPHA, MLA_KV_GROUPS, MLA_KV_LORA_RANK, MLA_ROPE_DIM,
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
    pub(crate) visit_kv_slots: Vec<usize>,
    pub(crate) windows: Vec<CompiledAttnWindow>,
    pub(crate) swa_ring_cap: i32,
}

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
        let p = (cfg.mixer.swa_window_size as usize + prefill_chunk_m.max(512))
            .div_ceil(KV_PAGE_TOKENS)
            .max(1);
        (p * KV_PAGE_TOKENS) as i32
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
            let c0 = push_kv(1, None, None, "c_i8", MLA_KV_LORA_RANK);
            let c1 = push_kv(1, None, None, "c_sc", MLA_KV_GROUPS * 2);
            let c2 = push_kv(1, None, None, "k_pe", MLA_ROPE_DIM * 2);
            kv_planes.push(CompiledQuadIds([c0, c1, c2, usize::MAX]));
            continue;
        }
        let (rc, win) = match windows[pl] {
            CompiledAttnWindow::Full => (None, None),
            CompiledAttnWindow::Sliding { window, ring_cap } => {
                (Some(ring_cap as usize), Some(window as usize))
            }
        };
        visit_kv_slots.push(rc.unwrap_or(max_ctx));
        let qk = [
            ("kp", n_kv * hd),
            ("ks", sc_bpt),
            ("vp", n_kv * hd),
            ("vs", sc_bpt),
        ]
        .map(|(s, b)| push_kv(pt, rc, win, s, b));
        kv_planes.push(CompiledQuadIds(qk));
        if is_ar {
            let (rb, kb) = (
                INKLING_SCONV_RING_SLOTS * h * 2,
                INKLING_SCONV_RING_SLOTS * n_kv * hd * 2,
            );
            let mr = |b| args!(StateKind::RecurrentFixed; byte_len: b, ring: Some(rg), rollback: RollbackKind::RingCursor);
            let qr = [("a", rb), ("m", rb), ("k", kb), ("v", kb)]
                .map(|(s, b)| layout.push(format!("ring.v{vi}.{s}"), mr(b), true, Some(vi)));
            ring_planes.push(CompiledQuadIds(qr));
        }
    }
    Ok(
        args!(CompiledStateBuild; layout: layout, kv_planes: kv_planes, ring_planes: ring_planes, visit_kv_slots: visit_kv_slots, windows: windows, swa_ring_cap: swa_ring_cap),
    )
}

struct LoadCtx<'a> {
    ctx: &'a L0Context,
    src: &'a CheckpointSource,
    man: &'a HfDirManifest,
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
    let (src, cfg, lpfx) = (lc.src, lc.cfg, lc.man.layer_prefix.as_str());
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
            token_mixer: TokenMixerWeights::Gqa(args!(GqaLayerWeights; qkv: qkv, qkv_bias: qkv_bias, o_proj: o_proj, o_bias: o_bias, sinks: sinks, window: win)),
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
    let q8 = TensorDType::Q8_0;
    let k = |r| format!("{pfx}.{r}");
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
        let (dw, ds) = (
            DevSlice::from_alloc(ar, aw)?,
            DevSlice::from_alloc(ar, as_)?,
        );
        upload_packed_linear_arena(ar, l, r, pk, dw, ds)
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
    man: &HfDirManifest,
    layer: &LayerPlan,
    (quants, lens, hot_cap): ((ExpertQuant, ExpertQuant), ExpertByteLens, usize),
    host_layers: &mut Vec<LayerColdBank>,
) -> Result<(DevSlice, DevSlice, CompiledLayerWeights), EngineError> {
    let (cfg, l) = (&man.config, layer.layer_idx as usize);
    let (h, lp) = (cfg.hidden_size as usize, format!("{}{l}", man.layer_prefix));
    let (in_ln, post_ln, mla_w) = load_mla_attn_pass(p, src, cfg, man.fp8_block_size, &lp)?;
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
                    Ok(src.load_moe_experts_layer(
                        &man.layer_prefix,
                        l,
                        ne,
                        moe_i,
                        h,
                        man.moe_quant,
                        man.fp8_block_size,
                    )?)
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
    static_bufs: Vec<DeviceBuffer>,
    full_page_table_host: Vec<i32>,
    qkv_rows: usize,
    attn_res: Option<AttnResRuntime>,
    moe_exec: MoeExecutor,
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
    let mpfx = lc
        .man
        .layer_prefix
        .strip_suffix("layers.")
        .unwrap_or("model.");
    let tp = run_two_pass(lc.ctx, list, DeviceArena::new(), Some(lc.src), fp8, |p| {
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

fn load_std_parts(
    lc: &LoadCtx<'_>,
    list: &mut ImmediateList,
    pad_k: usize,
    full_pages: usize,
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
    let moe_exec = init_moe_exec(lc, list, (nl, ne, eq, act, 0, false), Vec::new())?;
    Ok(
        args!(BackendParts; weight_arena: arena, norm_weights: nw, layers: ls, lm_head: Some(lm_head),
        embed_tokens_f16: embed, static_bufs: sbufs, full_page_table_host: full_pt,
        qkv_rows: cfg.qkv_dim() as usize, attn_res: None, moe_exec: moe_exec, vram_cap_bytes: 0),
    )
}

fn load_mla_parts(
    lc: &LoadCtx<'_>,
    list: &mut ImmediateList,
    catalog: &KernelCatalog,
    (quants, bb, kv_bytes): ((ExpertQuant, ExpertQuant), usize, usize),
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
        0,
    );
    let (embed, lm_head) = load_embed_and_lm_head(
        lc.src,
        lc.ctx,
        list,
        None,
        lc.man.lm_head_dtype,
        lc.man.fp8_block_size,
        cfg,
        lc.max_slots,
    )?;
    let mut hl = Vec::with_capacity(usize::from(hot_cap < ne) * moe_ls);
    let (arena, nw, ls, need_f16) =
        load_layers_two_pass(lc, list, lc.man.fp8_block_size, |p, l| {
            load_mla_layer_pass(
                p,
                lc.src,
                lc.man,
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
    let moe_exec = init_moe_exec(
        lc,
        list,
        (moe_ls, hot_cap, quants, act, dn_sk, opts.enable_eplb),
        hl,
    )?;
    Ok(
        args!(BackendParts; weight_arena: arena, norm_weights: nw, layers: ls, lm_head: Some(lm_head),
        embed_tokens_f16: embed, static_bufs: sbufs, full_page_table_host: Vec::new(),
        qkv_rows: 0, attn_res: None, moe_exec: moe_exec, vram_cap_bytes: vram_cap),
    )
}

fn load_attnres_parts(
    lc: &LoadCtx<'_>,
    list: &mut ImmediateList,
    (block_size, moe_top_p, moe_min_k): (usize, f32, usize),
) -> Result<BackendParts, EngineError> {
    let ld = lc
        .src
        .as_safetensors()
        .ok_or_else(|| EngineError::Runtime("AttnRes requires Safetensors".into()))?;
    let llm = lc
        .man
        .layer_prefix
        .strip_suffix(".layers.")
        .unwrap_or("model");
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
        (llm, &lc.man.layer_prefix, ek),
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
    let nv = loaded.layers.iter().any(|l| matches!(l.channel_mixer, ChannelMixerWeights::Moe(ref m) if m.quants.0 == ExpertQuant::Nvfp4G16));
    let mq = if nv {
        ExpertQuant::Nvfp4G16
    } else {
        ExpertQuant::W4A16G128
    };
    let act = MoeActivation::SwiGlu {
        gate_cap: lc.cfg.moe.swiglu_gate_cap,
        up_cap: lc.cfg.moe.swiglu_up_cap,
    };
    let moe_exec = init_moe_exec(lc, list, (nl, ne, (mq, mq), act, 0, false), Vec::new())?;
    Ok(
        args!(BackendParts; weight_arena: loaded.arena, norm_weights: Vec::new(), layers: loaded.layers, lm_head: None,
        embed_tokens_f16: Vec::new(), static_bufs: Vec::new(), full_page_table_host: Vec::new(), qkv_rows: loaded.max_qrgs.max(6560),
        attn_res: Some(ar), moe_exec: moe_exec, vram_cap_bytes: 0),
    )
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
    let h = cfg.hidden_size as usize;
    let mpfx = man.layer_prefix.strip_suffix("layers.").unwrap_or("model.");
    let lens = ExpertByteLens::compute(q.0, q.1, h, cfg.moe.moe_intermediate_size as usize);
    let (mut dummy, mut w4) = (Vec::new(), man.lm_head_dtype == TensorDType::W4A16G32Asym);
    let layer_b = probe_pass(Some(src), man.fp8_block_size, |p| {
        for layer in &plan.layers {
            w4 |= load_mla_layer_pass(p, src, man, layer, (q, lens, 0), &mut dummy)?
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
    let dflash = matches!(man.lm_head_dtype, TensorDType::F16 | TensorDType::Q8_0);
    for (on, ku) in [
        (w4, KernelUnit::W4a16G32Asym),
        (g32_e, KernelUnit::MoeW4a16G32Asym),
        (dflash, KernelUnit::Dflash2),
    ] {
        if on {
            u.push(ku);
        }
    }
    Ok((q, bb, u))
}

impl CompiledEngine {
    /// Loads a [`EngineRoute::Compiled`] checkpoint (Safetensors or GGUF) via
    /// [`CheckpointSource`], compiles its static [`CompiledProgram`], materializes its
    /// [`crate::state::StateArena`], and wires `MoeExecutor`, `NvmeStateCache`, and `DC-Box`.
    #[expect(
        clippy::too_many_lines,
        reason = "unified Standard + AttnRes + MLA loader"
    )]
    pub fn load(model_path: &Path, opts: &CompiledLoadOptions) -> Result<Self, EngineError> {
        let t0 = Instant::now();
        let (man, src, plan, model_name) =
            open_routed_checkpoint(model_path, EngineRoute::Compiled, "compiled-model")?;
        let cfg = man.config;
        let ar_block = match plan.residual {
            ResidualSpec::AttnRes { block_size } => Some((block_size as usize).max(1)),
            _ => None,
        };
        let (is_ar, is_mla) = (
            ar_block.is_some(),
            plan.layers
                .iter()
                .any(|l| matches!(l.token_mixer, TokenMixerSpec::Mla { .. })),
        );
        if !is_ar && !is_mla && cfg.head_dim as usize != COMPILED_HEAD_DIM_GQA64 {
            return Err(EngineError::Runtime(
                "CompiledEngine requires head_dim=64".into(),
            ));
        }
        let (h, n_kv) = (cfg.hidden_size as usize, cfg.num_key_value_heads as usize);
        let pad_k = if is_ar || is_mla {
            0
        } else {
            h.next_multiple_of(128)
        };
        let max_ctx = opts.max_ctx.clamp(1, cfg.max_position_embeddings as usize);
        let (dc_cfg, z_toks) = plan_zero_host_kv_window(opts, max_ctx)?;
        let vram_kv_tokens = if is_mla { z_toks } else { max_ctx };
        let chunk_m = opts.prefill_chunk_m.clamp(1, COMPILED_PREFILL_CHUNK_M);
        let max_slots = opts.max_batch_size.clamp(1, MAX_VERIFY_M);
        let full_pages = max_ctx.div_ceil(KV_PAGE_TOKENS).max(1);
        let sb = build_compiled_state_layout(&plan, &cfg, vram_kv_tokens, chunk_m, max_slots)?;
        let lcfg = args!(LowerConfig; pad_k: pad_k.max(h), swa_ring_cap: sb.swa_ring_cap, kv_quant: opts.kv_quant, use_gpt_oss_swiglu: !is_ar && !is_mla && cfg.moe.swiglu_limit > 0.0);
        let program = CompiledProgram::compile(&plan, &lcfg)?;
        let mla_probe = is_mla
            .then(|| probe_mla_units(&src, &plan, &man))
            .transpose()?;
        let fallback_u = if is_ar {
            ATTNRES_KERNEL_UNITS
        } else {
            STD_KERNEL_UNITS
        };
        let units = mla_probe.as_ref().map_or(fallback_u, |x| x.2.as_slice());
        let ctx = L0Context::new()?;
        let mut runtime = L0Runtime::new(ctx.clone());
        let catalog = KernelCatalog::load_units_from_dir(&ctx, &opts.kernels_dir, units)?;
        let state_arena = sb.layout.materialize(&ctx)?;
        let moe_top_p = opts.moe_top_p.clamp(0.01, 1.0);
        let moe_min_k = opts
            .moe_min_k
            .clamp(1, cfg.moe.num_experts_per_tok.max(1) as usize);
        let hot_order_path = opts
            .hot_order_cache_dir
            .as_deref()
            .map(|d| hot_order_cache_path(d, &man.fingerprint));
        let lc = args!(LoadCtx; ctx: &ctx, src: &src, man: &man, plan: &plan, cfg: &cfg, opts: opts, sb: &sb,
            model_name: &model_name, hot_path: hot_order_path.as_deref(), max_ctx: max_ctx, chunk_m: chunk_m, max_slots: max_slots);
        let parts = if let Some((q, bb, _)) = mla_probe {
            load_mla_parts(
                &lc,
                runtime.compute()?,
                &catalog,
                (q, bb, state_arena.total_allocated_bytes()),
            )?
        } else if let Some(bs) = ar_block {
            load_attnres_parts(&lc, runtime.compute()?, (bs, moe_top_p, moe_min_k))?
        } else {
            load_std_parts(&lc, runtime.compute()?, pad_k, full_pages)?
        };
        let ws_init = if is_ar {
            DeviceArena::for_device(&ctx)
        } else {
            DeviceArena::new()
        };
        let spec = compiled_ws_spec_full(&cfg, pad_k, chunk_m, parts.qkv_rows, is_ar);
        let (mut ws_arena, ws) = CompiledWsSlices::allocate(&ctx, ws_init, spec)?;
        let sb_b = if is_ar {
            (COMPILED_PREFILL_CHUNK_M + 2) * 4
        } else {
            (chunk_m * h * 2).max(pad_k * 2)
        };
        let mut h_embed_stage = PinnedHostBuffer::alloc_aligned(&ctx, sb_b)?;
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
        let fp = format!(
            "compiled:{}:ctx={max_ctx}:swa={}:q={:?}:tp={}:mk={moe_min_k}",
            man.fingerprint,
            sb.swa_ring_cap,
            opts.kv_quant,
            moe_top_p.to_bits()
        );
        let nv_c = (
            opts.kv_cache_dir.as_deref(),
            opts.kv_cache_disk_gb,
            opts.kv_cache_ttl_hours,
        );
        let (nvme_cache, h_nvme_stage) =
            NvmeStateCache::open_staged(nv_c, fp, &ctx, NVME_STAGE_CAP_BYTES)?;
        let dc_box = dc_cfg
            .filter(|_| !is_ar)
            .map(|c| {
                let gqa = (!is_mla).then_some((&ctx, opts.kv_quant, n_kv, COMPILED_HEAD_DIM_GQA64));
                let mp = if is_mla {
                    max_ctx.div_ceil(KV_PAGE_TOKENS)
                } else {
                    full_pages
                };
                CompiledDcBoxState::new(
                    gqa,
                    c,
                    (program.num_visits(), mp, max_slots),
                    opts.kv_cache_dir.as_deref(),
                    opts.zero_host_kv,
                )
            })
            .transpose()?;
        let static_b: usize = parts.static_bufs.iter().map(DeviceBuffer::len).sum();
        let arena_b = parts.weight_arena.total_allocated_bytes()
            + state_arena.total_allocated_bytes()
            + ws_arena.total_allocated_bytes()
            + static_b;
        let vram_used_bytes =
            arena_b as u64 + parts.lm_head.as_ref().map_or(0, LmHeadDevice::vram_bytes);
        let mut engine = args!(Self; model_name: model_name, cfg: cfg, runtime: runtime, catalog: catalog, program: program,
            embed_tokens_f16: parts.embed_tokens_f16, max_ctx: max_ctx, vram_kv_tokens: vram_kv_tokens,
            zero_host_kv: opts.zero_host_kv, prefill_chunk_m: chunk_m, max_slots: max_slots, pad_k: pad_k,
            weight_arena: parts.weight_arena, state_arena: state_arena, ws_arena: ws_arena, norm_weights: parts.norm_weights,
            lm_head: parts.lm_head, layers: parts.layers, kv_planes: sb.kv_planes, ws: ws, static_bufs: parts.static_bufs,
            full_page_table_host: parts.full_page_table_host, h_embed_stage: h_embed_stage, moe_exec: parts.moe_exec, hot_order_path: hot_order_path,
            nvme_cache: nvme_cache, h_nvme_stage: h_nvme_stage, dc_box: dc_box,
            graph_replay: CompiledGraphReplay::with_policy(opts.graph_replay_policy),
            rewind_keep: opts.rewind_keep, slots: vec![CompiledSlotState::default(); max_slots], attn_res: parts.attn_res,
            vram_used_bytes: vram_used_bytes, vram_cap_bytes: parts.vram_cap_bytes, load_ms: 0.0);
        if engine.attn_res.is_some() {
            engine.reset_state()?;
        }
        engine.load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(engine)
    }
}

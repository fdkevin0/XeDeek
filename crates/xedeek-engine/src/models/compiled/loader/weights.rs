//! Arena weight loaders for `GQA-64` (`gpt-oss`), `MLA` (`GLM-4.7-Flash`/`DeepSeek-V3`),
//! and looped `AttnRes` (`Inkling`) inside [`super::super::CompiledEngine`].

use std::collections::HashMap;

use bytemuck::cast_slice;
use xedeek_core::arch::{ChannelMixerSpec, LayerPlan, ModelPlan};
use xedeek_core::{MemoryClass, ModelConfig, TensorDType};
use xedeek_gpu::{
    DeviceArena, HotKernel, ImmediateList, KernelCatalog, KernelUnit, PinnedHostBuffer,
    DEFAULT_ARENA_ALIGNMENT, INKLING_SCONV_RING_SLOTS,
};
use xedeek_model_io::mone::{MoneLayerMap, MoneRetainedMap};
use xedeek_model_io::{f32_slice_to_f16_bits, CheckpointSource, HfDirManifest, MoeQuantMode};

use crate::arena_upload::{probe_pass, run_two_pass, ArenaPlanner, WeightPass};
use crate::causal_target::{upload_buf, DevSlice, ExpertByteLens, ExpertQuant};
use crate::linear_dispatch::{upload_packed_linear_arena, LinearWeight, WeightQuant};
use crate::lm_head::LmHeadDevice;
use crate::model_loader::{load_embed_and_lm_head, plan_moe_vram_budget};
use crate::moe::{
    alloc_hot_experts, load_routed_experts_pass, upload_expert_planes, ExpertSeedPolicy,
    LayerColdBank, MoeActivation, RoutedExpertPassSpec, SIZEOF_PREFILL_MOE_META,
};
use crate::prefix_cache::state_l1::{StateArenaFingerprint, StateArenaL1Cache};
use crate::EngineError;

use super::super::attnres::{load_attnres_embed_host, load_attnres_weights};
use super::super::attnres_mxfp8::AttnResMxfp8State;
use super::super::{
    args, compiled_ws_spec_full, AttnResRuntime, ChannelMixerWeights, CompiledAttnWindow,
    CompiledLayerWeights, CompiledWsSlices, DenseMlpWeights, GqaLayerWeights, MlaAttnWeights,
    MoeLayerWeights, SeparateMlpWeights, TokenMixerWeights, COMPILED_HEAD_DIM_GQA64,
    GPT_OSS_SWIGLU_ALPHA, MLA_ROPE_DIM,
};
use super::{
    arena_parts, init_moe_exec, is_lowbit_expert_quant, lin_bytes, upload_rope_bufs, BackendParts,
    LoadCtx, RopeTablePrecision,
};

pub(super) struct MlaProbe {
    pub(super) quants: (ExpertQuant, ExpertQuant),
    pub(super) layer_quants: Vec<(ExpertQuant, ExpertQuant)>,
    pub(super) base_bytes: usize,
    pub(super) units: Vec<KernelUnit>,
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
    // Keep dual-phase prefill+decode weights L3-cacheable (`PAT=0 WB + 2 MiB`) for prefill broadcast.
    let weights = DeviceArena::new_with_class(MemoryClass::L3ResidentState);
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
        let (in_ln, post_ln) = (
            p.norm("input_layernorm.weight", false, h)?,
            p.norm("post_attention_layernorm.weight", false, h)?,
        );
        let qkv = if pad_k == 0 {
            p.custom_packed(WeightQuant::F16, qkvd, h, || {
                Ok(src.load_fused_qkv(&qp, &kp, &vp, TensorDType::F16, (1, 1))?)
            })?
        } else {
            p.custom_packed(WeightQuant::Q8G128, qkvd, pad_k, || {
                Ok(src.load_fused_qkv_q8_padded_k(&qp, &kp, &vp, pad_k)?)
            })?
        };
        let qkv_bias = p.custom_bytes(usize::from(has_qkv_b) * qkvd * 2, || {
            Ok(src
                .load_fused_qkv_bias_f16(&qp, &kp, &vp)?
                .unwrap_or_default())
        })?;
        let o_proj = if pad_k == 0 {
            p.linear_fixed("self_attn.o_proj", WeightQuant::F16, TensorDType::F16, h, qd)?
        } else {
            p.custom_packed(WeightQuant::Q8G128, h, qd, || {
                Ok(src.load_linear_q8_padded_k(&format!("{lp}.self_attn.o_proj"), qd)?)
            })?
        };
        let (o_bias, sinks) = (
            p.f16_if(has("self_attn.o_proj.bias"), "self_attn.o_proj.bias", h)?,
            p.f32_if(has("self_attn.sinks"), "self_attn.sinks", nh)?,
        );
        let (rw, rb) = (
            p.f16("mlp.router.weight", ne * h)?,
            p.f16_if(has("mlp.router.bias"), "mlp.router.bias", ne)?,
        );
        let ep = format!("{lp}.mlp.experts");
        let hot = alloc_hot_experts(p, ne, lens, (ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32))?;
        let (a_gu, a_dn) = (
            p.step_alloc(
                usize::from(src.has(&format!("{ep}.gate_up_proj_bias"))) * ne * inter * 4,
            )?,
            p.step_alloc(usize::from(src.has(&format!("{ep}.down_proj_bias"))) * ne * h * 2)?,
        );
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
            channel_mixer: ChannelMixerWeights::Moe(args!(MoeLayerWeights;
                router_w: rw, router_bias: rb, quants: (ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32),
                experts: hot, experts_gu_bias: gu_b, experts_dn_bias: dn_b, shared_mlp: None)),
        }))
    })
}

#[inline]
const fn mla_dense_fallback(is_gguf: bool, rows: usize, cols: usize) -> TensorDType {
    if !is_gguf && rows.is_multiple_of(16) && cols.is_multiple_of(64) {
        TensorDType::F16
    } else {
        TensorDType::Q8_0
    }
}

fn load_sep_mlp(
    p: &mut WeightPass<'_>,
    is_gguf: bool,
    pfx: &str,
    inter: usize,
    h: usize,
) -> Result<SeparateMlpWeights, EngineError> {
    let k = |r| format!("{pfx}.{r}");
    let (fb_gu, fb_dn) = (
        mla_dense_fallback(is_gguf, inter, h),
        mla_dense_fallback(is_gguf, h, inter),
    );
    Ok(args!(SeparateMlpWeights;
        gate: p.linear_probed(&k("gate_proj"), fb_gu, inter, h)?,
        up: p.linear_probed(&k("up_proj"), fb_gu, inter, h)?,
        down: p.linear_probed(&k("down_proj"), fb_dn, h, inter)?))
}

fn upload_packed_at(
    p: &mut WeightPass<'_>,
    a: [xedeek_gpu::ArenaAlloc; 2],
    pk: &xedeek_model_io::PackedLinear,
) -> Result<LinearWeight, EngineError> {
    Ok(p.upload_with(|ar, l, r| {
        upload_packed_linear_arena(
            ar,
            l,
            r,
            pk,
            DevSlice::from_alloc(ar, a[0])?,
            DevSlice::from_alloc(ar, a[1])?,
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
    let (q8, k, m, fb) = (
        TensorDType::Q8_0,
        |r| format!("{lp}.{r}"),
        &cfg.mixer,
        |r, c| mla_dense_fallback(src.is_gguf(), r, c),
    );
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
    let (fb_qa, fb_kva) = (fb(q_l, h), fb(kv_l + MLA_ROPE_DIM, h));
    let in_ln = p.norm(&k("input_layernorm.weight"), false, h)?;
    let (qa_k, kva_k) = (k("self_attn.q_a_proj"), k("self_attn.kv_a_proj_with_mqa"));
    let (qa_dt, kva_dt) = (
        src.probe_linear_dtype(&qa_k, fb_qa)?,
        src.probe_linear_dtype(&kva_k, fb_kva)?,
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
            (
                upload_packed_at(p, [a[0], a[2]], &src.load_linear(&qa_k, qa_dt, fp8)?)?,
                upload_packed_at(p, [a[1], a[3]], &src.load_linear(&kva_k, kva_dt, fp8)?)?,
            )
        } else {
            Default::default()
        }
    } else {
        (
            p.linear_probed(&qa_k, fb_qa, q_l, h)?,
            p.linear_probed(&kva_k, fb_kva, kv_l + MLA_ROPE_DIM, h)?,
        )
    };
    let qkv_a_fused = q_a_proj.quant == WeightQuant::W4A16G128
        && kv_a_proj.quant == WeightQuant::W4A16G128
        && q_a_proj.w.addr() + qa_wb as u64 == kv_a_proj.w.addr()
        && q_a_proj.s.addr() + qa_sb as u64 == kv_a_proj.s.addr();
    let q_a_norm = p.norm(&k("self_attn.q_a_layernorm.weight"), false, q_l)?;
    let qb_n = nh * (dn + MLA_ROPE_DIM);
    let q_b_proj = p.linear_probed(&k("self_attn.q_b_proj"), fb(qb_n, q_l), qb_n, q_l)?;
    let kv_a_norm = p.custom_bytes(kv_l * 2, || {
        let norm = src.load_norm_f32(&k("self_attn.kv_a_layernorm.weight"), false)?;
        Ok(cast_slice::<u16, u8>(&f32_slice_to_f16_bits(&norm)).to_vec())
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
            upload_packed_at(p, [a[0], a[1]], &pk.kv_b)?,
            p.upload_alloc(a[2], cast_slice(&pk.w_uk_t_q8))?,
            p.upload_alloc(a[3], cast_slice(&pk.w_uk_t_sc))?,
        )
    } else {
        (
            super::super::pod!(LinearWeight; quant = WeightQuant::from_tensor_dtype(kvb_dt)?),
            DevSlice::null(),
            DevSlice::null(),
        )
    };
    let o_proj = p.linear_probed(&k("self_attn.o_proj"), fb(h, nh * dv), h, nh * dv)?;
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
    (quants, lens, hot_cap, mone_layer): (
        (ExpertQuant, ExpertQuant),
        ExpertByteLens,
        usize,
        Option<&MoneLayerMap>,
    ),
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
            src.is_gguf(),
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
                        src.is_gguf(),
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
            let novices = if p.is_upload() {
                mone_layer
                    .map(|ml| src.load_mone_novices_f32(lpfx, l, ml.pruned_count(), h))
                    .transpose()?
                    .flatten()
            } else {
                None
            };
            let layer_cap = mone_layer.map_or(hot_cap, |ml| hot_cap.min(ml.retained_count()));
            let spec = RoutedExpertPassSpec {
                mone: mone_layer.map(|ml| (ml, novices.as_deref())),
                ..RoutedExpertPassSpec::new(ne, h, layer_cap, quants, lens)
            };
            let (experts, bank) =
                load_routed_experts_pass(p, &spec, ExpertSeedPolicy::Identity, None, || {
                    Ok(src.load_moe_experts_layer_with_mone(
                        lpfx, l, ne, moe_i, h, mq, fp8, mone_layer,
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

pub(super) fn load_std_parts(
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
    let lm_p = if pad_k == 0 {
        lc.src
            .load_lm_head(cfg.tie_word_embeddings, TensorDType::F16, (1, 1), None)?
    } else {
        lc.src.load_lm_head(
            cfg.tie_word_embeddings,
            TensorDType::Q8_0,
            (1, 1),
            Some(pad_k),
        )?
    };
    let av = (cfg.active_lm_head_vocab as usize).min(lm_p.rows());
    let lm_head =
        LmHeadDevice::load_from_packed_with_active_vocab(lc.ctx, list, &lm_p, av, lc.max_slots)?;
    let eq = (ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32);
    let lens = ExpertByteLens::compute(eq.0, eq.1, h, inter);
    let (arena, nw, ls, _) = load_layers_two_pass(lc, list, (1, 1), |p, l| {
        load_std_layer(p, lc, (l, lc.sb.windows[l], pad_k, lens))
    })?;
    let mut sbufs = upload_rope_bufs(
        lc.ctx,
        list,
        cfg,
        lc.max_ctx,
        COMPILED_HEAD_DIM_GQA64,
        RopeTablePrecision::F16,
    )?;
    let full_pt: Vec<i32> = (0..full_pages as i32).collect();
    sbufs.push(upload_buf(lc.ctx, list, cast_slice(&full_pt))?);
    let (nl, ne) = (cfg.num_hidden_layers as usize, cfg.moe.num_experts as usize);
    let act = MoeActivation::GptOssSwiGlu {
        alpha: GPT_OSS_SWIGLU_ALPHA,
        limit: cfg.moe.swiglu_limit,
    };
    let mx = init_moe_exec(lc, list, (nl, ne, eq, act, 0, false), Vec::new())?;
    let effective_wp = if lc.src.is_gguf() {
        "native (GGUF MXFP4_G32+Q8_0)".into()
    } else if pad_k == 0 {
        "native (MXFP4_G32+F16)".into()
    } else {
        "native (MXFP4_G32+Q8_0)".into()
    };
    Ok(arena_parts(
        lc,
        (arena, nw, ls, Some(lm_head), embed),
        (sbufs, full_pt, cfg.qkv_dim() as usize, None, Some(mx), 0),
        (fps.0, fps.1, effective_wp),
    ))
}

#[expect(
    clippy::too_many_lines,
    reason = "two-pass per-layer MLA weight, KV, RoPE, and mixed-format MoE assembly"
)]
pub(super) fn load_mla_parts(
    lc: &LoadCtx<'_>,
    list: &mut ImmediateList,
    catalog: &KernelCatalog,
    (mp, kv_bytes): (MlaProbe, usize),
    fps: (String, String),
) -> Result<BackendParts, EngineError> {
    let (quants, layer_quants, bb) = (mp.quants, mp.layer_quants, mp.base_bytes);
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
    let layer_lens: Vec<ExpertByteLens> = layer_quants
        .iter()
        .map(|&(g, d)| ExpertByteLens::compute(g, d, h, inter))
        .collect();
    let mut ws_p = ArenaPlanner::default_arena();
    let _ = ws_p
        .reserve_layout::<CompiledWsSlices>(compiled_ws_spec_full(cfg, 0, lc.chunk_m, 0, false))?;
    let fixed =
        (bb + kv_bytes + ws_p.total_reserved_bytes() + SIZEOF_PREFILL_MOE_META + 64 * 1024 * 1024)
            as u64;
    let slot_b_all: usize = layer_lens
        .iter()
        .map(|lens| {
            [lens.gu_qw, lens.gu_sc, lens.dn_qw, lens.dn_sc]
                .iter()
                .map(|v| v.next_multiple_of(DEFAULT_ARENA_ALIGNMENT))
                .sum::<usize>()
        })
        .sum();
    let max_retained = lc.mone_retained.map_or(ne, |m: &MoneRetainedMap| {
        lc.plan
            .layers
            .iter()
            .filter(|l| matches!(l.channel_mixer, ChannelMixerSpec::SparseMoe { .. }))
            .map(|l| {
                m.layer(l.layer_idx as usize)
                    .map_or(ne, MoneLayerMap::retained_count)
            })
            .max()
            .unwrap_or(ne)
    });
    let (vram_cap, raw_hot_cap) = plan_moe_vram_budget(
        lc.ctx,
        fixed,
        slot_b_all as u64,
        max_retained,
        opts.hot_experts_per_layer,
        opts.vram_cap_bytes,
        opts.vram_headroom_bytes,
        opts.vram_extra_reserve_bytes,
    );
    let hot_cap = raw_hot_cap.min(max_retained);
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
    let mut moe_idx = 0usize;
    let (arena, nw, ls, need_f16) = load_layers_two_pass(lc, list, lc.fp8_block, |p, l| {
        if l == 0 {
            moe_idx = 0;
        }
        let is_moe = matches!(
            lc.plan.layers[l].channel_mixer,
            ChannelMixerSpec::SparseMoe { .. }
        );
        let (lq, ll) = if is_moe {
            let mi = moe_idx;
            moe_idx += 1;
            let q_i = layer_quants.get(mi).copied().unwrap_or(quants);
            let l_i = layer_lens
                .get(mi)
                .copied()
                .unwrap_or_else(|| ExpertByteLens::compute(q_i.0, q_i.1, h, inter));
            (q_i, l_i)
        } else {
            (
                quants,
                ExpertByteLens::compute(quants.0, quants.1, h, inter),
            )
        };
        let mone_layer = is_moe
            .then(|| lc.mone_retained.and_then(|m| m.layer(l)))
            .flatten();
        load_mla_layer_pass(
            p,
            lc.src,
            mla_ctx,
            &lc.plan.layers[l],
            (lq, ll, hot_cap, mone_layer),
            &mut hl,
        )
    })?;
    if need_f16 || lm_head.dtype() == TensorDType::F16 {
        catalog.hot_kernel(HotKernel::DenseF16)?;
    }
    let sbufs = upload_rope_bufs(
        lc.ctx,
        list,
        cfg,
        lc.max_ctx,
        MLA_ROPE_DIM,
        RopeTablePrecision::F16,
    )?;
    let dn_sk = i32::from((inter / 128).is_multiple_of(4)) * 4;
    let act = args!(MoeActivation::SwiGlu; gate_cap: 0.0, up_cap: 0.0);
    let mx = init_moe_exec(
        lc,
        list,
        (moe_ls, hot_cap, quants, act, dn_sk, opts.enable_eplb),
        hl,
    )?
    .with_layer_quants(layer_quants);
    let effective_wp = if lc.src.is_gguf() {
        "native (GGUF MLA)".into()
    } else {
        "native (MLA)".into()
    };
    Ok(arena_parts(
        lc,
        (arena, nw, ls, Some(lm_head), embed),
        (sbufs, Vec::new(), 0, None, Some(mx), vram_cap),
        (fps.0, fps.1, effective_wp),
    ))
}

fn init_attnres_mxfp8(
    lc: &LoadCtx<'_>,
    layers: Vec<Option<super::super::attnres_mxfp8::AttnResMxfp8Layer>>,
    weight_bytes: usize,
    state_arena_bytes: usize,
    max_qrgs: usize,
) -> Result<(Option<AttnResMxfp8State>, u64), EngineError> {
    if !layers.iter().any(Option::is_some) {
        return Ok((None, 0));
    }
    let mut ws_p = ArenaPlanner::default_arena();
    let _ = ws_p.reserve_layout::<CompiledWsSlices>(compiled_ws_spec_full(
        lc.cfg, 0, lc.chunk_m, max_qrgs, true,
    ))?;
    let fixed = (weight_bytes + state_arena_bytes + ws_p.total_reserved_bytes()) as u64;
    let vram_cap = crate::policy::device_vram_cap(
        lc.ctx.device_info().total_vram_bytes,
        lc.opts.vram_headroom_bytes,
        lc.opts.vram_cap_bytes,
        lc.opts.vram_extra_reserve_bytes,
    );
    let state = AttnResMxfp8State::new(
        lc.ctx,
        layers,
        lc.cfg.hidden_size as usize,
        lc.cfg.moe.moe_intermediate_size as usize,
        lc.cfg.moe.num_experts_per_tok as usize,
        lc.chunk_m,
        vram_cap,
        fixed,
    )?;
    tracing::info!(
        mxfp8_cache_slots = state.cache_slot_cap(),
        mxfp8_vram_mib = format_args!("{:.1}", state.vram_bytes() as f64 / 1_048_576.0),
        "AttnRes native MXFP8_G32 MoE staging initialized"
    );
    Ok((Some(state), vram_cap))
}

pub(super) fn load_attnres_parts(
    lc: &LoadCtx<'_>,
    list: &mut ImmediateList,
    state_arena_bytes: usize,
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
    let max_qrgs = loaded.max_qrgs.max(6560);
    let (mxfp8_moe, vram_cap) = init_attnres_mxfp8(
        lc,
        loaded.mxfp8_layers,
        loaded.arena.total_allocated_bytes(),
        state_arena_bytes,
        max_qrgs,
    )?;
    let has_mxfp8 = mxfp8_moe.is_some();
    let dims = (
        lc.max_ctx,
        lc.sb.ring_planes.len(),
        INKLING_SCONV_RING_SLOTS,
    );
    let l1_fp = StateArenaFingerprint::from_plan(
        lc.model_name,
        lc.plan,
        lc.cfg,
        dims,
        (moe_top_p, moe_min_k),
    );
    let l1_slots = (0..lc.max_slots)
        .map(|_| (StateArenaL1Cache::new(l1_fp), HashMap::new()))
        .collect();
    let h_logits_f32 =
        PinnedHostBuffer::alloc_aligned(lc.ctx, (lc.cfg.active_lm_head_vocab as usize) * 4)?;
    let ar = args!(AttnResRuntime; schedule: lc.plan.schedule, block_size: block_size, globals: loaded.globals, layers: loaded.ar_layers,
        ring_planes: lc.sb.ring_planes.clone(), visit_kv_slots: lc.sb.visit_kv_slots.clone(), h_embed_tokens: h_embed_tokens, h_logits_f32: h_logits_f32,
        h_l1_stage: None, moe_top_p: moe_top_p, moe_min_k: moe_min_k, moe_k_eff_calls: 0, l1_slots: l1_slots, mxfp8_moe: mxfp8_moe);
    let (nl, ne) = (
        lc.cfg.num_hidden_layers as usize,
        lc.cfg.moe.num_experts as usize,
    );
    let has_nvfp4 = loaded.layers.iter().any(|l| {
        matches!(l.channel_mixer, ChannelMixerWeights::Moe(ref m) if m.quants.0 == ExpertQuant::Nvfp4G16)
    });
    let mq = if has_nvfp4 {
        ExpertQuant::Nvfp4G16
    } else {
        ExpertQuant::W4A16G128
    };
    let act = args!(MoeActivation::SwiGlu; gate_cap: lc.cfg.moe.swiglu_gate_cap, up_cap: lc.cfg.moe.swiglu_up_cap);
    let mx = init_moe_exec(lc, list, (nl, ne, (mq, mq), act, 0, false), Vec::new())?;
    let effective_wp = match (has_nvfp4, has_mxfp8) {
        (true, true) => "native (NVFP4_G16+MXFP8)",
        (false, true) => "native (MXFP8_G32)",
        (true, false) => "native (NVFP4_G16)",
        (false, false) => "native (W4A16_G128)",
    }
    .into();
    Ok(arena_parts(
        lc,
        (loaded.arena, Vec::new(), loaded.layers, None, Vec::new()),
        (
            Vec::new(),
            Vec::new(),
            max_qrgs,
            Some(ar),
            Some(mx),
            vram_cap,
        ),
        (fps.0, fps.1, effective_wp),
    ))
}

#[expect(
    clippy::too_many_lines,
    reason = "probes all MLA layer/head weight precisions and selects required kernel units"
)]
pub(super) fn probe_mla_units(
    src: &CheckpointSource,
    plan: &ModelPlan,
    man: &HfDirManifest,
) -> Result<MlaProbe, EngineError> {
    let cfg = &man.config;
    let (h, moe_i, mpfx) = (
        cfg.hidden_size as usize,
        cfg.moe.moe_intermediate_size as usize,
        man.layer_prefix.strip_suffix("layers.").unwrap_or("model."),
    );
    let mut layer_quants = Vec::new();
    for layer in plan
        .layers
        .iter()
        .filter(|l| matches!(l.channel_mixer, ChannelMixerSpec::SparseMoe { .. }))
    {
        let (gdt, ddt) =
            src.probe_expert_dtypes(&man.layer_prefix, layer.layer_idx as usize, man.moe_quant)?;
        layer_quants.push((
            ExpertQuant::from_tensor_dtype(gdt)?,
            ExpertQuant::from_tensor_dtype(ddt)?,
        ));
    }
    let q = layer_quants.first().copied().unwrap_or((
        ExpertQuant::from_tensor_dtype(man.gu_dtype)?,
        ExpertQuant::from_tensor_dtype(man.dn_dtype)?,
    ));
    let lens = ExpertByteLens::compute(q.0, q.1, h, moe_i);
    let is_dq = |dt| {
        matches!(
            dt,
            TensorDType::Mxfp8G32 | TensorDType::Fp8E4M3 | TensorDType::Q6K | TensorDType::Q5K
        )
    };
    let is_lb = |dt| {
        matches!(
            dt,
            TensorDType::Iq4Xs | TensorDType::Q3K | TensorDType::Iq3Xxs | TensorDType::Iq3S
        )
    };
    let (mut dummy, mut w4, mut dq, mut lb) = (
        Vec::new(),
        man.lm_head_dtype == TensorDType::W4A16G32Asym,
        is_dq(man.lm_head_dtype),
        is_lb(man.lm_head_dtype),
    );
    let mla_ctx = (
        cfg,
        man.layer_prefix.as_str(),
        man.fp8_block_size,
        man.moe_quant,
    );
    let layer_b = probe_pass(Some(src), man.fp8_block_size, |p| {
        let mut mi = 0usize;
        for layer in &plan.layers {
            let (lq, ll) = if matches!(layer.channel_mixer, ChannelMixerSpec::SparseMoe { .. }) {
                let q_i = layer_quants.get(mi).copied().unwrap_or(q);
                mi += 1;
                (q_i, ExpertByteLens::compute(q_i.0, q_i.1, h, moe_i))
            } else {
                (q, lens)
            };
            let lw = load_mla_layer_pass(p, src, mla_ctx, layer, (lq, ll, 0, None), &mut dummy)?.2;
            w4 |= lw.uses_w4_g32();
            dq |= lw.uses_dense_quant();
            lb |= lw.uses_lowbit_dense();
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
    let g32_e = layer_quants
        .iter()
        .any(|&(g, d)| g == ExpertQuant::W4A16G32Asym || d == ExpertQuant::W4A16G32Asym);
    let lb_e = layer_quants
        .iter()
        .any(|&(g, d)| is_lowbit_expert_quant(g) || is_lowbit_expert_quant(d));
    let dflash = matches!(
        man.lm_head_dtype,
        TensorDType::F16
            | TensorDType::Q8_0
            | TensorDType::Mxfp8G32
            | TensorDType::Fp8E4M3
            | TensorDType::Q6K
            | TensorDType::Q5K
            | TensorDType::Iq4Xs
            | TensorDType::Q3K
            | TensorDType::Iq3Xxs
            | TensorDType::Iq3S
    );
    u.extend(
        [
            (w4, KernelUnit::W4a16G32Asym),
            (dq, KernelUnit::DenseQuant),
            (lb, KernelUnit::LowBitDense),
            (g32_e, KernelUnit::MoeW4a16G32Asym),
            (lb_e, KernelUnit::MoeLowBit),
            (dflash, KernelUnit::Dflash2),
        ]
        .into_iter()
        .filter_map(|(on, ku)| on.then_some(ku)),
    );
    Ok(MlaProbe {
        quants: q,
        layer_quants,
        base_bytes: bb,
        units: u,
    })
}

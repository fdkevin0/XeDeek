//! Paged-KV `GQA-128`/`GQA-256` + `GDN` + `HybridMoE` probe and weight/KV assembly for
//! [`super::super::CompiledEngine`].

use xedeek_core::arch::{ChannelMixerSpec, LayerPlan, ModelPlan, TokenMixerSpec};
use xedeek_core::model_registry::WeightPrecision;
use xedeek_core::{AttnGateType, MemoryClass, ModelConfig, TensorDType};
use xedeek_gpu::{DeviceArena, HotKernel, ImmediateList, KernelCatalog, KernelUnit};
use xedeek_model_io::{
    concat_packed_linears, loader_has_nvfp4, loader_has_prequant, require_packed_experts_from,
    CheckpointSource, HfDirManifest, MoeQuantMode, SafetensorsLoader,
};

use crate::arena_upload::{check_packed_shape, run_two_pass, WeightPass};
use crate::causal_target::{
    qkv_scales_equal, DenseNvfp4SeqBuf, DevSlice, ExpertByteLens, ExpertQuant, MAX_VERIFY_M,
};
use crate::gdn::{gdn_layer_state_bytes, load_gdn_layer_pass};
use crate::kv::nvme_cache::NVME_STAGE_CAP_BYTES;
use crate::kv::paged::{PagedKvConfig, PagedKvDevice};
use crate::kv::KV_PAGE_TOKENS;
use crate::linear_dispatch::{LinearWeight, WeightQuant};
use crate::model_loader::{
    embed_and_lm_keys, load_embed_and_lm_head, DenseMlpWeights as FusedDenseMlpWeights, QkvWeight,
};
use crate::moe::{
    load_routed_experts_pass, populate_slot_table, ExpertSeedPolicy, LayerColdBank, MoeExecConfig,
    MoeExecMode, MoeExecutor, RoutedExpertPassSpec,
};
use crate::policy::hot_order::{init_eplb_residency, PersistedHotOrder};
use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker};
use crate::EngineError;

use super::super::budget::{projection_bytes, resolve_vram_budget};
use super::super::program::CompiledPlanMeta;
use super::super::{
    args, pod, ChannelMixerWeights, CompiledAttnWindow, CompiledKvStore, CompiledLayerWeights,
    CompiledLoadOptions, DenseMlpWeights, GqaLayerWeights, MoeLayerWeights, SeparateMlpWeights,
    TokenMixerWeights, WS_GDN, WS_GQA128_GATE, WS_GQA256_GATE, WS_MLP_UP, WS_MOE, WS_QKV_PLANAR,
    WS_ROUTER512,
};
use super::{upload_rope_bufs, BackendParts, LoadCtx, RopeTablePrecision};

pub(super) struct ProbedMoeLayout {
    pub(super) quants: (ExpertQuant, ExpertQuant),
    pub(super) lens: ExpertByteLens,
    pub(super) projections: usize,
    pub(super) expert_total_bytes: usize,
}

pub(super) struct PagedProbe {
    pub(super) pfb: TensorDType,
    pub(super) hfb: TensorDType,
    pub(super) units: Vec<KernelUnit>,
    pub(super) moe: Option<ProbedMoeLayout>,
    pub(super) online_qkv_bias_q8: bool,
}

pub(super) fn moe_quant_from_plan(plan: &ModelPlan) -> MoeQuantMode {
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
pub(super) fn probe_paged_layout(
    src: &CheckpointSource,
    plan: &ModelPlan,
    cfg: &ModelConfig,
    meta: &CompiledPlanMeta,
    mq: MoeQuantMode,
    opts: &CompiledLoadOptions,
) -> Result<PagedProbe, EngineError> {
    let (pfb, hfb) = if meta.num_gdn_layers > 0 {
        let fb = match opts.weight_precision {
            WeightPrecision::W4 | WeightPrecision::W4Conservative => TensorDType::W4A16G128,
            WeightPrecision::Q8 => TensorDType::Q8_0,
            WeightPrecision::Auto | WeightPrecision::Native => TensorDType::F16,
        };
        (fb, fb)
    } else {
        xedeek_model_io::precision::dense_targets(opts.weight_precision)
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
    let (mut g32, mut q8_mlp, mut attn_dts, mut extra_proj_b, mut online_qkv_bias_q8) =
        (is_g32(lm_dt), false, Vec::new(), 0usize, false);
    let (h, qd, qkvd, ne, pdt) = (
        cfg.hidden_size as usize,
        cfg.q_dim() as usize,
        cfg.qkv_dim() as usize,
        cfg.moe.num_experts as usize,
        |k: &str| src.probe_linear_dtype(k, pfb),
    );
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
                let hb = [&qp, &kp, &vp]
                    .iter()
                    .any(|k| src.has(&format!("{k}.bias")));
                if hb {
                    if let Some(ld) = src.as_safetensors() {
                        let any_float = [&qp, &kp, &vp]
                            .iter()
                            .any(|k| !loader_has_nvfp4(ld, k) && !loader_has_prequant(ld, k));
                        if any_float {
                            if opts.weight_precision == WeightPrecision::Native {
                                return Err(EngineError::InvalidInput(format!(
                                    "Safetensors layer {lp} has QKV projection biases requiring Q8_0 linear execution, which would perform online lossy quantization under weight_precision=native. Use an offline prequantized checkpoint or explicitly select --weight-precision q8 (or --weight-precision auto)"
                                )));
                            }
                            online_qkv_bias_q8 = true;
                        }
                    }
                }
                let gate_p = if src.has(&format!("{lp}.self_attn.attn_gate.weight")) {
                    format!("{lp}.self_attn.attn_gate")
                } else {
                    qp.clone()
                };
                let (qdt, odt) = (
                    src.probe_qkv_dtype(&qp, &kp, &vp, pfb)?,
                    pdt(&format!("{lp}.self_attn.o_proj"))?,
                );
                let gdt = interleaved_q_gate.then(|| pdt(&gate_p)).transpose()?;
                g32 |= is_g32(qdt) || is_g32(odt) || gdt.is_some_and(is_g32);
                if meta.num_moe_layers > 0 {
                    extra_proj_b += usize::from(hb) * qkvd * 2
                        + usize::from(
                            src.has(&format!("{lp}.mlp.gate.bias"))
                                || src.has(&format!("{lp}.mlp.gate.e_score_correction_bias")),
                        ) * ne
                            * 4;
                    if let Some(dt) = gdt {
                        extra_proj_b +=
                            WeightQuant::from_tensor_dtype(dt)?.total_weight_bytes(qd, h);
                    }
                    attn_dts.push((qdt, odt));
                }
            }
            TokenMixerSpec::Gdn { .. } => {
                let zp = format!("{lp}.linear_attn.in_proj_z");
                g32 |= is_g32(pdt(&format!("{lp}.linear_attn.in_proj_qkv"))?)
                    || is_g32(pdt(&format!("{lp}.linear_attn.out_proj"))?)
                    || (["weight", "qweight", "weight_packed"]
                        .iter()
                        .any(|s| src.has(&format!("{zp}.{s}")))
                        && is_g32(pdt(&zp)?));
            }
            _ => {}
        }
        match layer.channel_mixer {
            ChannelMixerSpec::DenseMlp {
                intermediate_size, ..
            } => {
                let gdt = src.probe_gate_up_dtype(
                    &format!("{lp}.mlp.gate_proj"),
                    &format!("{lp}.mlp.up_proj"),
                    pfb,
                )?;
                let ddt = pdt(&format!("{lp}.mlp.down_proj"))?;
                g32 |= is_g32(gdt) || is_g32(ddt);
                q8_mlp |= gdt == TensorDType::Q8_0;
                if meta.num_moe_layers > 0 {
                    let inter = intermediate_size as usize;
                    extra_proj_b += WeightQuant::from_tensor_dtype(gdt)?
                        .total_weight_bytes(2 * inter, h)
                        + WeightQuant::from_tensor_dtype(ddt)?.total_weight_bytes(h, inter);
                }
            }
            ChannelMixerSpec::SparseMoe { shared_inter, .. } if shared_inter > 0 => {
                let sh_pfx = format!("{lp}.mlp.shared_experts");
                if ["weight", "qweight", "weight_packed"]
                    .iter()
                    .any(|s| src.has(&format!("{sh_pfx}.gate_proj.{s}")))
                {
                    let (sg, su, sd) = (
                        pdt(&format!("{sh_pfx}.gate_proj"))?,
                        pdt(&format!("{sh_pfx}.up_proj"))?,
                        pdt(&format!("{sh_pfx}.down_proj"))?,
                    );
                    g32 |= is_g32(sg) || is_g32(su) || is_g32(sd);
                    let si = shared_inter as usize;
                    extra_proj_b += WeightQuant::from_tensor_dtype(sg)?.total_weight_bytes(si, h)
                        + WeightQuant::from_tensor_dtype(su)?.total_weight_bytes(si, h)
                        + WeightQuant::from_tensor_dtype(sd)?.total_weight_bytes(h, si);
                }
            }
            _ => {}
        }
    }
    let moe = (meta.num_moe_layers > 0).then(|| -> Result<ProbedMoeLayout, EngineError> {
        let m0 = plan.layers.iter().position(|l| matches!(l.channel_mixer, ChannelMixerSpec::SparseMoe { .. })).unwrap_or(0);
        let (gdt, ddt) = src.probe_expert_dtypes(&plan.tensor_map.layer_prefix, m0, mq)?;
        let quants = (ExpertQuant::from_tensor_dtype(gdt)?, ExpertQuant::from_tensor_dtype(ddt)?);
        let lens = ExpertByteLens::compute(quants.0, quants.1, cfg.hidden_size as usize, cfg.moe.moe_intermediate_size as usize);
        let gs = usize::from(quants.0 == ExpertQuant::Nvfp4G16) * 8 + usize::from(quants.1 == ExpertQuant::Nvfp4G16) * 4;
        let rows = if src.is_gguf() { (cfg.vocab_size as usize).next_multiple_of(64) } else { cfg.vocab_size as usize };
        Ok(args!(ProbedMoeLayout; quants: quants, lens: lens, projections: projection_bytes(cfg, rows, lm_dt, attn_dts)? + extra_proj_b, expert_total_bytes: lens.total_bytes() + gs))
    }).transpose()?;
    let has_eq = |eq| {
        moe.as_ref()
            .is_some_and(|m| m.quants.0 == eq || m.quants.1 == eq)
    };
    let has_gqa128_gate =
        cfg.head_dim == 128 && cfg.mixer.attn_gate_type != xedeek_core::AttnGateType::None;
    let has_noaux_tc_router = cfg.moe.router_use_sigmoid;
    let has_shared_expert = cfg.moe.shared_inter > 0;
    let mut u = vec![
        KernelUnit::W4a16Gemv,
        KernelUnit::NormsRope,
        KernelUnit::EmbedSample,
        KernelUnit::FlashAttn,
        KernelUnit::Nvfp4,
    ];
    for (on, ku) in [
        (
            meta.num_gdn_layers > 0 || has_gqa128_gate || moe.is_some(),
            KernelUnit::HcQsaPle,
        ),
        (has_gqa128_gate, KernelUnit::Gqa64Sink),
        (meta.num_gdn_layers > 0, KernelUnit::GatedDeltanet),
        (meta.num_gdn_layers > 0, KernelUnit::GqaRope),
        (moe.is_some(), KernelUnit::MoeW4a16),
        (
            has_eq(ExpertQuant::W4A16G32Asym),
            KernelUnit::MoeW4a16G32Asym,
        ),
        (has_eq(ExpertQuant::W3A16G64), KernelUnit::MoeW3a16),
        (g32, KernelUnit::W4a16G32Asym),
        (
            q8_mlp || has_noaux_tc_router || has_shared_expert,
            KernelUnit::Mla,
        ),
        (
            matches!(lm_dt, TensorDType::F16 | TensorDType::Q8_0) || opts.max_batch_size > 1,
            KernelUnit::Dflash2,
        ),
    ] {
        if on {
            u.push(ku);
        }
    }
    Ok(PagedProbe {
        pfb,
        hfb,
        units: u,
        moe,
        online_qkv_bias_q8,
    })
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
        let gate_probe_k = if src.has(&format!("{lp}.self_attn.attn_gate.weight")) {
            format!("{lp}.self_attn.attn_gate")
        } else {
            qp.clone()
        };
        let (qdt, gdt) = (
            src.probe_qkv_dtype(&qp, &kp, &vp, fb)?,
            src.probe_linear_dtype(&gate_probe_k, fb)?,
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
                interleaved_q_gate && matches!(head_dim, 128 | 256),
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
        ChannelMixerSpec::SparseMoe { shared_inter, .. } => {
            let ml = ml.ok_or_else(|| EngineError::Runtime("missing probed MoE layout".into()))?;
            let (mi, ne) = (*moe_seq, lc.cfg.moe.num_experts as usize);
            *moe_seq += 1;
            let (rw, rw_f16) = p.f16_and_keep(&format!("{lp}.mlp.gate.weight"), ne * h)?;
            let (eb_k, gb_k) = (
                format!("{lp}.mlp.gate.e_score_correction_bias"),
                format!("{lp}.mlp.gate.bias"),
            );
            let (rb, rb_v) = if lc.src.has(&eb_k) {
                p.f32_and_keep_if(true, &eb_k, ne)?
            } else {
                p.f32_and_keep_if(lc.src.has(&gb_k), &gb_k, ne)?
            };
            let sh_pfx = format!("{lp}.mlp.shared_experts");
            let sh_ok = shared_inter > 0
                && ["weight", "qweight", "weight_packed"]
                    .iter()
                    .any(|s| lc.src.has(&format!("{sh_pfx}.gate_proj.{s}")));
            let shared_mlp = sh_ok
                .then(|| -> Result<SeparateMlpWeights, EngineError> {
                    p.need_mlp_up = true;
                    let si = shared_inter as usize;
                    Ok(args!(SeparateMlpWeights;
                        gate: p.linear_probed(&format!("{sh_pfx}.gate_proj"), pfb, si, h)?,
                        up: p.linear_probed(&format!("{sh_pfx}.up_proj"), pfb, si, h)?,
                        down: p.linear_probed(&format!("{sh_pfx}.down_proj"), pfb, h, si)?))
                })
                .transpose()?;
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
                args!(MoeLayerWeights; router_w: rw, router_bias: rb, quants: ml.quants, experts: experts, experts_gu_bias: z, experts_dn_bias: z, shared_mlp: shared_mlp),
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
pub(super) fn load_paged_parts(
    lc: &LoadCtx<'_>,
    list: &mut ImmediateList,
    catalog: &KernelCatalog,
    (meta, probe, fp_in): (&CompiledPlanMeta, &PagedProbe, Option<&str>),
) -> Result<BackendParts, EngineError> {
    let (pfb, hfb, ml) = (probe.pfb, probe.hfb, probe.moe.as_ref());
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
    let mut moe_init = ml
        .map(|m| -> Result<_, EngineError> {
            let b = resolve_vram_budget(cfg, opts, m.projections, m.expert_total_bytes, lc.max_ctx, lc.ctx.device_info().total_vram_bytes)?;
            let (nl, ne) = (meta.num_moe_layers, cfg.moe.num_experts as usize);
            let rcfg = pod!(ExpertResidencyConfig; num_layers = meta.num_moe_layers as u32, num_experts = cfg.moe.num_experts, hot_capacity = b.hot_cap as u32, max_swaps_per_rebalance = 1);
            let (hp, per, res) = init_eplb_residency(hot_dir.filter(|_| b.hot_cap < ne), &base_fp, nl, ne, rcfg)?;
            Ok((b, hp, per, res))
        })
        .transpose()?;
    let (hot_cap, persisted, mut res_ref) = match moe_init.as_mut() {
        Some((b, _, p, r)) => (b.hot_cap, p.take(), Some(r)),
        None => (0, None, None),
    };
    let mut hl = Vec::with_capacity(meta.num_moe_layers);
    // Keep dual-phase prefill+decode weights L3-cacheable (`PAT=0 WB + 2 MiB`) for prefill broadcast.
    let arena = DeviceArena::for_device_with_class(lc.ctx, MemoryClass::L3ResidentState);
    let tp = run_two_pass(lc.ctx, list, arena, Some(lc.src), lc.fp8_block, |p| {
        let nl = lc.plan.layers.len();
        let (mut nw, mut ls, mut gs, mut ms) =
            (Vec::with_capacity(nl * 2 + 1), Vec::with_capacity(nl), 0, 0);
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
    })?;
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
    let rope_bufs = upload_rope_bufs(
        lc.ctx,
        list,
        cfg,
        lc.max_ctx,
        super::super::paged_rotary_dim(cfg, meta.num_gdn_layers),
        RopeTablePrecision::F32,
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
                num_moe_layers: meta.num_moe_layers.max(1),
                dn_split_k: 1,
                mode: args!(MoeExecMode::Standard; use_dynamic_keff: !cfg.moe.router_use_sigmoid, enable_verify_batch: true),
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
    let effective_weight_precision = format_paged_weight_precision(lc, meta, probe, weight_label);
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
    let has_gqa128_gate =
        cfg.head_dim == 128 && cfg.mixer.attn_gate_type != xedeek_core::AttnGateType::None;
    let fl = [
        (tp.need_mlp_up || cfg.moe.shared_inter > 0, WS_MLP_UP),
        (tp.need_qkv_planar, WS_QKV_PLANAR),
        (meta.has_gqa256_gate, WS_GQA256_GATE),
        (has_gqa128_gate, WS_GQA128_GATE),
        (meta.num_gdn_layers > 0, WS_GDN),
        (meta.num_moe_layers > 0, WS_MOE),
        (
            meta.num_moe_layers > 0 && !cfg.moe.router_use_sigmoid,
            WS_ROUTER512,
        ),
    ]
    .into_iter()
    .fold(0u8, |acc, (on, bit)| acc | if on { bit } else { 0 });
    let (vram_cap_bytes, hot_order_path) =
        moe_init.map_or((0, None), |(b, hp, ..)| (b.vram_cap_bytes, hp));
    Ok(args!(BackendParts;
        weight_arena: tp.arena, norm_weights: norm_weights, layers: layers, lm_head: Some(lm_head),
        embed_tokens_f16: embed, kv_store: CompiledKvStore::Paged(Box::new(kv)), static_bufs: rope_bufs,
        nvfp4_seq: nvfp4_seq, qkv_rows: cfg.qkv_dim() as usize, ws_flags: Some(fl), attn_res: None,
        wide_conns: Vec::new(), wide_readout_w: DevSlice::null(),
        dhc_hc: Vec::new(), dhc_final: super::super::DhcFinalWeights::default(),
        dhc_ws: None, ple: None, prefill_plan: crate::kv::PrefillPlan::Chunked(lc.chunk_m),
        step_bytes: None, batch_scratch: None, mtp: None,
        moe_exec: moe_exec, hot_order_path: hot_order_path, weight_label: weight_label,
        effective_weight_precision: effective_weight_precision,
        hf_fingerprint: hf_fp, nvme_fp: nvme_fp, nvme_stage_bytes: nvme_stage_bytes, vram_cap_bytes: vram_cap_bytes))
}

fn is_floating_st_proj(ld: &SafetensorsLoader, prefix: &str) -> bool {
    ld.has(&format!("{prefix}.weight"))
        && !loader_has_nvfp4(ld, prefix)
        && !loader_has_prequant(ld, prefix)
}

fn format_paged_weight_precision(
    lc: &LoadCtx<'_>,
    meta: &CompiledPlanMeta,
    probe: &PagedProbe,
    weight_label: &'static str,
) -> String {
    let req = lc.opts.weight_precision;
    if let (Some(gguf), Some(gmeta)) = (lc.src.as_gguf(), lc.src.gguf_arch_meta()) {
        let audit = xedeek_model_io::gguf::config::audit_gguf_online_quant(gguf, gmeta);
        if !audit.has_online_rtn() {
            return format!("native (GGUF {weight_label})");
        }
        let mut notes = Vec::new();
        if audit.float_dense_to_q8 {
            notes.push("F16/BF16 -> Q8_0");
        }
        if audit.high_prec_moe_to_w4 {
            notes.push("MoE -> W4A16_G32_ASYM");
        }
        return format!("{req} [online RTN: {}]", notes.join(", "));
    }
    let Some(ld) = lc.src.as_safetensors() else {
        return format!("native ({weight_label})");
    };
    let online_dense = probe.pfb != TensorDType::F16
        && lc.plan.layers.iter().any(|layer| {
            let lp = format!("{}{}", lc.layer_prefix, layer.layer_idx);
            let mut projs: Vec<String> = match layer.token_mixer {
                TokenMixerSpec::Gqa { .. } => ["q_proj", "k_proj", "v_proj", "o_proj"]
                    .iter()
                    .map(|s| format!("{lp}.self_attn.{s}"))
                    .collect(),
                TokenMixerSpec::Gdn { .. } => ["in_proj_qkv", "in_proj_z", "out_proj"]
                    .iter()
                    .map(|s| format!("{lp}.linear_attn.{s}"))
                    .collect(),
                _ => Vec::new(),
            };
            if matches!(layer.channel_mixer, ChannelMixerSpec::DenseMlp { .. }) {
                projs.extend(
                    ["gate_proj", "up_proj", "down_proj"]
                        .iter()
                        .map(|s| format!("{lp}.mlp.{s}")),
                );
            }
            projs.iter().any(|p| is_floating_st_proj(ld, p))
        });
    let lm_pfx = lc
        .plan
        .tensor_map
        .lm_head_key
        .as_deref()
        .unwrap_or(&lc.plan.tensor_map.embed_key)
        .trim_end_matches(".weight");
    let online_head = probe.hfb != TensorDType::F16 && is_floating_st_proj(ld, lm_pfx);
    let online_moe = meta.num_moe_layers > 0
        && require_packed_experts_from(
            ld,
            lc.layer_prefix,
            lc.cfg.moe.first_k_dense_replace as usize,
            lc.cfg.num_hidden_layers as usize,
            lc.cfg.moe.num_experts as usize,
        )
        .is_err();
    if !online_dense && !probe.online_qkv_bias_q8 && !online_head && !online_moe {
        let pretty = match weight_label {
            "dense_f16" => "FP16",
            "dense_w4a16" | "dense_w4a16_head_f16" | "dense_w4a16_head_q8" => "W4A16_G128",
            "dense_nvfp4" => "NVFP4_G16",
            "dense_q8" => "Q8_0",
            other => other,
        };
        return format!("native ({pretty})");
    }
    let mut notes = Vec::new();
    if online_dense {
        notes.push(format!("FP16/BF16 -> {:?}", probe.pfb));
    } else if probe.online_qkv_bias_q8 {
        notes.push("QKV bias -> Q8_0".into());
    }
    if online_head {
        notes.push(format!("head {:?}", probe.hfb));
    }
    if online_moe {
        notes.push("experts -> W4A16_G128".into());
    }
    format!("{req} [online RTN: {}]", notes.join(", "))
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

pub(super) fn enrich_plan_tensor_map(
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

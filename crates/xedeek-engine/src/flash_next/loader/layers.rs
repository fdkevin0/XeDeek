//! Unified declarative two-pass layer reservation and direct HuggingFace Safetensors streaming
//! into GPU VRAM + owned host cold expert banks.

use std::path::Path;

use bytemuck::cast_slice;
use xedeek_core::TensorDType;
use xedeek_hf::{
    concat_packed_linears, load_deinterleaved_q_gate, load_dynamic_hc, load_fused_qkv, load_linear,
    load_moe_experts_layer, probe_linear_dtype, probe_qkv_dtype, DynamicHcPacked, HfDirManifest,
    HfDynamicHcMeta,
};
use xedeek_l0::L0Context;

use crate::arena_upload::WeightPass;
use crate::causal_target::{qkv_scales_equal, ExpertByteLens, ExpertQuant};
use crate::flash_next::model_types::{
    DevSlice, DynamicHcDeviceWeights, HcLayerWeights, LayerDeviceWeights, QsaLayerDeviceWeights,
    TokenMixerDeviceWeights,
};
use crate::gdn::load_gdn_layer_pass;
use crate::linear_dispatch::WeightQuant;
use crate::model_loader::load_shared_expert_pass;
use crate::moe::{
    load_routed_experts_pass, ExpertSeedPolicy, HotExpertSlices, LayerColdBank,
    RoutedExpertPassSpec,
};
use crate::policy::hot_order::PersistedHotOrder;
use crate::policy::ExpertResidencyTracker;
use crate::EngineError;

/// Default static 4-stream Hyper-Connections weights `[h_pre(4), h_post(4), h_res(16)]`.
const DEFAULT_HC_PARAMS: [f32; 24] = [
    0.25, 0.25, 0.25, 0.25, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

/// Declarative two-pass reserve & upload for one already-loaded [`DynamicHcPacked`] (used by MTP).
pub(crate) fn upload_dhc_packed_pass(
    p: &mut WeightPass<'_>,
    packed: &DynamicHcPacked,
    hc_norm: DevSlice,
    hidden: usize,
) -> Result<DynamicHcDeviceWeights, EngineError> {
    let (quant, hc_h) = (WeightQuant::from_tensor_dtype(packed.dtype)?, 4 * hidden);
    Ok(DynamicHcDeviceWeights {
        active: true,
        quant,
        lowrank: packed.lowrank as i32,
        up_k_pad: packed.up_k_pad as i32,
        hc_norm,
        down: p.raw_linear(
            quant,
            packed.lowrank,
            hc_h,
            &packed.down_qw,
            &packed.down_sc,
        )?,
        up: p.raw_linear(quant, hc_h, packed.up_k_pad, &packed.up_qw, &packed.up_sc)?,
        inject_w: p.opt_slice(packed.inject_f16.as_deref())?,
    })
}

/// Declarative two-pass reserve & HF stream upload for one Dynamic HC-4 block.
pub(crate) fn load_dhc_pass(
    p: &mut WeightPass<'_>,
    rel: &str,
    meta: HfDynamicHcMeta,
    hc_norm: DevSlice,
    hidden: usize,
) -> Result<DynamicHcDeviceWeights, EngineError> {
    let (quant, hc_h) = (WeightQuant::from_tensor_dtype(meta.dtype)?, 4 * hidden);
    if quant == WeightQuant::F16 {
        if !meta.lowrank.is_multiple_of(64) {
            return Err(EngineError::InvalidInput(format!(
                "native DHC requires a multiple of 64 channels (got {})",
                meta.lowrank
            )));
        }
        return Ok(DynamicHcDeviceWeights {
            active: true,
            quant,
            lowrank: meta.lowrank as i32,
            up_k_pad: meta.up_k_pad as i32,
            hc_norm,
            down: p.linear_probed(
                &format!("{rel}.input_mix_weight_down"),
                meta.dtype,
                meta.lowrank,
                hc_h,
            )?,
            up: p.linear_probed(
                &format!("{rel}.input_mix_weight_up"),
                meta.dtype,
                hc_h,
                meta.lowrank,
            )?,
            inject_w: p.f16_if(
                meta.has_inject,
                &format!("{rel}.block_inject_weight.weight"),
                4 * hc_h,
            )?,
        });
    }
    if !p.is_upload() {
        for bytes in [
            quant.qweight_bytes(meta.lowrank, hc_h),
            quant.scale_bytes(meta.lowrank, hc_h),
            quant.qweight_bytes(hc_h, meta.up_k_pad),
            quant.scale_bytes(hc_h, meta.up_k_pad),
            usize::from(meta.has_inject) * 8 * hc_h,
        ] {
            p.step_alloc(bytes)?;
        }
        return Ok(DynamicHcDeviceWeights::default());
    }
    let key = p.key(rel);
    let mut packed = load_dynamic_hc(
        p.loader()?,
        &key,
        quant == WeightQuant::Q8G128,
        meta.has_inject,
    )?;
    if !meta.has_inject {
        packed.inject_f16 = None;
    }
    upload_dhc_packed_pass(p, &packed, hc_norm, hidden)
}

pub(crate) struct LayerUploadCtx<'a> {
    pub(crate) fallback: TensorDType,
    pub(crate) manifest: &'a HfDirManifest,
    pub(crate) ctx: &'a L0Context,
    pub(crate) caps: &'a [u32],
    pub(crate) quants: (ExpertQuant, ExpertQuant),
    pub(crate) lens: ExpertByteLens,
    pub(crate) persisted_hot_order: Option<&'a PersistedHotOrder>,
    pub(crate) cold_spill: Option<&'a Path>,
    pub(crate) indirect: bool,
}

pub(crate) struct UploadedLayers {
    pub(crate) layers: Vec<LayerDeviceWeights>,
    pub(crate) expert_banks: Vec<LayerColdBank>,
    pub(crate) slots: Vec<i16>,
}

fn load_layer_experts(
    p: &mut WeightPass<'_>,
    u: &LayerUploadCtx<'_>,
    l: usize,
    lcap: usize,
    router: (&[u8], Option<&[f32]>),
    residency: &mut ExpertResidencyTracker,
    out: &mut UploadedLayers,
) -> Result<HotExpertSlices, EngineError> {
    let (loader, cfg) = (p.loader()?, &u.manifest.config);
    let (h, ne, mi) = (
        cfg.hidden_size as usize,
        cfg.moe.num_experts as usize,
        cfg.moe.moe_intermediate_size as usize,
    );
    let spec = RoutedExpertPassSpec {
        spill_dir: u.cold_spill,
        indirect_ctx: u.indirect.then_some(u.ctx),
        retain_cold_when_full: true,
        ..RoutedExpertPassSpec::new(ne, h, lcap, u.quants, u.lens)
    };
    let seed = ExpertSeedPolicy::Residency {
        residency,
        moe_layer_idx: l,
        router_w_f16: router.0,
        router_bias: router.1,
        persisted: u.persisted_hot_order,
        identity_if_full: false,
    };
    let (hot, bank) = load_routed_experts_pass(p, &spec, seed, Some(&mut out.slots), || {
        Ok(load_moe_experts_layer(
            loader,
            &u.manifest.layer_prefix,
            l,
            ne,
            mi,
            h,
            u.manifest.moe_quant,
            u.manifest.fp8_block_size,
        )?)
    })?;
    out.expert_banks.extend(bank);
    Ok(hot)
}

fn load_hc_weights(
    p: &mut WeightPass<'_>,
    rel: &str,
    fallback_norm: &str,
    dm: Option<HfDynamicHcMeta>,
    h: usize,
) -> Result<HcLayerWeights, EngineError> {
    let (key, elems) = if dm.is_some() {
        (format!("{rel}.hc_norm.weight"), 4 * h)
    } else {
        (fallback_norm.to_owned(), h)
    };
    let norm = p.norm(&key, true, elems)?;
    let hc = if dm.is_some() {
        p.alloc_slice(96)?
    } else {
        p.bytes(cast_slice(&DEFAULT_HC_PARAMS))?
    };
    let dhc = match dm {
        Some(dm) => load_dhc_pass(p, rel, dm, norm, h)?,
        None => DynamicHcDeviceWeights::default(),
    };
    Ok(HcLayerWeights {
        norm,
        hc_pre: hc,
        hc_post: hc.offset_bytes(16),
        hc_res: hc.offset_bytes(32),
        dhc,
    })
}

/// Declarative two-pass reserve & HF stream upload for all `flash_next` layers.
pub(crate) fn load_all_layers_pass(
    p: &mut WeightPass<'_>,
    u: &LayerUploadCtx<'_>,
    residency: &mut ExpertResidencyTracker,
) -> Result<UploadedLayers, EngineError> {
    let cfg = &u.manifest.config;
    let (nl, h, num_e) = (
        cfg.num_hidden_layers as usize,
        cfg.hidden_size as usize,
        cfg.moe.num_experts as usize,
    );
    let mut out = UploadedLayers {
        layers: Vec::with_capacity(nl),
        expert_banks: Vec::with_capacity(nl),
        slots: Vec::with_capacity(nl * num_e),
    };
    let (mut gdn_seq, mut qsa_seq) = (0usize, 0usize);

    for (l, &cap) in u.caps.iter().enumerate() {
        let lp = format!("{}{l}", u.manifest.layer_prefix);
        let attn_dm = u.manifest.layer_dhc.get(l).copied().flatten();
        let mlp_dm = u
            .manifest
            .layer_mlp_dhc
            .get(l)
            .copied()
            .flatten()
            .or(attn_dm);
        let (mut layer, rw, rb) = p.with_prefix(&lp, |p| {
            let attn_hc = load_hc_weights(
                p,
                "attn_hyper_connection",
                "input_layernorm.weight",
                attn_dm,
                h,
            )?;
            let mlp_hc = load_hc_weights(
                p,
                "mlp_hyper_connection",
                "post_attention_layernorm.weight",
                mlp_dm,
                h,
            )?;
            let mixer = if cfg.is_gdn_layer(l as u32) {
                gdn_seq += 1;
                TokenMixerDeviceWeights::Gdn(load_gdn_layer_pass(p, cfg, u.fallback, gdn_seq - 1)?)
            } else {
                qsa_seq += 1;
                TokenMixerDeviceWeights::Qsa(load_qsa_layer_pass(
                    p,
                    cfg,
                    (u.fallback, u.manifest.fp8_block_size),
                    qsa_seq - 1,
                    true,
                )?)
            };
            let shared_expert = load_shared_expert_pass(p, cfg, u.fallback)?;
            let (router_w, rw) = p.f16_and_keep("mlp.gate.weight", num_e * h)?;
            let has_rb = p.loader()?.has(&p.key("mlp.gate.e_score_correction_bias"));
            let (router_bias, rb) =
                p.f32_and_keep_if(has_rb, "mlp.gate.e_score_correction_bias", num_e)?;
            Ok((
                LayerDeviceWeights {
                    attn_hc,
                    mlp_hc,
                    mixer,
                    shared_expert,
                    router_w,
                    router_bias,
                    hot_experts: HotExpertSlices::default(),
                },
                rw,
                rb,
            ))
        })?;
        layer.hot_experts = load_layer_experts(
            p,
            u,
            l,
            cap as usize,
            (&rw, rb.as_deref()),
            residency,
            &mut out,
        )?;
        out.layers.push(layer);
    }
    Ok(out)
}

#[derive(Clone, Copy)]
enum ConcatPlan {
    Empty,
    Concat(usize, usize),
    Separate(DevSlice, DevSlice),
}

impl ConcatPlan {
    fn is_concat(self) -> bool {
        matches!(self, Self::Concat(..))
    }

    fn resolve(self, base_w: DevSlice, base_s: DevSlice) -> (DevSlice, DevSlice) {
        match self {
            Self::Concat(ow, os) => (base_w.offset_bytes(ow), base_s.offset_bytes(os)),
            Self::Separate(w, s) => (w, s),
            Self::Empty => (DevSlice::null(), DevSlice::null()),
        }
    }
}

fn plan_qsa_aux_proj(
    p: &mut WeightPass<'_>,
    key: &str,
    (rows, h): (usize, usize),
    (qkv_dt, fallback, allow_concat): (TensorDType, TensorDType, bool),
    (cw, cs): (&mut usize, &mut usize),
) -> Result<ConcatPlan, EngineError> {
    let dt = probe_linear_dtype(p.loader()?, key, fallback);
    let q = WeightQuant::from_tensor_dtype(dt)?;
    let (wb, sb) = (q.qweight_bytes(rows, h), q.scale_bytes(rows, h));
    if allow_concat && qkv_dt == TensorDType::W4A16G128 && dt == qkv_dt {
        let off = (*cw, *cs);
        (*cw, *cs) = (*cw + wb, *cs + sb);
        Ok(ConcatPlan::Concat(off.0, off.1))
    } else {
        Ok(ConcatPlan::Separate(p.alloc_slice(wb)?, p.alloc_slice(sb)?))
    }
}

pub(crate) fn load_qsa_layer_pass(
    p: &mut WeightPass<'_>,
    cfg: &xedeek_core::ModelConfig,
    (fb, fp8): (TensorDType, (usize, usize)),
    qsa_idx: usize,
    allow_idx: bool,
) -> Result<QsaLayerDeviceWeights, EngineError> {
    let loader = p.loader()?;
    let (h, hd, q_dim) = (
        cfg.hidden_size as usize,
        cfg.head_dim as usize,
        cfg.q_dim() as usize,
    );
    let (qp, kp, vp) = (
        p.key("self_attn.q_proj").into_owned(),
        p.key("self_attn.k_proj").into_owned(),
        p.key("self_attn.v_proj").into_owned(),
    );
    let qkv_dt = probe_qkv_dtype(loader, &qp, &kp, &vp, fb);
    let qkv_q = WeightQuant::from_tensor_dtype(qkv_dt)?;
    let (mut cw, mut cs) = (
        qkv_q.qweight_bytes(cfg.qkv_dim() as usize, h),
        qkv_q.scale_bytes(cfg.qkv_dim() as usize, h),
    );
    let has_gate = cfg.mixer.attn_gate_type != xedeek_core::AttnGateType::None;
    let gate_plan = if has_gate {
        plan_qsa_aux_proj(p, &qp, (q_dim, h), (qkv_dt, fb, true), (&mut cw, &mut cs))?
    } else {
        ConcatPlan::Empty
    };
    let idx_p = p.key("self_attn.indexer.index_qk_proj").into_owned();
    let has_idx = allow_idx
        && cfg.mixer.qsa_indexer_heads > 0
        && ["weight", "qweight", "weight_packed"]
            .iter()
            .any(|s| loader.has(&format!("{idx_p}.{s}")));
    let idx_plan = if has_idx {
        let rows = ((cfg.mixer.qsa_indexer_heads + 1) * cfg.mixer.qsa_indexer_head_dim) as usize;
        let allow = !has_gate || gate_plan.is_concat();
        plan_qsa_aux_proj(
            p,
            &idx_p,
            (rows, h),
            (qkv_dt, fb, allow),
            (&mut cw, &mut cs),
        )?
    } else {
        ConcatPlan::Empty
    };
    let (qkv_w, qkv_s) = (p.alloc_slice(cw)?, p.alloc_slice(cs)?);
    let (gate_w, gate_s) = gate_plan.resolve(qkv_w, qkv_s);
    let (idx_qk_w, idx_qk_s) = idx_plan.resolve(qkv_w, qkv_s);
    let mut out = QsaLayerDeviceWeights {
        qsa_idx,
        qkv_quant: qkv_q,
        qkv_w,
        qkv_s,
        gate_concat: gate_plan.is_concat(),
        gate_w,
        gate_s,
        idx_concat: idx_plan.is_concat(),
        idx_qk_w,
        idx_qk_s,
        ..QsaLayerDeviceWeights::default()
    };
    if p.is_upload() {
        let (qkv_p, gate_p) = if has_gate {
            let (qo, g) = load_deinterleaved_q_gate(
                loader,
                &qp,
                cfg.num_attention_heads as usize,
                hd,
                fb,
                fp8,
            )?;
            let kl = load_linear(loader, &kp, fb, fp8)?;
            let vl = load_linear(loader, &vp, fb, fp8)?;
            (concat_packed_linears(&[qo, kl, vl])?, Some(g))
        } else {
            (load_fused_qkv(loader, &qp, &kp, &vp, fb, fp8)?, None)
        };
        (out.qkv_quant, _) = p.packed_at(qkv_w, qkv_s, &qkv_p)?;
        out.qkv_gs = qkv_p.qkv_global_scales();
        p.need_qkv_planar |=
            out.qkv_quant == WeightQuant::Nvfp4G16 && !qkv_scales_equal(out.qkv_gs);
        if let Some(gp) = gate_p {
            (out.gate_quant, out.gate_gs) = p.packed_at(gate_w, gate_s, &gp)?;
        }
    }
    if has_idx {
        if p.is_upload() {
            let ip = load_linear(loader, &idx_p, fb, fp8)?;
            (out.idx_qk_quant, out.idx_qk_gs) = p.packed_at(idx_qk_w, idx_qk_s, &ip)?;
        }
        let (ihd, ih) = (
            cfg.mixer.qsa_indexer_head_dim as usize,
            cfg.mixer.qsa_indexer_heads as usize,
        );
        out.idx_q_norm = p.norm("self_attn.indexer.q_layernorm.weight", true, ihd)?;
        out.idx_k_norm = p.norm("self_attn.indexer.k_layernorm.weight", true, ihd)?;
        out.idx_wt = p.slice(&vec![1.0f32; ih])?;
    }
    let (qn_k, kn_k) = ("self_attn.q_norm.weight", "self_attn.k_norm.weight");
    out.q_norm = p.norm_if(loader.has(&p.key(qn_k)), qn_k, true, hd)?;
    out.k_norm = p.norm_if(loader.has(&p.key(kn_k)), kn_k, true, hd)?;
    out.o_proj = p.linear_probed("self_attn.o_proj", fb, h, q_dim)?;
    Ok(out)
}

//! Unified declarative two-pass layer reservation and direct HuggingFace Safetensors streaming
//! into GPU VRAM + owned host cold expert banks.

use std::path::Path;

use bytemuck::cast_slice;
use xedeek_core::TensorDType;
use xedeek_hf::{
    concat_packed_linears, load_deinterleaved_q_gate, load_dynamic_hc, load_fused_gate_up,
    load_fused_qkv, load_linear, load_moe_experts_layer, probe_gate_up_dtype, probe_linear_dtype,
    probe_qkv_dtype, DynamicHcPacked, HfDirManifest, HfDynamicHcMeta, SafetensorsLoader,
};
use xedeek_l0::L0Context;

use crate::arena_upload::WeightPass;
use crate::causal_target::{qkv_scales_equal, ExpertByteLens};
use crate::flash_next::loader::experts::{
    cold_experts_from_banks, map_cold_slots, seed_layer_hot_order, PersistedHotOrder,
};
use crate::flash_next::model_types::{
    DevSlice, DynamicHcDeviceWeights, HcLayerWeights, LayerDeviceWeights, QsaLayerDeviceWeights,
    RoutedExperts, SharedExpertWeights, TokenMixerDeviceWeights,
};
use crate::gdn::load_gdn_layer_pass;
use crate::linear_dispatch::WeightQuant;
use crate::moe::{upload_initial_hot_experts, HotExpertSlices};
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
pub(super) fn load_dhc_pass(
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
            if meta.has_inject { 4 * hc_h * 2 } else { 0 },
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

fn has_proj(l: &SafetensorsLoader, p: &str) -> bool {
    l.has(&format!("{p}.weight"))
        || l.has(&format!("{p}.qweight"))
        || l.has(&format!("{p}.weight_packed"))
}

pub(crate) struct LayerUploadCtx<'a> {
    pub(crate) fallback: TensorDType,
    pub(crate) manifest: &'a HfDirManifest,
    pub(crate) ctx: &'a L0Context,
    pub(crate) caps: &'a [u32],
    pub(crate) lens: ExpertByteLens,
    pub(crate) nvfp4: (bool, bool),
    pub(crate) persisted_hot_order: Option<&'a PersistedHotOrder>,
    pub(crate) cold_spill: Option<&'a Path>,
    pub(crate) indirect: bool,
}

pub(crate) struct UploadedLayers {
    pub(crate) layers: Vec<LayerDeviceWeights>,
    pub(crate) expert_banks: Vec<RoutedExperts>,
    pub(crate) slots: Vec<i16>,
    pub(crate) gu_gs: Vec<Vec<f32>>,
    pub(crate) dn_gs: Vec<Vec<f32>>,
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
    let loader = p.loader()?;
    let (cfg, fp8) = (&u.manifest.config, u.manifest.fp8_block_size);
    let (h, num_e, moe_i) = (
        cfg.hidden_size as usize,
        cfg.num_experts as usize,
        cfg.moe_intermediate_size as usize,
    );
    let mut hot_experts = HotExpertSlices {
        gu_qw: p.alloc_slice(lcap * u.lens.gu_qw)?,
        gu_sc: p.alloc_slice(lcap * u.lens.gu_sc)?,
        dn_qw: p.alloc_slice(lcap * u.lens.dn_qw)?,
        dn_sc: p.alloc_slice(lcap * u.lens.dn_sc)?,
        gu_gs: DevSlice::null(),
        dn_gs: DevSlice::null(),
    };
    let indirect = u.indirect && lcap < num_e;
    let addr_table = p.step_alloc(if indirect { 4 * num_e * 8 } else { 0 })?;
    hot_experts.gu_gs = p.alloc_slice(if lcap > 0 && u.nvfp4.0 { lcap * 8 } else { 0 })?;
    hot_experts.dn_gs = p.alloc_slice(if lcap > 0 && u.nvfp4.1 { lcap * 4 } else { 0 })?;
    if !p.is_upload() {
        return Ok(hot_experts);
    }

    seed_layer_hot_order(
        residency,
        l,
        num_e,
        h,
        router.0,
        router.1,
        u.persisted_hot_order,
    )?;
    let (lp_pfx, mq) = (u.manifest.layer_prefix.as_str(), u.manifest.moe_quant);
    let (gu_b, dn_b) = load_moe_experts_layer(loader, lp_pfx, l, num_e, moe_i, h, mq, fp8)?;
    if lcap > 0 {
        let owners = &residency.slot_owner(l as u32)?[..lcap];
        p.upload_with(|arena, list, ring| {
            upload_initial_hot_experts(
                arena,
                list,
                ring,
                &hot_experts,
                owners,
                &gu_b,
                &dn_b,
                u.lens,
            )
        })?;
    }
    let (cold, gu_gs_v, dn_gs_v) = cold_experts_from_banks(gu_b, dn_b, u.cold_spill)?;
    out.gu_gs.push(gu_gs_v);
    out.dn_gs.push(dn_gs_v);
    for eid in 0..num_e {
        out.slots.push(residency.slot_of(l as u32, eid as u32)?);
    }
    if indirect {
        let row = &mut out.slots[l * num_e..];
        let hot = hot_experts;
        let (cold, planes) = map_cold_slots(u.ctx, &cold, row, &hot, u.lens, lcap)?;
        let table = p.upload_alloc(addr_table, cast_slice(&planes))?;
        [
            hot_experts.gu_qw,
            hot_experts.gu_sc,
            hot_experts.dn_qw,
            hot_experts.dn_sc,
        ] = std::array::from_fn(|plane| table.offset_bytes(plane * num_e * 8));
        out.expert_banks.push(RoutedExperts::Direct { hot, cold });
    } else {
        out.expert_banks.push(RoutedExperts::Hybrid(cold));
    }
    Ok(hot_experts)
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
        cfg.num_experts as usize,
    );
    let mut out = UploadedLayers {
        layers: Vec::with_capacity(nl),
        expert_banks: Vec::with_capacity(nl),
        slots: Vec::with_capacity(nl * num_e),
        gu_gs: Vec::with_capacity(nl),
        dn_gs: Vec::with_capacity(nl),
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
                TokenMixerDeviceWeights::Qsa(load_qsa_branch(p, u, qsa_seq - 1)?)
            };
            let shared_expert =
                load_shared_expert_pass(p, cfg, u.manifest.fp8_block_size, u.fallback)?;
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

fn load_shared_expert_pass(
    p: &mut WeightPass<'_>,
    cfg: &xedeek_core::ModelConfig,
    fp8: (usize, usize),
    fallback: TensorDType,
) -> Result<Option<SharedExpertWeights>, EngineError> {
    let loader = p.loader()?;
    let h = cfg.hidden_size as usize;
    let (sh_g, sh_u) = (
        p.key("mlp.shared_expert.gate_proj").into_owned(),
        p.key("mlp.shared_expert.up_proj").into_owned(),
    );
    if !has_proj(loader, &sh_g) || !has_proj(loader, &sh_u) {
        return Ok(None);
    }
    let si = cfg.shared_inter.max(128) as usize;
    let gu_dt = probe_gate_up_dtype(loader, &sh_g, &sh_u, fallback);
    let gu_q = WeightQuant::from_tensor_dtype(gu_dt)?;
    let gu_w = p.alloc_slice(gu_q.qweight_bytes(2 * si, h))?;
    let gu_s = p.alloc_slice(gu_q.scale_bytes(2 * si, h))?;
    let a_gs = p.step_alloc(if gu_dt == TensorDType::Nvfp4G16 { 8 } else { 0 })?;
    let (mut gu_quant, mut gu_gs) = (WeightQuant::default(), DevSlice::null());
    if p.is_upload() {
        let sh_gu = load_fused_gate_up(loader, &sh_g, &sh_u, fallback, fp8)?;
        (gu_quant, _) = p.packed_at(gu_w, gu_s, &sh_gu)?;
        if gu_dt == TensorDType::Nvfp4G16 {
            p.need_nvfp4_seq = true;
            gu_gs = p.upload_alloc(a_gs, cast_slice(&sh_gu.gate_up_global_scales()))?;
        }
    }
    let dn = p.linear_probed("mlp.shared_expert.down_proj", fallback, h, si)?;
    let has_sgw = loader.has(&p.key("mlp.shared_expert_gate.weight"));
    let gate_w = p.f16_if(has_sgw, "mlp.shared_expert_gate.weight", h)?;
    Ok(Some(SharedExpertWeights {
        gu_quant,
        gu_w,
        gu_s,
        gu_gs,
        dn,
        gate_w,
    }))
}

#[derive(Clone, Copy)]
struct ConcatPlan {
    concat: bool,
    off: (usize, usize),
    sep: (DevSlice, DevSlice),
}

impl ConcatPlan {
    const EMPTY: Self = Self {
        concat: false,
        off: (0, 0),
        sep: (DevSlice::null(), DevSlice::null()),
    };

    fn resolve(self, base_w: DevSlice, base_s: DevSlice) -> (DevSlice, DevSlice) {
        if self.concat {
            (
                base_w.offset_bytes(self.off.0),
                base_s.offset_bytes(self.off.1),
            )
        } else {
            self.sep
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
    if allow_concat && qkv_dt == TensorDType::W4A16G128 && dt == qkv_dt {
        let off = (*cw, *cs);
        *cw += q.qweight_bytes(rows, h);
        *cs += q.scale_bytes(rows, h);
        Ok(ConcatPlan {
            concat: true,
            off,
            sep: (DevSlice::null(), DevSlice::null()),
        })
    } else {
        Ok(ConcatPlan {
            concat: false,
            off: (0, 0),
            sep: (
                p.alloc_slice(q.qweight_bytes(rows, h))?,
                p.alloc_slice(q.scale_bytes(rows, h))?,
            ),
        })
    }
}

fn load_qsa_branch(
    p: &mut WeightPass<'_>,
    u: &LayerUploadCtx<'_>,
    qsa_idx: usize,
) -> Result<QsaLayerDeviceWeights, EngineError> {
    let loader = p.loader()?;
    let (cfg, fp8, fallback) = (&u.manifest.config, u.manifest.fp8_block_size, u.fallback);
    let (h, hd) = (cfg.hidden_size as usize, cfg.head_dim as usize);
    let q_dim = (cfg.num_attention_heads as usize) * hd;
    let qkv_dim = q_dim + 2 * (cfg.num_key_value_heads as usize) * hd;
    let (qp, kp, vp) = (
        p.key("self_attn.q_proj").into_owned(),
        p.key("self_attn.k_proj").into_owned(),
        p.key("self_attn.v_proj").into_owned(),
    );

    let qkv_dt = probe_qkv_dtype(loader, &qp, &kp, &vp, fallback);
    let qkv_q = WeightQuant::from_tensor_dtype(qkv_dt)?;
    let (mut cw, mut cs) = (
        qkv_q.qweight_bytes(qkv_dim, h),
        qkv_q.scale_bytes(qkv_dim, h),
    );
    let has_gate = cfg.attn_gate_type != xedeek_core::AttnGateType::None;
    let gate_plan = if has_gate {
        plan_qsa_aux_proj(
            p,
            &qp,
            (q_dim, h),
            (qkv_dt, fallback, true),
            (&mut cw, &mut cs),
        )?
    } else {
        ConcatPlan::EMPTY
    };
    let idx_p = p.key("self_attn.indexer.index_qk_proj").into_owned();
    let has_idx = cfg.qsa_indexer_heads > 0 && has_proj(loader, &idx_p);
    let idx_plan = if has_idx {
        let rows = ((cfg.qsa_indexer_heads + 1) * cfg.qsa_indexer_head_dim) as usize;
        plan_qsa_aux_proj(
            p,
            &idx_p,
            (rows, h),
            (qkv_dt, fallback, !has_gate || gate_plan.concat),
            (&mut cw, &mut cs),
        )?
    } else {
        ConcatPlan::EMPTY
    };

    let (qkv_w, qkv_s) = (p.alloc_slice(cw)?, p.alloc_slice(cs)?);
    let mut out = QsaLayerDeviceWeights {
        qsa_idx,
        qkv_w,
        qkv_s,
        gate_concat: gate_plan.concat,
        idx_concat: idx_plan.concat,
        ..QsaLayerDeviceWeights::default()
    };
    if p.is_upload() {
        let (qkv_p, gate_p) = if has_gate {
            let (qo, g) = load_deinterleaved_q_gate(
                loader,
                &qp,
                cfg.num_attention_heads as usize,
                hd,
                fallback,
                fp8,
            )?;
            let (kl, vl) = (
                load_linear(loader, &kp, fallback, fp8)?,
                load_linear(loader, &vp, fallback, fp8)?,
            );
            (concat_packed_linears(&[qo, kl, vl])?, Some(g))
        } else {
            (load_fused_qkv(loader, &qp, &kp, &vp, fallback, fp8)?, None)
        };
        (out.qkv_quant, _) = p.packed_at(qkv_w, qkv_s, &qkv_p)?;
        out.qkv_gs = qkv_p.qkv_global_scales();
        p.need_qkv_planar |=
            out.qkv_quant == WeightQuant::Nvfp4G16 && !qkv_scales_equal(out.qkv_gs);
        if let Some(gp) = gate_p {
            (out.gate_w, out.gate_s) = gate_plan.resolve(qkv_w, qkv_s);
            (out.gate_quant, out.gate_gs) = p.packed_at(out.gate_w, out.gate_s, &gp)?;
        }
    }
    if has_idx {
        if p.is_upload() {
            let ip = load_linear(loader, &idx_p, fallback, fp8)?;
            (out.idx_qk_w, out.idx_qk_s) = idx_plan.resolve(qkv_w, qkv_s);
            (out.idx_qk_quant, out.idx_qk_gs) = p.packed_at(out.idx_qk_w, out.idx_qk_s, &ip)?;
        }
        let (ihd, ih) = (
            cfg.qsa_indexer_head_dim as usize,
            cfg.qsa_indexer_heads as usize,
        );
        out.idx_q_norm = p.norm("self_attn.indexer.q_layernorm.weight", true, ihd)?;
        out.idx_k_norm = p.norm("self_attn.indexer.k_layernorm.weight", true, ihd)?;
        out.idx_wt = p.slice(&vec![1.0f32; ih])?;
    }
    let (qn_k, kn_k) = ("self_attn.q_norm.weight", "self_attn.k_norm.weight");
    out.q_norm = p.norm_if(loader.has(&p.key(qn_k)), qn_k, true, hd)?;
    out.k_norm = p.norm_if(loader.has(&p.key(kn_k)), kn_k, true, hd)?;
    out.o_proj = p.linear_probed("self_attn.o_proj", fallback, h, q_dim)?;
    Ok(out)
}

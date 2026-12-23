//! Unified declarative two-pass layer reservation and direct HuggingFace Safetensors streaming
//! into GPU VRAM + owned host cold expert banks.

use std::path::Path;

use bytemuck::cast_slice;
use xedeek_core::TensorDType;
use xedeek_hf::{
    concat_packed_linears, load_conv1d_tap_major_f32, load_deinterleaved_q_gate,
    load_fused_gate_up, load_fused_qkv, load_linear, load_moe_experts_layer, probe_gate_up_dtype,
    probe_linear_dtype, probe_qkv_dtype, HfDirManifest, HfDynamicHcMeta, SafetensorsLoader,
};
use xedeek_l0::L0Context;

use crate::arena_upload::WeightPass;
use crate::causal_target::{qkv_scales_equal, upload_f32_arena, ExpertByteLens};
use crate::flash_next::loader::experts::{
    cold_experts_from_banks, seed_layer_hot_order, HotUploadBufs, PersistedHotOrder,
};
use crate::flash_next::loader::ple::load_dhc_pass;
use crate::flash_next::model_types::{
    DevSlice, DynamicHcDeviceWeights, GdnLayerDeviceWeights, GlobalScale, HcLayerWeights,
    LayerDeviceWeights, QsaLayerDeviceWeights, RoutedExperts, SharedExpertWeights,
    TokenMixerDeviceWeights,
};
use crate::flash_next::moe_exec::HotExpertSlices;
use crate::flash_next::prep::dhc::DEFAULT_HC_PARAMS;
use crate::linear_dispatch::WeightQuant;
use crate::policy::ExpertResidencyTracker;
use crate::EngineError;

fn has_proj(l: &SafetensorsLoader, p: &str) -> bool {
    l.has(&format!("{p}.weight"))
        || l.has(&format!("{p}.qweight"))
        || l.has(&format!("{p}.weight_packed"))
}

pub(crate) struct LayerUploadCtx<'a> {
    pub(crate) fallback: TensorDType,
    pub(crate) manifest: &'a HfDirManifest,
    pub(crate) ctx: &'a L0Context,
    pub(crate) kidx: &'a [DevSlice],
    pub(crate) caps: &'a [u32],
    pub(crate) lens: ExpertByteLens,
    pub(crate) nvfp4: (bool, bool),
    pub(crate) gdn: (DevSlice, usize, DevSlice, usize),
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

/// Declarative two-pass reserve & HF stream upload for all `flash_next` layers.
pub(crate) fn load_all_layers_pass(
    p: &mut WeightPass<'_>,
    u: &LayerUploadCtx<'_>,
    residency: &mut ExpertResidencyTracker,
) -> Result<UploadedLayers, EngineError> {
    let loader = p.loader()?;
    let (cfg, fp8, fallback) = (&u.manifest.config, u.manifest.fp8_block_size, u.fallback);
    let (nl, h, num_e, moe_i) = (
        cfg.num_hidden_layers as usize,
        cfg.hidden_size as usize,
        cfg.num_experts as usize,
        cfg.moe_intermediate_size as usize,
    );
    let max_hot_b = (u.caps.iter().copied().max().unwrap_or(0) as usize) * u.lens.total_bytes();
    let mut hot_bufs = if p.is_upload() {
        HotUploadBufs::new(u.ctx, max_hot_b)?
    } else {
        None
    };

    let default_hc: &[u8] = cast_slice(&DEFAULT_HC_PARAMS);
    let mut slots = Vec::with_capacity(nl * num_e);
    let (mut layers, mut expert_banks, mut gu_gs, mut dn_gs) = (
        Vec::with_capacity(nl),
        Vec::with_capacity(nl),
        Vec::with_capacity(nl),
        Vec::with_capacity(nl),
    );
    let (mut gdn_seq, mut qsa_seq) = (0usize, 0usize);

    for (l, &cap) in u.caps.iter().enumerate() {
        let (lcap, lp) = (cap as usize, format!("{}{l}", u.manifest.layer_prefix));
        let is_gdn = cfg.is_gdn_layer(l as u32);
        let attn_dhc_m = u.manifest.layer_dhc.get(l).copied().flatten();
        let mlp_dhc_m = u
            .manifest
            .layer_mlp_dhc
            .get(l)
            .copied()
            .flatten()
            .or(attn_dhc_m);

        let (attn_hc, mlp_hc, mixer, shared_expert, router_w, router_bias, rw, rb) = p
            .with_prefix(&lp, |p| {
                let attn_norm_elems = if attn_dhc_m.is_some() { 4 * h } else { h };
                let mlp_norm_elems = if mlp_dhc_m.is_some() { 4 * h } else { h };
                let ak = if attn_dhc_m.is_some() {
                    "attn_hyper_connection.hc_norm.weight"
                } else {
                    "input_layernorm.weight"
                };
                let mk = if mlp_dhc_m.is_some() {
                    "mlp_hyper_connection.hc_norm.weight"
                } else {
                    "post_attention_layernorm.weight"
                };
                let attn_norm = p.norm(ak, true, attn_norm_elems)?;
                let mlp_norm = p.norm(mk, true, mlp_norm_elems)?;
                let mut load_hc = |rel: &str,
                                   norm: DevSlice,
                                   dm: Option<HfDynamicHcMeta>|
                 -> Result<HcLayerWeights, EngineError> {
                    let hc = if dm.is_some() {
                        p.alloc_slice(96)?
                    } else {
                        p.bytes(default_hc)?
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
                };
                let attn_hc = load_hc("attn_hyper_connection", attn_norm, attn_dhc_m)?;
                let mlp_hc = load_hc("mlp_hyper_connection", mlp_norm, mlp_dhc_m)?;

                let mixer = if is_gdn {
                    let gdn_idx = gdn_seq;
                    gdn_seq += 1;
                    TokenMixerDeviceWeights::Gdn(load_gdn_branch(p, u, gdn_idx)?)
                } else {
                    let qsa_idx = qsa_seq;
                    qsa_seq += 1;
                    TokenMixerDeviceWeights::Qsa(load_qsa_branch(p, u, l, qsa_idx)?)
                };

                let shared_expert = load_shared_expert_pass(p, cfg, fp8, fallback)?;

                let (router_w, rw) = p.f16_and_keep("mlp.gate.weight", num_e * h)?;
                let has_rb = loader.has(&p.key("mlp.gate.e_score_correction_bias"));
                let (router_bias, rb) =
                    p.f32_and_keep_if(has_rb, "mlp.gate.e_score_correction_bias", num_e)?;
                Ok((
                    attn_hc,
                    mlp_hc,
                    mixer,
                    shared_expert,
                    router_w,
                    router_bias,
                    rw,
                    rb,
                ))
            })?;

        let hs = [
            p.alloc_slice(lcap * u.lens.gu_qw)?,
            p.alloc_slice(lcap * u.lens.gu_sc)?,
            p.alloc_slice(lcap * u.lens.dn_qw)?,
            p.alloc_slice(lcap * u.lens.dn_sc)?,
        ];
        let mut hot_experts = HotExpertSlices {
            gu_qw: hs[0],
            gu_sc: hs[1],
            gu_gs: DevSlice::null(),
            dn_qw: hs[2],
            dn_sc: hs[3],
            dn_gs: DevSlice::null(),
        };
        let indirect = u.indirect && lcap < num_e;
        let addr_table = p.step_alloc(if indirect { 4 * num_e * 8 } else { 0 })?;
        let a_gu_gs = p.step_alloc(if lcap > 0 && u.nvfp4.0 { lcap * 8 } else { 0 })?;
        let a_dn_gs = p.step_alloc(if lcap > 0 && u.nvfp4.1 { lcap * 4 } else { 0 })?;

        if p.is_upload() {
            seed_layer_hot_order(
                residency,
                l,
                num_e,
                h,
                &rw,
                rb.as_deref(),
                u.persisted_hot_order,
            )?;
            drop((rw, rb));
            let (lp_pfx, mq) = (u.manifest.layer_prefix.as_str(), u.manifest.moe_quant);
            let (gu_b, dn_b) = load_moe_experts_layer(loader, lp_pfx, l, num_e, moe_i, h, mq, fp8)?;
            let (cold, gu_gs_v, dn_gs_v) = cold_experts_from_banks(gu_b, dn_b, u.cold_spill)?;
            if lcap > 0 {
                let owners = &residency.slot_owner(l as u32)?[..lcap];
                if u.nvfp4.0 {
                    let gs: Vec<f32> = owners
                        .iter()
                        .flat_map(|&e| [gu_gs_v[2 * e as usize], gu_gs_v[2 * e as usize + 1]])
                        .collect();
                    p.upload_with(|arena, list, ring| {
                        let d = DevSlice::from_alloc(arena, a_gu_gs)?;
                        upload_f32_arena(arena, list, ring, d, &gs)?;
                        hot_experts.gu_gs = d;
                        Ok(())
                    })?;
                }
                if u.nvfp4.1 {
                    let gs: Vec<f32> = owners.iter().map(|&e| dn_gs_v[e as usize]).collect();
                    p.upload_with(|arena, list, ring| {
                        let d = DevSlice::from_alloc(arena, a_dn_gs)?;
                        upload_f32_arena(arena, list, ring, d, &gs)?;
                        hot_experts.dn_gs = d;
                        Ok(())
                    })?;
                }
                if let Some(hb) = hot_bufs.as_mut() {
                    p.upload_with(|arena, list, _| {
                        hb.upload_layer(l, owners, &cold, u.lens, hs, arena, list)
                    })?;
                }
            }
            gu_gs.push(gu_gs_v);
            dn_gs.push(dn_gs_v);
            for eid in 0..num_e {
                slots.push(residency.slot_of(l as u32, eid as u32)?);
            }
            if indirect {
                let row = &mut slots[l * num_e..];
                let hot = hot_experts;
                let (cold, planes) =
                    super::experts::map_cold_slots(u.ctx, &cold, row, hot, u.lens, lcap)?;
                let table = p.upload_alloc(addr_table, cast_slice(&planes))?;
                [
                    hot_experts.gu_qw,
                    hot_experts.gu_sc,
                    hot_experts.dn_qw,
                    hot_experts.dn_sc,
                ] = std::array::from_fn(|plane| table.offset_bytes(plane * num_e * 8));
                expert_banks.push(RoutedExperts::Direct { hot, cold });
            } else {
                expert_banks.push(RoutedExperts::Hybrid(cold));
            }
        }
        layers.push(LayerDeviceWeights {
            attn_hc,
            mlp_hc,
            mixer,
            shared_expert,
            router_w,
            router_bias,
            hot_experts,
        });
    }

    if p.is_upload() {
        p.upload_with(|_, list, _| {
            list.synchronize()?;
            Ok(())
        })?;
        drop(hot_bufs);
    }
    Ok(UploadedLayers {
        layers,
        expert_banks,
        slots,
        gu_gs,
        dn_gs,
    })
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
    let mut gu_quant = WeightQuant::default();
    let mut gu_gs = DevSlice::null();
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

fn load_gdn_branch(
    p: &mut WeightPass<'_>,
    u: &LayerUploadCtx<'_>,
    gdn_idx: usize,
) -> Result<GdnLayerDeviceWeights, EngineError> {
    let loader = p.loader()?;
    let (cfg, fallback) = (&u.manifest.config, u.fallback);
    let h = cfg.hidden_size as usize;
    let (qd, vd) = (cfg.gdn_qkv_dim() as usize, cfg.gdn_v_dim() as usize);
    let (vh, hd, ck) = (
        cfg.gdn_num_v_heads as usize,
        cfg.gdn_head_dim as usize,
        cfg.gdn_conv_k as usize,
    );
    let conv_state = u.gdn.0.offset_bytes(gdn_idx * u.gdn.1);
    let rec_state = u.gdn.2.offset_bytes(gdn_idx * u.gdn.3);

    let qkv_k = p.key("linear_attn.in_proj_qkv").into_owned();
    let z_k = p.key("linear_attn.in_proj_z").into_owned();
    let qq = WeightQuant::from_tensor_dtype(probe_linear_dtype(loader, &qkv_k, fallback))?;
    let (qw, qs) = (qq.qweight_bytes(qd, h), qq.scale_bytes(qd, h));
    let (has_z, zw, zs) = if has_proj(loader, &z_k) {
        let zq = WeightQuant::from_tensor_dtype(probe_linear_dtype(loader, &z_k, fallback))?;
        (true, zq.qweight_bytes(vd, h), zq.scale_bytes(vd, h))
    } else {
        (false, 0, 0)
    };
    let qkv_w = p.alloc_slice(qw + zw)?;
    let qkv_s = p.alloc_slice(qs + zs)?;
    let mut qkv_quant = WeightQuant::default();
    let mut qkv_gs = GlobalScale::default();
    let mut z_quant = WeightQuant::default();
    let mut z_w = DevSlice::null();
    let mut z_s = DevSlice::null();
    let mut z_gs = GlobalScale::default();
    if p.is_upload() {
        let qp = load_linear(loader, &qkv_k, fallback, p.fp8_block())?;
        let (q, gs) = p.packed_at(qkv_w, qkv_s, &qp)?;
        (qkv_quant, qkv_gs) = (q, GlobalScale(gs));
        if has_z {
            let zp = load_linear(loader, &z_k, fallback, p.fp8_block())?;
            (z_w, z_s) = (qkv_w.offset_bytes(qw), qkv_s.offset_bytes(qs));
            let (q, gs) = p.packed_at(z_w, z_s, &zp)?;
            (z_quant, z_gs) = (q, GlobalScale(gs));
        }
    }
    let a_w = p.f16("linear_attn.in_proj_a.weight", vh * h)?;
    let b_w = p.f16("linear_attn.in_proj_b.weight", vh * h)?;
    let conv_k = p.key("linear_attn.conv1d.weight").into_owned();
    let conv_w = p.custom_f32s(
        ck * qd,
        || Ok(load_conv1d_tap_major_f32(loader, &conv_k)?.2),
    )?;
    let a_log = p.f32("linear_attn.A_log", vh)?;
    let dt_bias = p.f32("linear_attn.dt_bias", vh)?;
    // `linear_attn.norm.weight` is unshifted in Qwen3.8/Qwen4 (no +1.0 offset).
    let norm_w = p.norm("linear_attn.norm.weight", false, hd)?;
    let out = p.linear_probed("linear_attn.out_proj", fallback, h, vd)?;
    Ok(GdnLayerDeviceWeights {
        gdn_idx,
        qkv_quant,
        qkv_w,
        qkv_s,
        qkv_gs,
        z_quant,
        z_w,
        z_s,
        z_gs,
        a_w,
        b_w,
        conv_w,
        a_log,
        dt_bias,
        norm_w,
        out,
        conv_state,
        rec_state,
    })
}

fn load_qsa_branch(
    p: &mut WeightPass<'_>,
    u: &LayerUploadCtx<'_>,
    l: usize,
    qsa_idx: usize,
) -> Result<QsaLayerDeviceWeights, EngineError> {
    let loader = p.loader()?;
    let (cfg, fp8, fallback) = (&u.manifest.config, u.manifest.fp8_block_size, u.fallback);
    let h = cfg.hidden_size as usize;
    let q_dim = (cfg.num_attention_heads * cfg.head_dim) as usize;
    let qkv_dim = q_dim + 2 * ((cfg.num_key_value_heads * cfg.head_dim) as usize);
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
    let (gate_concat, gate_off, gate_sep) = if has_gate {
        let dt = probe_linear_dtype(loader, &qp, fallback);
        let q = WeightQuant::from_tensor_dtype(dt)?;
        if qkv_dt == TensorDType::W4A16G128 && dt == qkv_dt {
            let off = (cw, cs);
            (cw, cs) = (cw + q.qweight_bytes(q_dim, h), cs + q.scale_bytes(q_dim, h));
            (true, off, (DevSlice::null(), DevSlice::null()))
        } else {
            let s = (
                p.alloc_slice(q.qweight_bytes(q_dim, h))?,
                p.alloc_slice(q.scale_bytes(q_dim, h))?,
            );
            (false, (0, 0), s)
        }
    } else {
        (false, (0, 0), (DevSlice::null(), DevSlice::null()))
    };

    let idx_p = p.key("self_attn.indexer.index_qk_proj").into_owned();
    let has_idx = cfg.qsa_indexer_heads > 0 && has_proj(loader, &idx_p);
    let (idx_concat, idx_off, idx_sep) = if has_idx {
        let (ihd, ih) = (
            cfg.qsa_indexer_head_dim as usize,
            cfg.qsa_indexer_heads as usize,
        );
        let rows = (ih + 1) * ihd;
        let dt = probe_linear_dtype(loader, &idx_p, fallback);
        let q = WeightQuant::from_tensor_dtype(dt)?;
        if qkv_dt == TensorDType::W4A16G128 && (!has_gate || gate_concat) && dt == qkv_dt {
            let off = (cw, cs);
            (cw, cs) = (cw + q.qweight_bytes(rows, h), cs + q.scale_bytes(rows, h));
            (true, off, (DevSlice::null(), DevSlice::null()))
        } else {
            let s = (
                p.alloc_slice(q.qweight_bytes(rows, h))?,
                p.alloc_slice(q.scale_bytes(rows, h))?,
            );
            (false, (0, 0), s)
        }
    } else {
        (false, (0, 0), (DevSlice::null(), DevSlice::null()))
    };

    let qkv_w = p.alloc_slice(cw)?;
    let qkv_s = p.alloc_slice(cs)?;
    let mut qkv_quant = WeightQuant::default();
    let mut qkv_gs = [GlobalScale::default(); 3];
    let mut gate_quant = WeightQuant::default();
    let mut gate_w = DevSlice::null();
    let mut gate_s = DevSlice::null();
    let mut gate_gs = GlobalScale::default();

    if p.is_upload() {
        let (qkv_p, gate_p) = if has_gate {
            let (nh, hd) = (cfg.num_attention_heads as usize, cfg.head_dim as usize);
            let (qo, g) = load_deinterleaved_q_gate(loader, &qp, nh, hd, fallback, fp8)?;
            let (kl, vl) = (
                load_linear(loader, &kp, fallback, p.fp8_block())?,
                load_linear(loader, &vp, fallback, p.fp8_block())?,
            );
            (concat_packed_linears(&[qo, kl, vl])?, Some(g))
        } else {
            (load_fused_qkv(loader, &qp, &kp, &vp, fallback, fp8)?, None)
        };
        (qkv_quant, _) = p.packed_at(qkv_w, qkv_s, &qkv_p)?;
        let qkv_gs_raw = qkv_p.qkv_global_scales();
        qkv_gs = qkv_gs_raw.map(GlobalScale);
        p.need_qkv_planar |= qkv_quant == WeightQuant::Nvfp4G16 && !qkv_scales_equal(qkv_gs_raw);
        if let Some(gp) = gate_p {
            (gate_w, gate_s) = if gate_concat {
                (
                    qkv_w.offset_bytes(gate_off.0),
                    qkv_s.offset_bytes(gate_off.1),
                )
            } else {
                gate_sep
            };
            let (q, g) = p.packed_at(gate_w, gate_s, &gp)?;
            (gate_quant, gate_gs) = (q, GlobalScale(g));
        }
    }

    let mut idx_qk_quant = WeightQuant::default();
    let mut idx_qk_w = DevSlice::null();
    let mut idx_qk_s = DevSlice::null();
    let mut idx_qk_gs = GlobalScale::default();
    let mut idx_q_norm = DevSlice::null();
    let mut idx_k_norm = DevSlice::null();
    let mut idx_wt = DevSlice::null();
    if has_idx {
        let (ihd, ih) = (
            cfg.qsa_indexer_head_dim as usize,
            cfg.qsa_indexer_heads as usize,
        );
        if p.is_upload() {
            let ip = load_linear(loader, &idx_p, fallback, p.fp8_block())?;
            (idx_qk_w, idx_qk_s) = if idx_concat {
                (qkv_w.offset_bytes(idx_off.0), qkv_s.offset_bytes(idx_off.1))
            } else {
                idx_sep
            };
            let (q, g) = p.packed_at(idx_qk_w, idx_qk_s, &ip)?;
            (idx_qk_quant, idx_qk_gs) = (q, GlobalScale(g));
        }
        idx_q_norm = p.norm("self_attn.indexer.q_layernorm.weight", true, ihd)?;
        idx_k_norm = p.norm("self_attn.indexer.k_layernorm.weight", true, ihd)?;
        idx_wt = p.slice(&vec![1.0f32; ih])?;
    }
    let hd = cfg.head_dim as usize;
    let q_norm = p.norm_if(
        loader.has(&p.key("self_attn.q_norm.weight")),
        "self_attn.q_norm.weight",
        true,
        hd,
    )?;
    let k_norm = p.norm_if(
        loader.has(&p.key("self_attn.k_norm.weight")),
        "self_attn.k_norm.weight",
        true,
        hd,
    )?;
    let o_proj = p.linear_probed("self_attn.o_proj", fallback, h, q_dim)?;
    Ok(QsaLayerDeviceWeights {
        qsa_idx,
        qkv_quant,
        qkv_w,
        qkv_s,
        qkv_gs,
        gate_concat,
        idx_concat,
        gate_quant,
        gate_w,
        gate_s,
        gate_gs,
        q_norm,
        k_norm,
        o_proj,
        idx_qk_quant,
        idx_qk_w,
        idx_qk_s,
        idx_qk_gs,
        idx_q_norm,
        idx_k_norm,
        idx_wt,
        k_idx_cache: u.kidx[l],
    })
}

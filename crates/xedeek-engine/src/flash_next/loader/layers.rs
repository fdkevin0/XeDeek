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
    cold_experts_from_banks, seed_layer_hot_order, HotLayerUpload, HotUploadBufs, PersistedHotOrder,
};
use crate::flash_next::loader::ple::load_dhc_pass;
use crate::flash_next::model_types::{
    DevSlice, DynamicHcDeviceWeights, GdnLayerDeviceWeights, GlobalScale, HcLayerWeights,
    LayerDeviceWeights, QsaLayerDeviceWeights, RoutedExperts, SharedExpertWeights,
    TokenMixerDeviceWeights,
};
use crate::flash_next::moe_exec::HotExpertSlices;
use crate::flash_next::prep::dhc::DEFAULT_HC_PARAMS;
use crate::linear_dispatch::{LinearWeight, WeightQuant};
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

struct LayerBackboneLoaded {
    attn_hc: HcLayerWeights,
    mlp_hc: HcLayerWeights,
    mixer: TokenMixerDeviceWeights,
    shared_expert: Option<SharedExpertWeights>,
    router_w: DevSlice,
    router_bias: DevSlice,
    rw: Vec<u8>,
    rb: Option<Vec<f32>>,
}

fn load_layer_backbone(
    p: &mut WeightPass<'_>,
    u: &LayerUploadCtx<'_>,
    l: usize,
    seq: &mut (usize, usize),
) -> Result<LayerBackboneLoaded, EngineError> {
    let loader = p.loader()?;
    let (cfg, fp8, fallback) = (&u.manifest.config, u.manifest.fp8_block_size, u.fallback);
    let (h, num_e) = (cfg.hidden_size as usize, cfg.num_experts as usize);
    let lp = format!("{}{l}", u.manifest.layer_prefix);
    let is_gdn = cfg.is_gdn_layer(l as u32);
    let attn_dhc_m = u.manifest.layer_dhc.get(l).copied().flatten();
    let mlp_dhc_m = u
        .manifest
        .layer_mlp_dhc
        .get(l)
        .copied()
        .flatten()
        .or(attn_dhc_m);
    let default_hc: &[u8] = cast_slice(&DEFAULT_HC_PARAMS);

    p.with_prefix(&lp, |p| {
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
        let mut load_hc =
            |rel: &str, norm: DevSlice, dm: Option<HfDynamicHcMeta>| -> Result<_, EngineError> {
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
            let gdn_idx = seq.0;
            seq.0 += 1;
            TokenMixerDeviceWeights::Gdn(load_gdn_branch(p, u, gdn_idx)?)
        } else {
            let qsa_idx = seq.1;
            seq.1 += 1;
            TokenMixerDeviceWeights::Qsa(load_qsa_branch(p, u, l, qsa_idx)?)
        };
        let shared_expert = load_shared_expert_pass(p, cfg, fp8, fallback)?;
        let (router_w, rw) = p.f16_and_keep("mlp.gate.weight", num_e * h)?;
        let has_rb = loader.has(&p.key("mlp.gate.e_score_correction_bias"));
        let (router_bias, rb) =
            p.f32_and_keep_if(has_rb, "mlp.gate.e_score_correction_bias", num_e)?;
        Ok(LayerBackboneLoaded {
            attn_hc,
            mlp_hc,
            mixer,
            shared_expert,
            router_w,
            router_bias,
            rw,
            rb,
        })
    })
}

struct LayerExpertUploadState<'a> {
    residency: &'a mut ExpertResidencyTracker,
    hot_bufs: &'a mut Option<HotUploadBufs>,
    slots: &'a mut Vec<i16>,
    expert_banks: &'a mut Vec<RoutedExperts>,
    gu_gs: &'a mut Vec<Vec<f32>>,
    dn_gs: &'a mut Vec<Vec<f32>>,
}

fn upload_hot_nvfp4_scales(
    p: &mut WeightPass<'_>,
    owners: &[u32],
    nvfp4: (bool, bool),
    gs_allocs: (xedeek_l0::ArenaAlloc, xedeek_l0::ArenaAlloc),
    (gu_gs_v, dn_gs_v): (&[f32], &[f32]),
    hot_experts: &mut HotExpertSlices,
) -> Result<(), EngineError> {
    if nvfp4.0 {
        let gs: Vec<f32> = owners
            .iter()
            .flat_map(|&e| [gu_gs_v[2 * e as usize], gu_gs_v[2 * e as usize + 1]])
            .collect();
        p.upload_with(|arena, list, ring| {
            let d = DevSlice::from_alloc(arena, gs_allocs.0)?;
            upload_f32_arena(arena, list, ring, d, &gs)?;
            hot_experts.gu_gs = d;
            Ok(())
        })?;
    }
    if nvfp4.1 {
        let gs: Vec<f32> = owners.iter().map(|&e| dn_gs_v[e as usize]).collect();
        p.upload_with(|arena, list, ring| {
            let d = DevSlice::from_alloc(arena, gs_allocs.1)?;
            upload_f32_arena(arena, list, ring, d, &gs)?;
            hot_experts.dn_gs = d;
            Ok(())
        })?;
    }
    Ok(())
}

fn load_layer_experts(
    p: &mut WeightPass<'_>,
    u: &LayerUploadCtx<'_>,
    l: usize,
    lcap: usize,
    router: (&[u8], Option<&[f32]>),
    st: &mut LayerExpertUploadState<'_>,
) -> Result<HotExpertSlices, EngineError> {
    let loader = p.loader()?;
    let (cfg, fp8) = (&u.manifest.config, u.manifest.fp8_block_size);
    let (h, num_e, moe_i) = (
        cfg.hidden_size as usize,
        cfg.num_experts as usize,
        cfg.moe_intermediate_size as usize,
    );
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
    if !p.is_upload() {
        return Ok(hot_experts);
    }

    seed_layer_hot_order(
        st.residency,
        l,
        num_e,
        h,
        router.0,
        router.1,
        u.persisted_hot_order,
    )?;
    let (lp_pfx, mq) = (u.manifest.layer_prefix.as_str(), u.manifest.moe_quant);
    let (gu_b, dn_b) = load_moe_experts_layer(loader, lp_pfx, l, num_e, moe_i, h, mq, fp8)?;
    let (cold, gu_gs_v, dn_gs_v) = cold_experts_from_banks(gu_b, dn_b, u.cold_spill)?;
    if lcap > 0 {
        let owners = &st.residency.slot_owner(l as u32)?[..lcap];
        upload_hot_nvfp4_scales(
            p,
            owners,
            u.nvfp4,
            (a_gu_gs, a_dn_gs),
            (&gu_gs_v, &dn_gs_v),
            &mut hot_experts,
        )?;
        if let Some(hb) = st.hot_bufs.as_mut() {
            p.upload_with(|arena, list, _| {
                hb.upload_layer(
                    &HotLayerUpload {
                        layer: l,
                        owners,
                        cold: &cold,
                        lens: u.lens,
                        hot: hs,
                    },
                    arena,
                    list,
                )
            })?;
        }
    }
    st.gu_gs.push(gu_gs_v);
    st.dn_gs.push(dn_gs_v);
    for eid in 0..num_e {
        st.slots.push(st.residency.slot_of(l as u32, eid as u32)?);
    }
    if indirect {
        let row = &mut st.slots[l * num_e..];
        let hot = hot_experts;
        let (cold, planes) = super::experts::map_cold_slots(u.ctx, &cold, row, &hot, u.lens, lcap)?;
        let table = p.upload_alloc(addr_table, cast_slice(&planes))?;
        [
            hot_experts.gu_qw,
            hot_experts.gu_sc,
            hot_experts.dn_qw,
            hot_experts.dn_sc,
        ] = std::array::from_fn(|plane| table.offset_bytes(plane * num_e * 8));
        st.expert_banks.push(RoutedExperts::Direct { hot, cold });
    } else {
        st.expert_banks.push(RoutedExperts::Hybrid(cold));
    }
    Ok(hot_experts)
}

/// Declarative two-pass reserve & HF stream upload for all `flash_next` layers.
pub(crate) fn load_all_layers_pass(
    p: &mut WeightPass<'_>,
    u: &LayerUploadCtx<'_>,
    residency: &mut ExpertResidencyTracker,
) -> Result<UploadedLayers, EngineError> {
    let cfg = &u.manifest.config;
    let (nl, num_e) = (cfg.num_hidden_layers as usize, cfg.num_experts as usize);
    let max_hot_b = (u.caps.iter().copied().max().unwrap_or(0) as usize) * u.lens.total_bytes();
    let mut hot_bufs = if p.is_upload() {
        HotUploadBufs::new(u.ctx, max_hot_b)?
    } else {
        None
    };

    let mut slots = Vec::with_capacity(nl * num_e);
    let (mut layers, mut expert_banks, mut gu_gs, mut dn_gs) = (
        Vec::with_capacity(nl),
        Vec::with_capacity(nl),
        Vec::with_capacity(nl),
        Vec::with_capacity(nl),
    );
    let mut seq = (0usize, 0usize);

    for (l, &cap) in u.caps.iter().enumerate() {
        let bb = load_layer_backbone(p, u, l, &mut seq)?;
        let mut st = LayerExpertUploadState {
            residency,
            hot_bufs: &mut hot_bufs,
            slots: &mut slots,
            expert_banks: &mut expert_banks,
            gu_gs: &mut gu_gs,
            dn_gs: &mut dn_gs,
        };
        let hot_experts =
            load_layer_experts(p, u, l, cap as usize, (&bb.rw, bb.rb.as_deref()), &mut st)?;
        layers.push(LayerDeviceWeights {
            attn_hc: bb.attn_hc,
            mlp_hc: bb.mlp_hc,
            mixer: bb.mixer,
            shared_expert: bb.shared_expert,
            router_w: bb.router_w,
            router_bias: bb.router_bias,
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
    let mut qkv = LinearWeight::default();
    let mut z = None;
    if p.is_upload() {
        let qp = load_linear(loader, &qkv_k, fallback, p.fp8_block())?;
        let (quant, global_scale) = p.packed_at(qkv_w, qkv_s, &qp)?;
        qkv = LinearWeight {
            quant,
            w: qkv_w,
            s: qkv_s,
            global_scale,
            out_features: qd as i32,
            in_features: h as i32,
        };
        if has_z {
            let zp = load_linear(loader, &z_k, fallback, p.fp8_block())?;
            let (zw_s, zs_s) = (qkv_w.offset_bytes(qw), qkv_s.offset_bytes(qs));
            let (quant, global_scale) = p.packed_at(zw_s, zs_s, &zp)?;
            z = Some(LinearWeight {
                quant,
                w: zw_s,
                s: zs_s,
                global_scale,
                out_features: vd as i32,
                in_features: h as i32,
            });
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
        qkv,
        z,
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

#[derive(Clone, Copy)]
struct ConcatPlan {
    concat: bool,
    off: (usize, usize),
    sep: (DevSlice, DevSlice),
}

impl ConcatPlan {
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
        let sep = (
            p.alloc_slice(q.qweight_bytes(rows, h))?,
            p.alloc_slice(q.scale_bytes(rows, h))?,
        );
        Ok(ConcatPlan {
            concat: false,
            off: (0, 0),
            sep,
        })
    }
}

struct QsaIndexerLoaded {
    quant: WeightQuant,
    w: DevSlice,
    s: DevSlice,
    gs: GlobalScale,
    q_norm: DevSlice,
    k_norm: DevSlice,
    wt: DevSlice,
}

fn load_qsa_indexer_branch(
    p: &mut WeightPass<'_>,
    u: &LayerUploadCtx<'_>,
    idx_p: &str,
    plan: ConcatPlan,
    (qkv_w, qkv_s): (DevSlice, DevSlice),
) -> Result<QsaIndexerLoaded, EngineError> {
    let cfg = &u.manifest.config;
    let (ihd, ih) = (
        cfg.qsa_indexer_head_dim as usize,
        cfg.qsa_indexer_heads as usize,
    );
    let (mut quant, mut w, mut s, mut gs) = (
        WeightQuant::default(),
        DevSlice::null(),
        DevSlice::null(),
        GlobalScale::default(),
    );
    if p.is_upload() {
        let ip = load_linear(p.loader()?, idx_p, u.fallback, p.fp8_block())?;
        (w, s) = plan.resolve(qkv_w, qkv_s);
        let (q, g) = p.packed_at(w, s, &ip)?;
        (quant, gs) = (q, GlobalScale(g));
    }
    Ok(QsaIndexerLoaded {
        quant,
        w,
        s,
        gs,
        q_norm: p.norm("self_attn.indexer.q_layernorm.weight", true, ihd)?,
        k_norm: p.norm("self_attn.indexer.k_layernorm.weight", true, ihd)?,
        wt: p.slice(&vec![1.0f32; ih])?,
    })
}

struct QsaQkvGateUploaded {
    qkv_quant: WeightQuant,
    qkv_gs: [GlobalScale; 3],
    gate_quant: WeightQuant,
    gate_w: DevSlice,
    gate_s: DevSlice,
    gate_gs: GlobalScale,
}

fn upload_qsa_qkv_and_gate(
    p: &mut WeightPass<'_>,
    u: &LayerUploadCtx<'_>,
    keys: (&str, &str, &str),
    has_gate: bool,
    gate_plan: ConcatPlan,
    (qkv_w, qkv_s): (DevSlice, DevSlice),
) -> Result<QsaQkvGateUploaded, EngineError> {
    let mut out = QsaQkvGateUploaded {
        qkv_quant: WeightQuant::default(),
        qkv_gs: [GlobalScale::default(); 3],
        gate_quant: WeightQuant::default(),
        gate_w: DevSlice::null(),
        gate_s: DevSlice::null(),
        gate_gs: GlobalScale::default(),
    };
    if !p.is_upload() {
        return Ok(out);
    }
    let loader = p.loader()?;
    let (cfg, fp8, fallback) = (&u.manifest.config, u.manifest.fp8_block_size, u.fallback);
    let (qp, kp, vp) = keys;
    let (qkv_p, gate_p) = if has_gate {
        let (nh, hd) = (cfg.num_attention_heads as usize, cfg.head_dim as usize);
        let (qo, g) = load_deinterleaved_q_gate(loader, qp, nh, hd, fallback, fp8)?;
        let (kl, vl) = (
            load_linear(loader, kp, fallback, p.fp8_block())?,
            load_linear(loader, vp, fallback, p.fp8_block())?,
        );
        (concat_packed_linears(&[qo, kl, vl])?, Some(g))
    } else {
        (load_fused_qkv(loader, qp, kp, vp, fallback, fp8)?, None)
    };
    (out.qkv_quant, _) = p.packed_at(qkv_w, qkv_s, &qkv_p)?;
    let qkv_gs_raw = qkv_p.qkv_global_scales();
    out.qkv_gs = qkv_gs_raw.map(GlobalScale);
    p.need_qkv_planar |= out.qkv_quant == WeightQuant::Nvfp4G16 && !qkv_scales_equal(qkv_gs_raw);
    if let Some(gp) = gate_p {
        (out.gate_w, out.gate_s) = gate_plan.resolve(qkv_w, qkv_s);
        let (q, g) = p.packed_at(out.gate_w, out.gate_s, &gp)?;
        (out.gate_quant, out.gate_gs) = (q, GlobalScale(g));
    }
    Ok(out)
}

fn load_qsa_branch(
    p: &mut WeightPass<'_>,
    u: &LayerUploadCtx<'_>,
    l: usize,
    qsa_idx: usize,
) -> Result<QsaLayerDeviceWeights, EngineError> {
    let loader = p.loader()?;
    let (cfg, fallback) = (&u.manifest.config, u.fallback);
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
    let empty_plan = ConcatPlan {
        concat: false,
        off: (0, 0),
        sep: (DevSlice::null(), DevSlice::null()),
    };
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
        empty_plan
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
        empty_plan
    };

    let (qkv_w, qkv_s) = (p.alloc_slice(cw)?, p.alloc_slice(cs)?);
    let qg = upload_qsa_qkv_and_gate(p, u, (&qp, &kp, &vp), has_gate, gate_plan, (qkv_w, qkv_s))?;
    let idx = if has_idx {
        load_qsa_indexer_branch(p, u, &idx_p, idx_plan, (qkv_w, qkv_s))?
    } else {
        QsaIndexerLoaded {
            quant: WeightQuant::default(),
            w: DevSlice::null(),
            s: DevSlice::null(),
            gs: GlobalScale::default(),
            q_norm: DevSlice::null(),
            k_norm: DevSlice::null(),
            wt: DevSlice::null(),
        }
    };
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
        qkv_quant: qg.qkv_quant,
        qkv_w,
        qkv_s,
        qkv_gs: qg.qkv_gs,
        gate_concat: gate_plan.concat,
        idx_concat: idx_plan.concat,
        gate_quant: qg.gate_quant,
        gate_w: qg.gate_w,
        gate_s: qg.gate_s,
        gate_gs: qg.gate_gs,
        q_norm,
        k_norm,
        o_proj,
        idx_qk_quant: idx.quant,
        idx_qk_w: idx.w,
        idx_qk_s: idx.s,
        idx_qk_gs: idx.gs,
        idx_q_norm: idx.q_norm,
        idx_k_norm: idx.k_norm,
        idx_wt: idx.wt,
        k_idx_cache: u.kidx[l],
    })
}

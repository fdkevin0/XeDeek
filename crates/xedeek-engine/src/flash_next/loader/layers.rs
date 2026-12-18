//! Pass-1 metadata-only layer reservation and Pass-2 direct HuggingFace Safetensors
//! streaming into GPU VRAM + owned host cold expert banks.

use std::path::Path;

use bytemuck::cast_slice;
use xedeek_core::TensorDType;
use xedeek_hf::{
    concat_packed_linears, load_conv1d_tap_major_f32, load_deinterleaved_q_gate,
    load_fused_gate_up, load_fused_qkv, load_moe_experts_layer, load_tensor_f16_bytes,
    probe_gate_up_dtype, probe_linear_dtype, probe_qkv_dtype, HfDirManifest, SafetensorsLoader,
};
use xedeek_l0::{ArenaAlloc, DeviceArena, ImmediateList, L0Context};

use crate::causal_target::{
    qkv_scales_equal, upload_f32_arena, ExpertByteLens, UploadStagingRing, ZERO_ALLOC,
};
use crate::flash_next::loader::experts::{
    cold_experts_from_banks, seed_layer_hot_order, HotUploadBufs, PersistedHotOrder,
};
use crate::flash_next::loader::ple::{
    reserve_dhc, reserve_if, reserve_many, slices_from, ArenaUploader, DhcAllocs, LinearAlloc,
};
use crate::flash_next::model_types::{
    DevSlice, DynamicHcDeviceWeights, HostLayerColdExperts, LayerDeviceWeights,
};
use crate::flash_next::prep::dhc::DEFAULT_HC_PARAMS;
use crate::lm_head::WeightQuant;
use crate::policy::ExpertResidencyTracker;
use crate::EngineError;

enum SubLinear {
    Concat(usize, usize),
    Sep(LinearAlloc),
}

impl SubLinear {
    const fn is_concat(&self) -> bool {
        matches!(self, Self::Concat(..))
    }
    fn resolve(
        &self,
        a: &DeviceArena,
        bw: DevSlice,
        bs: DevSlice,
    ) -> Result<(DevSlice, DevSlice), EngineError> {
        Ok(match *self {
            Self::Concat(wo, so) => (bw.offset_bytes(wo), bs.offset_bytes(so)),
            Self::Sep(l) => (DevSlice::from_alloc(a, l.w)?, DevSlice::from_alloc(a, l.s)?),
        })
    }
}

enum AttnReserve {
    Gdn(
        LinearAlloc,
        (usize, usize),
        bool,
        [ArenaAlloc; 6],
        LinearAlloc,
    ),
    Qsa(
        LinearAlloc,
        Option<SubLinear>,
        Option<(SubLinear, [ArenaAlloc; 3])>,
        [ArenaAlloc; 2],
        LinearAlloc,
    ),
}

pub(crate) struct LayerReserve {
    norms_hc: [ArenaAlloc; 4],
    dhc: Option<(DhcAllocs, DhcAllocs)>,
    attn: AttnReserve,
    shared: Option<(LinearAlloc, ArenaAlloc, LinearAlloc, ArenaAlloc)>,
    router: [ArenaAlloc; 2],
    hot: Option<([ArenaAlloc; 4], ArenaAlloc, ArenaAlloc)>,
}

fn has_proj(l: &SafetensorsLoader, p: &str) -> bool {
    l.has(&format!("{p}.weight"))
        || l.has(&format!("{p}.qweight"))
        || l.has(&format!("{p}.weight_packed"))
}

pub(crate) fn reserve_all_layers(
    a: &mut DeviceArena,
    manifest: &HfDirManifest,
    loader: &SafetensorsLoader,
    caps: &[u32],
    lens: ExpertByteLens,
    nvfp4: (bool, bool),
) -> Result<Vec<LayerReserve>, EngineError> {
    let (cfg, w4) = (&manifest.config, TensorDType::W4A16G128);
    let (h, num_e) = (cfg.hidden_size as usize, cfg.num_experts as usize);
    let mut out = Vec::with_capacity(caps.len());
    for (l, &cap) in caps.iter().enumerate() {
        let (lcap, lp) = (cap as usize, format!("{}{l}", manifest.layer_prefix));
        let k = |rel: &str| format!("{lp}.{rel}");
        let attn_dhc_m = manifest.layer_dhc.get(l).copied().flatten();
        let mlp_dhc_m = manifest
            .layer_mlp_dhc
            .get(l)
            .copied()
            .flatten()
            .or(attn_dhc_m);
        let nb = if attn_dhc_m.is_some() { 4 * h } else { h } * 4;
        let norms_hc = reserve_many(a, [nb, nb, 96, 96])?;
        let dhc = match (attn_dhc_m, mlp_dhc_m) {
            (Some(am), Some(mm)) => Some((reserve_dhc(a, am, h)?, reserve_dhc(a, mm, h)?)),
            _ => None,
        };

        let probe_q = |p: &str| WeightQuant::from_tensor_dtype(probe_linear_dtype(loader, p, w4));
        let attn = if cfg.is_gdn_layer(l as u32) {
            let (qd, vd) = (cfg.gdn_qkv_dim() as usize, cfg.gdn_v_dim() as usize);
            let (vh, hd, ck) = (
                cfg.gdn_num_v_heads as usize,
                cfg.gdn_head_dim as usize,
                cfg.gdn_conv_k as usize,
            );
            let qq = probe_q(&k("linear_attn.in_proj_qkv"))?;
            let (qw, qs) = (qq.qweight_bytes(qd, h), qq.scale_bytes(qd, h));
            let zp = k("linear_attn.in_proj_z");
            let (has_z, zw, zs) = if has_proj(loader, &zp) {
                let zq = probe_q(&zp)?;
                (true, zq.qweight_bytes(vd, h), zq.scale_bytes(vd, h))
            } else {
                (false, 0, 0)
            };
            let qkv = LinearAlloc {
                w: a.reserve(qw + zw)?,
                s: a.reserve(qs + zs)?,
            };
            let (v2, c4, v4, h4) = (vh * h * 2, ck * qd * 4, vh * 4, hd * 4);
            let vecs = reserve_many(a, [v2, v2, c4, v4, v4, h4])?;
            let out_p = LinearAlloc::probe(a, loader, &k("linear_attn.out_proj"), h, vd)?;
            AttnReserve::Gdn(qkv, (qw, qs), has_z, vecs, out_p)
        } else {
            let q_dim = (cfg.num_attention_heads * cfg.head_dim) as usize;
            let qkv_dim = q_dim + 2 * ((cfg.num_key_value_heads * cfg.head_dim) as usize);
            let (qp, kp, vp) = (
                k("self_attn.q_proj"),
                k("self_attn.k_proj"),
                k("self_attn.v_proj"),
            );
            let qkv_dt = probe_qkv_dtype(loader, &qp, &kp, &vp, w4);
            let qkv_q = WeightQuant::from_tensor_dtype(qkv_dt)?;
            let (mut cw, mut cs) = (
                qkv_q.qweight_bytes(qkv_dim, h),
                qkv_q.scale_bytes(qkv_dim, h),
            );
            let mut res_sub =
                |p: &str, rows: usize, allow: bool| -> Result<SubLinear, EngineError> {
                    let dt = probe_linear_dtype(loader, p, w4);
                    let q = WeightQuant::from_tensor_dtype(dt)?;
                    Ok(if allow && dt == qkv_dt {
                        let s = SubLinear::Concat(cw, cs);
                        (cw, cs) = (cw + q.qweight_bytes(rows, h), cs + q.scale_bytes(rows, h));
                        s
                    } else {
                        SubLinear::Sep(LinearAlloc::reserve(a, q, rows, h)?)
                    })
                };
            let gate = if cfg.attn_gate_type == xedeek_core::AttnGateType::None {
                None
            } else {
                Some(res_sub(&qp, q_dim, qkv_dt == w4)?)
            };
            let idx_p = k("self_attn.indexer.index_qk_proj");
            let idx = if cfg.qsa_indexer_heads > 0 && has_proj(loader, &idx_p) {
                let (ihd, ih) = (
                    cfg.qsa_indexer_head_dim as usize,
                    cfg.qsa_indexer_heads as usize,
                );
                let allow = qkv_dt == w4 && gate.as_ref().is_none_or(SubLinear::is_concat);
                let qk = res_sub(&idx_p, (ih + 1) * ihd, allow)?;
                Some((qk, reserve_many(a, [ihd * 4, ihd * 4, ih * 4])?))
            } else {
                None
            };
            let (hd4, qkv) = (
                (cfg.head_dim as usize) * 4,
                LinearAlloc {
                    w: a.reserve(cw)?,
                    s: a.reserve(cs)?,
                },
            );
            let (hq, hk) = (
                loader.has(&k("self_attn.q_norm.weight")),
                loader.has(&k("self_attn.k_norm.weight")),
            );
            let qk_n = [reserve_if(a, hq, hd4)?, reserve_if(a, hk, hd4)?];
            let o_p = LinearAlloc::probe(a, loader, &k("self_attn.o_proj"), h, q_dim)?;
            AttnReserve::Qsa(qkv, gate, idx, qk_n, o_p)
        };

        let (sh_g, sh_u) = (
            k("mlp.shared_expert.gate_proj"),
            k("mlp.shared_expert.up_proj"),
        );
        let shared = if has_proj(loader, &sh_g) && has_proj(loader, &sh_u) {
            let si = cfg.shared_inter.max(128) as usize;
            let gu_dt = probe_gate_up_dtype(loader, &sh_g, &sh_u, w4);
            let gu = LinearAlloc::reserve(a, WeightQuant::from_tensor_dtype(gu_dt)?, 2 * si, h)?;
            let gu_gs = reserve_if(a, gu_dt == TensorDType::Nvfp4G16, 8)?;
            let dn = LinearAlloc::probe(a, loader, &k("mlp.shared_expert.down_proj"), h, si)?;
            let gw = reserve_if(a, loader.has(&k("mlp.shared_expert_gate.weight")), h * 2)?;
            Some((gu, gu_gs, dn, gw))
        } else {
            None
        };

        let hrb = loader.has(&k("mlp.gate.e_score_correction_bias"));
        let router = [a.reserve(num_e * h * 2)?, reserve_if(a, hrb, num_e * 4)?];
        let hot = if lcap > 0 {
            let (gq, gs, dq, ds) = (
                lcap * lens.gu_qw,
                lcap * lens.gu_sc,
                lcap * lens.dn_qw,
                lcap * lens.dn_sc,
            );
            let hs = reserve_many(a, [gq, gs, dq, ds])?;
            Some((
                hs,
                reserve_if(a, nvfp4.0, lcap * 8)?,
                reserve_if(a, nvfp4.1, lcap * 4)?,
            ))
        } else {
            None
        };
        out.push(LayerReserve {
            norms_hc,
            dhc,
            attn,
            shared,
            router,
            hot,
        });
    }
    Ok(out)
}

pub(crate) struct LayerUploadCtx<'a> {
    pub(crate) manifest: &'a HfDirManifest,
    pub(crate) ctx: &'a L0Context,
    pub(crate) lr: &'a [LayerReserve],
    pub(crate) kidx: &'a [DevSlice],
    pub(crate) caps: &'a [u32],
    pub(crate) lens: ExpertByteLens,
    pub(crate) gdn: (DevSlice, usize, DevSlice, usize),
    pub(crate) persisted_hot_order: Option<&'a PersistedHotOrder>,
    pub(crate) cold_spill: Option<&'a Path>,
}

pub(crate) struct UploadedLayers {
    pub(crate) layers: Vec<LayerDeviceWeights>,
    pub(crate) host_layers: Vec<HostLayerColdExperts>,
    pub(crate) gu_gs: Vec<Vec<f32>>,
    pub(crate) dn_gs: Vec<Vec<f32>>,
    pub(crate) need_qkv_planar: bool,
    pub(crate) need_nvfp4_seq: bool,
}

/// Streams per-layer weights from HuggingFace Safetensors directly into GPU VRAM and owned
/// host cold expert banks, dropping transient per-layer buffers immediately after upload.
pub(crate) fn upload_all_layers(
    loader: &SafetensorsLoader,
    u: &LayerUploadCtx<'_>,
    weight_arena: &mut DeviceArena,
    list: &mut ImmediateList,
    ring: &mut UploadStagingRing,
    residency: &mut ExpertResidencyTracker,
) -> Result<UploadedLayers, EngineError> {
    let (cfg, fp8, w4) = (
        &u.manifest.config,
        u.manifest.fp8_block_size,
        TensorDType::W4A16G128,
    );
    let (nl, h, num_e, moe_i) = (
        cfg.num_hidden_layers as usize,
        cfg.hidden_size as usize,
        cfg.num_experts as usize,
        cfg.moe_intermediate_size as usize,
    );
    let max_hot_b = (u.caps.iter().copied().max().unwrap_or(0) as usize)
        * (u.lens.gu_qw + u.lens.gu_sc + u.lens.dn_qw + u.lens.dn_sc);
    let mut hot_bufs = HotUploadBufs::new(u.ctx, max_hot_b)?;

    let default_hc: &[u8] = cast_slice(&DEFAULT_HC_PARAMS);
    let (mut layers, mut host_layers, mut gu_gs, mut dn_gs) = (
        Vec::with_capacity(nl),
        Vec::with_capacity(nl),
        Vec::with_capacity(nl),
        Vec::with_capacity(nl),
    );
    let (mut need_qkv_planar, mut need_nvfp4_seq, mut gdn_seq, mut qsa_seq) =
        (false, false, 0i32, 0i32);

    for (l, r) in u.lr.iter().enumerate() {
        let lp = format!("{}{l}", u.manifest.layer_prefix);
        let mut dl = LayerDeviceWeights {
            is_gdn: matches!(r.attn, AttnReserve::Gdn(..)),
            ..Default::default()
        };

        {
            let mut up = ArenaUploader {
                arena: weight_arena,
                list,
                ring,
                loader,
                fp8,
                prefix: &lp,
            };
            let (ak, mk) = if r.dhc.is_some() {
                (
                    "attn_hyper_connection.hc_norm.weight",
                    "mlp_hyper_connection.hc_norm.weight",
                )
            } else {
                ("input_layernorm.weight", "post_attention_layernorm.weight")
            };
            dl.attn_norm = up.norm(ak, true, r.norms_hc[0])?;
            dl.mlp_norm = up.norm(mk, true, r.norms_hc[1])?;
            let mut load_hc =
                |rel: &str, da: Option<&DhcAllocs>, hc_a, norm| -> Result<_, EngineError> {
                    let hc = DevSlice::from_alloc(up.arena, hc_a)?;
                    let dhc = if let Some(d) = da {
                        up.dhc(rel, d, norm, h)?
                    } else {
                        up.bytes(hc_a, default_hc)?;
                        DynamicHcDeviceWeights::default()
                    };
                    Ok((hc, hc.offset_bytes(16), hc.offset_bytes(32), dhc))
                };
            let (ad, md) = r
                .dhc
                .as_ref()
                .map_or((None, None), |(a, m)| (Some(a), Some(m)));
            (dl.attn_hc_pre, dl.attn_hc_post, dl.attn_hc_res, dl.attn_dhc) =
                load_hc("attn_hyper_connection", ad, r.norms_hc[2], dl.attn_norm)?;
            (dl.mlp_hc_pre, dl.mlp_hc_post, dl.mlp_hc_res, dl.mlp_dhc) =
                load_hc("mlp_hyper_connection", md, r.norms_hc[3], dl.mlp_norm)?;

            match &r.attn {
                AttnReserve::Gdn(qkv, qkv_b, has_z, vecs, out) => {
                    (dl.gdn_idx, gdn_seq) = (gdn_seq, gdn_seq + 1);
                    let gi = dl.gdn_idx as usize;
                    dl.gdn_conv_state = u.gdn.0.offset_bytes(gi * u.gdn.1);
                    dl.gdn_rec_state = u.gdn.2.offset_bytes(gi * u.gdn.3);
                    [dl.gdn_qkv_w, dl.gdn_qkv_s] = slices_from(up.arena, [qkv.w, qkv.s])?;
                    let qp = up.load_lin("linear_attn.in_proj_qkv")?;
                    (dl.gdn_qkv_quant, dl.gdn_qkv_gs) =
                        up.packed_at(dl.gdn_qkv_w, dl.gdn_qkv_s, &qp)?;
                    if *has_z {
                        let zp = up.load_lin("linear_attn.in_proj_z")?;
                        (dl.gdn_z_w, dl.gdn_z_s) = (
                            dl.gdn_qkv_w.offset_bytes(qkv_b.0),
                            dl.gdn_qkv_s.offset_bytes(qkv_b.1),
                        );
                        (dl.gdn_z_quant, dl.gdn_z_gs) =
                            up.packed_at(dl.gdn_z_w, dl.gdn_z_s, &zp)?;
                    }
                    dl.gdn_a_w = up.f16("linear_attn.in_proj_a.weight", vecs[0])?;
                    dl.gdn_b_w = up.f16("linear_attn.in_proj_b.weight", vecs[1])?;
                    let conv =
                        load_conv1d_tap_major_f32(loader, &up.key("linear_attn.conv1d.weight"))?.2;
                    dl.gdn_conv_w = up.f32s(vecs[2], &conv)?;
                    dl.gdn_a_log = up.f32("linear_attn.A_log", vecs[3])?;
                    dl.gdn_dt_bias = up.f32("linear_attn.dt_bias", vecs[4])?;
                    // `linear_attn.norm.weight` is unshifted in Qwen3.8/Qwen4 (no +1.0 offset).
                    dl.gdn_norm_w = up.norm("linear_attn.norm.weight", false, vecs[5])?;
                    dl.gdn_out = up.linear(*out, "linear_attn.out_proj")?;
                }
                AttnReserve::Qsa(qkv, gate, idx, [q_norm, k_norm], o_proj) => {
                    (dl.qsa_idx, qsa_seq) = (qsa_seq, qsa_seq + 1);
                    dl.qsa_gate_concat = gate.as_ref().is_some_and(SubLinear::is_concat);
                    dl.qsa_idx_concat = idx.as_ref().is_some_and(|i| i.0.is_concat());
                    [dl.qkv_w, dl.qkv_s] = slices_from(up.arena, [qkv.w, qkv.s])?;
                    let (qp, kp, vp) = (
                        up.key("self_attn.q_proj"),
                        up.key("self_attn.k_proj"),
                        up.key("self_attn.v_proj"),
                    );
                    let (qkv_p, gate_p) = if gate.is_some() {
                        let (nh, hd) = (cfg.num_attention_heads as usize, cfg.head_dim as usize);
                        let (qo, g) = load_deinterleaved_q_gate(loader, &qp, nh, hd, w4, fp8)?;
                        let (kl, vl) = (
                            up.load_lin("self_attn.k_proj")?,
                            up.load_lin("self_attn.v_proj")?,
                        );
                        (concat_packed_linears(&[qo, kl, vl])?, Some(g))
                    } else {
                        (load_fused_qkv(loader, &qp, &kp, &vp, w4, fp8)?, None)
                    };
                    (dl.qkv_quant, _) = up.packed_at(dl.qkv_w, dl.qkv_s, &qkv_p)?;
                    dl.qkv_gs = qkv_p.qkv_global_scales();
                    need_qkv_planar |=
                        dl.qkv_quant == WeightQuant::Nvfp4G16 && !qkv_scales_equal(dl.qkv_gs);
                    if let (Some(gs), Some(gp)) = (gate.as_ref(), gate_p) {
                        (dl.gate_w, dl.gate_s) = gs.resolve(up.arena, dl.qkv_w, dl.qkv_s)?;
                        (dl.gate_quant, dl.gate_gs) = up.packed_at(dl.gate_w, dl.gate_s, &gp)?;
                    }
                    if let Some((qk, [qn, kn, wt])) = idx.as_ref() {
                        let ip = up.load_lin("self_attn.indexer.index_qk_proj")?;
                        (dl.idx_qk_w, dl.idx_qk_s) = qk.resolve(up.arena, dl.qkv_w, dl.qkv_s)?;
                        (dl.idx_qk_quant, dl.idx_qk_gs) =
                            up.packed_at(dl.idx_qk_w, dl.idx_qk_s, &ip)?;
                        dl.idx_q_norm =
                            up.norm("self_attn.indexer.q_layernorm.weight", true, *qn)?;
                        dl.idx_k_norm =
                            up.norm("self_attn.indexer.k_layernorm.weight", true, *kn)?;
                        dl.idx_wt = up.f32s(*wt, &vec![1.0f32; cfg.qsa_indexer_heads as usize])?;
                    }
                    dl.q_norm = up.norm("self_attn.q_norm.weight", true, *q_norm)?;
                    dl.k_norm = up.norm("self_attn.k_norm.weight", true, *k_norm)?;
                    dl.o_proj = up.linear(*o_proj, "self_attn.o_proj")?;
                    dl.qsa_k_idx_cache = u.kidx[l];
                }
            }

            if let Some((gu, gu_gs, dn, gate_w)) = r.shared {
                let (gp, up_p) = (
                    up.key("mlp.shared_expert.gate_proj"),
                    up.key("mlp.shared_expert.up_proj"),
                );
                let sh_gu = load_fused_gate_up(loader, &gp, &up_p, w4, fp8)?;
                [dl.shared_gu_w, dl.shared_gu_s] = slices_from(up.arena, [gu.w, gu.s])?;
                (dl.shared_gu_quant, _) = up.packed_at(dl.shared_gu_w, dl.shared_gu_s, &sh_gu)?;
                if gu_gs != ZERO_ALLOC {
                    need_nvfp4_seq = true;
                    dl.shared_gu_gs = up.f32s(gu_gs, &sh_gu.gate_up_global_scales())?;
                }
                dl.shared_dn = up.linear(dn, "mlp.shared_expert.down_proj")?;
                dl.shared_gate_w = up.f16("mlp.shared_expert_gate.weight", gate_w)?;
            }

            let rw = load_tensor_f16_bytes(loader, &up.key("mlp.gate.weight"))?.1;
            dl.router_w = up.bytes(r.router[0], &rw)?;
            let rb = if r.router[1] == ZERO_ALLOC {
                None
            } else {
                let v = loader
                    .load_f32(&up.key("mlp.gate.e_score_correction_bias"))?
                    .1;
                dl.router_bias = up.f32s(r.router[1], &v)?;
                Some(v)
            };
            let rb_b = rb.as_deref().map(cast_slice::<f32, u8>);
            seed_layer_hot_order(residency, l, num_e, h, &rw, rb_b, u.persisted_hot_order)?;
        }

        let (lp_pfx, mq) = (u.manifest.layer_prefix.as_str(), u.manifest.moe_quant);
        let (gu_b, dn_b) = load_moe_experts_layer(loader, lp_pfx, l, num_e, moe_i, h, mq, fp8)?;
        let (cold, gu_gs_v, dn_gs_v) = cold_experts_from_banks(gu_b, dn_b, u.cold_spill)?;
        let lcap = u.caps[l] as usize;
        if let Some((ha, gu_a, dn_a)) = r.hot {
            let hs = slices_from(weight_arena, ha)?;
            [dl.hot_gu_qw, dl.hot_gu_sc, dl.hot_dn_qw, dl.hot_dn_sc] = hs;
            let owners = &residency.slot_owner(l as u32)?[..lcap];
            let mut up_gs = |alloc, gs: Vec<f32>| -> Result<DevSlice, EngineError> {
                let d = DevSlice::from_alloc(weight_arena, alloc)?;
                upload_f32_arena(weight_arena, list, ring, d, &gs)?;
                Ok(d)
            };
            if gu_a != ZERO_ALLOC {
                let gs = owners
                    .iter()
                    .flat_map(|&e| [gu_gs_v[2 * e as usize], gu_gs_v[2 * e as usize + 1]])
                    .collect();
                dl.hot_gu_gs = up_gs(gu_a, gs)?;
            }
            if dn_a != ZERO_ALLOC {
                dl.hot_dn_gs = up_gs(dn_a, owners.iter().map(|&e| dn_gs_v[e as usize]).collect())?;
            }
            if let Some(hb) = hot_bufs.as_mut() {
                hb.upload_layer(l, owners, &cold, u.lens, hs, weight_arena, list)?;
            }
        }
        gu_gs.push(gu_gs_v);
        dn_gs.push(dn_gs_v);
        host_layers.push(cold);
        layers.push(dl);
    }

    list.synchronize()?;
    drop(hot_bufs);
    Ok(UploadedLayers {
        layers,
        host_layers,
        gu_gs,
        dn_gs,
        need_qkv_planar,
        need_nvfp4_seq,
    })
}

//! Per-layer direct HuggingFace Safetensors weight loading, GPU arena upload,
//! hot expert double-buffering, and owned cold expert storage.

use std::path::Path;

use crate::policy::ExpertResidencyTracker;
use bytemuck::cast_slice;
use xedeek_core::TensorDType;
use xedeek_hf::{
    concat_packed_linears, load_conv1d_tap_major_f32, load_deinterleaved_q_gate, load_dynamic_hc,
    load_fused_gate_up, load_fused_qkv, load_linear, load_moe_experts_layer, load_norm_f32,
    load_tensor_f16_bytes, HfDirManifest, SafetensorsLoader,
};
use xedeek_l0::{ArenaAlloc, DeviceArena, EventPool, ImmediateList, L0Context, PinnedHostBuffer};

use crate::causal_target::{
    qkv_scales_equal, upload_bytes_arena, upload_f32_arena, UploadStagingRing,
};
use crate::flash_next::loader::experts::{
    cold_experts_from_banks, seed_layer_hot_order, upload_layer_hot_experts, ExpertByteLens,
    PersistedHotOrder,
};
use crate::flash_next::loader::ple::upload_dhc;
use crate::flash_next::loader::reserve::LayerReserve;
use crate::flash_next::model_types::{DevSlice, HostLayerColdExperts, LayerDeviceWeights};
use crate::flash_next::prep::dhc::DEFAULT_HC_PARAMS;
use crate::lm_head::{upload_packed_linear_arena, WeightQuant};
use crate::EngineError;

/// Parameters passed to [`upload_all_layers`].
pub(crate) struct LayerUploadCtx<'a> {
    pub(crate) manifest: &'a HfDirManifest,
    pub(crate) ctx: &'a L0Context,
    pub(crate) lr: &'a [LayerReserve],
    pub(crate) h_kidx: &'a [Option<ArenaAlloc>],
    pub(crate) layer_hot_caps: &'a [u32],
    pub(crate) lens: ExpertByteLens,
    pub(crate) gu_is_nvfp4: bool,
    pub(crate) dn_is_nvfp4: bool,
    pub(crate) gdn_conv_all: DevSlice,
    pub(crate) gdn_rec_all: DevSlice,
    pub(crate) gdn_conv_layer_b: usize,
    pub(crate) gdn_rec_layer_b: usize,
    pub(crate) persisted_hot_order: Option<&'a PersistedHotOrder>,
    pub(crate) cold_expert_spill_dir: Option<&'a Path>,
}

/// Output bundle returned by [`upload_all_layers`].
pub(crate) struct UploadedLayers {
    pub(crate) layers: Vec<LayerDeviceWeights>,
    pub(crate) host_layers: Vec<HostLayerColdExperts>,
    pub(crate) layer_experts_gu_gs: Vec<Vec<f32>>,
    pub(crate) layer_experts_dn_gs: Vec<Vec<f32>>,
    pub(crate) need_qkv_planar: bool,
    pub(crate) need_nvfp4_seq: bool,
}

/// Streams per-layer weights from HuggingFace Safetensors directly into GPU VRAM and owned
/// host cold expert banks, dropping transient per-layer buffers immediately after upload.
pub(crate) fn upload_all_layers(
    loader: &SafetensorsLoader,
    u: &LayerUploadCtx<'_>,
    weight_arena: &mut DeviceArena,
    state_arena: &DeviceArena,
    list: &mut ImmediateList,
    ring: &mut UploadStagingRing,
    residency: &mut ExpertResidencyTracker,
) -> Result<UploadedLayers, EngineError> {
    let cfg = &u.manifest.config;
    let fp8_block = u.manifest.fp8_block_size;
    let n_layers = cfg.num_hidden_layers as usize;
    let hidden = cfg.hidden_size as usize;
    let num_experts = cfg.num_experts as usize;
    let moe_inter = cfg.moe_intermediate_size as usize;
    let max_hot_cap = u.layer_hot_caps.iter().copied().max().unwrap_or(0) as usize;
    let max_hot_total_b = max_hot_cap * (u.lens.gu_qw + u.lens.gu_sc + u.lens.dn_qw + u.lens.dn_sc);
    let mut hot_stages = (max_hot_total_b > 0)
        .then(|| -> Result<_, EngineError> {
            Ok([
                PinnedHostBuffer::alloc_aligned(u.ctx, max_hot_total_b)?,
                PinnedHostBuffer::alloc_aligned(u.ctx, max_hot_total_b)?,
            ])
        })
        .transpose()?;
    let promo_pool = EventPool::new(u.ctx, 2)?;
    let promo_events = [promo_pool.create_event()?, promo_pool.create_event()?];
    let mut promo_pending = [false, false];

    let default_hc_bytes: &[u8] = cast_slice(&DEFAULT_HC_PARAMS);
    let mut layers = Vec::with_capacity(n_layers);
    let mut host_layers = Vec::with_capacity(n_layers);
    let mut layer_experts_gu_gs = Vec::with_capacity(n_layers);
    let mut layer_experts_dn_gs = Vec::with_capacity(n_layers);
    let (mut need_qkv_planar, mut need_nvfp4_seq) = (false, false);
    let (mut gdn_seq, mut qsa_seq) = (0i32, 0i32);

    for l in 0..n_layers {
        let lp = format!("{}{l}", u.manifest.layer_prefix);
        let r = &u.lr[l];
        let is_gdn = cfg.is_gdn_layer(l as u32);
        let mut dl = LayerDeviceWeights {
            is_gdn,
            ..Default::default()
        };

        dl.attn_norm = DevSlice::from_alloc(weight_arena, r.attn_norm)?;
        dl.mlp_norm = DevSlice::from_alloc(weight_arena, r.mlp_norm)?;
        let (attn_norm_key, mlp_norm_key) = if r.attn_dhc.active {
            (
                format!("{lp}.attn_hyper_connection.hc_norm.weight"),
                format!("{lp}.mlp_hyper_connection.hc_norm.weight"),
            )
        } else {
            (
                format!("{lp}.input_layernorm.weight"),
                format!("{lp}.post_attention_layernorm.weight"),
            )
        };
        let attn_norm_v = load_norm_f32(loader, &attn_norm_key, true)?;
        let mlp_norm_v = load_norm_f32(loader, &mlp_norm_key, true)?;
        upload_f32_arena(weight_arena, list, ring, dl.attn_norm, &attn_norm_v)?;
        upload_f32_arena(weight_arena, list, ring, dl.mlp_norm, &mlp_norm_v)?;

        let ahc = DevSlice::from_alloc(weight_arena, r.attn_hc)?;
        dl.attn_hc_pre = ahc;
        dl.attn_hc_post = ahc.offset_bytes(16);
        dl.attn_hc_res = ahc.offset_bytes(32);
        if r.attn_dhc.active {
            let use_q8 = r.attn_dhc.quant == WeightQuant::Q8G128;
            let packed = load_dynamic_hc(
                loader,
                &format!("{lp}.attn_hyper_connection"),
                use_q8,
                r.attn_dhc.has_inject,
            )?;
            dl.attn_dhc = upload_dhc(
                weight_arena,
                list,
                ring,
                &packed,
                &r.attn_dhc,
                dl.attn_norm,
                hidden,
            )?;
        } else {
            upload_bytes_arena(weight_arena, list, ring, ahc, default_hc_bytes)?;
        }

        let mhc = DevSlice::from_alloc(weight_arena, r.mlp_hc)?;
        dl.mlp_hc_pre = mhc;
        dl.mlp_hc_post = mhc.offset_bytes(16);
        dl.mlp_hc_res = mhc.offset_bytes(32);
        if r.mlp_dhc.active {
            let use_q8 = r.mlp_dhc.quant == WeightQuant::Q8G128;
            let packed = load_dynamic_hc(
                loader,
                &format!("{lp}.mlp_hyper_connection"),
                use_q8,
                r.mlp_dhc.has_inject,
            )?;
            dl.mlp_dhc = upload_dhc(
                weight_arena,
                list,
                ring,
                &packed,
                &r.mlp_dhc,
                dl.mlp_norm,
                hidden,
            )?;
        } else {
            upload_bytes_arena(weight_arena, list, ring, mhc, default_hc_bytes)?;
        }

        if is_gdn {
            dl.gdn_idx = gdn_seq;
            gdn_seq += 1;
            dl.gdn_conv_state = u
                .gdn_conv_all
                .offset_bytes((dl.gdn_idx as usize) * u.gdn_conv_layer_b);
            dl.gdn_rec_state = u
                .gdn_rec_all
                .offset_bytes((dl.gdn_idx as usize) * u.gdn_rec_layer_b);

            dl.gdn_qkv_w = DevSlice::from_alloc(weight_arena, r.gdn_qkv_w)?;
            dl.gdn_qkv_s = DevSlice::from_alloc(weight_arena, r.gdn_qkv_s)?;
            let gdn_qkv = load_linear(
                loader,
                &format!("{lp}.linear_attn.in_proj_qkv"),
                TensorDType::W4A16G128,
                fp8_block,
            )?;
            dl.gdn_qkv_quant = WeightQuant::from_tensor_dtype(gdn_qkv.dtype())?;
            dl.gdn_qkv_gs = gdn_qkv.global_scale();
            upload_bytes_arena(
                weight_arena,
                list,
                ring,
                dl.gdn_qkv_w,
                gdn_qkv.qweight_bytes(),
            )?;
            upload_bytes_arena(
                weight_arena,
                list,
                ring,
                dl.gdn_qkv_s,
                gdn_qkv.scale_bytes(),
            )?;

            if r.gdn_z_w_bytes > 0 {
                let gdn_z = load_linear(
                    loader,
                    &format!("{lp}.linear_attn.in_proj_z"),
                    TensorDType::W4A16G128,
                    fp8_block,
                )?;
                dl.gdn_z_quant = WeightQuant::from_tensor_dtype(gdn_z.dtype())?;
                dl.gdn_z_gs = gdn_z.global_scale();
                dl.gdn_z_w = dl.gdn_qkv_w.offset_bytes(r.gdn_qkv_w_bytes);
                dl.gdn_z_s = dl.gdn_qkv_s.offset_bytes(r.gdn_qkv_s_bytes);
                upload_bytes_arena(weight_arena, list, ring, dl.gdn_z_w, gdn_z.qweight_bytes())?;
                upload_bytes_arena(weight_arena, list, ring, dl.gdn_z_s, gdn_z.scale_bytes())?;
            }

            dl.gdn_a_w = DevSlice::from_alloc(weight_arena, r.gdn_a_w)?;
            dl.gdn_b_w = DevSlice::from_alloc(weight_arena, r.gdn_b_w)?;
            dl.gdn_conv_w = DevSlice::from_alloc(weight_arena, r.gdn_conv_w)?;
            dl.gdn_a_log = DevSlice::from_alloc(weight_arena, r.gdn_a_log)?;
            dl.gdn_dt_bias = DevSlice::from_alloc(weight_arena, r.gdn_dt_bias)?;
            dl.gdn_norm_w = DevSlice::from_alloc(weight_arena, r.gdn_norm_w)?;

            let (_, a_f16) =
                load_tensor_f16_bytes(loader, &format!("{lp}.linear_attn.in_proj_a.weight"))?;
            let (_, b_f16) =
                load_tensor_f16_bytes(loader, &format!("{lp}.linear_attn.in_proj_b.weight"))?;
            let (_, _, conv_tap) =
                load_conv1d_tap_major_f32(loader, &format!("{lp}.linear_attn.conv1d.weight"))?;
            let (_, a_log) = loader.load_f32(&format!("{lp}.linear_attn.A_log"))?;
            let (_, dt_bias) = loader.load_f32(&format!("{lp}.linear_attn.dt_bias"))?;
            // `linear_attn.norm.weight` is unshifted in Qwen3.8/Qwen4 (no +1.0 offset).
            let norm_w = load_norm_f32(loader, &format!("{lp}.linear_attn.norm.weight"), false)?;

            upload_bytes_arena(weight_arena, list, ring, dl.gdn_a_w, &a_f16)?;
            upload_bytes_arena(weight_arena, list, ring, dl.gdn_b_w, &b_f16)?;
            upload_f32_arena(weight_arena, list, ring, dl.gdn_conv_w, &conv_tap)?;
            upload_f32_arena(weight_arena, list, ring, dl.gdn_a_log, &a_log)?;
            upload_f32_arena(weight_arena, list, ring, dl.gdn_dt_bias, &dt_bias)?;
            upload_f32_arena(weight_arena, list, ring, dl.gdn_norm_w, &norm_w)?;

            let out_w = DevSlice::from_alloc(weight_arena, r.gdn_out_w)?;
            let out_s = DevSlice::from_alloc(weight_arena, r.gdn_out_s)?;
            let gdn_out = load_linear(
                loader,
                &format!("{lp}.linear_attn.out_proj"),
                TensorDType::W4A16G128,
                fp8_block,
            )?;
            dl.gdn_out =
                upload_packed_linear_arena(weight_arena, list, ring, &gdn_out, out_w, out_s)?;
        } else {
            dl.qsa_idx = qsa_seq;
            qsa_seq += 1;
            dl.qsa_gate_concat = r.qsa_gate_concat;
            dl.qsa_idx_concat = r.qsa_idx_concat;
            dl.qkv_w = DevSlice::from_alloc(weight_arena, r.qkv_w)?;
            dl.qkv_s = DevSlice::from_alloc(weight_arena, r.qkv_s)?;

            let q_p = format!("{lp}.self_attn.q_proj");
            let k_p = format!("{lp}.self_attn.k_proj");
            let v_p = format!("{lp}.self_attn.v_proj");
            let (qkv_packed, gate_packed) = if r.has_attn_gate {
                let (q_only, gate) = load_deinterleaved_q_gate(
                    loader,
                    &q_p,
                    cfg.num_attention_heads as usize,
                    cfg.head_dim as usize,
                    TensorDType::W4A16G128,
                    fp8_block,
                )?;
                let k_part = load_linear(loader, &k_p, TensorDType::W4A16G128, fp8_block)?;
                let v_part = load_linear(loader, &v_p, TensorDType::W4A16G128, fp8_block)?;
                let qkv = concat_packed_linears(&[q_only, k_part, v_part])?;
                (qkv, Some(gate))
            } else {
                let qkv =
                    load_fused_qkv(loader, &q_p, &k_p, &v_p, TensorDType::W4A16G128, fp8_block)?;
                (qkv, None)
            };

            dl.qkv_quant = WeightQuant::from_tensor_dtype(qkv_packed.dtype())?;
            dl.qkv_gs = qkv_packed.qkv_global_scales();
            if dl.qkv_quant == WeightQuant::Nvfp4G16 && !qkv_scales_equal(dl.qkv_gs) {
                need_qkv_planar = true;
            }
            upload_bytes_arena(
                weight_arena,
                list,
                ring,
                dl.qkv_w,
                qkv_packed.qweight_bytes(),
            )?;
            upload_bytes_arena(weight_arena, list, ring, dl.qkv_s, qkv_packed.scale_bytes())?;

            if let Some(gate) = gate_packed {
                dl.gate_quant = WeightQuant::from_tensor_dtype(gate.dtype())?;
                dl.gate_gs = gate.global_scale();
                dl.gate_w = if r.qsa_gate_concat {
                    dl.qkv_w.offset_bytes(r.qkv_w_bytes)
                } else {
                    DevSlice::from_alloc(weight_arena, r.gate_w)?
                };
                dl.gate_s = if r.qsa_gate_concat {
                    dl.qkv_s.offset_bytes(r.qkv_s_bytes)
                } else {
                    DevSlice::from_alloc(weight_arena, r.gate_s)?
                };
                upload_bytes_arena(weight_arena, list, ring, dl.gate_w, gate.qweight_bytes())?;
                upload_bytes_arena(weight_arena, list, ring, dl.gate_s, gate.scale_bytes())?;
            }

            if r.has_qsa_idx {
                let idx_packed = load_linear(
                    loader,
                    &format!("{lp}.self_attn.indexer.index_qk_proj"),
                    TensorDType::W4A16G128,
                    fp8_block,
                )?;
                dl.idx_qk_quant = WeightQuant::from_tensor_dtype(idx_packed.dtype())?;
                dl.idx_qk_gs = idx_packed.global_scale();
                let pw = r.qkv_w_bytes + usize::from(r.qsa_gate_concat) * r.gate_w_bytes;
                let ps = r.qkv_s_bytes + usize::from(r.qsa_gate_concat) * r.gate_s_bytes;
                dl.idx_qk_w = if r.qsa_idx_concat {
                    dl.qkv_w.offset_bytes(pw)
                } else {
                    DevSlice::from_alloc(weight_arena, r.idx_qk_w)?
                };
                dl.idx_qk_s = if r.qsa_idx_concat {
                    dl.qkv_s.offset_bytes(ps)
                } else {
                    DevSlice::from_alloc(weight_arena, r.idx_qk_s)?
                };
                dl.idx_q_norm = DevSlice::from_alloc(weight_arena, r.idx_q_norm)?;
                dl.idx_k_norm = DevSlice::from_alloc(weight_arena, r.idx_k_norm)?;
                dl.idx_wt = DevSlice::from_alloc(weight_arena, r.idx_wt)?;

                let idx_qn = load_norm_f32(
                    loader,
                    &format!("{lp}.self_attn.indexer.q_layernorm.weight"),
                    true,
                )?;
                let idx_kn = load_norm_f32(
                    loader,
                    &format!("{lp}.self_attn.indexer.k_layernorm.weight"),
                    true,
                )?;
                let idx_wt = vec![1.0f32; cfg.qsa_indexer_heads as usize];
                upload_bytes_arena(
                    weight_arena,
                    list,
                    ring,
                    dl.idx_qk_w,
                    idx_packed.qweight_bytes(),
                )?;
                upload_bytes_arena(
                    weight_arena,
                    list,
                    ring,
                    dl.idx_qk_s,
                    idx_packed.scale_bytes(),
                )?;
                upload_f32_arena(weight_arena, list, ring, dl.idx_q_norm, &idx_qn)?;
                upload_f32_arena(weight_arena, list, ring, dl.idx_k_norm, &idx_kn)?;
                upload_f32_arena(weight_arena, list, ring, dl.idx_wt, &idx_wt)?;
            }

            if r.has_q_norm {
                dl.q_norm = DevSlice::from_alloc(weight_arena, r.q_norm)?;
                let qn = load_norm_f32(loader, &format!("{lp}.self_attn.q_norm.weight"), true)?;
                upload_f32_arena(weight_arena, list, ring, dl.q_norm, &qn)?;
            }
            if r.has_k_norm {
                dl.k_norm = DevSlice::from_alloc(weight_arena, r.k_norm)?;
                let kn = load_norm_f32(loader, &format!("{lp}.self_attn.k_norm.weight"), true)?;
                upload_f32_arena(weight_arena, list, ring, dl.k_norm, &kn)?;
            }

            let o_w = DevSlice::from_alloc(weight_arena, r.o_w)?;
            let o_s = DevSlice::from_alloc(weight_arena, r.o_s)?;
            let o_packed = load_linear(
                loader,
                &format!("{lp}.self_attn.o_proj"),
                TensorDType::W4A16G128,
                fp8_block,
            )?;
            dl.o_proj = upload_packed_linear_arena(weight_arena, list, ring, &o_packed, o_w, o_s)?;
            if let Some(ka) = u.h_kidx[l] {
                dl.qsa_k_idx_cache = DevSlice::from_alloc(state_arena, ka)?;
            }
        }

        if r.has_shared {
            dl.shared_gu_w = DevSlice::from_alloc(weight_arena, r.sh_gu_w)?;
            dl.shared_gu_s = DevSlice::from_alloc(weight_arena, r.sh_gu_s)?;
            let sh_gu = load_fused_gate_up(
                loader,
                &format!("{lp}.mlp.shared_expert.gate_proj"),
                &format!("{lp}.mlp.shared_expert.up_proj"),
                TensorDType::W4A16G128,
                fp8_block,
            )?;
            dl.shared_gu_quant = WeightQuant::from_tensor_dtype(sh_gu.dtype())?;
            upload_bytes_arena(
                weight_arena,
                list,
                ring,
                dl.shared_gu_w,
                sh_gu.qweight_bytes(),
            )?;
            upload_bytes_arena(
                weight_arena,
                list,
                ring,
                dl.shared_gu_s,
                sh_gu.scale_bytes(),
            )?;
            if dl.shared_gu_quant == WeightQuant::Nvfp4G16 {
                need_nvfp4_seq = true;
                dl.shared_gu_gs = DevSlice::from_alloc(weight_arena, r.sh_gu_gs)?;
                let pair = sh_gu.gate_up_global_scales();
                upload_f32_arena(weight_arena, list, ring, dl.shared_gu_gs, &pair)?;
            }

            let sh_dn_w = DevSlice::from_alloc(weight_arena, r.sh_dn_w)?;
            let sh_dn_s = DevSlice::from_alloc(weight_arena, r.sh_dn_s)?;
            let sh_dn = load_linear(
                loader,
                &format!("{lp}.mlp.shared_expert.down_proj"),
                TensorDType::W4A16G128,
                fp8_block,
            )?;
            dl.shared_dn =
                upload_packed_linear_arena(weight_arena, list, ring, &sh_dn, sh_dn_w, sh_dn_s)?;

            if r.has_shared_gate {
                dl.shared_gate_w = DevSlice::from_alloc(weight_arena, r.sh_gate_w)?;
                let (_, sg_f16) =
                    load_tensor_f16_bytes(loader, &format!("{lp}.mlp.shared_expert_gate.weight"))?;
                upload_bytes_arena(weight_arena, list, ring, dl.shared_gate_w, &sg_f16)?;
            }
        }

        dl.router_w = DevSlice::from_alloc(weight_arena, r.router_w)?;
        let (_, rw_bytes) = load_tensor_f16_bytes(loader, &format!("{lp}.mlp.gate.weight"))?;
        upload_bytes_arena(weight_arena, list, ring, dl.router_w, &rw_bytes)?;
        let rb_f32 = if r.has_router_bias {
            dl.router_bias = DevSlice::from_alloc(weight_arena, r.router_bias)?;
            let (_, rb) = loader.load_f32(&format!("{lp}.mlp.gate.e_score_correction_bias"))?;
            upload_f32_arena(weight_arena, list, ring, dl.router_bias, &rb)?;
            Some(rb)
        } else {
            None
        };
        let rb_bytes = rb_f32.as_deref().map(cast_slice::<f32, u8>);
        seed_layer_hot_order(
            residency,
            l,
            num_experts,
            hidden,
            &rw_bytes,
            rb_bytes,
            u.persisted_hot_order,
        )?;

        let (gu_bank, dn_bank) = load_moe_experts_layer(
            loader,
            &u.manifest.layer_prefix,
            l,
            num_experts,
            moe_inter,
            hidden,
            u.manifest.moe_quant,
            fp8_block,
        )?;
        let (cold, gu_gs_vec, dn_gs_vec) =
            cold_experts_from_banks(gu_bank, dn_bank, u.cold_expert_spill_dir)?;
        let lcap = u.layer_hot_caps[l] as usize;
        if lcap > 0 {
            dl.hot_gu_qw = DevSlice::from_alloc(weight_arena, r.hot_gu_qw)?;
            dl.hot_gu_sc = DevSlice::from_alloc(weight_arena, r.hot_gu_sc)?;
            dl.hot_dn_qw = DevSlice::from_alloc(weight_arena, r.hot_dn_qw)?;
            dl.hot_dn_sc = DevSlice::from_alloc(weight_arena, r.hot_dn_sc)?;
            let owners = residency.slot_owner(l as u32)?;
            if u.gu_is_nvfp4 {
                dl.hot_gu_gs = DevSlice::from_alloc(weight_arena, r.hot_gu_gs)?;
                let mut gs_bytes = Vec::with_capacity(lcap * 8);
                for &owner in owners.iter().take(lcap) {
                    let eid = owner as usize;
                    gs_bytes.extend_from_slice(&gu_gs_vec[2 * eid].to_le_bytes());
                    gs_bytes.extend_from_slice(&gu_gs_vec[2 * eid + 1].to_le_bytes());
                }
                upload_bytes_arena(weight_arena, list, ring, dl.hot_gu_gs, &gs_bytes)?;
            }
            if u.dn_is_nvfp4 {
                dl.hot_dn_gs = DevSlice::from_alloc(weight_arena, r.hot_dn_gs)?;
                let mut gs_bytes = Vec::with_capacity(lcap * 4);
                for &owner in owners.iter().take(lcap) {
                    let eid = owner as usize;
                    gs_bytes.extend_from_slice(&dn_gs_vec[eid].to_le_bytes());
                }
                upload_bytes_arena(weight_arena, list, ring, dl.hot_dn_gs, &gs_bytes)?;
            }
            if let Some(stages) = hot_stages.as_mut() {
                upload_layer_hot_experts(
                    l,
                    lcap,
                    owners,
                    &cold,
                    u.lens,
                    [dl.hot_gu_qw, dl.hot_gu_sc, dl.hot_dn_qw, dl.hot_dn_sc],
                    weight_arena,
                    list,
                    stages,
                    &promo_events,
                    &mut promo_pending,
                )?;
            }
        }
        layer_experts_gu_gs.push(gu_gs_vec);
        layer_experts_dn_gs.push(dn_gs_vec);
        host_layers.push(cold);
        layers.push(dl);
    }

    list.synchronize()?;
    drop(hot_stages);
    Ok(UploadedLayers {
        layers,
        host_layers,
        layer_experts_gu_gs,
        layer_experts_dn_gs,
        need_qkv_planar,
        need_nvfp4_seq,
    })
}

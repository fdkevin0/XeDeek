//! Streaming two-pass Safetensors loader for Mistral 5 (`NemoChonk`) with auto-sized
//! native `MXFP4_G32` hot VRAM pool + zero-dequant host RAM cold store.

use std::path::{Path, PathBuf};
use std::time::Instant;

use bytemuck::cast_slice;
use xedeek_core::quant::mxfp4::Mxfp4G32Spec;
use xedeek_core::{
    ModelConfig, ModelFamily, NemoChonkBlock, NemoChonkFfnKind, NemoChonkMixerKind, TensorDType,
};
use xedeek_cpu_moe::CpuMoeEngine;
use xedeek_hf::{
    inspect_model_path, load_conv1d_tap_major_f32, load_fused_qkv_q8_padded_k, load_linear,
    load_nemochonk_mxfp4_experts_layer, load_tensor_f16_bytes, pack_f32_linear, CheckpointSource,
    SafetensorsLoader,
};
use xedeek_l0::{
    DeviceArena, Event, EventPool, KernelCatalog, KernelUnit, L0Context, L0Runtime,
    PinnedHostBuffer, DEFAULT_ARENA_ALIGNMENT,
};

use crate::arena_upload::{run_two_pass, WeightPass};
use crate::causal_target::DevSlice;
use crate::flash_next::prep::budget::compute_auto_vram_cap_bytes;
use crate::flash_next::verify::mtp_k::MtpAdaptiveKController;
use crate::linear_dispatch::{LinearWeight, WeightQuant};
use crate::lm_head::LmHeadDevice;
use crate::policy::hot_order::{
    hot_order_cache_path, seed_layer_hot_order, try_load_persisted_hot_order, PersistedHotOrder,
};
use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker};
use crate::workspace_layout::{define_arena_workspace, ArenaPlanner};
use crate::EngineError;

use super::state::{
    ColdMxfp4Layer, DenseFfnWeights, DsaWeights, GdpWeights, MoeWeights, MtpLayerDevice,
    NemoChonkBlockWeights, NemoChonkFfnWeights, NemoChonkLoadOptions, NemoChonkMixerWeights,
    NemoChonkTarget, NemoChonkWorkspace, WideResConn, NEMOCHONK_DSA_MAX_SPLITS, NEMOCHONK_MAX_TOPK,
    NEMOCHONK_MTP_MAX_K, NEMOCHONK_PREFILL_CHUNK_M,
};

#[inline]
const fn align_up(n: usize) -> usize {
    n.next_multiple_of(DEFAULT_ARENA_ALIGNMENT)
}

#[inline]
const fn q8_linear_bytes(rows: usize, cols: usize) -> usize {
    align_up(WeightQuant::Q8G128.qweight_bytes(rows, cols))
        + align_up(WeightQuant::Q8G128.scale_bytes(rows, cols))
}

fn load_static_read_w(loader: &SafetensorsLoader, key: &str) -> Result<[f32; 3], EngineError> {
    let (_, vals) = loader.load_f32(key)?;
    if vals.len() != 3 {
        return Err(EngineError::Runtime(format!(
            "{key} expected 3 elements, got {}",
            vals.len()
        )));
    }
    Ok([
        1.0 / (1.0 + (-vals[0]).exp()),
        1.0 / (1.0 + (-vals[1]).exp()),
        1.0 / (1.0 + (-vals[2]).exp()),
    ])
}

fn load_static_write_w(loader: &SafetensorsLoader, key: &str) -> Result<[f32; 3], EngineError> {
    let (_, vals) = loader.load_f32(key)?;
    if vals.len() != 3 {
        return Err(EngineError::Runtime(format!(
            "{key} expected 3 elements, got {}",
            vals.len()
        )));
    }
    Ok([
        2.0 / (1.0 + (-vals[0]).exp()),
        2.0 / (1.0 + (-vals[1]).exp()),
        2.0 / (1.0 + (-vals[2]).exp()),
    ])
}

fn load_static_ret_w(
    loader: &SafetensorsLoader,
    key: &str,
    max_forget: f32,
) -> Result<[f32; 3], EngineError> {
    let (_, vals) = loader.load_f32(key)?;
    if vals.len() != 3 {
        return Err(EngineError::Runtime(format!(
            "{key} expected 3 elements, got {}",
            vals.len()
        )));
    }
    Ok([
        1.0 - max_forget / (1.0 + vals[0].exp()),
        1.0 - max_forget / (1.0 + vals[1].exp()),
        1.0 - max_forget / (1.0 + vals[2].exp()),
    ])
}

fn load_wide_conn(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    prefix: &str,
    max_forget: f32,
) -> Result<WideResConn, EngineError> {
    let read_w = p.custom_bytes(12, || {
        let v = load_static_read_w(loader, &format!("{prefix}.reader.read_logit"))?;
        Ok(cast_slice(&v).to_vec())
    })?;
    let write_w = p.custom_bytes(12, || {
        let v = load_static_write_w(loader, &format!("{prefix}.writer.write_logit"))?;
        Ok(cast_slice(&v).to_vec())
    })?;
    let ret_w = p.custom_bytes(12, || {
        let v = load_static_ret_w(
            loader,
            &format!("{prefix}.writer.discount.retention_logit"),
            max_forget,
        )?;
        Ok(cast_slice(&v).to_vec())
    })?;
    Ok(WideResConn {
        read_w,
        write_w,
        ret_w,
    })
}

fn load_fused_gdp_conv_w(
    loader: &SafetensorsLoader,
    attn_prefix: &str,
) -> Result<Vec<u8>, EngineError> {
    let (kq, cq, q_tap) =
        load_conv1d_tap_major_f32(loader, &format!("{attn_prefix}.q_conv1d.weight"))?;
    let (kk, ck, k_tap) =
        load_conv1d_tap_major_f32(loader, &format!("{attn_prefix}.k_conv1d.weight"))?;
    let (kv, cv, v_tap) =
        load_conv1d_tap_major_f32(loader, &format!("{attn_prefix}.v_conv1d.weight"))?;
    if kq != 4 || kk != 4 || kv != 4 {
        return Err(EngineError::Runtime(format!(
            "{attn_prefix} expected conv_k=4, got ({kq}, {kk}, {kv})"
        )));
    }
    let total_c = cq + ck + cv;
    let mut out = vec![0.0f32; 4 * total_c];
    for tap in 0..4 {
        let dst = &mut out[tap * total_c..(tap + 1) * total_c];
        dst[..cq].copy_from_slice(&q_tap[tap * cq..(tap + 1) * cq]);
        dst[cq..cq + ck].copy_from_slice(&k_tap[tap * ck..(tap + 1) * ck]);
        dst[cq + ck..].copy_from_slice(&v_tap[tap * cv..(tap + 1) * cv]);
    }
    Ok(cast_slice(&out).to_vec())
}

fn load_dsa_weights(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    attn_prefix: &str,
    dims: &NemoChonkDims,
    state: DsaStateSlices,
) -> Result<DsaWeights, EngineError> {
    let dim = dims.dim;
    let q_dim = dims.n_heads * dims.head_dim;
    let qkv_dim = q_dim + 2 * dims.head_dim;
    let wqkv = p.custom_packed(WeightQuant::Q8G128, qkv_dim, dim, || {
        Ok(load_fused_qkv_q8_padded_k(
            loader,
            &format!("{attn_prefix}.wq"),
            &format!("{attn_prefix}.wk"),
            &format!("{attn_prefix}.wv"),
            dim,
        )?)
    })?;
    let wo = p.linear_fixed(
        &format!("{attn_prefix}.wo"),
        WeightQuant::Q8G128,
        TensorDType::Q8_0,
        dim,
        q_dim,
    )?;

    let ip = format!("{attn_prefix}.indexer");
    let idx_q_norm_w = p.norm(&format!("{ip}.q_input_norm.weight"), false, dim)?;
    let idx_q_norm_b = p.norm(&format!("{ip}.q_input_norm.bias"), false, dim)?;
    let idx_k_norm_w = p.norm(&format!("{ip}.k_norm.weight"), false, dims.idx_dim)?;
    let idx_k_norm_b = p.norm(&format!("{ip}.k_norm.bias"), false, dims.idx_dim)?;
    let idx_wq_b = p.linear_fixed(
        &format!("{ip}.wq_b"),
        WeightQuant::Q8G128,
        TensorDType::Q8_0,
        dims.idx_heads * dims.idx_dim,
        dim,
    )?;
    let idx_wk = p.linear_fixed(
        &format!("{ip}.wk"),
        WeightQuant::Q8G128,
        TensorDType::Q8_0,
        dims.idx_dim,
        dim,
    )?;
    let padded_iw_rows = dims.idx_heads.next_multiple_of(16);
    let idx_weights_proj = p.custom_packed(WeightQuant::Q8G128, padded_iw_rows, dim, || {
        let (_, raw) = loader.load_f32(&format!("{ip}.weights_proj.weight"))?;
        let mut padded = vec![0.0f32; padded_iw_rows * dim];
        if raw.len() > padded.len() {
            return Err(EngineError::Runtime(format!(
                "{ip}.weights_proj.weight length {} exceeds padded capacity {}",
                raw.len(),
                padded.len()
            )));
        }
        padded[..raw.len()].copy_from_slice(&raw);
        Ok(pack_f32_linear(
            &padded,
            padded_iw_rows,
            dim,
            TensorDType::Q8_0,
        )?)
    })?;

    Ok(DsaWeights {
        wqkv,
        wo,
        idx_q_norm_w,
        idx_q_norm_b,
        idx_k_norm_w,
        idx_k_norm_b,
        idx_wq_b,
        idx_wk,
        idx_weights_proj,
        k_cache: state.k_cache,
        v_cache: state.v_cache,
        ik_cache: state.ik_cache,
    })
}

#[derive(Clone, Copy)]
struct MoeLayerTarget<'a> {
    prefix: &'a str,
    has_wide_shortcut_reader: bool,
    moe_layer_idx: Option<usize>,
    hot_cap: usize,
}

struct MoeExpertStore<'a> {
    residency: Option<&'a mut ExpertResidencyTracker>,
    persisted: Option<&'a PersistedHotOrder>,
    cold_dst: &'a mut Option<ColdMxfp4Layer>,
}

struct MoeDenseParts {
    shortcut_read_w: DevSlice,
    shortcut_norm: DevSlice,
    router_w: DevSlice,
    router_bias: DevSlice,
    down_proj: LinearWeight,
    expert_norm: DevSlice,
    up_proj: LinearWeight,
    shared_w1: LinearWeight,
    shared_w2: LinearWeight,
    seed_rw_f16: Vec<u8>,
    seed_rb_vals: Option<Vec<f32>>,
}

struct HotExpertSlices4 {
    w1_qw: DevSlice,
    w1_sc: DevSlice,
    w2_qw: DevSlice,
    w2_sc: DevSlice,
}

impl HotExpertSlices4 {
    const fn null() -> Self {
        Self {
            w1_qw: DevSlice::null(),
            w1_sc: DevSlice::null(),
            w2_qw: DevSlice::null(),
            w2_sc: DevSlice::null(),
        }
    }
}

fn load_moe_dense_weights(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    dims: &NemoChonkDims,
    target: MoeLayerTarget<'_>,
) -> Result<MoeDenseParts, EngineError> {
    let prefix = target.prefix;
    let dim = dims.dim;
    let num_experts = dims.num_experts;
    let shortcut_read_w = if target.has_wide_shortcut_reader {
        p.custom_bytes(12, || {
            let v =
                load_static_read_w(loader, &format!("{prefix}.shortcut_moe_reader.read_logit"))?;
            Ok(cast_slice(&v).to_vec())
        })?
    } else {
        DevSlice::null()
    };
    let shortcut_norm = p.norm(
        &format!("{prefix}.shortcut_moe_pre_norm.weight"),
        false,
        dim,
    )?;
    let need_seed_weights = target.hot_cap > 0 && target.hot_cap < num_experts;
    let (router_w, seed_rw_f16) = if need_seed_weights {
        p.f16_and_keep(&format!("{prefix}.gate.weight"), num_experts * dim)?
    } else {
        (
            p.f16(&format!("{prefix}.gate.weight"), num_experts * dim)?,
            Vec::new(),
        )
    };
    let has_bias = loader.has(&format!("{prefix}.router_biases"));
    let (router_bias, seed_rb_vals) = if need_seed_weights {
        p.f32_and_keep_if(has_bias, &format!("{prefix}.router_biases"), num_experts)?
    } else {
        (
            p.f32_if(has_bias, &format!("{prefix}.router_biases"), num_experts)?,
            None,
        )
    };
    let down_proj = p.linear_fixed(
        &format!("{prefix}.routed_expert_down_proj"),
        WeightQuant::Q8G128,
        TensorDType::Q8_0,
        dims.latent,
        dim,
    )?;
    let expert_norm = p.norm(
        &format!("{prefix}.routed_expert_norm.weight"),
        false,
        dims.latent,
    )?;
    let up_proj = p.linear_fixed(
        &format!("{prefix}.routed_expert_up_proj"),
        WeightQuant::Q8G128,
        TensorDType::Q8_0,
        dim,
        dims.latent,
    )?;
    let shared_w1 = p.linear_fixed(
        &format!("{prefix}.shared_experts.w1"),
        WeightQuant::Q8G128,
        TensorDType::Q8_0,
        dims.moe_inter,
        dim,
    )?;
    let shared_w2 = p.linear_fixed(
        &format!("{prefix}.shared_experts.w2"),
        WeightQuant::Q8G128,
        TensorDType::Q8_0,
        dim,
        dims.moe_inter,
    )?;
    Ok(MoeDenseParts {
        shortcut_read_w,
        shortcut_norm,
        router_w,
        router_bias,
        down_proj,
        expert_norm,
        up_proj,
        shared_w1,
        shared_w2,
        seed_rw_f16,
        seed_rb_vals,
    })
}

fn upload_moe_hot_and_cold(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    dims: &NemoChonkDims,
    target: MoeLayerTarget<'_>,
    seed: (Vec<u8>, Option<Vec<f32>>),
    store: MoeExpertStore<'_>,
) -> Result<HotExpertSlices4, EngineError> {
    let w1_qw_u32 = Mxfp4G32Spec::qweight_u32_count(dims.moe_inter, dims.latent);
    let w1_sc_u8 = Mxfp4G32Spec::scale_u8_count(dims.moe_inter, dims.latent);
    let w2_qw_u32 = Mxfp4G32Spec::qweight_u32_count(dims.latent, dims.moe_inter);
    let w2_sc_u8 = Mxfp4G32Spec::scale_u8_count(dims.latent, dims.moe_inter);

    let a_w1_qw = p.step_alloc(target.hot_cap * w1_qw_u32 * 4)?;
    let a_w1_sc = p.step_alloc(target.hot_cap * w1_sc_u8)?;
    let a_w2_qw = p.step_alloc(target.hot_cap * w2_qw_u32 * 4)?;
    let a_w2_sc = p.step_alloc(target.hot_cap * w2_sc_u8)?;

    if !p.is_upload() {
        return Ok(HotExpertSlices4::null());
    }

    let ex = load_nemochonk_mxfp4_experts_layer(
        loader,
        target.prefix,
        dims.num_experts,
        dims.moe_inter,
        dims.latent,
    )?;
    let slices = if target.hot_cap > 0 {
        let moe_idx = target.moe_layer_idx.ok_or_else(|| {
            EngineError::Runtime("hot MoE layer requires a trunk moe_layer_idx".into())
        })?;
        let res = store.residency.ok_or_else(|| {
            EngineError::Runtime("missing residency tracker for hot MoE layer".into())
        })?;
        if target.hot_cap == dims.num_experts {
            let id_order: Vec<u32> = (0..dims.num_experts as u32).collect();
            res.init_hot_order(moe_idx as u32, &id_order)?;
        } else {
            let (rw_f16, rb_vals) = seed;
            seed_layer_hot_order(
                res,
                moe_idx,
                dims.num_experts,
                dims.dim,
                &rw_f16,
                rb_vals.as_deref(),
                store.persisted,
            )?;
        }
        let owners = res.slot_owner(moe_idx as u32)?;
        let mut h_w1_qw = Vec::with_capacity(target.hot_cap * w1_qw_u32);
        let mut h_w1_sc = Vec::with_capacity(target.hot_cap * w1_sc_u8);
        let mut h_w2_qw = Vec::with_capacity(target.hot_cap * w2_qw_u32);
        let mut h_w2_sc = Vec::with_capacity(target.hot_cap * w2_sc_u8);
        for &eid_u32 in owners {
            let eid = eid_u32 as usize;
            h_w1_qw.extend_from_slice(&ex.w1_qw[eid * w1_qw_u32..(eid + 1) * w1_qw_u32]);
            h_w1_sc.extend_from_slice(&ex.w1_sc[eid * w1_sc_u8..(eid + 1) * w1_sc_u8]);
            h_w2_qw.extend_from_slice(&ex.w2_qw[eid * w2_qw_u32..(eid + 1) * w2_qw_u32]);
            h_w2_sc.extend_from_slice(&ex.w2_sc[eid * w2_sc_u8..(eid + 1) * w2_sc_u8]);
        }
        HotExpertSlices4 {
            w1_qw: p.upload_alloc(a_w1_qw, cast_slice(&h_w1_qw))?,
            w1_sc: p.upload_alloc(a_w1_sc, &h_w1_sc)?,
            w2_qw: p.upload_alloc(a_w2_qw, cast_slice(&h_w2_qw))?,
            w2_sc: p.upload_alloc(a_w2_sc, &h_w2_sc)?,
        }
    } else {
        HotExpertSlices4::null()
    };
    *store.cold_dst = Some(ColdMxfp4Layer {
        w1_qw: ex.w1_qw,
        w1_sc: ex.w1_sc,
        w2_qw: ex.w2_qw,
        w2_sc: ex.w2_sc,
    });
    Ok(slices)
}

fn load_moe_weights(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    dims: &NemoChonkDims,
    target: MoeLayerTarget<'_>,
    store: MoeExpertStore<'_>,
) -> Result<MoeWeights, EngineError> {
    let dense = load_moe_dense_weights(p, loader, dims, target)?;
    let hot = upload_moe_hot_and_cold(
        p,
        loader,
        dims,
        target,
        (dense.seed_rw_f16, dense.seed_rb_vals),
        store,
    )?;
    Ok(MoeWeights {
        moe_layer_idx: target.moe_layer_idx,
        shortcut_read_w: dense.shortcut_read_w,
        shortcut_norm: dense.shortcut_norm,
        router_w: dense.router_w,
        router_bias: dense.router_bias,
        down_proj: dense.down_proj,
        expert_norm: dense.expert_norm,
        up_proj: dense.up_proj,
        shared_w1: dense.shared_w1,
        shared_w2: dense.shared_w2,
        hot_w1_qw: hot.w1_qw,
        hot_w1_sc: hot.w1_sc,
        hot_w2_qw: hot.w2_qw,
        hot_w2_sc: hot.w2_sc,
    })
}

define_arena_workspace! {
    /// Per-GDP-layer recurrent state slices inside `state_arena`.
    struct GdpStateSlices {
        spec: GdpStateSpec,
        plan: GdpStatePlan,
        fields: {
            conv_state,
            rec_state,
        }
    }
}

define_arena_workspace! {
    /// Per-DSA-layer KV and Lightning Indexer K cache slices inside `state_arena`.
    struct DsaStateSlices {
        spec: DsaStateSpec,
        plan: DsaStatePlan,
        fields: {
            k_cache,
            v_cache,
            ik_cache,
        }
    }
}

define_arena_workspace! {
    /// Per-GDP-layer MTP verify snapshot slices inside `ws_arena`.
    struct GdpSnapSlices {
        spec: GdpSnapSpec,
        plan: GdpSnapPlan,
        fields: {
            conv,
            rec,
        }
    }
}

define_arena_workspace! {
    /// Named device scratch slices for [`NemoChonkWorkspace`] (exact reservation order).
    struct NemoChonkWsSlices {
        spec: NemoChonkWsSpec,
        plan: NemoChonkWsPlan,
        fields: {
            d_embed,
            d_streams,
            d_attn_in,
            d_shortcut_in,
            d_ffn_in,
            d_qkv,
            d_qkv_conv,
            d_dbg,
            d_mixer_mid,
            d_mixer_out,
            d_idx_q_norm,
            d_idx_q,
            d_idx_k_raw,
            d_idx_w,
            d_idx_scores,
            d_idx_topk,
            d_dsa_part_o,
            d_dsa_part_ml,
            d_dense_mid,
            d_shared_mid,
            d_shared_out,
            d_latent_in,
            d_latent_out,
            d_latent_norm,
            d_routed_out,
            d_y_cpu,
            d_router_ids,
            d_router_wts,
            d_hot_ids,
            d_hot_wts,
            d_moe_mid,
            d_moe_pair_out,
            d_grp_slots,
            d_grp_cnt,
            d_grp_tok_ids,
            d_grp_pair_ids,
            d_grp_wts,
            d_tok_cnt,
            d_tok_pair_ids,
            d_mtp_x,
            d_mtp_res,
            d_mtp_h_a,
            d_mtp_h_b,
            d_last_h,
        }
    }
}

/// Derived architectural dimensions for NemoChonk loading and arena planning.
#[derive(Debug, Clone, Copy)]
struct NemoChonkDims {
    dim: usize,
    dense_inter: usize,
    moe_inter: usize,
    latent: usize,
    n_heads: usize,
    head_dim: usize,
    gdp_heads: usize,
    idx_heads: usize,
    idx_dim: usize,
    dsa_topk: usize,
    num_experts: usize,
    top_k: usize,
    num_blocks: usize,
    num_dsa: usize,
    num_gdp: usize,
    num_moe: usize,
    max_ctx: usize,
    prefill_chunk_m: usize,
    has_mtp: bool,
    wide_residual_max_forget: f32,
}

impl NemoChonkDims {
    fn from_config(cfg: &ModelConfig, opts: &NemoChonkLoadOptions, has_mtp: bool) -> Self {
        let nc = cfg.nemochonk;
        let num_blocks = nc.num_blocks as usize;
        let active_blocks = &nc.blocks[..num_blocks];
        let num_dsa = active_blocks
            .iter()
            .filter(|b| matches!(b.mixer, NemoChonkMixerKind::Dsa))
            .count();
        let num_gdp = num_blocks.saturating_sub(num_dsa);
        let num_moe = active_blocks
            .iter()
            .filter(|b| matches!(b.ffn, NemoChonkFfnKind::Moe))
            .count();
        Self {
            dim: cfg.hidden_size as usize,
            dense_inter: cfg.intermediate_size as usize,
            moe_inter: cfg.moe_intermediate_size as usize,
            latent: nc.moe_latent_dim as usize,
            n_heads: cfg.num_attention_heads as usize,
            head_dim: cfg.head_dim as usize,
            gdp_heads: nc.gdp_num_heads as usize,
            idx_heads: nc.dsa_idx_heads as usize,
            idx_dim: nc.dsa_idx_head_dim as usize,
            dsa_topk: nc.dsa_topk as usize,
            num_experts: cfg.num_experts as usize,
            top_k: cfg.num_experts_per_tok as usize,
            num_blocks,
            num_dsa,
            num_gdp,
            num_moe,
            max_ctx: opts.max_ctx.clamp(16, cfg.max_position_embeddings as usize),
            prefill_chunk_m: opts.prefill_chunk_m.clamp(1, NEMOCHONK_PREFILL_CHUNK_M),
            has_mtp,
            wide_residual_max_forget: nc.wide_residual_max_forget,
        }
    }

    #[inline]
    const fn gdp_conv_bytes(&self) -> usize {
        4 * self.gdp_heads * 704 * 2
    }

    #[inline]
    const fn gdp_rec_bytes(&self) -> usize {
        self.gdp_heads * 64 * 128 * 4
    }

    #[inline]
    const fn dsa_kv_bytes(&self) -> usize {
        self.max_ctx * self.head_dim * 2
    }

    #[inline]
    const fn dsa_ik_bytes(&self) -> usize {
        self.max_ctx * self.idx_dim * 2
    }

    #[inline]
    const fn max_qkv_dim(&self) -> usize {
        let gdp = self.gdp_heads * 704;
        let dsa = self.n_heads * self.head_dim + 2 * self.head_dim;
        if gdp > dsa {
            gdp
        } else {
            dsa
        }
    }

    #[inline]
    const fn max_mixer_mid(&self) -> usize {
        let gdp = self.gdp_heads * 64;
        let dsa = self.n_heads * self.head_dim;
        if gdp > dsa {
            gdp
        } else {
            dsa
        }
    }

    #[inline]
    const fn max_groups(&self) -> usize {
        let pairs = self.prefill_chunk_m * self.top_k;
        if pairs < self.num_experts {
            pairs
        } else {
            self.num_experts
        }
    }

    #[inline]
    const fn grp_stride(&self) -> usize {
        self.prefill_chunk_m
    }

    #[inline]
    const fn one_expert_bytes(&self) -> usize {
        let w1_qw_b = Mxfp4G32Spec::qweight_u32_count(self.moe_inter, self.latent) * 4;
        let w1_sc_b = Mxfp4G32Spec::scale_u8_count(self.moe_inter, self.latent);
        let w2_qw_b = Mxfp4G32Spec::qweight_u32_count(self.latent, self.moe_inter) * 4;
        let w2_sc_b = Mxfp4G32Spec::scale_u8_count(self.latent, self.moe_inter);
        w1_qw_b + w1_sc_b + w2_qw_b + w2_sc_b
    }
}

struct NemoChonkStatePlan {
    gdp: Vec<GdpStatePlan>,
    dsa: Vec<DsaStatePlan>,
    mtp_dsa: Option<DsaStatePlan>,
}

struct NemoChonkStateSlices {
    gdp: Vec<GdpStateSlices>,
    dsa: Vec<DsaStateSlices>,
    mtp_dsa: Option<DsaStateSlices>,
}

struct NemoChonkWsFullPlan {
    fixed: NemoChonkWsPlan,
    gdp_snaps: Vec<GdpSnapPlan>,
}

struct MtpDeviceParts {
    norm_e: DevSlice,
    norm_h: DevSlice,
    linear_e: LinearWeight,
    linear_h: LinearWeight,
    out_norm: DevSlice,
    attn_norm: DevSlice,
    dsa: DsaWeights,
    ffn_norm: DevSlice,
    moe: MoeWeights,
}

/// Pass-1 offline reservation plan for `state_arena` (GDP recurrent states + DSA KV/IK caches).
fn plan_state_arena(
    dims: &NemoChonkDims,
) -> Result<(ArenaPlanner, NemoChonkStatePlan), EngineError> {
    let mut planner = ArenaPlanner::default_arena();
    let gdp_spec = GdpStateSpec {
        conv_state: dims.gdp_conv_bytes(),
        rec_state: dims.gdp_rec_bytes(),
    };
    let dsa_spec = DsaStateSpec {
        k_cache: dims.dsa_kv_bytes(),
        v_cache: dims.dsa_kv_bytes(),
        ik_cache: dims.dsa_ik_bytes(),
    };

    let mut gdp = Vec::with_capacity(dims.num_gdp);
    for _ in 0..dims.num_gdp {
        gdp.push(planner.reserve_layout::<GdpStateSlices>(gdp_spec)?);
    }
    let mut dsa = Vec::with_capacity(dims.num_dsa);
    for _ in 0..dims.num_dsa {
        dsa.push(planner.reserve_layout::<DsaStateSlices>(dsa_spec)?);
    }
    let mtp_dsa = if dims.has_mtp {
        Some(planner.reserve_layout::<DsaStateSlices>(dsa_spec)?)
    } else {
        None
    };

    Ok((planner, NemoChonkStatePlan { gdp, dsa, mtp_dsa }))
}

/// Allocates, materializes, and zero-initializes `state_arena` for all GDP + DSA (+ MTP) layers.
fn alloc_state_arena(
    ctx: &L0Context,
    runtime: &mut L0Runtime,
    dims: &NemoChonkDims,
) -> Result<(DeviceArena, NemoChonkStateSlices), EngineError> {
    let (planner, plan) = plan_state_arena(dims)?;
    let materialized = planner.materialize(ctx)?;
    let gdp = materialized.resolve_vec::<GdpStateSlices>(plan.gdp)?;
    let dsa = materialized.resolve_vec::<DsaStateSlices>(plan.dsa)?;
    let mtp_dsa = plan
        .mtp_dsa
        .map(|p| materialized.resolve_layout::<DsaStateSlices>(p))
        .transpose()?;
    let mut state_arena = materialized.into_arena();
    {
        let list = runtime.compute()?;
        state_arena.for_each_slab_mut(|slab| list.fill_zero(slab, None, &[]))?;
        list.synchronize()?;
    }
    Ok((state_arena, NemoChonkStateSlices { gdp, dsa, mtp_dsa }))
}

/// Pass-1 offline reservation plan for `ws_arena` (44 named scratch buffers + optional GDP snaps).
fn plan_workspace_arena(
    dims: &NemoChonkDims,
) -> Result<(ArenaPlanner, NemoChonkWsFullPlan), EngineError> {
    let m = dims.prefill_chunk_m;
    let dim = dims.dim;
    let max_groups = dims.max_groups();
    let grp_stride = dims.grp_stride();

    let mut planner = ArenaPlanner::default_arena();
    let fixed = planner.reserve_layout::<NemoChonkWsSlices>(NemoChonkWsSpec {
        d_embed: m * dim * 2,
        d_streams: m * 3 * dim * 4,
        d_attn_in: m * dim * 2,
        d_shortcut_in: m * dim * 2,
        d_ffn_in: m * dim * 2,
        d_qkv: m * dims.max_qkv_dim() * 2,
        d_qkv_conv: m * (dims.gdp_heads * 704) * 2,
        d_dbg: m * (dims.gdp_heads * 68) * 2,
        d_mixer_mid: m * dims.max_mixer_mid() * 2,
        d_mixer_out: m * dim * 2,
        d_idx_q_norm: m * dim * 2,
        d_idx_q: m * dims.idx_heads * dims.idx_dim * 2,
        d_idx_k_raw: m * dims.idx_dim * 2,
        d_idx_w: m * dims.idx_heads.next_multiple_of(16) * 2,
        d_idx_scores: m * dims.max_ctx * 4,
        d_idx_topk: m * dims.dsa_topk * 4,
        d_dsa_part_o: NEMOCHONK_DSA_MAX_SPLITS * dims.n_heads * dims.head_dim * 4,
        d_dsa_part_ml: NEMOCHONK_DSA_MAX_SPLITS * dims.n_heads * 2 * 4,
        d_dense_mid: m * dims.dense_inter * 2,
        d_shared_mid: m * dims.moe_inter * 2,
        d_shared_out: m * dim * 2,
        d_latent_in: m * dims.latent * 2,
        d_latent_out: m * dims.latent * 2,
        d_latent_norm: m * dims.latent * 2,
        d_routed_out: m * dim * 2,
        d_y_cpu: m * dims.latent * 2,
        d_router_ids: m * dims.top_k * 4,
        d_router_wts: m * dims.top_k * 4,
        d_hot_ids: NEMOCHONK_MAX_TOPK * 4,
        d_hot_wts: NEMOCHONK_MAX_TOPK * 4,
        d_moe_mid: m * dims.top_k * dims.moe_inter * 2,
        d_moe_pair_out: m * dims.top_k * dims.latent * 2,
        d_grp_slots: max_groups * 4,
        d_grp_cnt: max_groups * 4,
        d_grp_tok_ids: max_groups * grp_stride * 4,
        d_grp_pair_ids: max_groups * grp_stride * 4,
        d_grp_wts: max_groups * grp_stride * 4,
        d_tok_cnt: m * 4,
        d_tok_pair_ids: m * dims.top_k * 4,
        d_mtp_x: m * dim * 2,
        d_mtp_res: m * dim * 2,
        d_mtp_h_a: m * dim * 2,
        d_mtp_h_b: dim * 2,
        d_last_h: m * dim * 2,
    })?;

    let mut gdp_snaps = Vec::new();
    if dims.has_mtp && dims.num_gdp > 0 {
        let snap_spec = GdpSnapSpec {
            conv: dims.gdp_conv_bytes(),
            rec: NEMOCHONK_MTP_MAX_K * dims.gdp_rec_bytes(),
        };
        gdp_snaps.reserve(dims.num_gdp);
        for _ in 0..dims.num_gdp {
            gdp_snaps.push(planner.reserve_layout::<GdpSnapSlices>(snap_spec)?);
        }
    }

    Ok((planner, NemoChonkWsFullPlan { fixed, gdp_snaps }))
}

struct WorkspaceHostAndEvents {
    h_embed_stage: PinnedHostBuffer,
    h_router_ids: PinnedHostBuffer,
    h_router_wts: PinnedHostBuffer,
    h_latent_in: PinnedHostBuffer,
    h_y_cpu: PinnedHostBuffer,
    h_hot_ids: PinnedHostBuffer,
    h_hot_wts: PinnedHostBuffer,
    h_grp_meta: PinnedHostBuffer,
    h_promo_stage: PinnedHostBuffer,
    h_gdp_ckpt_stage: PinnedHostBuffer,
    ev_pool: EventPool,
    ev_route: Event,
    ev_hot_moe: Event,
    ev_promo: Event,
}

fn alloc_workspace_host_and_events(
    ctx: &L0Context,
    dims: &NemoChonkDims,
) -> Result<WorkspaceHostAndEvents, EngineError> {
    let m = dims.prefill_chunk_m;
    let max_groups = dims.max_groups();
    let grp_stride = dims.grp_stride();
    let grp_meta_bytes = (max_groups * 2 + max_groups * grp_stride * 3 + m + m * dims.top_k) * 4;
    let ev_pool = EventPool::new(ctx, 4)?;
    let ev_route = ev_pool.create_event()?;
    let ev_hot_moe = ev_pool.create_event()?;
    let ev_promo = ev_pool.create_event()?;

    Ok(WorkspaceHostAndEvents {
        h_embed_stage: PinnedHostBuffer::alloc_aligned(ctx, m.max(6) * dims.dim * 2)?,
        h_router_ids: PinnedHostBuffer::alloc_aligned(ctx, m * dims.top_k * 4)?,
        h_router_wts: PinnedHostBuffer::alloc_aligned(ctx, m * dims.top_k * 4)?,
        h_latent_in: PinnedHostBuffer::alloc_aligned(ctx, m * dims.latent * 2)?,
        h_y_cpu: PinnedHostBuffer::alloc_aligned(ctx, m * dims.latent * 2)?,
        h_hot_ids: PinnedHostBuffer::alloc_aligned(ctx, NEMOCHONK_MAX_TOPK * 4)?,
        h_hot_wts: PinnedHostBuffer::alloc_aligned(ctx, NEMOCHONK_MAX_TOPK * 4)?,
        h_grp_meta: PinnedHostBuffer::alloc_aligned(ctx, grp_meta_bytes.max(256))?,
        h_promo_stage: PinnedHostBuffer::alloc_aligned(ctx, dims.one_expert_bytes().max(256))?,
        h_gdp_ckpt_stage: PinnedHostBuffer::alloc_aligned(
            ctx,
            dims.gdp_rec_bytes().max(dims.gdp_conv_bytes()).max(256),
        )?,
        ev_pool,
        ev_route,
        ev_hot_moe,
        ev_promo,
    })
}

fn assemble_workspace(
    s: &NemoChonkWsSlices,
    snaps: (Vec<DevSlice>, Vec<DevSlice>),
    host: WorkspaceHostAndEvents,
) -> NemoChonkWorkspace {
    NemoChonkWorkspace {
        d_embed: s.d_embed,
        d_streams: s.d_streams,
        d_attn_in: s.d_attn_in,
        d_shortcut_in: s.d_shortcut_in,
        d_ffn_in: s.d_ffn_in,
        d_qkv: s.d_qkv,
        d_qkv_conv: s.d_qkv_conv,
        d_dbg: s.d_dbg,
        d_mixer_mid: s.d_mixer_mid,
        d_mixer_out: s.d_mixer_out,
        d_idx_q_norm: s.d_idx_q_norm,
        d_idx_q: s.d_idx_q,
        d_idx_k_raw: s.d_idx_k_raw,
        d_idx_w: s.d_idx_w,
        d_idx_scores: s.d_idx_scores,
        d_idx_topk: s.d_idx_topk,
        d_dsa_part_o: s.d_dsa_part_o,
        d_dsa_part_ml: s.d_dsa_part_ml,
        d_dense_mid: s.d_dense_mid,
        d_shared_mid: s.d_shared_mid,
        d_shared_out: s.d_shared_out,
        d_latent_in: s.d_latent_in,
        d_latent_out: s.d_latent_out,
        d_latent_norm: s.d_latent_norm,
        d_routed_out: s.d_routed_out,
        d_y_cpu: s.d_y_cpu,
        d_router_ids: s.d_router_ids,
        d_router_wts: s.d_router_wts,
        d_hot_ids: s.d_hot_ids,
        d_hot_wts: s.d_hot_wts,
        d_moe_mid: s.d_moe_mid,
        d_moe_pair_out: s.d_moe_pair_out,
        d_grp_slots: s.d_grp_slots,
        d_grp_cnt: s.d_grp_cnt,
        d_grp_tok_ids: s.d_grp_tok_ids,
        d_grp_pair_ids: s.d_grp_pair_ids,
        d_grp_wts: s.d_grp_wts,
        d_tok_cnt: s.d_tok_cnt,
        d_tok_pair_ids: s.d_tok_pair_ids,
        d_mtp_x: s.d_mtp_x,
        d_mtp_res: s.d_mtp_res,
        d_mtp_h_a: s.d_mtp_h_a,
        d_mtp_h_b: s.d_mtp_h_b,
        d_last_h: s.d_last_h,
        d_gdp_conv_snaps: snaps.0,
        d_gdp_rec_snaps: snaps.1,
        h_embed_stage: host.h_embed_stage,
        h_router_ids: host.h_router_ids,
        h_router_wts: host.h_router_wts,
        h_latent_in: host.h_latent_in,
        h_y_cpu: host.h_y_cpu,
        h_hot_ids: host.h_hot_ids,
        h_hot_wts: host.h_hot_wts,
        h_grp_meta: host.h_grp_meta,
        h_promo_stage: host.h_promo_stage,
        h_gdp_ckpt_stage: host.h_gdp_ckpt_stage,
        _ev_pool: host.ev_pool,
        ev_route: host.ev_route,
        ev_hot_moe: host.ev_hot_moe,
        ev_promo: host.ev_promo,
    }
}

/// Allocates and materializes `ws_arena`, pinned host staging buffers, and sync events.
fn alloc_workspace(
    ctx: &L0Context,
    dims: &NemoChonkDims,
) -> Result<(DeviceArena, NemoChonkWorkspace), EngineError> {
    let (planner, plan) = plan_workspace_arena(dims)?;
    let materialized = planner.materialize(ctx)?;
    let fixed = materialized.resolve_layout::<NemoChonkWsSlices>(plan.fixed)?;
    let snaps = materialized
        .resolve_vec::<GdpSnapSlices>(plan.gdp_snaps)?
        .into_iter()
        .map(|s| (s.conv, s.rec))
        .unzip();
    let ws_arena = materialized.into_arena();
    let host = alloc_workspace_host_and_events(ctx, dims)?;
    Ok((ws_arena, assemble_workspace(&fixed, snaps, host)))
}

/// Computes the exact dense weight VRAM footprint used to auto-size `hot_cap`.
fn estimate_dense_bytes(cfg: &ModelConfig, dims: &NemoChonkDims) -> usize {
    let nc = cfg.nemochonk;
    let dim = dims.dim;
    let mut dense_bytes = align_up(12) + align_up(dim * 4);
    for &blk in nc.blocks.iter().take(dims.num_blocks) {
        dense_bytes += 3 * align_up(12) + align_up(dim * 4);
        match blk.mixer {
            NemoChonkMixerKind::Gdp => {
                dense_bytes += q8_linear_bytes(dims.gdp_heads * 704, dim)
                    + q8_linear_bytes(dims.gdp_heads * 68, dim)
                    + align_up(4 * dims.gdp_heads * 704 * 4)
                    + 2 * align_up(dims.gdp_heads * 4)
                    + align_up(dims.gdp_heads * 64 * 4)
                    + q8_linear_bytes(dim, dims.gdp_heads * 64);
            }
            NemoChonkMixerKind::Dsa => {
                let q_dim = dims.n_heads * dims.head_dim;
                dense_bytes += q8_linear_bytes(q_dim + 2 * dims.head_dim, dim)
                    + q8_linear_bytes(dim, q_dim)
                    + 2 * align_up(dim * 4)
                    + 2 * align_up(dims.idx_dim * 4)
                    + q8_linear_bytes(dims.idx_heads * dims.idx_dim, dim)
                    + q8_linear_bytes(dims.idx_dim, dim)
                    + q8_linear_bytes(dims.idx_heads.next_multiple_of(16), dim);
            }
        }
        match blk.ffn {
            NemoChonkFfnKind::None => {}
            NemoChonkFfnKind::Dense => {
                dense_bytes += 3 * align_up(12)
                    + align_up(dim * 4)
                    + q8_linear_bytes(dims.dense_inter, dim)
                    + q8_linear_bytes(dim, dims.dense_inter);
            }
            NemoChonkFfnKind::Moe => {
                dense_bytes += 4 * align_up(12)
                    + 2 * align_up(dim * 4)
                    + align_up(dims.num_experts * dim * 2)
                    + align_up(dims.num_experts * 4)
                    + q8_linear_bytes(dims.latent, dim)
                    + align_up(dims.latent * 4)
                    + q8_linear_bytes(dim, dims.latent)
                    + q8_linear_bytes(dims.moe_inter, dim)
                    + q8_linear_bytes(dim, dims.moe_inter);
            }
        }
    }
    if dims.has_mtp {
        let q_dim = dims.n_heads * dims.head_dim;
        dense_bytes += 6 * align_up(dim * 4)
            + 2 * q8_linear_bytes(dim, dim)
            + q8_linear_bytes(q_dim + 2 * dims.head_dim, dim)
            + q8_linear_bytes(dim, q_dim)
            + 2 * align_up(dim * 4)
            + 2 * align_up(dims.idx_dim * 4)
            + q8_linear_bytes(dims.idx_heads * dims.idx_dim, dim)
            + q8_linear_bytes(dims.idx_dim, dim)
            + q8_linear_bytes(dims.idx_heads.next_multiple_of(16), dim)
            + align_up(dims.num_experts * dim * 2)
            + align_up(dims.num_experts * 4)
            + q8_linear_bytes(dims.latent, dim)
            + align_up(dims.latent * 4)
            + q8_linear_bytes(dim, dims.latent)
            + q8_linear_bytes(dims.moe_inter, dim)
            + q8_linear_bytes(dim, dims.moe_inter);
    }
    dense_bytes
}

struct TrunkLoadCtx<'a> {
    hot_cap: usize,
    residency: &'a mut ExpertResidencyTracker,
    persisted: Option<&'a PersistedHotOrder>,
    cold_layers: &'a mut [Option<ColdMxfp4Layer>],
}

fn load_gdp_weights(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    attn_prefix: &str,
    dims: &NemoChonkDims,
    st: GdpStateSlices,
) -> Result<GdpWeights, EngineError> {
    let dim = dims.dim;
    let wqkv = p.custom_packed(WeightQuant::Q8G128, dims.gdp_heads * 704, dim, || {
        Ok(load_fused_qkv_q8_padded_k(
            loader,
            &format!("{attn_prefix}.wq"),
            &format!("{attn_prefix}.wk"),
            &format!("{attn_prefix}.wv"),
            dim,
        )?)
    })?;
    let w_dbg = p.custom_packed(WeightQuant::Q8G128, dims.gdp_heads * 68, dim, || {
        Ok(load_fused_qkv_q8_padded_k(
            loader,
            &format!("{attn_prefix}.w_decay"),
            &format!("{attn_prefix}.w_beta"),
            &format!("{attn_prefix}.wo_gate"),
            dim,
        )?)
    })?;
    let qkv_conv_w = p.custom_bytes(4 * dims.gdp_heads * 704 * 4, || {
        load_fused_gdp_conv_w(loader, attn_prefix)
    })?;
    let a_log = p.f32(&format!("{attn_prefix}.decay.A_log"), dims.gdp_heads)?;
    let dt_bias = p.f32(&format!("{attn_prefix}.decay.dt_bias"), dims.gdp_heads)?;
    let o_norm = p.norm(
        &format!("{attn_prefix}.o_norm.weight"),
        false,
        dims.gdp_heads * 64,
    )?;
    let wo = p.linear_fixed(
        &format!("{attn_prefix}.wo"),
        WeightQuant::Q8G128,
        TensorDType::Q8_0,
        dim,
        dims.gdp_heads * 64,
    )?;
    Ok(GdpWeights {
        wqkv,
        w_dbg,
        qkv_conv_w,
        a_log,
        dt_bias,
        o_norm,
        wo,
        conv_state: st.conv_state,
        rec_state: st.rec_state,
    })
}

fn load_block_ffn(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    blk: NemoChonkBlock,
    dims: &NemoChonkDims,
    moe_idx: &mut usize,
    ctx: &mut TrunkLoadCtx<'_>,
) -> Result<NemoChonkFfnWeights, EngineError> {
    let fp = format!("layers.{}", blk.ffn_sublayer);
    let dim = dims.dim;
    match blk.ffn {
        NemoChonkFfnKind::None => Ok(NemoChonkFfnWeights::None),
        NemoChonkFfnKind::Dense => {
            let conn = load_wide_conn(
                p,
                loader,
                &format!("{fp}.ffn_connection"),
                dims.wide_residual_max_forget,
            )?;
            let norm = p.norm(&format!("{fp}.ffn_norm.weight"), false, dim)?;
            let w1 = p.linear_fixed(
                &format!("{fp}.ffn.ffn.w1"),
                WeightQuant::Q8G128,
                TensorDType::Q8_0,
                dims.dense_inter,
                dim,
            )?;
            let w2 = p.linear_fixed(
                &format!("{fp}.ffn.ffn.w2"),
                WeightQuant::Q8G128,
                TensorDType::Q8_0,
                dim,
                dims.dense_inter,
            )?;
            Ok(NemoChonkFfnWeights::Dense {
                conn,
                norm,
                weights: DenseFfnWeights { w1, w2 },
            })
        }
        NemoChonkFfnKind::Moe => {
            let conn = load_wide_conn(
                p,
                loader,
                &format!("{fp}.ffn_connection"),
                dims.wide_residual_max_forget,
            )?;
            let norm = p.norm(&format!("{fp}.ffn_norm.weight"), false, dim)?;
            let cur_moe = *moe_idx;
            *moe_idx += 1;
            let weights = load_moe_weights(
                p,
                loader,
                dims,
                MoeLayerTarget {
                    prefix: &fp,
                    has_wide_shortcut_reader: true,
                    moe_layer_idx: Some(cur_moe),
                    hot_cap: ctx.hot_cap,
                },
                MoeExpertStore {
                    residency: Some(&mut *ctx.residency),
                    persisted: ctx.persisted,
                    cold_dst: &mut ctx.cold_layers[cur_moe],
                },
            )?;
            Ok(NemoChonkFfnWeights::Moe {
                conn,
                norm,
                weights,
            })
        }
    }
}

/// Loads all trunk decoder blocks inside a [`WeightPass`].
fn load_layers(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    cfg: &ModelConfig,
    dims: &NemoChonkDims,
    state_slices: &NemoChonkStateSlices,
    ctx: &mut TrunkLoadCtx<'_>,
) -> Result<Vec<NemoChonkBlockWeights>, EngineError> {
    let mut blocks = Vec::with_capacity(dims.num_blocks);
    let mut gdp_idx = 0usize;
    let mut dsa_idx = 0usize;
    let mut moe_idx = 0usize;

    for &blk in cfg.nemochonk.blocks.iter().take(dims.num_blocks) {
        let mp = format!("layers.{}", blk.mixer_sublayer);
        let attn_conn = load_wide_conn(
            p,
            loader,
            &format!("{mp}.attention_connection"),
            dims.wide_residual_max_forget,
        )?;
        let attn_norm = p.norm(&format!("{mp}.attention_norm.weight"), false, dims.dim)?;
        let ap = format!("{mp}.attention");
        let mixer = match blk.mixer {
            NemoChonkMixerKind::Gdp => {
                let st = state_slices.gdp[gdp_idx];
                gdp_idx += 1;
                NemoChonkMixerWeights::Gdp(load_gdp_weights(p, loader, &ap, dims, st)?)
            }
            NemoChonkMixerKind::Dsa => {
                let st = state_slices.dsa[dsa_idx];
                dsa_idx += 1;
                NemoChonkMixerWeights::Dsa(load_dsa_weights(p, loader, &ap, dims, st)?)
            }
        };
        let ffn = load_block_ffn(p, loader, blk, dims, &mut moe_idx, ctx)?;

        blocks.push(NemoChonkBlockWeights {
            attn_conn,
            attn_norm,
            mixer,
            ffn,
        });
    }

    Ok(blocks)
}

fn load_mtp_half_linear(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    dim: usize,
    col_offset: usize,
) -> Result<LinearWeight, EngineError> {
    p.custom_packed(WeightQuant::Q8G128, dim, dim, || {
        let (_, full) = loader.load_f32("mtp_linear.weight")?;
        if full.len() != 2 * dim * dim {
            return Err(EngineError::Runtime(format!(
                "mtp_linear.weight expected {} elements, got {}",
                2 * dim * dim,
                full.len()
            )));
        }
        let mut half = vec![0.0f32; dim * dim];
        for r in 0..dim {
            let src_start = r * 2 * dim + col_offset;
            half[r * dim..(r + 1) * dim].copy_from_slice(&full[src_start..src_start + dim]);
        }
        Ok(pack_f32_linear(&half, dim, dim, TensorDType::Q8_0)?)
    })
}

/// Loads the optional embedded Depth-3 MoE MTP layer (`mtp_layers.0`) inside a [`WeightPass`].
fn load_mtp(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    dims: &NemoChonkDims,
    state_slices: &NemoChonkStateSlices,
    mtp_cold: &mut Option<ColdMxfp4Layer>,
) -> Result<Option<MtpDeviceParts>, EngineError> {
    if !dims.has_mtp {
        return Ok(None);
    }
    let dim = dims.dim;
    let norm_e = p.norm("mtp_norm_e.weight", false, dim)?;
    let norm_h = p.norm("mtp_norm_h.weight", false, dim)?;
    let linear_e = load_mtp_half_linear(p, loader, dim, 0)?;
    let linear_h = load_mtp_half_linear(p, loader, dim, dim)?;
    let out_norm = p.norm("mtp_norm.weight", false, dim)?;
    let attn_norm = p.norm("mtp_layers.0.attention_norm.weight", false, dim)?;
    let mtp_state = state_slices.mtp_dsa.ok_or_else(|| {
        EngineError::Runtime("missing allocated DSA state slices for MTP layer".into())
    })?;
    let dsa = load_dsa_weights(p, loader, "mtp_layers.0.attention", dims, mtp_state)?;
    let ffn_norm = p.norm("mtp_layers.0.ffn_norm.weight", false, dim)?;
    let moe = load_moe_weights(
        p,
        loader,
        dims,
        MoeLayerTarget {
            prefix: "mtp_layers.0",
            has_wide_shortcut_reader: false,
            moe_layer_idx: None,
            hot_cap: 0,
        },
        MoeExpertStore {
            residency: None,
            persisted: None,
            cold_dst: mtp_cold,
        },
    )?;
    Ok(Some(MtpDeviceParts {
        norm_e,
        norm_h,
        linear_e,
        linear_h,
        out_norm,
        attn_norm,
        dsa,
        ffn_norm,
        moe,
    }))
}

struct OpenedCheckpoint {
    model_name: String,
    source: CheckpointSource,
    cfg: ModelConfig,
    fingerprint: String,
    dims: NemoChonkDims,
}

fn open_checkpoint(
    hf_dir: &Path,
    opts: &NemoChonkLoadOptions,
) -> Result<OpenedCheckpoint, EngineError> {
    let model_name = hf_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("nemochonk-nano")
        .to_string();
    let manifest = inspect_model_path(hf_dir)?;
    let source = CheckpointSource::open(hf_dir)?;
    let loader = source.as_safetensors().ok_or_else(|| {
        EngineError::Runtime(
            "NemoChonkRunner does not support GGUF checkpoints (Safetensors directory required)"
                .into(),
        )
    })?;
    let mut cfg = manifest.config;
    cfg.validate()?;
    if cfg.family != ModelFamily::NemoChonk {
        return Err(EngineError::Runtime(format!(
            "NemoChonkRunner requires ModelFamily::NemoChonk (got {:?})",
            cfg.family
        )));
    }
    cfg.normalize_active_vocab();
    let has_mtp =
        opts.load_mtp && manifest.has_embedded_mtp && loader.has("mtp_layers.0.gate.weight");
    let dims = NemoChonkDims::from_config(&cfg, opts, has_mtp);
    Ok(OpenedCheckpoint {
        model_name,
        source,
        cfg,
        fingerprint: manifest.fingerprint,
        dims,
    })
}

struct L0RuntimeBundle {
    ctx: L0Context,
    runtime: L0Runtime,
    catalog: KernelCatalog,
    embed_tokens_f16: Vec<u8>,
    lm_head: LmHeadDevice,
}

fn init_l0_and_lm_head(
    loader: &SafetensorsLoader,
    opts: &NemoChonkLoadOptions,
    dims: &NemoChonkDims,
) -> Result<L0RuntimeBundle, EngineError> {
    let ctx = L0Context::new()?;
    let mut runtime = L0Runtime::new(ctx.clone());
    let catalog = KernelCatalog::load_units_from_dir(
        &ctx,
        &opts.kernels_dir,
        &[
            KernelUnit::GatedDeltanet,
            KernelUnit::NormsRope,
            KernelUnit::EmbedSample,
            KernelUnit::MoeW4a16,
            KernelUnit::Mxfp4,
            KernelUnit::NemoChonk,
        ],
    )?;
    // Embeddings stay in host RAM (`1.50 GiB`, `0 B` VRAM).
    let (_, embed_tokens_f16) = load_tensor_f16_bytes(loader, "tok_embeddings.weight")?;
    // LM head (`output.weight` -> Q8_0 with FP32 logits; `max_batch=4` when MTP enabled).
    let lm_packed = load_linear(loader, "output", TensorDType::Q8_0, (1, 1))?;
    let lm_max_batch = if dims.has_mtp {
        NEMOCHONK_MTP_MAX_K + 1
    } else {
        1
    };
    let lm_head = {
        let list = runtime.compute()?;
        LmHeadDevice::load_from_packed(&ctx, list, &lm_packed, lm_max_batch)?
    };
    Ok(L0RuntimeBundle {
        ctx,
        runtime,
        catalog,
        embed_tokens_f16,
        lm_head,
    })
}

struct ResidencyPlan {
    vram_cap_bytes: u64,
    hot_cap: usize,
    hot_order_path: Option<PathBuf>,
    persisted: Option<PersistedHotOrder>,
    residency: ExpertResidencyTracker,
}

fn plan_residency_and_budget(
    ctx: &L0Context,
    ckpt: &OpenedCheckpoint,
    opts: &NemoChonkLoadOptions,
    fixed_vram_other: u64,
) -> Result<ResidencyPlan, EngineError> {
    let dims = &ckpt.dims;
    let dense_bytes = estimate_dense_bytes(&ckpt.cfg, dims);
    let one_expert_bytes = dims.one_expert_bytes();
    let global_mem = usize::try_from(ctx.device_info().total_vram_bytes).unwrap_or(usize::MAX);
    let vram_cap_bytes = compute_auto_vram_cap_bytes(
        global_mem,
        global_mem,
        opts.vram_headroom_bytes,
        opts.vram_cap_bytes
            .map_or(0, |b| usize::try_from(b).unwrap_or(usize::MAX)),
        0,
    ) as u64;
    let fixed_vram = fixed_vram_other + dense_bytes as u64 + (128 * 1024 * 1024);
    let per_slot_all_layers = (dims.num_moe * one_expert_bytes) as u64;
    let auto_hot_cap = if dims.num_moe == 0 || per_slot_all_layers == 0 {
        dims.num_experts
    } else {
        ((vram_cap_bytes.saturating_sub(fixed_vram)) / per_slot_all_layers) as usize
    }
    .min(dims.num_experts);
    let hot_cap = opts
        .hot_experts_per_layer
        .map_or(auto_hot_cap, |req| req.min(dims.num_experts));

    let hot_order_path = opts
        .kv_cache_dir
        .as_deref()
        .filter(|_| dims.num_moe > 0 && hot_cap > 0 && hot_cap < dims.num_experts)
        .map(|d| hot_order_cache_path(d, &ckpt.fingerprint));
    let persisted = hot_order_path
        .as_deref()
        .and_then(|p| try_load_persisted_hot_order(p, dims.num_moe, dims.num_experts));
    let mut residency = ExpertResidencyTracker::new(ExpertResidencyConfig {
        num_layers: dims.num_moe.max(1) as u32,
        num_experts: dims.num_experts as u32,
        hot_capacity: hot_cap as u32,
        ..ExpertResidencyConfig::default()
    })
    .map_err(|e| EngineError::Runtime(format!("ExpertResidencyTracker::new failed: {e}")))?;
    if let Some(counts) = persisted.as_ref().and_then(|p| p.counts_by_eid.as_deref()) {
        residency.seed_lifetime_counts(counts, 10_000_000);
    }

    tracing::info!(
        model = %ckpt.model_name,
        num_blocks = dims.num_blocks,
        num_gdp = dims.num_gdp,
        num_dsa = dims.num_dsa,
        num_moe = dims.num_moe,
        has_mtp = dims.has_mtp,
        hot_cap,
        num_experts = dims.num_experts,
        persisted_hot_order = persisted.is_some(),
        vram_cap_gib = format_args!("{:.2}", vram_cap_bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
        "loading NemoChonk-Nano hybrid MXFP4_G32 weights"
    );

    Ok(ResidencyPlan {
        vram_cap_bytes,
        hot_cap,
        hot_order_path,
        persisted,
        residency,
    })
}

struct UploadedWeights {
    weight_arena: DeviceArena,
    readout_w: DevSlice,
    final_norm: DevSlice,
    blocks: Vec<NemoChonkBlockWeights>,
    cold_layers: Vec<ColdMxfp4Layer>,
    mtp: Option<MtpLayerDevice>,
}

fn upload_model_weights(
    ctx: &L0Context,
    runtime: &mut L0Runtime,
    ckpt: &OpenedCheckpoint,
    loader: &SafetensorsLoader,
    state_slices: &NemoChonkStateSlices,
    plan: &mut ResidencyPlan,
) -> Result<UploadedWeights, EngineError> {
    let dims = &ckpt.dims;
    let mut cold_layers: Vec<Option<ColdMxfp4Layer>> = (0..dims.num_moe).map(|_| None).collect();
    let mut mtp_cold: Option<ColdMxfp4Layer> = None;

    let tp = {
        let list = runtime.compute()?;
        run_two_pass(
            ctx,
            list,
            DeviceArena::new(),
            Some(&ckpt.source),
            (1, 1),
            |p| {
                let readout_w = p.custom_bytes(12, || {
                    let v = load_static_read_w(loader, "wide_residual_readout.read_logit")?;
                    Ok(cast_slice(&v).to_vec())
                })?;
                let final_norm = p.norm("norm.weight", false, dims.dim)?;
                let mut trunk_ctx = TrunkLoadCtx {
                    hot_cap: plan.hot_cap,
                    residency: &mut plan.residency,
                    persisted: plan.persisted.as_ref(),
                    cold_layers: &mut cold_layers,
                };
                let blocks = load_layers(p, loader, &ckpt.cfg, dims, state_slices, &mut trunk_ctx)?;
                let mtp_dev = load_mtp(p, loader, dims, state_slices, &mut mtp_cold)?;
                Ok((readout_w, final_norm, blocks, mtp_dev))
            },
        )?
    };

    let (readout_w, final_norm, blocks, mtp_parts) = tp.value;
    let cold_layers: Vec<ColdMxfp4Layer> = cold_layers
        .into_iter()
        .enumerate()
        .map(|(i, c)| {
            c.ok_or_else(|| EngineError::Runtime(format!("missing loaded cold MXFP4 layer {i}")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mtp = match mtp_parts {
        Some(parts) => {
            let cold = mtp_cold.ok_or_else(|| {
                EngineError::Runtime("missing loaded MTP cold MXFP4 layer".into())
            })?;
            Some(MtpLayerDevice {
                norm_e: parts.norm_e,
                norm_h: parts.norm_h,
                linear_e: parts.linear_e,
                linear_h: parts.linear_h,
                out_norm: parts.out_norm,
                attn_norm: parts.attn_norm,
                dsa: parts.dsa,
                ffn_norm: parts.ffn_norm,
                moe: parts.moe,
                cold,
            })
        }
        None => None,
    };

    Ok(UploadedWeights {
        weight_arena: tp.arena,
        readout_w,
        final_norm,
        blocks,
        cold_layers,
        mtp,
    })
}

impl NemoChonkTarget {
    /// Loads a Mistral 5 (`NemoChonk`) HuggingFace Safetensors directory into hybrid VRAM + host RAM.
    pub fn load(hf_dir: &Path, opts: &NemoChonkLoadOptions) -> Result<Self, EngineError> {
        let t0 = Instant::now();
        let ckpt = open_checkpoint(hf_dir, opts)?;
        let loader = ckpt.source.as_safetensors().ok_or_else(|| {
            EngineError::Runtime("NemoChonkRunner requires a Safetensors checkpoint".into())
        })?;
        let mut l0 = init_l0_and_lm_head(loader, opts, &ckpt.dims)?;
        let (state_arena, state_slices) = alloc_state_arena(&l0.ctx, &mut l0.runtime, &ckpt.dims)?;
        let (ws_arena, ws) = alloc_workspace(&l0.ctx, &ckpt.dims)?;

        let fixed_vram_other = l0.lm_head.vram_bytes()
            + (state_arena.total_reserved_bytes() + ws_arena.total_reserved_bytes()) as u64;
        let mut plan = plan_residency_and_budget(&l0.ctx, &ckpt, opts, fixed_vram_other)?;
        let uploaded = upload_model_weights(
            &l0.ctx,
            &mut l0.runtime,
            &ckpt,
            loader,
            &state_slices,
            &mut plan,
        )?;

        let cpu_engine = CpuMoeEngine::new(opts.cpu_threads);
        let vram_used_bytes = l0.lm_head.vram_bytes()
            + (uploaded.weight_arena.total_reserved_bytes()
                + state_arena.total_reserved_bytes()
                + ws_arena.total_reserved_bytes()) as u64;
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

        tracing::info!(
            model = %ckpt.model_name,
            vram_used_gib = format_args!("{:.2}", vram_used_bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
            hot_cap = plan.hot_cap,
            load_ms = format_args!("{load_ms:.1}"),
            "NemoChonkTarget ready"
        );

        let mtp_draft_k = opts.mtp_draft_k.clamp(1, NEMOCHONK_MTP_MAX_K);
        let mtp_ctrl = MtpAdaptiveKController::new(opts.mtp_adaptive_k, mtp_draft_k)
            .with_initial_timings(39.0, 55.0, 14.0, 4.9, 4.5);

        Ok(Self {
            model_name: ckpt.model_name,
            cfg: ckpt.cfg,
            runtime: l0.runtime,
            catalog: l0.catalog,
            embed_tokens_f16: l0.embed_tokens_f16,
            max_ctx: ckpt.dims.max_ctx,
            prefill_chunk_m: ckpt.dims.prefill_chunk_m,
            hot_cap: plan.hot_cap,
            enable_eplb: opts.enable_eplb
                && plan.hot_cap > 0
                && plan.hot_cap < ckpt.dims.num_experts,
            weight_arena: uploaded.weight_arena,
            state_arena,
            ws_arena,
            readout_w: uploaded.readout_w,
            final_norm: uploaded.final_norm,
            lm_head: l0.lm_head,
            blocks: uploaded.blocks,
            cold_layers: uploaded.cold_layers,
            residency: plan.residency,
            hot_order_path: plan.hot_order_path,
            pending_promo: None,
            cpu_engine,
            mtp: uploaded.mtp,
            mtp_seq_pos: 0,
            mtp_ctrl,
            mtp_draft_k,
            ws,
            vram_used_bytes,
            vram_cap_bytes: plan.vram_cap_bytes,
            load_ms,
            seq_pos: 0,
            cached_tokens: Vec::new(),
            gdp_checkpoint_len: 0,
            gdp_checkpoint_bytes: Vec::new(),
            mtp_checkpoint_len: 0,
            mtp_checkpoint_h_last: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use xedeek_core::{
        ModelConfig, ModelFamily, NemoChonkBlock, NemoChonkConfig, NemoChonkFfnKind,
        NemoChonkMixerKind,
    };
    use xedeek_l0::{DeviceArena, DEFAULT_MAX_SLAB_BYTES};

    use super::{
        estimate_dense_bytes, plan_state_arena, plan_workspace_arena, DsaStateSlices,
        GdpSnapSlices, GdpStateSlices, NemoChonkDims, NemoChonkLoadOptions, NemoChonkWsSlices,
        NEMOCHONK_DSA_MAX_SPLITS, NEMOCHONK_MAX_TOPK, NEMOCHONK_MTP_MAX_K,
    };
    use crate::arena_upload::reserve_if;
    use crate::workspace_layout::test_support::{assert_slots_well_formed, SyntheticResolver};
    use crate::workspace_layout::{ArenaLayout, InspectPlan};

    fn test_dims(has_mtp: bool) -> (ModelConfig, NemoChonkDims) {
        let mut nc = NemoChonkConfig::DEFAULT;
        nc.num_blocks = 10;
        nc.num_sublayers = 18;
        nc.gdp_num_heads = 24;
        nc.gdp_qk_head_dim = 128;
        nc.gdp_v_head_dim = 64;
        nc.dsa_topk = 2048;
        nc.dsa_idx_heads = 4;
        nc.dsa_idx_head_dim = 128;
        nc.moe_latent_dim = 768;
        nc.mtp_depth = if has_mtp { 3 } else { 0 };
        for (i, slot) in nc.blocks.iter_mut().enumerate().take(10) {
            let mixer = if i == 4 || i == 9 {
                NemoChonkMixerKind::Dsa
            } else {
                NemoChonkMixerKind::Gdp
            };
            let ffn = match i {
                0 => NemoChonkFfnKind::Dense,
                9 => NemoChonkFfnKind::None,
                _ => NemoChonkFfnKind::Moe,
            };
            *slot = NemoChonkBlock {
                mixer,
                ffn,
                mixer_sublayer: (i * 2) as u8,
                ffn_sublayer: (i * 2 + 1) as u8,
            };
        }

        let mut cfg = ModelConfig::qwen38_flash_next();
        cfg.family = ModelFamily::NemoChonk;
        cfg.num_hidden_layers = nc.num_blocks;
        cfg.hidden_size = 3072;
        cfg.intermediate_size = 9216;
        cfg.moe_intermediate_size = 1536;
        cfg.num_attention_heads = 16;
        cfg.num_key_value_heads = 1;
        cfg.head_dim = 256;
        cfg.num_experts = 128;
        cfg.num_experts_per_tok = 8;
        cfg.max_position_embeddings = 32_768;
        cfg.nemochonk = nc;
        cfg.validate().unwrap();

        let opts = NemoChonkLoadOptions {
            max_ctx: 4096,
            prefill_chunk_m: 64,
            load_mtp: has_mtp,
            ..Default::default()
        };
        let dims = NemoChonkDims::from_config(&cfg, &opts, has_mtp);
        (cfg, dims)
    }

    #[test]
    fn workspace_plan_matches_legacy_44_slot_layout_and_snapshots() {
        for has_mtp in [false, true] {
            let (_cfg, dims) = test_dims(has_mtp);
            let m = dims.prefill_chunk_m;
            let dim = dims.dim;
            let max_groups = dims.max_groups();
            let grp_stride = dims.grp_stride();

            let mut legacy_sizes = vec![
                m * dim * 2,
                m * 3 * dim * 4,
                m * dim * 2,
                m * dim * 2,
                m * dim * 2,
                m * dims.max_qkv_dim() * 2,
                m * (dims.gdp_heads * 704) * 2,
                m * (dims.gdp_heads * 68) * 2,
                m * dims.max_mixer_mid() * 2,
                m * dim * 2,
                m * dim * 2,
                m * dims.idx_heads * dims.idx_dim * 2,
                m * dims.idx_dim * 2,
                m * dims.idx_heads.next_multiple_of(16) * 2,
                m * dims.max_ctx * 4,
                m * dims.dsa_topk * 4,
                NEMOCHONK_DSA_MAX_SPLITS * dims.n_heads * dims.head_dim * 4,
                NEMOCHONK_DSA_MAX_SPLITS * dims.n_heads * 2 * 4,
                m * dims.dense_inter * 2,
                m * dims.moe_inter * 2,
                m * dim * 2,
                m * dims.latent * 2,
                m * dims.latent * 2,
                m * dims.latent * 2,
                m * dim * 2,
                m * dims.latent * 2,
                m * dims.top_k * 4,
                m * dims.top_k * 4,
                NEMOCHONK_MAX_TOPK * 4,
                NEMOCHONK_MAX_TOPK * 4,
                m * dims.top_k * dims.moe_inter * 2,
                m * dims.top_k * dims.latent * 2,
                max_groups * 4,
                max_groups * 4,
                max_groups * grp_stride * 4,
                max_groups * grp_stride * 4,
                max_groups * grp_stride * 4,
                m * 4,
                m * dims.top_k * 4,
                m * dim * 2,
                m * dim * 2,
                m * dim * 2,
                dim * 2,
                m * dim * 2,
            ];
            assert_eq!(legacy_sizes.len(), 44);
            if has_mtp && dims.num_gdp > 0 {
                for _ in 0..dims.num_gdp {
                    legacy_sizes.push(dims.gdp_conv_bytes());
                    legacy_sizes.push(NEMOCHONK_MTP_MAX_K * dims.gdp_rec_bytes());
                }
            }

            let mut legacy_arena = DeviceArena::new();
            let legacy_allocs: Vec<_> = legacy_sizes
                .iter()
                .map(|&sz| reserve_if(&mut legacy_arena, sz > 0, sz).unwrap())
                .collect();

            let (planner, plan) = plan_workspace_arena(&dims).unwrap();
            assert_eq!(plan.fixed.named_slots().len(), 44);
            assert_eq!(plan.gdp_snaps.len(), if has_mtp { dims.num_gdp } else { 0 });
            assert_eq!(
                planner.total_reserved_bytes(),
                legacy_arena.total_reserved_bytes()
            );

            let mut all_slots = plan.fixed.named_slots();
            for sp in &plan.gdp_snaps {
                all_slots.extend(sp.named_slots());
            }
            assert_slots_well_formed(&all_slots, &legacy_sizes);
            for ((name, slot), expected) in all_slots.iter().zip(legacy_allocs.iter()) {
                assert_eq!(
                    slot.alloc(),
                    *expected,
                    "has_mtp={has_mtp}: slot `{name}` alloc diverged from legacy"
                );
            }

            // Exercise synthetic Pass-2 resolution for both fixed and snapshot layouts.
            let resolver = SyntheticResolver::for_planner(&planner, DEFAULT_MAX_SLAB_BYTES);
            let resolved = NemoChonkWsSlices::resolve(plan.fixed, &resolver).unwrap();
            assert_ne!(resolved.d_embed.addr, 0);
            assert_ne!(resolved.d_last_h.addr, 0);
            assert_ne!(resolved.d_embed.addr, resolved.d_streams.addr);
            for sp in plan.gdp_snaps {
                let snap = GdpSnapSlices::resolve(sp, &resolver).unwrap();
                assert_ne!(snap.conv.addr, 0);
                assert_ne!(snap.rec.addr, 0);
            }
        }
    }

    #[test]
    fn state_arena_plan_matches_legacy_order_and_non_overlap() {
        for has_mtp in [false, true] {
            let (_cfg, dims) = test_dims(has_mtp);
            let total_dsa = dims.num_dsa + usize::from(has_mtp);
            let mut legacy_sizes = Vec::with_capacity(dims.num_gdp * 2 + total_dsa * 3);
            for _ in 0..dims.num_gdp {
                legacy_sizes.push(dims.gdp_conv_bytes());
                legacy_sizes.push(dims.gdp_rec_bytes());
            }
            for _ in 0..total_dsa {
                legacy_sizes.push(dims.dsa_kv_bytes());
                legacy_sizes.push(dims.dsa_kv_bytes());
                legacy_sizes.push(dims.dsa_ik_bytes());
            }
            let mut legacy_arena = DeviceArena::new();
            let legacy_allocs: Vec<_> = legacy_sizes
                .iter()
                .map(|&sz| reserve_if(&mut legacy_arena, sz > 0, sz).unwrap())
                .collect();

            let (planner, plan) = plan_state_arena(&dims).unwrap();
            assert_eq!(plan.gdp.len(), dims.num_gdp);
            assert_eq!(plan.dsa.len(), dims.num_dsa);
            assert_eq!(plan.mtp_dsa.is_some(), has_mtp);
            assert_eq!(
                planner.total_reserved_bytes(),
                legacy_arena.total_reserved_bytes()
            );

            let mut all_slots = Vec::with_capacity(legacy_sizes.len());
            for g in &plan.gdp {
                all_slots.extend(g.named_slots());
            }
            for d in &plan.dsa {
                all_slots.extend(d.named_slots());
            }
            if let Some(mtp) = &plan.mtp_dsa {
                all_slots.extend(mtp.named_slots());
            }
            assert_slots_well_formed(&all_slots, &legacy_sizes);
            for ((name, slot), expected) in all_slots.iter().zip(legacy_allocs.iter()) {
                assert_eq!(slot.alloc(), *expected, "state slot `{name}` diverged");
            }

            let resolver = SyntheticResolver::for_planner(&planner, DEFAULT_MAX_SLAB_BYTES);
            for g in plan.gdp {
                let gs = GdpStateSlices::resolve(g, &resolver).unwrap();
                assert_ne!(gs.conv_state.addr, gs.rec_state.addr);
            }
            for d in plan.dsa {
                let ds = DsaStateSlices::resolve(d, &resolver).unwrap();
                assert_ne!(ds.k_cache.addr, ds.v_cache.addr);
                assert_ne!(ds.v_cache.addr, ds.ik_cache.addr);
            }
            if let Some(mtp) = plan.mtp_dsa {
                let ms = DsaStateSlices::resolve(mtp, &resolver).unwrap();
                assert_ne!(ms.k_cache.addr, 0);
            }
        }
    }

    #[test]
    fn estimate_dense_bytes_increases_with_mtp() {
        let (cfg_no, dims_no) = test_dims(false);
        let (cfg_yes, dims_yes) = test_dims(true);
        let b_no = estimate_dense_bytes(&cfg_no, &dims_no);
        let b_yes = estimate_dense_bytes(&cfg_yes, &dims_yes);
        assert!(b_no > 0);
        assert!(b_yes > b_no);
    }
}

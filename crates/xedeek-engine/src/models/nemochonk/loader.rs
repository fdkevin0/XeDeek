//! Streaming two-pass Safetensors loader for Mistral 5 (`NemoChonk`) with auto-sized
//! native `MXFP4_G32` hot VRAM pool + zero-dequant host RAM cold store.

use std::path::Path;
use std::time::Instant;

use bytemuck::cast_slice;
use xedeek_core::quant::mxfp4::Mxfp4G32Spec;
use xedeek_core::{ModelFamily, NemoChonkFfnKind, NemoChonkMixerKind, TensorDType};
use xedeek_cpu_moe::CpuMoeEngine;
use xedeek_hf::{
    inspect_model_path, load_conv1d_tap_major_f32, load_fused_qkv_q8_padded_k, load_linear,
    load_nemochonk_mxfp4_experts_layer, load_tensor_f16_bytes, pack_f32_linear, CheckpointSource,
    SafetensorsLoader,
};
use xedeek_l0::{
    DeviceArena, EventPool, KernelCatalog, KernelUnit, L0Context, L0Runtime, PinnedHostBuffer,
    DEFAULT_ARENA_ALIGNMENT,
};

use crate::arena_upload::{alloc_arena_vec, run_two_pass, WeightPass};
use crate::causal_target::DevSlice;
use crate::flash_next::prep::budget::compute_auto_vram_cap_bytes;
use crate::flash_next::verify::mtp_k::MtpAdaptiveKController;
use crate::linear_dispatch::WeightQuant;
use crate::lm_head::LmHeadDevice;
use crate::policy::hot_order::{
    hot_order_cache_path, seed_layer_hot_order, try_load_persisted_hot_order, PersistedHotOrder,
};
use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker};
use crate::EngineError;

use super::state::{
    ColdMxfp4Layer, DenseFfnWeights, DsaWeights, GdpWeights, MoeWeights, MtpLayerDevice,
    NemoChonkBlockWeights, NemoChonkLoadOptions, NemoChonkTarget, NemoChonkWorkspace, WideResConn,
    NEMOCHONK_DSA_MAX_SPLITS, NEMOCHONK_MAX_TOPK, NEMOCHONK_MTP_MAX_K, NEMOCHONK_PREFILL_CHUNK_M,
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

#[allow(
    clippy::too_many_arguments,
    reason = "loads all DSA MQA-1 and Lightning Indexer weights for one trunk or MTP block"
)]
fn load_dsa_weights(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    attn_prefix: &str,
    dim: usize,
    n_heads: usize,
    head_dim: usize,
    idx_heads: usize,
    idx_dim: usize,
    k_cache: DevSlice,
    v_cache: DevSlice,
    ik_cache: DevSlice,
) -> Result<DsaWeights, EngineError> {
    let q_dim = n_heads * head_dim;
    let qkv_dim = q_dim + 2 * head_dim;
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
    let idx_k_norm_w = p.norm(&format!("{ip}.k_norm.weight"), false, idx_dim)?;
    let idx_k_norm_b = p.norm(&format!("{ip}.k_norm.bias"), false, idx_dim)?;
    let idx_wq_b = p.linear_fixed(
        &format!("{ip}.wq_b"),
        WeightQuant::Q8G128,
        TensorDType::Q8_0,
        idx_heads * idx_dim,
        dim,
    )?;
    let idx_wk = p.linear_fixed(
        &format!("{ip}.wk"),
        WeightQuant::Q8G128,
        TensorDType::Q8_0,
        idx_dim,
        dim,
    )?;
    let padded_iw_rows = idx_heads.next_multiple_of(16);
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
        k_cache,
        v_cache,
        ik_cache,
    })
}

#[allow(
    clippy::too_many_arguments,
    reason = "loads Shortcut Latent MoE dense weights and optional hot MXFP4 expert pool slices"
)]
fn load_moe_weights(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    prefix: &str,
    has_wide_shortcut_reader: bool,
    moe_layer_idx: usize,
    dim: usize,
    latent: usize,
    inter: usize,
    num_experts: usize,
    hot_cap: usize,
    residency: Option<&mut ExpertResidencyTracker>,
    persisted: Option<&PersistedHotOrder>,
    cold_dst: &mut Option<ColdMxfp4Layer>,
) -> Result<MoeWeights, EngineError> {
    let shortcut_read_w = if has_wide_shortcut_reader {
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
    let need_seed_weights = hot_cap > 0 && hot_cap < num_experts;
    let (router_w, rw_f16) = if need_seed_weights {
        p.f16_and_keep(&format!("{prefix}.gate.weight"), num_experts * dim)?
    } else {
        (
            p.f16(&format!("{prefix}.gate.weight"), num_experts * dim)?,
            Vec::new(),
        )
    };
    let has_bias = loader.has(&format!("{prefix}.router_biases"));
    let (router_bias, rb_vals) = if need_seed_weights {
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
        latent,
        dim,
    )?;
    let expert_norm = p.norm(
        &format!("{prefix}.routed_expert_norm.weight"),
        false,
        latent,
    )?;
    let up_proj = p.linear_fixed(
        &format!("{prefix}.routed_expert_up_proj"),
        WeightQuant::Q8G128,
        TensorDType::Q8_0,
        dim,
        latent,
    )?;
    let shared_w1 = p.linear_fixed(
        &format!("{prefix}.shared_experts.w1"),
        WeightQuant::Q8G128,
        TensorDType::Q8_0,
        inter,
        dim,
    )?;
    let shared_w2 = p.linear_fixed(
        &format!("{prefix}.shared_experts.w2"),
        WeightQuant::Q8G128,
        TensorDType::Q8_0,
        dim,
        inter,
    )?;

    let w1_qw_u32 = Mxfp4G32Spec::qweight_u32_count(inter, latent);
    let w1_sc_u8 = Mxfp4G32Spec::scale_u8_count(inter, latent);
    let w2_qw_u32 = Mxfp4G32Spec::qweight_u32_count(latent, inter);
    let w2_sc_u8 = Mxfp4G32Spec::scale_u8_count(latent, inter);

    let a_w1_qw = p.step_alloc(hot_cap * w1_qw_u32 * 4)?;
    let a_w1_sc = p.step_alloc(hot_cap * w1_sc_u8)?;
    let a_w2_qw = p.step_alloc(hot_cap * w2_qw_u32 * 4)?;
    let a_w2_sc = p.step_alloc(hot_cap * w2_sc_u8)?;

    let (hot_w1_qw, hot_w1_sc, hot_w2_qw, hot_w2_sc) = if p.is_upload() {
        let ex = load_nemochonk_mxfp4_experts_layer(loader, prefix, num_experts, inter, latent)?;
        let slices = if hot_cap > 0 {
            let res = residency.ok_or_else(|| {
                EngineError::Runtime("missing residency tracker for hot MoE layer".into())
            })?;
            if hot_cap == num_experts {
                let id_order: Vec<u32> = (0..num_experts as u32).collect();
                res.init_hot_order(moe_layer_idx as u32, &id_order)?;
            } else {
                seed_layer_hot_order(
                    res,
                    moe_layer_idx,
                    num_experts,
                    dim,
                    &rw_f16,
                    rb_vals.as_deref(),
                    persisted,
                )?;
            }
            drop((rw_f16, rb_vals));
            let owners = res.slot_owner(moe_layer_idx as u32)?;
            let mut h_w1_qw = Vec::with_capacity(hot_cap * w1_qw_u32);
            let mut h_w1_sc = Vec::with_capacity(hot_cap * w1_sc_u8);
            let mut h_w2_qw = Vec::with_capacity(hot_cap * w2_qw_u32);
            let mut h_w2_sc = Vec::with_capacity(hot_cap * w2_sc_u8);
            for &eid_u32 in owners {
                let eid = eid_u32 as usize;
                h_w1_qw.extend_from_slice(&ex.w1_qw[eid * w1_qw_u32..(eid + 1) * w1_qw_u32]);
                h_w1_sc.extend_from_slice(&ex.w1_sc[eid * w1_sc_u8..(eid + 1) * w1_sc_u8]);
                h_w2_qw.extend_from_slice(&ex.w2_qw[eid * w2_qw_u32..(eid + 1) * w2_qw_u32]);
                h_w2_sc.extend_from_slice(&ex.w2_sc[eid * w2_sc_u8..(eid + 1) * w2_sc_u8]);
            }
            (
                p.upload_alloc(a_w1_qw, cast_slice(&h_w1_qw))?,
                p.upload_alloc(a_w1_sc, &h_w1_sc)?,
                p.upload_alloc(a_w2_qw, cast_slice(&h_w2_qw))?,
                p.upload_alloc(a_w2_sc, &h_w2_sc)?,
            )
        } else {
            (
                DevSlice::null(),
                DevSlice::null(),
                DevSlice::null(),
                DevSlice::null(),
            )
        };
        *cold_dst = Some(ColdMxfp4Layer {
            w1_qw: ex.w1_qw,
            w1_sc: ex.w1_sc,
            w2_qw: ex.w2_qw,
            w2_sc: ex.w2_sc,
        });
        slices
    } else {
        (
            DevSlice::null(),
            DevSlice::null(),
            DevSlice::null(),
            DevSlice::null(),
        )
    };

    Ok(MoeWeights {
        moe_layer_idx,
        shortcut_read_w,
        shortcut_norm,
        router_w,
        router_bias,
        down_proj,
        expert_norm,
        up_proj,
        shared_w1,
        shared_w2,
        hot_w1_qw,
        hot_w1_sc,
        hot_w2_qw,
        hot_w2_sc,
    })
}

impl NemoChonkTarget {
    /// Loads a Mistral 5 (`NemoChonk`) HuggingFace Safetensors directory into hybrid VRAM + host RAM.
    pub fn load(hf_dir: &Path, opts: &NemoChonkLoadOptions) -> Result<Self, EngineError> {
        let t0 = Instant::now();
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

        let nc = cfg.nemochonk;
        let dim = cfg.hidden_size as usize;
        let dense_inter = cfg.intermediate_size as usize;
        let moe_inter = cfg.moe_intermediate_size as usize;
        let latent = nc.moe_latent_dim as usize;
        let n_heads = cfg.num_attention_heads as usize;
        let head_dim = cfg.head_dim as usize;
        let gdp_heads = nc.gdp_num_heads as usize;
        let idx_heads = nc.dsa_idx_heads as usize;
        let idx_dim = nc.dsa_idx_head_dim as usize;
        let num_experts = cfg.num_experts as usize;
        let top_k = cfg.num_experts_per_tok as usize;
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
        let max_ctx = opts.max_ctx.clamp(16, cfg.max_position_embeddings as usize);
        let prefill_chunk_m = opts.prefill_chunk_m.clamp(1, NEMOCHONK_PREFILL_CHUNK_M);
        let has_mtp =
            opts.load_mtp && manifest.has_embedded_mtp && loader.has("mtp_layers.0.gate.weight");
        let total_dsa = num_dsa + usize::from(has_mtp);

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

        // 1. Embeddings stay in host RAM (`1.50 GiB`, `0 B` VRAM).
        let (_, embed_tokens_f16) = load_tensor_f16_bytes(loader, "tok_embeddings.weight")?;

        // 2. LM head (`output.weight` -> Q8_0 with FP32 logits; `max_batch=4` when MTP enabled).
        let lm_packed = load_linear(loader, "output", TensorDType::Q8_0, (1, 1))?;
        let lm_max_batch = if has_mtp { NEMOCHONK_MTP_MAX_K + 1 } else { 1 };
        let lm_head = {
            let list = runtime.compute()?;
            LmHeadDevice::load_from_packed(&ctx, list, &lm_packed, lm_max_batch)?
        };
        drop(lm_packed);

        // 3. Allocate state arena (32 GDP conv+rec states + (8 + mtp) DSA planar FP16 KV + IK caches).
        let gdp_conv_bytes = 4 * gdp_heads * 704 * 2;
        let gdp_rec_bytes = gdp_heads * 64 * 128 * 4;
        let dsa_kv_bytes = max_ctx * head_dim * 2;
        let dsa_ik_bytes = max_ctx * idx_dim * 2;

        let mut state_sizes = Vec::with_capacity(num_gdp * 2 + total_dsa * 3);
        for _ in 0..num_gdp {
            state_sizes.push(gdp_conv_bytes);
            state_sizes.push(gdp_rec_bytes);
        }
        for _ in 0..total_dsa {
            state_sizes.push(dsa_kv_bytes);
            state_sizes.push(dsa_kv_bytes);
            state_sizes.push(dsa_ik_bytes);
        }
        let (mut state_arena, state_slices) =
            alloc_arena_vec(&ctx, DeviceArena::new(), &state_sizes)?;
        {
            let list = runtime.compute()?;
            state_arena.for_each_slab_mut(|slab| list.fill_zero(slab, None, &[]))?;
            list.synchronize()?;
        }

        // 4. Allocate workspace arena.
        let max_qkv_dim = (gdp_heads * 704).max(n_heads * head_dim + 2 * head_dim);
        let max_mixer_mid = (gdp_heads * 64).max(n_heads * head_dim);
        let max_groups = (prefill_chunk_m * top_k).min(num_experts);
        let grp_stride = prefill_chunk_m;
        let mut ws_sizes = vec![
            prefill_chunk_m * dim * 2,                            // d_embed
            prefill_chunk_m * 3 * dim * 4,                        // d_streams (FP32)
            prefill_chunk_m * dim * 2,                            // d_attn_in
            prefill_chunk_m * dim * 2,                            // d_shortcut_in
            prefill_chunk_m * dim * 2,                            // d_ffn_in
            prefill_chunk_m * max_qkv_dim * 2,                    // d_qkv
            prefill_chunk_m * (gdp_heads * 704) * 2,              // d_qkv_conv
            prefill_chunk_m * (gdp_heads * 68) * 2,               // d_dbg
            prefill_chunk_m * max_mixer_mid * 2,                  // d_mixer_mid
            prefill_chunk_m * dim * 2,                            // d_mixer_out
            prefill_chunk_m * dim * 2,                            // d_idx_q_norm
            prefill_chunk_m * idx_heads * idx_dim * 2,            // d_idx_q
            prefill_chunk_m * idx_dim * 2,                        // d_idx_k_raw
            prefill_chunk_m * idx_heads.next_multiple_of(16) * 2, // d_idx_w
            prefill_chunk_m * max_ctx * 4,                        // d_idx_scores
            prefill_chunk_m * (nc.dsa_topk as usize) * 4,         // d_idx_topk
            NEMOCHONK_DSA_MAX_SPLITS * n_heads * head_dim * 4,    // d_dsa_part_o
            NEMOCHONK_DSA_MAX_SPLITS * n_heads * 2 * 4,           // d_dsa_part_ml
            prefill_chunk_m * dense_inter * 2,                    // d_dense_mid
            prefill_chunk_m * moe_inter * 2,                      // d_shared_mid
            prefill_chunk_m * dim * 2,                            // d_shared_out
            prefill_chunk_m * latent * 2,                         // d_latent_in
            prefill_chunk_m * latent * 2,                         // d_latent_out
            prefill_chunk_m * latent * 2,                         // d_latent_norm
            prefill_chunk_m * dim * 2,                            // d_routed_out
            prefill_chunk_m * latent * 2,                         // d_y_cpu
            prefill_chunk_m * top_k * 4,                          // d_router_ids
            prefill_chunk_m * top_k * 4,                          // d_router_wts
            NEMOCHONK_MAX_TOPK * 4,                               // d_hot_ids
            NEMOCHONK_MAX_TOPK * 4,                               // d_hot_wts
            prefill_chunk_m * top_k * moe_inter * 2,              // d_moe_mid
            prefill_chunk_m * top_k * latent * 2,                 // d_moe_pair_out
            max_groups * 4,                                       // d_grp_slots
            max_groups * 4,                                       // d_grp_cnt
            max_groups * grp_stride * 4,                          // d_grp_tok_ids
            max_groups * grp_stride * 4,                          // d_grp_pair_ids
            max_groups * grp_stride * 4,                          // d_grp_wts
            prefill_chunk_m * 4,                                  // d_tok_cnt
            prefill_chunk_m * top_k * 4,                          // d_tok_pair_ids
            prefill_chunk_m * dim * 2,                            // d_mtp_x
            prefill_chunk_m * dim * 2,                            // d_mtp_res
            prefill_chunk_m * dim * 2,                            // d_mtp_h_a
            dim * 2,                                              // d_mtp_h_b
            prefill_chunk_m * dim * 2,                            // d_last_h
        ];
        let snap_base = ws_sizes.len();
        if has_mtp && num_gdp > 0 {
            for _ in 0..num_gdp {
                ws_sizes.push(gdp_conv_bytes);
                ws_sizes.push(NEMOCHONK_MTP_MAX_K * gdp_rec_bytes);
            }
        }
        let (ws_arena, ws_slices) = alloc_arena_vec(&ctx, DeviceArena::new(), &ws_sizes)?;
        let [d_embed, d_streams, d_attn_in, d_shortcut_in, d_ffn_in, d_qkv, d_qkv_conv, d_dbg, d_mixer_mid, d_mixer_out, d_idx_q_norm, d_idx_q, d_idx_k_raw, d_idx_w, d_idx_scores, d_idx_topk, d_dsa_part_o, d_dsa_part_ml, d_dense_mid, d_shared_mid, d_shared_out, d_latent_in, d_latent_out, d_latent_norm, d_routed_out, d_y_cpu, d_router_ids, d_router_wts, d_hot_ids, d_hot_wts, d_moe_mid, d_moe_pair_out, d_grp_slots, d_grp_cnt, d_grp_tok_ids, d_grp_pair_ids, d_grp_wts, d_tok_cnt, d_tok_pair_ids, d_mtp_x, d_mtp_res, d_mtp_h_a, d_mtp_h_b, d_last_h]: [DevSlice; 44] =
            ws_slices[..snap_base].try_into().map_err(|_| {
                EngineError::Runtime("workspace slice count mismatch".into())
            })?;
        let (d_gdp_conv_snaps, d_gdp_rec_snaps) = if has_mtp && num_gdp > 0 {
            let mut conv_snaps = Vec::with_capacity(num_gdp);
            let mut rec_snaps = Vec::with_capacity(num_gdp);
            for i in 0..num_gdp {
                conv_snaps.push(ws_slices[snap_base + i * 2]);
                rec_snaps.push(ws_slices[snap_base + i * 2 + 1]);
            }
            (conv_snaps, rec_snaps)
        } else {
            (Vec::new(), Vec::new())
        };

        // 5. Compute exact dense weight VRAM footprint to auto-size `hot_cap` cleanly.
        let mut dense_bytes = align_up(12) + align_up(dim * 4);
        for &blk in nc.blocks.iter().take(num_blocks) {
            dense_bytes += 3 * align_up(12) + align_up(dim * 4);
            match blk.mixer {
                NemoChonkMixerKind::Gdp => {
                    dense_bytes += q8_linear_bytes(gdp_heads * 704, dim)
                        + q8_linear_bytes(gdp_heads * 68, dim)
                        + align_up(4 * gdp_heads * 704 * 4)
                        + 2 * align_up(gdp_heads * 4)
                        + align_up(gdp_heads * 64 * 4)
                        + q8_linear_bytes(dim, gdp_heads * 64);
                }
                NemoChonkMixerKind::Dsa => {
                    let q_dim = n_heads * head_dim;
                    dense_bytes += q8_linear_bytes(q_dim + 2 * head_dim, dim)
                        + q8_linear_bytes(dim, q_dim)
                        + 2 * align_up(dim * 4)
                        + 2 * align_up(idx_dim * 4)
                        + q8_linear_bytes(idx_heads * idx_dim, dim)
                        + q8_linear_bytes(idx_dim, dim)
                        + q8_linear_bytes(idx_heads.next_multiple_of(16), dim);
                }
            }
            match blk.ffn {
                NemoChonkFfnKind::None => {}
                NemoChonkFfnKind::Dense => {
                    dense_bytes += 3 * align_up(12)
                        + align_up(dim * 4)
                        + q8_linear_bytes(dense_inter, dim)
                        + q8_linear_bytes(dim, dense_inter);
                }
                NemoChonkFfnKind::Moe => {
                    dense_bytes += 4 * align_up(12)
                        + 2 * align_up(dim * 4)
                        + align_up(num_experts * dim * 2)
                        + align_up(num_experts * 4)
                        + q8_linear_bytes(latent, dim)
                        + align_up(latent * 4)
                        + q8_linear_bytes(dim, latent)
                        + q8_linear_bytes(moe_inter, dim)
                        + q8_linear_bytes(dim, moe_inter);
                }
            }
        }
        if has_mtp {
            let q_dim = n_heads * head_dim;
            dense_bytes += 6 * align_up(dim * 4)
                + 2 * q8_linear_bytes(dim, dim)
                + q8_linear_bytes(q_dim + 2 * head_dim, dim)
                + q8_linear_bytes(dim, q_dim)
                + 2 * align_up(dim * 4)
                + 2 * align_up(idx_dim * 4)
                + q8_linear_bytes(idx_heads * idx_dim, dim)
                + q8_linear_bytes(idx_dim, dim)
                + q8_linear_bytes(idx_heads.next_multiple_of(16), dim)
                + align_up(num_experts * dim * 2)
                + align_up(num_experts * 4)
                + q8_linear_bytes(latent, dim)
                + align_up(latent * 4)
                + q8_linear_bytes(dim, latent)
                + q8_linear_bytes(moe_inter, dim)
                + q8_linear_bytes(dim, moe_inter);
        }

        let w1_qw_b = Mxfp4G32Spec::qweight_u32_count(moe_inter, latent) * 4;
        let w1_sc_b = Mxfp4G32Spec::scale_u8_count(moe_inter, latent);
        let w2_qw_b = Mxfp4G32Spec::qweight_u32_count(latent, moe_inter) * 4;
        let w2_sc_b = Mxfp4G32Spec::scale_u8_count(latent, moe_inter);
        let one_expert_bytes = w1_qw_b + w1_sc_b + w2_qw_b + w2_sc_b;

        let global_mem = usize::try_from(ctx.device_info().total_vram_bytes).unwrap_or(usize::MAX);
        let vram_cap_bytes = compute_auto_vram_cap_bytes(
            global_mem,
            global_mem,
            opts.vram_headroom_bytes,
            opts.vram_cap_bytes
                .map_or(0, |b| usize::try_from(b).unwrap_or(usize::MAX)),
            0,
        ) as u64;
        let fixed_vram = lm_head.vram_bytes()
            + (state_arena.total_reserved_bytes() + ws_arena.total_reserved_bytes() + dense_bytes)
                as u64
            + (128 * 1024 * 1024);
        let per_slot_all_layers = (num_moe * one_expert_bytes) as u64;
        let auto_hot_cap = if num_moe == 0 || per_slot_all_layers == 0 {
            num_experts
        } else {
            ((vram_cap_bytes.saturating_sub(fixed_vram)) / per_slot_all_layers) as usize
        }
        .min(num_experts);
        let hot_cap = opts
            .hot_experts_per_layer
            .map_or(auto_hot_cap, |req| req.min(num_experts));

        let hot_order_path = opts
            .kv_cache_dir
            .as_deref()
            .filter(|_| num_moe > 0 && hot_cap > 0 && hot_cap < num_experts)
            .map(|d| hot_order_cache_path(d, &manifest.fingerprint));
        let persisted = hot_order_path
            .as_deref()
            .and_then(|p| try_load_persisted_hot_order(p, num_moe, num_experts));
        let mut residency = ExpertResidencyTracker::new(ExpertResidencyConfig {
            num_layers: num_moe.max(1) as u32,
            num_experts: num_experts as u32,
            hot_capacity: hot_cap as u32,
            ..ExpertResidencyConfig::default()
        })
        .map_err(|e| EngineError::Runtime(format!("ExpertResidencyTracker::new failed: {e}")))?;
        if let Some(counts) = persisted.as_ref().and_then(|p| p.counts_by_eid.as_deref()) {
            residency.seed_lifetime_counts(counts, 10_000_000);
        }

        tracing::info!(
            model = %model_name,
            num_blocks,
            num_gdp,
            num_dsa,
            num_moe,
            has_mtp,
            hot_cap,
            num_experts,
            persisted_hot_order = persisted.is_some(),
            vram_cap_gib = format_args!("{:.2}", vram_cap_bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
            "loading NemoChonk-Nano hybrid MXFP4_G32 weights"
        );

        // 6. Two-pass weight reserve & streaming upload.
        let mut cold_layers: Vec<Option<ColdMxfp4Layer>> = (0..num_moe).map(|_| None).collect();
        let mut mtp_cold: Option<ColdMxfp4Layer> = None;

        let tp = {
            let list = runtime.compute()?;
            run_two_pass(&ctx, list, DeviceArena::new(), Some(&source), (1, 1), |p| {
                let readout_w = p.custom_bytes(12, || {
                    let v = load_static_read_w(loader, "wide_residual_readout.read_logit")?;
                    Ok(cast_slice(&v).to_vec())
                })?;
                let final_norm = p.norm("norm.weight", false, dim)?;

                let mut blocks = Vec::with_capacity(num_blocks);
                let mut gdp_idx = 0usize;
                let mut dsa_idx = 0usize;
                let mut moe_idx = 0usize;

                for b in 0..num_blocks {
                    let blk = nc.blocks[b];
                    let mp = format!("layers.{}", blk.mixer_sublayer);
                    let fp = format!("layers.{}", blk.ffn_sublayer);

                    let attn_conn = load_wide_conn(
                        p,
                        loader,
                        &format!("{mp}.attention_connection"),
                        nc.wide_residual_max_forget,
                    )?;
                    let attn_norm = p.norm(&format!("{mp}.attention_norm.weight"), false, dim)?;

                    let (gdp, dsa) = match blk.mixer {
                        NemoChonkMixerKind::Gdp => {
                            let ap = format!("{mp}.attention");
                            let wqkv =
                                p.custom_packed(WeightQuant::Q8G128, gdp_heads * 704, dim, || {
                                    Ok(load_fused_qkv_q8_padded_k(
                                        loader,
                                        &format!("{ap}.wq"),
                                        &format!("{ap}.wk"),
                                        &format!("{ap}.wv"),
                                        dim,
                                    )?)
                                })?;
                            let w_dbg =
                                p.custom_packed(WeightQuant::Q8G128, gdp_heads * 68, dim, || {
                                    Ok(load_fused_qkv_q8_padded_k(
                                        loader,
                                        &format!("{ap}.w_decay"),
                                        &format!("{ap}.w_beta"),
                                        &format!("{ap}.wo_gate"),
                                        dim,
                                    )?)
                                })?;
                            let qkv_conv_w = p.custom_bytes(4 * gdp_heads * 704 * 4, || {
                                load_fused_gdp_conv_w(loader, &ap)
                            })?;
                            let a_log = p.f32(&format!("{ap}.decay.A_log"), gdp_heads)?;
                            let dt_bias = p.f32(&format!("{ap}.decay.dt_bias"), gdp_heads)?;
                            let o_norm =
                                p.norm(&format!("{ap}.o_norm.weight"), false, gdp_heads * 64)?;
                            let wo = p.linear_fixed(
                                &format!("{ap}.wo"),
                                WeightQuant::Q8G128,
                                TensorDType::Q8_0,
                                dim,
                                gdp_heads * 64,
                            )?;
                            let conv_state = state_slices[gdp_idx * 2];
                            let rec_state = state_slices[gdp_idx * 2 + 1];
                            gdp_idx += 1;
                            (
                                Some(GdpWeights {
                                    wqkv,
                                    w_dbg,
                                    qkv_conv_w,
                                    a_log,
                                    dt_bias,
                                    o_norm,
                                    wo,
                                    conv_state,
                                    rec_state,
                                }),
                                None,
                            )
                        }
                        NemoChonkMixerKind::Dsa => {
                            let base = num_gdp * 2 + dsa_idx * 3;
                            dsa_idx += 1;
                            let dsa_w = load_dsa_weights(
                                p,
                                loader,
                                &format!("{mp}.attention"),
                                dim,
                                n_heads,
                                head_dim,
                                idx_heads,
                                idx_dim,
                                state_slices[base],
                                state_slices[base + 1],
                                state_slices[base + 2],
                            )?;
                            (None, Some(dsa_w))
                        }
                    };

                    let (ffn_conn, ffn_norm, dense_ffn, moe) = match blk.ffn {
                        NemoChonkFfnKind::None => (None, DevSlice::null(), None, None),
                        NemoChonkFfnKind::Dense => {
                            let fc = load_wide_conn(
                                p,
                                loader,
                                &format!("{fp}.ffn_connection"),
                                nc.wide_residual_max_forget,
                            )?;
                            let fn_w = p.norm(&format!("{fp}.ffn_norm.weight"), false, dim)?;
                            let w1 = p.linear_fixed(
                                &format!("{fp}.ffn.ffn.w1"),
                                WeightQuant::Q8G128,
                                TensorDType::Q8_0,
                                dense_inter,
                                dim,
                            )?;
                            let w2 = p.linear_fixed(
                                &format!("{fp}.ffn.ffn.w2"),
                                WeightQuant::Q8G128,
                                TensorDType::Q8_0,
                                dim,
                                dense_inter,
                            )?;
                            (Some(fc), fn_w, Some(DenseFfnWeights { w1, w2 }), None)
                        }
                        NemoChonkFfnKind::Moe => {
                            let fc = load_wide_conn(
                                p,
                                loader,
                                &format!("{fp}.ffn_connection"),
                                nc.wide_residual_max_forget,
                            )?;
                            let fn_w = p.norm(&format!("{fp}.ffn_norm.weight"), false, dim)?;
                            let cur_moe = moe_idx;
                            moe_idx += 1;
                            let mw = load_moe_weights(
                                p,
                                loader,
                                &fp,
                                true,
                                cur_moe,
                                dim,
                                latent,
                                moe_inter,
                                num_experts,
                                hot_cap,
                                Some(&mut residency),
                                persisted.as_ref(),
                                &mut cold_layers[cur_moe],
                            )?;
                            (Some(fc), fn_w, None, Some(mw))
                        }
                    };

                    blocks.push(NemoChonkBlockWeights {
                        mixer_kind: blk.mixer,
                        ffn_kind: blk.ffn,
                        attn_conn,
                        attn_norm,
                        gdp,
                        dsa,
                        ffn_conn,
                        ffn_norm,
                        dense_ffn,
                        moe,
                    });
                }

                // Optional embedded Depth-3 MoE MTP layer (`mtp_layers.0`).
                let mtp_dev = if has_mtp {
                    let norm_e = p.norm("mtp_norm_e.weight", false, dim)?;
                    let norm_h = p.norm("mtp_norm_h.weight", false, dim)?;
                    let linear_e = p.custom_packed(WeightQuant::Q8G128, dim, dim, || {
                        let (_, full) = loader.load_f32("mtp_linear.weight")?;
                        if full.len() != 2 * dim * dim {
                            return Err(EngineError::Runtime(format!(
                                "mtp_linear.weight expected {} elements, got {}",
                                2 * dim * dim,
                                full.len()
                            )));
                        }
                        let mut we = vec![0.0f32; dim * dim];
                        for r in 0..dim {
                            we[r * dim..(r + 1) * dim]
                                .copy_from_slice(&full[r * 2 * dim..r * 2 * dim + dim]);
                        }
                        Ok(pack_f32_linear(&we, dim, dim, TensorDType::Q8_0)?)
                    })?;
                    let linear_h = p.custom_packed(WeightQuant::Q8G128, dim, dim, || {
                        let (_, full) = loader.load_f32("mtp_linear.weight")?;
                        if full.len() != 2 * dim * dim {
                            return Err(EngineError::Runtime(format!(
                                "mtp_linear.weight expected {} elements, got {}",
                                2 * dim * dim,
                                full.len()
                            )));
                        }
                        let mut wh = vec![0.0f32; dim * dim];
                        for r in 0..dim {
                            wh[r * dim..(r + 1) * dim]
                                .copy_from_slice(&full[r * 2 * dim + dim..(r + 1) * 2 * dim]);
                        }
                        Ok(pack_f32_linear(&wh, dim, dim, TensorDType::Q8_0)?)
                    })?;
                    let out_norm = p.norm("mtp_norm.weight", false, dim)?;
                    let attn_norm = p.norm("mtp_layers.0.attention_norm.weight", false, dim)?;
                    let base = num_gdp * 2 + num_dsa * 3;
                    let dsa_w = load_dsa_weights(
                        p,
                        loader,
                        "mtp_layers.0.attention",
                        dim,
                        n_heads,
                        head_dim,
                        idx_heads,
                        idx_dim,
                        state_slices[base],
                        state_slices[base + 1],
                        state_slices[base + 2],
                    )?;
                    let ffn_norm = p.norm("mtp_layers.0.ffn_norm.weight", false, dim)?;
                    let moe_w = load_moe_weights(
                        p,
                        loader,
                        "mtp_layers.0",
                        false,
                        usize::MAX,
                        dim,
                        latent,
                        moe_inter,
                        num_experts,
                        0,
                        None,
                        None,
                        &mut mtp_cold,
                    )?;
                    Some((
                        norm_e, norm_h, linear_e, linear_h, out_norm, attn_norm, dsa_w, ffn_norm,
                        moe_w,
                    ))
                } else {
                    None
                };

                Ok((readout_w, final_norm, blocks, mtp_dev))
            })?
        };

        let weight_arena = tp.arena;
        let (readout_w, final_norm, blocks, mtp_parts) = tp.value;
        let cold_layers: Vec<ColdMxfp4Layer> = cold_layers
            .into_iter()
            .enumerate()
            .map(|(i, c)| {
                c.ok_or_else(|| {
                    EngineError::Runtime(format!("missing loaded cold MXFP4 layer {i}"))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;

        let mtp = match mtp_parts {
            Some((norm_e, norm_h, linear_e, linear_h, out_norm, attn_norm, dsa, ffn_norm, moe)) => {
                let cold = mtp_cold.ok_or_else(|| {
                    EngineError::Runtime("missing loaded MTP cold MXFP4 layer".into())
                })?;
                Some(MtpLayerDevice {
                    norm_e,
                    norm_h,
                    linear_e,
                    linear_h,
                    out_norm,
                    attn_norm,
                    dsa,
                    ffn_norm,
                    moe,
                    cold,
                })
            }
            None => None,
        };

        // 7. CPU MoE engine + pinned host staging buffers.
        let cpu_engine = CpuMoeEngine::new(opts.cpu_threads);

        let grp_meta_bytes = (max_groups * 2
            + max_groups * grp_stride * 3
            + prefill_chunk_m
            + prefill_chunk_m * top_k)
            * 4;
        let ev_pool = EventPool::new(&ctx, 4)?;
        let ev_route = ev_pool.create_event()?;
        let ev_hot_moe = ev_pool.create_event()?;
        let ev_promo = ev_pool.create_event()?;

        let ws = NemoChonkWorkspace {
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
            d_gdp_conv_snaps,
            d_gdp_rec_snaps,
            h_embed_stage: PinnedHostBuffer::alloc_aligned(&ctx, prefill_chunk_m.max(6) * dim * 2)?,
            h_router_ids: PinnedHostBuffer::alloc_aligned(&ctx, prefill_chunk_m * top_k * 4)?,
            h_router_wts: PinnedHostBuffer::alloc_aligned(&ctx, prefill_chunk_m * top_k * 4)?,
            h_latent_in: PinnedHostBuffer::alloc_aligned(&ctx, prefill_chunk_m * latent * 2)?,
            h_y_cpu: PinnedHostBuffer::alloc_aligned(&ctx, prefill_chunk_m * latent * 2)?,
            h_hot_ids: PinnedHostBuffer::alloc_aligned(&ctx, NEMOCHONK_MAX_TOPK * 4)?,
            h_hot_wts: PinnedHostBuffer::alloc_aligned(&ctx, NEMOCHONK_MAX_TOPK * 4)?,
            h_grp_meta: PinnedHostBuffer::alloc_aligned(&ctx, grp_meta_bytes.max(256))?,
            h_promo_stage: PinnedHostBuffer::alloc_aligned(&ctx, one_expert_bytes.max(256))?,
            h_gdp_ckpt_stage: PinnedHostBuffer::alloc_aligned(
                &ctx,
                gdp_rec_bytes.max(gdp_conv_bytes).max(256),
            )?,
            _ev_pool: ev_pool,
            ev_route,
            ev_hot_moe,
            ev_promo,
        };

        let vram_used_bytes = lm_head.vram_bytes()
            + (weight_arena.total_reserved_bytes()
                + state_arena.total_reserved_bytes()
                + ws_arena.total_reserved_bytes()) as u64;
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

        tracing::info!(
            model = %model_name,
            vram_used_gib = format_args!("{:.2}", vram_used_bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
            hot_cap,
            load_ms = format_args!("{load_ms:.1}"),
            "NemoChonkTarget ready"
        );

        let mtp_draft_k = opts.mtp_draft_k.clamp(1, NEMOCHONK_MTP_MAX_K);
        let mtp_ctrl = MtpAdaptiveKController::new(opts.mtp_adaptive_k, mtp_draft_k)
            .with_initial_timings(39.0, 55.0, 14.0, 4.9, 4.5);

        Ok(Self {
            model_name,
            cfg,
            runtime,
            catalog,
            embed_tokens_f16,
            max_ctx,
            prefill_chunk_m,
            hot_cap,
            enable_eplb: opts.enable_eplb && hot_cap > 0 && hot_cap < num_experts,
            weight_arena,
            state_arena,
            ws_arena,
            readout_w,
            final_norm,
            lm_head,
            blocks,
            cold_layers,
            residency,
            hot_order_path,
            pending_promo: None,
            cpu_engine,
            mtp,
            mtp_seq_pos: 0,
            mtp_ctrl,
            mtp_draft_k,
            ws,
            vram_used_bytes,
            vram_cap_bytes,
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

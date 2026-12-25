//! Streaming two-pass [`ModelPlan`]-driven Safetensors loader for Mistral 5 (`NemoChonk`)
//! with auto-sized native `MXFP4_G32` hot VRAM pool + zero-dequant host RAM cold store.

use std::path::Path;
use std::time::Instant;

use bytemuck::cast_slice;
use xedeek_core::arch::{
    ChannelMixerSpec, EngineRoute, ModelPlan, TensorNamingSpec, TokenMixerSpec,
};
use xedeek_core::{ModelConfig, NemoChonkFfnKind, NemoChonkMixerKind, TensorDType};
use xedeek_hf::{
    load_conv1d_tap_major_f32, load_fused_qkv_q8_padded_k, load_nemochonk_mxfp4_experts_layer,
    pack_f32_linear, SafetensorsLoader,
};
use xedeek_l0::{
    DeviceArena, KernelCatalog, KernelUnit, L0Context, L0Runtime, PinnedHostBuffer,
    DEFAULT_ARENA_ALIGNMENT,
};

use crate::arena_upload::{run_two_pass, WeightPass};
use crate::causal_target::{upload_bytes_arena, DevSlice, ExpertQuant};
use crate::linear_dispatch::{LinearWeight, WeightQuant};
use crate::model_loader::{load_embed_and_lm_head, open_routed_safetensors, plan_moe_vram_budget};
use crate::moe::{
    alloc_hot_experts, HotExpertSlices, MoeActivation, MoeExecConfig, MoeExecMode, MoeExecutor,
    OwnedLayerExperts,
};
use crate::policy::hot_order::{
    hot_order_cache_path, seed_layer_hot_order, try_load_persisted_hot_order, PersistedHotOrder,
};
use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker};
use crate::spec_driver::MtpAdaptiveKController;
use crate::EngineError;

use super::{
    plan_state_arena, plan_workspace_arena, DenseFfnWeights, DsaStateSlices, DsaWeights,
    GdpSnapSlices, GdpStateSlices, GdpWeights, MoeWeights, MtpDeviceWeights, MtpLayerDevice,
    NemoChonkBlockWeights, NemoChonkDims, NemoChonkFfnWeights, NemoChonkLoadOptions,
    NemoChonkMixerWeights, NemoChonkTarget, NemoChonkWorkspace, NemoChonkWsSlices,
    StateArenaSlices, WideResConn, NEMOCHONK_MTP_MAX_K,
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

#[inline]
fn q8_lin(
    p: &mut WeightPass<'_>,
    key: &str,
    rows: usize,
    cols: usize,
) -> Result<LinearWeight, EngineError> {
    p.linear_fixed(key, WeightQuant::Q8G128, TensorDType::Q8_0, rows, cols)
}

fn load_wide_vec(
    loader: &SafetensorsLoader,
    key: &str,
    map: impl Fn(f32) -> f32,
) -> Result<Vec<u8>, EngineError> {
    let (_, v) = loader.load_f32(key)?;
    if v.len() != 3 {
        return Err(EngineError::Runtime(format!(
            "{key} expected 3 elements, got {}",
            v.len()
        )));
    }
    Ok(cast_slice(&[map(v[0]), map(v[1]), map(v[2])]).to_vec())
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn load_wide_conn(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    prefix: &str,
    max_forget: f32,
) -> Result<WideResConn, EngineError> {
    Ok(WideResConn {
        read_w: p.custom_bytes(12, || {
            load_wide_vec(loader, &format!("{prefix}.reader.read_logit"), sigmoid_f32)
        })?,
        write_w: p.custom_bytes(12, || {
            load_wide_vec(loader, &format!("{prefix}.writer.write_logit"), |x| {
                2.0 * sigmoid_f32(x)
            })
        })?,
        ret_w: p.custom_bytes(12, || {
            load_wide_vec(
                loader,
                &format!("{prefix}.writer.discount.retention_logit"),
                |x| 1.0 - max_forget / (1.0 + x.exp()),
            )
        })?,
    })
}

fn load_fused_gdp_conv_w(loader: &SafetensorsLoader, pfx: &str) -> Result<Vec<u8>, EngineError> {
    let (kq, cq, qt) = load_conv1d_tap_major_f32(loader, &format!("{pfx}.q_conv1d.weight"))?;
    let (kk, ck, kt) = load_conv1d_tap_major_f32(loader, &format!("{pfx}.k_conv1d.weight"))?;
    let (kv, cv, vt) = load_conv1d_tap_major_f32(loader, &format!("{pfx}.v_conv1d.weight"))?;
    if (kq, kk, kv) != (4, 4, 4) {
        return Err(EngineError::Runtime(format!(
            "{pfx} expected conv_k=4, got ({kq}, {kk}, {kv})"
        )));
    }
    let total_c = cq + ck + cv;
    let mut out = vec![0.0f32; 4 * total_c];
    for tap in 0..4 {
        let dst = &mut out[tap * total_c..(tap + 1) * total_c];
        dst[..cq].copy_from_slice(&qt[tap * cq..(tap + 1) * cq]);
        dst[cq..cq + ck].copy_from_slice(&kt[tap * ck..(tap + 1) * ck]);
        dst[cq + ck..].copy_from_slice(&vt[tap * cv..(tap + 1) * cv]);
    }
    Ok(cast_slice(&out).to_vec())
}

fn load_gdp_weights(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    pfx: &str,
    d: &NemoChonkDims,
    state: GdpStateSlices,
) -> Result<GdpWeights, EngineError> {
    p.with_prefix(pfx, |p| {
        let wqkv = p.custom_packed(WeightQuant::Q8G128, d.gdp_heads * 704, d.dim, || {
            Ok(load_fused_qkv_q8_padded_k(
                loader,
                &format!("{pfx}.wq"),
                &format!("{pfx}.wk"),
                &format!("{pfx}.wv"),
                d.dim,
            )?)
        })?;
        let w_dbg = p.custom_packed(WeightQuant::Q8G128, d.gdp_heads * 68, d.dim, || {
            Ok(load_fused_qkv_q8_padded_k(
                loader,
                &format!("{pfx}.w_decay"),
                &format!("{pfx}.w_beta"),
                &format!("{pfx}.wo_gate"),
                d.dim,
            )?)
        })?;
        let qkv_conv_w = p.custom_bytes(4 * d.gdp_heads * 704 * 4, || {
            load_fused_gdp_conv_w(loader, pfx)
        })?;
        Ok(GdpWeights {
            wqkv,
            w_dbg,
            qkv_conv_w,
            a_log: p.f32("decay.A_log", d.gdp_heads)?,
            dt_bias: p.f32("decay.dt_bias", d.gdp_heads)?,
            o_norm: p.norm("o_norm.weight", false, d.gdp_heads * 64)?,
            wo: q8_lin(p, "wo", d.dim, d.gdp_heads * 64)?,
            state,
        })
    })
}

fn load_dsa_weights(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    pfx: &str,
    d: &NemoChonkDims,
    state: DsaStateSlices,
) -> Result<DsaWeights, EngineError> {
    let q_dim = d.n_heads * d.head_dim;
    let padded_iw = d.idx_heads.next_multiple_of(16);
    p.with_prefix(pfx, |p| {
        let wqkv = p.custom_packed(WeightQuant::Q8G128, q_dim + 2 * d.head_dim, d.dim, || {
            Ok(load_fused_qkv_q8_padded_k(
                loader,
                &format!("{pfx}.wq"),
                &format!("{pfx}.wk"),
                &format!("{pfx}.wv"),
                d.dim,
            )?)
        })?;
        let wo = q8_lin(p, "wo", d.dim, q_dim)?;
        let idx_q_norm_w = p.norm("indexer.q_input_norm.weight", false, d.dim)?;
        let idx_q_norm_b = p.norm("indexer.q_input_norm.bias", false, d.dim)?;
        let idx_k_norm_w = p.norm("indexer.k_norm.weight", false, d.idx_dim)?;
        let idx_k_norm_b = p.norm("indexer.k_norm.bias", false, d.idx_dim)?;
        let idx_wq_b = q8_lin(p, "indexer.wq_b", d.idx_heads * d.idx_dim, d.dim)?;
        let idx_wk = q8_lin(p, "indexer.wk", d.idx_dim, d.dim)?;
        let idx_weights_proj = p.custom_packed(WeightQuant::Q8G128, padded_iw, d.dim, || {
            let (_, raw) = loader.load_f32(&format!("{pfx}.indexer.weights_proj.weight"))?;
            let mut padded = vec![0.0f32; padded_iw * d.dim];
            if raw.len() > padded.len() {
                return Err(EngineError::Runtime(format!(
                    "{pfx}.indexer.weights_proj.weight length {} exceeds padded capacity {}",
                    raw.len(),
                    padded.len()
                )));
            }
            padded[..raw.len()].copy_from_slice(&raw);
            Ok(pack_f32_linear(
                &padded,
                padded_iw,
                d.dim,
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
            state,
        })
    })
}

fn upload_mxfp4_experts(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    d: &NemoChonkDims,
    (prefix, moe_layer_idx, hot_cap): (&str, Option<usize>, usize),
    (seed_rw, seed_rb): (&[u8], Option<&[f32]>),
    (residency, persisted, cold_dst): (
        Option<&mut ExpertResidencyTracker>,
        Option<&PersistedHotOrder>,
        &mut Option<OwnedLayerExperts>,
    ),
) -> Result<HotExpertSlices, EngineError> {
    let lens = d.expert_lens();
    let hot = alloc_hot_experts(
        p,
        hot_cap,
        lens,
        (ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32),
    )?;
    if !p.is_upload() {
        return Ok(HotExpertSlices::default());
    }
    let ex =
        load_nemochonk_mxfp4_experts_layer(loader, prefix, d.num_experts, d.moe_inter, d.latent)?;
    if hot_cap > 0 {
        let moe_idx = moe_layer_idx.ok_or_else(|| {
            EngineError::Runtime("hot MoE layer requires a trunk moe_layer_idx".into())
        })?;
        let res = residency.ok_or_else(|| {
            EngineError::Runtime("missing residency tracker for hot MoE layer".into())
        })?;
        if hot_cap == d.num_experts {
            let id_order: Vec<u32> = (0..d.num_experts as u32).collect();
            res.init_hot_order(moe_idx as u32, &id_order)?;
        } else {
            seed_layer_hot_order(
                res,
                moe_idx,
                d.num_experts,
                d.dim,
                seed_rw,
                seed_rb,
                persisted,
            )?;
        }
        let owners = res.slot_owner(moe_idx as u32)?;
        let streams = [
            (hot.gu_qw, cast_slice::<u32, u8>(&ex.w1_qw), lens.gu_qw),
            (hot.gu_sc, ex.w1_sc.as_slice(), lens.gu_sc),
            (hot.dn_qw, cast_slice::<u32, u8>(&ex.w2_qw), lens.dn_qw),
            (hot.dn_sc, ex.w2_sc.as_slice(), lens.dn_sc),
        ];
        p.upload_with(|arena, list, ring| {
            if owners.len() == d.num_experts
                && owners.iter().enumerate().all(|(s, &e)| e as usize == s)
            {
                for (dst, all, _) in streams {
                    upload_bytes_arena(arena, list, ring, dst, all)?;
                }
            } else {
                for (slot, &eid_u32) in owners.iter().enumerate() {
                    let eid = eid_u32 as usize;
                    for (dst, all, stride) in streams {
                        upload_bytes_arena(
                            arena,
                            list,
                            ring,
                            dst.offset_bytes(slot * stride),
                            &all[eid * stride..(eid + 1) * stride],
                        )?;
                    }
                }
            }
            Ok(())
        })?;
    }
    *cold_dst = Some(OwnedLayerExperts::from_mxfp4(
        ex.w1_qw, ex.w1_sc, ex.w2_qw, ex.w2_sc,
    ));
    Ok(if hot_cap > 0 {
        hot
    } else {
        HotExpertSlices::default()
    })
}

fn load_moe_weights(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    d: &NemoChonkDims,
    (prefix, has_wide_reader, moe_layer_idx, hot_cap): (&str, bool, Option<usize>, usize),
    store: (
        Option<&mut ExpertResidencyTracker>,
        Option<&PersistedHotOrder>,
        &mut Option<OwnedLayerExperts>,
    ),
) -> Result<MoeWeights, EngineError> {
    let shortcut_read_w = if has_wide_reader {
        p.custom_bytes(12, || {
            load_wide_vec(
                loader,
                &format!("{prefix}.shortcut_moe_reader.read_logit"),
                sigmoid_f32,
            )
        })?
    } else {
        DevSlice::null()
    };
    let need_seed = hot_cap > 0 && hot_cap < d.num_experts;
    let has_bias = loader.has(&format!("{prefix}.router_biases"));
    let (
        shortcut_norm,
        router_w,
        seed_rw,
        router_bias,
        seed_rb,
        down_proj,
        expert_norm,
        up_proj,
        shared_w1,
        shared_w2,
    ) = p.with_prefix(prefix, |p| {
        let shortcut_norm = p.norm("shortcut_moe_pre_norm.weight", false, d.dim)?;
        let (router_w, seed_rw) = if need_seed {
            p.f16_and_keep("gate.weight", d.num_experts * d.dim)?
        } else {
            (p.f16("gate.weight", d.num_experts * d.dim)?, Vec::new())
        };
        let (router_bias, seed_rb) = if need_seed {
            p.f32_and_keep_if(has_bias, "router_biases", d.num_experts)?
        } else {
            (p.f32_if(has_bias, "router_biases", d.num_experts)?, None)
        };
        Ok((
            shortcut_norm,
            router_w,
            seed_rw,
            router_bias,
            seed_rb,
            q8_lin(p, "routed_expert_down_proj", d.latent, d.dim)?,
            p.norm("routed_expert_norm.weight", false, d.latent)?,
            q8_lin(p, "routed_expert_up_proj", d.dim, d.latent)?,
            q8_lin(p, "shared_experts.w1", d.moe_inter, d.dim)?,
            q8_lin(p, "shared_experts.w2", d.dim, d.moe_inter)?,
        ))
    })?;
    let hot = upload_mxfp4_experts(
        p,
        loader,
        d,
        (prefix, moe_layer_idx, hot_cap),
        (&seed_rw, seed_rb.as_deref()),
        store,
    )?;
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
        hot,
    })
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
            let s = r * 2 * dim + col_offset;
            half[r * dim..(r + 1) * dim].copy_from_slice(&full[s..s + dim]);
        }
        Ok(pack_f32_linear(&half, dim, dim, TensorDType::Q8_0)?)
    })
}

fn load_trunk_blocks(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    (cfg, plan, d): (&ModelConfig, &ModelPlan, &NemoChonkDims),
    state: &StateArenaSlices,
    (hot_cap, residency, persisted, cold_layers): (
        usize,
        &mut ExpertResidencyTracker,
        Option<&PersistedHotOrder>,
        &mut [Option<OwnedLayerExperts>],
    ),
) -> Result<Vec<NemoChonkBlockWeights>, EngineError> {
    let mut blocks = Vec::with_capacity(plan.layers.len());
    let (mut gdp_idx, mut dsa_idx, mut moe_idx) = (0usize, 0usize, 0usize);
    for layer in &plan.layers {
        let blk = cfg.nemochonk.blocks[layer.layer_idx as usize];
        let mp = format!("layers.{}", blk.mixer_sublayer);
        let attn_conn = load_wide_conn(
            p,
            loader,
            &format!("{mp}.attention_connection"),
            d.wide_residual_max_forget,
        )?;
        let attn_norm = p.norm(&format!("{mp}.attention_norm.weight"), false, d.dim)?;
        let ap = format!("{mp}.attention");
        let mixer = match layer.token_mixer {
            TokenMixerSpec::Gdp { .. } => {
                let st = state.0[gdp_idx];
                gdp_idx += 1;
                NemoChonkMixerWeights::Gdp(load_gdp_weights(p, loader, &ap, d, st)?)
            }
            TokenMixerSpec::Gqa { .. } => {
                let st = state.1[dsa_idx];
                dsa_idx += 1;
                NemoChonkMixerWeights::Dsa(load_dsa_weights(p, loader, &ap, d, st)?)
            }
            ref other => {
                return Err(EngineError::InvalidInput(format!(
                    "unsupported NemoChonk token mixer {other:?}"
                )))
            }
        };
        let fp = format!("layers.{}", blk.ffn_sublayer);
        let ffn = match layer.channel_mixer {
            ChannelMixerSpec::None => NemoChonkFfnWeights::None,
            ChannelMixerSpec::DenseMlp { .. } => {
                let conn = load_wide_conn(
                    p,
                    loader,
                    &format!("{fp}.ffn_connection"),
                    d.wide_residual_max_forget,
                )?;
                let (norm, w1, w2) = p.with_prefix(&fp, |p| {
                    Ok((
                        p.norm("ffn_norm.weight", false, d.dim)?,
                        q8_lin(p, "ffn.ffn.w1", d.dense_inter, d.dim)?,
                        q8_lin(p, "ffn.ffn.w2", d.dim, d.dense_inter)?,
                    ))
                })?;
                NemoChonkFfnWeights::Dense {
                    conn,
                    norm,
                    weights: DenseFfnWeights { w1, w2 },
                }
            }
            ChannelMixerSpec::SparseMoe { .. } => {
                let conn = load_wide_conn(
                    p,
                    loader,
                    &format!("{fp}.ffn_connection"),
                    d.wide_residual_max_forget,
                )?;
                let norm = p.norm(&format!("{fp}.ffn_norm.weight"), false, d.dim)?;
                let cur = moe_idx;
                moe_idx += 1;
                let weights = load_moe_weights(
                    p,
                    loader,
                    d,
                    (&fp, true, Some(cur), hot_cap),
                    (Some(&mut *residency), persisted, &mut cold_layers[cur]),
                )?;
                NemoChonkFfnWeights::Moe {
                    conn,
                    norm,
                    weights,
                }
            }
        };
        blocks.push(NemoChonkBlockWeights {
            attn_conn,
            attn_norm,
            mixer,
            ffn,
        });
    }
    Ok(blocks)
}

fn load_mtp(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    d: &NemoChonkDims,
    mtp_state: Option<DsaStateSlices>,
    mtp_cold: &mut Option<OwnedLayerExperts>,
) -> Result<Option<MtpDeviceWeights>, EngineError> {
    if !d.has_mtp {
        return Ok(None);
    }
    let st = mtp_state
        .ok_or_else(|| EngineError::Runtime("missing allocated DSA state for MTP layer".into()))?;
    Ok(Some(MtpDeviceWeights {
        norm_e: p.norm("mtp_norm_e.weight", false, d.dim)?,
        norm_h: p.norm("mtp_norm_h.weight", false, d.dim)?,
        linear_e: load_mtp_half_linear(p, loader, d.dim, 0)?,
        linear_h: load_mtp_half_linear(p, loader, d.dim, d.dim)?,
        out_norm: p.norm("mtp_norm.weight", false, d.dim)?,
        attn_norm: p.norm("mtp_layers.0.attention_norm.weight", false, d.dim)?,
        dsa: load_dsa_weights(p, loader, "mtp_layers.0.attention", d, st)?,
        ffn_norm: p.norm("mtp_layers.0.ffn_norm.weight", false, d.dim)?,
        moe: load_moe_weights(
            p,
            loader,
            d,
            ("mtp_layers.0", false, None, 0),
            (None, None, mtp_cold),
        )?,
    }))
}

/// Computes the exact dense weight VRAM footprint used to auto-size `hot_cap`.
fn estimate_dense_bytes(cfg: &ModelConfig, d: &NemoChonkDims) -> usize {
    let dim = d.dim;
    let q_dim = d.n_heads * d.head_dim;
    let dsa_bytes = q8_linear_bytes(q_dim + 2 * d.head_dim, dim)
        + q8_linear_bytes(dim, q_dim)
        + 2 * align_up(dim * 4)
        + 2 * align_up(d.idx_dim * 4)
        + q8_linear_bytes(d.idx_heads * d.idx_dim, dim)
        + q8_linear_bytes(d.idx_dim, dim)
        + q8_linear_bytes(d.idx_heads.next_multiple_of(16), dim);
    let moe_bytes = align_up(d.num_experts * dim * 2)
        + align_up(d.num_experts * 4)
        + q8_linear_bytes(d.latent, dim)
        + align_up(d.latent * 4)
        + q8_linear_bytes(dim, d.latent)
        + q8_linear_bytes(d.moe_inter, dim)
        + q8_linear_bytes(dim, d.moe_inter);
    let gdp_bytes = q8_linear_bytes(d.gdp_heads * 704, dim)
        + q8_linear_bytes(d.gdp_heads * 68, dim)
        + align_up(4 * d.gdp_heads * 704 * 4)
        + 2 * align_up(d.gdp_heads * 4)
        + align_up(d.gdp_heads * 64 * 4)
        + q8_linear_bytes(dim, d.gdp_heads * 64);

    let mut total = align_up(12) + align_up(dim * 4);
    for &blk in cfg.nemochonk.blocks.iter().take(d.num_blocks) {
        total += 3 * align_up(12) + align_up(dim * 4);
        total += match blk.mixer {
            NemoChonkMixerKind::Gdp => gdp_bytes,
            NemoChonkMixerKind::Dsa => dsa_bytes,
        };
        total += match blk.ffn {
            NemoChonkFfnKind::None => 0,
            NemoChonkFfnKind::Dense => {
                3 * align_up(12)
                    + align_up(dim * 4)
                    + q8_linear_bytes(d.dense_inter, dim)
                    + q8_linear_bytes(dim, d.dense_inter)
            }
            NemoChonkFfnKind::Moe => 4 * align_up(12) + 2 * align_up(dim * 4) + moe_bytes,
        };
    }
    if d.has_mtp {
        total += 6 * align_up(dim * 4) + 2 * q8_linear_bytes(dim, dim) + dsa_bytes + moe_bytes;
    }
    total
}

fn alloc_state_and_workspace(
    ctx: &L0Context,
    runtime: &mut L0Runtime,
    d: &NemoChonkDims,
) -> Result<
    (
        DeviceArena,
        StateArenaSlices,
        DeviceArena,
        NemoChonkWorkspace,
    ),
    EngineError,
> {
    let (st_planner, (gdp_p, dsa_p, mtp_p)) = plan_state_arena(d)?;
    let st_mat = st_planner.materialize(ctx)?;
    let state_slices = (
        st_mat.resolve_vec::<GdpStateSlices>(gdp_p)?,
        st_mat.resolve_vec::<DsaStateSlices>(dsa_p)?,
        mtp_p
            .map(|p| st_mat.resolve_layout::<DsaStateSlices>(p))
            .transpose()?,
    );
    let mut state_arena = st_mat.into_arena();
    {
        let list = runtime.compute()?;
        state_arena.for_each_slab_mut(|slab| list.fill_zero(slab, None, &[]))?;
        list.synchronize()?;
    }
    let (ws_planner, fixed_p, snaps_p) = plan_workspace_arena(d)?;
    let ws_mat = ws_planner.materialize(ctx)?;
    let ws = NemoChonkWorkspace {
        s: ws_mat.resolve_layout::<NemoChonkWsSlices>(fixed_p)?,
        d_gdp_snaps: ws_mat.resolve_vec::<GdpSnapSlices>(snaps_p)?,
        h_embed_stage: PinnedHostBuffer::alloc_aligned(ctx, d.prefill_chunk_m.max(6) * d.dim * 2)?,
        h_gdp_ckpt_stage: PinnedHostBuffer::alloc_aligned(
            ctx,
            d.gdp_rec_bytes().max(d.gdp_conv_bytes()).max(256),
        )?,
    };
    Ok((state_arena, state_slices, ws_mat.into_arena(), ws))
}

type LoadedWeightBundle = (
    DeviceArena,
    DevSlice,
    DevSlice,
    Vec<NemoChonkBlockWeights>,
    Option<MtpLayerDevice>,
    MoeExecutor,
);

type BudgetResidency = (
    u64,
    usize,
    Option<std::path::PathBuf>,
    Option<PersistedHotOrder>,
    ExpertResidencyTracker,
);

fn plan_budget_and_residency(
    ctx: &L0Context,
    (cfg, dims, fixed_other): (&ModelConfig, &NemoChonkDims, u64),
    fingerprint: &str,
    opts: &NemoChonkLoadOptions,
) -> Result<BudgetResidency, EngineError> {
    let fixed_vram = fixed_other + (estimate_dense_bytes(cfg, dims) + 128 * 1024 * 1024) as u64;
    let (vram_cap_bytes, hot_cap) = plan_moe_vram_budget(
        ctx,
        fixed_vram,
        (dims.num_moe * dims.expert_lens().total_bytes()) as u64,
        dims.num_experts,
        opts.hot_experts_per_layer,
        opts.vram_cap_bytes,
        opts.vram_headroom_bytes,
    );
    let hot_order_path = opts
        .kv_cache_dir
        .as_deref()
        .filter(|_| dims.num_moe > 0 && hot_cap > 0 && hot_cap < dims.num_experts)
        .map(|d| hot_order_cache_path(d, fingerprint));
    let persisted = hot_order_path
        .as_deref()
        .and_then(|p| try_load_persisted_hot_order(p, dims.num_moe, dims.num_experts));
    let mut residency = ExpertResidencyTracker::new(ExpertResidencyConfig {
        num_layers: dims.num_moe.max(1) as u32,
        num_experts: dims.num_experts as u32,
        hot_capacity: hot_cap as u32,
        ..ExpertResidencyConfig::default()
    })
    .map_err(|e| EngineError::Runtime(format!("ExpertResidencyTracker::new: {e}")))?;
    if let Some(counts) = persisted.as_ref().and_then(|p| p.counts_by_eid.as_deref()) {
        residency.seed_lifetime_counts(counts, 10_000_000);
    }
    Ok((
        vram_cap_bytes,
        hot_cap,
        hot_order_path,
        persisted,
        residency,
    ))
}

fn load_weights_and_exec(
    ctx: &L0Context,
    runtime: &mut L0Runtime,
    (source, loader): (&xedeek_hf::CheckpointSource, &SafetensorsLoader),
    (cfg, plan, dims): (&ModelConfig, &ModelPlan, &NemoChonkDims),
    state_slices: &StateArenaSlices,
    (hot_cap, mut residency, persisted): (
        usize,
        ExpertResidencyTracker,
        Option<&PersistedHotOrder>,
    ),
    opts: &NemoChonkLoadOptions,
) -> Result<LoadedWeightBundle, EngineError> {
    let mut cold_opts: Vec<Option<OwnedLayerExperts>> = (0..dims.num_moe).map(|_| None).collect();
    let mut mtp_cold: Option<OwnedLayerExperts> = None;
    let tp = run_two_pass(
        ctx,
        runtime.compute()?,
        DeviceArena::new(),
        Some(source),
        (1, 1),
        |p| {
            let readout_w = p.custom_bytes(12, || {
                load_wide_vec(loader, "wide_residual_readout.read_logit", sigmoid_f32)
            })?;
            let final_norm = p.norm("norm.weight", false, dims.dim)?;
            let blocks = load_trunk_blocks(
                p,
                loader,
                (cfg, plan, dims),
                state_slices,
                (hot_cap, &mut residency, persisted, &mut cold_opts),
            )?;
            let mtp_w = load_mtp(p, loader, dims, state_slices.2, &mut mtp_cold)?;
            Ok((readout_w, final_norm, blocks, mtp_w))
        },
    )?;
    let (readout_w, final_norm, blocks, mtp_w) = tp.value;
    let cold_layers = cold_opts
        .into_iter()
        .enumerate()
        .map(|(i, c)| {
            c.ok_or_else(|| EngineError::Runtime(format!("missing loaded cold MXFP4 layer {i}")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mtp = mtp_w
        .map(|w| {
            let cold = mtp_cold.ok_or_else(|| {
                EngineError::Runtime("missing loaded MTP cold MXFP4 layer".into())
            })?;
            Ok::<_, EngineError>(MtpLayerDevice { w, cold })
        })
        .transpose()?;
    let moe_cfg = MoeExecConfig {
        num_moe_layers: dims.num_moe,
        hidden: dims.latent,
        activation: MoeActivation::ClampedRelu2 {
            clamp_scale: cfg.nemochonk.relu2_clamp_scale,
        },
        mode: MoeExecMode::SplitPhase {
            max_groups: dims.max_groups(),
            eplb_max_m: 4,
        },
        ..MoeExecConfig::from_model_cfg(
            cfg,
            hot_cap,
            (ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32),
            dims.prefill_chunk_m,
            opts.enable_eplb && hot_cap > 0 && hot_cap < dims.num_experts,
        )
    };
    let moe_exec = MoeExecutor::new(
        ctx,
        runtime.compute()?,
        moe_cfg,
        residency,
        cold_layers,
        opts.cpu_threads,
        Vec::new(),
    )?;
    Ok((tp.arena, readout_w, final_norm, blocks, mtp, moe_exec))
}

fn init_runtime_and_head(
    source: &xedeek_hf::CheckpointSource,
    cfg: &ModelConfig,
    dims: &NemoChonkDims,
    opts: &NemoChonkLoadOptions,
) -> Result<
    (
        L0Context,
        L0Runtime,
        KernelCatalog,
        Vec<u8>,
        crate::lm_head::LmHeadDevice,
    ),
    EngineError,
> {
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
    let naming = TensorNamingSpec {
        embed_key: "tok_embeddings.weight".to_owned(),
        lm_head_key: Some("output.weight".to_owned()),
        ..TensorNamingSpec::default()
    };
    let lm_batch = if dims.has_mtp {
        NEMOCHONK_MTP_MAX_K + 1
    } else {
        1
    };
    let (embed_tokens_f16, lm_head) = load_embed_and_lm_head(
        source,
        &ctx,
        runtime.compute()?,
        Some(&naming),
        TensorDType::Q8_0,
        (1, 1),
        cfg,
        lm_batch,
    )?;
    Ok((ctx, runtime, catalog, embed_tokens_f16, lm_head))
}

impl NemoChonkTarget {
    /// Loads a Mistral 5 (`NemoChonk`) HuggingFace Safetensors directory into hybrid VRAM + host RAM.
    pub fn load(hf_dir: &Path, opts: &NemoChonkLoadOptions) -> Result<Self, EngineError> {
        let t0 = Instant::now();
        open_routed_safetensors(
            hf_dir,
            EngineRoute::NemoChonkSpecialized,
            "nemochonk-nano",
            |manifest, source, loader, plan, model_name| {
                let cfg = manifest.config;
                let has_mtp = opts.load_mtp
                    && manifest.has_embedded_mtp
                    && loader.has("mtp_layers.0.gate.weight");
                let dims =
                    NemoChonkDims::from_config(&cfg, opts.max_ctx, opts.prefill_chunk_m, has_mtp);
                let (ctx, mut runtime, catalog, embed_tokens_f16, lm_head) =
                    init_runtime_and_head(source, &cfg, &dims, opts)?;
                let (state_arena, state_slices, ws_arena, ws) =
                    alloc_state_and_workspace(&ctx, &mut runtime, &dims)?;
                let fixed_other = lm_head.vram_bytes()
                    + (state_arena.total_reserved_bytes() + ws_arena.total_reserved_bytes()) as u64;
                let (vram_cap_bytes, hot_cap, hot_order_path, persisted, residency) =
                    plan_budget_and_residency(
                        &ctx,
                        (&cfg, &dims, fixed_other),
                        &manifest.fingerprint,
                        opts,
                    )?;
                tracing::info!(
                    model = %model_name, num_blocks = dims.num_blocks, num_gdp = dims.num_gdp,
                    num_dsa = dims.num_dsa, num_moe = dims.num_moe, has_mtp = dims.has_mtp,
                    hot_cap, num_experts = dims.num_experts,
                    persisted_hot_order = persisted.is_some(),
                    vram_cap_gib = format_args!("{:.2}", vram_cap_bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
                    "loading NemoChonk-Nano hybrid MXFP4_G32 weights"
                );
                let (weight_arena, readout_w, final_norm, blocks, mtp, moe_exec) =
                    load_weights_and_exec(
                        &ctx,
                        &mut runtime,
                        (source, loader),
                        (&cfg, &plan, &dims),
                        &state_slices,
                        (hot_cap, residency, persisted.as_ref()),
                        opts,
                    )?;
                let vram_used_bytes = lm_head.vram_bytes()
                    + (weight_arena.total_reserved_bytes()
                        + state_arena.total_reserved_bytes()
                        + ws_arena.total_reserved_bytes()) as u64;
                let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
                tracing::info!(
                    model = %model_name,
                    vram_used_gib = format_args!("{:.2}", vram_used_bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
                    hot_cap, load_ms = format_args!("{load_ms:.1}"),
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
                    max_ctx: dims.max_ctx,
                    prefill_chunk_m: dims.prefill_chunk_m,
                    weight_arena,
                    state_arena,
                    ws_arena,
                    readout_w,
                    final_norm,
                    lm_head,
                    blocks,
                    moe_exec,
                    hot_order_path,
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
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use xedeek_core::{
        ModelConfig, ModelFamily, NemoChonkBlock, NemoChonkConfig, NemoChonkFfnKind,
        NemoChonkMixerKind,
    };
    use xedeek_l0::{DeviceArena, DEFAULT_MAX_SLAB_BYTES};

    use super::super::{
        plan_state_arena, plan_workspace_arena, DsaStateSlices, GdpSnapSlices, GdpStateSlices,
        NemoChonkDims, NemoChonkWsSlices, NEMOCHONK_DSA_MAX_SPLITS, NEMOCHONK_MAX_TOPK,
        NEMOCHONK_MTP_MAX_K,
    };
    use super::estimate_dense_bytes;
    use crate::arena_upload::reserve_if;
    use crate::arena_upload::test_support::{assert_slots_well_formed, SyntheticResolver};
    use crate::arena_upload::{ArenaLayout, InspectPlan};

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
            *slot = NemoChonkBlock {
                mixer: if i == 4 || i == 9 {
                    NemoChonkMixerKind::Dsa
                } else {
                    NemoChonkMixerKind::Gdp
                },
                ffn: match i {
                    0 => NemoChonkFfnKind::Dense,
                    9 => NemoChonkFfnKind::None,
                    _ => NemoChonkFfnKind::Moe,
                },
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
        let dims = NemoChonkDims::from_config(&cfg, 4096, 64, has_mtp);
        (cfg, dims)
    }

    #[test]
    fn workspace_plan_matches_legacy_44_slot_layout_and_snapshots() {
        for has_mtp in [false, true] {
            let (_cfg, dims) = test_dims(has_mtp);
            let (m, dim, max_groups, grp_stride) = (
                dims.prefill_chunk_m,
                dims.dim,
                dims.max_groups(),
                dims.prefill_chunk_m,
            );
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
            let (planner, fixed, gdp_snaps) = plan_workspace_arena(&dims).unwrap();
            assert_eq!(fixed.named_slots().len(), 44);
            assert_eq!(gdp_snaps.len(), if has_mtp { dims.num_gdp } else { 0 });
            assert_eq!(
                planner.total_reserved_bytes(),
                legacy_arena.total_reserved_bytes()
            );
            let mut all_slots = fixed.named_slots();
            for sp in &gdp_snaps {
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
            let resolver = SyntheticResolver::for_planner(&planner, DEFAULT_MAX_SLAB_BYTES);
            let resolved = NemoChonkWsSlices::resolve(fixed, &resolver).unwrap();
            assert_ne!(resolved.d_embed.addr(), 0);
            assert_ne!(resolved.d_last_h.addr(), 0);
            assert_ne!(resolved.d_embed.addr(), resolved.d_streams.addr());
            for sp in gdp_snaps {
                let snap = GdpSnapSlices::resolve(sp, &resolver).unwrap();
                assert_ne!(snap.conv.addr(), 0);
                assert_ne!(snap.rec.addr(), 0);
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
            let (planner, (gdp, dsa, mtp_dsa)) = plan_state_arena(&dims).unwrap();
            assert_eq!(gdp.len(), dims.num_gdp);
            assert_eq!(dsa.len(), dims.num_dsa);
            assert_eq!(mtp_dsa.is_some(), has_mtp);
            assert_eq!(
                planner.total_reserved_bytes(),
                legacy_arena.total_reserved_bytes()
            );
            let mut all_slots = Vec::with_capacity(legacy_sizes.len());
            for g in &gdp {
                all_slots.extend(g.named_slots());
            }
            for d in &dsa {
                all_slots.extend(d.named_slots());
            }
            if let Some(mtp) = &mtp_dsa {
                all_slots.extend(mtp.named_slots());
            }
            assert_slots_well_formed(&all_slots, &legacy_sizes);
            for ((name, slot), expected) in all_slots.iter().zip(legacy_allocs.iter()) {
                assert_eq!(slot.alloc(), *expected, "state slot `{name}` diverged");
            }
            let resolver = SyntheticResolver::for_planner(&planner, DEFAULT_MAX_SLAB_BYTES);
            for g in gdp {
                let gs = GdpStateSlices::resolve(g, &resolver).unwrap();
                assert_ne!(gs.conv_state.addr(), gs.rec_state.addr());
            }
            for d in dsa {
                let ds = DsaStateSlices::resolve(d, &resolver).unwrap();
                assert_ne!(ds.k_cache.addr(), ds.v_cache.addr());
                assert_ne!(ds.v_cache.addr(), ds.ik_cache.addr());
            }
            if let Some(mtp) = mtp_dsa {
                let ms = DsaStateSlices::resolve(mtp, &resolver).unwrap();
                assert_ne!(ms.k_cache.addr(), 0);
            }
        }
    }

    #[test]
    fn estimate_dense_bytes_increases_with_mtp() {
        let (cfg_no, dims_no) = test_dims(false);
        let (cfg_yes, dims_yes) = test_dims(true);
        let (b_no, b_yes) = (
            estimate_dense_bytes(&cfg_no, &dims_no),
            estimate_dense_bytes(&cfg_yes, &dims_yes),
        );
        assert!(b_no > 0);
        assert!(b_yes > b_no);
    }
}

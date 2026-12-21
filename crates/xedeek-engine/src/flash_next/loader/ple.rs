//! Declarative two-pass arena builders for Dynamic HC-4 and Real Layer-1 PLE weights.

use xedeek_core::ModelConfig;
use xedeek_hf::{
    load_dynamic_hc, load_ple_meta, DynamicHcPacked, HfDynamicHcMeta, HfPleMeta, PleRamQuant,
};

use crate::arena_upload::WeightPass;
use crate::flash_next::model_types::{
    DevSlice, DynamicHcDeviceWeights, LinearWeight, PleTableState, WeightQuant,
};
use crate::flash_next::prep::budget::{HostMemoryPlan, PleHostStrategy};
use crate::flash_next::prep::ple_table::{
    open_direct_io_uring_with_cache, PleCache, PleTableBacking, PLE_CACHE_SETS, PLE_CACHE_WAYS,
};
use crate::EngineError;

/// Declarative two-pass reserve & upload for one already-loaded [`DynamicHcPacked`] (used by MTP).
pub(crate) fn upload_dhc_packed_pass(
    p: &mut WeightPass<'_>,
    packed: &DynamicHcPacked,
    hc_norm: DevSlice,
    hidden: usize,
) -> Result<DynamicHcDeviceWeights, EngineError> {
    let quant = WeightQuant::from_tensor_dtype(packed.dtype)?;
    let hc_h = 4 * hidden;
    let down = p.raw_linear(
        quant,
        packed.lowrank,
        hc_h,
        &packed.down_qw,
        &packed.down_sc,
    )?;
    let up = p.raw_linear(quant, hc_h, packed.up_k_pad, &packed.up_qw, &packed.up_sc)?;
    let inject_w = p.opt_slice(packed.inject_f16.as_deref())?;
    Ok(DynamicHcDeviceWeights {
        active: true,
        quant,
        lowrank: packed.lowrank as i32,
        up_k_pad: packed.up_k_pad as i32,
        hc_norm,
        down,
        up,
        inject_w,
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
    let a_dw = p.step_alloc(quant.qweight_bytes(meta.lowrank, hc_h))?;
    let a_ds = p.step_alloc(quant.scale_bytes(meta.lowrank, hc_h))?;
    let a_uw = p.step_alloc(quant.qweight_bytes(hc_h, meta.up_k_pad))?;
    let a_us = p.step_alloc(quant.scale_bytes(hc_h, meta.up_k_pad))?;
    let a_ij = p.step_alloc(if meta.has_inject { 4 * hc_h * 2 } else { 0 })?;
    if !p.is_upload() {
        return Ok(DynamicHcDeviceWeights::default());
    }
    let key = p.key(rel);
    let packed = load_dynamic_hc(
        p.loader()?,
        &key,
        quant == WeightQuant::Q8G128,
        meta.has_inject,
    )?;
    let down = LinearWeight {
        quant,
        w: p.upload_alloc(a_dw, &packed.down_qw)?,
        s: p.upload_alloc(a_ds, &packed.down_sc)?,
        global_scale: 1.0,
        out_features: meta.lowrank as i32,
        in_features: hc_h as i32,
    };
    let up = LinearWeight {
        quant,
        w: p.upload_alloc(a_uw, &packed.up_qw)?,
        s: p.upload_alloc(a_us, &packed.up_sc)?,
        global_scale: 1.0,
        out_features: hc_h as i32,
        in_features: meta.up_k_pad as i32,
    };
    let inject_w = match packed.inject_f16.as_deref() {
        Some(ij) if meta.has_inject => p.upload_alloc(a_ij, ij)?,
        _ => DevSlice::null(),
    };
    Ok(DynamicHcDeviceWeights {
        active: true,
        quant,
        lowrank: meta.lowrank as i32,
        up_k_pad: meta.up_k_pad as i32,
        hc_norm,
        down,
        up,
        inject_w,
    })
}

/// Declarative two-pass reserve & HF upload for Real Layer-1 PLE weights + host backing.
/// Returns `Ok(None)` in Pass 1 and `Ok(Some(PleTableState))` in Pass 2.
pub(super) fn load_ple_table_pass(
    p: &mut WeightPass<'_>,
    cfg: &ModelConfig,
    lp: &str,
    hf_ple: &HfPleMeta,
    plan: (PleRamQuant, HostMemoryPlan),
    conv_hist: DevSlice,
) -> Result<Option<PleTableState>, EngineError> {
    let h = cfg.hidden_size as usize;
    let (hc, c4) = (4 * h, 16 * h);
    let base = format!("{lp}{}.ple", cfg.ple_layer);
    let key_proj = p.linear_probed(&format!("{base}.key_proj"), hf_ple.proj_dtype, hc, h)?;
    let val_proj = p.linear_probed(&format!("{base}.value_proj"), hf_ple.proj_dtype, h, h)?;
    let a_nk = p.step_alloc(c4)?;
    let a_nq = p.step_alloc(c4)?;
    let a_nc = p.step_alloc(c4)?;
    let a_cw = p.step_alloc(hf_ple.conv_k * c4)?;
    if !p.is_upload() {
        return Ok(None);
    }

    let (ple_quant, host_plan) = plan;
    let meta = load_ple_meta(p.loader()?, lp, cfg.ple_layer, hf_ple.eos_token_id)?;
    let norm_key_w = p.upload_alloc(a_nk, bytemuck::cast_slice(&meta.norm_key_w))?;
    let norm_query_w = p.upload_alloc(a_nq, bytemuck::cast_slice(&meta.norm_query_w))?;
    let norm_conv_w = p.upload_alloc(a_nc, bytemuck::cast_slice(&meta.norm_conv_w))?;
    let conv_w = p.upload_alloc(a_cw, bytemuck::cast_slice(&meta.conv_w))?;

    let ple_dim = hf_ple.ple_dim;
    let ple_gib = hf_ple.shards.iter().map(|s| s.byte_len).sum::<u64>() as f64 / 1_073_741_824.0;
    let (backing, cache, cache_sets) = if host_plan.ple_strategy == PleHostStrategy::DirectIoUring {
        let init = open_direct_io_uring_with_cache(hf_ple, host_plan.ple_cache_sets)?;
        let mib = init.cache_bytes as f64 / 1_048_576.0;
        tracing::info!(
            ple_mmap_mode = "direct_io_uring",
            io_uring = init.io_uring_active,
            direct_io = init.direct_io_active,
            shards = hf_ple.shards.len(),
            ple_gib,
            cache_sets = init.cache_sets,
            cache_mib = format_args!("{mib:.1}"),
            "configured direct HF PLE O_DIRECT + io_uring strategy"
        );
        (init.backing, init.cache, init.cache_sets)
    } else {
        let b = if host_plan.ple_strategy == PleHostStrategy::RamPrewarmMmap {
            let b = PleTableBacking::open_direct_hf_mmap(hf_ple)?;
            if let PleTableBacking::DirectHfMmap {
                ref mmaps,
                ref spans,
                ..
            } = b
            {
                let mut per = vec![Vec::new(); mmaps.len()];
                for s in spans {
                    let len = (s.row_count as usize).saturating_mul(s.row_bytes);
                    if len > 0 {
                        per[s.mmap_idx].push((s.byte_offset, s.byte_offset.saturating_add(len)));
                    }
                }
                for (m, r) in mmaps.iter().zip(per) {
                    let _ = m.advise_hugepage();
                    m.prewarm_ranges_then_advise_random(r, 1);
                }
            }
            b
        } else {
            PleTableBacking::open_from_hf(hf_ple, ple_quant)?
        };
        let cache = PleCache::new(ple_dim, b.total_rows())?;
        (b, cache, PLE_CACHE_SETS)
    };
    tracing::info!(
        backing = backing.mode_name(),
        ple_dim,
        total_rows = backing.total_rows(),
        cache_sets,
        cache_ways = PLE_CACHE_WAYS,
        "initialized Layer-1 PLE table"
    );
    Ok(Some(PleTableState {
        backing,
        cache,
        meta,
        key_proj,
        val_proj,
        norm_key_w,
        norm_query_w,
        norm_conv_w,
        conv_w,
        conv_hist,
    }))
}

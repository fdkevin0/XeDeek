//! Arena reservation and GPU upload builders for Dynamic HC-4 and Real Layer-1 PLE.

use xedeek_core::{ModelConfig, TensorDType};
use xedeek_hf::{
    load_ple_meta, load_ple_proj, DynamicHcPacked, HfDynamicHcMeta, HfPleMeta, PleRamQuant,
    SafetensorsLoader,
};
use xedeek_l0::{ArenaAlloc, DeviceArena, ImmediateList};

pub(crate) use crate::causal_target::{upload_bytes_arena, upload_f32_arena, UploadStagingRing};
use crate::flash_next::model_types::{
    DevSlice, DynamicHcDeviceWeights, LinearWeight, RealPleState, WeightQuant, ZERO_ALLOC,
};
use crate::flash_next::prep::ple_real::{
    open_direct_io_uring_with_cache, PleTableBacking, RealPleCache, REAL_PLE_CACHE_SETS,
    REAL_PLE_CACHE_WAYS,
};
use crate::EngineError;

/// Intermediate arena handles for one Dynamic HC-4 block prior to `materialize()`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DhcAllocs {
    pub(crate) active: bool,
    pub(crate) quant: WeightQuant,
    pub(crate) lowrank: i32,
    pub(crate) up_k_pad: i32,
    pub(crate) has_inject: bool,
    pub(crate) down_w: ArenaAlloc,
    pub(crate) down_s: ArenaAlloc,
    pub(crate) up_w: ArenaAlloc,
    pub(crate) up_s: ArenaAlloc,
    pub(crate) inject_w: ArenaAlloc,
}

impl Default for DhcAllocs {
    fn default() -> Self {
        Self {
            active: false,
            quant: WeightQuant::W4A16G128,
            lowrank: 0,
            up_k_pad: 0,
            has_inject: false,
            down_w: ZERO_ALLOC,
            down_s: ZERO_ALLOC,
            up_w: ZERO_ALLOC,
            up_s: ZERO_ALLOC,
            inject_w: ZERO_ALLOC,
        }
    }
}

/// Reserves Dynamic HC-4 device tensors inside `weight_arena` from Pass-1 [`HfDynamicHcMeta`].
pub(crate) fn reserve_dhc(
    arena: &mut DeviceArena,
    meta: HfDynamicHcMeta,
    hidden: usize,
) -> Result<DhcAllocs, EngineError> {
    let quant = WeightQuant::from_tensor_dtype(meta.dtype)?;
    let hc_h = 4 * hidden;
    let down_w = arena.reserve(quant.qweight_bytes(meta.lowrank, hc_h))?;
    let down_s = arena.reserve(quant.scale_bytes(meta.lowrank, hc_h))?;
    let up_w = arena.reserve(quant.qweight_bytes(hc_h, meta.up_k_pad))?;
    let up_s = arena.reserve(quant.scale_bytes(hc_h, meta.up_k_pad))?;
    let inject_w = if meta.has_inject {
        arena.reserve(4 * hc_h * 2)?
    } else {
        ZERO_ALLOC
    };
    Ok(DhcAllocs {
        active: true,
        quant,
        lowrank: meta.lowrank as i32,
        up_k_pad: meta.up_k_pad as i32,
        has_inject: meta.has_inject,
        down_w,
        down_s,
        up_w,
        up_s,
        inject_w,
    })
}

/// Uploads a typed [`DynamicHcPacked`] into materialized `weight_arena` handles.
pub(crate) fn upload_dhc(
    arena: &mut DeviceArena,
    list: &mut ImmediateList,
    ring: &mut UploadStagingRing,
    packed: &DynamicHcPacked,
    allocs: &DhcAllocs,
    hc_norm: DevSlice,
    hidden: usize,
) -> Result<DynamicHcDeviceWeights, EngineError> {
    let hc_h = 4 * hidden;
    let down_w = DevSlice::from_alloc(arena, allocs.down_w)?;
    let down_s = DevSlice::from_alloc(arena, allocs.down_s)?;
    let up_w = DevSlice::from_alloc(arena, allocs.up_w)?;
    let up_s = DevSlice::from_alloc(arena, allocs.up_s)?;

    upload_bytes_arena(arena, list, ring, down_w, &packed.down_qw)?;
    upload_bytes_arena(arena, list, ring, down_s, &packed.down_sc)?;
    upload_bytes_arena(arena, list, ring, up_w, &packed.up_qw)?;
    upload_bytes_arena(arena, list, ring, up_s, &packed.up_sc)?;

    let mut inject_w = DevSlice::null();
    if let Some(ref ij_f16) = packed.inject_f16 {
        inject_w = DevSlice::from_alloc(arena, allocs.inject_w)?;
        upload_bytes_arena(arena, list, ring, inject_w, ij_f16)?;
    }

    Ok(DynamicHcDeviceWeights {
        active: true,
        quant: allocs.quant,
        lowrank: allocs.lowrank,
        up_k_pad: allocs.up_k_pad,
        hc_norm,
        down: LinearWeight {
            quant: allocs.quant,
            w: down_w,
            s: down_s,
            global_scale: 1.0,
            out_features: allocs.lowrank,
            in_features: hc_h as i32,
        },
        up: LinearWeight {
            quant: allocs.quant,
            w: up_w,
            s: up_s,
            global_scale: 1.0,
            out_features: hc_h as i32,
            in_features: allocs.up_k_pad,
        },
        inject_w,
    })
}

/// Real PLE arena allocation handles reserved prior to `weight_arena.materialize()`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RealPleAllocs {
    pub(crate) quant: WeightQuant,
    pub(crate) key_w: ArenaAlloc,
    pub(crate) key_s: ArenaAlloc,
    pub(crate) val_w: ArenaAlloc,
    pub(crate) val_s: ArenaAlloc,
    pub(crate) norm_key_w: ArenaAlloc,
    pub(crate) norm_query_w: ArenaAlloc,
    pub(crate) norm_conv_w: ArenaAlloc,
    pub(crate) conv_w: ArenaAlloc,
}

/// Reserves Real Layer-1 PLE tensors in `weight_arena`.
pub(crate) fn reserve_real_ple(
    arena: &mut DeviceArena,
    hidden: usize,
    conv_k: usize,
    quant: WeightQuant,
) -> Result<RealPleAllocs, EngineError> {
    let hc_h = 4 * hidden;
    Ok(RealPleAllocs {
        quant,
        key_w: arena.reserve(quant.qweight_bytes(hc_h, hidden))?,
        key_s: arena.reserve(quant.scale_bytes(hc_h, hidden))?,
        val_w: arena.reserve(quant.qweight_bytes(hidden, hidden))?,
        val_s: arena.reserve(quant.scale_bytes(hidden, hidden))?,
        norm_key_w: arena.reserve(hc_h * 4)?,
        norm_query_w: arena.reserve(hc_h * 4)?,
        norm_conv_w: arena.reserve(hc_h * 4)?,
        conv_w: arena.reserve(conv_k * hc_h * 4)?,
    })
}

const BYTES_PER_GIB: f64 = 1_073_741_824.0;
/// Minimum host RAM headroom kept free for OS, runtime, and prefix cache when prewarming
/// read-only PLE shard mmaps into the Linux page cache (`8 GiB`).
const PLE_PREWARM_MIN_HEADROOM_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Returns `true` when host `MemAvailable` can hold the read-only PLE shard table in
/// Linux page cache while retaining at least `max(8 GiB, ple_bytes / 8)` of free headroom.
///
/// Unlike in-RAM quantized tables (which allocate anonymous heap memory), `MADV_WILLNEED` /
/// `MADV_POPULATE_READ` populates clean, reclaimable file-backed page cache in place without
/// duplicating pages, so a `2x` threshold falsely disables RAM prewarm on 64-96 GiB hosts.
#[must_use]
pub(crate) fn should_prewarm_ple_in_ram(ple_bytes: u64, mem_available_bytes: Option<u64>) -> bool {
    if ple_bytes == 0 {
        return false;
    }
    let headroom = (ple_bytes / 8).max(PLE_PREWARM_MIN_HEADROOM_BYTES);
    let required = ple_bytes.saturating_add(headroom);
    mem_available_bytes.is_some_and(|avail| avail >= required)
}

/// Uploads Real Layer-1 PLE weights from HF safetensors and initializes the direct mmap / in-RAM backing.
#[expect(
    clippy::too_many_arguments,
    reason = "bridges HF loader metadata, reserved device allocations, and runtime upload handles"
)]
pub(crate) fn upload_real_ple(
    cfg: &ModelConfig,
    loader: &SafetensorsLoader,
    layer_prefix: &str,
    hf_ple: &HfPleMeta,
    ple_quant: PleRamQuant,
    allocs: RealPleAllocs,
    weight_arena: &mut DeviceArena,
    list: &mut ImmediateList,
    ring: &mut UploadStagingRing,
    conv_hist: DevSlice,
) -> Result<RealPleState, EngineError> {
    let hidden = cfg.hidden_size as usize;
    let use_q8 = hf_ple.proj_dtype == TensorDType::Q8_0;
    let proj = load_ple_proj(loader, layer_prefix, cfg.ple_layer, use_q8)?;
    let proj_quant = WeightQuant::from_tensor_dtype(proj.dtype)?;
    if proj_quant != allocs.quant {
        return Err(EngineError::InvalidPle(
            "PLE projection quant mismatch between reserve and upload",
        ));
    }
    let meta = load_ple_meta(loader, layer_prefix, cfg.ple_layer, hf_ple.eos_token_id)?;

    let key_w = DevSlice::from_alloc(weight_arena, allocs.key_w)?;
    let key_s = DevSlice::from_alloc(weight_arena, allocs.key_s)?;
    let val_w = DevSlice::from_alloc(weight_arena, allocs.val_w)?;
    let val_s = DevSlice::from_alloc(weight_arena, allocs.val_s)?;
    upload_bytes_arena(weight_arena, list, ring, key_w, &proj.key_qw)?;
    upload_bytes_arena(weight_arena, list, ring, key_s, &proj.key_sc)?;
    upload_bytes_arena(weight_arena, list, ring, val_w, &proj.val_qw)?;
    upload_bytes_arena(weight_arena, list, ring, val_s, &proj.val_sc)?;

    let norm_key_w = DevSlice::from_alloc(weight_arena, allocs.norm_key_w)?;
    let norm_query_w = DevSlice::from_alloc(weight_arena, allocs.norm_query_w)?;
    let norm_conv_w = DevSlice::from_alloc(weight_arena, allocs.norm_conv_w)?;
    let conv_w = DevSlice::from_alloc(weight_arena, allocs.conv_w)?;
    upload_f32_arena(weight_arena, list, ring, norm_key_w, &meta.norm_key_w)?;
    upload_f32_arena(weight_arena, list, ring, norm_query_w, &meta.norm_query_w)?;
    upload_f32_arena(weight_arena, list, ring, norm_conv_w, &meta.norm_conv_w)?;
    upload_f32_arena(weight_arena, list, ring, conv_w, &meta.conv_w)?;

    let ple_dim = hf_ple.ple_dim;
    let (backing, cache, cache_sets) = if ple_quant == PleRamQuant::Bf16Direct {
        let ple_bytes: u64 = hf_ple.shards.iter().map(|s| s.byte_len).sum();
        let mem_available_bytes = xedeek_cpu_moe::mmap::host_mem_available_bytes();
        let ple_gib = ple_bytes as f64 / BYTES_PER_GIB;
        let mem_avail_gib = mem_available_bytes.map(|b| b as f64 / BYTES_PER_GIB);
        if should_prewarm_ple_in_ram(ple_bytes, mem_available_bytes) {
            let backing = PleTableBacking::open_direct_hf_mmap(hf_ple)?;
            if let PleTableBacking::DirectHfMmap {
                ref mmaps,
                ref spans,
                ..
            } = backing
            {
                let mut per_mmap_ranges: Vec<Vec<(usize, usize)>> = vec![Vec::new(); mmaps.len()];
                for span in spans {
                    let len = (span.row_count as usize).saturating_mul(span.row_bytes);
                    if len > 0 {
                        per_mmap_ranges[span.mmap_idx]
                            .push((span.byte_offset, span.byte_offset.saturating_add(len)));
                    }
                }
                for (mmap, ranges) in mmaps.iter().zip(per_mmap_ranges) {
                    let _ = mmap.advise_hugepage();
                    mmap.prewarm_ranges_then_advise_random(ranges, 1);
                }
                tracing::info!(
                    ple_mmap_mode = "ram_prewarm",
                    shards = mmaps.len(),
                    ple_gib,
                    mem_avail_gib,
                    "configured direct HF PLE shard mmap strategy"
                );
            }
            let total_rows = backing.total_rows();
            let cache = RealPleCache::new(ple_dim, total_rows)?;
            (backing, cache, REAL_PLE_CACHE_SETS)
        } else {
            let init = open_direct_io_uring_with_cache(hf_ple, mem_available_bytes)?;
            let cache_mib = init.cache_bytes as f64 / (1024.0 * 1024.0);
            tracing::info!(
                ple_mmap_mode = "direct_io_uring",
                io_uring_active = init.io_uring_active,
                direct_io_active = init.direct_io_active,
                shards = hf_ple.shards.len(),
                ple_gib,
                mem_avail_gib,
                cache_sets = init.cache_sets,
                cache_mib = format_args!("{cache_mib:.1}"),
                "configured direct HF PLE O_DIRECT + io_uring strategy"
            );
            (init.backing, init.cache, init.cache_sets)
        }
    } else {
        let backing = PleTableBacking::open_from_hf(hf_ple, ple_quant)?;
        let total_rows = backing.total_rows();
        let cache = RealPleCache::new(ple_dim, total_rows)?;
        (backing, cache, REAL_PLE_CACHE_SETS)
    };

    let total_rows = backing.total_rows();
    tracing::info!(
        backing = backing.mode_name(),
        ple_dim,
        total_rows,
        cache_sets,
        cache_ways = REAL_PLE_CACHE_WAYS,
        "initialized Layer-1 PLE table directly from HF shards"
    );

    Ok(RealPleState {
        backing,
        cache,
        meta,
        key_proj: LinearWeight {
            quant: allocs.quant,
            w: key_w,
            s: key_s,
            global_scale: 1.0,
            out_features: (4 * hidden) as i32,
            in_features: hidden as i32,
        },
        val_proj: LinearWeight {
            quant: allocs.quant,
            w: val_w,
            s: val_s,
            global_scale: 1.0,
            out_features: hidden as i32,
            in_features: hidden as i32,
        },
        norm_key_w,
        norm_query_w,
        norm_conv_w,
        conv_w,
        conv_hist,
    })
}

#[cfg(test)]
mod tests {
    use super::should_prewarm_ple_in_ram;

    #[test]
    fn should_prewarm_ple_enforces_page_cache_plus_headroom() {
        const GIB: u64 = 1024 * 1024 * 1024;
        assert!(!should_prewarm_ple_in_ram(0, Some(64 * GIB)));
        assert!(!should_prewarm_ple_in_ram(10 * GIB, None));
        // 10 GiB PLE needs 10 + 8 = 18 GiB available.
        assert!(!should_prewarm_ple_in_ram(10 * GIB, Some(17 * GIB)));
        assert!(should_prewarm_ple_in_ram(10 * GIB, Some(18 * GIB)));
        // 38.15 GiB Qwen4 BF16 PLE needs ~46.15 GiB available: enabled on 69 GiB avail, disabled on 32-44 GiB.
        let qwen4_ple_bytes = (38.15 * GIB as f64) as u64;
        assert!(!should_prewarm_ple_in_ram(qwen4_ple_bytes, Some(32 * GIB)));
        assert!(!should_prewarm_ple_in_ram(qwen4_ple_bytes, Some(44 * GIB)));
        assert!(should_prewarm_ple_in_ram(qwen4_ple_bytes, Some(48 * GIB)));
        assert!(should_prewarm_ple_in_ram(qwen4_ple_bytes, Some(69 * GIB)));
    }
}

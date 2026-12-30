//! Declarative two-pass arena builder and host backing initializer for Real Layer-1 PLE weights.

use xedeek_core::ModelConfig;
use xedeek_model_io::{HfPleMeta, PleRamQuant};

use super::table::{open_direct_io_uring_with_cache, PleCache, PleTableBacking, PleTableState};
use crate::arena_upload::WeightPass;
use crate::policy::host_memory::{PleHostStrategy, PLE_CACHE_SETS, PLE_CACHE_WAYS};
use crate::EngineError;

/// Declarative two-pass reserve & HF upload for Real Layer-1 PLE weights + host backing.
pub(crate) fn load_ple_table_pass(
    p: &mut WeightPass<'_>,
    cfg: &ModelConfig,
    lp: &str,
    hf_ple: &HfPleMeta,
    (ple_quant, ple_strategy, ple_cache_sets): (PleRamQuant, PleHostStrategy, usize),
) -> Result<Option<PleTableState>, EngineError> {
    let h = cfg.hidden_size as usize;
    let c4 = 16 * h;
    let base = format!("{lp}{}.ple", cfg.residual.ple_layer);
    let key_proj = p.linear_probed(&format!("{base}.key_proj"), hf_ple.proj_dtype, 4 * h, h)?;
    let val_proj = p.linear_probed(&format!("{base}.value_proj"), hf_ple.proj_dtype, h, h)?;
    let a = [
        p.step_alloc(c4)?,
        p.step_alloc(c4)?,
        p.step_alloc(c4)?,
        p.step_alloc(hf_ple.conv_k * c4)?,
    ];
    if !p.is_upload() {
        return Ok(None);
    }

    let meta = p
        .source()?
        .load_ple_meta(lp, cfg.residual.ple_layer, hf_ple.eos_token_id)?;
    let norm_key_w = p.upload_alloc(a[0], bytemuck::cast_slice(&meta.norm_key_w))?;
    let norm_query_w = p.upload_alloc(a[1], bytemuck::cast_slice(&meta.norm_query_w))?;
    let norm_conv_w = p.upload_alloc(a[2], bytemuck::cast_slice(&meta.norm_conv_w))?;
    let conv_w = p.upload_alloc(a[3], bytemuck::cast_slice(&meta.conv_w))?;

    let ple_dim = hf_ple.ple_dim;
    let (backing, cache, cache_sets) = if ple_strategy == PleHostStrategy::DirectIoUring {
        let init = open_direct_io_uring_with_cache(hf_ple, ple_cache_sets)?;
        tracing::info!(
            ple_mmap_mode = "direct_io_uring",
            io_uring = init.io_uring_active,
            direct_io = init.direct_io_active,
            shards = hf_ple.shards.len(),
            cache_sets = init.cache_sets,
            cache_mib = format_args!("{:.1}", init.cache_bytes as f64 / 1_048_576.0),
            "configured direct HF PLE O_DIRECT + io_uring strategy"
        );
        (init.backing, init.cache, init.cache_sets)
    } else {
        let b = if ple_strategy == PleHostStrategy::RamPrewarmMmap {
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
                    let sc_len = (s.row_count as usize).saturating_mul(s.scale_row_bytes);
                    if sc_len > 0 {
                        per[s.scale_mmap_idx].push((
                            s.scale_byte_offset,
                            s.scale_byte_offset.saturating_add(sc_len),
                        ));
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
    }))
}

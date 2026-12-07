//! Two-pass direct HuggingFace Safetensors loader with `DeviceArena` reservation,
//! double-buffered pinned H2D hot expert upload, owned host cold expert banks, and
//! zero-copy HF PLE shard mmap.

mod alloc;
pub(crate) mod experts;
mod layers;
pub(crate) mod ple;
mod reserve;

use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker};
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_cpu_moe::{fs_available_bytes, host_mem_available_bytes, CpuMoeEngine};
use xedeek_hf::{
    inspect_hf_dir, load_dynamic_hc, load_linear, load_norm_f32, load_tensor_f16_bytes,
    SafetensorsLoader,
};
use xedeek_l0::{
    DeviceArena, DeviceBuffer, EventPool, KernelCatalog, KernelUnit, L0Context, L0Runtime,
    PinnedHostBuffer,
};

use crate::causal_target::{
    upload_bytes_arena, upload_f32_arena, with_upload_ring, DenseNvfp4SeqBuf, ExpertByteLens,
    ExpertQuant,
};
use crate::flash_next::loader::alloc::{
    alloc_batch_decode_scratch, alloc_kv_buffers, alloc_workspace,
};
use crate::flash_next::loader::experts::{parse_persisted_hot_order, PersistedHotOrder};
use crate::flash_next::loader::layers::{upload_all_layers, LayerUploadCtx};
use crate::flash_next::loader::ple::{
    reserve_dhc, reserve_ple_table, upload_dhc, upload_ple_table, DhcAllocs,
};
use crate::flash_next::loader::reserve::reserve_layer;
use crate::flash_next::model_types::{
    DevSlice, DynamicHcDeviceWeights, FlashNextLoadOptions, LoadedModel, PleBackend, WeightQuant,
    MAX_FLASH_NEXT_BATCH_SIZE,
};
use crate::flash_next::moe_packs::{
    PrefillMoeScratch, RoutedPack, SIZEOF_PREFILL_MOE_META, SIZEOF_PREFILL_ROUTED_PACK,
};
use crate::flash_next::prep::budget::{
    compute_auto_vram_cap_bytes, estimate_vram_budget_slots, host_sparse_kv_vram_cap_for_layers,
    plan_nonuniform_hot_caps, ColdExpertBacking, HostMemoryInput, HostMemoryPlan, VramBudgetParams,
    DEFAULT_VRAM_HEADROOM_BYTES, MAX_VERIFY_M, PREFILL_CHUNK_M,
};
use crate::flash_next::step_metrics::{EngineStepTracker, PrecomputedStepBytes};
use crate::lm_head::upload_packed_linear_arena;
use crate::EngineError;

/// Loads a `Qwen3.8-Flash-Next` / `Qwen4-35B-A3B` HuggingFace Safetensors directory onto GPU + CPU.
pub fn load_flash_next_model(
    hf_dir: impl AsRef<Path>,
    opts: &FlashNextLoadOptions,
) -> Result<LoadedModel, EngineError> {
    let t0 = Instant::now();
    let hf_dir = hf_dir.as_ref();
    let manifest = inspect_hf_dir(hf_dir)?;
    let loader = SafetensorsLoader::open(hf_dir)?;
    let mut cfg = manifest.config;
    cfg.validate()?;
    cfg.normalize_active_vocab();

    let n_layers = cfg.num_hidden_layers as usize;
    let hidden = cfg.hidden_size as usize;
    let num_experts = cfg.num_experts as usize;
    let inter = cfg.moe_intermediate_size as usize;
    let max_ctx = opts
        .max_ctx
        .min(cfg.max_position_embeddings as usize)
        .max(1);
    let prefill_chunk_m = opts.prefill_chunk_m.clamp(1, PREFILL_CHUNK_M);
    let max_batch_size = opts.max_batch_size.clamp(1, MAX_FLASH_NEXT_BATCH_SIZE);

    let gu_dtype = manifest.gu_dtype;
    let dn_dtype = manifest.dn_dtype;
    let lm_head_quant = WeightQuant::from_tensor_dtype(manifest.lm_head_dtype)?;
    let gu_quant = ExpertQuant::from_tensor_dtype(gu_dtype)?;
    let dn_quant = ExpertQuant::from_tensor_dtype(dn_dtype)?;
    let gu_is_nvfp4 = gu_quant == ExpertQuant::Nvfp4G16;
    let dn_is_nvfp4 = dn_quant == ExpertQuant::Nvfp4G16;

    let gu_qw_u32 = gu_quant.qweight_u32_count(2 * inter, hidden);
    let gu_sc_bytes = gu_quant.scale_bytes(2 * inter, hidden);
    let dn_qw_u32 = dn_quant.qweight_u32_count(hidden, inter);
    let dn_sc_bytes = dn_quant.scale_bytes(hidden, inter);
    let lens = ExpertByteLens {
        gu_qw: gu_qw_u32 * 4,
        gu_sc: gu_sc_bytes,
        dn_qw: dn_qw_u32 * 4,
        dn_sc: dn_sc_bytes,
    };

    let (has_dynamic_hc, dhc_quant, dhc_lr, dhc_upk) =
        if let Some(dm) = manifest.layer_dhc.first().copied().flatten() {
            (
                true,
                WeightQuant::from_tensor_dtype(dm.dtype)?,
                dm.lowrank,
                dm.up_k_pad,
            )
        } else {
            (false, WeightQuant::W4A16G128, 0usize, 0usize)
        };

    let (ple_mode, ple_proj_quant, ple_conv_k) = if let Some(ref pm) = manifest.ple_meta {
        (
            true,
            WeightQuant::from_tensor_dtype(pm.proj_dtype)?,
            pm.conv_k,
        )
    } else {
        (false, WeightQuant::W4A16G128, 4usize)
    };

    let ctx = L0Context::new()?;
    let total_vram_bytes =
        usize::try_from(ctx.device_info().total_vram_bytes).unwrap_or(usize::MAX);
    let explicit_cap = opts
        .vram_cap_bytes
        .map_or(0, |b| usize::try_from(b).unwrap_or(usize::MAX));
    let vram_cap_bytes = compute_auto_vram_cap_bytes(
        total_vram_bytes,
        total_vram_bytes,
        DEFAULT_VRAM_HEADROOM_BYTES,
        explicit_cap,
        usize::try_from(opts.vram_extra_reserve_bytes).unwrap_or(usize::MAX),
    ) as u64;
    let num_gdn = (0..n_layers)
        .filter(|&l| cfg.is_gdn_layer(l as u32))
        .count();
    let num_qsa = n_layers.saturating_sub(num_gdn);
    let hot_cap = if let Some(c) = opts.hot_experts_per_layer {
        c.min(num_experts)
    } else {
        let bp = VramBudgetParams {
            max_ctx,
            lm_head_quant,
            gu_dtype,
            dn_dtype,
            has_dynamic_hc,
            dhc_quant,
            dhc_lowrank: dhc_lr,
            dhc_up_k_pad: dhc_upk,
            ple_mode,
            ple_proj_quant,
            host_sparse_kv: max_ctx > host_sparse_kv_vram_cap_for_layers(num_qsa),
            effective_vram_cap_bytes: vram_cap_bytes as usize,
        };
        estimate_vram_budget_slots(&cfg, &bp, max_batch_size)?.recommended_hot_cap
    };
    let (hot_order_path, persisted_hot_order) = match opts
        .kv_cache_dir
        .as_deref()
        .map(|d| resolve_persisted_hot_order(&manifest.fingerprint, d, n_layers, num_experts))
    {
        Some((path, persisted)) => (Some(path), persisted),
        None => (None, None),
    };
    let persisted_counts = persisted_hot_order
        .as_ref()
        .and_then(|p| p.counts_by_eid.as_deref());
    let layer_hot_caps =
        plan_nonuniform_hot_caps(&cfg, hot_cap, opts.nonuniform_slots, persisted_counts)?;

    let rcfg = ExpertResidencyConfig {
        num_layers: n_layers as u32,
        num_experts: cfg.num_experts,
        hot_capacity: hot_cap as u32,
        per_layer_hot_capacity: layer_hot_caps.clone(),
        halve_interval: 384,
        rebalance_interval: 6,
        cooldown_steps: 16,
        max_swaps_per_rebalance: 2,
        hysteresis_ratio: 1.5,
        min_freq_margin: 5,
    };
    let mut residency = ExpertResidencyTracker::new(rcfg)?;
    if let Some(counts) = persisted_counts {
        residency.seed_lifetime_counts(counts, 10_000_000);
    }

    let mut runtime = L0Runtime::new(ctx.clone());
    let catalog = KernelCatalog::load_units_from_dir(
        &ctx,
        &opts.kernels_dir,
        &[
            KernelUnit::HcQsaPle,
            KernelUnit::GatedDeltanet,
            KernelUnit::GqaRope,
            KernelUnit::W4a16Gemv,
            KernelUnit::MoeW3a16,
            KernelUnit::MoeW4a16,
            KernelUnit::NormsRope,
            KernelUnit::EmbedSample,
            KernelUnit::FlashAttn,
            KernelUnit::Nvfp4,
        ],
    )?;

    // Pass 1: reserve weight_arena + state_arena (metadata-only, zero weight reads)
    let mut weight_arena = DeviceArena::for_device(&ctx);
    let final_norm_len = if manifest.final_dhc.is_some() {
        4 * hidden
    } else {
        hidden
    };
    let h_fn = weight_arena.reserve(final_norm_len * 4)?;
    let lm_vocab = cfg.active_lm_head_vocab as usize;
    let h_lm_w = weight_arena.reserve(lm_head_quant.qweight_bytes(lm_vocab, hidden))?;
    let h_lm_s = weight_arena.reserve(lm_head_quant.scale_bytes(lm_vocab, hidden))?;
    let h_mean_hc = weight_arena.reserve(4 * 4)?;
    let h_final_dhc = match manifest.final_dhc {
        Some(dm) => reserve_dhc(&mut weight_arena, dm, hidden)?,
        None => DhcAllocs::default(),
    };
    let ple_table_allocs = ple_mode
        .then(|| reserve_ple_table(&mut weight_arena, hidden, ple_conv_k, ple_proj_quant))
        .transpose()?;

    let mut lr = Vec::with_capacity(n_layers);
    for (l, &lcap) in layer_hot_caps.iter().enumerate() {
        lr.push(reserve_layer(
            &mut weight_arena,
            &manifest,
            &loader,
            l,
            lcap as usize,
            lens.gu_qw,
            lens.gu_sc,
            lens.dn_qw,
            lens.dn_sc,
            gu_is_nvfp4,
            dn_is_nvfp4,
        )?);
    }

    let mut state_arena = DeviceArena::for_device(&ctx);
    let gdn_conv_layer_b = 4 * (cfg.gdn_qkv_dim() as usize) * 2;
    let gdn_rec_layer_b = (cfg.gdn_num_v_heads as usize) * (cfg.gdn_head_dim as usize).pow(2) * 4;
    let h_gdn_conv = (num_gdn > 0)
        .then(|| state_arena.reserve(num_gdn * gdn_conv_layer_b))
        .transpose()?;
    let h_gdn_rec = (num_gdn > 0)
        .then(|| state_arena.reserve(num_gdn * gdn_rec_layer_b))
        .transpose()?;
    let max_blocks = if cfg.qsa_compress > 0 {
        max_ctx.div_ceil(cfg.qsa_compress as usize).max(1)
    } else {
        1
    };
    let mut h_kidx = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        let alloc = (!cfg.is_gdn_layer(l as u32) && cfg.qsa_indexer_heads > 0)
            .then(|| state_arena.reserve(max_blocks * (cfg.qsa_indexer_head_dim as usize) * 4))
            .transpose()?;
        h_kidx.push(alloc);
    }
    let h_ple_hist = ple_mode
        .then(|| state_arena.reserve(10 * 4 * hidden * 4))
        .transpose()?;

    let extra_slots = max_batch_size.saturating_sub(1);
    let mut h_extra_gdn_conv = Vec::with_capacity(extra_slots);
    let mut h_extra_gdn_rec = Vec::with_capacity(extra_slots);
    let mut h_extra_kidx = Vec::with_capacity(extra_slots);
    let mut h_extra_ple_hist = Vec::with_capacity(extra_slots);
    for _ in 0..extra_slots {
        h_extra_gdn_conv.push(
            (num_gdn > 0)
                .then(|| state_arena.reserve(num_gdn * gdn_conv_layer_b))
                .transpose()?,
        );
        h_extra_gdn_rec.push(
            (num_gdn > 0)
                .then(|| state_arena.reserve(num_gdn * gdn_rec_layer_b))
                .transpose()?,
        );
        let mut slot_kidx = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let alloc = (!cfg.is_gdn_layer(l as u32) && cfg.qsa_indexer_heads > 0)
                .then(|| state_arena.reserve(max_blocks * (cfg.qsa_indexer_head_dim as usize) * 4))
                .transpose()?;
            slot_kidx.push(alloc);
        }
        h_extra_kidx.push(slot_kidx);
        h_extra_ple_hist.push(
            ple_mode
                .then(|| state_arena.reserve(10 * 4 * hidden * 4))
                .transpose()?,
        );
    }

    weight_arena.materialize(&ctx)?;
    state_arena.materialize(&ctx)?;
    let weight_vram_bytes = weight_arena.total_allocated_bytes() as u64;

    let final_norm = DevSlice::from_alloc(&weight_arena, h_fn)?;
    let lm_head_w = DevSlice::from_alloc(&weight_arena, h_lm_w)?;
    let lm_head_s = DevSlice::from_alloc(&weight_arena, h_lm_s)?;
    let mean_hc_weights = DevSlice::from_alloc(&weight_arena, h_mean_hc)?;
    let gdn_conv_all = h_gdn_conv
        .map(|a| DevSlice::from_alloc(&state_arena, a))
        .transpose()?
        .unwrap_or_default();
    let gdn_rec_all = h_gdn_rec
        .map(|a| DevSlice::from_alloc(&state_arena, a))
        .transpose()?
        .unwrap_or_default();
    let ple_conv_hist_slice = h_ple_hist
        .map(|a| DevSlice::from_alloc(&state_arena, a))
        .transpose()?
        .unwrap_or_default();
    let mut extra_gdn_conv_all = Vec::with_capacity(extra_slots);
    let mut extra_gdn_rec_all = Vec::with_capacity(extra_slots);
    let mut extra_qsa_k_idx = Vec::with_capacity(extra_slots);
    let mut extra_ple_conv_hist = Vec::with_capacity(extra_slots);
    for s in 0..extra_slots {
        extra_gdn_conv_all.push(
            h_extra_gdn_conv[s]
                .map(|a| DevSlice::from_alloc(&state_arena, a))
                .transpose()?
                .unwrap_or_default(),
        );
        extra_gdn_rec_all.push(
            h_extra_gdn_rec[s]
                .map(|a| DevSlice::from_alloc(&state_arena, a))
                .transpose()?
                .unwrap_or_default(),
        );
        let mut slot_kidx = Vec::with_capacity(n_layers);
        for alloc_opt in &h_extra_kidx[s] {
            slot_kidx.push(
                alloc_opt
                    .map(|a| DevSlice::from_alloc(&state_arena, a))
                    .transpose()?
                    .unwrap_or_default(),
            );
        }
        extra_qsa_k_idx.push(slot_kidx);
        extra_ple_conv_hist.push(
            h_extra_ple_hist[s]
                .map(|a| DevSlice::from_alloc(&state_arena, a))
                .transpose()?
                .unwrap_or_default(),
        );
    }

    // Pass 2: stream global tensors + per-layer weights + hot experts directly from HF shards
    let list = runtime.compute()?;
    let root_prefix = manifest
        .layer_prefix
        .strip_suffix("layers.")
        .unwrap_or("model.");
    let final_norm_key = if h_final_dhc.active {
        format!("{root_prefix}hyper_connection_mixer.hc_norm.weight")
    } else {
        format!("{root_prefix}norm.weight")
    };
    let lm_prefix = if loader.has("lm_head.weight")
        || loader.has("lm_head.qweight")
        || loader.has("lm_head.weight_packed")
    {
        "lm_head".to_owned()
    } else {
        format!("{root_prefix}embed_tokens")
    };
    let total_cold_bytes = (n_layers as u64)
        .saturating_mul(num_experts as u64)
        .saturating_mul((lens.gu_qw + lens.gu_sc + lens.dn_qw + lens.dn_sc) as u64);
    let spill_dir = opts
        .cold_expert_spill_dir
        .clone()
        .unwrap_or_else(std::env::temp_dir);
    let avail_ram = host_mem_available_bytes();
    let avail_disk = fs_available_bytes(&spill_dir);
    let (ple_bytes, ple_dim, ple_total_rows) = manifest.ple_meta.as_ref().map_or((0, 0, 0), |pm| {
        let bytes: u64 = pm.shards.iter().map(|s| s.byte_len).sum();
        let rows: u64 = pm.shards.iter().map(|s| s.row_count).sum();
        (bytes, pm.ple_dim, rows)
    });
    let host_plan = HostMemoryPlan::plan(&HostMemoryInput {
        total_cold_bytes,
        ple_quant: opts.ple_quant,
        ple_bytes,
        ple_dim,
        ple_total_rows,
        avail_ram_bytes: avail_ram,
        avail_disk_bytes: avail_disk,
        cold_backing_override: opts.cold_expert_backing,
    });
    let gib = 1024.0 * 1024.0 * 1024.0;
    if matches!(
        host_plan.cold_backing_reason,
        "insufficient_disk_fallback" | "env_override_insufficient_disk"
    ) {
        tracing::warn!(
            cold_expert_backing = host_plan.cold_backing.as_str(),
            reason = host_plan.cold_backing_reason,
            total_cold_gib = format_args!("{:.2}", total_cold_bytes as f64 / gib),
            avail_ram_gib = format_args!("{:.2}", avail_ram.unwrap_or(0) as f64 / gib),
            avail_disk_gib = format_args!("{:.2}", avail_disk.unwrap_or(0) as f64 / gib),
            spill_dir = %spill_dir.display(),
            "FlashNextMoe cold-expert spill skipped due to low disk headroom; falling back to heap"
        );
    } else {
        tracing::info!(
            cold_expert_backing = host_plan.cold_backing.as_str(),
            reason = host_plan.cold_backing_reason,
            ple_strategy = ?host_plan.ple_strategy,
            ple_cache_sets = host_plan.ple_cache_sets,
            total_cold_gib = format_args!("{:.2}", total_cold_bytes as f64 / gib),
            avail_ram_gib = format_args!("{:.2}", avail_ram.unwrap_or(0) as f64 / gib),
            avail_disk_gib = format_args!("{:.2}", avail_disk.unwrap_or(0) as f64 / gib),
            spill_dir = %spill_dir.display(),
            "FlashNextMoe host memory plan selected"
        );
    }
    let cold_expert_spill_dir =
        (host_plan.cold_backing == ColdExpertBacking::TmpFileMmap).then_some(spill_dir.as_path());

    let u_ctx = LayerUploadCtx {
        manifest: &manifest,
        ctx: &ctx,
        lr: &lr,
        h_kidx: &h_kidx,
        layer_hot_caps: &layer_hot_caps,
        lens,
        gu_is_nvfp4,
        dn_is_nvfp4,
        gdn_conv_all,
        gdn_rec_all,
        gdn_conv_layer_b,
        gdn_rec_layer_b,
        persisted_hot_order: persisted_hot_order.as_ref(),
        cold_expert_spill_dir,
    };
    let (lm_head, final_dhc, embed_tokens_f16, uploaded, ple) =
        with_upload_ring(&ctx, list, |ring, list| {
            let final_norm_v = load_norm_f32(&loader, &final_norm_key, true)?;
            upload_f32_arena(&mut weight_arena, list, ring, final_norm, &final_norm_v)?;

            let lm_packed = load_linear(
                &loader,
                &lm_prefix,
                manifest.lm_head_dtype,
                manifest.fp8_block_size,
            )?;
            let lm_head = upload_packed_linear_arena(
                &mut weight_arena,
                list,
                ring,
                &lm_packed,
                lm_head_w,
                lm_head_s,
            )?;
            drop(lm_packed);

            let mean_bytes: Vec<u8> = [0.25f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
            upload_bytes_arena(&mut weight_arena, list, ring, mean_hc_weights, &mean_bytes)?;
            let final_dhc = if h_final_dhc.active {
                let use_q8 = h_final_dhc.quant == WeightQuant::Q8G128;
                let packed = load_dynamic_hc(
                    &loader,
                    &format!("{root_prefix}hyper_connection_mixer"),
                    use_q8,
                    false,
                )?;
                upload_dhc(
                    &mut weight_arena,
                    list,
                    ring,
                    &packed,
                    &h_final_dhc,
                    final_norm,
                    hidden,
                )?
            } else {
                DynamicHcDeviceWeights::default()
            };

            let (_, embed_tokens_f16) =
                load_tensor_f16_bytes(&loader, &format!("{root_prefix}embed_tokens.weight"))?;

            let uploaded = upload_all_layers(
                &loader,
                &u_ctx,
                &mut weight_arena,
                &state_arena,
                list,
                ring,
                &mut residency,
            )?;

            let ple = if let (Some(pa), Some(ref hf_ple)) = (ple_table_allocs, &manifest.ple_meta) {
                let state = upload_ple_table(
                    &cfg,
                    &loader,
                    &manifest.layer_prefix,
                    hf_ple,
                    opts.ple_quant,
                    host_plan,
                    pa,
                    &mut weight_arena,
                    list,
                    ring,
                    ple_conv_hist_slice,
                )?;
                PleBackend::Real {
                    state: Box::new(state),
                    extra_conv_hist: extra_ple_conv_hist,
                }
            } else {
                PleBackend::None
            };

            Ok((lm_head, final_dhc, embed_tokens_f16, uploaded, ple))
        })?;
    let layers = uploaded.layers;
    let host_layers = uploaded.host_layers;
    let layer_experts_gu_gs = uploaded.layer_experts_gu_gs;
    let layer_experts_dn_gs = uploaded.layer_experts_dn_gs;
    let nvfp4_seq = uploaded
        .need_nvfp4_seq
        .then(|| DenseNvfp4SeqBuf::allocate(&ctx, list, PREFILL_CHUNK_M.max(MAX_VERIFY_M)))
        .transpose()?;

    let alloc_kv = alloc_kv_buffers(
        &cfg,
        num_qsa,
        &ctx,
        list,
        max_ctx,
        max_batch_size,
        &spill_dir,
        opts.qsa_nvme_threshold_tokens,
        opts.qsa_cold_window_pages,
    )?;
    let kv_layers = alloc_kv.kv_layers;
    let d_kv_page_table = alloc_kv.d_kv_page_table;
    let extra_kv_page_tables = alloc_kv.extra_kv_page_tables;
    let qsa_vram_cap_tokens = alloc_kv.vram_cap_tokens;
    let host_sparse_kv = alloc_kv.host_sparse_kv;
    let extra_host_sparse_kv = alloc_kv.extra_host_sparse_kv;
    let kv_alloc = alloc_kv.kv_alloc;
    let kv_pool = alloc_kv.kv_pool;
    let batch_scratch = alloc_batch_decode_scratch(&ctx, max_batch_size)?;
    let extra_pt_bytes: usize = extra_kv_page_tables.iter().map(DeviceBuffer::len).sum();
    let batch_scratch_bytes = batch_scratch.as_ref().map_or(0, |b| {
        b.d_batch_routed_pack.len() + b.d_dev_hot_batch_meta.len()
    });
    let state_kv_vram_bytes = (state_arena.total_allocated_bytes()
        + kv_layers
            .iter()
            .map(|kv| kv.k_pages.len() + kv.v_pages.len() + kv.k_scales.len() + kv.v_scales.len())
            .sum::<usize>()
        + d_kv_page_table.len()
        + extra_pt_bytes
        + batch_scratch_bytes) as u64;
    let all_resident = layer_hot_caps.iter().all(|&c| (c as usize) >= num_experts);
    let pcie_miss_cap = if all_resident { 0 } else { opts.pcie_miss_cap };
    let (workspace_arena, ws) = alloc_workspace(
        &cfg,
        &ctx,
        list,
        max_ctx,
        dhc_lr,
        dhc_upk,
        pcie_miss_cap,
        [lens.gu_qw, lens.gu_sc, lens.dn_qw, lens.dn_sc],
        max_batch_size,
        uploaded.need_qkv_planar,
        gu_is_nvfp4,
        dn_is_nvfp4,
    )?;
    let workspace_vram_bytes = workspace_arena.total_allocated_bytes() as u64;

    let mut d_slot_table = DeviceBuffer::alloc_aligned(&ctx, (n_layers * num_experts * 2).max(64))?;
    let mut h_slot_table = vec![-1i16; n_layers * num_experts];
    for (l, row) in h_slot_table.chunks_exact_mut(num_experts).enumerate() {
        for (e, dst) in row.iter_mut().enumerate() {
            *dst = residency.slot_of(l as u32, e as u32)?;
        }
    }
    let st_bytes: Vec<u8> = h_slot_table.iter().flat_map(|s| s.to_le_bytes()).collect();
    let mut st_stage = PinnedHostBuffer::alloc_aligned(&ctx, st_bytes.len().max(64))?;
    st_stage.write_bytes(&st_bytes)?;
    list.copy_h2d(&mut d_slot_table, &st_stage, st_bytes.len(), None, &[])?;

    state_arena.for_each_slab_mut(|slab| list.fill_zero_at(slab, 0, slab.len(), None, &[]))?;
    list.synchronize()?;

    let expert_bytes = lens.gu_qw + lens.gu_sc + lens.dn_qw + lens.dn_sc;
    let cpu_threads = opts.cpu_threads;
    let model_name = hf_dir
        .file_name()
        .map_or_else(|| "xedeek".into(), |s| s.to_string_lossy().into_owned());

    let sync_pool = EventPool::new(&ctx, 12)?;
    let ev_route = sync_pool.create_event()?;
    let ev_hot_moe = sync_pool.create_event()?;
    let ev_qsa_sync = sync_pool.create_event()?;
    let ev_promo = sync_pool.create_event()?;
    let ev_dma = [sync_pool.create_event()?, sync_pool.create_event()?];
    let ev_wave_compute = [sync_pool.create_event()?, sync_pool.create_event()?];
    let ev_wave_meta = [sync_pool.create_event()?, sync_pool.create_event()?];

    let cpu_engine = std::thread::spawn(move || CpuMoeEngine::new(cpu_threads))
        .join()
        .map_err(|_| EngineError::Runtime("cpu moe engine init panicked".into()))?;

    let gdn_state_rw_bytes = (gdn_conv_all.alloc.size + gdn_rec_all.alloc.size) as u64;
    let ple_row_bytes = manifest
        .ple_meta
        .as_ref()
        .and_then(|pm| {
            pm.shards
                .first()
                .map(|s| s.dtype.row_bytes(pm.ple_dim) as u64)
        })
        .unwrap_or(0);
    let step_bytes = PrecomputedStepBytes::compute(
        &cfg,
        KvQuantMode::Q8_0,
        weight_vram_bytes,
        gdn_state_rw_bytes,
        qsa_vram_cap_tokens,
        &layer_hot_caps,
        expert_bytes as u64,
        ple_row_bytes,
    );

    let last_hot_order_save_routed = residency.lifetime_total_routed();
    Ok(LoadedModel {
        model_name,
        config: cfg,
        runtime,
        catalog,
        cpu_engine,
        embed_tokens_f16,
        model_dir: hf_dir.to_path_buf(),
        hf_fingerprint: manifest.fingerprint,
        gu_quant,
        dn_quant,
        gu_qw_u32,
        gu_sc_bytes,
        dn_qw_u32,
        dn_sc_bytes,
        layer_experts_gu_gs,
        layer_experts_dn_gs,
        nvfp4_seq,
        max_ctx,
        qsa_vram_cap_tokens,
        hot_cap,
        layer_hot_caps,
        weight_arena,
        state_arena,
        workspace_arena,
        weight_vram_bytes,
        state_kv_vram_bytes,
        workspace_vram_bytes,
        vram_cap_bytes,
        final_norm,
        lm_head,
        mean_hc_weights,
        final_dhc,
        layers: layers.into(),
        host_layers,
        residency,
        d_slot_table,
        h_slot_table,
        kv_layers,
        d_kv_page_table,
        kv_quant: KvQuantMode::Q8_0,
        kv_alloc,
        host_sparse_kv,
        gdn_conv_all,
        gdn_rec_all,
        gdn_rec_alt: None,
        gdn_rec_swapped: false,
        num_gdn_layers: num_gdn,
        ple,
        ws,
        d_prefill_routed_pack: DeviceBuffer::alloc_aligned(&ctx, SIZEOF_PREFILL_ROUTED_PACK)?,
        d_prefill_moe_meta: DeviceBuffer::alloc_aligned(&ctx, SIZEOF_PREFILL_MOE_META)?,
        ev_route,
        ev_hot_moe,
        ev_qsa_sync,
        ev_promo,
        ev_dma,
        ev_wave_compute,
        ev_wave_meta,
        h_embed_stage: PinnedHostBuffer::alloc_aligned(&ctx, prefill_chunk_m * 4 * hidden * 2)?,
        h_x_norm: PinnedHostBuffer::alloc_aligned(&ctx, prefill_chunk_m * hidden * 2)?,
        h_y_cpu: PinnedHostBuffer::alloc_aligned(&ctx, prefill_chunk_m * hidden * 2)?,
        h_ple_emb: PinnedHostBuffer::alloc_aligned(&ctx, prefill_chunk_m * hidden * 2)?,
        h_routed_pack: PinnedHostBuffer::alloc_aligned(&ctx, std::mem::size_of::<RoutedPack>())?,
        h_prefill_routed_pack: PinnedHostBuffer::alloc_aligned(&ctx, SIZEOF_PREFILL_ROUTED_PACK)?,
        h_prefill_moe_meta: PinnedHostBuffer::alloc_aligned(&ctx, SIZEOF_PREFILL_MOE_META)?,
        h_out_tok: PinnedHostBuffer::alloc_aligned(&ctx, 4)?,
        h_logits: PinnedHostBuffer::alloc_aligned(&ctx, (cfg.active_lm_head_vocab as usize) * 4)?,
        h_promo_stage: PinnedHostBuffer::alloc_aligned(
            &ctx,
            (2 * (expert_bytes + 12)).max(SIZEOF_PREFILL_MOE_META),
        )?,
        h_pcie_stage: PinnedHostBuffer::alloc_aligned(
            &ctx,
            (pcie_miss_cap * (expert_bytes + 12)).max(64),
        )?,
        h_wave_meta: [
            PinnedHostBuffer::alloc_aligned(&ctx, SIZEOF_PREFILL_MOE_META)?,
            PinnedHostBuffer::alloc_aligned(&ctx, SIZEOF_PREFILL_MOE_META)?,
        ],
        tok_hist: [0, 0],
        prefill_chunk_m,
        pcie_miss_cap,
        enable_eplb: opts.enable_eplb,
        moe_scratch: PrefillMoeScratch::new(num_experts),
        lbl_ws: None,
        step_bytes,
        step_tracker: EngineStepTracker::default(),
        hot_order_path,
        last_hot_order_save_routed,
        max_batch_size,
        kv_pool,
        extra_kv_page_tables,
        extra_host_sparse_kv,
        extra_gdn_conv_all,
        extra_gdn_rec_all,
        gdn_conv_layer_bytes: gdn_conv_layer_b,
        gdn_rec_layer_bytes: gdn_rec_layer_b,
        extra_qsa_k_idx,
        extra_tok_hist: vec![[0, 0]; extra_slots],
        batch_scratch,
        active_multimodal: None,
        load_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

fn resolve_persisted_hot_order(
    hf_fingerprint: &str,
    dir: &Path,
    n_layers: usize,
    num_experts: usize,
) -> (PathBuf, Option<PersistedHotOrder>) {
    let tag = &hf_fingerprint[..hf_fingerprint.len().min(32)];
    let path = dir.join(format!("hot_order_{tag}.bin"));
    let parsed = std::fs::read(&path)
        .ok()
        .and_then(|raw| parse_persisted_hot_order(&raw, n_layers, num_experts));
    (path, parsed)
}

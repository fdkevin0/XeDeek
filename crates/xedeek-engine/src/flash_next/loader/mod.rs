//! Two-pass direct HuggingFace Safetensors loader with `DeviceArena` reservation,
//! double-buffered pinned H2D hot expert upload, owned host cold expert banks, and
//! zero-copy HF PLE shard mmap.

pub(crate) mod alloc;
pub(crate) mod experts;
pub(crate) mod layers;

use std::path::{Path, PathBuf};
use std::time::Instant;

use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{model_registry::WeightPrecision, ModelConfig, TensorDType};
use xedeek_cpu_moe::{fs_available_bytes, host_mem_available_bytes, CpuMoeEngine};
use xedeek_hf::{
    inspect_model_path, load_tensor_f16_bytes,
    precision::{dense_targets, validate_precision},
    require_packed_experts, CheckpointSource, HfDirManifest, SafetensorsLoader,
};
use xedeek_l0::{
    DeviceArena, DeviceBuffer, Event, EventPool, ImmediateList, KernelCatalog, KernelUnit,
    L0Context, L0Runtime, PinnedHostBuffer,
};

use crate::arena_upload::{opt_slice, reserve_if, run_two_pass};
use crate::causal_target::{DenseNvfp4SeqBuf, ExpertByteLens, ExpertQuant, MAX_VERIFY_M};
use crate::flash_next::loader::alloc::{alloc_kv_and_slots, alloc_workspace, WorkspaceAllocConfig};
use crate::flash_next::loader::experts::{try_load_persisted_hot_order, PersistedHotOrder};
use crate::flash_next::loader::layers::{load_all_layers_pass, load_dhc_pass, LayerUploadCtx};
use crate::flash_next::model_config_types::PrefillParityMode;
use crate::flash_next::model_types::{
    BatchDecodeScratch, DevSlice, DynamicHcDeviceWeights, FlashNextLoadOptions, LoadedModel,
    RuntimeStaging, WeightQuant, MAX_FLASH_NEXT_BATCH_SIZE,
};
use crate::flash_next::prep::budget::{
    estimate_vram_budget_slots, plan_nonuniform_hot_caps, summarize_manifest_dhc, VramBudgetParams,
};
use crate::kv::tiered::host_sparse::host_sparse_kv_vram_cap_for_layers;
use crate::kv::PrefillPlan;
use crate::moe::{
    PrefillMoeScratch, RoutedPack, GPU_VERIFY_TOPK, PREFILL_CHUNK_M, SIZEOF_PREFILL_MOE_META,
    SIZEOF_PREFILL_ROUTED_PACK,
};
use crate::ple::loader::load_ple_table_pass;
use crate::ple::table::PleTableState;
use crate::policy::host_memory::{ColdExpertBacking, HostMemoryInput, HostMemoryPlan};
use crate::policy::{
    compute_auto_vram_cap_bytes, ExpertResidencyConfig, ExpertResidencyTracker,
    DEFAULT_VRAM_HEADROOM_BYTES,
};
use crate::telemetry::step_metrics::{EngineStepTracker, PrecomputedStepBytes};
use crate::EngineError;

const NO_WAIT: &[&Event] = &[];

type StateArenaOut = (DeviceArena, [Vec<DevSlice>; 3], Vec<Vec<DevSlice>>);

fn alloc_state_arena(
    ctx: &L0Context,
    cfg: &ModelConfig,
    max_batch: usize,
    num_gdn: usize,
    gdn_b: (usize, usize),
    max_blk: usize,
    ple_mode: bool,
) -> Result<StateArenaOut, EngineError> {
    let mut a = DeviceArena::for_device(ctx);
    let (nl, h) = (cfg.num_hidden_layers as usize, cfg.hidden_size as usize);
    let kidx_b = max_blk * (cfg.qsa_indexer_head_dim as usize) * 4;
    let mut raw = Vec::with_capacity(max_batch);
    for _ in 0..max_batch {
        let gc = reserve_if(&mut a, num_gdn > 0, num_gdn * gdn_b.0)?;
        let gr = reserve_if(&mut a, num_gdn > 0, num_gdn * gdn_b.1)?;
        let kidx = (0..nl)
            .filter(|&l| !cfg.is_gdn_layer(l as u32))
            .map(|_| reserve_if(&mut a, cfg.qsa_indexer_heads > 0, kidx_b))
            .collect::<Result<Vec<_>, _>>()?;
        raw.push((gc, gr, kidx, reserve_if(&mut a, ple_mode, 10 * 4 * h * 4)?));
    }
    a.materialize(ctx)?;
    let (mut gcs, mut grs, mut phs, mut kidx) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (gc, gr, ki, ph) in raw {
        gcs.push(opt_slice(&a, gc)?);
        grs.push(opt_slice(&a, gr)?);
        phs.push(opt_slice(&a, ph)?);
        kidx.push(
            ki.into_iter()
                .map(|h| opt_slice(&a, h))
                .collect::<Result<Vec<_>, _>>()?,
        );
    }
    Ok((a, [gcs, grs, phs], kidx))
}

fn normalize_native_manifest(
    manifest: &mut HfDirManifest,
    loader: &SafetensorsLoader,
    cfg: &ModelConfig,
    opts: &FlashNextLoadOptions,
    (fallback, head): (TensorDType, TensorDType),
) -> Result<(), EngineError> {
    if opts.weight_precision != WeightPrecision::Native {
        return Ok(());
    }
    let (nl, num_e) = (cfg.num_hidden_layers as usize, cfg.num_experts as usize);
    require_packed_experts(loader, &manifest.layer_prefix, nl, num_e)?;
    if manifest.lm_head_dtype == TensorDType::Q8_0 {
        manifest.lm_head_dtype = head;
    }
    for m in manifest
        .layer_dhc
        .iter_mut()
        .chain(&mut manifest.layer_mlp_dhc)
        .flatten()
        .chain(&mut manifest.final_dhc)
        .filter(|m| m.dtype == TensorDType::Q8_0)
    {
        (m.dtype, m.up_k_pad) = (TensorDType::F16, m.lowrank);
    }
    if let Some(ple) = manifest.ple_meta.as_mut() {
        ple.proj_dtype =
            resolve_native_ple_proj_dtype(loader, &manifest.layer_prefix, cfg.ple_layer, fallback);
    }
    Ok(())
}

struct ResidencyLoadPlan {
    vram_cap_bytes: u64,
    num_gdn: usize,
    num_qsa: usize,
    hot_cap: usize,
    layer_hot_caps: Vec<u32>,
    residency: ExpertResidencyTracker,
    hot_order_path: Option<PathBuf>,
    persisted_hot_order: Option<PersistedHotOrder>,
    dhc_lr: usize,
    dhc_upk: usize,
    ple_mode: bool,
}

fn plan_residency_and_budget(
    cfg: &ModelConfig,
    manifest: &HfDirManifest,
    ctx: &L0Context,
    opts: &FlashNextLoadOptions,
    (max_ctx, max_batch_size): (usize, usize),
    (fallback, lm_q): (TensorDType, WeightQuant),
) -> Result<ResidencyLoadPlan, EngineError> {
    let (nl, num_e) = (cfg.num_hidden_layers as usize, cfg.num_experts as usize);
    let dhc_summary = summarize_manifest_dhc(manifest)?;
    let (dhc_lr, dhc_upk) = (dhc_summary.max_lowrank, dhc_summary.max_up_k_pad);
    let (ple_mode, ple_q) = match manifest.ple_meta.as_ref() {
        Some(pm) => (true, WeightQuant::from_tensor_dtype(pm.proj_dtype)?),
        None => (false, WeightQuant::W4A16G128),
    };
    let to_usize = |b| usize::try_from(b).unwrap_or(usize::MAX);
    let tot_vram = to_usize(ctx.device_info().total_vram_bytes);
    let vram_cap_bytes = compute_auto_vram_cap_bytes(
        tot_vram,
        tot_vram,
        DEFAULT_VRAM_HEADROOM_BYTES,
        opts.vram_cap_bytes.map_or(0, to_usize),
        to_usize(opts.vram_extra_reserve_bytes),
    ) as u64;
    let num_gdn = (0..nl).filter(|&l| cfg.is_gdn_layer(l as u32)).count();
    let num_qsa = nl.saturating_sub(num_gdn);
    let hot_cap = if let Some(c) = opts.hot_experts_per_layer {
        c.min(num_e)
    } else {
        let bp = VramBudgetParams {
            max_ctx,
            lm_head_quant: lm_q,
            gu_dtype: manifest.gu_dtype,
            dn_dtype: manifest.dn_dtype,
            has_dynamic_hc: dhc_summary.has_dynamic_hc,
            dhc_quant: dhc_summary.representative_quant,
            dhc_lowrank: dhc_lr,
            dhc_up_k_pad: dhc_upk,
            ple_mode,
            ple_proj_quant: ple_q,
            host_sparse_kv: max_ctx > host_sparse_kv_vram_cap_for_layers(num_qsa),
            effective_vram_cap_bytes: vram_cap_bytes as usize,
            dhc_weights_bytes_override: Some(dhc_summary.total_weight_bytes),
        };
        estimate_vram_budget_slots(
            cfg,
            &bp,
            max_batch_size,
            WeightQuant::from_tensor_dtype(fallback)?,
        )?
        .recommended_hot_cap
    };
    let (hot_order_path, persisted_hot_order) =
        opts.kv_cache_dir.as_deref().map_or((None, None), |d| {
            let fp = &manifest.fingerprint[..manifest.fingerprint.len().min(32)];
            let p = d.join(format!("hot_order_{fp}.bin"));
            let parsed = try_load_persisted_hot_order(&p, nl, num_e);
            (Some(p), parsed)
        });
    let persisted_counts = persisted_hot_order
        .as_ref()
        .and_then(|p| p.counts_by_eid.as_deref());
    let layer_hot_caps =
        plan_nonuniform_hot_caps(cfg, hot_cap, opts.nonuniform_slots, persisted_counts)?;
    let mut residency = ExpertResidencyTracker::new(ExpertResidencyConfig {
        num_layers: nl as u32,
        num_experts: cfg.num_experts,
        hot_capacity: hot_cap as u32,
        per_layer_hot_capacity: layer_hot_caps.clone(),
        halve_interval: 384,
        rebalance_interval: 6,
        cooldown_steps: 16,
        max_swaps_per_rebalance: 2,
        hysteresis_ratio: 1.5,
        min_freq_margin: 5,
    })?;
    if let Some(counts) = persisted_counts {
        residency.seed_lifetime_counts(counts, 10_000_000);
    }
    Ok(ResidencyLoadPlan {
        vram_cap_bytes,
        num_gdn,
        num_qsa,
        hot_cap,
        layer_hot_caps,
        residency,
        hot_order_path,
        persisted_hot_order,
        dhc_lr,
        dhc_upk,
        ple_mode,
    })
}

fn plan_host_memory_and_log(
    manifest: &HfDirManifest,
    opts: &FlashNextLoadOptions,
    (nl, num_e, exp_b): (usize, usize, usize),
) -> (HostMemoryPlan, PathBuf) {
    let tot_cold = (nl as u64)
        .saturating_mul(num_e as u64)
        .saturating_mul(exp_b as u64);
    let spill_dir = opts
        .cold_expert_spill_dir
        .clone()
        .unwrap_or_else(std::env::temp_dir);
    let (avail_ram, avail_disk) = (host_mem_available_bytes(), fs_available_bytes(&spill_dir));
    let (ple_b, ple_dim, ple_rows) = manifest.ple_meta.as_ref().map_or((0, 0, 0), |pm| {
        (
            pm.shards.iter().map(|s| s.byte_len).sum(),
            pm.ple_dim,
            pm.shards.iter().map(|s| s.row_count).sum(),
        )
    });
    let host_plan = HostMemoryPlan::plan(&HostMemoryInput {
        total_cold_bytes: tot_cold,
        ple_quant: opts.ple_quant,
        ple_bytes: ple_b,
        ple_dim,
        ple_total_rows: ple_rows,
        avail_ram_bytes: avail_ram,
        avail_disk_bytes: avail_disk,
        cold_backing_override: opts.cold_expert_backing,
    });
    let gib = |b: u64| b as f64 / 1_073_741_824.0;
    if matches!(
        host_plan.cold_backing_reason,
        "insufficient_disk_fallback" | "env_override_insufficient_disk"
    ) {
        tracing::warn!(
            backing = host_plan.cold_backing.as_str(),
            reason = host_plan.cold_backing_reason,
            cold_gib = format_args!("{:.2}", gib(tot_cold)),
            disk_gib = format_args!("{:.2}", gib(avail_disk.unwrap_or(0))),
            spill_dir = %spill_dir.display(),
            "FlashNextMoe cold-expert spill skipped due to low disk headroom; falling back to heap"
        );
    } else {
        tracing::info!(
            backing = host_plan.cold_backing.as_str(),
            reason = host_plan.cold_backing_reason,
            ple = ?host_plan.ple_strategy,
            sets = host_plan.ple_cache_sets,
            cold_gib = format_args!("{:.2}", gib(tot_cold)),
            ram_gib = format_args!("{:.2}", gib(avail_ram.unwrap_or(0))),
            "FlashNextMoe host memory plan selected"
        );
    }
    (host_plan, spill_dir)
}

fn alloc_runtime_staging(
    ctx: &L0Context,
    list: &mut ImmediateList,
    state_arena: &mut DeviceArena,
    cfg: &ModelConfig,
    h_slot_table: &[i16],
    (prefill_chunk_m, pcie_miss_cap, exp_b, cpu_threads): (usize, usize, usize, usize),
) -> Result<(CpuMoeEngine, DeviceBuffer, RuntimeStaging), EngineError> {
    let (nl, h, num_e) = (
        cfg.num_hidden_layers as usize,
        cfg.hidden_size as usize,
        cfg.num_experts as usize,
    );
    let mut d_slot_table = DeviceBuffer::alloc_aligned(ctx, (nl * num_e * 2).max(64))?;
    let st_b: &[u8] = bytemuck::cast_slice(h_slot_table);
    let mut st_stage = PinnedHostBuffer::alloc_aligned(ctx, st_b.len().max(64))?;
    st_stage.write_bytes(st_b)?;
    list.copy_h2d(&mut d_slot_table, &st_stage, st_b.len(), None, NO_WAIT)?;
    state_arena.for_each_slab_mut(|slab| list.fill_zero_at(slab, 0, slab.len(), None, NO_WAIT))?;
    list.synchronize()?;

    let cpu_engine = std::thread::spawn(move || CpuMoeEngine::new(cpu_threads))
        .join()
        .map_err(|_| EngineError::Runtime("cpu moe engine init panicked".into()))?;
    let pool = EventPool::new(ctx, 12)?;
    let ev = || pool.create_event();
    let pin = |n| PinnedHostBuffer::alloc_aligned(ctx, n);
    let (msz, psz) = (SIZEOF_PREFILL_MOE_META, SIZEOF_PREFILL_ROUTED_PACK);
    Ok((
        cpu_engine,
        d_slot_table,
        RuntimeStaging {
            d_prefill_routed_pack: DeviceBuffer::alloc_aligned(ctx, psz)?,
            d_prefill_moe_meta: DeviceBuffer::alloc_aligned(ctx, msz)?,
            ev_route: ev()?,
            ev_hot_moe: ev()?,
            ev_qsa_sync: ev()?,
            ev_promo: ev()?,
            ev_dma: [ev()?, ev()?],
            ev_wave_compute: [ev()?, ev()?],
            ev_wave_meta: [ev()?, ev()?],
            h_embed_stage: pin(prefill_chunk_m * 4 * h * 2)?,
            h_x_norm: pin(prefill_chunk_m * h * 2)?,
            h_y_cpu: pin(prefill_chunk_m * h * 2)?,
            h_ple_emb: pin(prefill_chunk_m * h * 2)?,
            h_routed_pack: pin(std::mem::size_of::<RoutedPack>())?,
            h_prefill_routed_pack: pin(psz)?,
            h_prefill_moe_meta: pin(msz)?,
            h_out_tok: pin(4)?,
            h_logits: pin((cfg.active_lm_head_vocab as usize) * 4)?,
            h_promo_stage: pin((2 * (exp_b + 12)).max(msz))?,
            h_pcie_stage: pin((pcie_miss_cap * (exp_b + 12)).max(64))?,
            h_wave_meta: [pin(msz)?, pin(msz)?],
        },
    ))
}

fn load_flash_next_catalog(
    ctx: &L0Context,
    kernels_dir: &Path,
) -> Result<KernelCatalog, EngineError> {
    const UNITS: [KernelUnit; 10] = [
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
    ];
    Ok(KernelCatalog::load_units_from_dir(
        ctx,
        kernels_dir,
        &UNITS,
    )?)
}

fn open_manifest_and_config(
    hf_dir: &Path,
    opts: &FlashNextLoadOptions,
) -> Result<(HfDirManifest, CheckpointSource, ModelConfig, TensorDType), EngineError> {
    let mut manifest = inspect_model_path(hf_dir)?;
    let source = CheckpointSource::open(hf_dir)?;
    let loader = source.as_safetensors().ok_or_else(|| {
        EngineError::Runtime(
            "FlashNextRunner GGUF loading is deferred to Milestone 2 (Safetensors directory required)"
                .into(),
        )
    })?;
    if manifest.family != xedeek_core::ModelFamily::FlashNextMoe {
        return Err(EngineError::InvalidInput(format!(
            "FlashNext loader cannot load {}",
            manifest.family.as_str()
        )));
    }
    validate_precision(manifest.family, opts.weight_precision)?;
    let (fallback, head) = dense_targets(opts.weight_precision);
    let mut cfg = manifest.config;
    cfg.validate()?;
    cfg.normalize_active_vocab();
    normalize_native_manifest(&mut manifest, loader, &cfg, opts, (fallback, head))?;
    Ok((manifest, source, cfg, fallback))
}

type UploadedBackbone = (
    DeviceArena,
    DevSlice,
    crate::flash_next::model_types::LinearWeight,
    DevSlice,
    DynamicHcDeviceWeights,
    layers::UploadedLayers,
    Vec<u8>,
    Option<Box<PleTableState>>,
    Option<DenseNvfp4SeqBuf>,
    bool,
);

fn upload_backbone_and_layers(
    ctx: &L0Context,
    list: &mut ImmediateList,
    catalog: &KernelCatalog,
    source: &CheckpointSource,
    u_ctx: &LayerUploadCtx<'_>,
    (lm_q, opts, host_plan): (WeightQuant, &FlashNextLoadOptions, HostMemoryPlan),
    residency: &mut ExpertResidencyTracker,
) -> Result<UploadedBackbone, EngineError> {
    let manifest = u_ctx.manifest;
    let cfg = &manifest.config;
    let h = cfg.hidden_size as usize;
    let loader = source
        .as_safetensors()
        .ok_or_else(|| EngineError::Runtime("safetensors loader required".into()))?;
    let root = manifest
        .layer_prefix
        .strip_suffix("layers.")
        .unwrap_or("model.");
    let final_norm_key = if manifest.final_dhc.is_some() {
        format!("{root}hyper_connection_mixer.hc_norm.weight")
    } else {
        format!("{root}norm.weight")
    };
    let lm_prefix = if ["lm_head.weight", "lm_head.qweight", "lm_head.weight_packed"]
        .into_iter()
        .any(|k| loader.has(k))
    {
        "lm_head".to_owned()
    } else {
        format!("{root}embed_tokens")
    };
    let tp = run_two_pass(
        ctx,
        list,
        DeviceArena::for_device(ctx),
        Some(source),
        manifest.fp8_block_size,
        |p| {
            let fn_s = p.norm(
                &final_norm_key,
                true,
                if manifest.final_dhc.is_some() {
                    4 * h
                } else {
                    h
                },
            )?;
            let mh_s = p.slice(&[0.25f32; 4])?;
            let lm_w = p.linear_fixed(
                &lm_prefix,
                lm_q,
                manifest.lm_head_dtype,
                cfg.active_lm_head_vocab as usize,
                h,
            )?;
            let fdhc = match manifest.final_dhc {
                Some(dm) => {
                    load_dhc_pass(p, &format!("{root}hyper_connection_mixer"), dm, fn_s, h)?
                }
                None => DynamicHcDeviceWeights::default(),
            };
            let ple_st = match manifest.ple_meta.as_ref() {
                Some(hf_ple) => load_ple_table_pass(
                    p,
                    cfg,
                    &manifest.layer_prefix,
                    hf_ple,
                    (
                        opts.ple_quant,
                        host_plan.ple_strategy,
                        host_plan.ple_cache_sets,
                    ),
                )?,
                None => None,
            };
            let up_l = load_all_layers_pass(p, u_ctx, residency)?;
            Ok((fn_s, lm_w, mh_s, fdhc, up_l, ple_st))
        },
    )?;
    if tp.need_f16_dense || lm_q == WeightQuant::F16 {
        catalog.hot_kernel(xedeek_l0::HotKernel::DenseF16)?;
    }
    let (final_norm, lm_head, mean_hc_weights, final_dhc, uploaded, ple_st) = tp.value;
    let embed_tokens_f16 = load_tensor_f16_bytes(loader, &format!("{root}embed_tokens.weight"))?.1;
    let nvfp4_seq = tp
        .need_nvfp4_seq
        .then(|| DenseNvfp4SeqBuf::allocate(ctx, list, PREFILL_CHUNK_M.max(MAX_VERIFY_M)))
        .transpose()?;
    Ok((
        tp.arena,
        final_norm,
        lm_head,
        mean_hc_weights,
        final_dhc,
        uploaded,
        embed_tokens_f16,
        ple_st.map(Box::new),
        nvfp4_seq,
        tp.need_qkv_planar,
    ))
}

fn compute_step_and_vram_metrics(
    cfg: &ModelConfig,
    manifest: &HfDirManifest,
    plan: &ResidencyLoadPlan,
    weight_vram_bytes: u64,
    (state_arena, workspace_arena): (&DeviceArena, &DeviceArena),
    (kv_layers, slots, batch_scratch): (
        &[crate::kv::paged::QsaLayerKvBuffers],
        &[crate::flash_next::model_types::SlotState],
        Option<&BatchDecodeScratch>,
    ),
    (qsa_vram_cap_tokens, exp_bytes): (usize, u64),
) -> (u64, u64, PrecomputedStepBytes) {
    let kv_b: usize = kv_layers
        .iter()
        .map(|l| l.k_pages.len() + l.v_pages.len() + l.k_scales.len() + l.v_scales.len())
        .sum();
    let pt_b: usize = slots.iter().map(|s| s.d_kv_page_table.len()).sum();
    let bs_b = batch_scratch.map_or(0, |b| {
        b.d_batch_routed_pack.len() + b.d_dev_hot_batch_meta.len()
    });
    let state_kv_vram_bytes = (state_arena.total_allocated_bytes() + kv_b + pt_b + bs_b) as u64;
    let workspace_vram_bytes = workspace_arena.total_allocated_bytes() as u64;
    let ple_row_b = manifest
        .ple_meta
        .as_ref()
        .and_then(|pm| {
            pm.shards
                .first()
                .map(|s| s.dtype.row_bytes(pm.ple_dim) as u64)
        })
        .unwrap_or(0);
    let step_bytes = PrecomputedStepBytes::compute(
        cfg,
        KvQuantMode::Q8_0,
        weight_vram_bytes,
        (slots[0].gdn_conv_all.alloc_bytes() + slots[0].gdn_rec_all.alloc_bytes()) as u64,
        qsa_vram_cap_tokens,
        &plan.layer_hot_caps,
        exp_bytes,
        ple_row_b,
    );
    (state_kv_vram_bytes, workspace_vram_bytes, step_bytes)
}

fn resolve_prefill_plan(
    mode: PrefillParityMode,
    indirect: bool,
    max_batch_size: usize,
    prefill_chunk_m: usize,
) -> Result<PrefillPlan, EngineError> {
    match mode {
        PrefillParityMode::Fast => Ok(PrefillPlan::Chunked(prefill_chunk_m)),
        PrefillParityMode::StrictBitwise => {
            if indirect && max_batch_size == 1 && prefill_chunk_m == PREFILL_CHUNK_M {
                Ok(PrefillPlan::PageTail)
            } else {
                Err(EngineError::InvalidInput(format!(
                    "PrefillParityMode::StrictBitwise requires indirect mixed Qwen4 experts, \
                     max_batch_size == 1, and prefill_chunk_m == {PREFILL_CHUNK_M} \
                     (got indirect={indirect}, max_batch_size={max_batch_size}, prefill_chunk_m={prefill_chunk_m})"
                )))
            }
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "single linear model-load entry point constructing LoadedModel without shuttle mirror structs"
)]
/// Loads a `Qwen3.8-Flash-Next` / `Qwen4-35B-A3B` HuggingFace Safetensors directory onto GPU + CPU.
pub fn load_flash_next_model(
    hf_dir: impl AsRef<Path>,
    opts: &FlashNextLoadOptions,
) -> Result<LoadedModel, EngineError> {
    let (t0, hf_dir) = (Instant::now(), hf_dir.as_ref());
    let (manifest, source, cfg, fallback) = open_manifest_and_config(hf_dir, opts)?;
    let (nl, h, inter, num_e) = (
        cfg.num_hidden_layers as usize,
        cfg.hidden_size as usize,
        cfg.moe_intermediate_size as usize,
        cfg.num_experts as usize,
    );
    let lm_q = WeightQuant::from_tensor_dtype(manifest.lm_head_dtype)?;
    let (gu_q, dn_q) = (
        ExpertQuant::from_tensor_dtype(manifest.gu_dtype)?,
        ExpertQuant::from_tensor_dtype(manifest.dn_dtype)?,
    );
    let lens = ExpertByteLens::compute(gu_q, dn_q, h, inter);
    let max_ctx = opts
        .max_ctx
        .min(cfg.max_position_embeddings as usize)
        .max(1);
    let prefill_chunk_m = opts.prefill_chunk_m.clamp(1, PREFILL_CHUNK_M);
    let max_batch_size = opts.max_batch_size.clamp(1, MAX_FLASH_NEXT_BATCH_SIZE);
    let nvfp4 = (gu_q == ExpertQuant::Nvfp4G16, dn_q == ExpertQuant::Nvfp4G16);

    let ctx = L0Context::new()?;
    let mut plan = plan_residency_and_budget(
        &cfg,
        &manifest,
        &ctx,
        opts,
        (max_ctx, max_batch_size),
        (fallback, lm_q),
    )?;
    let mut runtime = L0Runtime::new(ctx.clone());
    let catalog = load_flash_next_catalog(&ctx, &opts.kernels_dir)?;
    let (gdn_conv_b, gdn_rec_b) = crate::gdn::gdn_layer_state_bytes(&cfg);
    let max_blk = if cfg.qsa_compress > 0 {
        max_ctx.div_ceil(cfg.qsa_compress as usize).max(1)
    } else {
        1
    };
    let (mut state_arena, state_3, qsa_k_idx) = alloc_state_arena(
        &ctx,
        &cfg,
        max_batch_size,
        plan.num_gdn,
        (gdn_conv_b, gdn_rec_b),
        max_blk,
        plan.ple_mode,
    )?;
    let (host_plan, spill_dir) =
        plan_host_memory_and_log(&manifest, opts, (nl, num_e, lens.total_bytes()));
    let cold_spill =
        (host_plan.cold_backing == ColdExpertBacking::TmpFileMmap).then_some(spill_dir.as_path());
    let indirect = manifest.has_embedded_mtp
        && gu_q == ExpertQuant::W3A16G64
        && dn_q == ExpertQuant::W4A16G128
        && cold_spill.is_none()
        && !plan.layer_hot_caps.contains(&0)
        && plan.layer_hot_caps.iter().any(|&c| c < cfg.num_experts);
    let prefill_plan = resolve_prefill_plan(
        opts.prefill_parity,
        indirect,
        max_batch_size,
        prefill_chunk_m,
    )?;
    if indirect {
        catalog.require_indirect_moe()?;
    }

    let list = runtime.compute()?;
    let u_ctx = LayerUploadCtx {
        fallback,
        manifest: &manifest,
        ctx: &ctx,
        caps: &plan.layer_hot_caps,
        lens,
        nvfp4,
        persisted_hot_order: plan.persisted_hot_order.as_ref(),
        cold_spill,
        indirect,
    };
    let (
        weight_arena,
        final_norm,
        lm_head,
        mean_hc_weights,
        final_dhc,
        uploaded,
        embed_tokens_f16,
        ple,
        nvfp4_seq,
        need_qkv_planar,
    ) = upload_backbone_and_layers(
        &ctx,
        list,
        &catalog,
        &source,
        &u_ctx,
        (lm_q, opts, host_plan),
        &mut plan.residency,
    )?;

    let (kv_layers, qsa_vram_cap_tokens, kv_alloc, kv_pool, mut batch_scratch, slots) =
        alloc_kv_and_slots(
            &cfg,
            plan.num_qsa,
            &ctx,
            list,
            max_ctx,
            &spill_dir,
            opts,
            (state_3, qsa_k_idx),
        )?;
    if prefill_plan == PrefillPlan::PageTail {
        batch_scratch = Some(BatchDecodeScratch::alloc(&ctx, GPU_VERIFY_TOPK * 4)?);
    }
    let pcie_miss_cap = if indirect || plan.layer_hot_caps.iter().all(|&c| (c as usize) >= num_e) {
        0
    } else {
        opts.pcie_miss_cap
    };
    let (workspace_arena, ws) = alloc_workspace(
        &cfg,
        &ctx,
        list,
        WorkspaceAllocConfig {
            max_ctx,
            dhc_lowrank: plan.dhc_lr,
            dhc_up_k: plan.dhc_upk,
            pcie_miss_cap,
            expert_bytes: lens.as_bytes_array(),
            need_qkv_planar,
            nvfp4_gu: nvfp4.0,
            nvfp4_dn: nvfp4.1,
        },
    )?;
    let (cpu_engine, d_slot_table, staging) = alloc_runtime_staging(
        &ctx,
        list,
        &mut state_arena,
        &cfg,
        &uploaded.slots,
        (
            prefill_chunk_m,
            pcie_miss_cap,
            lens.total_bytes(),
            opts.cpu_threads,
        ),
    )?;
    let weight_vram_bytes = weight_arena.total_allocated_bytes() as u64;
    let (state_kv_vram_bytes, workspace_vram_bytes, step_bytes) = compute_step_and_vram_metrics(
        &cfg,
        &manifest,
        &plan,
        weight_vram_bytes,
        (&state_arena, &workspace_arena),
        (&kv_layers, &slots, batch_scratch.as_ref()),
        (qsa_vram_cap_tokens, lens.total_bytes() as u64),
    );
    let last_hot_order_save_routed = plan.residency.lifetime_total_routed();
    let mut model = LoadedModel {
        model_name: hf_dir
            .file_name()
            .map_or_else(|| "xedeek".into(), |s| s.to_string_lossy().into_owned()),
        config: cfg,
        runtime,
        catalog,
        cpu_engine,
        embed_tokens_f16,
        model_dir: hf_dir.to_path_buf(),
        hf_fingerprint: format!("{}|weights={}", manifest.fingerprint, opts.weight_precision),
        weight_precision: opts.weight_precision,
        gu_quant: gu_q,
        dn_quant: dn_q,
        expert_lens: lens,
        layer_experts_gu_gs: uploaded.gu_gs,
        layer_experts_dn_gs: uploaded.dn_gs,
        nvfp4_seq,
        max_ctx,
        qsa_vram_cap_tokens,
        hot_cap: plan.hot_cap,
        layer_hot_caps: plan.layer_hot_caps,
        weight_arena,
        state_arena,
        workspace_arena,
        weight_vram_bytes,
        state_kv_vram_bytes,
        workspace_vram_bytes,
        vram_cap_bytes: plan.vram_cap_bytes,
        final_norm,
        lm_head,
        mean_hc_weights,
        final_dhc,
        layers: uploaded.layers.into(),
        expert_banks: uploaded.expert_banks,
        residency: plan.residency,
        d_slot_table,
        h_slot_table: uploaded.slots,
        kv_layers,
        kv_quant: KvQuantMode::Q8_0,
        kv_alloc,
        kv_pool,
        slots,
        gdn_rec_alt: None,
        gdn_rec_swapped: false,
        num_gdn_layers: plan.num_gdn,
        gdn_conv_layer_bytes: gdn_conv_b,
        gdn_rec_layer_bytes: gdn_rec_b,
        ple,
        ws,
        staging,
        prefill_plan,
        pcie_miss_cap,
        enable_eplb: opts.enable_eplb,
        moe_top_p: 1.0,
        moe_min_k: 1,
        moe_scratch: PrefillMoeScratch::new(num_e),
        lbl_ws: None,
        step_bytes,
        step_tracker: EngineStepTracker::default(),
        hot_order_path: plan.hot_order_path,
        last_hot_order_save_routed,
        max_batch_size,
        batch_scratch,
        active_multimodal: None,
        load_ms: t0.elapsed().as_secs_f64() * 1000.0,
    };
    model.set_moe_top_p(opts.moe_top_p, opts.moe_min_k);
    Ok(model)
}

fn resolve_native_ple_proj_dtype(
    loader: &SafetensorsLoader,
    layer_prefix: &str,
    ple_layer: u32,
    fallback: TensorDType,
) -> TensorDType {
    let base = format!("{layer_prefix}{ple_layer}.ple");
    let k_dt = xedeek_hf::probe_linear_dtype(loader, &format!("{base}.key_proj"), fallback);
    let v_dt = xedeek_hf::probe_linear_dtype(loader, &format!("{base}.value_proj"), fallback);
    if k_dt == fallback || v_dt == fallback {
        fallback
    } else {
        k_dt
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_st(path: &Path, header: &serde_json::Value, data_len: usize) {
        let hdr = serde_json::to_vec(header).unwrap();
        let mut out = vec![0u8; 8 + hdr.len() + data_len];
        out[..8].copy_from_slice(&(hdr.len() as u64).to_le_bytes());
        out[8..8 + hdr.len()].copy_from_slice(&hdr);
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn native_ple_dtype_preserves_packed_and_uses_f16_for_floating_autoround() {
        let dir = tempfile::tempdir().unwrap();
        let st = dir.path().join("model.safetensors");
        write_st(
            &st,
            &serde_json::json!({
                "model.layers.1.ple.key_proj.weight": {"dtype": "BF16", "shape": [16, 128], "data_offsets": [0, 4096]},
                "model.layers.1.ple.value_proj.weight": {"dtype": "BF16", "shape": [16, 128], "data_offsets": [4096, 8192]},
            }),
            8192,
        );
        let ld = SafetensorsLoader::open(dir.path()).unwrap();
        assert_eq!(
            resolve_native_ple_proj_dtype(&ld, "model.layers.", 1, TensorDType::F16),
            TensorDType::F16
        );

        write_st(
            &st,
            &serde_json::json!({
                "model.layers.1.ple.key_proj.qweight": {"dtype": "I32", "shape": [16, 16], "data_offsets": [0, 1024]},
                "model.layers.1.ple.key_proj.scales": {"dtype": "F16", "shape": [1, 16], "data_offsets": [1024, 1056]},
                "model.layers.1.ple.value_proj.weight": {"dtype": "BF16", "shape": [16, 128], "data_offsets": [1056, 5152]},
            }),
            5152,
        );
        let ld = SafetensorsLoader::open(dir.path()).unwrap();
        assert_eq!(
            resolve_native_ple_proj_dtype(&ld, "model.layers.", 1, TensorDType::F16),
            TensorDType::F16
        );

        write_st(
            &st,
            &serde_json::json!({
                "model.layers.1.ple.key_proj.qweight": {"dtype": "I32", "shape": [16, 16], "data_offsets": [0, 1024]},
                "model.layers.1.ple.key_proj.scales": {"dtype": "F16", "shape": [1, 16], "data_offsets": [1024, 1056]},
                "model.layers.1.ple.value_proj.qweight": {"dtype": "I32", "shape": [16, 16], "data_offsets": [1056, 2080]},
                "model.layers.1.ple.value_proj.scales": {"dtype": "F16", "shape": [1, 16], "data_offsets": [2080, 2112]},
            }),
            2112,
        );
        let ld = SafetensorsLoader::open(dir.path()).unwrap();
        assert_eq!(
            resolve_native_ple_proj_dtype(&ld, "model.layers.", 1, TensorDType::F16),
            TensorDType::W4A16G128
        );
    }

    #[test]
    fn resolve_prefill_plan_selects_chunked_for_fast_and_validates_strict_bitwise() {
        assert!(matches!(
            resolve_prefill_plan(PrefillParityMode::Fast, true, 1, PREFILL_CHUNK_M),
            Ok(PrefillPlan::Chunked(PREFILL_CHUNK_M))
        ));
        assert!(matches!(
            resolve_prefill_plan(PrefillParityMode::Fast, false, 4, 256),
            Ok(PrefillPlan::Chunked(256))
        ));
        assert!(matches!(
            resolve_prefill_plan(PrefillParityMode::StrictBitwise, true, 1, PREFILL_CHUNK_M),
            Ok(PrefillPlan::PageTail)
        ));

        let err_non_indirect =
            resolve_prefill_plan(PrefillParityMode::StrictBitwise, false, 1, PREFILL_CHUNK_M)
                .err()
                .expect("StrictBitwise must reject non-indirect configs");
        assert!(matches!(err_non_indirect, EngineError::InvalidInput(_)));
        assert!(err_non_indirect.to_string().contains("indirect=false"));

        let err_batch =
            resolve_prefill_plan(PrefillParityMode::StrictBitwise, true, 2, PREFILL_CHUNK_M)
                .err()
                .expect("StrictBitwise must reject max_batch_size > 1");
        assert!(matches!(err_batch, EngineError::InvalidInput(_)));
        assert!(err_batch.to_string().contains("max_batch_size=2"));

        let err_chunk = resolve_prefill_plan(PrefillParityMode::StrictBitwise, true, 1, 256)
            .err()
            .expect("StrictBitwise must reject non-512 prefill_chunk_m");
        assert!(matches!(err_chunk, EngineError::InvalidInput(_)));
        assert!(err_chunk.to_string().contains("prefill_chunk_m=256"));
    }
}

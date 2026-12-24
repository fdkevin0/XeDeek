//! Two-pass direct HuggingFace Safetensors loader with `DeviceArena` reservation,
//! double-buffered pinned H2D hot expert upload, owned host cold expert banks, and
//! zero-copy HF PLE shard mmap.

mod alloc;
pub(crate) mod experts;
mod layers;
pub(crate) mod ple;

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
use crate::causal_target::{DenseNvfp4SeqBuf, ExpertByteLens, ExpertQuant};
use crate::flash_next::loader::alloc::{alloc_kv_buffers, alloc_workspace, AllocatedKvBuffers};
use crate::flash_next::loader::experts::{try_load_persisted_hot_order, PersistedHotOrder};
use crate::flash_next::loader::layers::{load_all_layers_pass, LayerUploadCtx, UploadedLayers};
use crate::flash_next::loader::ple::{load_dhc_pass, load_ple_table_pass};
use crate::flash_next::model_types::{
    BatchDecodeScratch, DevSlice, DynamicHcDeviceWeights, FlashNextLoadOptions, LinearWeight,
    LoadedModel, PleBackend, WeightQuant, WorkspaceSlices, MAX_FLASH_NEXT_BATCH_SIZE,
};
use crate::flash_next::moe_packs::{
    PrefillMoeScratch, RoutedPack, GPU_VERIFY_TOPK, SIZEOF_PREFILL_MOE_META,
    SIZEOF_PREFILL_ROUTED_PACK,
};
use crate::flash_next::prep::budget::{
    compute_auto_vram_cap_bytes, estimate_vram_budget_slots, host_sparse_kv_vram_cap_for_layers,
    plan_nonuniform_hot_caps, summarize_manifest_dhc, ColdExpertBacking, HostMemoryInput,
    HostMemoryPlan, PrefillPlan, VramBudgetParams, DEFAULT_VRAM_HEADROOM_BYTES, MAX_VERIFY_M,
    PREFILL_CHUNK_M,
};
use crate::flash_next::step_metrics::{EngineStepTracker, PrecomputedStepBytes};
use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker};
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
            .map(|l| {
                reserve_if(
                    &mut a,
                    !cfg.is_gdn_layer(l as u32) && cfg.qsa_indexer_heads > 0,
                    kidx_b,
                )
            })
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
    // Replace legacy Q8 manifest fallbacks with native FP16 while preserving packed dtypes.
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
    let (exp_cap, extra_res) = (
        opts.vram_cap_bytes.map_or(0, to_usize),
        to_usize(opts.vram_extra_reserve_bytes),
    );
    let hr = DEFAULT_VRAM_HEADROOM_BYTES;
    let vram_cap_bytes =
        compute_auto_vram_cap_bytes(tot_vram, tot_vram, hr, exp_cap, extra_res) as u64;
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
        let proj_q = WeightQuant::from_tensor_dtype(fallback)?;
        estimate_vram_budget_slots(cfg, &bp, max_batch_size, proj_q)?.recommended_hot_cap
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
    let (tc_g, ram_g, disk_g) = (
        gib(tot_cold),
        gib(avail_ram.unwrap_or(0)),
        gib(avail_disk.unwrap_or(0)),
    );
    let low_disk = matches!(
        host_plan.cold_backing_reason,
        "insufficient_disk_fallback" | "env_override_insufficient_disk"
    );
    if low_disk {
        tracing::warn!(
            backing = host_plan.cold_backing.as_str(),
            reason = host_plan.cold_backing_reason,
            cold_gib = format_args!("{tc_g:.2}"),
            disk_gib = format_args!("{disk_g:.2}"),
            spill_dir = %spill_dir.display(),
            "FlashNextMoe cold-expert spill skipped due to low disk headroom; falling back to heap"
        );
    } else {
        tracing::info!(
            backing = host_plan.cold_backing.as_str(),
            reason = host_plan.cold_backing_reason,
            ple = ?host_plan.ple_strategy,
            sets = host_plan.ple_cache_sets,
            cold_gib = format_args!("{tc_g:.2}"),
            ram_gib = format_args!("{ram_g:.2}"),
            "FlashNextMoe host memory plan selected"
        );
    }
    (host_plan, spill_dir)
}

struct UploadedWeights {
    weight_arena: DeviceArena,
    weight_vram_bytes: u64,
    final_norm: DevSlice,
    lm_head: LinearWeight,
    mean_hc_weights: DevSlice,
    final_dhc: DynamicHcDeviceWeights,
    uploaded: UploadedLayers,
    embed_tokens_f16: Vec<u8>,
    ple: PleBackend,
    nvfp4_seq: Option<DenseNvfp4SeqBuf>,
    need_qkv_planar: bool,
}

fn resolve_backbone_keys(
    manifest: &HfDirManifest,
    loader: &SafetensorsLoader,
) -> (String, String, String) {
    let root = manifest
        .layer_prefix
        .strip_suffix("layers.")
        .unwrap_or("model.");
    let final_norm_key = if manifest.final_dhc.is_some() {
        format!("{root}hyper_connection_mixer.hc_norm.weight")
    } else {
        format!("{root}norm.weight")
    };
    let has_lm = ["lm_head.weight", "lm_head.qweight", "lm_head.weight_packed"]
        .into_iter()
        .any(|k| loader.has(k));
    let lm_prefix = if has_lm {
        "lm_head".to_owned()
    } else {
        format!("{root}embed_tokens")
    };
    (root.to_owned(), final_norm_key, lm_prefix)
}

fn upload_weight_arena(
    ctx: &L0Context,
    list: &mut ImmediateList,
    catalog: &KernelCatalog,
    source: &CheckpointSource,
    u_ctx: &LayerUploadCtx<'_>,
    (cfg, lm_q, opts, host_plan, ple_hist): (
        &ModelConfig,
        WeightQuant,
        &FlashNextLoadOptions,
        HostMemoryPlan,
        (DevSlice, Vec<DevSlice>),
    ),
    residency: &mut ExpertResidencyTracker,
) -> Result<UploadedWeights, EngineError> {
    let manifest = u_ctx.manifest;
    let loader = source
        .as_safetensors()
        .ok_or_else(|| EngineError::Runtime("safetensors loader required".into()))?;
    let h = cfg.hidden_size as usize;
    let (root, final_norm_key, lm_prefix) = resolve_backbone_keys(manifest, loader);
    let avoc = cfg.active_lm_head_vocab as usize;
    let fn_elems = if manifest.final_dhc.is_some() {
        4 * h
    } else {
        h
    };
    let (ple_hist0, extra_ple_hist) = ple_hist;

    let tp = run_two_pass(
        ctx,
        list,
        DeviceArena::for_device(ctx),
        Some(source),
        manifest.fp8_block_size,
        |p| {
            let fn_s = p.norm(&final_norm_key, true, fn_elems)?;
            let mh_s = p.slice(&[0.25f32; 4])?;
            let lm_w = p.linear_fixed(&lm_prefix, lm_q, manifest.lm_head_dtype, avoc, h)?;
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
                    (opts.ple_quant, host_plan),
                    ple_hist0,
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
    let weight_vram_bytes = tp.arena.total_allocated_bytes() as u64;
    let (final_norm, lm_head, mean_hc_weights, final_dhc, uploaded, ple_st) = tp.value;
    let embed_tokens_f16 = load_tensor_f16_bytes(loader, &format!("{root}embed_tokens.weight"))?.1;
    let ple = match ple_st {
        Some(st) => PleBackend::Real {
            state: Box::new(st),
            extra_conv_hist: extra_ple_hist,
        },
        None => PleBackend::None,
    };
    let nvfp4_seq = tp
        .need_nvfp4_seq
        .then(|| DenseNvfp4SeqBuf::allocate(ctx, list, PREFILL_CHUNK_M.max(MAX_VERIFY_M)))
        .transpose()?;
    Ok(UploadedWeights {
        weight_arena: tp.arena,
        weight_vram_bytes,
        final_norm,
        lm_head,
        mean_hc_weights,
        final_dhc,
        uploaded,
        embed_tokens_f16,
        ple,
        nvfp4_seq,
        need_qkv_planar: tp.need_qkv_planar,
    })
}

struct RuntimeStaging {
    cpu_engine: CpuMoeEngine,
    d_slot_table: DeviceBuffer,
    d_prefill_routed_pack: DeviceBuffer,
    d_prefill_moe_meta: DeviceBuffer,
    ev_route: Event,
    ev_hot_moe: Event,
    ev_qsa_sync: Event,
    ev_promo: Event,
    ev_dma: [Event; 2],
    ev_wave_compute: [Event; 2],
    ev_wave_meta: [Event; 2],
    h_embed_stage: PinnedHostBuffer,
    h_x_norm: PinnedHostBuffer,
    h_y_cpu: PinnedHostBuffer,
    h_ple_emb: PinnedHostBuffer,
    h_routed_pack: PinnedHostBuffer,
    h_prefill_routed_pack: PinnedHostBuffer,
    h_prefill_moe_meta: PinnedHostBuffer,
    h_out_tok: PinnedHostBuffer,
    h_logits: PinnedHostBuffer,
    h_promo_stage: PinnedHostBuffer,
    h_pcie_stage: PinnedHostBuffer,
    h_wave_meta: [PinnedHostBuffer; 2],
}

fn alloc_runtime_staging(
    ctx: &L0Context,
    list: &mut ImmediateList,
    state_arena: &mut DeviceArena,
    cfg: &ModelConfig,
    h_slot_table: &[i16],
    (prefill_chunk_m, pcie_miss_cap, exp_b, cpu_threads): (usize, usize, usize, usize),
) -> Result<RuntimeStaging, EngineError> {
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
    Ok(RuntimeStaging {
        cpu_engine,
        d_slot_table,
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
    })
}

struct StateArenaSlices {
    gdn_conv: Vec<DevSlice>,
    gdn_rec: Vec<DevSlice>,
    qsa_k_idx: Vec<Vec<DevSlice>>,
    gdn_conv_b: usize,
    gdn_rec_b: usize,
}

impl StateArenaSlices {
    fn split_extra(&mut self) -> (Vec<DevSlice>, Vec<DevSlice>, Vec<Vec<DevSlice>>) {
        (
            self.gdn_conv.split_off(1),
            self.gdn_rec.split_off(1),
            self.qsa_k_idx.split_off(1),
        )
    }
}

struct LoadedModelInputs<'a> {
    hf_dir: &'a Path,
    manifest: &'a HfDirManifest,
    opts: &'a FlashNextLoadOptions,
    cfg: ModelConfig,
    runtime: L0Runtime,
    catalog: KernelCatalog,
    quants: (ExpertQuant, ExpertQuant, ExpertByteLens),
    ctx_params: (usize, usize, PrefillPlan, usize),
    plan: ResidencyLoadPlan,
    weights: UploadedWeights,
    state_arena: DeviceArena,
    state_slices: StateArenaSlices,
    workspace: (DeviceArena, WorkspaceSlices),
    kv: AllocatedKvBuffers,
    staging: RuntimeStaging,
    t0: Instant,
}

struct LoadedModelMetrics {
    state_kv_vram_bytes: u64,
    workspace_vram_bytes: u64,
    step_bytes: PrecomputedStepBytes,
    last_hot_order_save_routed: u64,
    model_name: String,
    hf_fingerprint: String,
    moe_top_p: f32,
    moe_min_k: i32,
    extra_tok_hist: Vec<[i32; 2]>,
    load_ms: f64,
}

fn compute_loaded_model_metrics(i: &LoadedModelInputs<'_>) -> LoadedModelMetrics {
    let kv_b: usize =
        i.kv.kv_layers
            .iter()
            .map(|l| l.k_pages.len() + l.v_pages.len() + l.k_scales.len() + l.v_scales.len())
            .sum();
    let ept_b: usize =
        i.kv.extra_kv_page_tables
            .iter()
            .map(DeviceBuffer::len)
            .sum();
    let bs_b = i.kv.batch_scratch.as_ref().map_or(0, |b| {
        b.d_batch_routed_pack.len() + b.d_dev_hot_batch_meta.len()
    });
    let state_kv_vram_bytes =
        (i.state_arena.total_allocated_bytes() + kv_b + i.kv.d_kv_page_table.len() + ept_b + bs_b)
            as u64;
    let workspace_vram_bytes = i.workspace.0.total_allocated_bytes() as u64;
    let ple_row_b = i
        .manifest
        .ple_meta
        .as_ref()
        .and_then(|pm| {
            pm.shards
                .first()
                .map(|s| s.dtype.row_bytes(pm.ple_dim) as u64)
        })
        .unwrap_or(0);
    let gdn_rw_b =
        (i.state_slices.gdn_conv[0].alloc.size + i.state_slices.gdn_rec[0].alloc.size) as u64;
    let step_bytes = PrecomputedStepBytes::compute(
        &i.cfg,
        KvQuantMode::Q8_0,
        i.weights.weight_vram_bytes,
        gdn_rw_b,
        i.kv.vram_cap_tokens,
        &i.plan.layer_hot_caps,
        i.quants.2.total_bytes() as u64,
        ple_row_b,
    );
    let model_name = i
        .hf_dir
        .file_name()
        .map_or_else(|| "xedeek".into(), |s| s.to_string_lossy().into_owned());
    let (moe_top_p, moe_min_k) = resolve_moe_pruning(&i.cfg, i.opts);
    LoadedModelMetrics {
        state_kv_vram_bytes,
        workspace_vram_bytes,
        step_bytes,
        last_hot_order_save_routed: i.plan.residency.lifetime_total_routed(),
        model_name,
        hf_fingerprint: format!(
            "{}|weights={}",
            i.manifest.fingerprint, i.opts.weight_precision
        ),
        moe_top_p,
        moe_min_k,
        extra_tok_hist: vec![[0, 0]; i.ctx_params.1.saturating_sub(1)],
        load_ms: i.t0.elapsed().as_secs_f64() * 1000.0,
    }
}

fn assemble_loaded_model(mut i: LoadedModelInputs<'_>) -> LoadedModel {
    let m = compute_loaded_model_metrics(&i);
    let (extra_gdn_conv_all, extra_gdn_rec_all, extra_qsa_k_idx) = i.state_slices.split_extra();
    let (max_ctx, max_batch_size, prefill_plan, pcie_miss_cap) = i.ctx_params;
    LoadedModel {
        model_name: m.model_name,
        config: i.cfg,
        runtime: i.runtime,
        catalog: i.catalog,
        cpu_engine: i.staging.cpu_engine,
        embed_tokens_f16: i.weights.embed_tokens_f16,
        model_dir: i.hf_dir.to_path_buf(),
        hf_fingerprint: m.hf_fingerprint,
        weight_precision: i.opts.weight_precision,
        gu_quant: i.quants.0,
        dn_quant: i.quants.1,
        expert_lens: i.quants.2,
        layer_experts_gu_gs: i.weights.uploaded.gu_gs,
        layer_experts_dn_gs: i.weights.uploaded.dn_gs,
        nvfp4_seq: i.weights.nvfp4_seq,
        max_ctx,
        qsa_vram_cap_tokens: i.kv.vram_cap_tokens,
        hot_cap: i.plan.hot_cap,
        layer_hot_caps: i.plan.layer_hot_caps,
        weight_arena: i.weights.weight_arena,
        state_arena: i.state_arena,
        workspace_arena: i.workspace.0,
        weight_vram_bytes: i.weights.weight_vram_bytes,
        state_kv_vram_bytes: m.state_kv_vram_bytes,
        workspace_vram_bytes: m.workspace_vram_bytes,
        vram_cap_bytes: i.plan.vram_cap_bytes,
        final_norm: i.weights.final_norm,
        lm_head: i.weights.lm_head,
        mean_hc_weights: i.weights.mean_hc_weights,
        final_dhc: i.weights.final_dhc,
        layers: i.weights.uploaded.layers.into(),
        expert_banks: i.weights.uploaded.expert_banks,
        residency: i.plan.residency,
        d_slot_table: i.staging.d_slot_table,
        h_slot_table: i.weights.uploaded.slots,
        kv_layers: i.kv.kv_layers,
        d_kv_page_table: i.kv.d_kv_page_table,
        kv_quant: KvQuantMode::Q8_0,
        kv_alloc: i.kv.kv_alloc,
        host_sparse_kv: i.kv.host_sparse_kv,
        gdn_conv_all: i.state_slices.gdn_conv[0],
        gdn_rec_all: i.state_slices.gdn_rec[0],
        gdn_rec_alt: None,
        gdn_rec_swapped: false,
        num_gdn_layers: i.plan.num_gdn,
        ple: i.weights.ple,
        ws: i.workspace.1,
        d_prefill_routed_pack: i.staging.d_prefill_routed_pack,
        d_prefill_moe_meta: i.staging.d_prefill_moe_meta,
        ev_route: i.staging.ev_route,
        ev_hot_moe: i.staging.ev_hot_moe,
        ev_qsa_sync: i.staging.ev_qsa_sync,
        ev_promo: i.staging.ev_promo,
        ev_dma: i.staging.ev_dma,
        ev_wave_compute: i.staging.ev_wave_compute,
        ev_wave_meta: i.staging.ev_wave_meta,
        h_embed_stage: i.staging.h_embed_stage,
        h_x_norm: i.staging.h_x_norm,
        h_y_cpu: i.staging.h_y_cpu,
        h_ple_emb: i.staging.h_ple_emb,
        h_routed_pack: i.staging.h_routed_pack,
        h_prefill_routed_pack: i.staging.h_prefill_routed_pack,
        h_prefill_moe_meta: i.staging.h_prefill_moe_meta,
        h_out_tok: i.staging.h_out_tok,
        h_logits: i.staging.h_logits,
        h_promo_stage: i.staging.h_promo_stage,
        h_pcie_stage: i.staging.h_pcie_stage,
        h_wave_meta: i.staging.h_wave_meta,
        tok_hist: [0, 0],
        prefill_plan,
        pcie_miss_cap,
        enable_eplb: i.opts.enable_eplb,
        moe_top_p: m.moe_top_p,
        moe_min_k: m.moe_min_k,
        moe_scratch: PrefillMoeScratch::new(i.cfg.num_experts as usize),
        lbl_ws: None,
        step_bytes: m.step_bytes,
        step_tracker: EngineStepTracker::default(),
        hot_order_path: i.plan.hot_order_path,
        last_hot_order_save_routed: m.last_hot_order_save_routed,
        max_batch_size,
        kv_pool: i.kv.kv_pool,
        extra_kv_page_tables: i.kv.extra_kv_page_tables,
        extra_host_sparse_kv: i.kv.extra_host_sparse_kv,
        extra_gdn_conv_all,
        extra_gdn_rec_all,
        gdn_conv_layer_bytes: i.state_slices.gdn_conv_b,
        gdn_rec_layer_bytes: i.state_slices.gdn_rec_b,
        extra_qsa_k_idx,
        extra_tok_hist: m.extra_tok_hist,
        batch_scratch: i.kv.batch_scratch,
        active_multimodal: None,
        load_ms: m.load_ms,
    }
}

fn resolve_moe_pruning(cfg: &ModelConfig, opts: &FlashNextLoadOptions) -> (f32, i32) {
    let tk = cfg.num_experts_per_tok.max(1) as usize;
    if !opts.moe_top_p.is_finite() || opts.moe_top_p >= 1.0 {
        (1.0, tk as i32)
    } else {
        let floor = if opts.moe_min_k == 0 {
            2
        } else {
            opts.moe_min_k
        };
        (opts.moe_top_p.clamp(0.01, 1.0), floor.clamp(1, tk) as i32)
    }
}

struct OpenedFlashNext {
    manifest: HfDirManifest,
    source: CheckpointSource,
    cfg: ModelConfig,
    fallback: TensorDType,
    lm_q: WeightQuant,
    gu_q: ExpertQuant,
    dn_q: ExpertQuant,
    lens: ExpertByteLens,
    max_ctx: usize,
    prefill_chunk_m: usize,
    max_batch_size: usize,
}

fn open_and_validate_flash_next(
    hf_dir: &Path,
    opts: &FlashNextLoadOptions,
) -> Result<OpenedFlashNext, EngineError> {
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

    let (h, inter) = (cfg.hidden_size as usize, cfg.moe_intermediate_size as usize);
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
    Ok(OpenedFlashNext {
        manifest,
        source,
        cfg,
        fallback,
        lm_q,
        gu_q,
        dn_q,
        lens,
        max_ctx,
        prefill_chunk_m: opts.prefill_chunk_m.clamp(1, PREFILL_CHUNK_M),
        max_batch_size: opts.max_batch_size.clamp(1, MAX_FLASH_NEXT_BATCH_SIZE),
    })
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

struct InitializedStateArena {
    arena: DeviceArena,
    slices: StateArenaSlices,
    ple_hist: (DevSlice, Vec<DevSlice>),
}

fn init_state_arena_for_model(
    ctx: &L0Context,
    o: &OpenedFlashNext,
    plan: &ResidencyLoadPlan,
) -> Result<InitializedStateArena, EngineError> {
    let gdn_conv_b = 4 * (o.cfg.gdn_qkv_dim() as usize) * 2;
    let gdn_rec_b = (o.cfg.gdn_num_v_heads as usize) * (o.cfg.gdn_head_dim as usize).pow(2) * 4;
    let max_blk = if o.cfg.qsa_compress > 0 {
        o.max_ctx.div_ceil(o.cfg.qsa_compress as usize).max(1)
    } else {
        1
    };
    let (arena, [gdn_conv, gdn_rec, mut s_ph], qsa_k_idx) = alloc_state_arena(
        ctx,
        &o.cfg,
        o.max_batch_size,
        plan.num_gdn,
        (gdn_conv_b, gdn_rec_b),
        max_blk,
        plan.ple_mode,
    )?;
    let ple_hist = (s_ph[0], s_ph.split_off(1));
    let slices = StateArenaSlices {
        gdn_conv,
        gdn_rec,
        qsa_k_idx,
        gdn_conv_b,
        gdn_rec_b,
    };
    Ok(InitializedStateArena {
        arena,
        slices,
        ple_hist,
    })
}

fn supports_indirect_moe(
    o: &OpenedFlashNext,
    plan: &ResidencyLoadPlan,
    cold_spill: Option<&Path>,
) -> bool {
    // Embedded MTP and ordinary decode can visit different expert layouts for the same prefix.
    o.manifest.has_embedded_mtp
        && o.gu_q == ExpertQuant::W3A16G64
        && o.dn_q == ExpertQuant::W4A16G128
        && cold_spill.is_none()
        && !plan.layer_hot_caps.contains(&0)
        && plan.layer_hot_caps.iter().any(|&c| c < o.cfg.num_experts)
}

struct AllocatedRuntimeParts {
    kv: AllocatedKvBuffers,
    prefill_plan: PrefillPlan,
    pcie_miss_cap: usize,
    workspace: (DeviceArena, WorkspaceSlices),
    staging: RuntimeStaging,
}

#[derive(Clone, Copy)]
struct RuntimeAllocSpec<'a> {
    spill_dir: &'a Path,
    opts: &'a FlashNextLoadOptions,
    indirect: bool,
    nvfp4_gu: bool,
    nvfp4_dn: bool,
}

fn alloc_kv_workspace_and_staging(
    ctx: &L0Context,
    list: &mut ImmediateList,
    state_arena: &mut DeviceArena,
    o: &OpenedFlashNext,
    plan: &ResidencyLoadPlan,
    weights: &UploadedWeights,
    spec: RuntimeAllocSpec<'_>,
) -> Result<AllocatedRuntimeParts, EngineError> {
    let num_e = o.cfg.num_experts as usize;
    let mut kv = alloc_kv_buffers(
        &o.cfg,
        plan.num_qsa,
        ctx,
        list,
        o.max_ctx,
        spec.spill_dir,
        spec.opts,
    )?;
    let prefill_plan =
        if spec.indirect && o.max_batch_size == 1 && o.prefill_chunk_m == PREFILL_CHUNK_M {
            kv.batch_scratch = Some(BatchDecodeScratch::alloc(ctx, GPU_VERIFY_TOPK * 4)?);
            PrefillPlan::PageTail
        } else {
            PrefillPlan::Chunked(o.prefill_chunk_m)
        };
    let pcie_miss_cap =
        if spec.indirect || plan.layer_hot_caps.iter().all(|&c| (c as usize) >= num_e) {
            0
        } else {
            spec.opts.pcie_miss_cap
        };
    let workspace = alloc_workspace(
        &o.cfg,
        ctx,
        list,
        alloc::WorkspaceAllocConfig {
            max_ctx: o.max_ctx,
            dhc_lowrank: plan.dhc_lr,
            dhc_up_k: plan.dhc_upk,
            pcie_miss_cap,
            expert_bytes: o.lens.as_bytes_array(),
            need_qkv_planar: weights.need_qkv_planar,
            nvfp4_gu: spec.nvfp4_gu,
            nvfp4_dn: spec.nvfp4_dn,
        },
    )?;
    let staging = alloc_runtime_staging(
        ctx,
        list,
        state_arena,
        &o.cfg,
        &weights.uploaded.slots,
        (
            o.prefill_chunk_m,
            pcie_miss_cap,
            o.lens.total_bytes(),
            spec.opts.cpu_threads,
        ),
    )?;
    Ok(AllocatedRuntimeParts {
        kv,
        prefill_plan,
        pcie_miss_cap,
        workspace,
        staging,
    })
}

/// Loads a `Qwen3.8-Flash-Next` / `Qwen4-35B-A3B` HuggingFace Safetensors directory onto GPU + CPU.
pub fn load_flash_next_model(
    hf_dir: impl AsRef<Path>,
    opts: &FlashNextLoadOptions,
) -> Result<LoadedModel, EngineError> {
    let (t0, hf_dir) = (Instant::now(), hf_dir.as_ref());
    let o = open_and_validate_flash_next(hf_dir, opts)?;
    let (nl, num_e) = (o.cfg.num_hidden_layers as usize, o.cfg.num_experts as usize);
    let nvfp4 = (
        o.gu_q == ExpertQuant::Nvfp4G16,
        o.dn_q == ExpertQuant::Nvfp4G16,
    );

    let ctx = L0Context::new()?;
    let mut plan = plan_residency_and_budget(
        &o.cfg,
        &o.manifest,
        &ctx,
        opts,
        (o.max_ctx, o.max_batch_size),
        (o.fallback, o.lm_q),
    )?;
    let mut runtime = L0Runtime::new(ctx.clone());
    let catalog = load_flash_next_catalog(&ctx, &opts.kernels_dir)?;
    let mut state = init_state_arena_for_model(&ctx, &o, &plan)?;

    let (host_plan, spill_dir) =
        plan_host_memory_and_log(&o.manifest, opts, (nl, num_e, o.lens.total_bytes()));
    let cold_spill =
        (host_plan.cold_backing == ColdExpertBacking::TmpFileMmap).then_some(spill_dir.as_path());
    let indirect = supports_indirect_moe(&o, &plan, cold_spill);
    if indirect {
        catalog.require_indirect_moe()?;
    }

    let list = runtime.compute()?;
    let u_ctx = LayerUploadCtx {
        fallback: o.fallback,
        manifest: &o.manifest,
        ctx: &ctx,
        kidx: &state.slices.qsa_k_idx[0],
        caps: &plan.layer_hot_caps,
        lens: o.lens,
        nvfp4,
        gdn: (
            state.slices.gdn_conv[0],
            state.slices.gdn_conv_b,
            state.slices.gdn_rec[0],
            state.slices.gdn_rec_b,
        ),
        persisted_hot_order: plan.persisted_hot_order.as_ref(),
        cold_spill,
        indirect,
    };
    let weights = upload_weight_arena(
        &ctx,
        list,
        &catalog,
        &o.source,
        &u_ctx,
        (&o.cfg, o.lm_q, opts, host_plan, state.ple_hist),
        &mut plan.residency,
    )?;
    let rt = alloc_kv_workspace_and_staging(
        &ctx,
        list,
        &mut state.arena,
        &o,
        &plan,
        &weights,
        RuntimeAllocSpec {
            spill_dir: &spill_dir,
            opts,
            indirect,
            nvfp4_gu: nvfp4.0,
            nvfp4_dn: nvfp4.1,
        },
    )?;

    Ok(assemble_loaded_model(LoadedModelInputs {
        hf_dir,
        manifest: &o.manifest,
        opts,
        cfg: o.cfg,
        runtime,
        catalog,
        quants: (o.gu_q, o.dn_q, o.lens),
        ctx_params: (
            o.max_ctx,
            o.max_batch_size,
            rt.prefill_plan,
            rt.pcie_miss_cap,
        ),
        plan,
        weights,
        state_arena: state.arena,
        state_slices: state.slices,
        workspace: rt.workspace,
        kv: rt.kv,
        staging: rt.staging,
        t0,
    }))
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
        // Both BF16 (as on AutoRound checkpoints with unquantized PLE) -> F16.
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

        // Mixed packed key_proj + floating value_proj -> F16 fallback (budget upper bound; key stays packed).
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

        // Both prequantized W4 -> W4A16G128 (avoids 4x FP16 VRAM over-budgeting).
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
}

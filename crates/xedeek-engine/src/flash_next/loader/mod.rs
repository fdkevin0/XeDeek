//! Two-pass direct HuggingFace Safetensors loader with `DeviceArena` reservation,
//! double-buffered pinned H2D hot expert upload, owned host cold expert banks, and
//! zero-copy HF PLE shard mmap.

pub(crate) mod alloc;
pub(crate) mod layers;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{model_registry::WeightPrecision, ModelConfig, TensorDType};
use xedeek_cpu_moe::{fs_available_bytes, host_mem_available_bytes};
use xedeek_hf::mflashkv::MFlashKvOverlay;
use xedeek_hf::{
    inspect_model_path, load_tensor_f16_bytes,
    precision::{dense_targets, validate_precision},
    require_packed_experts, CheckpointSource, HfDirManifest, SafetensorsLoader,
};
use xedeek_l0::{
    DeviceArena, Event, EventPool, KernelCatalog, KernelUnit, L0Context, L0Runtime,
    PinnedHostBuffer,
};

use crate::arena_upload::{opt_slice, reserve_if, run_two_pass};
use crate::causal_target::{DenseNvfp4SeqBuf, ExpertByteLens, ExpertQuant, MAX_VERIFY_M};
use crate::flash_next::loader::alloc::{alloc_kv_and_slots, alloc_workspace};
use crate::flash_next::loader::layers::{load_all_layers_pass, load_dhc_pass, LayerUploadCtx};
use crate::flash_next::model_config_types::PrefillParityMode;
use crate::flash_next::model_types::{
    BatchDecodeScratch, DevSlice, DynamicHcDeviceWeights, FlashNextLoadOptions, LoadedModel,
    RuntimeStaging, WeightQuant, MAX_FLASH_NEXT_BATCH_SIZE,
};
use crate::kv::tiered::host_sparse::host_sparse_kv_vram_cap_for_layers;
use crate::kv::tiered::qsa_cold_pool::validate_zero_host_spill_dir;
use crate::kv::PrefillPlan;
use crate::model_loader::embed_and_lm_keys;
use crate::model_loader::flash_budget::{
    estimate_vram_budget_slots, summarize_manifest_dhc, VramBudgetParams, WorkspaceAllocConfig,
};
use crate::moe::{MoeExecConfig, MoeExecutor, GPU_VERIFY_TOPK, PREFILL_CHUNK_M};
use crate::ple::loader::load_ple_table_pass;
use crate::policy::host_memory::{ColdExpertBacking, HostMemoryInput, HostMemoryPlan};
use crate::policy::hot_order::PersistedHotOrder;
use crate::policy::{
    device_vram_cap, plan_nonuniform_hot_caps, ExpertResidencyConfig, ExpertResidencyTracker,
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
    let (nl, h, kidx_b) = (
        cfg.num_hidden_layers as usize,
        cfg.hidden_size as usize,
        max_blk * (cfg.mixer.qsa_indexer_head_dim as usize) * 4,
    );
    let qsa_n = (0..nl).filter(|&l| !cfg.is_gdn_layer(l as u32)).count();
    let raw: Vec<_> = (0..max_batch)
        .map(|_| {
            Ok::<_, EngineError>((
                [
                    reserve_if(&mut a, num_gdn > 0, num_gdn * gdn_b.0)?,
                    reserve_if(&mut a, num_gdn > 0, num_gdn * gdn_b.1)?,
                    reserve_if(&mut a, ple_mode, 160 * h)?,
                ],
                (0..qsa_n)
                    .map(|_| reserve_if(&mut a, cfg.mixer.qsa_indexer_heads > 0, kidx_b))
                    .collect::<Result<Vec<_>, _>>()?,
            ))
        })
        .collect::<Result<_, _>>()?;
    a.materialize(ctx)?;
    let (mut s3, mut kidx) = (
        std::array::from_fn(|_| Vec::with_capacity(max_batch)),
        Vec::new(),
    );
    for (r3, ki) in raw {
        for (dst, h) in s3.iter_mut().zip(r3) {
            dst.push(opt_slice(&a, h)?);
        }
        kidx.push(
            ki.into_iter()
                .map(|h| opt_slice(&a, h))
                .collect::<Result<_, _>>()?,
        );
    }
    Ok((a, s3, kidx))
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
    let (nl, num_e) = (cfg.num_hidden_layers as usize, cfg.moe.num_experts as usize);
    let dhc_summary = summarize_manifest_dhc(manifest)?;
    let (dhc_lr, dhc_upk) = (dhc_summary.max_lowrank, dhc_summary.max_up_k_pad);
    let (ple_mode, ple_q) = match manifest.ple_meta.as_ref() {
        Some(pm) => (true, WeightQuant::from_tensor_dtype(pm.proj_dtype)?),
        None => (false, WeightQuant::W4A16G128),
    };
    let vram_cap_bytes = device_vram_cap(
        ctx.device_info().total_vram_bytes,
        DEFAULT_VRAM_HEADROOM_BYTES,
        opts.vram_cap_bytes,
        opts.vram_extra_reserve_bytes,
    );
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
    let hot_order_path = opts
        .kv_cache_dir
        .as_deref()
        .map(|d| crate::policy::hot_order::hot_order_cache_path(d, &manifest.fingerprint));
    let persisted_hot_order = hot_order_path
        .as_deref()
        .and_then(|p| crate::policy::hot_order::try_load_persisted_hot_order(p, nl, num_e));
    let persisted_counts = persisted_hot_order
        .as_ref()
        .and_then(|p| p.counts_by_eid.as_deref());
    let layer_hot_caps =
        plan_nonuniform_hot_caps(cfg, hot_cap, opts.nonuniform_slots, persisted_counts)?;
    let per_layer_hot_capacity = if layer_hot_caps.iter().any(|&c| c as usize != hot_cap) {
        layer_hot_caps.clone()
    } else {
        Vec::new()
    };
    let mut residency = ExpertResidencyTracker::new(ExpertResidencyConfig {
        num_layers: nl as u32,
        num_experts: cfg.moe.num_experts,
        hot_capacity: hot_cap as u32,
        per_layer_hot_capacity,
        max_swaps_per_rebalance: 2,
        ..Default::default()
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
    if opts.weight_precision == WeightPrecision::Native {
        let (nl, num_e) = (cfg.num_hidden_layers as usize, cfg.moe.num_experts as usize);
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
            ple.proj_dtype = resolve_native_ple_proj_dtype(
                loader,
                &manifest.layer_prefix,
                cfg.residual.ple_layer,
                fallback,
            );
        }
    }
    Ok((manifest, source, cfg, fallback))
}

fn resolve_prefill_plan(
    mode: PrefillParityMode,
    indirect: bool,
    max_batch_size: usize,
    prefill_chunk_m: usize,
) -> Result<PrefillPlan, EngineError> {
    match mode {
        PrefillParityMode::Fast => Ok(PrefillPlan::Chunked(prefill_chunk_m)),
        PrefillParityMode::StrictBitwise
            if indirect && max_batch_size == 1 && prefill_chunk_m == PREFILL_CHUNK_M =>
        {
            Ok(PrefillPlan::PageTail)
        }
        PrefillParityMode::StrictBitwise => Err(EngineError::InvalidInput(format!(
            "PrefillParityMode::StrictBitwise requires indirect mixed Qwen4 experts, \
             max_batch_size == 1, and prefill_chunk_m == {PREFILL_CHUNK_M} \
             (got indirect={indirect}, max_batch_size={max_batch_size}, prefill_chunk_m={prefill_chunk_m})"
        ))),
    }
}

/// Validates `--zero-host-kv` boundary invariants for [`FlashNextLoadOptions`].
pub(crate) fn validate_flash_next_zero_host_kv(
    opts: &FlashNextLoadOptions,
) -> Result<Option<PathBuf>, EngineError> {
    if !opts.zero_host_kv {
        return Ok(None);
    }
    if opts.max_batch_size > 1 {
        return Err(EngineError::InvalidKvPlan(
            "zero_host_kv requires max_batch_size == 1",
        ));
    }
    let dir = validate_zero_host_spill_dir(
        opts.kv_cache_dir
            .as_deref()
            .or(opts.cold_expert_spill_dir.as_deref()),
    )?;
    Ok(Some(dir.to_path_buf()))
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
    let _ = validate_flash_next_zero_host_kv(opts)?;
    let (manifest, source, cfg, fallback) = open_manifest_and_config(hf_dir, opts)?;
    let (nl, h, inter, num_e) = (
        cfg.num_hidden_layers as usize,
        cfg.hidden_size as usize,
        cfg.moe.moe_intermediate_size as usize,
        cfg.moe.num_experts as usize,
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
    let catalog = {
        use KernelUnit::{
            EmbedSample, FlashAttn, GatedDeltanet, GqaRope, HcQsaPle, MoeW3a16, MoeW4a16,
            NormsRope, Nvfp4, W4a16Gemv,
        };
        const U: [KernelUnit; 10] = [
            HcQsaPle,
            GatedDeltanet,
            GqaRope,
            W4a16Gemv,
            MoeW3a16,
            MoeW4a16,
            NormsRope,
            EmbedSample,
            FlashAttn,
            Nvfp4,
        ];
        KernelCatalog::load_units_from_dir(&ctx, &opts.kernels_dir, &U)?
    };
    let (gdn_conv_b, gdn_rec_b) = crate::gdn::gdn_layer_state_bytes(&cfg);
    let max_blk = if cfg.mixer.qsa_compress > 0 {
        max_ctx.div_ceil(cfg.mixer.qsa_compress as usize).max(1)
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
        && plan.layer_hot_caps.iter().any(|&c| c < cfg.moe.num_experts);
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
        quants: (gu_q, dn_q),
        lens,
        persisted_hot_order: plan.persisted_hot_order.as_ref(),
        cold_spill,
        indirect,
    };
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
    let (embed_key, lm_key) = embed_and_lm_keys(loader, &cfg)?;
    let lm_prefix = lm_key.unwrap_or(embed_key).trim_end_matches(".weight");
    let tp = run_two_pass(
        &ctx,
        list,
        DeviceArena::for_device(&ctx),
        Some(&source),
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
                lm_prefix,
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
            let ple_st = manifest
                .ple_meta
                .as_ref()
                .map(|hf_ple| {
                    load_ple_table_pass(
                        p,
                        &cfg,
                        &manifest.layer_prefix,
                        hf_ple,
                        (
                            opts.ple_quant,
                            host_plan.ple_strategy,
                            host_plan.ple_cache_sets,
                        ),
                    )
                })
                .transpose()?
                .flatten();
            let up_l = load_all_layers_pass(p, &u_ctx, &mut plan.residency)?;
            Ok((fn_s, lm_w, mh_s, fdhc, up_l, ple_st))
        },
    )?;
    if tp.need_f16_dense || lm_q == WeightQuant::F16 {
        catalog.hot_kernel(xedeek_l0::HotKernel::DenseF16)?;
    }
    let (weight_arena, need_qkv_planar) = (tp.arena, tp.need_qkv_planar);
    let (final_norm, lm_head, mean_hc_weights, final_dhc, uploaded, ple_st) = tp.value;
    let ple = ple_st.map(Box::new);
    let embed_tokens_f16 = load_tensor_f16_bytes(loader, embed_key)?.1;
    let nvfp4_seq = tp
        .need_nvfp4_seq
        .then(|| DenseNvfp4SeqBuf::allocate(&ctx, list, PREFILL_CHUNK_M.max(MAX_VERIFY_M)))
        .transpose()?;

    let mflashkv_overlay =
        MFlashKvOverlay::load_optional(opts.mflashkv_overlay_path.as_deref())?.map(Arc::new);
    let (kv_layers, qsa_vram_cap_tokens, kv_alloc, kv_pool, mut batch_scratch, slots) =
        alloc_kv_and_slots(
            &cfg,
            plan.num_qsa,
            &ctx,
            list,
            max_ctx,
            &spill_dir,
            opts,
            mflashkv_overlay.as_ref(),
            (state_3, qsa_k_idx),
        )?;
    let alloc_batch_moe = max_batch_size > 1 || prefill_plan == PrefillPlan::PageTail;
    if prefill_plan == PrefillPlan::PageTail && batch_scratch.is_none() {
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
    state_arena.for_each_slab_mut(|slab| list.fill_zero_at(slab, 0, slab.len(), None, NO_WAIT))?;
    let ev_pool = EventPool::new(&ctx, 1)?;
    let pin = |n| PinnedHostBuffer::alloc_aligned(&ctx, n);
    let staging = RuntimeStaging {
        ev_qsa_sync: ev_pool.create_event()?,
        h_embed_stage: pin(prefill_chunk_m * 4 * h * 2)?,
        h_ple_emb: pin(prefill_chunk_m * h * 2)?,
        h_out_tok: pin(4)?,
        h_logits: pin((cfg.active_lm_head_vocab as usize) * 4)?,
        lbl_ws: None,
    };
    let moe_cfg = MoeExecConfig::from_model_cfg(
        &cfg,
        plan.hot_cap,
        (gu_q, dn_q),
        prefill_chunk_m,
        opts.enable_eplb,
    );
    let weight_vram_bytes = weight_arena.total_allocated_bytes() as u64;
    let moe = MoeExecutor::new_packed(
        &ctx,
        list,
        moe_cfg,
        plan.layer_hot_caps.clone(),
        plan.residency,
        uploaded.expert_banks,
        uploaded.slots,
        (pcie_miss_cap, alloc_batch_moe, opts.cpu_threads),
        plan.hot_order_path.clone(),
    )?;
    let kv_b: usize = kv_layers
        .iter()
        .map(|l| l.k_pages.len() + l.v_pages.len() + l.k_scales.len() + l.v_scales.len())
        .sum();
    let pt_b: usize = slots.iter().map(|s| s.d_kv_page_table.len()).sum();
    let state_kv_vram_bytes = (state_arena.total_allocated_bytes() + kv_b + pt_b) as u64;
    let workspace_vram_bytes =
        workspace_arena.total_allocated_bytes() as u64 + moe.runtime_meta().1;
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
        &cfg,
        KvQuantMode::Q8_0,
        weight_vram_bytes,
        (slots[0].gdn_conv_all.alloc_bytes() + slots[0].gdn_rec_all.alloc_bytes()) as u64,
        qsa_vram_cap_tokens,
        &plan.layer_hot_caps,
        lens.total_bytes() as u64,
        ple_row_b,
    );
    let mut model = LoadedModel {
        model_name: hf_dir
            .file_name()
            .map_or_else(|| "xedeek".into(), |s| s.to_string_lossy().into_owned()),
        config: cfg,
        runtime,
        catalog,
        embed_tokens_f16,
        model_dir: hf_dir.to_path_buf(),
        hf_fingerprint: format!("{}|weights={}", manifest.fingerprint, opts.weight_precision),
        weight_precision: opts.weight_precision,
        nvfp4_seq,
        max_ctx,
        qsa_vram_cap_tokens,
        hot_cap: plan.hot_cap,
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
        moe,
        kv_layers,
        kv_quant: KvQuantMode::Q8_0,
        kv_alloc,
        kv_pool,
        mflashkv_overlay,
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
        moe_top_p: 1.0,
        moe_min_k: 1,
        step_bytes,
        step_tracker: EngineStepTracker::default(),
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
    lp: &str,
    ple_l: u32,
    fb: TensorDType,
) -> TensorDType {
    let k = xedeek_hf::probe_linear_dtype(loader, &format!("{lp}{ple_l}.ple.key_proj"), fb);
    let v = xedeek_hf::probe_linear_dtype(loader, &format!("{lp}{ple_l}.ple.value_proj"), fb);
    if k == fb || v == fb {
        fb
    } else {
        k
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

    #[test]
    #[ignore = "requires live Arc A770 GPU and Qwen4-35B-A3B model"]
    fn waterfilled_layers_preserve_prefill_logits() -> Result<(), EngineError> {
        use crate::prefill_tokens;
        let dir = PathBuf::from(std::env::var_os("XEDEEK_TEST_MODEL_DIR").expect("model root"))
            .join("qwen4-35b-a3b");
        let cache = tempfile::tempdir().unwrap();
        let opts = FlashNextLoadOptions {
            hot_experts_per_layer: Some(237),
            enable_eplb: false,
            kv_cache_dir: Some(cache.path().to_owned()),
            ..FlashNextLoadOptions::default()
        };
        let prompt: [i32; 512] = std::array::from_fn(|i| 100 + i as i32);
        let prefill = |model: &mut LoadedModel| -> Result<Vec<u32>, EngineError> {
            let (_, logits) = prefill_tokens(model, &prompt, 0, true, true)?;
            let logits = logits.unwrap();
            assert_eq!(logits.len(), model.config.active_lm_head_vocab as usize);
            Ok(logits.into_iter().map(f32::to_bits).collect())
        };
        let mut model = load_flash_next_model(&dir, &opts)?;
        let reference = prefill(&mut model)?;
        let ne = model.config.moe.num_experts;
        let mut counts = vec![1; (ne * model.config.num_hidden_layers) as usize];
        counts[..ne as usize].fill(2);
        model.moe.residency_mut().seed_lifetime_counts(&counts, 0);
        crate::policy::hot_order::save_persisted_hot_order(
            model.moe.hot_order_path().unwrap(),
            model.moe.residency(),
        )?;
        drop(model);

        let mut reloaded = load_flash_next_model(&dir, &opts)?;
        assert_eq!(reloaded.moe.layer_hot_cap(0), ne as usize);
        assert!(reloaded.moe.has_indirect_experts());
        assert_eq!(
            prefill(&mut reloaded)?
                .iter()
                .zip(reference)
                .position(|(a, b)| *a != b),
            None
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires live Arc A770 GPU and Qwen4-35B-A3B model"]
    fn moving_an_active_expert_preserves_every_target_logit() -> Result<(), EngineError> {
        use crate::moe::{RoutedPack, SwapExecMode, SIZEOF_ROUTED_PACK};
        use crate::policy::SwapDecision;
        use crate::{forward_single_token, prefill_tokens, reset_states, SingleTokenDecodeOpts};

        let dir = PathBuf::from(std::env::var_os("XEDEEK_TEST_MODEL_DIR").expect("model root"));
        let opts = FlashNextLoadOptions {
            hot_experts_per_layer: Some(237),
            enable_eplb: false,
            ..FlashNextLoadOptions::default()
        };
        let mut model = load_flash_next_model(dir.join("qwen4-35b-a3b"), &opts)?;
        let layer = model.config.num_hidden_layers - 1;
        let replay = |model: &mut LoadedModel| -> Result<Vec<u32>, EngineError> {
            reset_states(model)?;
            let prompt = [100, 101, 102, 103, 104, 105, 106, 107];
            let (tok, _) = prefill_tokens(model, &prompt, 0, true, false)?;
            let (_, logits) = forward_single_token(
                model,
                tok,
                prompt.len(),
                SingleTokenDecodeOpts::decode_no_eplb(true),
            )?;
            let logits = logits.unwrap();
            assert_eq!(logits.len(), model.config.active_lm_head_vocab as usize);
            Ok(logits.into_iter().map(f32::to_bits).collect())
        };
        let baseline = replay(&mut model)?;
        let pack: RoutedPack =
            *bytemuck::from_bytes(&model.moe.h_routed_pack_bytes()[..SIZEOF_ROUTED_PACK]);
        let hot = pack.ids[..pack.k_eff as usize]
            .iter()
            .copied()
            .map(|e| e as u32)
            .find(|&e| model.moe.residency().slot_of(layer, e).unwrap() >= 0)
            .expect("selected resident expert");
        let cold = (0..model.config.moe.num_experts)
            .find(|&e| model.moe.residency().slot_of(layer, e).unwrap() < 0)
            .expect("host expert");
        let slot = model.moe.residency().slot_of(layer, hot)?;
        let swap = SwapDecision {
            layer_idx: layer,
            evict_expert: hot,
            promote_expert: cold,
            vram_slot: slot,
            promote_freq: 10,
            evict_freq: 0,
        };
        let hot_slices = model.layers[layer as usize].hot_experts;
        model.moe.submit_swap(
            swap,
            &hot_slices,
            &mut model.weight_arena,
            &mut model.runtime,
            SwapExecMode::VerifyCopy,
        )?;
        model.moe.wait_pending_promo()?;
        assert_eq!(model.moe.residency().slot_of(layer, hot)?, -1);
        assert_eq!(model.moe.residency().slot_of(layer, cold)?, slot);
        assert_eq!(
            replay(&mut model)?
                .iter()
                .zip(&baseline)
                .position(|(a, b)| *a != *b),
            None
        );
        let restore = SwapDecision {
            evict_expert: cold,
            promote_expert: hot,
            ..swap
        };
        model.moe.submit_swap(
            restore,
            &hot_slices,
            &mut model.weight_arena,
            &mut model.runtime,
            SwapExecMode::DecodeCompute,
        )?;
        model.moe.wait_pending_promo()?;
        assert_eq!(model.moe.residency().slot_of(layer, hot)?, slot);
        assert_eq!(
            replay(&mut model)?
                .iter()
                .zip(&baseline)
                .position(|(a, b)| *a != *b),
            None
        );
        Ok(())
    }

    #[test]
    fn validate_flash_next_zero_host_kv_enforces_spill_dir_and_batch_bounds() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(
            validate_flash_next_zero_host_kv(&FlashNextLoadOptions::default())
                .unwrap()
                .is_none()
        );

        let missing_dir = FlashNextLoadOptions {
            zero_host_kv: true,
            kv_cache_dir: None,
            cold_expert_spill_dir: None,
            ..FlashNextLoadOptions::default()
        };
        assert!(validate_flash_next_zero_host_kv(&missing_dir).is_err());

        let multi_batch = FlashNextLoadOptions {
            zero_host_kv: true,
            kv_cache_dir: Some(tmp.path().to_path_buf()),
            max_batch_size: 2,
            ..FlashNextLoadOptions::default()
        };
        assert!(validate_flash_next_zero_host_kv(&multi_batch).is_err());

        let valid = FlashNextLoadOptions {
            zero_host_kv: true,
            kv_cache_dir: Some(tmp.path().to_path_buf()),
            max_batch_size: 1,
            ..FlashNextLoadOptions::default()
        };
        assert_eq!(
            validate_flash_next_zero_host_kv(&valid).unwrap(),
            Some(tmp.path().to_path_buf())
        );
    }
}

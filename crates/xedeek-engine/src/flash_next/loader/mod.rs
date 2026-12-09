//! Two-pass direct HuggingFace Safetensors loader with `DeviceArena` reservation,
//! double-buffered pinned H2D hot expert upload, owned host cold expert banks, and
//! zero-copy HF PLE shard mmap.

mod alloc;
pub(crate) mod experts;
mod layers;
pub(crate) mod ple;

use std::path::Path;
use std::time::Instant;

use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::ModelConfig;
use xedeek_cpu_moe::{fs_available_bytes, host_mem_available_bytes, CpuMoeEngine};
use xedeek_hf::{inspect_hf_dir, load_tensor_f16_bytes, SafetensorsLoader};
use xedeek_l0::{
    DeviceArena, DeviceBuffer, Event, EventPool, KernelCatalog, KernelUnit, L0Context, L0Runtime,
    PinnedHostBuffer,
};

use crate::causal_target::{with_upload_ring, DenseNvfp4SeqBuf, ExpertByteLens, ExpertQuant};
use crate::flash_next::loader::alloc::{alloc_kv_buffers, alloc_workspace};
use crate::flash_next::loader::experts::try_load_persisted_hot_order;
use crate::flash_next::loader::layers::{reserve_all_layers, upload_all_layers, LayerUploadCtx};
use crate::flash_next::loader::ple::{
    opt_slice, reserve_dhc, reserve_if, reserve_ple_table, upload_ple_table, ArenaUploader,
    LinearAlloc,
};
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

/// Loads a `Qwen3.8-Flash-Next` / `Qwen4-35B-A3B` HuggingFace Safetensors directory onto GPU + CPU.
pub fn load_flash_next_model(
    hf_dir: impl AsRef<Path>,
    opts: &FlashNextLoadOptions,
) -> Result<LoadedModel, EngineError> {
    let (t0, hf_dir) = (Instant::now(), hf_dir.as_ref());
    let manifest = inspect_hf_dir(hf_dir)?;
    let loader = SafetensorsLoader::open(hf_dir)?;
    let mut cfg = manifest.config;
    cfg.validate()?;
    cfg.normalize_active_vocab();

    let (nl, h, num_e, inter) = (
        cfg.num_hidden_layers as usize,
        cfg.hidden_size as usize,
        cfg.num_experts as usize,
        cfg.moe_intermediate_size as usize,
    );
    let max_ctx = opts
        .max_ctx
        .min(cfg.max_position_embeddings as usize)
        .max(1);
    let prefill_chunk_m = opts.prefill_chunk_m.clamp(1, PREFILL_CHUNK_M);
    let max_batch_size = opts.max_batch_size.clamp(1, MAX_FLASH_NEXT_BATCH_SIZE);

    let (gu_dt, dn_dt) = (manifest.gu_dtype, manifest.dn_dtype);
    let lm_q = WeightQuant::from_tensor_dtype(manifest.lm_head_dtype)?;
    let (gu_q, dn_q) = (
        ExpertQuant::from_tensor_dtype(gu_dt)?,
        ExpertQuant::from_tensor_dtype(dn_dt)?,
    );
    let nvfp4 = (gu_q == ExpertQuant::Nvfp4G16, dn_q == ExpertQuant::Nvfp4G16);
    let (gu_qw_u32, gu_sc_bytes) = (
        gu_q.qweight_u32_count(2 * inter, h),
        gu_q.scale_bytes(2 * inter, h),
    );
    let (dn_qw_u32, dn_sc_bytes) = (dn_q.qweight_u32_count(h, inter), dn_q.scale_bytes(h, inter));
    let lens = ExpertByteLens {
        gu_qw: gu_qw_u32 * 4,
        gu_sc: gu_sc_bytes,
        dn_qw: dn_qw_u32 * 4,
        dn_sc: dn_sc_bytes,
    };
    let (has_dhc, dhc_q, dhc_lr, dhc_upk) = match manifest.layer_dhc.first().copied().flatten() {
        Some(dm) => (
            true,
            WeightQuant::from_tensor_dtype(dm.dtype)?,
            dm.lowrank,
            dm.up_k_pad,
        ),
        None => (false, WeightQuant::W4A16G128, 0, 0),
    };
    let (ple_mode, ple_q, ple_ck) = match manifest.ple_meta.as_ref() {
        Some(pm) => (
            true,
            WeightQuant::from_tensor_dtype(pm.proj_dtype)?,
            pm.conv_k,
        ),
        None => (false, WeightQuant::W4A16G128, 4),
    };

    let ctx = L0Context::new()?;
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
            gu_dtype: gu_dt,
            dn_dtype: dn_dt,
            has_dynamic_hc: has_dhc,
            dhc_quant: dhc_q,
            dhc_lowrank: dhc_lr,
            dhc_up_k_pad: dhc_upk,
            ple_mode,
            ple_proj_quant: ple_q,
            host_sparse_kv: max_ctx > host_sparse_kv_vram_cap_for_layers(num_qsa),
            effective_vram_cap_bytes: vram_cap_bytes as usize,
        };
        estimate_vram_budget_slots(&cfg, &bp, max_batch_size)?.recommended_hot_cap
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
        plan_nonuniform_hot_caps(&cfg, hot_cap, opts.nonuniform_slots, persisted_counts)?;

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

    let mut runtime = L0Runtime::new(ctx.clone());
    let units = [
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
    let catalog = KernelCatalog::load_units_from_dir(&ctx, &opts.kernels_dir, &units)?;

    // Pass 1: reserve weight_arena + state_arena (metadata-only, zero weight reads)
    let mut weight_arena = DeviceArena::for_device(&ctx);
    let fn_b = if manifest.final_dhc.is_some() {
        16 * h
    } else {
        4 * h
    };
    let (h_fn, h_mean_hc) = (weight_arena.reserve(fn_b)?, weight_arena.reserve(16)?);
    let avoc = cfg.active_lm_head_vocab as usize;
    let h_lm = LinearAlloc::reserve(&mut weight_arena, lm_q, avoc, h)?;
    let h_final_dhc = manifest
        .final_dhc
        .map(|dm| reserve_dhc(&mut weight_arena, dm, h))
        .transpose()?;
    let ple_allocs = ple_mode
        .then(|| reserve_ple_table(&mut weight_arena, h, ple_ck, ple_q))
        .transpose()?;
    let lr = reserve_all_layers(
        &mut weight_arena,
        &manifest,
        &loader,
        &layer_hot_caps,
        lens,
        nvfp4,
    )?;
    weight_arena.materialize(&ctx)?;
    let weight_vram_bytes = weight_arena.total_allocated_bytes() as u64;

    let gdn_conv_b = 4 * (cfg.gdn_qkv_dim() as usize) * 2;
    let gdn_rec_b = (cfg.gdn_num_v_heads as usize) * (cfg.gdn_head_dim as usize).pow(2) * 4;
    let comp = cfg.qsa_compress as usize;
    let max_blk = if comp > 0 {
        max_ctx.div_ceil(comp).max(1)
    } else {
        1
    };
    let gb = (gdn_conv_b, gdn_rec_b);
    let (mut state_arena, [mut s_gc, mut s_gr, mut s_ph], mut s_kidx) =
        alloc_state_arena(&ctx, &cfg, max_batch_size, num_gdn, gb, max_blk, ple_mode)?;

    // Pass 2: stream global tensors + per-layer weights + hot experts directly from HF shards
    let list = runtime.compute()?;
    let root = manifest
        .layer_prefix
        .strip_suffix("layers.")
        .unwrap_or("model.");
    let final_norm_key = if h_final_dhc.is_some() {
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
    let exp_b = lens.gu_qw + lens.gu_sc + lens.dn_qw + lens.dn_sc;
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
    let cold_spill =
        (host_plan.cold_backing == ColdExpertBacking::TmpFileMmap).then_some(spill_dir.as_path());
    let u_ctx = LayerUploadCtx {
        manifest: &manifest,
        ctx: &ctx,
        lr: &lr,
        kidx: &s_kidx[0],
        caps: &layer_hot_caps,
        lens,
        gdn: (s_gc[0], gdn_conv_b, s_gr[0], gdn_rec_b),
        persisted_hot_order: persisted_hot_order.as_ref(),
        cold_spill,
    };
    let (ple_hist0, extra_ple_hist) = (s_ph[0], s_ph.split_off(1));
    let (final_norm, lm_head, mean_hc_weights, final_dhc, embed_tokens_f16, uploaded, ple) =
        with_upload_ring(&ctx, list, |ring, list| {
            let (fn_s, lm_w, mh_s, fdhc) = {
                let fp8 = manifest.fp8_block_size;
                let mut up = ArenaUploader {
                    arena: &mut weight_arena,
                    list,
                    ring,
                    loader: &loader,
                    fp8,
                    prefix: "",
                };
                let fn_s = up.norm(&final_norm_key, true, h_fn)?;
                let lm_w = up.linear_dt(h_lm, &lm_prefix, manifest.lm_head_dtype)?;
                let mh_s = up.f32s(h_mean_hc, &[0.25f32; 4])?;
                let fdhc = match h_final_dhc.as_ref() {
                    Some(da) => up.dhc(&format!("{root}hyper_connection_mixer"), da, fn_s, h)?,
                    None => DynamicHcDeviceWeights::default(),
                };
                (fn_s, lm_w, mh_s, fdhc)
            };
            let emb = load_tensor_f16_bytes(&loader, &format!("{root}embed_tokens.weight"))?.1;
            let up_l = upload_all_layers(
                &loader,
                &u_ctx,
                &mut weight_arena,
                list,
                ring,
                &mut residency,
            )?;
            let ple = if let (Some(pa), Some(ref hf_ple)) = (ple_allocs, &manifest.ple_meta) {
                let mut up = ArenaUploader {
                    arena: &mut weight_arena,
                    list,
                    ring,
                    loader: &loader,
                    fp8: (0, 0),
                    prefix: "",
                };
                let (lp, plan) = (manifest.layer_prefix.as_str(), (opts.ple_quant, host_plan));
                let st = upload_ple_table(&mut up, &cfg, lp, hf_ple, plan, pa, ple_hist0)?;
                PleBackend::Real {
                    state: Box::new(st),
                    extra_conv_hist: extra_ple_hist,
                }
            } else {
                PleBackend::None
            };
            Ok((fn_s, lm_w, mh_s, fdhc, emb, up_l, ple))
        })?;
    let nvfp4_seq = uploaded
        .need_nvfp4_seq
        .then(|| DenseNvfp4SeqBuf::allocate(&ctx, list, PREFILL_CHUNK_M.max(MAX_VERIFY_M)))
        .transpose()?;

    let kv = alloc_kv_buffers(&cfg, num_qsa, &ctx, list, max_ctx, &spill_dir, opts)?;
    let kv_b: usize = kv
        .kv_layers
        .iter()
        .map(|l| l.k_pages.len() + l.v_pages.len() + l.k_scales.len() + l.v_scales.len())
        .sum();
    let ept_b: usize = kv.extra_kv_page_tables.iter().map(DeviceBuffer::len).sum();
    let bs_b = kv.batch_scratch.as_ref().map_or(0, |b| {
        b.d_batch_routed_pack.len() + b.d_dev_hot_batch_meta.len()
    });
    let state_kv_vram_bytes =
        (state_arena.total_allocated_bytes() + kv_b + kv.d_kv_page_table.len() + ept_b + bs_b)
            as u64;
    let pcie_miss_cap = if layer_hot_caps.iter().all(|&c| (c as usize) >= num_e) {
        0
    } else {
        opts.pcie_miss_cap
    };
    let dims = (max_ctx, max_batch_size, dhc_lr, dhc_upk, pcie_miss_cap);
    let ep = [lens.gu_qw, lens.gu_sc, lens.dn_qw, lens.dn_sc];
    let fl = (uploaded.need_qkv_planar, nvfp4.0, nvfp4.1);
    let (workspace_arena, ws) = alloc_workspace(&cfg, &ctx, list, dims, ep, fl)?;
    let workspace_vram_bytes = workspace_arena.total_allocated_bytes() as u64;

    let mut d_slot_table = DeviceBuffer::alloc_aligned(&ctx, (nl * num_e * 2).max(64))?;
    let mut h_slot_table = vec![-1i16; nl * num_e];
    for (l, row) in h_slot_table.chunks_exact_mut(num_e).enumerate() {
        for (e, dst) in row.iter_mut().enumerate() {
            *dst = residency.slot_of(l as u32, e as u32)?;
        }
    }
    let st_b: &[u8] = bytemuck::cast_slice(&h_slot_table);
    let mut st_stage = PinnedHostBuffer::alloc_aligned(&ctx, st_b.len().max(64))?;
    st_stage.write_bytes(st_b)?;
    list.copy_h2d(&mut d_slot_table, &st_stage, st_b.len(), None, NO_WAIT)?;
    state_arena.for_each_slab_mut(|slab| list.fill_zero_at(slab, 0, slab.len(), None, NO_WAIT))?;
    list.synchronize()?;

    let cpu_threads = opts.cpu_threads;
    let cpu_engine = std::thread::spawn(move || CpuMoeEngine::new(cpu_threads))
        .join()
        .map_err(|_| EngineError::Runtime("cpu moe engine init panicked".into()))?;
    let pool = EventPool::new(&ctx, 12)?;
    let ev = || pool.create_event();
    let ple_row_b = manifest
        .ple_meta
        .as_ref()
        .and_then(|pm| {
            pm.shards
                .first()
                .map(|s| s.dtype.row_bytes(pm.ple_dim) as u64)
        })
        .unwrap_or(0);
    let gdn_rw_b = (s_gc[0].alloc.size + s_gr[0].alloc.size) as u64;
    let (qm, vcap, eb64) = (KvQuantMode::Q8_0, kv.vram_cap_tokens, exp_b as u64);
    let step_bytes = PrecomputedStepBytes::compute(
        &cfg,
        qm,
        weight_vram_bytes,
        gdn_rw_b,
        vcap,
        &layer_hot_caps,
        eb64,
        ple_row_b,
    );
    let last_hot_order_save_routed = residency.lifetime_total_routed();
    let pin = |n| PinnedHostBuffer::alloc_aligned(&ctx, n);
    let model_name = hf_dir
        .file_name()
        .map_or_else(|| "xedeek".into(), |s| s.to_string_lossy().into_owned());
    let (extra_gdn_conv_all, extra_gdn_rec_all, extra_qsa_k_idx) =
        (s_gc.split_off(1), s_gr.split_off(1), s_kidx.split_off(1));
    let (msz, psz) = (SIZEOF_PREFILL_MOE_META, SIZEOF_PREFILL_ROUTED_PACK);

    Ok(LoadedModel {
        model_name,
        config: cfg,
        runtime,
        catalog,
        cpu_engine,
        embed_tokens_f16,
        model_dir: hf_dir.to_path_buf(),
        hf_fingerprint: manifest.fingerprint,
        gu_quant: gu_q,
        dn_quant: dn_q,
        gu_qw_u32,
        gu_sc_bytes,
        dn_qw_u32,
        dn_sc_bytes,
        layer_experts_gu_gs: uploaded.gu_gs,
        layer_experts_dn_gs: uploaded.dn_gs,
        nvfp4_seq,
        max_ctx,
        qsa_vram_cap_tokens: vcap,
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
        layers: uploaded.layers.into(),
        host_layers: uploaded.host_layers,
        residency,
        d_slot_table,
        h_slot_table,
        kv_layers: kv.kv_layers,
        d_kv_page_table: kv.d_kv_page_table,
        kv_quant: qm,
        kv_alloc: kv.kv_alloc,
        host_sparse_kv: kv.host_sparse_kv,
        gdn_conv_all: s_gc[0],
        gdn_rec_all: s_gr[0],
        gdn_rec_alt: None,
        gdn_rec_swapped: false,
        num_gdn_layers: num_gdn,
        ple,
        ws,
        d_prefill_routed_pack: DeviceBuffer::alloc_aligned(&ctx, psz)?,
        d_prefill_moe_meta: DeviceBuffer::alloc_aligned(&ctx, msz)?,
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
        tok_hist: [0, 0],
        prefill_chunk_m,
        pcie_miss_cap,
        enable_eplb: opts.enable_eplb,
        moe_scratch: PrefillMoeScratch::new(num_e),
        lbl_ws: None,
        step_bytes,
        step_tracker: EngineStepTracker::default(),
        hot_order_path,
        last_hot_order_save_routed,
        max_batch_size,
        kv_pool: kv.kv_pool,
        extra_kv_page_tables: kv.extra_kv_page_tables,
        extra_host_sparse_kv: kv.extra_host_sparse_kv,
        extra_gdn_conv_all,
        extra_gdn_rec_all,
        gdn_conv_layer_bytes: gdn_conv_b,
        gdn_rec_layer_bytes: gdn_rec_b,
        extra_qsa_k_idx,
        extra_tok_hist: vec![[0, 0]; max_batch_size.saturating_sub(1)],
        batch_scratch: kv.batch_scratch,
        active_multimodal: None,
        load_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

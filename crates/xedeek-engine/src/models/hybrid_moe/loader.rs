//! Direct [`CheckpointSource`] (HuggingFace Safetensors & GGUF) 2-pass Sparse MoE loader
//! for [`HybridMoeState`].

use std::path::{Path, PathBuf};
use std::time::Instant;

use xedeek_core::{model_registry::WeightPrecision, ModelConfig, TensorDType};
use xedeek_hf::{inspect_model_path, CheckpointSource};
use xedeek_l0::{DeviceArena, KernelCatalog, KernelUnit, L0Context, L0Runtime, PinnedHostBuffer};

use crate::arena_upload::run_two_pass;
use crate::causal_target::{AuxCaptureBuf, DevSlice, ExpertByteLens, ExpertQuant, MAX_VERIFY_M};
use crate::flash_next::prep::budget::PREFILL_CHUNK_M;
use crate::hybrid_moe::hot_order::{
    hot_order_cache_path, seed_layer_hot_order, try_load_persisted_hot_order,
};
use crate::hybrid_moe::types::{
    resolve_vram_budget, HybridMoeLayerWeights, HybridMoeOptions, MAX_HYBRID_MOE_BATCH_SIZE,
};
use crate::hybrid_moe::workspace::HybridMoeWorkspace;
use crate::kv::paged::{PagedKvConfig, PagedKvDevice};
use crate::lm_head::LmHeadDevice;
use crate::models::hybrid_moe_exec::{
    upload_initial_hot_experts, HotExpertSlices, HybridMoeExec, HybridMoeExecConfig,
    OwnedExpertStore, OwnedLayerExperts,
};
use crate::models::loader::{embed_and_lm_keys, load_embed_and_lm_head, QkvWeight};
use crate::models::nvme_cache::{NvmeStateCache, NVME_STAGE_CAP_BYTES};
use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker};
use crate::EngineError;

/// Owned runtime state for [`super::HybridMoeTarget`].
pub(crate) struct HybridMoeState {
    pub(crate) model_name: String,
    pub(crate) cfg: ModelConfig,
    pub(crate) runtime: L0Runtime,
    pub(crate) catalog: KernelCatalog,
    pub(crate) embed_tokens_f16: Vec<u8>,
    pub(crate) max_ctx: usize,
    pub(crate) max_chunk_m: usize,
    pub(crate) vram_cap_bytes: u64,
    pub(crate) weight_arena: DeviceArena,
    pub(crate) weight_vram_bytes: u64,
    pub(crate) d_final_norm: DevSlice,
    pub(crate) layers: Vec<HybridMoeLayerWeights>,
    pub(crate) kv: PagedKvDevice,
    pub(crate) nvme_cache: NvmeStateCache,
    pub(crate) nvme_stage: Option<PinnedHostBuffer>,
    pub(crate) lm_head: LmHeadDevice,
    pub(crate) aux: AuxCaptureBuf,
    pub(crate) ws: HybridMoeWorkspace,
    pub(crate) moe_exec: HybridMoeExec,
    pub(crate) moe_top_p: f32,
    pub(crate) moe_min_k: i32,
    pub(crate) total_layer_tokens: u64,
    pub(crate) hot_order_path: Option<PathBuf>,
    pub(crate) last_verify_pos_start: usize,
    pub(crate) last_verify_m: usize,
    pub(crate) load_ms: f64,
}

/// Loads a Sparse MoE HuggingFace Safetensors directory onto Arc A770 + Zen 4 CPU.
pub(crate) fn load_state(
    hf_dir: impl AsRef<Path>,
    opts: &HybridMoeOptions,
) -> Result<HybridMoeState, EngineError> {
    let t0 = Instant::now();
    let hf_dir = hf_dir.as_ref();
    if opts.max_ctx == 0 || opts.max_chunk_m == 0 || !(0.0..=1.0).contains(&opts.moe_top_p) {
        return Err(EngineError::Runtime(
            "invalid HybridMoeOptions bounds".into(),
        ));
    }
    xedeek_hf::precision::validate_precision(
        xedeek_core::ModelFamily::HybridMoe,
        opts.weight_precision,
    )?;
    let mut manifest = inspect_model_path(hf_dir)?;
    let source = CheckpointSource::open(hf_dir)?;
    let mut cfg = manifest.config;
    cfg.validate()?;
    if cfg.family != xedeek_core::ModelFamily::HybridMoe || cfg.head_dim != 128 {
        return Err(EngineError::Runtime(
            "HybridMoeTarget requires non-looped dense-attn Sparse MoE (head_dim=128)".into(),
        ));
    }
    if cfg.partial_rotary_dim != 0 && cfg.partial_rotary_dim != 128 {
        return Err(EngineError::Runtime(format!(
            "HybridMoeTarget requires full rotary head_dim=128, got partial_rotary_dim={}",
            cfg.partial_rotary_dim
        )));
    }
    cfg.normalize_active_vocab();

    let layer_prefix = &manifest.layer_prefix;
    let fp8_block = manifest.fp8_block_size;
    let has_qk_norm = source.has(&format!("{layer_prefix}0.self_attn.q_norm.weight"))
        && source.has(&format!("{layer_prefix}0.self_attn.k_norm.weight"));
    cfg.has_qk_norm = has_qk_norm;

    let (n_layers, hidden, num_experts, inter) = (
        cfg.num_hidden_layers as usize,
        cfg.hidden_size as usize,
        cfg.num_experts as usize,
        cfg.moe_intermediate_size as usize,
    );
    let (q_dim, qkv_dim, head_dim) = (
        cfg.q_dim() as usize,
        cfg.qkv_dim() as usize,
        cfg.head_dim as usize,
    );
    let max_ctx = opts.max_ctx.clamp(1, cfg.max_position_embeddings as usize);
    let max_chunk_m = opts.max_chunk_m.clamp(1, PREFILL_CHUNK_M);

    let (attn, head) = xedeek_hf::precision::dense_targets(opts.weight_precision);
    if let Some(loader) = source.as_safetensors() {
        if opts.weight_precision == WeightPrecision::Native {
            xedeek_hf::require_packed_experts(loader, layer_prefix, n_layers, num_experts)?;
        }
        let (embed, lm) = embed_and_lm_keys(loader, &cfg)?;
        let lm_prefix = lm.unwrap_or(embed).trim_end_matches(".weight");
        manifest.lm_head_dtype = source.probe_linear_dtype(lm_prefix, head)?;
    }

    let (gu_dt, dn_dt) = source.probe_expert_dtypes(layer_prefix, 0, manifest.moe_quant)?;
    let gu_quant = ExpertQuant::from_tensor_dtype(gu_dt)?;
    let dn_quant = ExpertQuant::from_tensor_dtype(dn_dt)?;
    let lens = ExpertByteLens::compute(gu_quant, dn_quant, hidden, inter);
    let expert_gs_bytes = usize::from(gu_quant == ExpertQuant::Nvfp4G16) * 8
        + usize::from(dn_quant == ExpertQuant::Nvfp4G16) * 4;
    let expert_bytes = lens.total_bytes();

    // Probe exact per-layer projection dtypes + optional QKV/router bias + padded `lm_head` rows
    // up-front so `resolve_vram_budget` never over-allocates `hot_cap` on `native` FP16 or GGUFs.
    let lm_rows = if source.is_gguf() {
        (cfg.vocab_size as usize).next_multiple_of(64)
    } else {
        cfg.vocab_size as usize
    };
    let mut layer_proj_dtypes = Vec::with_capacity(n_layers);
    let mut extra_bias_bytes = 0usize;
    let mut need_w4_g32 = manifest.lm_head_dtype == TensorDType::W4A16G32Asym;
    for l in 0..n_layers {
        let lp = format!("{layer_prefix}{l}");
        let (qp, kp, vp) = (
            format!("{lp}.self_attn.q_proj"),
            format!("{lp}.self_attn.k_proj"),
            format!("{lp}.self_attn.v_proj"),
        );
        let qkv_dt = source.probe_qkv_dtype(&qp, &kp, &vp, attn)?;
        let o_dt = source.probe_linear_dtype(&format!("{lp}.self_attn.o_proj"), attn)?;
        need_w4_g32 |= qkv_dt == TensorDType::W4A16G32Asym || o_dt == TensorDType::W4A16G32Asym;
        let has_qkv_bias = source.has(&format!("{qp}.bias"))
            || source.has(&format!("{kp}.bias"))
            || source.has(&format!("{vp}.bias"));
        let has_router_bias = source.has(&format!("{lp}.mlp.gate.bias"));
        extra_bias_bytes += usize::from(has_qkv_bias) * qkv_dim * 2
            + usize::from(has_router_bias) * num_experts * 4;
        layer_proj_dtypes.push((qkv_dt, o_dt));
    }
    let projections =
        super::types::projection_bytes(&cfg, lm_rows, manifest.lm_head_dtype, layer_proj_dtypes)?
            + extra_bias_bytes;

    let ctx = L0Context::new()?;
    let budget = resolve_vram_budget(
        &cfg,
        opts,
        projections,
        expert_bytes + expert_gs_bytes,
        max_ctx,
        ctx.device_info().total_vram_bytes,
    )?;
    let (vram_cap_bytes, hot_cap, shared_kv_pages) = (
        budget.vram_cap_bytes,
        budget.hot_cap,
        budget.shared_kv_pages,
    );
    let fingerprint = format!("{}|weights={}", manifest.fingerprint, opts.weight_precision);
    let hot_order_path = opts
        .kv_cache_dir
        .as_deref()
        .filter(|_| hot_cap < num_experts)
        .map(|d| hot_order_cache_path(d, &fingerprint));
    let persisted = hot_order_path
        .as_deref()
        .and_then(|p| try_load_persisted_hot_order(p, n_layers, num_experts));

    let mut residency = ExpertResidencyTracker::new(ExpertResidencyConfig {
        num_layers: cfg.num_hidden_layers,
        num_experts: cfg.num_experts,
        hot_capacity: hot_cap as u32,
        halve_interval: 384,
        rebalance_interval: 6,
        cooldown_steps: 16,
        max_swaps_per_rebalance: 1,
        hysteresis_ratio: 1.5,
        min_freq_margin: 5,
        ..Default::default()
    })?;
    if let Some(counts) = persisted.as_ref().and_then(|p| p.counts_by_eid.as_deref()) {
        residency.seed_lifetime_counts(counts, 10_000_000);
    }

    let mut units = vec![
        KernelUnit::HcQsaPle,
        KernelUnit::W4a16Gemv,
        KernelUnit::MoeW4a16,
        KernelUnit::NormsRope,
        KernelUnit::EmbedSample,
        KernelUnit::FlashAttn,
        KernelUnit::Nvfp4,
    ];
    if need_w4_g32 {
        units.push(KernelUnit::W4a16G32Asym);
    }
    if gu_quant == ExpertQuant::W4A16G32Asym || dn_quant == ExpertQuant::W4A16G32Asym {
        units.push(KernelUnit::MoeW4a16G32Asym);
    }
    if gu_quant == ExpertQuant::W3A16G64 || dn_quant == ExpertQuant::W3A16G64 {
        units.push(KernelUnit::MoeW3a16);
    }
    if matches!(manifest.lm_head_dtype, TensorDType::F16 | TensorDType::Q8_0)
        || opts.max_batch_size > 1
    {
        units.push(KernelUnit::Dflash2);
    }

    let mut runtime = L0Runtime::new(ctx.clone());
    let catalog = KernelCatalog::load_units_from_dir(&ctx, &opts.kernels_dir, &units)?;

    let list = runtime.compute()?;
    let final_norm_key = source
        .find_first(&["model.norm.weight", "model.language_model.norm.weight"])
        .ok_or_else(|| EngineError::Runtime("missing model.norm.weight in MoE checkpoint".into()))?
        .to_owned();
    let identity_order: Vec<u32> = (0..num_experts as u32).collect();
    let keep_cold_on_host = hot_cap < num_experts;
    let has_hot = hot_cap > 0;
    let mut host_layers = Vec::with_capacity(n_layers);

    let tp = run_two_pass(
        &ctx,
        list,
        DeviceArena::for_device(&ctx),
        Some(&source),
        fp8_block,
        |p| {
            let d_fn = p.norm(&final_norm_key, false, hidden)?;
            let mut layers = Vec::with_capacity(n_layers);
            for l in 0..n_layers {
                let lp = format!("{layer_prefix}{l}");
                let attn_norm = p.norm(&format!("{lp}.input_layernorm.weight"), false, hidden)?;
                let qkv = QkvWeight::load_pass(p, &lp, qkv_dim, hidden, attn)?;
                let q_norm = p.norm_if(
                    has_qk_norm,
                    &format!("{lp}.self_attn.q_norm.weight"),
                    false,
                    head_dim,
                )?;
                let k_norm = p.norm_if(
                    has_qk_norm,
                    &format!("{lp}.self_attn.k_norm.weight"),
                    false,
                    head_dim,
                )?;
                let o_proj =
                    p.linear_probed(&format!("{lp}.self_attn.o_proj"), attn, hidden, q_dim)?;
                let mlp_norm = p.norm(
                    &format!("{lp}.post_attention_layernorm.weight"),
                    false,
                    hidden,
                )?;
                let (router_w, rw_f16) =
                    p.f16_and_keep(&format!("{lp}.mlp.gate.weight"), num_experts * hidden)?;
                let (router_bias, rb_vals) = p.f32_and_keep_if(
                    source.has(&format!("{lp}.mlp.gate.bias")),
                    &format!("{lp}.mlp.gate.bias"),
                    num_experts,
                )?;
                let hot = HotExpertSlices {
                    gu_qw: p.alloc_slice(if has_hot { hot_cap * lens.gu_qw } else { 0 })?,
                    gu_sc: p.alloc_slice(if has_hot { hot_cap * lens.gu_sc } else { 0 })?,
                    dn_qw: p.alloc_slice(if has_hot { hot_cap * lens.dn_qw } else { 0 })?,
                    dn_sc: p.alloc_slice(if has_hot { hot_cap * lens.dn_sc } else { 0 })?,
                    gu_gs: p.alloc_slice(if has_hot && gu_quant == ExpertQuant::Nvfp4G16 {
                        hot_cap * 8
                    } else {
                        0
                    })?,
                    dn_gs: p.alloc_slice(if has_hot && dn_quant == ExpertQuant::Nvfp4G16 {
                        hot_cap * 4
                    } else {
                        0
                    })?,
                };
                if p.is_upload() {
                    if hot_cap == num_experts {
                        residency.init_hot_order(l as u32, &identity_order)?;
                    } else {
                        seed_layer_hot_order(
                            &mut residency,
                            l,
                            num_experts,
                            hidden,
                            &rw_f16,
                            rb_vals.as_deref(),
                            persisted.as_ref(),
                        )?;
                    }
                    drop((rw_f16, rb_vals));
                    let (gu_bank, dn_bank) = source.load_moe_experts_layer(
                        layer_prefix,
                        l,
                        num_experts,
                        inter,
                        hidden,
                        manifest.moe_quant,
                        fp8_block,
                    )?;
                    if hot_cap > 0 {
                        let owners = residency.slot_owner(l as u32)?;
                        p.upload_with(|arena, list, ring| {
                            upload_initial_hot_experts(
                                arena,
                                list,
                                ring,
                                hot,
                                &owners[..hot_cap],
                                &gu_bank,
                                &dn_bank,
                                lens,
                            )
                        })?;
                    }
                    host_layers.push(if keep_cold_on_host {
                        OwnedLayerExperts::from_banks(gu_bank, dn_bank)
                    } else {
                        OwnedLayerExperts::default()
                    });
                }
                layers.push(HybridMoeLayerWeights {
                    attn_norm,
                    qkv,
                    q_norm,
                    k_norm,
                    o_proj,
                    mlp_norm,
                    router_w,
                    router_bias,
                    hot,
                });
            }
            Ok((d_fn, layers))
        },
    )?;
    let (weight_arena, (d_final_norm, layers), need_qkv_planar) =
        (tp.arena, tp.value, tp.need_qkv_planar);
    let weight_vram_bytes = weight_arena.total_allocated_bytes() as u64;

    let mut h_slot_table = vec![-1i16; n_layers * num_experts];
    for (l, row) in h_slot_table.chunks_exact_mut(num_experts).enumerate() {
        for (e, dst) in row.iter_mut().enumerate() {
            *dst = residency.slot_of(l as u32, e as u32)?;
        }
    }

    let max_slots = opts.max_batch_size.clamp(1, MAX_HYBRID_MOE_BATCH_SIZE);
    let kv = PagedKvDevice::new_with_shared_pool(
        &ctx,
        PagedKvConfig::from_qwen3_config(&cfg, max_ctx, opts.kv_quant)?,
        max_slots,
        shared_kv_pages,
    )?;
    let fp = format!(
        "hybrid-moe|fp={}|paged-kv-v2={:?}|ctx={max_ctx}|l={}|h={}",
        fingerprint, opts.kv_quant, cfg.num_hidden_layers, cfg.hidden_size
    );
    let (nvme_cache, nvme_stage) = NvmeStateCache::open_staged(
        (
            opts.kv_cache_dir.as_deref(),
            opts.kv_cache_disk_gb,
            opts.kv_cache_ttl_hours,
        ),
        fp,
        &ctx,
        kv.bytes_per_page().max(NVME_STAGE_CAP_BYTES),
    )?;
    let (embed_tokens_f16, lm_head) =
        load_embed_and_lm_head(&source, &ctx, list, &manifest, &cfg, MAX_VERIFY_M)?;
    if tp.need_f16_dense || lm_head.dtype() == TensorDType::F16 {
        catalog.hot_kernel(xedeek_l0::HotKernel::DenseF16)?;
    }
    let ws = HybridMoeWorkspace::allocate(&ctx, list, &cfg, max_ctx, max_chunk_m, need_qkv_planar)?;
    let moe_exec = HybridMoeExec::new(
        &ctx,
        list,
        HybridMoeExecConfig {
            num_moe_layers: n_layers,
            num_experts,
            hot_cap,
            top_k: cfg.num_experts_per_tok as usize,
            hidden,
            inter,
            max_chunk_m,
            gu_quant,
            dn_quant,
            swiglu_gate_cap: cfg.swiglu_gate_cap,
            swiglu_up_cap: cfg.swiglu_up_cap,
            enable_eplb: opts.enable_eplb,
            use_dynamic_keff: true,
            dn_split_k: 1,
            enable_verify_batch: true,
        },
        residency,
        OwnedExpertStore::new(host_layers, lens),
        opts.cpu_threads,
        h_slot_table,
    )?;

    let model_name = hf_dir.file_name().map_or_else(
        || "qwen3-30b-a3b".into(),
        |s| s.to_string_lossy().into_owned(),
    );

    Ok(HybridMoeState {
        model_name,
        cfg,
        runtime,
        catalog,
        embed_tokens_f16,
        max_ctx,
        max_chunk_m,
        vram_cap_bytes,
        weight_arena,
        weight_vram_bytes,
        d_final_norm,
        layers,
        kv,
        nvme_cache,
        nvme_stage,
        lm_head,
        aux: AuxCaptureBuf::new(),
        ws,
        moe_exec,
        moe_top_p: opts.moe_top_p,
        moe_min_k: opts.moe_min_k as i32,
        total_layer_tokens: 0,
        hot_order_path,
        last_verify_pos_start: 0,
        last_verify_m: 0,
        load_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

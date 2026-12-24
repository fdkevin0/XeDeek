//! Direct [`CheckpointSource`] (HuggingFace Safetensors & GGUF) 2-pass Sparse MoE loader
//! for [`HybridMoeState`].

use std::path::{Path, PathBuf};
use std::time::Instant;

use xedeek_core::{model_registry::WeightPrecision, ModelConfig, TensorDType};
use xedeek_hf::{inspect_model_path, CheckpointSource, HfDirManifest};
use xedeek_l0::{
    DeviceArena, ImmediateList, KernelCatalog, KernelUnit, L0Context, L0Runtime, PinnedHostBuffer,
};

use crate::arena_upload::{run_two_pass, WeightPass};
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
use crate::policy::hot_order::PersistedHotOrder;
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

fn probe_hybrid_moe_projections(
    source: &CheckpointSource,
    cfg: &ModelConfig,
    layer_prefix: &str,
    attn: TensorDType,
    lm_head_dtype: TensorDType,
) -> Result<(usize, bool), EngineError> {
    let n_layers = cfg.num_hidden_layers as usize;
    let qkv_dim = cfg.qkv_dim() as usize;
    let num_experts = cfg.num_experts as usize;
    let lm_rows = if source.is_gguf() {
        (cfg.vocab_size as usize).next_multiple_of(64)
    } else {
        cfg.vocab_size as usize
    };
    let mut layer_proj_dtypes = Vec::with_capacity(n_layers);
    let mut extra_bias_bytes = 0usize;
    let mut need_w4_g32 = lm_head_dtype == TensorDType::W4A16G32Asym;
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
        super::types::projection_bytes(cfg, lm_rows, lm_head_dtype, layer_proj_dtypes)?
            + extra_bias_bytes;
    Ok((projections, need_w4_g32))
}

fn select_hybrid_moe_kernels(
    gu_quant: ExpertQuant,
    dn_quant: ExpertQuant,
    lm_head_dtype: TensorDType,
    need_w4_g32: bool,
    max_batch_size: usize,
) -> Vec<KernelUnit> {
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
    if matches!(lm_head_dtype, TensorDType::F16 | TensorDType::Q8_0) || max_batch_size > 1 {
        units.push(KernelUnit::Dflash2);
    }
    units
}

struct HybridMoeLayerPassCtx<'a> {
    source: &'a CheckpointSource,
    manifest: &'a HfDirManifest,
    cfg: &'a ModelConfig,
    attn: TensorDType,
    gu_quant: ExpertQuant,
    dn_quant: ExpertQuant,
    lens: ExpertByteLens,
    hot_cap: usize,
    identity_order: &'a [u32],
    persisted: Option<&'a PersistedHotOrder>,
}

fn upload_hybrid_moe_layer_experts(
    p: &mut WeightPass<'_>,
    lc: &HybridMoeLayerPassCtx<'_>,
    l: usize,
    hot: &HotExpertSlices,
    router_host: (&[u8], Option<&[f32]>),
    residency: &mut ExpertResidencyTracker,
    host_layers: &mut Vec<OwnedLayerExperts>,
) -> Result<(), EngineError> {
    let (hidden, num_experts, inter) = (
        lc.cfg.hidden_size as usize,
        lc.cfg.num_experts as usize,
        lc.cfg.moe_intermediate_size as usize,
    );
    if lc.hot_cap == num_experts {
        residency.init_hot_order(l as u32, lc.identity_order)?;
    } else {
        seed_layer_hot_order(
            residency,
            l,
            num_experts,
            hidden,
            router_host.0,
            router_host.1,
            lc.persisted,
        )?;
    }
    let (gu_bank, dn_bank) = lc.source.load_moe_experts_layer(
        &lc.manifest.layer_prefix,
        l,
        num_experts,
        inter,
        hidden,
        lc.manifest.moe_quant,
        lc.manifest.fp8_block_size,
    )?;
    if lc.hot_cap > 0 {
        let owners = residency.slot_owner(l as u32)?;
        p.upload_with(|arena, list, ring| {
            upload_initial_hot_experts(
                arena,
                list,
                ring,
                hot,
                &owners[..lc.hot_cap],
                &gu_bank,
                &dn_bank,
                lc.lens,
            )
        })?;
    }
    host_layers.push(if lc.hot_cap < num_experts {
        OwnedLayerExperts::from_banks(gu_bank, dn_bank)
    } else {
        OwnedLayerExperts::default()
    });
    Ok(())
}

fn load_hybrid_moe_layer(
    p: &mut WeightPass<'_>,
    lc: &HybridMoeLayerPassCtx<'_>,
    l: usize,
    residency: &mut ExpertResidencyTracker,
    host_layers: &mut Vec<OwnedLayerExperts>,
) -> Result<HybridMoeLayerWeights, EngineError> {
    let (hidden, num_experts) = (lc.cfg.hidden_size as usize, lc.cfg.num_experts as usize);
    let (q_dim, qkv_dim, head_dim) = (
        lc.cfg.q_dim() as usize,
        lc.cfg.qkv_dim() as usize,
        lc.cfg.head_dim as usize,
    );
    let has_hot = lc.hot_cap > 0;
    let lp = format!("{}{l}", lc.manifest.layer_prefix);
    let attn_norm = p.norm(&format!("{lp}.input_layernorm.weight"), false, hidden)?;
    let qkv = QkvWeight::load_pass(p, &lp, qkv_dim, hidden, lc.attn)?;
    let q_norm = p.norm_if(
        lc.cfg.has_qk_norm,
        &format!("{lp}.self_attn.q_norm.weight"),
        false,
        head_dim,
    )?;
    let k_norm = p.norm_if(
        lc.cfg.has_qk_norm,
        &format!("{lp}.self_attn.k_norm.weight"),
        false,
        head_dim,
    )?;
    let o_proj = p.linear_probed(&format!("{lp}.self_attn.o_proj"), lc.attn, hidden, q_dim)?;
    let mlp_norm = p.norm(
        &format!("{lp}.post_attention_layernorm.weight"),
        false,
        hidden,
    )?;
    let (router_w, rw_f16) =
        p.f16_and_keep(&format!("{lp}.mlp.gate.weight"), num_experts * hidden)?;
    let (router_bias, rb_vals) = p.f32_and_keep_if(
        lc.source.has(&format!("{lp}.mlp.gate.bias")),
        &format!("{lp}.mlp.gate.bias"),
        num_experts,
    )?;
    let hot = HotExpertSlices {
        gu_qw: p.alloc_slice(if has_hot {
            lc.hot_cap * lc.lens.gu_qw
        } else {
            0
        })?,
        gu_sc: p.alloc_slice(if has_hot {
            lc.hot_cap * lc.lens.gu_sc
        } else {
            0
        })?,
        dn_qw: p.alloc_slice(if has_hot {
            lc.hot_cap * lc.lens.dn_qw
        } else {
            0
        })?,
        dn_sc: p.alloc_slice(if has_hot {
            lc.hot_cap * lc.lens.dn_sc
        } else {
            0
        })?,
        gu_gs: p.alloc_slice(if has_hot && lc.gu_quant == ExpertQuant::Nvfp4G16 {
            lc.hot_cap * 8
        } else {
            0
        })?,
        dn_gs: p.alloc_slice(if has_hot && lc.dn_quant == ExpertQuant::Nvfp4G16 {
            lc.hot_cap * 4
        } else {
            0
        })?,
    };
    if p.is_upload() {
        upload_hybrid_moe_layer_experts(
            p,
            lc,
            l,
            &hot,
            (&rw_f16, rb_vals.as_deref()),
            residency,
            host_layers,
        )?;
    }
    Ok(HybridMoeLayerWeights {
        attn_norm,
        qkv,
        q_norm,
        k_norm,
        o_proj,
        mlp_norm,
        router_w,
        router_bias,
        hot,
    })
}

struct HybridMoeRuntimeInit<'a> {
    ctx: &'a L0Context,
    catalog: &'a KernelCatalog,
    source: &'a CheckpointSource,
    manifest: &'a HfDirManifest,
    cfg: &'a ModelConfig,
    opts: &'a HybridMoeOptions,
    fingerprint: &'a str,
    max_ctx: usize,
    max_chunk_m: usize,
    shared_kv_pages: usize,
    hot_cap: usize,
    gu_quant: ExpertQuant,
    dn_quant: ExpertQuant,
    lens: ExpertByteLens,
    need_qkv_planar: bool,
    need_f16_dense: bool,
}

struct HybridMoeRuntimeParts {
    kv: PagedKvDevice,
    nvme_cache: NvmeStateCache,
    nvme_stage: Option<PinnedHostBuffer>,
    embed_tokens_f16: Vec<u8>,
    lm_head: LmHeadDevice,
    ws: HybridMoeWorkspace,
    moe_exec: HybridMoeExec,
}

fn init_hybrid_moe_runtime(
    init: &HybridMoeRuntimeInit<'_>,
    list: &mut ImmediateList,
    residency: ExpertResidencyTracker,
    host_layers: Vec<OwnedLayerExperts>,
) -> Result<HybridMoeRuntimeParts, EngineError> {
    let n_layers = init.cfg.num_hidden_layers as usize;
    let num_experts = init.cfg.num_experts as usize;
    let h_slot_table =
        crate::flash_next::moe_exec::populate_slot_table(&residency, n_layers, num_experts)?;
    let max_slots = init.opts.max_batch_size.clamp(1, MAX_HYBRID_MOE_BATCH_SIZE);
    let kv = PagedKvDevice::new_with_shared_pool(
        init.ctx,
        PagedKvConfig::from_qwen3_config(init.cfg, init.max_ctx, init.opts.kv_quant)?,
        max_slots,
        init.shared_kv_pages,
    )?;
    let fp = format!(
        "hybrid-moe|fp={}|paged-kv-v2={:?}|ctx={}|l={}|h={}",
        init.fingerprint,
        init.opts.kv_quant,
        init.max_ctx,
        init.cfg.num_hidden_layers,
        init.cfg.hidden_size
    );
    let (nvme_cache, nvme_stage) = NvmeStateCache::open_staged(
        (
            init.opts.kv_cache_dir.as_deref(),
            init.opts.kv_cache_disk_gb,
            init.opts.kv_cache_ttl_hours,
        ),
        fp,
        init.ctx,
        kv.bytes_per_page().max(NVME_STAGE_CAP_BYTES),
    )?;
    let (embed_tokens_f16, lm_head) = load_embed_and_lm_head(
        init.source,
        init.ctx,
        list,
        init.manifest,
        init.cfg,
        MAX_VERIFY_M,
    )?;
    if init.need_f16_dense || lm_head.dtype() == TensorDType::F16 {
        init.catalog.hot_kernel(xedeek_l0::HotKernel::DenseF16)?;
    }
    let ws = HybridMoeWorkspace::allocate(
        init.ctx,
        list,
        init.cfg,
        init.max_ctx,
        init.max_chunk_m,
        init.need_qkv_planar,
    )?;
    let moe_exec = HybridMoeExec::new(
        init.ctx,
        list,
        HybridMoeExecConfig {
            num_moe_layers: n_layers,
            num_experts,
            hot_cap: init.hot_cap,
            top_k: init.cfg.num_experts_per_tok as usize,
            hidden: init.cfg.hidden_size as usize,
            inter: init.cfg.moe_intermediate_size as usize,
            max_chunk_m: init.max_chunk_m,
            gu_quant: init.gu_quant,
            dn_quant: init.dn_quant,
            swiglu_gate_cap: init.cfg.swiglu_gate_cap,
            swiglu_up_cap: init.cfg.swiglu_up_cap,
            enable_eplb: init.opts.enable_eplb,
            use_dynamic_keff: true,
            dn_split_k: 1,
            enable_verify_batch: true,
        },
        residency,
        OwnedExpertStore::new(host_layers, init.lens),
        init.opts.cpu_threads,
        h_slot_table,
    )?;
    Ok(HybridMoeRuntimeParts {
        kv,
        nvme_cache,
        nvme_stage,
        embed_tokens_f16,
        lm_head,
        ws,
        moe_exec,
    })
}

fn validate_hybrid_moe_checkpoint(
    hf_dir: &Path,
    opts: &HybridMoeOptions,
) -> Result<(HfDirManifest, CheckpointSource, ModelConfig), EngineError> {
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
    cfg.has_qk_norm = source.has(&format!("{layer_prefix}0.self_attn.q_norm.weight"))
        && source.has(&format!("{layer_prefix}0.self_attn.k_norm.weight"));
    let (_, head) = xedeek_hf::precision::dense_targets(opts.weight_precision);
    if let Some(loader) = source.as_safetensors() {
        if opts.weight_precision == WeightPrecision::Native {
            xedeek_hf::require_packed_experts(
                loader,
                layer_prefix,
                cfg.num_hidden_layers as usize,
                cfg.num_experts as usize,
            )?;
        }
        let (embed, lm) = embed_and_lm_keys(loader, &cfg)?;
        let lm_prefix = lm.unwrap_or(embed).trim_end_matches(".weight");
        manifest.lm_head_dtype = source.probe_linear_dtype(lm_prefix, head)?;
    }
    Ok((manifest, source, cfg))
}

fn init_hybrid_moe_residency(
    cfg: &ModelConfig,
    opts: &HybridMoeOptions,
    fingerprint: &str,
    hot_cap: usize,
) -> Result<
    (
        Option<PathBuf>,
        Option<PersistedHotOrder>,
        ExpertResidencyTracker,
    ),
    EngineError,
> {
    let n_layers = cfg.num_hidden_layers as usize;
    let num_experts = cfg.num_experts as usize;
    let hot_order_path = opts
        .kv_cache_dir
        .as_deref()
        .filter(|_| hot_cap < num_experts)
        .map(|d| hot_order_cache_path(d, fingerprint));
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
    Ok((hot_order_path, persisted, residency))
}

struct UploadedHybridMoeWeights {
    arena: DeviceArena,
    d_final_norm: DevSlice,
    layers: Vec<HybridMoeLayerWeights>,
    host_layers: Vec<OwnedLayerExperts>,
    need_qkv_planar: bool,
    need_f16_dense: bool,
}

fn upload_hybrid_moe_weights(
    ctx: &L0Context,
    list: &mut ImmediateList,
    pass_ctx: &HybridMoeLayerPassCtx<'_>,
    residency: &mut ExpertResidencyTracker,
) -> Result<UploadedHybridMoeWeights, EngineError> {
    let n_layers = pass_ctx.cfg.num_hidden_layers as usize;
    let hidden = pass_ctx.cfg.hidden_size as usize;
    let final_norm_key = pass_ctx
        .source
        .find_first(&["model.norm.weight", "model.language_model.norm.weight"])
        .ok_or_else(|| EngineError::Runtime("missing model.norm.weight in MoE checkpoint".into()))?
        .to_owned();
    let mut host_layers = Vec::with_capacity(n_layers);
    let tp = run_two_pass(
        ctx,
        list,
        DeviceArena::for_device(ctx),
        Some(pass_ctx.source),
        pass_ctx.manifest.fp8_block_size,
        |p| {
            let d_fn = p.norm(&final_norm_key, false, hidden)?;
            let mut layers = Vec::with_capacity(n_layers);
            for l in 0..n_layers {
                layers.push(load_hybrid_moe_layer(
                    p,
                    pass_ctx,
                    l,
                    residency,
                    &mut host_layers,
                )?);
            }
            Ok((d_fn, layers))
        },
    )?;
    let (d_final_norm, layers) = tp.value;
    Ok(UploadedHybridMoeWeights {
        arena: tp.arena,
        d_final_norm,
        layers,
        host_layers,
        need_qkv_planar: tp.need_qkv_planar,
        need_f16_dense: tp.need_f16_dense,
    })
}

struct HybridMoeProbedLayout {
    attn: TensorDType,
    gu_quant: ExpertQuant,
    dn_quant: ExpertQuant,
    lens: ExpertByteLens,
    projections: usize,
    expert_total_bytes: usize,
    need_w4_g32: bool,
}

fn probe_hybrid_moe_layout(
    source: &CheckpointSource,
    manifest: &HfDirManifest,
    cfg: &ModelConfig,
    opts: &HybridMoeOptions,
) -> Result<HybridMoeProbedLayout, EngineError> {
    let (attn, _) = xedeek_hf::precision::dense_targets(opts.weight_precision);
    let (gu_dt, dn_dt) =
        source.probe_expert_dtypes(&manifest.layer_prefix, 0, manifest.moe_quant)?;
    let gu_quant = ExpertQuant::from_tensor_dtype(gu_dt)?;
    let dn_quant = ExpertQuant::from_tensor_dtype(dn_dt)?;
    let lens = ExpertByteLens::compute(
        gu_quant,
        dn_quant,
        cfg.hidden_size as usize,
        cfg.moe_intermediate_size as usize,
    );
    let expert_gs_bytes = usize::from(gu_quant == ExpertQuant::Nvfp4G16) * 8
        + usize::from(dn_quant == ExpertQuant::Nvfp4G16) * 4;
    let (projections, need_w4_g32) = probe_hybrid_moe_projections(
        source,
        cfg,
        &manifest.layer_prefix,
        attn,
        manifest.lm_head_dtype,
    )?;
    Ok(HybridMoeProbedLayout {
        attn,
        gu_quant,
        dn_quant,
        lens,
        projections,
        expert_total_bytes: lens.total_bytes() + expert_gs_bytes,
        need_w4_g32,
    })
}

/// Loads a Sparse MoE HuggingFace Safetensors directory onto Arc A770 + Zen 4 CPU.
pub(crate) fn load_state(
    hf_dir: impl AsRef<Path>,
    opts: &HybridMoeOptions,
) -> Result<HybridMoeState, EngineError> {
    let t0 = Instant::now();
    let hf_dir = hf_dir.as_ref();
    let (manifest, source, cfg) = validate_hybrid_moe_checkpoint(hf_dir, opts)?;

    let max_ctx = opts.max_ctx.clamp(1, cfg.max_position_embeddings as usize);
    let max_chunk_m = opts.max_chunk_m.clamp(1, PREFILL_CHUNK_M);
    let layout = probe_hybrid_moe_layout(&source, &manifest, &cfg, opts)?;

    let ctx = L0Context::new()?;
    let budget = resolve_vram_budget(
        &cfg,
        opts,
        layout.projections,
        layout.expert_total_bytes,
        max_ctx,
        ctx.device_info().total_vram_bytes,
    )?;
    let fingerprint = format!("{}|weights={}", manifest.fingerprint, opts.weight_precision);
    let (hot_order_path, persisted, mut residency) =
        init_hybrid_moe_residency(&cfg, opts, &fingerprint, budget.hot_cap)?;

    let units = select_hybrid_moe_kernels(
        layout.gu_quant,
        layout.dn_quant,
        manifest.lm_head_dtype,
        layout.need_w4_g32,
        opts.max_batch_size,
    );
    let mut runtime = L0Runtime::new(ctx.clone());
    let catalog = KernelCatalog::load_units_from_dir(&ctx, &opts.kernels_dir, &units)?;
    let list = runtime.compute()?;
    let identity_order: Vec<u32> = (0..cfg.num_experts).collect();
    let pass_ctx = HybridMoeLayerPassCtx {
        source: &source,
        manifest: &manifest,
        cfg: &cfg,
        attn: layout.attn,
        gu_quant: layout.gu_quant,
        dn_quant: layout.dn_quant,
        lens: layout.lens,
        hot_cap: budget.hot_cap,
        identity_order: &identity_order,
        persisted: persisted.as_ref(),
    };
    let uploaded = upload_hybrid_moe_weights(&ctx, list, &pass_ctx, &mut residency)?;
    let weight_vram_bytes = uploaded.arena.total_allocated_bytes() as u64;

    let parts = init_hybrid_moe_runtime(
        &HybridMoeRuntimeInit {
            ctx: &ctx,
            catalog: &catalog,
            source: &source,
            manifest: &manifest,
            cfg: &cfg,
            opts,
            fingerprint: &fingerprint,
            max_ctx,
            max_chunk_m,
            shared_kv_pages: budget.shared_kv_pages,
            hot_cap: budget.hot_cap,
            gu_quant: layout.gu_quant,
            dn_quant: layout.dn_quant,
            lens: layout.lens,
            need_qkv_planar: uploaded.need_qkv_planar,
            need_f16_dense: uploaded.need_f16_dense,
        },
        list,
        residency,
        uploaded.host_layers,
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
        embed_tokens_f16: parts.embed_tokens_f16,
        max_ctx,
        max_chunk_m,
        vram_cap_bytes: budget.vram_cap_bytes,
        weight_arena: uploaded.arena,
        weight_vram_bytes,
        d_final_norm: uploaded.d_final_norm,
        layers: uploaded.layers,
        kv: parts.kv,
        nvme_cache: parts.nvme_cache,
        nvme_stage: parts.nvme_stage,
        lm_head: parts.lm_head,
        aux: AuxCaptureBuf::new(),
        ws: parts.ws,
        moe_exec: parts.moe_exec,
        moe_top_p: opts.moe_top_p,
        moe_min_k: opts.moe_min_k as i32,
        total_layer_tokens: 0,
        hot_order_path,
        last_verify_pos_start: 0,
        last_verify_m: 0,
        load_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

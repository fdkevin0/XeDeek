//! 2-pass direct HuggingFace Safetensors loader for [`super::MlaMoeTarget`]
//! (`GLM-4.7-Flash`, `DeepSeek-V3`).

use std::path::Path;
use std::time::Instant;

use bytemuck::cast_slice;
use xedeek_core::{build_rope_cos_sin_f16, ModelConfig, ModelFamily, TensorDType};
use xedeek_hf::{
    f32_slice_to_f16_bits, inspect_model_path, load_mla_kv_b_proj, load_moe_experts_layer,
    load_norm_f32, probe_linear_dtype, CheckpointSource, HfDirManifest, MoeQuantMode,
    SafetensorsLoader,
};
use xedeek_l0::{
    DeviceArena, ImmediateList, KernelCatalog, KernelUnit, L0Context, L0Runtime, PinnedHostBuffer,
};

use crate::arena_upload::{run_two_pass, WeightPass};
use crate::causal_target::{upload_buf, DevSlice, ExpertByteLens, ExpertQuant};
use crate::flash_next::moe_packs::SIZEOF_PREFILL_MOE_META;
use crate::flash_next::prep::budget::{
    compute_auto_vram_cap_bytes, PREFILL_CHUNK_M, VRAM_ARENA_ALIGN,
};
use crate::linear_dispatch::{upload_packed_linear_arena, LinearWeight, WeightQuant};
use crate::models::hybrid_moe_exec::{
    upload_initial_hot_experts, HotExpertSlices, HybridMoeExec, HybridMoeExecConfig,
    MoeDeviceScratch, OwnedExpertStore, OwnedLayerExperts,
};
use crate::models::loader::load_embed_and_lm_head;
use crate::models::nvme_cache::{NvmeStateCache, NVME_STAGE_CAP_BYTES};
use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker};
use crate::workspace_layout::{define_arena_workspace, ArenaLayout, ArenaPlanner};
use crate::EngineError;

use super::state::{
    MlaChannelMixer, MlaLayerWeights, MlaLoadOptions, MlaMlpWeights, MlaMoeFfnWeights, MlaMoeState,
    MlaWorkspace, MLA_KV_BYTES_PER_TOK_LAYER, MLA_KV_GROUPS, MLA_KV_LORA_RANK, MLA_MAX_SPLITS,
    MLA_ROPE_DIM,
};

define_arena_workspace! {
    /// Per-layer latent KV cache slices inside `kv_arena`.
    struct MlaKvLayerSlices {
        spec: MlaKvLayerSpec,
        plan: MlaKvLayerPlan,
        fields: {
            kv_c_i8,
            kv_c_sc,
            kv_k_pe,
        }
    }
}

define_arena_workspace! {
    /// Named GPU scratch slices for [`MlaWorkspace`] (exact reservation order).
    struct MlaWsSlices {
        spec: MlaWsSpec,
        plan: MlaWsPlan,
        fields: {
            d_residual,
            d_norm,
            d_q_a,
            d_q_a_norm,
            d_q_b,
            d_kv_a,
            d_q_abs,
            d_o_latent,
            d_o_h,
            d_proj_tmp,
            d_mlp_gate,
            d_mlp_up,
            d_part_o,
            d_part_m,
            d_part_l,
            d_router_ids,
            d_router_wts,
            d_router_keff,
            d_hot_slots,
            d_hot_wts,
            d_hot_cnt,
            d_moe_mid,
            d_moe_pair_out,
            d_y_cpu,
        }
    }
}

fn align_up(v: usize) -> usize {
    (v + VRAM_ARENA_ALIGN - 1) & !(VRAM_ARENA_ALIGN - 1)
}

fn linear_sizes(dt: TensorDType, rows: usize, cols: usize) -> (usize, usize) {
    let q = WeightQuant::from_tensor_dtype(dt).unwrap_or(WeightQuant::W4A16G128);
    (q.qweight_bytes(rows, cols), q.scale_bytes(rows, cols))
}

#[derive(Clone, Copy)]
struct MlpDtypes {
    gate: TensorDType,
    up: TensorDType,
    down: TensorDType,
}

struct LayerDtypes {
    qa: TensorDType,
    qb: TensorDType,
    kva: TensorDType,
    kvb: TensorDType,
    o: TensorDType,
    dense: Option<MlpDtypes>,
    shared: Option<MlpDtypes>,
    has_ebias: bool,
}

fn probe_mlp_dtypes(loader: &SafetensorsLoader, pfx: &str) -> MlpDtypes {
    MlpDtypes {
        gate: probe_linear_dtype(loader, &format!("{pfx}.gate_proj"), TensorDType::Q8_0),
        up: probe_linear_dtype(loader, &format!("{pfx}.up_proj"), TensorDType::Q8_0),
        down: probe_linear_dtype(loader, &format!("{pfx}.down_proj"), TensorDType::Q8_0),
    }
}

fn load_mlp_pass(
    p: &mut WeightPass<'_>,
    pfx: &str,
    dt: MlpDtypes,
    inter: usize,
    hidden: usize,
) -> Result<MlaMlpWeights, EngineError> {
    let q = |d| WeightQuant::from_tensor_dtype(d).unwrap_or(WeightQuant::W4A16G128);
    Ok(MlaMlpWeights {
        gate: p.linear_fixed(
            &format!("{pfx}.gate_proj"),
            q(dt.gate),
            dt.gate,
            inter,
            hidden,
        )?,
        up: p.linear_fixed(&format!("{pfx}.up_proj"), q(dt.up), dt.up, inter, hidden)?,
        down: p.linear_fixed(
            &format!("{pfx}.down_proj"),
            q(dt.down),
            dt.down,
            hidden,
            inter,
        )?,
    })
}

/// Loads a Unified MLA (`glm4_moe_lite` or `deepseek_v3`) HuggingFace Safetensors directory.
pub(crate) fn load_state(hf_dir: &Path, opts: &MlaLoadOptions) -> Result<MlaMoeState, EngineError> {
    let t_start = Instant::now();
    let (manifest, source) = open_mla_checkpoint(hf_dir)?;
    let cfg = manifest.config;
    let dims = MlaDims::from_config(&cfg, opts);
    let layer_prefix = manifest.layer_prefix.as_str();
    let gu_quant = ExpertQuant::from_tensor_dtype(manifest.gu_dtype)?;
    let dn_quant = ExpertQuant::from_tensor_dtype(manifest.dn_dtype)?;
    let lens = ExpertByteLens::compute(gu_quant, dn_quant, dims.hidden, dims.moe_inter);

    let ctx = L0Context::new()?;
    let mut runtime = L0Runtime::new(ctx.clone());
    let catalog = load_mla_catalog(&ctx, &opts.kernels_dir)?;
    let loader = source.as_safetensors().ok_or_else(|| {
        EngineError::Runtime(
            "MlaMoeTarget GGUF loading is deferred to Milestone 2 (Safetensors directory required)"
                .into(),
        )
    })?;

    // Pass 1: Probe exact per-layer projection dtypes (0 weight bytes read) & size VRAM budget.
    let (layer_dtypes, backbone_bytes) =
        probe_mla_layer_dtypes(loader, &cfg, dims, layer_prefix, manifest.lm_head_dtype);
    let (vram_cap_bytes, hot_cap) = compute_mla_vram_budget(&ctx, opts, dims, lens, backbone_bytes);

    let (embed_tokens_f16, lm_head) = {
        let list = runtime.compute()?;
        load_embed_and_lm_head(&source, &ctx, list, &manifest, &cfg, 1)?
    };
    let dev = load_mla_device_state(
        &ctx,
        &mut runtime,
        &MlaDeviceLoadSpec {
            source: &source,
            loader,
            cfg: &cfg,
            opts,
            dims,
            manifest: &manifest,
            layer_dtypes: &layer_dtypes,
            gu_quant,
            dn_quant,
            lens,
            hot_cap,
        },
    )?;

    let vram_used_bytes = (dev.weight_arena.total_allocated_bytes()
        + dev.kv_arena.total_allocated_bytes()
        + dev.ws_arena.total_allocated_bytes()
        + dev.ws.d_rope_cos.len()
        + dev.ws.d_rope_sin.len()) as u64
        + dev.moe_exec.runtime_meta().1
        + lm_head.vram_bytes();
    let model_name = hf_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("mla-moe")
        .to_owned();
    let fp = format!(
        "mla-moe|fp={}|ctx={}|l={}|h={}",
        manifest.fingerprint, dims.max_ctx, cfg.num_hidden_layers, cfg.hidden_size
    );
    let nvme_cache = NvmeStateCache::open(
        opts.kv_cache_dir.as_deref(),
        opts.kv_cache_disk_gb,
        opts.kv_cache_ttl_hours,
        fp,
    )?;

    Ok(MlaMoeState {
        cfg,
        model_name,
        max_ctx: dims.max_ctx,
        prefill_chunk_m: dims.prefill_chunk_m,
        load_ms: t_start.elapsed().as_secs_f64() * 1000.0,
        vram_used_bytes,
        vram_cap_bytes,
        runtime,
        catalog,
        weight_arena: dev.weight_arena,
        kv_arena: dev.kv_arena,
        ws_arena: dev.ws_arena,
        embed_tokens_f16,
        layers: dev.layers,
        final_norm: dev.final_norm,
        lm_head,
        moe_exec: dev.moe_exec,
        ws: dev.ws,
        cached_tokens: Vec::new(),
        nvme_cache,
    })
}

struct MlaDeviceLoadSpec<'a> {
    source: &'a CheckpointSource,
    loader: &'a SafetensorsLoader,
    cfg: &'a ModelConfig,
    opts: &'a MlaLoadOptions,
    dims: MlaDims,
    manifest: &'a HfDirManifest,
    layer_dtypes: &'a [LayerDtypes],
    gu_quant: ExpertQuant,
    dn_quant: ExpertQuant,
    lens: ExpertByteLens,
    hot_cap: usize,
}

struct MlaDeviceState {
    weight_arena: DeviceArena,
    kv_arena: DeviceArena,
    ws_arena: DeviceArena,
    layers: Vec<MlaLayerWeights>,
    final_norm: DevSlice,
    moe_exec: HybridMoeExec,
    ws: MlaWorkspace,
}

fn load_mla_device_state(
    ctx: &L0Context,
    runtime: &mut L0Runtime,
    spec: &MlaDeviceLoadSpec<'_>,
) -> Result<MlaDeviceState, EngineError> {
    let layer_prefix = spec.manifest.layer_prefix.as_str();
    let model_prefix = layer_prefix.strip_suffix("layers.").unwrap_or("model.");
    let (kv_arena, kv_layers) = alloc_mla_kv_arena(ctx, spec.dims)?;
    let (ws_arena, ws) = {
        let list = runtime.compute()?;
        alloc_mla_workspace(ctx, list, spec.cfg, spec.dims)?
    };
    let (residency, init_order, h_slot_table) = init_mla_residency(spec.dims, spec.hot_cap)?;

    let uctx = MlaUploadCtx {
        source: spec.source,
        loader: spec.loader,
        dims: spec.dims,
        layer_prefix,
        model_prefix,
        fp8_block: spec.manifest.fp8_block_size,
        moe_quant: spec.manifest.moe_quant,
        lens: spec.lens,
        hot_cap: spec.hot_cap,
        init_order: &init_order,
    };
    let (weight_arena, final_norm, layers, host_layers) = {
        let list = runtime.compute()?;
        load_mla_weights_arena(ctx, list, &uctx, spec.layer_dtypes, &kv_layers)?
    };

    let moe_exec = {
        let list = runtime.compute()?;
        let init = MlaMoeExecInit {
            dims: spec.dims,
            hot_cap: spec.hot_cap,
            gu_quant: spec.gu_quant,
            dn_quant: spec.dn_quant,
            lens: spec.lens,
            enable_eplb: spec.opts.enable_eplb,
            cpu_threads: spec.opts.cpu_threads,
        };
        build_mla_moe_exec(ctx, list, &init, residency, host_layers, h_slot_table)?
    };

    Ok(MlaDeviceState {
        weight_arena,
        kv_arena,
        ws_arena,
        layers,
        final_norm,
        moe_exec,
        ws,
    })
}

#[derive(Clone, Copy)]
struct MlaDims {
    max_ctx: usize,
    prefill_chunk_m: usize,
    num_layers: usize,
    first_dense: usize,
    moe_layers: usize,
    hidden: usize,
    dense_inter: usize,
    moe_inter: usize,
    shared_inter: usize,
    n_heads: usize,
    q_lora: usize,
    kv_lora: usize,
    d_nope: usize,
    d_v: usize,
    d_qk: usize,
    vocab: usize,
    num_experts: usize,
    top_k: usize,
}

impl MlaDims {
    fn from_config(cfg: &ModelConfig, opts: &MlaLoadOptions) -> Self {
        let num_layers = cfg.num_hidden_layers as usize;
        let first_dense = cfg.first_k_dense_replace as usize;
        let d_nope = cfg.qk_nope_head_dim as usize;
        Self {
            max_ctx: opts.max_ctx.clamp(16, cfg.max_position_embeddings as usize),
            prefill_chunk_m: opts.prefill_chunk_m.clamp(1, PREFILL_CHUNK_M),
            num_layers,
            first_dense,
            moe_layers: num_layers.saturating_sub(first_dense),
            hidden: cfg.hidden_size as usize,
            dense_inter: cfg.intermediate_size as usize,
            moe_inter: cfg.moe_intermediate_size as usize,
            shared_inter: cfg.shared_inter as usize,
            n_heads: cfg.num_attention_heads as usize,
            q_lora: cfg.q_lora_rank as usize,
            kv_lora: cfg.kv_lora_rank as usize,
            d_nope,
            d_v: cfg.v_head_dim as usize,
            d_qk: d_nope + MLA_ROPE_DIM,
            vocab: cfg.vocab_size as usize,
            num_experts: cfg.num_experts as usize,
            top_k: cfg.num_experts_per_tok as usize,
        }
    }
}

struct MlaUploadCtx<'a> {
    source: &'a CheckpointSource,
    loader: &'a SafetensorsLoader,
    dims: MlaDims,
    layer_prefix: &'a str,
    model_prefix: &'a str,
    fp8_block: (usize, usize),
    moe_quant: MoeQuantMode,
    lens: ExpertByteLens,
    hot_cap: usize,
    init_order: &'a [u32],
}

struct MlaMoeExecInit {
    dims: MlaDims,
    hot_cap: usize,
    gu_quant: ExpertQuant,
    dn_quant: ExpertQuant,
    lens: ExpertByteLens,
    enable_eplb: bool,
    cpu_threads: usize,
}

fn open_mla_checkpoint(hf_dir: &Path) -> Result<(HfDirManifest, CheckpointSource), EngineError> {
    let mut manifest = inspect_model_path(hf_dir)?;
    manifest.config.validate()?;
    if manifest.config.family != ModelFamily::MlaMoe {
        return Err(EngineError::Runtime(format!(
            "MlaMoeTarget requires ModelFamily::MlaMoe (got {:?})",
            manifest.config.family
        )));
    }
    manifest.config.normalize_active_vocab();
    let source = CheckpointSource::open(hf_dir)?;
    Ok((manifest, source))
}

fn load_mla_catalog(ctx: &L0Context, kernels_dir: &Path) -> Result<KernelCatalog, EngineError> {
    KernelCatalog::load_units_from_dir(
        ctx,
        kernels_dir,
        &[
            KernelUnit::W4a16Gemv,
            KernelUnit::MoeW4a16,
            KernelUnit::MoeW3a16,
            KernelUnit::NormsRope,
            KernelUnit::EmbedSample,
            KernelUnit::Mla,
        ],
    )
    .map_err(EngineError::from)
}

fn add_linear_bytes(acc: &mut usize, dt: TensorDType, r: usize, c: usize) {
    let (w, s) = linear_sizes(dt, r, c);
    *acc += align_up(w) + align_up(s);
}

fn probe_single_mla_layer(
    loader: &SafetensorsLoader,
    cfg: &ModelConfig,
    dims: MlaDims,
    layer_prefix: &str,
    l: usize,
    backbone_bytes: &mut usize,
) -> LayerDtypes {
    let lp = format!("{layer_prefix}{l}");
    let qa = probe_linear_dtype(
        loader,
        &format!("{lp}.self_attn.q_a_proj"),
        TensorDType::Q8_0,
    );
    let qb = probe_linear_dtype(
        loader,
        &format!("{lp}.self_attn.q_b_proj"),
        TensorDType::Q8_0,
    );
    let kva = probe_linear_dtype(
        loader,
        &format!("{lp}.self_attn.kv_a_proj_with_mqa"),
        TensorDType::Q8_0,
    );
    let kvb = probe_linear_dtype(
        loader,
        &format!("{lp}.self_attn.kv_b_proj"),
        TensorDType::Q8_0,
    );
    let o = probe_linear_dtype(loader, &format!("{lp}.self_attn.o_proj"), TensorDType::Q8_0);

    add_linear_bytes(backbone_bytes, qa, dims.q_lora, dims.hidden);
    add_linear_bytes(backbone_bytes, qb, dims.n_heads * dims.d_qk, dims.q_lora);
    add_linear_bytes(
        backbone_bytes,
        kva,
        dims.kv_lora + MLA_ROPE_DIM,
        dims.hidden,
    );
    add_linear_bytes(
        backbone_bytes,
        kvb,
        dims.n_heads * (dims.d_nope + dims.d_v),
        dims.kv_lora,
    );
    add_linear_bytes(backbone_bytes, o, dims.hidden, dims.n_heads * dims.d_v);
    *backbone_bytes += align_up(dims.n_heads * dims.kv_lora * dims.d_nope)
        + align_up(dims.n_heads * dims.kv_lora * (dims.d_nope / 64) * 2)
        + align_up(dims.hidden * 4) * 2
        + align_up(dims.q_lora * 4)
        + align_up(dims.kv_lora * 2);

    let (dense, shared, has_ebias) = if l < dims.first_dense {
        let md = probe_mlp_dtypes(loader, &format!("{lp}.mlp"));
        add_linear_bytes(backbone_bytes, md.gate, dims.dense_inter, dims.hidden);
        add_linear_bytes(backbone_bytes, md.up, dims.dense_inter, dims.hidden);
        add_linear_bytes(backbone_bytes, md.down, dims.hidden, dims.dense_inter);
        (Some(md), None, false)
    } else {
        let sh_pfx = format!("{lp}.mlp.shared_experts");
        let has_sh = cfg.num_shared_experts > 0
            && dims.shared_inter > 0
            && (loader.has(&format!("{sh_pfx}.gate_proj.weight"))
                || loader.has(&format!("{sh_pfx}.gate_proj.qweight"))
                || loader.has(&format!("{sh_pfx}.gate_proj.weight_packed")));
        let sh = has_sh.then(|| {
            let md = probe_mlp_dtypes(loader, &sh_pfx);
            add_linear_bytes(backbone_bytes, md.gate, dims.shared_inter, dims.hidden);
            add_linear_bytes(backbone_bytes, md.up, dims.shared_inter, dims.hidden);
            add_linear_bytes(backbone_bytes, md.down, dims.hidden, dims.shared_inter);
            md
        });
        let has_eb = loader.has(&format!("{lp}.mlp.gate.e_score_correction_bias"));
        *backbone_bytes += align_up(dims.num_experts * dims.hidden * 2);
        if has_eb {
            *backbone_bytes += align_up(dims.num_experts * 4);
        }
        (None, sh, has_eb)
    };
    LayerDtypes {
        qa,
        qb,
        kva,
        kvb,
        o,
        dense,
        shared,
        has_ebias,
    }
}

fn probe_mla_layer_dtypes(
    loader: &SafetensorsLoader,
    cfg: &ModelConfig,
    dims: MlaDims,
    layer_prefix: &str,
    lm_head_dtype: TensorDType,
) -> (Vec<LayerDtypes>, usize) {
    let mut layer_dtypes = Vec::with_capacity(dims.num_layers);
    let mut backbone_bytes: usize = 0;
    for l in 0..dims.num_layers {
        layer_dtypes.push(probe_single_mla_layer(
            loader,
            cfg,
            dims,
            layer_prefix,
            l,
            &mut backbone_bytes,
        ));
    }
    add_linear_bytes(&mut backbone_bytes, lm_head_dtype, dims.vocab, dims.hidden);
    backbone_bytes += align_up(dims.hidden * 4);
    (layer_dtypes, backbone_bytes)
}

fn compute_mla_vram_budget(
    ctx: &L0Context,
    opts: &MlaLoadOptions,
    dims: MlaDims,
    lens: ExpertByteLens,
    backbone_bytes: usize,
) -> (u64, usize) {
    let kv_total_bytes = dims.num_layers * dims.max_ctx * MLA_KV_BYTES_PER_TOK_LAYER;
    let max_mlp_inter = dims.dense_inter.max(dims.shared_inter).max(dims.moe_inter);
    let ws_est_bytes = dims.prefill_chunk_m
        * (dims.hidden * 8
            + dims.q_lora * 4
            + dims.n_heads * dims.d_qk * 2
            + (dims.kv_lora + MLA_ROPE_DIM) * 2
            + dims.n_heads * dims.kv_lora * 4
            + dims.n_heads * dims.d_v * 2
            + max_mlp_inter * 4
            + dims.top_k * dims.moe_inter * 2
            + dims.top_k * dims.hidden * 2)
        + dims.n_heads * MLA_MAX_SPLITS * dims.kv_lora * 4
        + SIZEOF_PREFILL_MOE_META
        + 64 * 1024 * 1024;

    let global_mem = usize::try_from(ctx.device_info().total_vram_bytes).unwrap_or(usize::MAX);
    let vram_cap_bytes = compute_auto_vram_cap_bytes(
        global_mem,
        global_mem,
        opts.vram_headroom_bytes,
        opts.vram_cap_bytes
            .map_or(0, |b| usize::try_from(b).unwrap_or(usize::MAX)),
        0,
    ) as u64;
    let fixed_bytes = (backbone_bytes + kv_total_bytes + ws_est_bytes) as u64;
    let per_slot_bytes = (dims.moe_layers
        * (align_up(lens.gu_qw)
            + align_up(lens.gu_sc)
            + align_up(lens.dn_qw)
            + align_up(lens.dn_sc))) as u64;
    let auto_hot_cap = if dims.moe_layers == 0 || per_slot_bytes == 0 {
        dims.num_experts
    } else {
        ((vram_cap_bytes.saturating_sub(fixed_bytes)) / per_slot_bytes) as usize
    }
    .min(dims.num_experts);
    let hot_cap = opts
        .hot_experts_per_layer
        .map_or(auto_hot_cap, |req| req.min(dims.num_experts));
    (vram_cap_bytes, hot_cap)
}

fn alloc_mla_kv_arena(
    ctx: &L0Context,
    dims: MlaDims,
) -> Result<(DeviceArena, Vec<MlaKvLayerSlices>), EngineError> {
    let mut planner = ArenaPlanner::default_arena();
    let kv_spec = MlaKvLayerSpec {
        kv_c_i8: dims.max_ctx * MLA_KV_LORA_RANK,
        kv_c_sc: dims.max_ctx * MLA_KV_GROUPS * 2,
        kv_k_pe: dims.max_ctx * MLA_ROPE_DIM * 2,
    };
    let mut plans = Vec::with_capacity(dims.num_layers);
    for _ in 0..dims.num_layers {
        plans.push(planner.reserve_layout::<MlaKvLayerSlices>(kv_spec)?);
    }
    let materialized = planner.materialize(ctx)?;
    let layers = materialized.resolve_vec::<MlaKvLayerSlices>(plans)?;
    Ok((materialized.into_arena(), layers))
}

fn alloc_mla_workspace(
    ctx: &L0Context,
    list: &mut ImmediateList,
    cfg: &ModelConfig,
    dims: MlaDims,
) -> Result<(DeviceArena, MlaWorkspace), EngineError> {
    let max_mlp_inter = dims.dense_inter.max(dims.shared_inter).max(dims.moe_inter);
    let m = dims.prefill_chunk_m;
    let (ws_arena, w) = MlaWsSlices::allocate(
        ctx,
        DeviceArena::new(),
        MlaWsSpec {
            d_residual: m * dims.hidden * 2,
            d_norm: m * dims.hidden * 2,
            d_q_a: m * dims.q_lora * 2,
            d_q_a_norm: m * dims.q_lora * 2,
            d_q_b: m * dims.n_heads * dims.d_qk * 2,
            d_kv_a: m * (dims.kv_lora + MLA_ROPE_DIM) * 2,
            d_q_abs: m * dims.n_heads * dims.kv_lora * 2,
            d_o_latent: m * dims.n_heads * dims.kv_lora * 2,
            d_o_h: m * dims.n_heads * dims.d_v * 2,
            d_proj_tmp: m * dims.hidden * 2,
            d_mlp_gate: m * max_mlp_inter * 2,
            d_mlp_up: m * max_mlp_inter * 2,
            d_part_o: dims.n_heads * MLA_MAX_SPLITS * dims.kv_lora * 4,
            d_part_m: dims.n_heads * MLA_MAX_SPLITS * 4,
            d_part_l: dims.n_heads * MLA_MAX_SPLITS * 4,
            d_router_ids: m * dims.top_k * 4,
            d_router_wts: m * dims.top_k * 4,
            d_router_keff: m * 4,
            d_hot_slots: dims.top_k.max(16) * 4,
            d_hot_wts: dims.top_k.max(16) * 4,
            d_hot_cnt: 16,
            d_moe_mid: m * dims.top_k * dims.moe_inter * 2,
            d_moe_pair_out: m * dims.top_k * dims.hidden * 2,
            d_y_cpu: m * dims.hidden * 2,
        },
    )?;
    let (rope_cos_b, rope_sin_b) =
        build_rope_cos_sin_f16(dims.max_ctx, MLA_ROPE_DIM, cfg.rope_theta, cfg.rope_yarn);
    let d_rope_cos = upload_buf(ctx, list, &rope_cos_b)?;
    let d_rope_sin = upload_buf(ctx, list, &rope_sin_b)?;
    let ws = MlaWorkspace {
        d_residual: w.d_residual,
        d_norm: w.d_norm,
        d_q_a: w.d_q_a,
        d_q_a_norm: w.d_q_a_norm,
        d_q_b: w.d_q_b,
        d_kv_a: w.d_kv_a,
        d_q_abs: w.d_q_abs,
        d_o_latent: w.d_o_latent,
        d_o_h: w.d_o_h,
        d_proj_tmp: w.d_proj_tmp,
        d_mlp_gate: w.d_mlp_gate,
        d_mlp_up: w.d_mlp_up,
        d_part_o: w.d_part_o,
        d_part_m: w.d_part_m,
        d_part_l: w.d_part_l,
        moe: MoeDeviceScratch {
            d_moe_mid: w.d_moe_mid,
            d_moe_pair_out: w.d_moe_pair_out,
            d_y_cpu: w.d_y_cpu,
            d_router_ids: w.d_router_ids,
            d_router_wts: w.d_router_wts,
            d_router_keff: w.d_router_keff,
            d_hot_slots: w.d_hot_slots,
            d_hot_wts: w.d_hot_wts,
            d_hot_cnt: w.d_hot_cnt,
        },
        d_rope_cos,
        d_rope_sin,
        h_embed_stage: PinnedHostBuffer::alloc_aligned(ctx, m * dims.hidden * 2)?,
        h_nvme_stage: PinnedHostBuffer::alloc_aligned(ctx, NVME_STAGE_CAP_BYTES)?,
    };
    Ok((ws_arena, ws))
}

fn init_mla_residency(
    dims: MlaDims,
    hot_cap: usize,
) -> Result<(ExpertResidencyTracker, Vec<u32>, Vec<i16>), EngineError> {
    let mut residency = ExpertResidencyTracker::new(ExpertResidencyConfig {
        num_layers: dims.moe_layers.max(1) as u32,
        num_experts: dims.num_experts as u32,
        hot_capacity: hot_cap as u32,
        ..ExpertResidencyConfig::default()
    })?;
    let init_order: Vec<u32> = (0..dims.num_experts as u32).collect();
    for ml in 0..dims.moe_layers {
        residency.init_hot_order(ml as u32, &init_order)?;
    }
    let h_slot_table = crate::flash_next::moe_exec::populate_slot_table(
        &residency,
        dims.moe_layers,
        dims.num_experts,
    )?;
    Ok((residency, init_order, h_slot_table))
}

fn load_mla_weights_arena(
    ctx: &L0Context,
    list: &mut ImmediateList,
    uctx: &MlaUploadCtx<'_>,
    layer_dtypes: &[LayerDtypes],
    kv_layers: &[MlaKvLayerSlices],
) -> Result<
    (
        DeviceArena,
        DevSlice,
        Vec<MlaLayerWeights>,
        Vec<OwnedLayerExperts>,
    ),
    EngineError,
> {
    let keep_cold = uctx.hot_cap < uctx.dims.num_experts;
    let mut host_layers = Vec::with_capacity(if keep_cold { uctx.dims.moe_layers } else { 0 });
    let tp = run_two_pass(
        ctx,
        list,
        DeviceArena::new(),
        Some(uctx.source),
        uctx.fp8_block,
        |p| {
            let mut layers = Vec::with_capacity(uctx.dims.num_layers);
            for (l, dt) in layer_dtypes.iter().enumerate() {
                layers.push(load_mla_layer_pass(
                    p,
                    uctx,
                    l,
                    dt,
                    kv_layers[l],
                    &mut host_layers,
                )?);
            }
            let final_norm = p.norm(
                &format!("{}norm.weight", uctx.model_prefix),
                false,
                uctx.dims.hidden,
            )?;
            Ok((final_norm, layers))
        },
    )?;
    let (final_norm, layers) = tp.value;
    Ok((tp.arena, final_norm, layers, host_layers))
}

fn load_mla_layer_pass(
    p: &mut WeightPass<'_>,
    uctx: &MlaUploadCtx<'_>,
    l: usize,
    dt: &LayerDtypes,
    kv: MlaKvLayerSlices,
    host_layers: &mut Vec<OwnedLayerExperts>,
) -> Result<MlaLayerWeights, EngineError> {
    let dims = uctx.dims;
    let lp = format!("{}{l}", uctx.layer_prefix);
    let wq = |d| WeightQuant::from_tensor_dtype(d).unwrap_or(WeightQuant::W4A16G128);

    let in_norm = p.norm(&format!("{lp}.input_layernorm.weight"), false, dims.hidden)?;
    let (q_a_proj, kv_a_proj, qkv_a_fused) =
        load_mla_qa_kva_pass(p, uctx.loader, &lp, dt, dims, uctx.fp8_block)?;
    let q_a_norm = p.norm(
        &format!("{lp}.self_attn.q_a_layernorm.weight"),
        false,
        dims.q_lora,
    )?;
    let q_b_proj = p.linear_fixed(
        &format!("{lp}.self_attn.q_b_proj"),
        wq(dt.qb),
        dt.qb,
        dims.n_heads * dims.d_qk,
        dims.q_lora,
    )?;
    let kv_a_norm = p.custom_bytes(dims.kv_lora * 2, || {
        let f16 = f32_slice_to_f16_bits(&load_norm_f32(
            uctx.loader,
            &format!("{lp}.self_attn.kv_a_layernorm.weight"),
            false,
        )?);
        Ok(cast_slice::<u16, u8>(&f16).to_vec())
    })?;
    let (kv_b_proj, w_uk_t_q8, w_uk_t_sc) =
        load_mla_kvb_pass(p, uctx.loader, &lp, dt.kvb, dims, uctx.fp8_block)?;
    let o_proj = p.linear_fixed(
        &format!("{lp}.self_attn.o_proj"),
        wq(dt.o),
        dt.o,
        dims.hidden,
        dims.n_heads * dims.d_v,
    )?;
    let post_norm = p.norm(
        &format!("{lp}.post_attention_layernorm.weight"),
        false,
        dims.hidden,
    )?;
    let ffn = load_mla_ffn_pass(p, uctx, l, dt, host_layers)?;

    Ok(MlaLayerWeights {
        in_norm,
        q_a_proj,
        q_a_norm,
        q_b_proj,
        kv_a_proj,
        qkv_a_fused,
        kv_a_norm,
        kv_b_proj,
        w_uk_t_q8,
        w_uk_t_sc,
        o_proj,
        post_norm,
        kv_c_i8: kv.kv_c_i8,
        kv_c_sc: kv.kv_c_sc,
        kv_k_pe: kv.kv_k_pe,
        ffn,
    })
}

fn load_mla_qa_kva_pass(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    lp: &str,
    dt: &LayerDtypes,
    dims: MlaDims,
    fp8_block: (usize, usize),
) -> Result<(LinearWeight, LinearWeight, bool), EngineError> {
    let wq = |d| WeightQuant::from_tensor_dtype(d).unwrap_or(WeightQuant::W4A16G128);
    let (qa_wb, qa_sb) = linear_sizes(dt.qa, dims.q_lora, dims.hidden);
    let (kva_wb, kva_sb) = linear_sizes(dt.kva, dims.kv_lora + MLA_ROPE_DIM, dims.hidden);
    // Preserve contiguous q_a + kv_a layout for fused W4A16 GEMV when aligned.
    let can_fuse = dt.qa != TensorDType::Q8_0
        && dt.kva != TensorDType::Q8_0
        && (qa_wb % VRAM_ARENA_ALIGN) == 0
        && (qa_sb % VRAM_ARENA_ALIGN) == 0;
    let (q_a_proj, kv_a_proj) = if can_fuse {
        let (a_qaw, a_kvaw, a_qas, a_kvas) = (
            p.step_alloc(qa_wb)?,
            p.step_alloc(kva_wb)?,
            p.step_alloc(qa_sb)?,
            p.step_alloc(kva_sb)?,
        );
        if p.is_upload() {
            let qp = xedeek_hf::load_linear(
                loader,
                &format!("{lp}.self_attn.q_a_proj"),
                dt.qa,
                fp8_block,
            )?;
            let kp = xedeek_hf::load_linear(
                loader,
                &format!("{lp}.self_attn.kv_a_proj_with_mqa"),
                dt.kva,
                fp8_block,
            )?;
            let (mut qa_w, mut kva_w) = Default::default();
            p.upload_with(|arena, list, ring| {
                let (qw, qs) = (
                    DevSlice::from_alloc(arena, a_qaw)?,
                    DevSlice::from_alloc(arena, a_qas)?,
                );
                let (kw, ks) = (
                    DevSlice::from_alloc(arena, a_kvaw)?,
                    DevSlice::from_alloc(arena, a_kvas)?,
                );
                qa_w = upload_packed_linear_arena(arena, list, ring, &qp, qw, qs)?;
                kva_w = upload_packed_linear_arena(arena, list, ring, &kp, kw, ks)?;
                Ok(())
            })?;
            (qa_w, kva_w)
        } else {
            Default::default()
        }
    } else {
        (
            p.linear_fixed(
                &format!("{lp}.self_attn.q_a_proj"),
                wq(dt.qa),
                dt.qa,
                dims.q_lora,
                dims.hidden,
            )?,
            p.linear_fixed(
                &format!("{lp}.self_attn.kv_a_proj_with_mqa"),
                wq(dt.kva),
                dt.kva,
                dims.kv_lora + MLA_ROPE_DIM,
                dims.hidden,
            )?,
        )
    };
    let qkv_a_fused = q_a_proj.quant == WeightQuant::W4A16G128
        && kv_a_proj.quant == WeightQuant::W4A16G128
        && q_a_proj.w.addr + (qa_wb as u64) == kv_a_proj.w.addr
        && q_a_proj.s.addr + (qa_sb as u64) == kv_a_proj.s.addr;
    Ok((q_a_proj, kv_a_proj, qkv_a_fused))
}

fn load_mla_kvb_pass(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    lp: &str,
    kvb_dt: TensorDType,
    dims: MlaDims,
    fp8_block: (usize, usize),
) -> Result<(LinearWeight, DevSlice, DevSlice), EngineError> {
    let q = WeightQuant::from_tensor_dtype(kvb_dt).unwrap_or(WeightQuant::W4A16G128);
    let a_kvb_w =
        p.step_alloc(q.qweight_bytes(dims.n_heads * (dims.d_nope + dims.d_v), dims.kv_lora))?;
    let a_kvb_s =
        p.step_alloc(q.scale_bytes(dims.n_heads * (dims.d_nope + dims.d_v), dims.kv_lora))?;
    let a_wuk_q8 = p.step_alloc(dims.n_heads * dims.kv_lora * dims.d_nope)?;
    let a_wuk_sc = p.step_alloc(dims.n_heads * dims.kv_lora * (dims.d_nope / 64) * 2)?;
    if !p.is_upload() {
        return Ok(Default::default());
    }
    let packed = load_mla_kv_b_proj(
        loader,
        &format!("{lp}.self_attn.kv_b_proj"),
        kvb_dt,
        fp8_block,
        dims.n_heads,
        dims.d_nope,
        dims.d_v,
        dims.kv_lora,
    )?;
    let mut kvb = LinearWeight::default();
    p.upload_with(|arena, list, ring| {
        let (w, s) = (
            DevSlice::from_alloc(arena, a_kvb_w)?,
            DevSlice::from_alloc(arena, a_kvb_s)?,
        );
        kvb = upload_packed_linear_arena(arena, list, ring, &packed.kv_b, w, s)?;
        Ok(())
    })?;
    Ok((
        kvb,
        p.upload_alloc(a_wuk_q8, cast_slice(&packed.w_uk_t_q8))?,
        p.upload_alloc(a_wuk_sc, cast_slice(&packed.w_uk_t_sc))?,
    ))
}

fn load_mla_ffn_pass(
    p: &mut WeightPass<'_>,
    uctx: &MlaUploadCtx<'_>,
    l: usize,
    dt: &LayerDtypes,
    host_layers: &mut Vec<OwnedLayerExperts>,
) -> Result<MlaChannelMixer, EngineError> {
    let dims = uctx.dims;
    let lp = format!("{}{l}", uctx.layer_prefix);
    if let Some(mdt) = dt.dense {
        return Ok(MlaChannelMixer::Dense(load_mlp_pass(
            p,
            &format!("{lp}.mlp"),
            mdt,
            dims.dense_inter,
            dims.hidden,
        )?));
    }
    let shared_mlp = dt
        .shared
        .map(|mdt| {
            load_mlp_pass(
                p,
                &format!("{lp}.mlp.shared_experts"),
                mdt,
                dims.shared_inter,
                dims.hidden,
            )
        })
        .transpose()?;
    let has_hot = uctx.hot_cap > 0;
    let router_w = p.f16(
        &format!("{lp}.mlp.gate.weight"),
        dims.num_experts * dims.hidden,
    )?;
    let router_e_bias = p.norm_if(
        dt.has_ebias,
        &format!("{lp}.mlp.gate.e_score_correction_bias"),
        false,
        dims.num_experts,
    )?;
    let hot = HotExpertSlices {
        gu_qw: p.alloc_slice(if has_hot {
            uctx.hot_cap * uctx.lens.gu_qw
        } else {
            0
        })?,
        gu_sc: p.alloc_slice(if has_hot {
            uctx.hot_cap * uctx.lens.gu_sc
        } else {
            0
        })?,
        dn_qw: p.alloc_slice(if has_hot {
            uctx.hot_cap * uctx.lens.dn_qw
        } else {
            0
        })?,
        dn_sc: p.alloc_slice(if has_hot {
            uctx.hot_cap * uctx.lens.dn_sc
        } else {
            0
        })?,
        ..Default::default()
    };
    if p.is_upload() {
        let (gu_bank, dn_bank) = load_moe_experts_layer(
            uctx.loader,
            uctx.layer_prefix,
            l,
            dims.num_experts,
            dims.moe_inter,
            dims.hidden,
            uctx.moe_quant,
            uctx.fp8_block,
        )?;
        if has_hot {
            p.upload_with(|arena, list, ring| {
                upload_initial_hot_experts(
                    arena,
                    list,
                    ring,
                    &hot,
                    &uctx.init_order[..uctx.hot_cap],
                    &gu_bank,
                    &dn_bank,
                    uctx.lens,
                )
            })?;
        }
        if uctx.hot_cap < dims.num_experts {
            host_layers.push(OwnedLayerExperts::from_banks(gu_bank, dn_bank));
        }
    }
    Ok(MlaChannelMixer::Moe(MlaMoeFfnWeights {
        moe_layer_idx: l - dims.first_dense,
        router_w,
        router_e_bias,
        hot,
        shared_mlp,
    }))
}

fn build_mla_moe_exec(
    ctx: &L0Context,
    list: &mut ImmediateList,
    init: &MlaMoeExecInit,
    residency: ExpertResidencyTracker,
    host_layers: Vec<OwnedLayerExperts>,
    h_slot_table: Vec<i16>,
) -> Result<HybridMoeExec, EngineError> {
    let dims = init.dims;
    let dn_split_k = if (dims.moe_inter / 128).is_multiple_of(4) {
        4
    } else {
        0
    };
    HybridMoeExec::new(
        ctx,
        list,
        HybridMoeExecConfig {
            num_moe_layers: dims.moe_layers.max(1),
            num_experts: dims.num_experts,
            hot_cap: init.hot_cap,
            top_k: dims.top_k,
            hidden: dims.hidden,
            inter: dims.moe_inter,
            max_chunk_m: dims.prefill_chunk_m,
            gu_quant: init.gu_quant,
            dn_quant: init.dn_quant,
            swiglu_gate_cap: 0.0,
            swiglu_up_cap: 0.0,
            enable_eplb: init.enable_eplb,
            use_dynamic_keff: false,
            dn_split_k,
            enable_verify_batch: false,
        },
        residency,
        OwnedExpertStore::new(host_layers, init.lens),
        init.cpu_threads,
        h_slot_table,
    )
}

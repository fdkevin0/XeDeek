//! Direct HuggingFace Safetensors 2-pass Sparse MoE loader for [`HybridMoeState`].

use std::path::{Path, PathBuf};
use std::time::Instant;

use xedeek_core::{ModelConfig, TensorDType};
use xedeek_hf::{
    inspect_hf_dir, load_moe_experts_layer, load_tensor_f16_bytes, probe_expert_dtypes,
    SafetensorsLoader,
};
use xedeek_l0::{
    ArenaAlloc, DeviceArena, KernelCatalog, KernelUnit, L0Context, L0Runtime, PinnedHostBuffer,
};

use crate::causal_target::{with_upload_ring, AuxCaptureBuf, DevSlice, ExpertQuant, MAX_VERIFY_M};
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
    compute_expert_byte_lens, upload_initial_hot_experts, HotExpertSlices, HybridMoeExec,
    HybridMoeExecConfig, OwnedExpertStore, OwnedLayerExperts,
};
use crate::models::loader::{
    load_embed_and_lm_head, opt_slice, reserve_if, ArenaUploader, LinearAlloc, QkvWeight,
};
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

struct MoeLayerAllocs {
    attn_norm: ArenaAlloc,
    qkv: LinearAlloc,
    q_norm: ArenaAlloc,
    k_norm: ArenaAlloc,
    o: LinearAlloc,
    mlp_norm: ArenaAlloc,
    router_w: ArenaAlloc,
    router_bias: ArenaAlloc,
    hot_gu_qw: ArenaAlloc,
    hot_gu_sc: ArenaAlloc,
    hot_dn_qw: ArenaAlloc,
    hot_dn_sc: ArenaAlloc,
    hot_gu_gs: ArenaAlloc,
    hot_dn_gs: ArenaAlloc,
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
    let manifest = inspect_hf_dir(hf_dir)?;
    let loader = SafetensorsLoader::open(hf_dir)?;
    let mut cfg = manifest.config;
    cfg.validate()?;
    if cfg.family != xedeek_core::ModelFamily::HybridMoe || cfg.head_dim != 128 {
        return Err(EngineError::Runtime(
            "HybridMoeTarget requires non-looped dense-attn Sparse MoE (head_dim=128)".into(),
        ));
    }
    cfg.normalize_active_vocab();

    let layer_prefix = &manifest.layer_prefix;
    let fp8_block = manifest.fp8_block_size;
    let has_qk_norm = loader.has(&format!("{layer_prefix}0.self_attn.q_norm.weight"))
        && loader.has(&format!("{layer_prefix}0.self_attn.k_norm.weight"));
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

    let (gu_dt, dn_dt) = probe_expert_dtypes(&loader, layer_prefix, 0, manifest.moe_quant);
    let gu_quant = ExpertQuant::from_tensor_dtype(gu_dt)?;
    let dn_quant = ExpertQuant::from_tensor_dtype(dn_dt)?;
    let lens = compute_expert_byte_lens(gu_quant, dn_quant, hidden, inter);
    let expert_gs_bytes = usize::from(gu_quant == ExpertQuant::Nvfp4G16) * 8
        + usize::from(dn_quant == ExpertQuant::Nvfp4G16) * 4;
    let expert_bytes = lens.gu_qw + lens.gu_sc + lens.dn_qw + lens.dn_sc;

    let ctx = L0Context::new()?;
    let budget = resolve_vram_budget(
        &cfg,
        opts,
        manifest.lm_head_dtype,
        expert_bytes + expert_gs_bytes,
        max_ctx,
        ctx.device_info().total_vram_bytes,
    )?;
    let (vram_cap_bytes, hot_cap, shared_kv_pages) = (
        budget.vram_cap_bytes,
        budget.hot_cap,
        budget.shared_kv_pages,
    );
    let hot_order_path = opts
        .kv_cache_dir
        .as_deref()
        .filter(|_| hot_cap < num_experts)
        .map(|d| hot_order_cache_path(d, &manifest.fingerprint));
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

    let mut runtime = L0Runtime::new(ctx.clone());
    let catalog = KernelCatalog::load_units_from_dir(
        &ctx,
        &opts.kernels_dir,
        &[
            KernelUnit::HcQsaPle,
            KernelUnit::W4a16Gemv,
            KernelUnit::MoeW4a16,
            KernelUnit::NormsRope,
            KernelUnit::EmbedSample,
            KernelUnit::FlashAttn,
            KernelUnit::Nvfp4,
        ],
    )?;

    // Pass 1: metadata-only dtype probing to reserve exact DeviceArena sizes upfront.
    let mut weight_arena = DeviceArena::for_device(&ctx);
    let a_fn = weight_arena.reserve(hidden * 4)?;
    let mut lr = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        let lp = format!("{layer_prefix}{l}");
        let has_hot = hot_cap > 0;
        lr.push(MoeLayerAllocs {
            attn_norm: weight_arena.reserve(hidden * 4)?,
            qkv: QkvWeight::reserve_probed(&mut weight_arena, &loader, &lp, qkv_dim, hidden)?,
            q_norm: reserve_if(&mut weight_arena, has_qk_norm, head_dim * 4)?,
            k_norm: reserve_if(&mut weight_arena, has_qk_norm, head_dim * 4)?,
            o: LinearAlloc::reserve_probed(
                &mut weight_arena,
                &loader,
                &format!("{lp}.self_attn.o_proj"),
                TensorDType::W4A16G128,
                hidden,
                q_dim,
            )?,
            mlp_norm: weight_arena.reserve(hidden * 4)?,
            router_w: weight_arena.reserve(num_experts * hidden * 2)?,
            router_bias: reserve_if(
                &mut weight_arena,
                loader.has(&format!("{lp}.mlp.gate.bias")),
                num_experts * 4,
            )?,
            hot_gu_qw: reserve_if(&mut weight_arena, has_hot, hot_cap * lens.gu_qw)?,
            hot_gu_sc: reserve_if(&mut weight_arena, has_hot, hot_cap * lens.gu_sc)?,
            hot_dn_qw: reserve_if(&mut weight_arena, has_hot, hot_cap * lens.dn_qw)?,
            hot_dn_sc: reserve_if(&mut weight_arena, has_hot, hot_cap * lens.dn_sc)?,
            hot_gu_gs: reserve_if(
                &mut weight_arena,
                has_hot && gu_quant == ExpertQuant::Nvfp4G16,
                hot_cap * 8,
            )?,
            hot_dn_gs: reserve_if(
                &mut weight_arena,
                has_hot && dn_quant == ExpertQuant::Nvfp4G16,
                hot_cap * 4,
            )?,
        });
    }
    weight_arena.materialize(&ctx)?;
    let weight_vram_bytes = weight_arena.total_allocated_bytes() as u64;

    // Pass 2: stream layer-by-layer from Safetensors, upload hot experts, retain cold in RAM.
    let list = runtime.compute()?;
    let final_norm_key = loader
        .find_first(&["model.norm.weight", "model.language_model.norm.weight"])
        .ok_or_else(|| EngineError::Runtime("missing model.norm.weight in MoE HF dir".into()))?;
    let mut layers = Vec::with_capacity(n_layers);
    let mut host_layers = Vec::with_capacity(n_layers);
    let mut need_qkv_planar = false;
    let identity_order: Vec<u32> = (0..num_experts as u32).collect();
    let keep_cold_on_host = hot_cap < num_experts;

    let d_final_norm = with_upload_ring(&ctx, list, |ring, list| {
        let d_fn = ArenaUploader::new(&mut weight_arena, list, ring, &loader, fp8_block).norm(
            final_norm_key,
            false,
            a_fn,
        )?;
        for (l, a) in lr.iter().enumerate() {
            let lp = format!("{layer_prefix}{l}");
            let (
                attn_norm,
                qkv,
                q_norm,
                k_norm,
                o_proj,
                mlp_norm,
                router_w,
                router_bias,
                rw_f16,
                rb_vals,
            ) = {
                let mut up = ArenaUploader::new(&mut weight_arena, list, ring, &loader, fp8_block);
                let attn_norm =
                    up.norm(&format!("{lp}.input_layernorm.weight"), false, a.attn_norm)?;
                let (qkv, planar) = QkvWeight::upload_from_hf(&mut up, &lp, a.qkv)?;
                need_qkv_planar |= planar;
                let q_norm = up.norm(&format!("{lp}.self_attn.q_norm.weight"), false, a.q_norm)?;
                let k_norm = up.norm(&format!("{lp}.self_attn.k_norm.weight"), false, a.k_norm)?;
                let o_proj = up.linear(
                    a.o,
                    &format!("{lp}.self_attn.o_proj"),
                    TensorDType::W4A16G128,
                )?;
                let mlp_norm = up.norm(
                    &format!("{lp}.post_attention_layernorm.weight"),
                    false,
                    a.mlp_norm,
                )?;

                let (_, rw_f16) = load_tensor_f16_bytes(&loader, &format!("{lp}.mlp.gate.weight"))?;
                let router_w = up.bytes(a.router_w, &rw_f16)?;
                let (router_bias, rb_vals) = if a.router_bias.size > 0 {
                    let (_, rb) = loader.load_f32(&format!("{lp}.mlp.gate.bias"))?;
                    let ds = up.bytes(a.router_bias, bytemuck::cast_slice(&rb))?;
                    (ds, Some(rb))
                } else {
                    (DevSlice::null(), None)
                };
                (
                    attn_norm,
                    qkv,
                    q_norm,
                    k_norm,
                    o_proj,
                    mlp_norm,
                    router_w,
                    router_bias,
                    rw_f16,
                    rb_vals,
                )
            };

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
            drop(rw_f16);
            drop(rb_vals);

            let hot = HotExpertSlices {
                gu_qw: opt_slice(&weight_arena, a.hot_gu_qw)?,
                gu_sc: opt_slice(&weight_arena, a.hot_gu_sc)?,
                gu_gs: opt_slice(&weight_arena, a.hot_gu_gs)?,
                dn_qw: opt_slice(&weight_arena, a.hot_dn_qw)?,
                dn_sc: opt_slice(&weight_arena, a.hot_dn_sc)?,
                dn_gs: opt_slice(&weight_arena, a.hot_dn_gs)?,
            };
            let (gu_bank, dn_bank) = load_moe_experts_layer(
                &loader,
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
                upload_initial_hot_experts(
                    &mut weight_arena,
                    list,
                    ring,
                    hot,
                    &owners[..hot_cap],
                    &gu_bank,
                    &dn_bank,
                    lens,
                )?;
            }
            host_layers.push(if keep_cold_on_host {
                OwnedLayerExperts::from_banks(gu_bank, dn_bank)
            } else {
                OwnedLayerExperts::default()
            });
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
        Ok(d_fn)
    })?;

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
        "hybrid-moe|fp={}|kv={:?}|ctx={max_ctx}|l={}|h={}",
        manifest.fingerprint, opts.kv_quant, cfg.num_hidden_layers, cfg.hidden_size
    );
    let nvme_cache = NvmeStateCache::open(
        opts.kv_cache_dir.as_deref(),
        opts.kv_cache_disk_gb,
        opts.kv_cache_ttl_hours,
        fp,
    )?;
    let nvme_stage = if nvme_cache.enabled() {
        let stage_bytes = kv.bytes_per_page().max(NVME_STAGE_CAP_BYTES);
        Some(PinnedHostBuffer::alloc_aligned(&ctx, stage_bytes)?)
    } else {
        None
    };
    let (embed_tokens_f16, lm_head) =
        load_embed_and_lm_head(&loader, &ctx, list, &manifest, &cfg, MAX_VERIFY_M)?;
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

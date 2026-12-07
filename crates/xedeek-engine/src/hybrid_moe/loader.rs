//! Direct HuggingFace Safetensors 2-pass Sparse MoE loader (`OwnedExpertStore`) and
//! double-buffered initial hot-expert upload for [`HybridMoeState`].

use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker, SwapDecision};
use bytemuck::cast_slice;
use xedeek_core::{ModelConfig, TensorDType};
use xedeek_cpu_moe::CpuMoeEngine;
use xedeek_hf::{
    inspect_hf_dir, load_fused_qkv, load_linear, load_moe_experts_layer, load_norm_f32,
    load_tensor_f16_bytes, loader_has_nvfp4, loader_has_prequant, probe_expert_dtypes,
    probe_linear_dtype, probe_qkv_dtype, PackedExpertBank, SafetensorsLoader,
};
use xedeek_l0::{
    ArenaAlloc, DeviceArena, Event, EventPool, ImmediateList, KernelCatalog, KernelUnit, L0Context,
    L0Runtime, PinnedHostBuffer,
};

use crate::causal_target::{
    qkv_scales_equal, upload_bytes_arena, upload_f32_arena, with_upload_ring, AuxCaptureBuf,
    DevSlice, ExpertByteLens, ExpertQuant, MAX_VERIFY_M, ZERO_ALLOC,
};
use crate::flash_next::prep::budget::PREFILL_CHUNK_M;
use crate::flash_next::verify::verify_ws::VerifyRouteEntry;
use crate::hybrid_moe::hot_order::{
    hot_order_cache_path, seed_layer_hot_order, try_load_persisted_hot_order,
};
use crate::hybrid_moe::types::{
    resolve_vram_budget, HybridMoeLayerWeights, HybridMoeOptions, OwnedExpertStore,
    OwnedLayerExperts, MAX_HYBRID_MOE_BATCH_SIZE,
};
use crate::hybrid_moe::workspace::HybridMoeWorkspace;
use crate::kv::paged::{PagedKvConfig, PagedKvDevice};
use crate::lm_head::{LmHeadDevice, WeightQuant};
use crate::EngineError;

/// Owned runtime state for `HybridMoeTarget` (Layer 0: pure data + loader, zero upward calls).
pub(crate) struct HybridMoeState {
    pub(crate) model_name: String,
    pub(crate) cfg: ModelConfig,
    pub(crate) runtime: L0Runtime,
    pub(crate) catalog: KernelCatalog,
    pub(crate) cpu_engine: CpuMoeEngine,
    pub(crate) expert_store: OwnedExpertStore,
    pub(crate) embed_tokens_f16: Vec<u8>,
    pub(crate) gu_quant: ExpertQuant,
    pub(crate) dn_quant: ExpertQuant,
    pub(crate) lens: ExpertByteLens,
    pub(crate) max_ctx: usize,
    pub(crate) max_chunk_m: usize,
    pub(crate) hot_cap: usize,
    pub(crate) vram_cap_bytes: u64,
    pub(crate) weight_arena: DeviceArena,
    pub(crate) weight_vram_bytes: u64,
    pub(crate) d_final_norm: DevSlice,
    pub(crate) layers: Vec<HybridMoeLayerWeights>,
    pub(crate) kv: PagedKvDevice,
    pub(crate) lm_head: LmHeadDevice,
    pub(crate) aux: AuxCaptureBuf,
    pub(crate) ws: HybridMoeWorkspace,
    pub(crate) residency: ExpertResidencyTracker,
    pub(crate) enable_eplb: bool,
    pub(crate) moe_top_p: f32,
    pub(crate) moe_min_k: i32,
    pub(crate) total_layer_tokens: u64,
    pub(crate) hot_order_path: Option<PathBuf>,
    pub(crate) pending_promo: Option<SwapDecision>,
    pub(crate) last_verify_routes: Vec<VerifyRouteEntry>,
    pub(crate) last_verify_pos_start: usize,
    pub(crate) last_verify_m: usize,
    pub(crate) last_verify_routes_pending: bool,
    pub(crate) load_ms: f64,
}

struct MoeLayerAllocs {
    attn_norm: ArenaAlloc,
    qkv_quant: WeightQuant,
    qkv_w: ArenaAlloc,
    qkv_s: ArenaAlloc,
    q_norm: ArenaAlloc,
    k_norm: ArenaAlloc,
    o_quant: WeightQuant,
    o_w: ArenaAlloc,
    o_s: ArenaAlloc,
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
    let max_ctx = opts
        .max_ctx
        .min(cfg.max_position_embeddings as usize)
        .max(1);
    let max_chunk_m = opts.max_chunk_m.clamp(1, PREFILL_CHUNK_M);

    let (gu_dt, dn_dt) = probe_expert_dtypes(&loader, layer_prefix, 0, manifest.moe_quant);
    let gu_quant = ExpertQuant::from_tensor_dtype(gu_dt)?;
    let dn_quant = ExpertQuant::from_tensor_dtype(dn_dt)?;
    let lm_dtype = manifest.lm_head_dtype;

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
    let expert_gs_bytes = usize::from(gu_quant == ExpertQuant::Nvfp4G16) * 8
        + usize::from(dn_quant == ExpertQuant::Nvfp4G16) * 4;
    let expert_bytes = lens.gu_qw + lens.gu_sc + lens.dn_qw + lens.dn_sc;

    let ctx = L0Context::new()?;
    let budget = resolve_vram_budget(
        &cfg,
        opts,
        lm_dtype,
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
        let qkv_quant = WeightQuant::from_tensor_dtype(probe_qkv_dtype(
            &loader,
            &format!("{lp}.self_attn.q_proj"),
            &format!("{lp}.self_attn.k_proj"),
            &format!("{lp}.self_attn.v_proj"),
            TensorDType::W4A16G128,
        ))?;
        let o_quant = WeightQuant::from_tensor_dtype(probe_linear_dtype(
            &loader,
            &format!("{lp}.self_attn.o_proj"),
            TensorDType::W4A16G128,
        ))?;
        let has_router_bias = loader.has(&format!("{lp}.mlp.gate.bias"));
        let (hot_gu_qw, hot_gu_sc, hot_dn_qw, hot_dn_sc, hot_gu_gs, hot_dn_gs) = if hot_cap > 0 {
            (
                weight_arena.reserve(hot_cap * lens.gu_qw)?,
                weight_arena.reserve(hot_cap * lens.gu_sc)?,
                weight_arena.reserve(hot_cap * lens.dn_qw)?,
                weight_arena.reserve(hot_cap * lens.dn_sc)?,
                if gu_quant == ExpertQuant::Nvfp4G16 {
                    weight_arena.reserve(hot_cap * 8)?
                } else {
                    ZERO_ALLOC
                },
                if dn_quant == ExpertQuant::Nvfp4G16 {
                    weight_arena.reserve(hot_cap * 4)?
                } else {
                    ZERO_ALLOC
                },
            )
        } else {
            (
                ZERO_ALLOC, ZERO_ALLOC, ZERO_ALLOC, ZERO_ALLOC, ZERO_ALLOC, ZERO_ALLOC,
            )
        };
        lr.push(MoeLayerAllocs {
            attn_norm: weight_arena.reserve(hidden * 4)?,
            qkv_quant,
            qkv_w: weight_arena.reserve(qkv_quant.qweight_bytes(qkv_dim, hidden))?,
            qkv_s: weight_arena.reserve(qkv_quant.scale_bytes(qkv_dim, hidden))?,
            q_norm: if has_qk_norm {
                weight_arena.reserve(head_dim * 4)?
            } else {
                ZERO_ALLOC
            },
            k_norm: if has_qk_norm {
                weight_arena.reserve(head_dim * 4)?
            } else {
                ZERO_ALLOC
            },
            o_quant,
            o_w: weight_arena.reserve(o_quant.qweight_bytes(hidden, q_dim))?,
            o_s: weight_arena.reserve(o_quant.scale_bytes(hidden, q_dim))?,
            mlp_norm: weight_arena.reserve(hidden * 4)?,
            router_w: weight_arena.reserve(num_experts * hidden * 2)?,
            router_bias: if has_router_bias {
                weight_arena.reserve(num_experts * 4)?
            } else {
                ZERO_ALLOC
            },
            hot_gu_qw,
            hot_gu_sc,
            hot_dn_qw,
            hot_dn_sc,
            hot_gu_gs,
            hot_dn_gs,
        });
    }
    weight_arena.materialize(&ctx)?;
    let weight_vram_bytes = weight_arena.total_allocated_bytes() as u64;

    // Pass 2: stream layer-by-layer from Safetensors, upload hot experts, retain cold experts in RAM.
    let list = runtime.compute()?;
    let final_norm_key = loader
        .find_first(&["model.norm.weight", "model.language_model.norm.weight"])
        .ok_or_else(|| EngineError::Runtime("missing model.norm.weight in MoE HF dir".into()))?;
    let d_final_norm = DevSlice::from_alloc(&weight_arena, a_fn)?;
    let mut layers = Vec::with_capacity(n_layers);
    let mut host_layers = Vec::with_capacity(n_layers);
    let mut need_qkv_planar = false;
    let mut stages = (hot_cap > 0)
        .then(|| {
            Ok::<_, EngineError>([
                PinnedHostBuffer::alloc_aligned(&ctx, hot_cap * expert_bytes)?,
                PinnedHostBuffer::alloc_aligned(&ctx, hot_cap * expert_bytes)?,
            ])
        })
        .transpose()?;
    let ev_pool = EventPool::new(&ctx, 2)?;
    let promo_events = [ev_pool.create_event()?, ev_pool.create_event()?];
    let mut promo_pending = [false, false];
    let identity_order: Vec<u32> = (0..num_experts as u32).collect();
    let keep_cold_on_host = hot_cap < num_experts;

    with_upload_ring(&ctx, list, |ring, list| {
        upload_f32_arena(
            &mut weight_arena,
            list,
            ring,
            d_final_norm,
            &load_norm_f32(&loader, final_norm_key, false)?,
        )?;

        for (l, a) in lr.iter().enumerate() {
            let lp = format!("{layer_prefix}{l}");

            let attn_norm = DevSlice::from_alloc(&weight_arena, a.attn_norm)?;
            upload_f32_arena(
                &mut weight_arena,
                list,
                ring,
                attn_norm,
                &load_norm_f32(&loader, &format!("{lp}.input_layernorm.weight"), false)?,
            )?;

            let qkv = load_fused_qkv(
                &loader,
                &format!("{lp}.self_attn.q_proj"),
                &format!("{lp}.self_attn.k_proj"),
                &format!("{lp}.self_attn.v_proj"),
                TensorDType::W4A16G128,
                fp8_block,
            )?;
            let qkv_w = DevSlice::from_alloc(&weight_arena, a.qkv_w)?;
            let qkv_s = DevSlice::from_alloc(&weight_arena, a.qkv_s)?;
            upload_bytes_arena(&mut weight_arena, list, ring, qkv_w, qkv.qweight_bytes())?;
            upload_bytes_arena(&mut weight_arena, list, ring, qkv_s, qkv.scale_bytes())?;
            let qkv_gs = qkv.qkv_global_scales();
            if a.qkv_quant == WeightQuant::Nvfp4G16 && !qkv_scales_equal(qkv_gs) {
                need_qkv_planar = true;
            }
            drop(qkv);

            let (q_norm, k_norm) = if has_qk_norm {
                let qn = DevSlice::from_alloc(&weight_arena, a.q_norm)?;
                let kn = DevSlice::from_alloc(&weight_arena, a.k_norm)?;
                upload_f32_arena(
                    &mut weight_arena,
                    list,
                    ring,
                    qn,
                    &load_norm_f32(&loader, &format!("{lp}.self_attn.q_norm.weight"), false)?,
                )?;
                upload_f32_arena(
                    &mut weight_arena,
                    list,
                    ring,
                    kn,
                    &load_norm_f32(&loader, &format!("{lp}.self_attn.k_norm.weight"), false)?,
                )?;
                (qn, kn)
            } else {
                (DevSlice::null(), DevSlice::null())
            };

            let o = load_linear(
                &loader,
                &format!("{lp}.self_attn.o_proj"),
                TensorDType::W4A16G128,
                fp8_block,
            )?;
            let o_w = DevSlice::from_alloc(&weight_arena, a.o_w)?;
            let o_s = DevSlice::from_alloc(&weight_arena, a.o_s)?;
            upload_bytes_arena(&mut weight_arena, list, ring, o_w, o.qweight_bytes())?;
            upload_bytes_arena(&mut weight_arena, list, ring, o_s, o.scale_bytes())?;
            let o_gs = o.global_scale();
            drop(o);

            let mlp_norm = DevSlice::from_alloc(&weight_arena, a.mlp_norm)?;
            upload_f32_arena(
                &mut weight_arena,
                list,
                ring,
                mlp_norm,
                &load_norm_f32(
                    &loader,
                    &format!("{lp}.post_attention_layernorm.weight"),
                    false,
                )?,
            )?;

            let (_, rw_f16) = load_tensor_f16_bytes(&loader, &format!("{lp}.mlp.gate.weight"))?;
            let router_w = DevSlice::from_alloc(&weight_arena, a.router_w)?;
            upload_bytes_arena(&mut weight_arena, list, ring, router_w, &rw_f16)?;

            let (router_bias, rb_vals) = if a.router_bias.size > 0 {
                let (_, rb) = loader.load_f32(&format!("{lp}.mlp.gate.bias"))?;
                let ds = DevSlice::from_alloc(&weight_arena, a.router_bias)?;
                upload_f32_arena(&mut weight_arena, list, ring, ds, &rb)?;
                (ds, Some(rb))
            } else {
                (DevSlice::null(), None)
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

            let mut lw = HybridMoeLayerWeights {
                attn_norm,
                qkv_quant: a.qkv_quant,
                qkv_w,
                qkv_s,
                qkv_gs,
                q_norm,
                k_norm,
                o_quant: a.o_quant,
                o_w,
                o_s,
                o_gs,
                mlp_norm,
                router_w,
                router_bias,
                ..Default::default()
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
                lw.hot_gu_qw = DevSlice::from_alloc(&weight_arena, a.hot_gu_qw)?;
                lw.hot_gu_sc = DevSlice::from_alloc(&weight_arena, a.hot_gu_sc)?;
                lw.hot_dn_qw = DevSlice::from_alloc(&weight_arena, a.hot_dn_qw)?;
                lw.hot_dn_sc = DevSlice::from_alloc(&weight_arena, a.hot_dn_sc)?;
                let owners = residency.slot_owner(l as u32)?;
                if gu_quant == ExpertQuant::Nvfp4G16 {
                    lw.hot_gu_gs = DevSlice::from_alloc(&weight_arena, a.hot_gu_gs)?;
                    let gs_all = gu_bank.global_scales();
                    let mut hot_gs = Vec::with_capacity(hot_cap * 2);
                    for &owner in owners.iter().take(hot_cap) {
                        let e = owner as usize;
                        hot_gs.push(gs_all.get(e * 2).copied().unwrap_or(1.0));
                        hot_gs.push(gs_all.get(e * 2 + 1).copied().unwrap_or(1.0));
                    }
                    upload_bytes_arena(
                        &mut weight_arena,
                        list,
                        ring,
                        lw.hot_gu_gs,
                        cast_slice(&hot_gs),
                    )?;
                }
                if dn_quant == ExpertQuant::Nvfp4G16 {
                    lw.hot_dn_gs = DevSlice::from_alloc(&weight_arena, a.hot_dn_gs)?;
                    let gs_all = dn_bank.global_scales();
                    let mut hot_gs = Vec::with_capacity(hot_cap);
                    for &owner in owners.iter().take(hot_cap) {
                        hot_gs.push(gs_all.get(owner as usize).copied().unwrap_or(1.0));
                    }
                    upload_bytes_arena(
                        &mut weight_arena,
                        list,
                        ring,
                        lw.hot_dn_gs,
                        cast_slice(&hot_gs),
                    )?;
                }
                if let Some(st) = stages.as_mut() {
                    upload_layer_hot_experts_from_banks(
                        l,
                        hot_cap,
                        owners,
                        &gu_bank,
                        &dn_bank,
                        lens,
                        [lw.hot_gu_qw, lw.hot_gu_sc, lw.hot_dn_qw, lw.hot_dn_sc],
                        &mut weight_arena,
                        list,
                        st,
                        &promo_events,
                        &mut promo_pending,
                    )?;
                }
            }

            if keep_cold_on_host {
                host_layers.push(OwnedLayerExperts::from_banks(gu_bank, dn_bank));
            } else {
                drop(gu_bank);
                drop(dn_bank);
                host_layers.push(OwnedLayerExperts::default());
            }
            layers.push(lw);
        }
        Ok(())
    })?;
    drop(stages);

    let mut h_slot_table = vec![-1i16; n_layers * num_experts];
    for (l, row) in h_slot_table.chunks_exact_mut(num_experts).enumerate() {
        for (e, dst) in row.iter_mut().enumerate() {
            *dst = residency.slot_of(l as u32, e as u32)?;
        }
    }

    let max_slots = opts.max_batch_size.clamp(1, MAX_HYBRID_MOE_BATCH_SIZE);
    let kv = PagedKvDevice::new_with_shared_pool(
        &ctx,
        PagedKvConfig::from_qwen3_config(&cfg, max_ctx, opts.kv_quant, opts.l2_cache_mb)?,
        max_slots,
        shared_kv_pages,
    )?;

    let embed_key = loader
        .find_first(&[
            "model.embed_tokens.weight",
            "model.language_model.embed_tokens.weight",
        ])
        .ok_or_else(|| {
            EngineError::Runtime("missing model.embed_tokens.weight in MoE HF dir".into())
        })?;
    let (_, embed_tokens_f16) = load_tensor_f16_bytes(&loader, embed_key)?;

    let has_lm_head = loader.has("lm_head.weight")
        || loader_has_nvfp4(&loader, "lm_head")
        || loader_has_prequant(&loader, "lm_head");
    let lm_prefix = if cfg.tie_word_embeddings || !has_lm_head {
        embed_key
            .strip_suffix(".weight")
            .unwrap_or("model.embed_tokens")
    } else {
        "lm_head"
    };
    let lm_packed = load_linear(&loader, lm_prefix, lm_dtype, fp8_block)?;
    let lm_head = LmHeadDevice::load_from_packed(&ctx, list, &lm_packed, MAX_VERIFY_M)?;
    drop(lm_packed);

    let ws = HybridMoeWorkspace::allocate(
        &ctx,
        list,
        &cfg,
        max_ctx,
        max_chunk_m,
        expert_bytes,
        need_qkv_planar,
        h_slot_table,
    )?;

    let cpu_threads = opts.cpu_threads;
    let cpu_engine = std::thread::spawn(move || CpuMoeEngine::new(cpu_threads))
        .join()
        .map_err(|_| EngineError::Runtime("CpuMoeEngine init panicked".into()))?;
    let model_name = hf_dir.file_name().map_or_else(
        || "qwen3-30b-a3b".into(),
        |s| s.to_string_lossy().into_owned(),
    );

    Ok(HybridMoeState {
        model_name,
        cfg,
        runtime,
        catalog,
        cpu_engine,
        expert_store: OwnedExpertStore {
            layers: host_layers,
            gu_qw_u32,
            gu_sc_bytes,
            dn_qw_u32,
            dn_sc_bytes,
        },
        embed_tokens_f16,
        gu_quant,
        dn_quant,
        lens,
        max_ctx,
        max_chunk_m,
        hot_cap,
        vram_cap_bytes,
        weight_arena,
        weight_vram_bytes,
        d_final_norm,
        layers,
        kv,
        lm_head,
        aux: AuxCaptureBuf::new(),
        ws,
        residency,
        enable_eplb: opts.enable_eplb,
        moe_top_p: opts.moe_top_p,
        moe_min_k: opts.moe_min_k as i32,
        total_layer_tokens: 0,
        hot_order_path,
        pending_promo: None,
        last_verify_routes: vec![VerifyRouteEntry::default(); n_layers * MAX_VERIFY_M],
        last_verify_pos_start: 0,
        last_verify_m: 0,
        last_verify_routes_pending: false,
        load_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "double-buffered async H2D upload across 4 contiguous expert slabs"
)]
fn upload_layer_hot_experts_from_banks(
    layer: usize,
    hot_cap: usize,
    owners: &[u32],
    gu_bank: &PackedExpertBank,
    dn_bank: &PackedExpertBank,
    lens: ExpertByteLens,
    dsts: [DevSlice; 4],
    arena: &mut DeviceArena,
    list: &mut ImmediateList,
    stages: &mut [PinnedHostBuffer; 2],
    events: &[Event; 2],
    pending: &mut [bool; 2],
) -> Result<(), EngineError> {
    let slot_idx = layer & 1;
    if pending[slot_idx] {
        events[slot_idx].wait()?;
        events[slot_idx].reset()?;
        pending[slot_idx] = false;
    }

    let gu_qw_all = gu_bank.qweight_bytes();
    let gu_sc_all = gu_bank.scale_bytes();
    let dn_qw_all = dn_bank.qweight_bytes();
    let dn_sc_all = dn_bank.scale_bytes();

    let off_gu_qw = 0usize;
    let off_gu_sc = hot_cap * lens.gu_qw;
    let off_dn_qw = off_gu_sc + hot_cap * lens.gu_sc;
    let off_dn_sc = off_dn_qw + hot_cap * lens.dn_qw;

    {
        let st = stages[slot_idx].as_bytes_mut();
        for (slot, &owner) in owners.iter().take(hot_cap).enumerate() {
            let e = owner as usize;
            st[off_gu_qw + slot * lens.gu_qw..off_gu_qw + (slot + 1) * lens.gu_qw]
                .copy_from_slice(&gu_qw_all[e * lens.gu_qw..(e + 1) * lens.gu_qw]);
            st[off_gu_sc + slot * lens.gu_sc..off_gu_sc + (slot + 1) * lens.gu_sc]
                .copy_from_slice(&gu_sc_all[e * lens.gu_sc..(e + 1) * lens.gu_sc]);
            st[off_dn_qw + slot * lens.dn_qw..off_dn_qw + (slot + 1) * lens.dn_qw]
                .copy_from_slice(&dn_qw_all[e * lens.dn_qw..(e + 1) * lens.dn_qw]);
            st[off_dn_sc + slot * lens.dn_sc..off_dn_sc + (slot + 1) * lens.dn_sc]
                .copy_from_slice(&dn_sc_all[e * lens.dn_sc..(e + 1) * lens.dn_sc]);
        }
    }

    let copies = [
        (dsts[0], off_gu_qw, hot_cap * lens.gu_qw, None),
        (dsts[1], off_gu_sc, hot_cap * lens.gu_sc, None),
        (dsts[2], off_dn_qw, hot_cap * lens.dn_qw, None),
        (
            dsts[3],
            off_dn_sc,
            hot_cap * lens.dn_sc,
            Some(&events[slot_idx]),
        ),
    ];
    for (dst, src_off, len, sig) in copies {
        dst.copy_h2d(arena, list, &stages[slot_idx], src_off, len, sig, &[])?;
    }
    pending[slot_idx] = true;
    Ok(())
}

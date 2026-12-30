//! Two-pass HuggingFace Safetensors loader for `ResidualSpec::DynamicHc` (`DHC-4`, `QSA-256`,
//! `PLE`, Mixed W3/W4 MoE, Tiered VRAM/Host/NVMe KV, and aliased `0 B` scratch workspace).

use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::kv::mflashkv::MFlashKvOverlay;
use bytemuck::cast_slice;
use xedeek_core::model_registry::WeightPrecision;
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{MemoryClass, ModelConfig, TensorDType};
use xedeek_gpu::{
    DeviceArena, DeviceBuffer, EventPool, ImmediateList, KernelCatalog, KernelUnit, L0Context,
    PinnedHostBuffer,
};
use xedeek_model_io::{
    concat_packed_linears, load_deinterleaved_q_gate, load_linear, loader_has_mxfp8,
    loader_has_nvfp4, loader_has_prequant, precision::dense_targets, probe_linear_dtype,
    require_packed_experts, CheckpointSource, HfDirManifest, HfDynamicHcMeta, SafetensorsLoader,
};
use xedeek_sys::{fs_available_bytes, host_mem_available_bytes};

use crate::arena_upload::{run_two_pass, WeightPass};
use crate::causal_target::{
    qkv_scales_equal, DenseNvfp4SeqBuf, DevSlice, ExpertByteLens, ExpertQuant, MAX_VERIFY_M,
};
use crate::gdn::load_gdn_layer_pass;
use crate::kv::paged::{KvSlotAllocator, QsaLayerKvBuffers};
use crate::kv::tiered::host_sparse::{
    alloc_host_sparse_kv_slot, host_sparse_kv_vram_cap_for_layers, FlashNextKvPool,
    HostSparseKvPlan,
};
use crate::kv::validate_zero_host_spill_dir;
use crate::kv::PrefillPlan;
use crate::linear_dispatch::WeightQuant;
use crate::model_loader::flash_budget::{
    estimate_vram_budget_slots, summarize_manifest_dhc, VramBudgetParams, WorkspaceAllocConfig,
};
use crate::model_loader::{embed_and_lm_keys, load_shared_expert_pass};
use crate::moe::{
    load_routed_experts_pass, ExpertSeedPolicy, MoeExecConfig, MoeExecutor, RoutedExpertPassSpec,
    GPU_VERIFY_TOPK, PREFILL_CHUNK_M,
};
use crate::ple::loader::load_ple_table_pass;
use crate::policy::host_memory::{ColdExpertBacking, HostMemoryInput, HostMemoryPlan};
use crate::policy::hot_order::{hot_order_cache_path, try_load_persisted_hot_order};
use crate::policy::{
    device_vram_cap, plan_nonuniform_hot_caps, ExpertResidencyConfig, ExpertResidencyTracker,
};
use crate::telemetry::step_metrics::PrecomputedStepBytes;
use crate::EngineError;

use super::super::ops::dhc::{
    DynamicHcDeviceWeights, HcLayerWeights, PackedMoeLayerWeights, PrefillParityMode,
};
use super::super::ops::dhc_exec::BatchDecodeScratch;
use super::super::ops::qsa::{QsaLayerDeviceWeights, TieredKvDevice};
use super::super::{
    alloc_dhc_workspace, args, ChannelMixerWeights, CompiledKvStore, CompiledLayerWeights,
    CompiledLoadOptions, DhcFinalWeights, TokenMixerWeights, MAX_COMPILED_BATCH_SIZE,
};
use super::{BackendParts, LoadCtx};

pub(super) const DHC_KERNEL_UNITS: &[KernelUnit] = &[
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

pub(super) const DHC_GGUF_KERNEL_UNITS: &[KernelUnit] = &[
    KernelUnit::HcQsaPle,
    KernelUnit::GatedDeltanet,
    KernelUnit::GqaRope,
    KernelUnit::W4a16Gemv,
    KernelUnit::W4a16G32Asym,
    KernelUnit::MoeW3a16,
    KernelUnit::MoeW4a16,
    KernelUnit::MoeW4a16G32Asym,
    KernelUnit::NormsRope,
    KernelUnit::EmbedSample,
    KernelUnit::FlashAttn,
];

const DEFAULT_HC_PARAMS: [f32; 24] = [
    0.25, 0.25, 0.25, 0.25, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

pub(crate) fn resolve_native_ple_proj_dtype(
    loader: &SafetensorsLoader,
    lp: &str,
    ple_l: u32,
    fb: TensorDType,
) -> TensorDType {
    let k = probe_linear_dtype(loader, &format!("{lp}{ple_l}.ple.key_proj"), fb);
    let v = probe_linear_dtype(loader, &format!("{lp}{ple_l}.ple.value_proj"), fb);
    if k == fb || v == fb {
        fb
    } else {
        k
    }
}

pub(crate) fn resolve_prefill_plan(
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

pub(crate) fn validate_dhc_zero_host_kv(
    opts: &CompiledLoadOptions,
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

pub(crate) fn load_dhc_pass(
    p: &mut WeightPass<'_>,
    rel: &str,
    meta: HfDynamicHcMeta,
    hc_norm: DevSlice,
    hidden: usize,
) -> Result<DynamicHcDeviceWeights, EngineError> {
    let (quant, hc_h) = (WeightQuant::from_tensor_dtype(meta.dtype)?, 4 * hidden);
    if quant == WeightQuant::F16 {
        if !meta.lowrank.is_multiple_of(64) {
            return Err(EngineError::InvalidInput(format!(
                "native DHC lowrank {} not multiple of 64",
                meta.lowrank
            )));
        }
        return Ok(
            args!(DynamicHcDeviceWeights; active: true, quant: quant, lowrank: meta.lowrank as i32,
            up_k_pad: meta.up_k_pad as i32, hc_norm: hc_norm,
            down: p.linear_probed(&format!("{rel}.input_mix_weight_down"), meta.dtype, meta.lowrank, hc_h)?,
            up: p.linear_probed(&format!("{rel}.input_mix_weight_up"), meta.dtype, hc_h, meta.lowrank)?,
            inject_w: p.f16_if(meta.has_inject, &format!("{rel}.block_inject_weight.weight"), 4 * hc_h)?),
        );
    }
    if !p.is_upload() {
        for bytes in [
            quant.qweight_bytes(meta.lowrank, hc_h),
            quant.scale_bytes(meta.lowrank, hc_h),
            quant.qweight_bytes(hc_h, meta.up_k_pad),
            quant.scale_bytes(hc_h, meta.up_k_pad),
            usize::from(meta.has_inject) * 8 * hc_h,
        ] {
            p.step_alloc(bytes)?;
        }
        return Ok(DynamicHcDeviceWeights::default());
    }
    let key = p.key(rel);
    let mut pk = p
        .source()?
        .load_dynamic_hc(&key, meta.dtype, meta.has_inject)?;
    if !meta.has_inject {
        pk.inject_f16 = None;
    }
    let pq = WeightQuant::from_tensor_dtype(pk.dtype)?;
    Ok(
        args!(DynamicHcDeviceWeights; active: true, quant: pq, lowrank: pk.lowrank as i32,
        up_k_pad: pk.up_k_pad as i32, hc_norm: hc_norm,
        down: p.raw_linear(pq, pk.lowrank, hc_h, &pk.down_qw, &pk.down_sc)?,
        up: p.raw_linear(pq, hc_h, pk.up_k_pad, &pk.up_qw, &pk.up_sc)?,
        inject_w: p.opt_slice(pk.inject_f16.as_deref())?),
    )
}

type AuxPlan = Result<(usize, usize), (DevSlice, DevSlice)>;

fn plan_qsa_aux(
    p: &mut WeightPass<'_>,
    key: &str,
    (rows, h): (usize, usize),
    (qkv_dt, fb, allow_concat): (TensorDType, TensorDType, bool),
    (cw, cs): (&mut usize, &mut usize),
) -> Result<AuxPlan, EngineError> {
    let dt = p.source()?.probe_linear_dtype(key, fb)?;
    let q = WeightQuant::from_tensor_dtype(dt)?;
    let (wb, sb) = (q.qweight_bytes(rows, h), q.scale_bytes(rows, h));
    if allow_concat && qkv_dt == TensorDType::W4A16G128 && dt == qkv_dt {
        let off = (*cw, *cs);
        (*cw, *cs) = (*cw + wb, *cs + sb);
        Ok(Ok(off))
    } else {
        Ok(Err((p.alloc_slice(wb)?, p.alloc_slice(sb)?)))
    }
}

fn resolve_aux(o: Option<AuxPlan>, bw: DevSlice, bs: DevSlice) -> (bool, DevSlice, DevSlice) {
    match o {
        Some(Ok((ow, os))) => (true, bw.offset_bytes(ow), bs.offset_bytes(os)),
        Some(Err((w, s))) => (false, w, s),
        None => (false, DevSlice::null(), DevSlice::null()),
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "single two-pass QSA QKV/gate/indexer weight layout + upload"
)]
pub(crate) fn load_qsa_layer_pass(
    p: &mut WeightPass<'_>,
    cfg: &ModelConfig,
    (fb, fp8): (TensorDType, (usize, usize)),
    qsa_idx: usize,
    allow_idx: bool,
) -> Result<QsaLayerDeviceWeights, EngineError> {
    let source = p.source()?;
    let (h, hd, q_dim) = (
        cfg.hidden_size as usize,
        cfg.head_dim as usize,
        cfg.q_dim() as usize,
    );
    let (qp, kp, vp) = (
        p.key("self_attn.q_proj").into_owned(),
        p.key("self_attn.k_proj").into_owned(),
        p.key("self_attn.v_proj").into_owned(),
    );
    let qkv_dt = source.probe_qkv_dtype(&qp, &kp, &vp, fb)?;
    let qkv_q = WeightQuant::from_tensor_dtype(qkv_dt)?;
    let (mut cw, mut cs) = (
        qkv_q.qweight_bytes(cfg.qkv_dim() as usize, h),
        qkv_q.scale_bytes(cfg.qkv_dim() as usize, h),
    );
    let has_gate = cfg.mixer.attn_gate_type != xedeek_core::AttnGateType::None;
    let gp = has_gate
        .then(|| plan_qsa_aux(p, &qp, (q_dim, h), (qkv_dt, fb, true), (&mut cw, &mut cs)))
        .transpose()?;
    let idx_p = p.key("self_attn.indexer.index_qk_proj").into_owned();
    let has_idx = allow_idx
        && cfg.mixer.qsa_indexer_heads > 0
        && ["weight", "qweight", "weight_packed"]
            .iter()
            .any(|s| source.has(&format!("{idx_p}.{s}")));
    let ip = has_idx
        .then(|| {
            let rows =
                ((cfg.mixer.qsa_indexer_heads + 1) * cfg.mixer.qsa_indexer_head_dim) as usize;
            plan_qsa_aux(
                p,
                &idx_p,
                (rows, h),
                (qkv_dt, fb, gp.is_none_or(|g| g.is_ok())),
                (&mut cw, &mut cs),
            )
        })
        .transpose()?;
    let (qkv_w, qkv_s) = (p.alloc_slice(cw)?, p.alloc_slice(cs)?);
    let ((gate_concat, gate_w, gate_s), (idx_concat, idx_qk_w, idx_qk_s)) =
        (resolve_aux(gp, qkv_w, qkv_s), resolve_aux(ip, qkv_w, qkv_s));
    let mut out = QsaLayerDeviceWeights {
        qsa_idx,
        qkv_quant: qkv_q,
        qkv_w,
        qkv_s,
        gate_concat,
        gate_w,
        gate_s,
        idx_concat,
        idx_qk_w,
        idx_qk_s,
        ..Default::default()
    };
    if p.is_upload() {
        let (qkv_p, gate_p) = if has_gate {
            if let Some(loader) = source.as_safetensors() {
                let (qo, g) = load_deinterleaved_q_gate(
                    loader,
                    &qp,
                    cfg.num_attention_heads as usize,
                    hd,
                    fb,
                    fp8,
                )?;
                (
                    concat_packed_linears(&[
                        qo,
                        load_linear(loader, &kp, fb, fp8)?,
                        load_linear(loader, &vp, fb, fp8)?,
                    ])?,
                    Some(g),
                )
            } else {
                let gate_dt = source.probe_linear_dtype(&qp, fb)?;
                let (qo, g) = source.load_deinterleaved_q_gate(
                    &qp,
                    cfg.num_attention_heads as usize,
                    hd,
                    h,
                    qkv_dt,
                    gate_dt,
                )?;
                (
                    concat_packed_linears(&[
                        qo,
                        source.load_linear_with_target_dtype(&kp, qkv_dt, fp8)?,
                        source.load_linear_with_target_dtype(&vp, qkv_dt, fp8)?,
                    ])?,
                    Some(g),
                )
            }
        } else {
            (source.load_fused_qkv(&qp, &kp, &vp, fb, fp8)?, None)
        };
        (out.qkv_quant, _) = p.packed_at(qkv_w, qkv_s, &qkv_p)?;
        out.qkv_gs = qkv_p.qkv_global_scales();
        p.need_qkv_planar |=
            out.qkv_quant == WeightQuant::Nvfp4G16 && !qkv_scales_equal(out.qkv_gs);
        if let Some(gp) = gate_p {
            (out.gate_quant, out.gate_gs) = p.packed_at(gate_w, gate_s, &gp)?;
        }
    }
    if has_idx {
        if p.is_upload() {
            let ip = source.load_linear(&idx_p, fb, fp8)?;
            (out.idx_qk_quant, out.idx_qk_gs) = p.packed_at(idx_qk_w, idx_qk_s, &ip)?;
        }
        let (ihd, ih) = (
            cfg.mixer.qsa_indexer_head_dim as usize,
            cfg.mixer.qsa_indexer_heads as usize,
        );
        out.idx_q_norm = p.norm("self_attn.indexer.q_layernorm.weight", true, ihd)?;
        out.idx_k_norm = p.norm("self_attn.indexer.k_layernorm.weight", true, ihd)?;
        out.idx_wt = p.slice(&vec![1.0f32; ih])?;
    }
    out.q_norm = p.norm_if(
        source.has(&p.key("self_attn.q_norm.weight")),
        "self_attn.q_norm.weight",
        true,
        hd,
    )?;
    out.k_norm = p.norm_if(
        source.has(&p.key("self_attn.k_norm.weight")),
        "self_attn.k_norm.weight",
        true,
        hd,
    )?;
    out.o_proj = p.linear_probed("self_attn.o_proj", fb, h, q_dim)?;
    Ok(out)
}

fn load_hc_weights(
    p: &mut WeightPass<'_>,
    rel: &str,
    fallback_norm: &str,
    dm: Option<HfDynamicHcMeta>,
    h: usize,
) -> Result<HcLayerWeights, EngineError> {
    let (key, elems) = if dm.is_some() {
        (format!("{rel}.hc_norm.weight"), 4 * h)
    } else {
        (fallback_norm.to_owned(), h)
    };
    let norm = p.norm(&key, true, elems)?;
    let hc = if dm.is_some() {
        p.alloc_slice(96)?
    } else {
        p.bytes(cast_slice(&DEFAULT_HC_PARAMS))?
    };
    let dhc = match dm {
        Some(dm) => load_dhc_pass(p, rel, dm, norm, h)?,
        None => DynamicHcDeviceWeights::default(),
    };
    Ok(HcLayerWeights {
        norm,
        hc_pre: hc,
        hc_post: hc.offset_bytes(16),
        hc_res: hc.offset_bytes(32),
        dhc,
    })
}

fn alloc_tiered_kv_device(
    cfg: &ModelConfig,
    num_kv_layers: usize,
    (ctx, list): (&L0Context, &mut ImmediateList),
    (max_ctx, spill_root): (usize, &Path),
    opts: &CompiledLoadOptions,
    mflashkv_overlay: Option<Arc<MFlashKvOverlay>>,
) -> Result<(TieredKvDevice, Option<BatchDecodeScratch>), EngineError> {
    let n_slots = opts.max_batch_size.clamp(1, MAX_COMPILED_BATCH_SIZE);
    let floor = host_sparse_kv_vram_cap_for_layers(num_kv_layers);
    let (plan_ctx, host_sparse) = if opts.zero_host_kv {
        (max_ctx.min(floor), false)
    } else {
        (max_ctx, max_ctx > floor)
    };
    let plan = HostSparseKvPlan::plan_with_layers(cfg, num_kv_layers, plan_ctx, host_sparse)?;
    let (vl, dev) = (plan.vram_layout, |n| DeviceBuffer::alloc_aligned(ctx, n));
    let (db, sb) = (
        vl.data_bytes_per_layer * n_slots,
        vl.scale_elems_per_layer * 2 * n_slots,
    );
    let kv_layers: Vec<_> = (0..vl.num_kv_layers)
        .map(|_| Ok(args!(QsaLayerKvBuffers; k_pages: dev(db)?, v_pages: dev(db)?, k_scales: dev(sb)?, v_scales: dev(sb)?)))
        .collect::<Result<_, EngineError>>()?;
    let pt_vals: Vec<i32> = (0..vl.max_pages as i32).collect();
    let pt_b: &[u8] = cast_slice(&pt_vals);
    let mut pt_stage = PinnedHostBuffer::alloc_aligned(ctx, pt_b.len())?;
    pt_stage.write_bytes(pt_b)?;
    let (mut d_kv_page_tables, mut host_sparse_kv) =
        (Vec::with_capacity(n_slots), Vec::with_capacity(n_slots));
    for _ in 0..n_slots {
        let mut d_pt = dev(vl.page_table_bytes)?;
        list.copy_h2d(&mut d_pt, &pt_stage, pt_b.len(), None, &[])?;
        d_kv_page_tables.push(d_pt);
        host_sparse_kv.push(
            plan.host_sparse_kv
                .then(|| {
                    alloc_host_sparse_kv_slot(
                        cfg,
                        ctx,
                        list,
                        &plan,
                        max_ctx,
                        spill_root,
                        opts.qsa_nvme_threshold_tokens,
                        opts.qsa_cold_window_pages,
                        opts.l4_working_set,
                        mflashkv_overlay.clone(),
                    )
                })
                .transpose()?,
        );
    }
    if !plan.host_sparse_kv {
        list.synchronize()?;
    }
    let kv_pool = (n_slots > 1)
        .then(|| FlashNextKvPool::new(ctx, vl.max_pages * n_slots, vl.max_pages, n_slots))
        .transpose()?;
    let batch_scratch = (n_slots > 1)
        .then(|| BatchDecodeScratch::alloc(ctx, n_slots * GPU_VERIFY_TOPK * 4))
        .transpose()?;
    Ok((
        args!(TieredKvDevice; kv_layers: kv_layers, kv_quant: KvQuantMode::Q8_0,
            qsa_vram_cap_tokens: plan.vram_cap_tokens, kv_alloc: KvSlotAllocator::new(vl.max_pages)?,
            kv_pool: kv_pool, d_kv_page_tables: d_kv_page_tables, host_sparse_kv: host_sparse_kv,
            mflashkv_overlay: mflashkv_overlay, ev_qsa_sync: EventPool::new(ctx, 1)?.create_event()?,
            h_dsa_stage: None),
        batch_scratch,
    ))
}

fn needs_online_proj_quant(loader: &SafetensorsLoader, prefix: &str, target: TensorDType) -> bool {
    if target == TensorDType::F16
        || loader_has_nvfp4(loader, prefix)
        || loader_has_prequant(loader, prefix)
    {
        return false;
    }
    if loader_has_mxfp8(loader, prefix) {
        return target != TensorDType::Q8_0;
    }
    loader.has(&format!("{prefix}.weight"))
}

pub(crate) fn probe_dhc_dense_proj_dtype(
    loader: &SafetensorsLoader,
    layer_prefix: &str,
    fallback: TensorDType,
) -> TensorDType {
    for suffix in [
        "0.linear_attn.in_proj_qkv",
        "0.self_attn.o_proj",
        "0.mlp.shared_expert.gate_proj",
    ] {
        let key = format!("{layer_prefix}{suffix}");
        if loader.has(&format!("{key}.weight"))
            || loader_has_nvfp4(loader, &key)
            || loader_has_prequant(loader, &key)
        {
            return probe_linear_dtype(loader, &key, fallback);
        }
    }
    fallback
}

fn format_dhc_gguf_weight_precision(
    gguf: &xedeek_model_io::GgufLoader,
    gmeta: &xedeek_model_io::gguf::config::GgufArchMeta,
    man: &HfDirManifest,
    requested: WeightPrecision,
) -> String {
    let audit = xedeek_model_io::gguf::config::audit_gguf_online_quant(gguf, gmeta);
    if !audit.has_online_rtn() {
        let tag = match (man.gu_dtype, man.dn_dtype) {
            (TensorDType::W3A16G64, TensorDType::W3A16G64) => "W3A16_G64",
            (TensorDType::W4A16G32Asym, TensorDType::W4A16G32Asym) => "W4A16_G32_ASYM",
            _ => "W4A16_G128",
        };
        return format!("native (GGUF {tag})");
    }
    let mut notes = Vec::new();
    if audit.float_dense_to_q8 {
        notes.push("F32 -> Q8_0");
    }
    if audit.high_prec_moe_to_w4 {
        notes.push(if man.gu_dtype == TensorDType::W3A16G64 {
            "MoE -> W3A16_G64"
        } else {
            "MoE -> W4A16_G32_ASYM"
        });
    }
    format!("{requested} [online RTN: {}]", notes.join(", "))
}

pub(crate) fn format_dhc_weight_precision(
    src: &CheckpointSource,
    man: &HfDirManifest,
    lm_prefix: &str,
    fallback: TensorDType,
    requested: WeightPrecision,
) -> String {
    if let (Some(gguf), Some(gmeta)) = (src.as_gguf(), src.gguf_arch_meta()) {
        return format_dhc_gguf_weight_precision(gguf, gmeta, man, requested);
    }
    let Some(loader) = src.as_safetensors() else {
        return format!("{requested}");
    };
    let (nl, num_e) = (
        man.config.num_hidden_layers as usize,
        man.config.moe.num_experts as usize,
    );
    let online_experts = require_packed_experts(loader, &man.layer_prefix, nl, num_e).is_err();
    let online_dense = fallback != TensorDType::F16
        && (0..nl).any(|l| {
            let lp = format!("{}{l}", man.layer_prefix);
            let projs: &[&str] = if man.config.is_gdn_layer(l as u32) {
                &[
                    "linear_attn.in_proj_qkv",
                    "linear_attn.in_proj_z",
                    "linear_attn.out_proj",
                    "mlp.shared_expert.gate_proj",
                    "mlp.shared_expert.up_proj",
                    "mlp.shared_expert.down_proj",
                ]
            } else {
                &[
                    "self_attn.q_proj",
                    "self_attn.k_proj",
                    "self_attn.v_proj",
                    "self_attn.o_proj",
                    "mlp.shared_expert.gate_proj",
                    "mlp.shared_expert.up_proj",
                    "mlp.shared_expert.down_proj",
                ]
            };
            projs
                .iter()
                .any(|s| needs_online_proj_quant(loader, &format!("{lp}.{s}"), fallback))
        });
    let online_head = needs_online_proj_quant(loader, lm_prefix, man.lm_head_dtype);
    let online_dhc = man
        .layer_dhc
        .iter()
        .chain(&man.layer_mlp_dhc)
        .flatten()
        .chain(&man.final_dhc)
        .any(|m| m.dtype == TensorDType::Q8_0);
    let online_ple = man.ple_meta.as_ref().is_some_and(|pm| {
        needs_online_proj_quant(
            loader,
            &format!(
                "{}{}.ple.key_proj",
                man.layer_prefix, man.config.residual.ple_layer
            ),
            pm.proj_dtype,
        )
    });
    if !online_experts && !online_dense && !online_head && !online_dhc && !online_ple {
        let has_mxfp8 = loader_has_mxfp8(loader, lm_prefix)
            || loader_has_mxfp8(
                loader,
                &format!("{}0.mlp.shared_expert.gate_proj", man.layer_prefix),
            )
            || loader_has_mxfp8(
                loader,
                &format!("{}0.linear_attn.in_proj_qkv", man.layer_prefix),
            );
        let tag = match (man.gu_dtype, man.dn_dtype) {
            (TensorDType::W3A16G64, TensorDType::W4A16G128) => "W3A16/W4A16",
            (TensorDType::W3A16G64, TensorDType::W3A16G64) => "W3A16_G64",
            (TensorDType::Nvfp4G16, _) if has_mxfp8 => "NVFP4_G16+MXFP8",
            (TensorDType::Nvfp4G16, _) => "NVFP4_G16",
            _ => "W4A16_G128",
        };
        return format!("native ({tag})");
    }
    let mut notes = Vec::new();
    if online_dense {
        notes.push(format!("FP16/BF16 -> {fallback:?}"));
    }
    if online_head || online_dhc || online_ple {
        notes.push("head/DHC Q8_0".into());
    }
    if online_experts {
        notes.push("experts -> W4A16_G128".into());
    }
    format!("{requested} [online RTN: {}]", notes.join(", "))
}

pub(crate) fn prepare_native_manifest(
    man: &mut HfDirManifest,
    src: &CheckpointSource,
    opts: &CompiledLoadOptions,
) -> Result<TensorDType, EngineError> {
    xedeek_model_io::precision::validate_precision(man.family, opts.weight_precision)?;
    if let (Some(gguf), Some(gmeta)) = (src.as_gguf(), src.gguf_arch_meta()) {
        if opts.weight_precision == WeightPrecision::Native {
            xedeek_model_io::gguf::config::require_native_gguf(gguf, gmeta)?;
        }
        // GGUF dense projections probe per-tensor directly from GGUF headers; Q8_0 is the
        // representative dense budget estimate for GGUF Qwen4 checkpoints.
        return Ok(TensorDType::Q8_0);
    }
    let loader = src.as_safetensors().ok_or_else(|| {
        EngineError::Runtime("DynamicHc loading requires a Safetensors or GGUF checkpoint".into())
    })?;
    let (fallback, head) = dense_targets(opts.weight_precision);
    if matches!(
        opts.weight_precision,
        WeightPrecision::Auto | WeightPrecision::Native
    ) {
        if opts.weight_precision == WeightPrecision::Native {
            let (nl, num_e) = (
                man.config.num_hidden_layers as usize,
                man.config.moe.num_experts as usize,
            );
            require_packed_experts(loader, &man.layer_prefix, nl, num_e)?;
        }
        if man.lm_head_dtype == TensorDType::Q8_0 && !loader_has_mxfp8(loader, "lm_head") {
            man.lm_head_dtype = head;
        }
        for m in man
            .layer_dhc
            .iter_mut()
            .chain(&mut man.layer_mlp_dhc)
            .flatten()
            .chain(&mut man.final_dhc)
            .filter(|m| m.dtype == TensorDType::Q8_0)
        {
            (m.dtype, m.up_k_pad) = (TensorDType::F16, m.lowrank);
        }
        if let Some(ple) = man.ple_meta.as_mut() {
            ple.proj_dtype = resolve_native_ple_proj_dtype(
                loader,
                &man.layer_prefix,
                man.config.residual.ple_layer,
                fallback,
            );
        }
    }
    Ok(fallback)
}

#[expect(
    clippy::too_many_lines,
    reason = "single linear DHC-4 + QSA-256 + PLE + Mixed W3/W4 MoE loader assembly"
)]
pub(super) fn load_dhc_parts(
    lc: &LoadCtx<'_>,
    list: &mut ImmediateList,
    catalog: &KernelCatalog,
    man_in: &HfDirManifest,
    gdn_state_bytes_slot0: u64,
) -> Result<BackendParts, EngineError> {
    let _ = validate_dhc_zero_host_kv(lc.opts)?;
    let mut man = man_in.clone();
    let fallback = prepare_native_manifest(&mut man, lc.src, lc.opts)?;
    let cfg = lc.cfg;
    let (nl, h, inter, num_e) = (
        cfg.num_hidden_layers as usize,
        cfg.hidden_size as usize,
        cfg.moe.moe_intermediate_size as usize,
        cfg.moe.num_experts as usize,
    );
    let (lm_q, gu_q, dn_q) = (
        WeightQuant::from_tensor_dtype(man.lm_head_dtype)?,
        ExpertQuant::from_tensor_dtype(man.gu_dtype)?,
        ExpertQuant::from_tensor_dtype(man.dn_dtype)?,
    );
    let (lens, dhc_sum) = (
        ExpertByteLens::compute(gu_q, dn_q, h, inter),
        summarize_manifest_dhc(&man)?,
    );
    let (ple_mode, ple_q) = match man.ple_meta.as_ref() {
        Some(pm) => (true, WeightQuant::from_tensor_dtype(pm.proj_dtype)?),
        None => (false, WeightQuant::W4A16G128),
    };
    let vram_cap_bytes = device_vram_cap(
        lc.ctx.device_info().total_vram_bytes,
        crate::policy::DEFAULT_VRAM_HEADROOM_BYTES,
        lc.opts.vram_cap_bytes,
        lc.opts.vram_extra_reserve_bytes,
    );
    let num_qsa = nl - (0..nl).filter(|&l| cfg.is_gdn_layer(l as u32)).count();
    let hot_cap = if let Some(c) = lc.opts.hot_experts_per_layer {
        c.min(num_e)
    } else {
        let bp = args!(VramBudgetParams; max_ctx: lc.max_ctx, lm_head_quant: lm_q,
            gu_dtype: man.gu_dtype, dn_dtype: man.dn_dtype, has_dynamic_hc: dhc_sum.has_dynamic_hc,
            dhc_quant: dhc_sum.representative_quant, dhc_lowrank: dhc_sum.max_lowrank,
            dhc_up_k_pad: dhc_sum.max_up_k_pad, ple_mode: ple_mode, ple_proj_quant: ple_q,
            host_sparse_kv: lc.max_ctx > host_sparse_kv_vram_cap_for_layers(num_qsa),
            effective_vram_cap_bytes: vram_cap_bytes as usize,
            dhc_weights_bytes_override: Some(dhc_sum.total_weight_bytes));
        let dense_proj_dt = lc.src.as_safetensors().map_or(fallback, |ld| {
            probe_dhc_dense_proj_dtype(ld, &man.layer_prefix, fallback)
        });
        estimate_vram_budget_slots(
            cfg,
            &bp,
            lc.max_slots,
            WeightQuant::from_tensor_dtype(dense_proj_dt)?,
        )?
        .recommended_hot_cap
    };
    let hot_order_path = lc
        .opts
        .kv_cache_dir
        .as_deref()
        .map(|d| hot_order_cache_path(d, &man.fingerprint));
    let persisted = hot_order_path
        .as_deref()
        .and_then(|p| try_load_persisted_hot_order(p, nl, num_e));
    let persisted_counts = persisted.as_ref().and_then(|p| p.counts_by_eid.as_deref());
    let layer_hot_caps =
        plan_nonuniform_hot_caps(cfg, hot_cap, lc.opts.nonuniform_slots, persisted_counts)?;
    let mut residency = ExpertResidencyTracker::new(ExpertResidencyConfig {
        num_layers: nl as u32,
        num_experts: cfg.moe.num_experts,
        hot_capacity: hot_cap as u32,
        per_layer_hot_capacity: if layer_hot_caps.iter().any(|&c| c as usize != hot_cap) {
            layer_hot_caps.clone()
        } else {
            Vec::new()
        },
        max_swaps_per_rebalance: 2,
        ..Default::default()
    })?;
    if let Some(counts) = persisted_counts {
        residency.seed_lifetime_counts(counts, 10_000_000);
    }
    let spill_dir = lc
        .opts
        .cold_expert_spill_dir
        .clone()
        .unwrap_or_else(std::env::temp_dir);
    let tot_cold = (nl as u64)
        .saturating_mul(num_e as u64)
        .saturating_mul(lens.total_bytes() as u64);
    let (ple_b, ple_dim, ple_rows) = man.ple_meta.as_ref().map_or((0, 0, 0), |pm| {
        (
            pm.shards
                .iter()
                .map(|s| s.byte_len + s.scale_span.as_ref().map_or(0, |sc| sc.byte_len))
                .sum(),
            pm.ple_dim,
            pm.shards.iter().map(|s| s.row_count).sum(),
        )
    });
    let host_plan = HostMemoryPlan::plan(&args!(HostMemoryInput; total_cold_bytes: tot_cold,
        ple_quant: lc.opts.ple_quant, ple_bytes: ple_b, ple_dim: ple_dim, ple_total_rows: ple_rows,
        avail_ram_bytes: host_mem_available_bytes(), avail_disk_bytes: fs_available_bytes(&spill_dir),
        cold_backing_override: lc.opts.cold_expert_backing));
    let cold_spill =
        (host_plan.cold_backing == ColdExpertBacking::TmpFileMmap).then_some(spill_dir.as_path());
    let indirect = man.has_embedded_mtp
        && gu_q == ExpertQuant::W3A16G64
        && dn_q == ExpertQuant::W4A16G128
        && cold_spill.is_none()
        && !layer_hot_caps.contains(&0)
        && layer_hot_caps.iter().any(|&c| c < cfg.moe.num_experts);
    let prefill_plan =
        resolve_prefill_plan(lc.opts.prefill_parity, indirect, lc.max_slots, lc.chunk_m)?;
    if indirect {
        catalog.require_indirect_moe()?;
    }

    let (mut layers, mut dhc_hc, mut banks, mut slots) = (
        Vec::with_capacity(nl),
        Vec::with_capacity(nl),
        Vec::with_capacity(nl),
        Vec::with_capacity(nl * num_e),
    );
    let root = man.layer_prefix.strip_suffix("layers.").unwrap_or("model.");
    let fn_key = if man.final_dhc.is_some() {
        format!("{root}hyper_connection_mixer.hc_norm.weight")
    } else {
        format!("{root}norm.weight")
    };
    let lm_prefix: Cow<'_, str> = if let Some(loader) = lc.src.as_safetensors() {
        let (embed_key, lm_key) = embed_and_lm_keys(loader, cfg)?;
        Cow::Borrowed(lm_key.unwrap_or(embed_key).trim_end_matches(".weight"))
    } else if cfg.tie_word_embeddings || !lc.src.has("output.weight") {
        Cow::Borrowed("token_embd")
    } else {
        Cow::Borrowed("output")
    };
    // Keep dual-phase prefill+decode weight arena L3-cacheable (`PAT=0 WB + 2 MiB`): Arc A770
    // measurements showed `PAT=3 UC` breaks multi-Xe-core L3 weight broadcast on `pp512` (-37%).
    let arena_init = DeviceArena::for_device_with_class(lc.ctx, MemoryClass::L3ResidentState);
    let tp = run_two_pass(
        lc.ctx,
        list,
        arena_init,
        Some(lc.src),
        man.fp8_block_size,
        |p| {
            let fn_s = p.norm(
                &fn_key,
                true,
                if man.final_dhc.is_some() { 4 * h } else { h },
            )?;
            let mh_s = p.slice(&[0.25f32; 4])?;
            let lm_w = p.linear_fixed(
                &lm_prefix,
                lm_q,
                man.lm_head_dtype,
                cfg.active_lm_head_vocab as usize,
                h,
            )?;
            let fdhc = match man.final_dhc {
                Some(dm) => {
                    load_dhc_pass(p, &format!("{root}hyper_connection_mixer"), dm, fn_s, h)?
                }
                None => DynamicHcDeviceWeights::default(),
            };
            let ple_st = man
                .ple_meta
                .as_ref()
                .map(|hf_ple| {
                    load_ple_table_pass(
                        p,
                        cfg,
                        &man.layer_prefix,
                        hf_ple,
                        (
                            lc.opts.ple_quant,
                            host_plan.ple_strategy,
                            host_plan.ple_cache_sets,
                        ),
                    )
                })
                .transpose()?
                .flatten();
            layers.clear();
            dhc_hc.clear();
            banks.clear();
            slots.clear();
            let (mut gdn_seq, mut qsa_seq) = (0usize, 0usize);
            for (l, &cap) in layer_hot_caps.iter().enumerate() {
                let lp = format!("{}{l}", man.layer_prefix);
                let attn_dm = man.layer_dhc.get(l).copied().flatten();
                let mlp_dm = man.layer_mlp_dhc.get(l).copied().flatten().or(attn_dm);
                let (ahc, mhc, tm, sh, rw, rb, rw_b, rb_v) = p.with_prefix(&lp, |p| {
                    let ahc = load_hc_weights(
                        p,
                        "attn_hyper_connection",
                        "input_layernorm.weight",
                        attn_dm,
                        h,
                    )?;
                    let mhc = load_hc_weights(
                        p,
                        "mlp_hyper_connection",
                        "post_attention_layernorm.weight",
                        mlp_dm,
                        h,
                    )?;
                    let tm = if cfg.is_gdn_layer(l as u32) {
                        gdn_seq += 1;
                        TokenMixerWeights::Gdn(load_gdn_layer_pass(p, cfg, fallback, gdn_seq - 1)?)
                    } else {
                        qsa_seq += 1;
                        TokenMixerWeights::Qsa(load_qsa_layer_pass(
                            p,
                            cfg,
                            (fallback, man.fp8_block_size),
                            qsa_seq - 1,
                            true,
                        )?)
                    };
                    let sh = load_shared_expert_pass(p, cfg, fallback)?;
                    let (rw, rw_b) = p.f16_and_keep("mlp.gate.weight", num_e * h)?;
                    let has_rb = p.source()?.has(&p.key("mlp.gate.e_score_correction_bias"));
                    let (rb, rb_v) =
                        p.f32_and_keep_if(has_rb, "mlp.gate.e_score_correction_bias", num_e)?;
                    Ok((ahc, mhc, tm, sh, rw, rb, rw_b, rb_v))
                })?;
                let spec = RoutedExpertPassSpec {
                    spill_dir: cold_spill,
                    indirect_ctx: indirect.then_some(lc.ctx),
                    retain_cold_when_full: true,
                    ..RoutedExpertPassSpec::new(num_e, h, cap as usize, (gu_q, dn_q), lens)
                };
                let seed = args!(ExpertSeedPolicy::Residency; residency: &mut residency, moe_layer_idx: l,
                router_w_f16: &rw_b, router_bias: rb_v.as_deref(), persisted: persisted.as_ref(), identity_if_full: false);
                let (hot, bank) =
                    load_routed_experts_pass(p, &spec, seed, Some(&mut slots), || {
                        Ok(lc.src.load_moe_experts_layer(
                            &man.layer_prefix,
                            l,
                            num_e,
                            inter,
                            h,
                            man.moe_quant,
                            man.fp8_block_size,
                        )?)
                    })?;
                banks.extend(bank);
                dhc_hc.push([ahc, mhc]);
                layers.push(args!(CompiledLayerWeights; token_mixer: tm,
                channel_mixer: ChannelMixerWeights::PackedMoe(args!(PackedMoeLayerWeights;
                    router_w: rw, router_bias: rb, shared_expert: sh, hot_experts: hot))));
            }
            Ok((fn_s, lm_w, mh_s, fdhc, ple_st))
        },
    )?;
    if tp.need_f16_dense || lm_q == WeightQuant::F16 {
        catalog.hot_kernel(xedeek_gpu::HotKernel::DenseF16)?;
    }
    let (fn_s, lm_w, mh_s, fdhc, ple_st) = tp.value;
    let embed_tokens_f16 = lc.src.load_embed_tokens_f16()?.1;
    let nvfp4_seq = tp
        .need_nvfp4_seq
        .then(|| DenseNvfp4SeqBuf::allocate(lc.ctx, list, PREFILL_CHUNK_M.max(MAX_VERIFY_M)))
        .transpose()?;
    let mflashkv_overlay =
        MFlashKvOverlay::load_optional(lc.opts.mflashkv_overlay_path.as_deref())?.map(Arc::new);
    let (tkv, mut batch_scratch) = alloc_tiered_kv_device(
        cfg,
        num_qsa,
        (lc.ctx, list),
        (lc.max_ctx, &spill_dir),
        lc.opts,
        mflashkv_overlay,
    )?;
    let alloc_batch_moe = lc.max_slots > 1 || prefill_plan == PrefillPlan::PageTail;
    if prefill_plan == PrefillPlan::PageTail && batch_scratch.is_none() {
        batch_scratch = Some(BatchDecodeScratch::alloc(lc.ctx, GPU_VERIFY_TOPK * 4)?);
    }
    let pcie_miss_cap = if indirect || layer_hot_caps.iter().all(|&c| (c as usize) >= num_e) {
        0
    } else {
        lc.opts.pcie_miss_cap
    };
    let (ws_arena, ws) = alloc_dhc_workspace(
        cfg,
        lc.ctx,
        list,
        args!(WorkspaceAllocConfig; max_ctx: lc.max_ctx, dhc_lowrank: dhc_sum.max_lowrank,
            dhc_up_k: dhc_sum.max_up_k_pad, pcie_miss_cap: pcie_miss_cap,
            expert_bytes: lens.as_bytes_array(), need_qkv_planar: tp.need_qkv_planar,
            nvfp4_gu: gu_q == ExpertQuant::Nvfp4G16, nvfp4_dn: dn_q == ExpertQuant::Nvfp4G16),
    )?;
    let moe_cfg =
        MoeExecConfig::from_model_cfg(cfg, hot_cap, (gu_q, dn_q), lc.chunk_m, lc.opts.enable_eplb);
    let moe = MoeExecutor::new_packed(
        lc.ctx,
        list,
        moe_cfg,
        layer_hot_caps.clone(),
        residency,
        banks,
        slots,
        (pcie_miss_cap, alloc_batch_moe, lc.opts.cpu_threads),
        hot_order_path.clone(),
    )?;
    let ple_row_b = man
        .ple_meta
        .as_ref()
        .and_then(|pm| {
            pm.shards
                .first()
                .map(|s| s.dtype.total_row_bytes(pm.ple_dim) as u64)
        })
        .unwrap_or(0);
    let step_bytes = PrecomputedStepBytes::compute(
        cfg,
        KvQuantMode::Q8_0,
        tp.arena.total_allocated_bytes() as u64,
        gdn_state_bytes_slot0,
        tkv.qsa_vram_cap_tokens,
        &layer_hot_caps,
        lens.total_bytes() as u64,
        ple_row_b,
    );
    let fp = format!("{}|weights={}", man.fingerprint, lc.opts.weight_precision);
    let effective_weight_precision =
        format_dhc_weight_precision(lc.src, &man, &lm_prefix, fallback, lc.opts.weight_precision);
    Ok(args!(BackendParts;
        weight_arena: tp.arena, norm_weights: Vec::new(), layers: layers, lm_head: None,
        embed_tokens_f16: embed_tokens_f16, kv_store: CompiledKvStore::Tiered(Box::new(tkv)),
        static_bufs: Vec::new(), nvfp4_seq: nvfp4_seq, qkv_rows: cfg.qkv_dim() as usize,
        ws_flags: None, attn_res: None, wide_conns: Vec::new(), wide_readout_w: DevSlice::null(),
        dhc_hc: dhc_hc, dhc_final: DhcFinalWeights { final_norm: fn_s, mean_hc_weights: mh_s, final_dhc: fdhc, lm_head: lm_w },
        dhc_ws: Some((ws_arena, ws)), ple: ple_st.map(Box::new), prefill_plan: prefill_plan,
        step_bytes: Some(step_bytes), batch_scratch: batch_scratch, mtp: None,
        moe_exec: Some(moe), hot_order_path: hot_order_path, weight_label: "dhc_packed",
        effective_weight_precision: effective_weight_precision,
        hf_fingerprint: fp.clone(), nvme_fp: fp, nvme_stage_bytes: 0, vram_cap_bytes: vram_cap_bytes))
}

//! Shared [`CheckpointSource`] (HuggingFace Safetensors & GGUF) -> Level Zero arena loading,
//! RoPE table synthesis, embedding staging, and QKV/MLP projection dispatch helpers across runners.

use std::path::Path;

use xedeek_core::arch::{EngineRoute, ModelPlan, TensorNamingSpec};
use xedeek_core::{
    build_rope_cos_sin_f32_with_freqs, ModelConfig, RopeLlama3Params, RopeYarnParams, TensorDType,
};
use xedeek_hf::{
    inspect_model_path, loader_has_nvfp4, loader_has_prequant, CheckpointSource, HfDirManifest,
    SafetensorsLoader,
};
use xedeek_l0::{
    ComputeSink, DeviceArena, DeviceBuffer, ImmediateList, KernelCatalog, L0Context, MlaKernels,
    PinnedHostBuffer, TypedResidual,
};

use crate::arena_upload::{check_packed_shape, WeightPass};
use crate::causal_target::{qkv_scales_equal, upload_buf, DenseNvfp4SeqBuf, DevSlice};
use crate::linear_dispatch::{
    dispatch_qkv_nvfp4_arena, dispatch_shared_gu_silu, LinearWeight, LinearWeightRef, WeightQuant,
};
use crate::lm_head::LmHeadDevice;
use crate::policy::compute_auto_vram_cap_bytes;
use crate::EngineError;

/// Inspects a checkpoint directory, lowers its config into a validated [`ModelPlan`], verifies
/// `plan.route() == expected`, and opens [`CheckpointSource`] alongside the display `model_name`.
pub(crate) fn open_routed_checkpoint(
    model_path: &Path,
    expected: EngineRoute,
    default_name: &str,
) -> Result<(HfDirManifest, CheckpointSource, ModelPlan, String), EngineError> {
    let mut manifest = inspect_model_path(model_path)?;
    manifest.config.normalize_active_vocab();
    let plan = ModelPlan::from_config(&manifest.config)?;
    if plan.route() != expected {
        return Err(EngineError::Runtime(format!(
            "expected EngineRoute::{expected:?} (got {:?})",
            plan.route()
        )));
    }
    let source = CheckpointSource::open(model_path)?;
    let name = model_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(default_name)
        .to_owned();
    Ok((manifest, source, plan, name))
}

/// Inspects and routes a Safetensors checkpoint directory, passing the opened manifest, source,
/// Safetensors loader, validated [`ModelPlan`], and display name into `f`.
pub(crate) fn open_routed_safetensors<T>(
    model_path: &Path,
    expected: EngineRoute,
    default_name: &str,
    f: impl FnOnce(
        HfDirManifest,
        &CheckpointSource,
        &SafetensorsLoader,
        ModelPlan,
        String,
    ) -> Result<T, EngineError>,
) -> Result<T, EngineError> {
    let (manifest, source, plan, name) =
        open_routed_checkpoint(model_path, expected, default_name)?;
    let loader = source.as_safetensors().ok_or_else(|| {
        EngineError::Runtime(format!(
            "{default_name} requires a Safetensors checkpoint directory"
        ))
    })?;
    f(manifest, &source, loader, plan, name)
}

/// Computes `(vram_cap_bytes, hot_experts_per_layer)` for a hybrid hot/cold MoE runner.
pub(crate) fn plan_moe_vram_budget(
    ctx: &L0Context,
    fixed_vram: u64,
    per_slot_vram: u64,
    num_experts: usize,
    req_hot: Option<usize>,
    cap_override: Option<u64>,
    headroom_bytes: usize,
) -> (u64, usize) {
    let global_mem = usize::try_from(ctx.device_info().total_vram_bytes).unwrap_or(usize::MAX);
    let vram_cap = compute_auto_vram_cap_bytes(
        global_mem,
        global_mem,
        headroom_bytes,
        cap_override.map_or(0, |b| usize::try_from(b).unwrap_or(usize::MAX)),
        0,
    ) as u64;
    let auto_hot = vram_cap
        .saturating_sub(fixed_vram)
        .checked_div(per_slot_vram)
        .map_or(num_experts, |n| (n as usize).min(num_experts));
    (vram_cap, req_hot.map_or(auto_hot, |r| r.min(num_experts)))
}

/// Builds and uploads FP32 Neox RoPE `(d_rope_cos, d_rope_sin)` standalone device buffers
/// with optional `YaRN`, Llama-3.1 smooth wavelength scaling, or pre-baked `rope_freqs`.
#[expect(
    clippy::too_many_arguments,
    reason = "uploads synthesized Neox RoPE cos/sin standalone device buffers"
)]
pub(crate) fn upload_rope_tables_buf(
    ctx: &L0Context,
    list: &mut ImmediateList,
    max_ctx: usize,
    rot_dim: usize,
    theta: f32,
    yarn: Option<RopeYarnParams>,
    llama3: Option<RopeLlama3Params>,
    rope_freqs: Option<&[f32]>,
) -> Result<(DeviceBuffer, DeviceBuffer), EngineError> {
    let (cos_b, sin_b) =
        build_rope_cos_sin_f32_with_freqs(max_ctx, rot_dim, theta, yarn, llama3, rope_freqs)?;
    Ok((
        upload_buf(ctx, list, &cos_b)?,
        upload_buf(ctx, list, &sin_b)?,
    ))
}

/// Stages FP16 embedding rows for `toks` from host `embed_mmap` into `stage`, returning byte count.
pub(crate) fn stage_embed_rows(
    embed_mmap: &[u8],
    vocab_size: u32,
    hidden: usize,
    toks: &[i32],
    stage: &mut PinnedHostBuffer,
) -> Result<usize, EngineError> {
    let row_b = hidden * 2;
    let vmax = vocab_size.saturating_sub(1) as i32;
    let dst = stage.as_bytes_mut();
    for (ti, &tok) in toks.iter().enumerate() {
        let off = (tok.clamp(0, vmax) as usize) * row_b;
        let end = off + row_b;
        if end > embed_mmap.len() {
            return Err(EngineError::Runtime(
                "embed_tokens slice out of bounds".into(),
            ));
        }
        dst[ti * row_b..(ti + 1) * row_b].copy_from_slice(&embed_mmap[off..end]);
    }
    Ok(toks.len() * row_b)
}

/// Stages FP16 embedding rows for `toks` and enqueues H2D copy into `d_residual`.
#[expect(
    clippy::too_many_arguments,
    reason = "shared embedding stage + H2D upload helper across all causal runners"
)]
pub(crate) fn stage_embed_to_dev(
    embed_mmap: &[u8],
    vocab_size: u32,
    hidden: usize,
    toks: &[i32],
    stage: &mut PinnedHostBuffer,
    ws_arena: &mut DeviceArena,
    list: &mut ImmediateList,
    d_residual: DevSlice,
) -> Result<(), EngineError> {
    let embed_bytes = stage_embed_rows(embed_mmap, vocab_size, hidden, toks, stage)?;
    d_residual.copy_h2d(ws_arena, list, stage, 0, embed_bytes, None, &[])?;
    Ok(())
}

pub(crate) fn embed_and_lm_keys(
    loader: &SafetensorsLoader,
    cfg: &ModelConfig,
) -> Result<(&'static str, Option<&'static str>), EngineError> {
    let embed_key = loader
        .find_first(&[
            "model.embed_tokens.weight",
            "model.language_model.embed_tokens.weight",
        ])
        .ok_or_else(|| {
            EngineError::Runtime("missing model.embed_tokens.weight in HF directory".into())
        })?;

    let has_lm_head = loader.has("lm_head.weight")
        || loader_has_nvfp4(loader, "lm_head")
        || loader_has_prequant(loader, "lm_head");
    Ok((
        embed_key,
        (!cfg.tie_word_embeddings && has_lm_head).then_some("lm_head.weight"),
    ))
}

/// Loads FP16 host embeddings (`0 B` VRAM) and GPU `LmHeadDevice` honoring optional custom
/// [`TensorNamingSpec`] keys, target `head_dtype`, `fp8_block`, and packed shape validation.
#[expect(
    clippy::too_many_arguments,
    reason = "shared embedding + LM head loader across Safetensors, GGUF, and ModelPlan targets"
)]
pub(crate) fn load_embed_and_lm_head(
    source: &CheckpointSource,
    ctx: &L0Context,
    list: &mut ImmediateList,
    naming: Option<&TensorNamingSpec>,
    head_dtype: TensorDType,
    fp8_block: (usize, usize),
    cfg: &ModelConfig,
    max_lm_batch: usize,
) -> Result<(Vec<u8>, LmHeadDevice), EngineError> {
    let hidden = cfg.hidden_size as usize;
    let (embed_key, embed_tokens_f16) = match naming {
        Some(n) if !source.is_gguf() => (
            n.embed_key.as_str(),
            source.load_tensor_f16_bytes(&n.embed_key)?.1,
        ),
        _ => ("embed_tokens", source.load_embed_tokens_f16()?.1),
    };
    if embed_tokens_f16.len() != cfg.vocab_size as usize * hidden * 2 {
        return Err(EngineError::InvalidInput(format!(
            "{embed_key} byte len {} does not match [{}, {hidden}] FP16",
            embed_tokens_f16.len(),
            cfg.vocab_size
        )));
    }
    let (lm_name, lm_packed, expected_rows) = match naming {
        Some(n) if !source.is_gguf() => {
            let prefix = n
                .lm_head_key
                .as_deref()
                .unwrap_or(&n.embed_key)
                .trim_end_matches(".weight");
            (
                prefix,
                source.load_linear(prefix, head_dtype, fp8_block)?,
                cfg.vocab_size as usize,
            )
        }
        _ => (
            "lm_head",
            source.load_lm_head(cfg.tie_word_embeddings, head_dtype, fp8_block, None)?,
            if source.is_gguf() {
                (cfg.vocab_size as usize).next_multiple_of(64)
            } else {
                cfg.vocab_size as usize
            },
        ),
    };
    check_packed_shape(lm_name, &lm_packed, expected_rows, hidden)?;
    let active_vocab = (cfg.active_lm_head_vocab as usize).min(lm_packed.rows());
    let lm_head = LmHeadDevice::load_from_packed_with_active_vocab(
        ctx,
        list,
        &lm_packed,
        active_vocab,
        max_lm_batch,
    )?;
    Ok((embed_tokens_f16, lm_head))
}

/// Compact telemetry/fingerprint label summarizing dense head and projection weight formats.
pub(crate) fn dense_weight_label(
    head: WeightQuant,
    mut projections: impl Iterator<Item = WeightQuant>,
) -> &'static str {
    let body = projections
        .next()
        .filter(|first| projections.all(|q| q == *first));
    use WeightQuant::{Nvfp4G16 as Nv, W4A16G32Asym as W4G32, F16, Q8G128 as Q8, W4A16G128 as W4};
    match (head, body) {
        (F16, Some(F16)) => "dense_f16",
        (Q8, Some(Q8)) => "dense_q8",
        (W4, Some(W4)) => "dense_w4a16",
        (W4G32, Some(W4G32)) => "dense_w4a16_g32_asym",
        (Q8, Some(W4G32)) => "dense_w4a16_g32_asym_head_q8",
        (Nv, Some(Nv)) => "dense_nvfp4",
        (Q8, Some(W4)) => "dense_w4a16_head_q8",
        (F16, Some(W4)) => "dense_w4a16_head_f16",
        _ => "dense_mixed",
    }
}

/// Device-resident fused QKV weight with optional FP16 bias and up to three global scales.
#[derive(Debug, Clone, Copy)]
pub(crate) struct QkvWeight {
    pub(crate) quant: WeightQuant,
    pub(crate) w: DevSlice,
    pub(crate) s: DevSlice,
    pub(crate) bias: DevSlice,
    pub(crate) gs: [f32; 3],
}

impl Default for QkvWeight {
    fn default() -> Self {
        Self {
            quant: WeightQuant::W4A16G128,
            w: DevSlice::null(),
            s: DevSlice::null(),
            bias: DevSlice::null(),
            gs: [1.0; 3],
        }
    }
}

impl QkvWeight {
    /// Declarative two-pass reserve/upload for fused QKV (`q_proj` + `k_proj` + `v_proj`) and optional bias.
    pub(crate) fn load_pass(
        p: &mut WeightPass<'_>,
        lp: &str,
        qkv_dim: usize,
        hidden: usize,
        fallback: TensorDType,
    ) -> Result<Self, EngineError> {
        let (qp, kp, vp) = (
            format!("{lp}.self_attn.q_proj"),
            format!("{lp}.self_attn.k_proj"),
            format!("{lp}.self_attn.v_proj"),
        );
        let src = p.source()?;
        let has_bias = src.has(&format!("{qp}.bias"))
            || src.has(&format!("{kp}.bias"))
            || src.has(&format!("{vp}.bias"));
        let (aw, as_, ab) = if p.is_upload() {
            (p.step_alloc(0)?, p.step_alloc(0)?, p.step_alloc(0)?)
        } else {
            let q = WeightQuant::from_tensor_dtype(src.probe_qkv_dtype(&qp, &kp, &vp, fallback)?)?;
            (
                p.step_alloc(q.qweight_bytes(qkv_dim, hidden))?,
                p.step_alloc(q.scale_bytes(qkv_dim, hidden))?,
                p.step_alloc(if has_bias { qkv_dim * 2 } else { 0 })?,
            )
        };
        if !p.is_upload() {
            return Ok(Self::default());
        }
        let qkv = src.load_fused_qkv(&qp, &kp, &vp, fallback, p.fp8_block())?;
        check_packed_shape(&format!("{lp}.self_attn.qkv"), &qkv, qkv_dim, hidden)?;
        let w = p.upload_alloc(aw, qkv.qweight_bytes())?;
        let s = p.upload_alloc(as_, qkv.scale_bytes())?;
        let bias = if has_bias {
            let b_bytes = src
                .load_fused_qkv_bias_f16(&qp, &kp, &vp)?
                .ok_or_else(|| EngineError::Runtime(format!("missing fused QKV bias for {lp}")))?;
            p.upload_alloc(ab, &b_bytes)?
        } else {
            DevSlice::null()
        };
        let quant = WeightQuant::from_tensor_dtype(qkv.dtype())?;
        let gs = qkv.qkv_global_scales();
        p.need_qkv_planar |= quant == WeightQuant::Nvfp4G16 && !qkv_scales_equal(gs);
        p.need_f16_dense |= quant == WeightQuant::F16;
        Ok(Self {
            quant,
            w,
            s,
            bias,
            gs,
        })
    }

    /// Dispatches fused QKV projection (`m >= 1`) with optional fused `Q8_0` FP16 bias or planar NVFP4 scratch.
    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches W4A16/W4A16G32Asym/Q8/NVFP4 QKV projection with optional bias or planar scratch"
    )]
    pub(crate) fn dispatch_arena<S: ComputeSink + ?Sized>(
        &self,
        catalog: &KernelCatalog,
        weight_arena: &DeviceArena,
        ws_arena: &mut DeviceArena,
        sink: &mut S,
        d_norm: DevSlice,
        d_qkv: DevSlice,
        d_qkv_planar: DevSlice,
        m: i32,
        q_dim: i32,
        kv_dim: i32,
        hidden: i32,
    ) -> Result<(), EngineError> {
        let qkv_dim = q_dim + 2 * kv_dim;
        let (m_u, qkv_u, h_u) = (m as usize, qkv_dim as usize, hidden as usize);
        if self.bias.addr() != 0 {
            let lw = LinearWeight {
                quant: self.quant,
                w: self.w,
                s: self.s,
                global_scale: self.gs[0],
                out_features: qkv_dim,
                in_features: hidden,
            };
            lw.linear_q8_bias_residual(
                catalog,
                sink,
                weight_arena,
                ws_arena,
                (d_norm, d_qkv, self.bias, false),
                m,
            )?;
        } else if self.quant == WeightQuant::Nvfp4G16 {
            dispatch_qkv_nvfp4_arena(
                catalog,
                ws_arena,
                sink,
                d_norm.addr(),
                self.w.addr(),
                self.s.addr(),
                self.gs,
                d_qkv,
                (d_qkv_planar.addr() != 0).then_some(d_qkv_planar),
                m,
                q_dim,
                kv_dim,
                hidden,
            )?;
        } else {
            let mut scope = ws_arena.disjoint_scope();
            let x = d_norm.borrow_ref::<u16>(&mut scope, m_u * h_u)?;
            let out = d_qkv.borrow_mut::<u16>(&mut scope, m_u * qkv_u)?;
            LinearWeightRef::from_slices(
                self.quant,
                weight_arena,
                self.w,
                self.s,
                self.gs[0],
                qkv_dim,
                hidden,
            )?
            .dispatch(catalog, sink, x, out, TypedResidual::None, m)?;
        }
        Ok(())
    }
}

/// Device-resident dense SwiGLU MLP weights (`gate_up` + `down`).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct DenseMlpWeights {
    pub(crate) gate_up_quant: WeightQuant,
    pub(crate) gate_up_w: DevSlice,
    pub(crate) gate_up_s: DevSlice,
    pub(crate) gate_up_gs: DevSlice,
    pub(crate) down: LinearWeight,
}

impl DenseMlpWeights {
    /// Declarative two-pass reserve/upload for fused `gate_up` + `down` MLP weights.
    pub(crate) fn load_pass(
        p: &mut WeightPass<'_>,
        lp: &str,
        inter: usize,
        hidden: usize,
        fallback: TensorDType,
    ) -> Result<Self, EngineError> {
        let (gp, up_p, dp) = (
            format!("{lp}.mlp.gate_proj"),
            format!("{lp}.mlp.up_proj"),
            format!("{lp}.mlp.down_proj"),
        );
        let src = p.source()?;
        let (aw, as_, alloc_gs) = if p.is_upload() {
            (p.step_alloc(0)?, p.step_alloc(0)?, p.step_alloc(0)?)
        } else {
            let q = WeightQuant::from_tensor_dtype(src.probe_gate_up_dtype(&gp, &up_p, fallback)?)?;
            p.need_mlp_up |= q == WeightQuant::Q8G128;
            (
                p.step_alloc(q.qweight_bytes(2 * inter, hidden))?,
                p.step_alloc(q.scale_bytes(2 * inter, hidden))?,
                p.step_alloc(if q == WeightQuant::Nvfp4G16 { 8 } else { 0 })?,
            )
        };
        let (gate_up_quant, gate_up_w, gate_up_s, gate_up_gs) = if p.is_upload() {
            let gu = src.load_fused_gate_up(&gp, &up_p, fallback, p.fp8_block())?;
            check_packed_shape(&format!("{lp}.mlp.gate_up"), &gu, 2 * inter, hidden)?;
            let w = p.upload_alloc(aw, gu.qweight_bytes())?;
            let s = p.upload_alloc(as_, gu.scale_bytes())?;
            let q = WeightQuant::from_tensor_dtype(gu.dtype())?;
            let gs = p.upload_alloc(alloc_gs, bytemuck::cast_slice(&gu.gate_up_global_scales()))?;
            p.need_nvfp4_seq |= q == WeightQuant::Nvfp4G16;
            p.need_f16_dense |= q == WeightQuant::F16;
            p.need_mlp_up |= q == WeightQuant::Q8G128;
            (q, w, s, gs)
        } else {
            (
                WeightQuant::W4A16G128,
                DevSlice::null(),
                DevSlice::null(),
                DevSlice::null(),
            )
        };
        let down = p.linear_probed(&dp, fallback, hidden, inter)?;
        Ok(Self {
            gate_up_quant,
            gate_up_w,
            gate_up_s,
            gate_up_gs,
            down,
        })
    }

    /// Runs `gate_up+SwiGLU -> down(d_mlp_mid) + d_res_add -> d_out` from pre-normalized `d_norm`.
    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches dense MLP gate_up+SwiGLU and down projection across all 4 quant formats"
    )]
    pub(crate) fn dispatch_from_norm<S: ComputeSink + ?Sized>(
        &self,
        catalog: &KernelCatalog,
        weight_arena: &DeviceArena,
        ws_arena: &mut DeviceArena,
        sink: &mut S,
        d_norm: DevSlice,
        d_mlp_mid: DevSlice,
        d_mlp_up: Option<DevSlice>,
        d_res_add: DevSlice,
        d_out: DevSlice,
        nvfp4_seq: Option<&DenseNvfp4SeqBuf>,
        m: i32,
        hidden: i32,
        inter: i32,
    ) -> Result<(), EngineError> {
        if self.gate_up_quant == WeightQuant::Q8G128 && m > 8 {
            if let Some(up_slice) = d_mlp_up.filter(|s| s.addr() != 0) {
                let (m_u, inter_u, h_u) = (m as usize, inter as usize, hidden as usize);
                let half_qw = WeightQuant::Q8G128.qweight_bytes(inter_u, h_u);
                let half_sc = WeightQuant::Q8G128.scale_bytes(inter_u, h_u);
                {
                    let mut scope = ws_arena.disjoint_scope();
                    let x = d_norm.borrow_ref::<u16>(&mut scope, m_u * h_u)?;
                    let gate_out = d_mlp_mid.borrow_mut::<u16>(&mut scope, m_u * inter_u)?;
                    LinearWeightRef::from_slices(
                        WeightQuant::Q8G128,
                        weight_arena,
                        self.gate_up_w,
                        self.gate_up_s,
                        1.0,
                        inter,
                        hidden,
                    )?
                    .dispatch(
                        catalog,
                        sink,
                        x,
                        gate_out,
                        TypedResidual::None,
                        m,
                    )?;
                }
                {
                    let mut scope = ws_arena.disjoint_scope();
                    let x = d_norm.borrow_ref::<u16>(&mut scope, m_u * h_u)?;
                    let up_out = up_slice.borrow_mut::<u16>(&mut scope, m_u * inter_u)?;
                    LinearWeightRef::from_slices(
                        WeightQuant::Q8G128,
                        weight_arena,
                        self.gate_up_w.offset_bytes(half_qw),
                        self.gate_up_s.offset_bytes(half_sc),
                        1.0,
                        inter,
                        hidden,
                    )?
                    .dispatch(
                        catalog,
                        sink,
                        x,
                        up_out,
                        TypedResidual::None,
                        m,
                    )?;
                }
                MlaKernels::new(catalog).silu_mul_f16(
                    sink,
                    d_mlp_mid.addr(),
                    up_slice.addr(),
                    d_mlp_mid.addr(),
                    m,
                    inter,
                    None,
                    &[],
                )?;
            } else {
                dispatch_shared_gu_silu(
                    catalog,
                    sink,
                    self.gate_up_quant,
                    d_norm.addr(),
                    self.gate_up_w.addr(),
                    self.gate_up_s.addr(),
                    self.gate_up_gs.addr(),
                    nvfp4_seq,
                    d_mlp_mid.addr(),
                    m,
                    inter,
                    hidden,
                )?;
            }
        } else {
            dispatch_shared_gu_silu(
                catalog,
                sink,
                self.gate_up_quant,
                d_norm.addr(),
                self.gate_up_w.addr(),
                self.gate_up_s.addr(),
                self.gate_up_gs.addr(),
                nvfp4_seq,
                d_mlp_mid.addr(),
                m,
                inter,
                hidden,
            )?;
        }
        self.down.linear_f16_residual(
            catalog,
            sink,
            weight_arena,
            ws_arena,
            (d_mlp_mid, d_out, Some(d_res_add)),
            m,
        )?;
        Ok(())
    }

    pub(crate) fn formats(&self) -> [WeightQuant; 2] {
        [self.gate_up_quant, self.down.quant]
    }
}

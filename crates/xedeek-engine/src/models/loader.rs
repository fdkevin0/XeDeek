//! Shared [`CheckpointSource`] (HuggingFace Safetensors & GGUF) -> Level Zero arena loading,
//! RoPE table synthesis, embedding staging, and QKV/MLP projection dispatch helpers across runners.

use xedeek_core::{
    build_rope_cos_sin_f32_with_freqs, ModelConfig, RopeLlama3Params, RopeYarnParams, TensorDType,
};
use xedeek_hf::{
    load_fused_gate_up, load_fused_qkv, loader_has_nvfp4, loader_has_prequant, probe_gate_up_dtype,
    CheckpointSource, HfDirManifest, SafetensorsLoader,
};
use xedeek_l0::{
    ArenaAlloc, DeviceArena, DeviceBuffer, ImmediateList, KernelCatalog, L0Context, MiscKernels,
    MlaKernels, PinnedHostBuffer, W4a16Kernels,
};

use crate::arena_upload::{check_packed_shape, reserve_if, ArenaUploader, LinearAlloc, WeightPass};
use crate::causal_target::{
    qkv_scales_equal, upload_buf, upload_bytes_arena, with_upload_ring, DenseNvfp4SeqBuf, DevSlice,
};
use crate::linear_dispatch::{
    dispatch_linear_f16, dispatch_qkv_nvfp4_arena, dispatch_shared_gu_silu, LinearWeight,
    WeightQuant,
};
use crate::lm_head::LmHeadDevice;
use crate::EngineError;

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

/// Builds and uploads FP32 Neox RoPE `(d_rope_cos, d_rope_sin)` into pre-reserved arena slices
/// with optional `YaRN`, Llama-3.1 smooth wavelength scaling, or pre-baked `rope_freqs`.
#[expect(
    clippy::too_many_arguments,
    reason = "uploads synthesized Neox RoPE cos/sin tables into device arena slices"
)]
pub(crate) fn upload_rope_tables_arena(
    ctx: &L0Context,
    arena: &mut DeviceArena,
    list: &mut ImmediateList,
    d_cos: DevSlice,
    d_sin: DevSlice,
    max_ctx: usize,
    rot_dim: usize,
    theta: f32,
    yarn: Option<RopeYarnParams>,
    llama3: Option<RopeLlama3Params>,
    rope_freqs: Option<&[f32]>,
) -> Result<(), EngineError> {
    let (cos_b, sin_b) =
        build_rope_cos_sin_f32_with_freqs(max_ctx, rot_dim, theta, yarn, llama3, rope_freqs)?;
    with_upload_ring(ctx, list, |ring, list| {
        upload_bytes_arena(arena, list, ring, d_cos, &cos_b)?;
        upload_bytes_arena(arena, list, ring, d_sin, &sin_b)?;
        Ok(())
    })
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

/// Loads FP16 host embeddings (`0 B` VRAM) and GPU `LmHeadDevice` (resolving tied vs untied
/// `lm_head` across Safetensors and GGUF checkpoints while locking `active_vocab` to `real_vocab`).
pub(crate) fn load_embed_and_lm_head(
    source: &CheckpointSource,
    ctx: &L0Context,
    list: &mut ImmediateList,
    manifest: &HfDirManifest,
    cfg: &ModelConfig,
    max_lm_batch: usize,
) -> Result<(Vec<u8>, LmHeadDevice), EngineError> {
    let (_, embed_tokens_f16) = source.load_embed_tokens_f16()?;
    let lm_packed = source.load_lm_head(
        cfg.tie_word_embeddings,
        manifest.lm_head_dtype,
        manifest.fp8_block_size,
        None,
    )?;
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

    /// Loads and uploads fused QKV into `alloc` (retained for `eagle3.rs`).
    pub(crate) fn upload_from_hf(
        up: &mut ArenaUploader<'_>,
        lp: &str,
        alloc: LinearAlloc,
    ) -> Result<(Self, bool), EngineError> {
        let qkv = load_fused_qkv(
            up.loader,
            &format!("{lp}.self_attn.q_proj"),
            &format!("{lp}.self_attn.k_proj"),
            &format!("{lp}.self_attn.v_proj"),
            TensorDType::W4A16G128,
            up.fp8_block,
        )?;
        let w = up.bytes(alloc.w, qkv.qweight_bytes())?;
        let s = up.bytes(alloc.s, qkv.scale_bytes())?;
        let quant = WeightQuant::from_tensor_dtype(qkv.dtype())?;
        let gs = qkv.qkv_global_scales();
        let needs_planar = quant == WeightQuant::Nvfp4G16 && !qkv_scales_equal(gs);
        Ok((
            Self {
                quant,
                w,
                s,
                bias: DevSlice::null(),
                gs,
            },
            needs_planar,
        ))
    }

    /// Dispatches fused QKV projection (`m >= 1`) with optional fused `Q8_0` FP16 bias or planar NVFP4 scratch.
    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches W4A16/W4A16G32Asym/Q8/NVFP4 QKV projection with optional bias or planar scratch"
    )]
    pub(crate) fn dispatch_arena(
        &self,
        catalog: &KernelCatalog,
        ws_arena: &mut DeviceArena,
        list: &mut ImmediateList,
        d_norm: u64,
        d_qkv: DevSlice,
        d_qkv_planar: DevSlice,
        m: i32,
        q_dim: i32,
        kv_dim: i32,
        hidden: i32,
    ) -> Result<(), EngineError> {
        if let Some(bias_addr) = self.bias.opt_addr() {
            if self.quant != WeightQuant::Q8G128 {
                return Err(EngineError::Runtime(format!(
                    "QKV bias requires WeightQuant::Q8G128 (got {:?})",
                    self.quant
                )));
            }
            W4a16Kernels::new(catalog).q8_g128_linear_f16_bias_residual(
                list,
                &xedeek_l0::Q8LinearArgs {
                    x: d_norm,
                    qweight: self.w.addr,
                    scales: self.s.addr,
                    out: d_qkv.addr,
                    m,
                    out_features: q_dim + 2 * kv_dim,
                    in_features: hidden,
                    bias: Some(bias_addr),
                    residual_add: None,
                },
                None,
                &[],
            )?;
        } else if self.quant == WeightQuant::Nvfp4G16 {
            dispatch_qkv_nvfp4_arena(
                catalog,
                ws_arena,
                list,
                d_norm,
                self.w.addr,
                self.s.addr,
                self.gs,
                d_qkv,
                (d_qkv_planar.addr != 0).then_some(d_qkv_planar),
                m,
                q_dim,
                kv_dim,
                hidden,
            )?;
        } else {
            dispatch_linear_f16(
                catalog,
                list,
                self.quant,
                d_norm,
                self.w.addr,
                self.s.addr,
                self.gs[0],
                d_qkv.addr,
                m,
                q_dim + 2 * kv_dim,
                hidden,
            )?;
        }
        Ok(())
    }
}

/// Pass-1 arena reservation for a dense SwiGLU MLP (retained for `eagle3.rs`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct DenseMlpAlloc {
    pub(crate) gate_up: LinearAlloc,
    pub(crate) gate_up_gs: ArenaAlloc,
    pub(crate) down: LinearAlloc,
}

/// Device-resident dense SwiGLU MLP weights (`gate_up` + `down`).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct DenseMlpWeights {
    gate_up_quant: WeightQuant,
    gate_up_w: DevSlice,
    gate_up_s: DevSlice,
    gate_up_gs: DevSlice,
    down: LinearWeight,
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

    /// Reserves dense MLP slabs (retained for `eagle3.rs`).
    pub(crate) fn reserve_probed(
        arena: &mut DeviceArena,
        loader: &SafetensorsLoader,
        lp: &str,
        inter: usize,
        hidden: usize,
    ) -> Result<DenseMlpAlloc, EngineError> {
        let gu_quant = WeightQuant::from_tensor_dtype(probe_gate_up_dtype(
            loader,
            &format!("{lp}.mlp.gate_proj"),
            &format!("{lp}.mlp.up_proj"),
            TensorDType::W4A16G128,
        ))?;
        Ok(DenseMlpAlloc {
            gate_up: LinearAlloc::reserve(arena, gu_quant, 2 * inter, hidden)?,
            gate_up_gs: reserve_if(arena, gu_quant == WeightQuant::Nvfp4G16, 8)?,
            down: LinearAlloc::reserve_probed(
                arena,
                loader,
                &format!("{lp}.mlp.down_proj"),
                TensorDType::W4A16G128,
                hidden,
                inter,
            )?,
        })
    }

    /// Loads and uploads fused `gate_up` + `down` into `alloc` (retained for `eagle3.rs`).
    pub(crate) fn upload_from_hf(
        up: &mut ArenaUploader<'_>,
        lp: &str,
        alloc: DenseMlpAlloc,
    ) -> Result<Self, EngineError> {
        let gu = load_fused_gate_up(
            up.loader,
            &format!("{lp}.mlp.gate_proj"),
            &format!("{lp}.mlp.up_proj"),
            TensorDType::W4A16G128,
            up.fp8_block,
        )?;
        Ok(Self {
            gate_up_quant: WeightQuant::from_tensor_dtype(gu.dtype())?,
            gate_up_w: up.bytes(alloc.gate_up.w, gu.qweight_bytes())?,
            gate_up_s: up.bytes(alloc.gate_up.s, gu.scale_bytes())?,
            gate_up_gs: up.bytes(
                alloc.gate_up_gs,
                bytemuck::cast_slice(&gu.gate_up_global_scales()),
            )?,
            down: up.linear(
                alloc.down,
                &format!("{lp}.mlp.down_proj"),
                TensorDType::W4A16G128,
            )?,
        })
    }

    /// Runs `rmsnorm(d_residual, mlp_norm) -> gate_up+SwiGLU -> down + d_residual`.
    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches complete dense MLP block with optional Q8 up scratch and NVFP4 sequence buffer"
    )]
    pub(crate) fn dispatch(
        &self,
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        d_residual: u64,
        mlp_norm: u64,
        d_norm: u64,
        d_mlp_mid: u64,
        d_mlp_up: Option<u64>,
        nvfp4_seq: Option<&DenseNvfp4SeqBuf>,
        m: i32,
        hidden: i32,
        inter: i32,
        eps: f32,
    ) -> Result<(), EngineError> {
        MiscKernels::new(catalog).rmsnorm(
            list,
            d_residual,
            mlp_norm,
            d_norm,
            m,
            hidden,
            eps,
            None,
            &[],
        )?;
        self.dispatch_from_norm(
            catalog, list, d_norm, d_mlp_mid, d_mlp_up, d_residual, d_residual, nvfp4_seq, m,
            hidden, inter,
        )
    }

    /// Runs `gate_up+SwiGLU -> down(d_mlp_mid) + d_res_add -> d_out` from pre-normalized `d_norm`.
    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches dense MLP gate_up+SwiGLU and down projection across all 4 quant formats"
    )]
    pub(crate) fn dispatch_from_norm(
        &self,
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        d_norm: u64,
        d_mlp_mid: u64,
        d_mlp_up: Option<u64>,
        d_res_add: u64,
        d_out: u64,
        nvfp4_seq: Option<&DenseNvfp4SeqBuf>,
        m: i32,
        hidden: i32,
        inter: i32,
    ) -> Result<(), EngineError> {
        if self.gate_up_quant == WeightQuant::Q8G128 && m > 8 {
            if let Some(up_addr) = d_mlp_up.filter(|&a| a != 0) {
                let half_qw =
                    WeightQuant::Q8G128.qweight_bytes(inter as usize, hidden as usize) as u64;
                let half_sc =
                    WeightQuant::Q8G128.scale_bytes(inter as usize, hidden as usize) as u64;
                dispatch_linear_f16(
                    catalog,
                    list,
                    WeightQuant::Q8G128,
                    d_norm,
                    self.gate_up_w.addr,
                    self.gate_up_s.addr,
                    1.0,
                    d_mlp_mid,
                    m,
                    inter,
                    hidden,
                )?;
                dispatch_linear_f16(
                    catalog,
                    list,
                    WeightQuant::Q8G128,
                    d_norm,
                    self.gate_up_w.addr + half_qw,
                    self.gate_up_s.addr + half_sc,
                    1.0,
                    up_addr,
                    m,
                    inter,
                    hidden,
                )?;
                MlaKernels::new(catalog).silu_mul_f16(
                    list,
                    d_mlp_mid,
                    up_addr,
                    d_mlp_mid,
                    m,
                    inter,
                    None,
                    &[],
                )?;
            } else {
                dispatch_shared_gu_silu(
                    catalog,
                    list,
                    self.gate_up_quant,
                    d_norm,
                    self.gate_up_w.addr,
                    self.gate_up_s.addr,
                    self.gate_up_gs.addr,
                    nvfp4_seq,
                    d_mlp_mid,
                    m,
                    inter,
                    hidden,
                )?;
            }
        } else {
            dispatch_shared_gu_silu(
                catalog,
                list,
                self.gate_up_quant,
                d_norm,
                self.gate_up_w.addr,
                self.gate_up_s.addr,
                self.gate_up_gs.addr,
                nvfp4_seq,
                d_mlp_mid,
                m,
                inter,
                hidden,
            )?;
        }
        self.down
            .linear_f16_residual(catalog, list, d_mlp_mid, d_out, m, Some(d_res_add))?;
        Ok(())
    }

    pub(crate) fn formats(&self) -> [WeightQuant; 2] {
        [self.gate_up_quant, self.down.quant]
    }
}

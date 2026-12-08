//! Shared HuggingFace Safetensors -> Level Zero arena loading, RoPE table synthesis,
//! embedding staging, and QKV/MLP projection dispatch helpers across all model runners.

use xedeek_core::{ModelConfig, TensorDType};
use xedeek_hf::{
    load_fused_gate_up, load_fused_qkv, load_linear, load_norm_f32, load_tensor_f16_bytes,
    loader_has_nvfp4, loader_has_prequant, probe_gate_up_dtype, probe_linear_dtype,
    probe_qkv_dtype, HfDirManifest, PackedLinear, SafetensorsLoader,
};
use xedeek_l0::{
    ArenaAlloc, DeviceArena, DeviceBuffer, ImmediateList, KernelCatalog, L0Context, MiscKernels,
    PinnedHostBuffer,
};

use crate::causal_target::{
    qkv_scales_equal, upload_buf, upload_bytes_arena, upload_f32_arena, with_upload_ring,
    DenseNvfp4SeqBuf, DevSlice, UploadStagingRing, ZERO_ALLOC,
};
use crate::kernels::fused_w4a16_gate_up_silu;
use crate::lm_head::{
    dispatch_dense_gate_up_swiglu_nvfp4, dispatch_linear_f16, dispatch_qkv_nvfp4_arena,
    upload_packed_linear_arena, LinearWeight, LmHeadDevice, WeightQuant,
};
use crate::EngineError;

fn build_rope_tables(max_ctx: usize, rot_dim: usize, theta: f32) -> (Vec<u8>, Vec<u8>) {
    let half = rot_dim / 2;
    let (theta_d, dim_d) = (f64::from(theta), rot_dim as f64);
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / theta_d.powf((2.0 * (i as f64)) / dim_d))
        .collect();
    let (mut cos_b, mut sin_b) = (
        Vec::with_capacity(max_ctx * half * 4),
        Vec::with_capacity(max_ctx * half * 4),
    );
    for pos in 0..max_ctx {
        let p = pos as f64;
        for &f in &inv_freq {
            let ang = p * f;
            cos_b.extend_from_slice(&(ang.cos() as f32).to_le_bytes());
            sin_b.extend_from_slice(&(ang.sin() as f32).to_le_bytes());
        }
    }
    (cos_b, sin_b)
}

/// Builds and uploads FP32 Neox RoPE `(d_rope_cos, d_rope_sin)` standalone device buffers.
pub(crate) fn upload_rope_tables_buf(
    ctx: &L0Context,
    list: &mut ImmediateList,
    max_ctx: usize,
    rot_dim: usize,
    theta: f32,
) -> Result<(DeviceBuffer, DeviceBuffer), EngineError> {
    let (cos_b, sin_b) = build_rope_tables(max_ctx, rot_dim, theta);
    Ok((
        upload_buf(ctx, list, &cos_b)?,
        upload_buf(ctx, list, &sin_b)?,
    ))
}

/// Builds and uploads FP32 Neox RoPE `(d_rope_cos, d_rope_sin)` into pre-reserved arena slices.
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
) -> Result<(), EngineError> {
    let (cos_b, sin_b) = build_rope_tables(max_ctx, rot_dim, theta);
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

/// Loads FP16 host embeddings (`0 B` VRAM) and GPU `LmHeadDevice` (resolving tied vs untied
/// `lm_head` across standard `model.*` and `model.language_model.*` prefixes).
pub(crate) fn load_embed_and_lm_head(
    loader: &SafetensorsLoader,
    ctx: &L0Context,
    list: &mut ImmediateList,
    manifest: &HfDirManifest,
    cfg: &ModelConfig,
    max_lm_batch: usize,
) -> Result<(Vec<u8>, LmHeadDevice), EngineError> {
    let embed_key = loader
        .find_first(&[
            "model.embed_tokens.weight",
            "model.language_model.embed_tokens.weight",
        ])
        .ok_or_else(|| {
            EngineError::Runtime("missing model.embed_tokens.weight in HF directory".into())
        })?;
    let (_, embed_tokens_f16) = load_tensor_f16_bytes(loader, embed_key)?;

    let has_lm_head = loader.has("lm_head.weight")
        || loader_has_nvfp4(loader, "lm_head")
        || loader_has_prequant(loader, "lm_head");
    let lm_prefix = if cfg.tie_word_embeddings || !has_lm_head {
        embed_key
            .strip_suffix(".weight")
            .unwrap_or("model.embed_tokens")
    } else {
        "lm_head"
    };
    let lm_packed = load_linear(
        loader,
        lm_prefix,
        manifest.lm_head_dtype,
        manifest.fp8_block_size,
    )?;
    let lm_head = LmHeadDevice::load_from_packed(ctx, list, &lm_packed, max_lm_batch)?;
    Ok((embed_tokens_f16, lm_head))
}

/// Reserves `bytes` in `arena` when `cond` is `true`, otherwise returns [`ZERO_ALLOC`].
#[inline]
pub(crate) fn reserve_if(
    arena: &mut DeviceArena,
    cond: bool,
    bytes: usize,
) -> Result<ArenaAlloc, EngineError> {
    if cond {
        Ok(arena.reserve(bytes)?)
    } else {
        Ok(ZERO_ALLOC)
    }
}

/// Resolves an optional `ArenaAlloc` into [`DevSlice::null()`] when `alloc == ZERO_ALLOC`.
#[inline]
pub(crate) fn opt_slice(arena: &DeviceArena, alloc: ArenaAlloc) -> Result<DevSlice, EngineError> {
    if alloc == ZERO_ALLOC {
        Ok(DevSlice::null())
    } else {
        Ok(DevSlice::from_alloc(arena, alloc)?)
    }
}

/// Scoped Pass-2 uploader bundling `(arena, list, ring, loader, fp8_block)` so model loaders
/// stream weights in concise one-line calls.
pub(crate) struct ArenaUploader<'a> {
    arena: &'a mut DeviceArena,
    list: &'a mut ImmediateList,
    ring: &'a mut UploadStagingRing,
    loader: &'a SafetensorsLoader,
    fp8_block: (usize, usize),
}

impl<'a> ArenaUploader<'a> {
    pub(crate) fn new(
        arena: &'a mut DeviceArena,
        list: &'a mut ImmediateList,
        ring: &'a mut UploadStagingRing,
        loader: &'a SafetensorsLoader,
        fp8_block: (usize, usize),
    ) -> Self {
        Self {
            arena,
            list,
            ring,
            loader,
            fp8_block,
        }
    }

    pub(crate) fn bytes(
        &mut self,
        alloc: ArenaAlloc,
        data: &[u8],
    ) -> Result<DevSlice, EngineError> {
        if alloc == ZERO_ALLOC {
            return Ok(DevSlice::null());
        }
        let dst = DevSlice::from_alloc(self.arena, alloc)?;
        upload_bytes_arena(self.arena, self.list, self.ring, dst, data)?;
        Ok(dst)
    }

    pub(crate) fn f32(&mut self, key: &str, alloc: ArenaAlloc) -> Result<DevSlice, EngineError> {
        if alloc == ZERO_ALLOC {
            return Ok(DevSlice::null());
        }
        let dst = DevSlice::from_alloc(self.arena, alloc)?;
        upload_f32_arena(
            self.arena,
            self.list,
            self.ring,
            dst,
            &self.loader.load_f32(key)?.1,
        )?;
        Ok(dst)
    }

    pub(crate) fn f16(&mut self, key: &str, alloc: ArenaAlloc) -> Result<DevSlice, EngineError> {
        if alloc == ZERO_ALLOC {
            return Ok(DevSlice::null());
        }
        let (_, bytes) = load_tensor_f16_bytes(self.loader, key)?;
        self.bytes(alloc, &bytes)
    }

    pub(crate) fn norm(
        &mut self,
        key: &str,
        zero_centered: bool,
        alloc: ArenaAlloc,
    ) -> Result<DevSlice, EngineError> {
        if alloc == ZERO_ALLOC {
            return Ok(DevSlice::null());
        }
        let dst = DevSlice::from_alloc(self.arena, alloc)?;
        let w = load_norm_f32(self.loader, key, zero_centered)?;
        upload_f32_arena(self.arena, self.list, self.ring, dst, &w)?;
        Ok(dst)
    }

    pub(crate) fn packed(
        &mut self,
        alloc: LinearAlloc,
        packed: &PackedLinear,
    ) -> Result<LinearWeight, EngineError> {
        let w = DevSlice::from_alloc(self.arena, alloc.w)?;
        let s = DevSlice::from_alloc(self.arena, alloc.s)?;
        upload_packed_linear_arena(self.arena, self.list, self.ring, packed, w, s)
    }

    pub(crate) fn linear(
        &mut self,
        alloc: LinearAlloc,
        prefix: &str,
        fallback: TensorDType,
    ) -> Result<LinearWeight, EngineError> {
        let packed = load_linear(self.loader, prefix, fallback, self.fp8_block)?;
        self.packed(alloc, &packed)
    }
}

/// Pass-1 arena reservation for a quantized [`LinearWeight`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct LinearAlloc {
    pub(crate) w: ArenaAlloc,
    pub(crate) s: ArenaAlloc,
}

impl LinearAlloc {
    /// Reserves weight and scale slabs for an explicit [`WeightQuant`].
    pub(crate) fn reserve(
        arena: &mut DeviceArena,
        quant: WeightQuant,
        rows: usize,
        cols: usize,
    ) -> Result<Self, EngineError> {
        Ok(Self {
            w: arena.reserve(quant.qweight_bytes(rows, cols))?,
            s: arena.reserve(quant.scale_bytes(rows, cols))?,
        })
    }

    /// Probes the tensor's HF dtype (falling back to `fallback`) and reserves weight + scale slabs.
    pub(crate) fn reserve_probed(
        arena: &mut DeviceArena,
        loader: &SafetensorsLoader,
        prefix: &str,
        fallback: TensorDType,
        rows: usize,
        cols: usize,
    ) -> Result<Self, EngineError> {
        let quant = WeightQuant::from_tensor_dtype(probe_linear_dtype(loader, prefix, fallback))?;
        Self::reserve(arena, quant, rows, cols)
    }
}

/// Device-resident fused QKV weight supporting `W4A16G128`, `Q8G128`, and 3-scale `Nvfp4G16`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct QkvWeight {
    pub(crate) quant: WeightQuant,
    pub(crate) w: DevSlice,
    pub(crate) s: DevSlice,
    pub(crate) gs: [f32; 3],
}

impl Default for QkvWeight {
    fn default() -> Self {
        Self {
            quant: WeightQuant::W4A16G128,
            w: DevSlice::null(),
            s: DevSlice::null(),
            gs: [1.0; 3],
        }
    }
}

impl QkvWeight {
    /// Reserves fused QKV slabs by probing `q_proj`/`k_proj`/`v_proj` dtypes.
    pub(crate) fn reserve_probed(
        arena: &mut DeviceArena,
        loader: &SafetensorsLoader,
        lp: &str,
        qkv_dim: usize,
        hidden: usize,
    ) -> Result<LinearAlloc, EngineError> {
        let quant = WeightQuant::from_tensor_dtype(probe_qkv_dtype(
            loader,
            &format!("{lp}.self_attn.q_proj"),
            &format!("{lp}.self_attn.k_proj"),
            &format!("{lp}.self_attn.v_proj"),
            TensorDType::W4A16G128,
        ))?;
        LinearAlloc::reserve(arena, quant, qkv_dim, hidden)
    }

    /// Loads and uploads fused QKV into `alloc`, returning `(QkvWeight, needs_qkv_planar_scratch)`.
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
        Ok((Self { quant, w, s, gs }, needs_planar))
    }

    /// Dispatches fused QKV projection (`m >= 1`) with optional planar NVFP4 scratch for `m > 8`.
    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches W4A16/Q8/NVFP4 QKV projection with optional planar arena scratch"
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
        if self.quant == WeightQuant::Nvfp4G16 {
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

/// Pass-1 arena reservation for a dense SwiGLU MLP (`gate_up` + `down`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct DenseMlpAlloc {
    pub(crate) gate_up: LinearAlloc,
    pub(crate) gate_up_gs: ArenaAlloc,
    pub(crate) down: LinearAlloc,
}

/// Device-resident dense SwiGLU MLP weights (`gate_up` + `down`) supporting `W4A16G128` and `Nvfp4G16`.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct DenseMlpWeights {
    gate_up_quant: WeightQuant,
    gate_up_w: DevSlice,
    gate_up_s: DevSlice,
    gate_up_gs: DevSlice,
    down: LinearWeight,
}

impl DenseMlpWeights {
    /// Reserves dense MLP slabs by probing `mlp.gate_proj`, `mlp.up_proj`, and `mlp.down_proj`.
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
        let gate_up = LinearAlloc::reserve(arena, gu_quant, 2 * inter, hidden)?;
        let gate_up_gs = reserve_if(arena, gu_quant == WeightQuant::Nvfp4G16, 8)?;
        let down = LinearAlloc::reserve_probed(
            arena,
            loader,
            &format!("{lp}.mlp.down_proj"),
            TensorDType::W4A16G128,
            hidden,
            inter,
        )?;
        Ok(DenseMlpAlloc {
            gate_up,
            gate_up_gs,
            down,
        })
    }

    /// Loads and uploads fused `gate_up` + `down` into `alloc`.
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
        let gate_up_w = up.bytes(alloc.gate_up.w, gu.qweight_bytes())?;
        let gate_up_s = up.bytes(alloc.gate_up.s, gu.scale_bytes())?;
        let gate_up_quant = WeightQuant::from_tensor_dtype(gu.dtype())?;
        let gate_up_gs = up.bytes(
            alloc.gate_up_gs,
            bytemuck::cast_slice(&gu.gate_up_global_scales()),
        )?;
        let down = up.linear(
            alloc.down,
            &format!("{lp}.mlp.down_proj"),
            TensorDType::W4A16G128,
        )?;
        Ok(Self {
            gate_up_quant,
            gate_up_w,
            gate_up_s,
            gate_up_gs,
            down,
        })
    }

    /// Runs `rmsnorm(d_residual, mlp_norm) -> gate_up+SwiGLU -> down + d_residual`.
    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches complete dense MLP block with optional NVFP4 sequence buffer"
    )]
    pub(crate) fn dispatch(
        &self,
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        d_residual: u64,
        mlp_norm: u64,
        d_norm: u64,
        d_mlp_mid: u64,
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
            catalog, list, d_norm, d_mlp_mid, d_residual, d_residual, nvfp4_seq, m, hidden, inter,
        )
    }

    /// Runs `gate_up+SwiGLU -> down(d_mlp_mid) + d_res_add -> d_out` from pre-normalized `d_norm`.
    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches dense MLP gate_up+SwiGLU and down projection with explicit residual output"
    )]
    pub(crate) fn dispatch_from_norm(
        &self,
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        d_norm: u64,
        d_mlp_mid: u64,
        d_res_add: u64,
        d_out: u64,
        nvfp4_seq: Option<&DenseNvfp4SeqBuf>,
        m: i32,
        hidden: i32,
        inter: i32,
    ) -> Result<(), EngineError> {
        if self.gate_up_quant == WeightQuant::Nvfp4G16 {
            let seq =
                nvfp4_seq.ok_or_else(|| EngineError::Runtime("missing DenseNvfp4SeqBuf".into()))?;
            dispatch_dense_gate_up_swiglu_nvfp4(
                catalog,
                list,
                d_norm,
                self.gate_up_w.addr,
                self.gate_up_s.addr,
                self.gate_up_gs.addr,
                seq,
                d_mlp_mid,
                m,
                inter,
                hidden,
            )?;
        } else {
            fused_w4a16_gate_up_silu(
                catalog,
                list,
                d_norm,
                self.gate_up_w.addr,
                self.gate_up_s.addr,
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

    #[must_use]
    pub(crate) fn gate_up_is_nvfp4(&self) -> bool {
        self.gate_up_quant == WeightQuant::Nvfp4G16
    }

    #[must_use]
    pub(crate) fn is_nvfp4(&self) -> bool {
        self.gate_up_quant == WeightQuant::Nvfp4G16 || self.down.quant == WeightQuant::Nvfp4G16
    }
}

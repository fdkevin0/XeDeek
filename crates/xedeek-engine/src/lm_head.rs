//! Shared LM head (`W4A16G128`, `Q8_0`, `NVFP4_G16`) execution for single-token decode and `M<=16` Top-64 verify.

pub use xedeek_core::WeightQuant;

use xedeek_core::TensorDType;
use xedeek_hf::PackedLinear;
use xedeek_l0::{
    ComputeSink, DeviceArena, DeviceBuffer, GroupCount, GroupSize, HotKernel, ImmediateList,
    KernelCatalog, KernelUnit, L0Context, L0Error, L0Result, LaunchArgs, PinnedHostBuffer,
};

use crate::causal_target::{
    argmax_tie_smallest, nvfp4_qkv_part_byte_offsets, qkv_scales_equal, upload_bytes_arena,
    with_upload_ring, DenseNvfp4SeqBuf, DevSlice, ExpertQuant, UploadStagingRing,
};
use crate::EngineError;

/// Device-resident quantized linear projection weight `[out_features, in_features]`.
#[derive(Debug, Clone, Copy)]
pub struct LinearWeight {
    /// Quantization format (`W4A16G128`, `Q8G128`, or `Nvfp4G16`).
    pub quant: WeightQuant,
    /// Packed quantized weight device slice.
    pub w: DevSlice,
    /// Group scale device slice (FP16 for W4A16/Q8, FP8 E4M3FN for NVFP4).
    pub s: DevSlice,
    /// Per-tensor FP32 global scale (`weight_scale_2`) for `Nvfp4G16` (`1.0` otherwise).
    pub global_scale: f32,
    /// Output projection width (`N`).
    pub out_features: i32,
    /// Input projection width (`K`).
    pub in_features: i32,
}

impl Default for LinearWeight {
    fn default() -> Self {
        Self {
            quant: WeightQuant::W4A16G128,
            w: DevSlice::null(),
            s: DevSlice::null(),
            global_scale: 1.0,
            out_features: 0,
            in_features: 0,
        }
    }
}

/// Uploads a [`PackedLinear`]'s weight and scale bytes into `(w_dst, s_dst)` and returns a
/// [`LinearWeight`] ready for kernel dispatch.
pub(crate) fn upload_packed_linear_arena(
    arena: &mut DeviceArena,
    list: &mut ImmediateList,
    ring: &mut UploadStagingRing,
    packed: &PackedLinear,
    w_dst: DevSlice,
    s_dst: DevSlice,
) -> Result<LinearWeight, EngineError> {
    upload_bytes_arena(arena, list, ring, w_dst, packed.qweight_bytes())?;
    upload_bytes_arena(arena, list, ring, s_dst, packed.scale_bytes())?;
    Ok(LinearWeight {
        quant: WeightQuant::from_tensor_dtype(packed.dtype())?,
        w: w_dst,
        s: s_dst,
        global_scale: packed.global_scale(),
        out_features: packed.rows() as i32,
        in_features: packed.cols() as i32,
    })
}

impl LinearWeight {
    /// Launches `out_f16[m, out_features] = x_f16[m, in_features] * W^T`.
    pub fn linear_f16<S: ComputeSink + ?Sized>(
        &self,
        catalog: &KernelCatalog,
        sink: &mut S,
        x: u64,
        out: u64,
        m: i32,
    ) -> L0Result<()> {
        self.linear_f16_residual(catalog, sink, x, out, m, None)
    }

    /// Launches `out_f16[m, out_features] = x_f16[m, in_features] * W^T + residual_add`.
    pub fn linear_f16_residual<S: ComputeSink + ?Sized>(
        &self,
        catalog: &KernelCatalog,
        sink: &mut S,
        x: u64,
        out: u64,
        m: i32,
        residual_add: Option<u64>,
    ) -> L0Result<()> {
        dispatch_linear_residual(
            catalog,
            sink,
            self.quant,
            x,
            self.w.addr,
            self.s.addr,
            self.global_scale,
            out,
            m,
            self.out_features,
            self.in_features,
            residual_add,
        )
    }
}

/// Top-K candidates returned per verified token by [`LmHeadDevice::forward_verify_topk64`].
pub const LM_VERIFY_TOPK: usize = 64;

/// Shared GPU LM head supporting `W4A16G128`, `Q8_0`, and `NVFP4_G16` weights, single-token
/// argmax/logits, and batched `M=1..=16` Top-64 verification extraction.
pub struct LmHeadDevice {
    dtype: TensorDType,
    global_scale: f32,
    vocab: usize,
    hidden: usize,
    max_batch: usize,
    d_w: DeviceBuffer,
    d_s: DeviceBuffer,
    d_logits_f16: Option<DeviceBuffer>,
    d_logits_f32: DeviceBuffer,
    d_out_token: DeviceBuffer,
    d_topk_vals: DeviceBuffer,
    d_topk_ids: DeviceBuffer,
    h_logits_f32: PinnedHostBuffer,
    h_out_token: PinnedHostBuffer,
    h_topk_vals: PinnedHostBuffer,
    h_topk_ids: PinnedHostBuffer,
    vram_bytes: u64,
}

impl LmHeadDevice {
    /// Loads packed LM head weights directly into GPU VRAM from a [`PackedLinear`].
    pub fn load_from_packed(
        ctx: &L0Context,
        list: &mut ImmediateList,
        packed: &PackedLinear,
        max_batch: usize,
    ) -> Result<Self, EngineError> {
        let dtype = packed.dtype();
        if !matches!(
            dtype,
            TensorDType::W4A16G128 | TensorDType::Q8_0 | TensorDType::Nvfp4G16
        ) {
            return Err(EngineError::Runtime(format!(
                "unsupported LM head dtype {dtype:?}"
            )));
        }
        let global_scale = packed.global_scale();
        let vocab = packed.rows();
        let hidden = packed.cols();
        let qw_bytes = packed.qweight_bytes();
        let sc_bytes = packed.scale_bytes();

        let mut d_w = DeviceBuffer::alloc_aligned(ctx, qw_bytes.len())?;
        let mut d_s = DeviceBuffer::alloc_aligned(ctx, sc_bytes.len())?;
        with_upload_ring(ctx, list, |ring, list| {
            ring.enqueue_device_buffer(list, &mut d_w, qw_bytes)?;
            ring.enqueue_device_buffer(list, &mut d_s, sc_bytes)?;
            Ok(())
        })?;
        Self::from_device_weights_with_scale(
            ctx,
            dtype,
            d_w,
            d_s,
            global_scale,
            vocab,
            hidden,
            max_batch,
        )
    }

    /// Constructs [`LmHeadDevice`] around pre-uploaded `d_w`/`d_s` buffers with explicit FP32 `global_scale`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors device buffer handles and validated dimensions"
    )]
    pub fn from_device_weights_with_scale(
        ctx: &L0Context,
        dtype: TensorDType,
        d_w: DeviceBuffer,
        d_s: DeviceBuffer,
        global_scale: f32,
        vocab: usize,
        hidden: usize,
        max_batch: usize,
    ) -> Result<Self, EngineError> {
        if !matches!(
            dtype,
            TensorDType::W4A16G128 | TensorDType::Q8_0 | TensorDType::Nvfp4G16
        ) {
            return Err(EngineError::Runtime(format!(
                "LmHeadDevice requires W4A16G128, Q8_0, or Nvfp4G16 (got {dtype:?})"
            )));
        }
        if vocab == 0 || hidden == 0 || max_batch == 0 {
            return Err(EngineError::Runtime(
                "LmHeadDevice dimensions must be > 0".into(),
            ));
        }
        let d_logits_f16 = matches!(dtype, TensorDType::W4A16G128 | TensorDType::Nvfp4G16)
            .then(|| DeviceBuffer::alloc_aligned(ctx, max_batch * vocab * 2))
            .transpose()?;
        let d_logits_f32 = DeviceBuffer::alloc_aligned(ctx, max_batch * vocab * 4)?;
        let d_out_token = DeviceBuffer::alloc_aligned(ctx, 4)?;
        let topk_bytes = max_batch * LM_VERIFY_TOPK * 4;
        let d_topk_vals = DeviceBuffer::alloc_aligned(ctx, topk_bytes)?;
        let d_topk_ids = DeviceBuffer::alloc_aligned(ctx, topk_bytes)?;
        let vram_bytes = (d_w.len()
            + d_s.len()
            + d_logits_f16.as_ref().map_or(0, DeviceBuffer::len)
            + d_logits_f32.len()
            + d_out_token.len()
            + 2 * topk_bytes) as u64;

        Ok(Self {
            dtype,
            global_scale,
            vocab,
            hidden,
            max_batch,
            d_w,
            d_s,
            d_logits_f16,
            d_logits_f32,
            d_out_token,
            d_topk_vals,
            d_topk_ids,
            h_logits_f32: PinnedHostBuffer::alloc_aligned(ctx, vocab * 4)?,
            h_out_token: PinnedHostBuffer::alloc_aligned(ctx, 4)?,
            h_topk_vals: PinnedHostBuffer::alloc_aligned(ctx, topk_bytes)?,
            h_topk_ids: PinnedHostBuffer::alloc_aligned(ctx, topk_bytes)?,
            vram_bytes,
        })
    }

    /// Quantization format (`W4A16G128`, `Q8_0`, or `Nvfp4G16`).
    #[inline]
    #[must_use]
    pub const fn dtype(&self) -> TensorDType {
        self.dtype
    }
    /// FP32 global scale (`weight_scale_2`) for `Nvfp4G16` (`1.0` otherwise).
    #[inline]
    #[must_use]
    pub const fn global_scale(&self) -> f32 {
        self.global_scale
    }
    /// Device address of LM head weight matrix.
    #[inline]
    #[must_use]
    pub fn weight_addr(&self) -> u64 {
        self.d_w.device_addr()
    }
    /// Device address of LM head group scales.
    #[inline]
    #[must_use]
    pub fn scale_addr(&self) -> u64 {
        self.d_s.device_addr()
    }
    /// Device address of FP32 logits scratch buffer (`max_batch * vocab * 4` bytes).
    #[inline]
    #[must_use]
    pub fn logits_f32_addr(&self) -> u64 {
        self.d_logits_f32.device_addr()
    }
    /// Total VRAM consumed by weights and logit buffers in bytes.
    #[inline]
    #[must_use]
    pub const fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    /// Evaluates single-token LM head on `norm_hidden_dev` and returns `(argmax_id, optional_logits)`.
    pub fn forward_last_token(
        &mut self,
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        norm_hidden_dev: u64,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let (v_i32, h_i32) = (self.vocab as i32, self.hidden as i32);
        match self.dtype {
            TensorDType::W4A16G128 | TensorDType::Nvfp4G16 => {
                let f16_addr = self
                    .d_logits_f16
                    .as_ref()
                    .ok_or_else(|| EngineError::Runtime("missing d_logits_f16".into()))?
                    .device_addr();
                if self.dtype == TensorDType::Nvfp4G16 {
                    xedeek_l0::Nvfp4Kernels::new(catalog).nvfp4_linear(
                        list,
                        norm_hidden_dev,
                        self.d_w.device_addr(),
                        self.d_s.device_addr(),
                        self.global_scale,
                        f16_addr,
                        1,
                        v_i32,
                        h_i32,
                        None,
                        None,
                        &[],
                    )?;
                } else {
                    xedeek_l0::W4a16Kernels::new(catalog).w4a16_linear(
                        list,
                        norm_hidden_dev,
                        self.d_w.device_addr(),
                        self.d_s.device_addr(),
                        f16_addr,
                        1,
                        v_i32,
                        h_i32,
                        None,
                        None,
                        &[],
                    )?;
                }
                if !want_logits && self.vocab >= 64 && self.vocab.is_multiple_of(64) {
                    xedeek_l0::MiscKernels::new(catalog).gpu_argmax_f16_single(
                        list,
                        f16_addr,
                        self.d_out_token.device_addr(),
                        None,
                        1,
                        v_i32,
                        None,
                        &[],
                    )?;
                    return read_single_i32(list, &self.d_out_token, &mut self.h_out_token)
                        .map(|t| (t, None));
                }
                f16_to_f32(
                    catalog,
                    list,
                    f16_addr,
                    self.d_logits_f32.device_addr(),
                    self.vocab as u64,
                )?;
            }
            TensorDType::Q8_0 => {
                q8_lm_head(
                    catalog,
                    list,
                    norm_hidden_dev,
                    self.d_w.device_addr(),
                    self.d_s.device_addr(),
                    self.d_logits_f32.device_addr(),
                    1,
                    v_i32,
                    h_i32,
                )?;
                if !want_logits && self.vocab >= 64 {
                    gpu_topk64_logits_f32(
                        catalog,
                        list,
                        self.d_logits_f32.device_addr(),
                        self.d_topk_vals.device_addr(),
                        self.d_topk_ids.device_addr(),
                        1,
                        v_i32,
                    )?;
                    return read_single_i32(list, &self.d_topk_ids, &mut self.h_out_token)
                        .map(|t| (t, None));
                }
            }
            other => {
                return Err(EngineError::Runtime(format!(
                    "unsupported LM head dtype {other:?}"
                )))
            }
        }
        let n_bytes = self.vocab * 4;
        list.copy_d2h(
            &mut self.h_logits_f32,
            &self.d_logits_f32,
            n_bytes,
            None,
            &[],
        )?;
        list.synchronize()?;
        let logits: Vec<f32> = self.h_logits_f32.as_bytes()[..n_bytes]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        Ok((argmax_tie_smallest(&logits), want_logits.then_some(logits)))
    }

    /// Evaluates batched LM head (`1 <= m <= max_batch`) and extracts Top-64 logits/IDs.
    pub fn forward_verify_topk64(
        &mut self,
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        norm_hidden_dev: u64,
        m: usize,
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        if m == 0 || m > self.max_batch || m > 16 {
            return Err(EngineError::Runtime(format!("LmHeadDevice invalid m={m}")));
        }
        let need = m * LM_VERIFY_TOPK;
        if out_vals.len() < need || out_ids.len() < need {
            return Err(EngineError::Runtime(
                "forward_verify_topk64 output slice too small".into(),
            ));
        }
        let (m_i32, v_i32, h_i32) = (m as i32, self.vocab as i32, self.hidden as i32);
        match self.dtype {
            TensorDType::W4A16G128 | TensorDType::Nvfp4G16 => {
                let f16_addr = self
                    .d_logits_f16
                    .as_ref()
                    .ok_or_else(|| EngineError::Runtime("missing d_logits_f16".into()))?
                    .device_addr();
                if self.dtype == TensorDType::Nvfp4G16 {
                    xedeek_l0::Nvfp4Kernels::new(catalog).nvfp4_linear(
                        list,
                        norm_hidden_dev,
                        self.d_w.device_addr(),
                        self.d_s.device_addr(),
                        self.global_scale,
                        f16_addr,
                        m_i32,
                        v_i32,
                        h_i32,
                        None,
                        None,
                        &[],
                    )?;
                } else {
                    xedeek_l0::W4a16Kernels::new(catalog).w4a16_linear(
                        list,
                        norm_hidden_dev,
                        self.d_w.device_addr(),
                        self.d_s.device_addr(),
                        f16_addr,
                        m_i32,
                        v_i32,
                        h_i32,
                        None,
                        None,
                        &[],
                    )?;
                }
                xedeek_l0::MiscKernels::new(catalog).gpu_topk64_logits_f16(
                    list,
                    f16_addr,
                    self.d_topk_vals.device_addr(),
                    self.d_topk_ids.device_addr(),
                    m_i32,
                    v_i32,
                    None,
                    &[],
                )?;
            }
            TensorDType::Q8_0 => {
                q8_lm_head(
                    catalog,
                    list,
                    norm_hidden_dev,
                    self.d_w.device_addr(),
                    self.d_s.device_addr(),
                    self.d_logits_f32.device_addr(),
                    m_i32,
                    v_i32,
                    h_i32,
                )?;
                gpu_topk64_logits_f32(
                    catalog,
                    list,
                    self.d_logits_f32.device_addr(),
                    self.d_topk_vals.device_addr(),
                    self.d_topk_ids.device_addr(),
                    m_i32,
                    v_i32,
                )?;
            }
            other => {
                return Err(EngineError::Runtime(format!(
                    "unsupported LM head dtype {other:?}"
                )))
            }
        }
        let n_bytes = need * 4;
        list.copy_d2h(&mut self.h_topk_vals, &self.d_topk_vals, n_bytes, None, &[])?;
        list.copy_d2h(&mut self.h_topk_ids, &self.d_topk_ids, n_bytes, None, &[])?;
        list.synchronize()?;
        for (i, c) in self.h_topk_vals.as_bytes()[..n_bytes]
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
        {
            out_vals[i] = f32::from_le_bytes(*c);
        }
        for (i, c) in self.h_topk_ids.as_bytes()[..n_bytes]
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
        {
            out_ids[i] = i32::from_le_bytes(*c);
        }
        Ok(())
    }
}

fn read_single_i32(
    list: &mut ImmediateList,
    src: &DeviceBuffer,
    stage: &mut PinnedHostBuffer,
) -> Result<i32, EngineError> {
    list.copy_d2h(stage, src, 4, None, &[])?;
    list.synchronize()?;
    Ok(i32::from_le_bytes(
        stage.as_bytes()[..4]
            .try_into()
            .map_err(|_| EngineError::Runtime("invalid i32 D2H bytes".into()))?,
    ))
}

/// ESIMD Top-64 FP32 logit extraction (`d_topk_vals[m, 64]`, `d_topk_ids[m, 64]`).
fn gpu_topk64_logits_f32<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    d_logits_f32: u64,
    d_topk_vals: u64,
    d_topk_ids: u64,
    m: i32,
    vocab: i32,
) -> L0Result<()> {
    if !(1..=16).contains(&m) || vocab < 64 {
        return Err(L0Error::InvalidArgument(format!(
            "gpu_topk64_logits_f32 requires 1<=m<=16, vocab>=64 (got m={m}, vocab={vocab})"
        )));
    }
    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::GpuTopk64LogitsF32),
        KernelUnit::Dflash2,
        || "launch_gpu_topk64_logits_implIfE".to_owned(),
    )?;
    let args = LaunchArgs::new()
        .device_addr(d_logits_f32)
        .scalar_i32(vocab)
        .device_addr(d_topk_vals)
        .device_addr(d_topk_ids);
    sink.launch_kernel(
        kernel,
        GroupSize::new(64, 1, 1),
        GroupCount::new(1, m as u32, 1),
        &args,
        None,
        &[],
    )
}

/// `Q8_0` (`g128`) SLM Split-K LM head outputting FP32 logits `[m, vocab]`.
pub fn q8_lm_head<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    x: u64,
    qweight: u64,
    scales: u64,
    logits_out: u64,
    m: i32,
    vocab: i32,
    hidden: i32,
) -> L0Result<()> {
    if m <= 0 || vocab <= 0 || (vocab % 16) != 0 || hidden <= 0 || (hidden % 128) != 0 {
        return Err(L0Error::InvalidArgument(format!(
            "q8_lm_head invalid dims: m={m}, vocab={vocab}, hidden={hidden}"
        )));
    }
    let split_k = if hidden >= 4096 { 4 } else { 2 };
    let num_n_tiles = vocab / 16;
    let num_k_groups = hidden / 128;
    let kg_per_split = (num_k_groups + split_k - 1) / split_k;

    if (2..=8).contains(&m) {
        let hot = Some(HotKernel::Q8LmHeadVerify {
            m_idx: (m - 2) as usize,
            sk4: split_k == 4,
        });
        let kernel = catalog.hot_or_find_esimd(hot, KernelUnit::EmbedSample, || {
            format!("launch_q8_lm_head_verify_slmILi{m}ELi{split_k}EE")
        })?;
        let wg_tiles = 16 / split_k;
        let num_wgs = ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32;
        let args = LaunchArgs::new()
            .scalar_i32(kg_per_split)
            .scalar_i32(num_k_groups)
            .scalar_i32(num_n_tiles)
            .device_addr(qweight)
            .device_addr(x)
            .scalar_i32(hidden)
            .device_addr(scales)
            .device_addr(logits_out)
            .scalar_i32(vocab);
        return sink.launch_kernel(
            kernel,
            GroupSize::d1(16),
            GroupCount::d1(num_wgs),
            &args,
            None,
            &[],
        );
    }

    let kernel = catalog.hot_or_find_esimd(
        Some(HotKernel::Q8LmHeadSlm { sk4: split_k == 4 }),
        KernelUnit::EmbedSample,
        || format!("launch_q8_lm_head_slmILi{split_k}EE"),
    )?;
    let wg_tiles = 32 / split_k;
    let num_wgs_n = ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32;
    let args = LaunchArgs::new()
        .scalar_i32(kg_per_split)
        .scalar_i32(num_k_groups)
        .scalar_i32(num_n_tiles)
        .device_addr(x)
        .scalar_i32(hidden)
        .device_addr(qweight)
        .device_addr(scales)
        .device_addr(logits_out)
        .scalar_i32(vocab);
    sink.launch_kernel(
        kernel,
        GroupSize::new(32, 1, 1),
        GroupCount::new(num_wgs_n, m as u32, 1),
        &args,
        None,
        &[],
    )
}

/// Converts FP16 logits/vectors `[n]` to FP32 `[n]`.
pub fn f16_to_f32<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    src: u64,
    dst: u64,
    n_elems: u64,
) -> L0Result<()> {
    if n_elems == 0 {
        return Ok(());
    }
    if n_elems.is_multiple_of(8) {
        let kernel = catalog.hot_or_find(
            Some(HotKernel::F16ToF32Vec8),
            KernelUnit::EmbedSample,
            |k| k.name().contains("launch_f16_to_f32") && k.name().contains("nd_item"),
        )?;
        let n_vec = n_elems / 8;
        let wgs = n_vec.div_ceil(256) as u32;
        let args = LaunchArgs::new()
            .scalar_u64(n_vec)
            .device_addr(dst)
            .device_addr(src);
        return sink.launch_kernel(
            kernel,
            GroupSize::d1(256),
            GroupCount::d1(wgs),
            &args,
            None,
            &[],
        );
    }
    let kernel = catalog.hot_or_find(
        Some(HotKernel::F16ToF32Scalar),
        KernelUnit::EmbedSample,
        |k| {
            k.name().contains("launch_f16_to_f32")
                && !k.name().contains("nd_item")
                && !k.name().contains("Rounded")
        },
    )?;
    let args = LaunchArgs::new().device_addr(dst).device_addr(src);
    sink.launch_kernel(
        kernel,
        GroupSize::d1(1),
        GroupCount::d1(n_elems as u32),
        &args,
        None,
        &[],
    )
}

/// Unified linear dispatch (`W4A16G128`, `Q8G128`, `Nvfp4G16`) without residual add.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat linear projection operands across quantization formats"
)]
pub(crate) fn dispatch_linear_f16<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    quant: WeightQuant,
    x: u64,
    w: u64,
    s: u64,
    global_scale: f32,
    y: u64,
    m: i32,
    n: i32,
    k: i32,
) -> L0Result<()> {
    dispatch_linear_residual(
        catalog,
        sink,
        quant,
        x,
        w,
        s,
        global_scale,
        y,
        m,
        n,
        k,
        None,
    )
}

/// Unified linear dispatch (`W4A16G128`, `Q8G128`, `Nvfp4G16`) with optional residual add.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat linear projection operands across quantization formats"
)]
pub(crate) fn dispatch_linear_residual<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    quant: WeightQuant,
    x: u64,
    w: u64,
    s: u64,
    global_scale: f32,
    y: u64,
    m: i32,
    n: i32,
    k: i32,
    residual_add: Option<u64>,
) -> L0Result<()> {
    match quant {
        WeightQuant::W4A16G128 => xedeek_l0::W4a16Kernels::new(catalog).w4a16_linear(
            sink,
            x,
            w,
            s,
            y,
            m,
            n,
            k,
            residual_add,
            None,
            &[],
        ),
        WeightQuant::Q8G128 => {
            if let Some(res) = residual_add {
                if res == y {
                    return Err(L0Error::InvalidArgument(
                        "Q8G128 dispatch_linear_residual does not support in-place residual_add == y"
                            .into(),
                    ));
                }
                xedeek_l0::W4a16Kernels::new(catalog).q8_g128_linear_f16(
                    sink,
                    x,
                    w,
                    s,
                    y,
                    m,
                    n,
                    k,
                    None,
                    &[],
                )?;
                xedeek_l0::MiscKernels::new(catalog).residual_add_f16(
                    sink,
                    res,
                    y,
                    y,
                    m,
                    n,
                    None,
                    &[],
                )
            } else {
                xedeek_l0::W4a16Kernels::new(catalog).q8_g128_linear_f16(
                    sink,
                    x,
                    w,
                    s,
                    y,
                    m,
                    n,
                    k,
                    None,
                    &[],
                )
            }
        }
        WeightQuant::Nvfp4G16 => xedeek_l0::Nvfp4Kernels::new(catalog).nvfp4_linear(
            sink,
            x,
            w,
            s,
            global_scale,
            y,
            m,
            n,
            k,
            residual_add,
            None,
            &[],
        ),
    }
}

/// Dispatches `NVFP4_G16` QKV projection with per-part `[q_s2, k_s2, v_s2]` global scales on any
/// [`ComputeSink`].
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat QKV linear projection operands with per-part global scales"
)]
pub(crate) fn dispatch_qkv_nvfp4<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    x: u64,
    qkv_w: u64,
    qkv_s: u64,
    qkv_gs: [f32; 3],
    y: u64,
    m: i32,
    q_dim: i32,
    kv_dim: i32,
    hidden: i32,
) -> L0Result<()> {
    let qkv_dim = q_dim + 2 * kv_dim;
    let nv = xedeek_l0::Nvfp4Kernels::new(catalog);
    if qkv_scales_equal(qkv_gs) {
        return nv.nvfp4_linear(
            sink,
            x,
            qkv_w,
            qkv_s,
            qkv_gs[0],
            y,
            m,
            qkv_dim,
            hidden,
            None,
            None,
            &[],
        );
    }
    let (k_qw_off, v_qw_off, k_sc_off, v_sc_off) =
        nvfp4_qkv_part_byte_offsets(q_dim as usize, kv_dim as usize, hidden as usize);
    let x_row_bytes = (hidden as u64) * 2;
    let y_row_bytes = (qkv_dim as u64) * 2;
    let q_bytes = (q_dim as u64) * 2;
    let kv_bytes = (kv_dim as u64) * 2;
    for t in 0..(m as u64) {
        let xt = x + t * x_row_bytes;
        let yt = y + t * y_row_bytes;
        nv.nvfp4_linear(
            sink,
            xt,
            qkv_w,
            qkv_s,
            qkv_gs[0],
            yt,
            1,
            q_dim,
            hidden,
            None,
            None,
            &[],
        )?;
        nv.nvfp4_linear(
            sink,
            xt,
            qkv_w + k_qw_off,
            qkv_s + k_sc_off,
            qkv_gs[1],
            yt + q_bytes,
            1,
            kv_dim,
            hidden,
            None,
            None,
            &[],
        )?;
        nv.nvfp4_linear(
            sink,
            xt,
            qkv_w + v_qw_off,
            qkv_s + v_sc_off,
            qkv_gs[2],
            yt + q_bytes + kv_bytes,
            1,
            kv_dim,
            hidden,
            None,
            None,
            &[],
        )?;
    }
    Ok(())
}

/// Dispatches `NVFP4_G16` QKV projection for `m >= 9` prefill using planar XMX DPAS GEMMs into
/// `planar_scratch` followed by `copy_d2d_arena` row-interleaving into `d_qkv` when scales differ.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat QKV prefill dispatch with arena-backed planar scratch"
)]
pub(crate) fn dispatch_qkv_nvfp4_arena(
    catalog: &KernelCatalog,
    arena: &mut DeviceArena,
    list: &mut ImmediateList,
    x: u64,
    qkv_w: u64,
    qkv_s: u64,
    qkv_gs: [f32; 3],
    d_qkv: DevSlice,
    planar_scratch: Option<DevSlice>,
    m: i32,
    q_dim: i32,
    kv_dim: i32,
    hidden: i32,
) -> L0Result<()> {
    if qkv_scales_equal(qkv_gs) || m <= 8 {
        return dispatch_qkv_nvfp4(
            catalog, list, x, qkv_w, qkv_s, qkv_gs, d_qkv.addr, m, q_dim, kv_dim, hidden,
        );
    }
    let Some(scratch) = planar_scratch.filter(|s| s.addr != 0) else {
        return dispatch_qkv_nvfp4(
            catalog, list, x, qkv_w, qkv_s, qkv_gs, d_qkv.addr, m, q_dim, kv_dim, hidden,
        );
    };
    let (m_u, q_u, kv_u) = (m as usize, q_dim as usize, kv_dim as usize);
    let qkv_u = q_u + 2 * kv_u;
    let q_plane_b = m_u * q_u * 2;
    let kv_plane_b = m_u * kv_u * 2;
    let (k_qw_off, v_qw_off, k_sc_off, v_sc_off) =
        nvfp4_qkv_part_byte_offsets(q_u, kv_u, hidden as usize);

    let nv = xedeek_l0::Nvfp4Kernels::new(catalog);
    let d_q_plane = scratch;
    let d_k_plane = scratch.offset_bytes(q_plane_b);
    let d_v_plane = scratch.offset_bytes(q_plane_b + kv_plane_b);
    nv.nvfp4_linear(
        list,
        x,
        qkv_w,
        qkv_s,
        qkv_gs[0],
        d_q_plane.addr,
        m,
        q_dim,
        hidden,
        None,
        None,
        &[],
    )?;
    nv.nvfp4_linear(
        list,
        x,
        qkv_w + k_qw_off,
        qkv_s + k_sc_off,
        qkv_gs[1],
        d_k_plane.addr,
        m,
        kv_dim,
        hidden,
        None,
        None,
        &[],
    )?;
    nv.nvfp4_linear(
        list,
        x,
        qkv_w + v_qw_off,
        qkv_s + v_sc_off,
        qkv_gs[2],
        d_v_plane.addr,
        m,
        kv_dim,
        hidden,
        None,
        None,
        &[],
    )?;

    let (q_row_b, kv_row_b, qkv_row_b) = (q_u * 2, kv_u * 2, qkv_u * 2);
    for t in 0..m_u {
        let dst_row = d_qkv.offset_bytes(t * qkv_row_b);
        let src_q = d_q_plane.offset_bytes(t * q_row_b);
        let src_k = d_k_plane.offset_bytes(t * kv_row_b);
        let src_v = d_v_plane.offset_bytes(t * kv_row_b);
        list.copy_d2d_arena(
            arena,
            dst_row.alloc,
            dst_row.inner_off,
            src_q.alloc,
            src_q.inner_off,
            q_row_b,
            None,
            &[],
        )?;
        let dst_k = dst_row.offset_bytes(q_row_b);
        list.copy_d2d_arena(
            arena,
            dst_k.alloc,
            dst_k.inner_off,
            src_k.alloc,
            src_k.inner_off,
            kv_row_b,
            None,
            &[],
        )?;
        let dst_v = dst_row.offset_bytes(q_row_b + kv_row_b);
        list.copy_d2d_arena(
            arena,
            dst_v.alloc,
            dst_v.inner_off,
            src_v.alloc,
            src_v.inner_off,
            kv_row_b,
            None,
            &[],
        )?;
    }
    Ok(())
}

/// Dispatches dense or shared-expert interleaved `NVFP4_G16` Gate+Up+SwiGLU via the native
/// 1-expert MoE NVFP4 kernels (`[gate_s2, up_s2]` device FP32 pair).
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat Gate+Up+SwiGLU operands and static index sequence buffer"
)]
pub(crate) fn dispatch_dense_gate_up_swiglu_nvfp4<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    x: u64,
    gu_w: u64,
    gu_s: u64,
    gu_gs_pair: u64,
    seq_buf: &DenseNvfp4SeqBuf,
    out_mid: u64,
    m: i32,
    inter: i32,
    hidden: i32,
) -> L0Result<()> {
    if m <= 0 {
        return Err(L0Error::InvalidArgument(format!(
            "dispatch_dense_gate_up_swiglu_nvfp4 requires m > 0 (got {m})"
        )));
    }
    let nv = xedeek_l0::Nvfp4Kernels::new(catalog);
    if m == 1 {
        return nv.moe_nvfp4_gate_up_swiglu(
            sink,
            x,
            gu_w,
            gu_s,
            gu_gs_pair,
            seq_buf.seq_addr(),
            out_mid,
            1,
            inter,
            hidden,
            0.0,
            0.0,
            0,
            None,
            &[],
        );
    }
    let cnt_addr = seq_buf.count_addr(m as usize)?;
    nv.moe_nvfp4_gate_up_swiglu_grouped(
        sink,
        x,
        gu_w,
        gu_s,
        gu_gs_pair,
        seq_buf.seq_addr(),
        cnt_addr,
        seq_buf.seq_addr(),
        seq_buf.seq_addr(),
        out_mid,
        1,
        m,
        inter,
        hidden,
        0.0,
        0.0,
        None,
        &[],
    )
}

/// Dispatches Flash-Next shared-expert Gate+Up+SwiGLU for either `W4A16G128` or `Nvfp4G16`.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat shared-expert Gate+Up+SwiGLU operands"
)]
pub(crate) fn dispatch_shared_gu_silu<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    quant: WeightQuant,
    x: u64,
    w: u64,
    s: u64,
    gs_pair: u64,
    seq_buf: Option<&DenseNvfp4SeqBuf>,
    out_mid: u64,
    m: i32,
    inter: i32,
    hidden: i32,
) -> Result<(), EngineError> {
    if quant == WeightQuant::Nvfp4G16 {
        let seq = seq_buf.ok_or_else(|| {
            EngineError::Runtime("missing DenseNvfp4SeqBuf for NVFP4 shared Gate+Up".into())
        })?;
        dispatch_dense_gate_up_swiglu_nvfp4(
            catalog, sink, x, w, s, gs_pair, seq, out_mid, m, inter, hidden,
        )?;
    } else {
        crate::kernels::fused_w4a16_gate_up_silu(
            catalog, sink, x, w, s, out_mid, m, inter, hidden,
        )?;
    }
    Ok(())
}

/// Dispatches grouped MoE Gate+Up+SwiGLU (`W3A16G64`, `W4A16G128`, or `Nvfp4G16`) with `group_stride = 8`.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat grouped MoE Gate+Up+SwiGLU kernel operands"
)]
pub(crate) fn dispatch_moe_gu_grouped<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    quant: ExpertQuant,
    x: u64,
    qw: u64,
    sc: u64,
    gs_addr: u64,
    slots: u64,
    cnt: u64,
    tids: u64,
    pids: u64,
    out_mid: u64,
    num_groups: i32,
    inter: i32,
    hidden: i32,
    gate_cap: f32,
    up_cap: f32,
) -> L0Result<()> {
    match quant {
        ExpertQuant::Nvfp4G16 => xedeek_l0::Nvfp4Kernels::new(catalog)
            .moe_nvfp4_gate_up_swiglu_grouped(
                sink,
                x,
                qw,
                sc,
                gs_addr,
                slots,
                cnt,
                tids,
                pids,
                out_mid,
                num_groups,
                8,
                inter,
                hidden,
                gate_cap,
                up_cap,
                None,
                &[],
            ),
        ExpertQuant::W3A16G64 | ExpertQuant::W4A16G128 => {
            crate::kernels::moe_gate_up_swiglu_grouped(
                catalog,
                sink,
                quant == ExpertQuant::W3A16G64,
                x,
                qw,
                sc,
                slots,
                cnt,
                tids,
                pids,
                out_mid,
                num_groups,
                inter,
                hidden,
                gate_cap,
                up_cap,
            )
        }
    }
}

/// Dispatches grouped MoE Down+Accum (`W3A16G64`, `W4A16G128`, or `Nvfp4G16`) with `group_stride = 8`.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat grouped MoE Down+Accum kernel operands"
)]
pub(crate) fn dispatch_moe_dn_grouped<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    quant: ExpertQuant,
    x_mid: u64,
    qw: u64,
    sc: u64,
    gs_addr: u64,
    slots: u64,
    cnt: u64,
    pids: u64,
    wts: u64,
    hcnt: u64,
    hpids: u64,
    pair_out: u64,
    y: u64,
    m: i32,
    top_k: i32,
    num_groups: i32,
    hidden: i32,
    inter: i32,
    residual_add: Option<u64>,
) -> L0Result<()> {
    match quant {
        ExpertQuant::Nvfp4G16 => xedeek_l0::Nvfp4Kernels::new(catalog)
            .moe_nvfp4_down_grouped_accum(
                sink,
                x_mid,
                qw,
                sc,
                gs_addr,
                slots,
                cnt,
                pids,
                wts,
                hcnt,
                hpids,
                pair_out,
                y,
                m,
                top_k,
                num_groups,
                8,
                hidden,
                inter,
                residual_add,
                None,
                &[],
            ),
        ExpertQuant::W3A16G64 | ExpertQuant::W4A16G128 => crate::kernels::moe_down_grouped_accum(
            catalog,
            sink,
            quant == ExpertQuant::W3A16G64,
            x_mid,
            qw,
            sc,
            slots,
            cnt,
            pids,
            wts,
            hcnt,
            hpids,
            pair_out,
            y,
            m,
            top_k,
            num_groups,
            hidden,
            inter,
            residual_add,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xedeek_core::quant::nvfp4::Nvfp4G16Spec;
    use xedeek_core::quant::q8::Q8G128Spec;
    use xedeek_core::quant::w4a16::W4A16G128Spec;

    #[test]
    fn weight_quant_nvfp4_sizing_and_dtype_roundtrip() {
        let (n, k) = (4096usize, 2048usize);
        assert_eq!(
            WeightQuant::Nvfp4G16.qweight_bytes(n, k),
            Nvfp4G16Spec::qweight_u32_count(n, k) * 4
        );
        assert_eq!(
            WeightQuant::Nvfp4G16.scale_bytes(n, k),
            Nvfp4G16Spec::scale_u8_count(n, k)
        );
        assert_eq!(
            WeightQuant::Nvfp4G16.total_weight_bytes(n, k),
            Nvfp4G16Spec::total_weight_bytes(n, k)
        );
        assert_eq!(
            WeightQuant::W4A16G128.total_weight_bytes(n, k),
            W4A16G128Spec::total_weight_bytes(n, k)
        );
        assert_eq!(
            WeightQuant::Q8G128.total_weight_bytes(n, k),
            Q8G128Spec::total_weight_bytes(n, k)
        );

        assert_eq!(
            WeightQuant::from_tensor_dtype(TensorDType::Nvfp4G16).unwrap(),
            WeightQuant::Nvfp4G16
        );
        assert_eq!(
            WeightQuant::Nvfp4G16.to_tensor_dtype(),
            TensorDType::Nvfp4G16
        );
        assert_eq!(
            WeightQuant::try_from(TensorDType::Nvfp4G16).unwrap(),
            WeightQuant::Nvfp4G16
        );
        assert!(WeightQuant::from_tensor_dtype(TensorDType::F16).is_err());
    }

    #[test]
    fn linear_weight_default_sets_unit_global_scale() {
        let lw = LinearWeight::default();
        assert_eq!(lw.quant, WeightQuant::W4A16G128);
        assert_eq!(lw.global_scale.to_bits(), 1.0f32.to_bits());
        assert_eq!(lw.w.addr, 0);
        assert_eq!(lw.s.addr, 0);
        assert_eq!(lw.out_features, 0);
        assert_eq!(lw.in_features, 0);
    }
}

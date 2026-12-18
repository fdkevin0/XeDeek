//! Shared LM head (`W4A16G128`, `Q8_0`, `NVFP4_G16`) execution for single-token decode and `M<=16` Top-64 verify.

pub use xedeek_core::WeightQuant;

use xedeek_core::TensorDType;
use xedeek_hf::PackedLinear;
use xedeek_l0::{
    ComputeSink, DeviceArena, DeviceBuffer, HotKernel, ImmediateList, KernelCatalog, L0Context,
    L0Error, L0Result, PinnedHostBuffer,
};

use crate::causal_target::{
    argmax_tie_smallest, nvfp4_qkv_part_byte_offsets, qkv_scales_equal, upload_bytes_arena,
    with_upload_ring, DenseNvfp4SeqBuf, DevSlice, ExpertQuant, UploadStagingRing,
};
use crate::kernels::dispatch_kernel;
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

/// Dispatches fused `W4A16` split linear for GDN `in_proj_qkv` + optional `in_proj_z`,
/// falling back to separate `linear_f16` launches for non-`W4A16` projections.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors fused GDN in_proj_qkv + in_proj_z kernel operands"
)]
pub(crate) fn dispatch_gdn_qkv_z<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    qkv: &LinearWeight,
    z: Option<&LinearWeight>,
    x: u64,
    y_qkv: u64,
    y_z: u64,
    m: i32,
) -> L0Result<()> {
    let w4 = WeightQuant::W4A16G128;
    if qkv.quant == w4 && z.is_none_or(|zw| zw.quant == w4) {
        let (yz, n1) = z.map_or((0, 0), |zw| (y_z, zw.out_features));
        return xedeek_l0::W4a16Kernels::new(catalog).w4a16_linear_split(
            sink,
            &xedeek_l0::W4a16LinearSplitArgs {
                x,
                qweight: qkv.w.addr,
                scales: qkv.s.addr,
                y0: y_qkv,
                n0: qkv.out_features,
                y1: yz,
                n1,
                y2: 0,
                n2: 0,
                m,
                k: qkv.in_features,
            },
            None,
            &[],
        );
    }
    qkv.linear_f16(catalog, sink, x, y_qkv, m)?;
    if let Some(zw) = z {
        zw.linear_f16(catalog, sink, x, y_z, m)?;
    }
    Ok(())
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

    fn dispatch_logits(
        &self,
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        norm_hidden_dev: u64,
        m: i32,
    ) -> Result<Option<u64>, EngineError> {
        let (v_i32, h_i32) = (self.vocab as i32, self.hidden as i32);
        match self.dtype {
            TensorDType::W4A16G128 | TensorDType::Nvfp4G16 => {
                let f16_addr = self
                    .d_logits_f16
                    .as_ref()
                    .ok_or_else(|| EngineError::Runtime("missing d_logits_f16".into()))?
                    .device_addr();
                dispatch_linear_f16(
                    catalog,
                    list,
                    WeightQuant::from_tensor_dtype(self.dtype)?,
                    norm_hidden_dev,
                    self.d_w.device_addr(),
                    self.d_s.device_addr(),
                    self.global_scale,
                    f16_addr,
                    m,
                    v_i32,
                    h_i32,
                )?;
                Ok(Some(f16_addr))
            }
            TensorDType::Q8_0 => {
                q8_lm_head(
                    catalog,
                    list,
                    norm_hidden_dev,
                    self.d_w.device_addr(),
                    self.d_s.device_addr(),
                    self.d_logits_f32.device_addr(),
                    m,
                    v_i32,
                    h_i32,
                )?;
                Ok(None)
            }
            other => Err(EngineError::Runtime(format!(
                "unsupported LM head dtype {other:?}"
            ))),
        }
    }

    /// Evaluates single-token LM head on `norm_hidden_dev` and returns `(argmax_id, optional_logits)`.
    pub fn forward_last_token(
        &mut self,
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        norm_hidden_dev: u64,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let v_i32 = self.vocab as i32;
        if let Some(f16_addr) = self.dispatch_logits(catalog, list, norm_hidden_dev, 1)? {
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
        } else if !want_logits && self.vocab >= 64 {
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
        let n_bytes = self.vocab * 4;
        list.copy_d2h(
            &mut self.h_logits_f32,
            &self.d_logits_f32,
            n_bytes,
            None,
            &[],
        )?;
        list.synchronize()?;
        let logits: Vec<f32> =
            bytemuck::cast_slice(&self.h_logits_f32.as_bytes()[..n_bytes]).to_vec();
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
        let (m_i32, v_i32) = (m as i32, self.vocab as i32);
        if let Some(f16_addr) = self.dispatch_logits(catalog, list, norm_hidden_dev, m_i32)? {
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
        } else {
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
        let n_bytes = need * 4;
        list.copy_d2h(&mut self.h_topk_vals, &self.d_topk_vals, n_bytes, None, &[])?;
        list.copy_d2h(&mut self.h_topk_ids, &self.d_topk_ids, n_bytes, None, &[])?;
        list.synchronize()?;
        out_vals[..need].copy_from_slice(bytemuck::cast_slice(
            &self.h_topk_vals.as_bytes()[..n_bytes],
        ));
        out_ids[..need]
            .copy_from_slice(bytemuck::cast_slice(&self.h_topk_ids.as_bytes()[..n_bytes]));
        Ok(())
    }
}

/// Dispatches 2-stage (for large 64-aligned vocabs or `force_2stage`) or 1-stage FP16 argmax.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors GPU 1-stage/2-stage argmax kernel operands"
)]
pub(crate) fn dispatch_f16_argmax(
    catalog: &KernelCatalog,
    list: &mut ImmediateList,
    logits_f16: u64,
    out_token: u64,
    vocab_map: Option<u64>,
    scratch_vals: u64,
    scratch_idxs: u64,
    m: i32,
    vocab: i32,
    force_2stage: bool,
) -> L0Result<()> {
    let misc = xedeek_l0::MiscKernels::new(catalog);
    let two_stage =
        force_2stage || (vocab >= 32_768 && (vocab % 64) == 0 && logits_f16.is_multiple_of(64));
    if two_stage {
        misc.gpu_argmax_f16_2stage(
            list,
            logits_f16,
            out_token,
            vocab_map,
            scratch_vals,
            scratch_idxs,
            m,
            vocab,
            None,
            &[],
        )
    } else {
        misc.gpu_argmax_f16_single(list, logits_f16, out_token, vocab_map, m, vocab, None, &[])
    }
}

/// Dispatches FP16 LM head projection followed by Top-64 logit/ID extraction.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors LM head linear projection + Top-64 kernel operands"
)]
pub(crate) fn dispatch_lm_head_topk64_f16(
    catalog: &KernelCatalog,
    list: &mut ImmediateList,
    lm: &LinearWeight,
    norm_hidden: u64,
    logits_f16: u64,
    topk_vals: u64,
    topk_ids: u64,
    m: i32,
    vocab: i32,
) -> L0Result<()> {
    lm.linear_f16(catalog, list, norm_hidden, logits_f16, m)?;
    xedeek_l0::MiscKernels::new(catalog).gpu_topk64_logits_f16(
        list,
        logits_f16,
        topk_vals,
        topk_ids,
        m,
        vocab,
        None,
        &[],
    )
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
    xedeek_l0::ensure_l0_arg!(
        (1..=16).contains(&m) && vocab >= 64,
        "gpu_topk64_logits_f32 requires 1<=m<=16, vocab>=64 (got m={m}, vocab={vocab})"
    );
    dispatch_kernel!(
        catalog, sink, hot: HotKernel::GpuTopk64LogitsF32, 2d((64, 1), (1, m as u32)),
        [ptr: d_logits_f32, i32: vocab, ptr: d_topk_vals, ptr: d_topk_ids]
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
    xedeek_l0::ensure_l0_arg!(
        m > 0 && vocab > 0 && (vocab % 16) == 0 && hidden > 0 && (hidden % 128) == 0,
        "q8_lm_head invalid dims: m={m}, vocab={vocab}, hidden={hidden}"
    );
    let (split_k, num_n_tiles, num_k_groups) =
        (if hidden >= 4096 { 4 } else { 2 }, vocab / 16, hidden / 128);
    let kg_per_split = (num_k_groups + split_k - 1) / split_k;
    if (2..=8).contains(&m) {
        let wg_tiles = 16 / split_k;
        return dispatch_kernel!(
            catalog, sink,
            hot: HotKernel::Q8LmHeadVerify { m_idx: (m - 2) as usize, sk4: split_k == 4 },
            1d(16, (num_n_tiles + wg_tiles - 1) / wg_tiles),
            [i32: kg_per_split, i32: num_k_groups, i32: num_n_tiles, ptr: qweight, ptr: x,
             i32: hidden, ptr: scales, ptr: logits_out, i32: vocab]
        );
    }
    let wg_tiles = 32 / split_k;
    dispatch_kernel!(
        catalog, sink, hot: HotKernel::Q8LmHeadSlm { sk4: split_k == 4 },
        2d((32, 1), (((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32, m as u32)),
        [i32: kg_per_split, i32: num_k_groups, i32: num_n_tiles, ptr: x, i32: hidden,
         ptr: qweight, ptr: scales, ptr: logits_out, i32: vocab]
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
        let n_vec = n_elems / 8;
        return dispatch_kernel!(
            catalog, sink, hot: HotKernel::F16ToF32Vec8, 1d(256, n_vec.div_ceil(256)),
            [u64: n_vec, ptr: dst, ptr: src]
        );
    }
    dispatch_kernel!(
        catalog, sink, hot: HotKernel::F16ToF32Scalar, 1d(1, n_elems),
        [ptr: dst, ptr: src]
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
        WeightQuant::Q8G128 => xedeek_l0::W4a16Kernels::new(catalog)
            .q8_g128_linear_f16_bias_residual(
                sink,
                &xedeek_l0::Q8LinearArgs {
                    x,
                    qweight: w,
                    scales: s,
                    out: y,
                    m,
                    out_features: n,
                    in_features: k,
                    bias: None,
                    residual_add,
                },
                None,
                &[],
            ),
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
    let (x_row_b, y_row_b, q_b, kv_b) = (
        (hidden as u64) * 2,
        (qkv_dim as u64) * 2,
        (q_dim as u64) * 2,
        (kv_dim as u64) * 2,
    );
    let parts = [
        (0u64, 0u64, qkv_gs[0], 0u64, q_dim),
        (k_qw_off, k_sc_off, qkv_gs[1], q_b, kv_dim),
        (v_qw_off, v_sc_off, qkv_gs[2], q_b + kv_b, kv_dim),
    ];
    for t in 0..(m as u64) {
        let (xt, yt) = (x + t * x_row_b, y + t * y_row_b);
        for (qw_o, sc_o, gs, y_o, n) in parts {
            nv.nvfp4_linear(
                sink,
                xt,
                qkv_w + qw_o,
                qkv_s + sc_o,
                gs,
                yt + y_o,
                1,
                n,
                hidden,
                None,
                None,
                &[],
            )?;
        }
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
    let Some(scratch) = (!qkv_scales_equal(qkv_gs) && m > 8)
        .then_some(planar_scratch)
        .flatten()
        .filter(|s| s.addr != 0)
    else {
        return dispatch_qkv_nvfp4(
            catalog, list, x, qkv_w, qkv_s, qkv_gs, d_qkv.addr, m, q_dim, kv_dim, hidden,
        );
    };
    let (m_u, q_u, kv_u) = (m as usize, q_dim as usize, kv_dim as usize);
    let (q_row_b, kv_row_b, qkv_row_b) = (q_u * 2, kv_u * 2, (q_u + 2 * kv_u) * 2);
    let (k_qw_off, v_qw_off, k_sc_off, v_sc_off) =
        nvfp4_qkv_part_byte_offsets(q_u, kv_u, hidden as usize);

    let nv = xedeek_l0::Nvfp4Kernels::new(catalog);
    let planes = [
        (scratch, 0u64, 0u64, qkv_gs[0], q_dim, q_row_b, 0usize),
        (
            scratch.offset_bytes(m_u * q_row_b),
            k_qw_off,
            k_sc_off,
            qkv_gs[1],
            kv_dim,
            kv_row_b,
            q_row_b,
        ),
        (
            scratch.offset_bytes(m_u * (q_row_b + kv_row_b)),
            v_qw_off,
            v_sc_off,
            qkv_gs[2],
            kv_dim,
            kv_row_b,
            q_row_b + kv_row_b,
        ),
    ];
    for (plane, qw_o, sc_o, gs, n, _, _) in planes {
        nv.nvfp4_linear(
            list,
            x,
            qkv_w + qw_o,
            qkv_s + sc_o,
            gs,
            plane.addr,
            m,
            n,
            hidden,
            None,
            None,
            &[],
        )?;
    }
    for t in 0..m_u {
        let dst_row = d_qkv.offset_bytes(t * qkv_row_b);
        for (plane, _, _, _, _, row_b, dst_off) in planes {
            let (dst, src) = (dst_row.offset_bytes(dst_off), plane.offset_bytes(t * row_b));
            list.copy_d2d_arena(
                arena,
                dst.alloc,
                dst.inner_off,
                src.alloc,
                src.inner_off,
                row_b,
                None,
                &[],
            )?;
        }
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
            &xedeek_l0::MoeNvfp4GateUpArgs {
                x,
                experts_qw: gu_w,
                experts_sc: gu_s,
                experts_global_scales: gu_gs_pair,
                active_expert_ids: seq_buf.seq_addr(),
                out_mid,
                num_active: 1,
                inter,
                hidden,
                gate_cap: 0.0,
                up_cap: 0.0,
                split_k: 0,
            },
            None,
            &[],
        );
    }
    let cnt_addr = seq_buf.count_addr(m as usize)?;
    nv.moe_nvfp4_gate_up_swiglu_grouped(
        sink,
        &xedeek_l0::MoeNvfp4GateUpGroupedArgs {
            x,
            experts_qw: gu_w,
            experts_sc: gu_s,
            experts_global_scales: gu_gs_pair,
            groups: xedeek_l0::MoeGroupBufs {
                slots: seq_buf.seq_addr(),
                tok_cnt: cnt_addr,
                tok_ids: seq_buf.seq_addr(),
                pair_ids: seq_buf.seq_addr(),
                tok_wts: 0,
            },
            out_mid,
            num_groups: 1,
            group_stride: m,
            inter,
            hidden,
            gate_cap: 0.0,
            up_cap: 0.0,
        },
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

/// Dispatches `M=1` MoE Gate+Up+SwiGLU (`W3A16G64`, `W4A16G128`, or `Nvfp4G16`).
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat M=1 MoE Gate+Up kernel operands"
)]
pub(crate) fn dispatch_moe_gu_m1<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    quant: ExpertQuant,
    x: u64,
    qw: u64,
    sc: u64,
    gs_addr: u64,
    active_ids: u64,
    out_mid: u64,
    num_active: i32,
    inter: i32,
    hidden: i32,
    gate_cap: f32,
    up_cap: f32,
) -> L0Result<()> {
    match quant {
        ExpertQuant::W3A16G64 => xedeek_l0::MoeKernels::new(catalog).moe_w3a16_gate_up_swiglu(
            sink,
            &xedeek_l0::MoeW3a16GateUpArgs {
                x,
                experts_qw: qw,
                experts_sc: sc,
                active_expert_ids: active_ids,
                out_mid,
                num_active,
                inter,
                hidden,
                gate_cap,
                up_cap,
                split_k: 0,
            },
            None,
            &[],
        ),
        ExpertQuant::W4A16G128 => crate::kernels::moe_w4a16_gate_up_swiglu(
            catalog, sink, x, qw, sc, active_ids, out_mid, num_active, inter, hidden, gate_cap,
            up_cap, 0,
        ),
        ExpertQuant::Nvfp4G16 => xedeek_l0::Nvfp4Kernels::new(catalog).moe_nvfp4_gate_up_swiglu(
            sink,
            &xedeek_l0::MoeNvfp4GateUpArgs {
                x,
                experts_qw: qw,
                experts_sc: sc,
                experts_global_scales: gs_addr,
                active_expert_ids: active_ids,
                out_mid,
                num_active,
                inter,
                hidden,
                gate_cap,
                up_cap,
                split_k: 0,
            },
            None,
            &[],
        ),
    }
}

/// Dispatches `M=1` MoE Down+Accum (`W3A16G64`, `W4A16G128`, or `Nvfp4G16`).
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat M=1 MoE Down+Accum kernel operands"
)]
pub(crate) fn dispatch_moe_dn_m1<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    quant: ExpertQuant,
    x_mid: u64,
    qw: u64,
    sc: u64,
    gs_addr: u64,
    active_ids: u64,
    active_wts: u64,
    y: u64,
    num_active: i32,
    hidden: i32,
    inter: i32,
    residual_add: Option<u64>,
    w4_split_k: i32,
) -> L0Result<()> {
    match quant {
        ExpertQuant::W3A16G64 => crate::kernels::moe_w3a16_down_accum(
            catalog,
            sink,
            x_mid,
            qw,
            sc,
            active_ids,
            active_wts,
            y,
            num_active,
            hidden,
            inter,
            residual_add,
            0,
        ),
        ExpertQuant::W4A16G128 => xedeek_l0::MoeKernels::new(catalog).moe_w4a16_down_accum(
            sink,
            &xedeek_l0::MoeW4a16DownAccumArgs {
                x_mid,
                experts_qw: qw,
                experts_sc: sc,
                active_expert_ids: active_ids,
                active_expert_weights: active_wts,
                y,
                num_active,
                hidden,
                inter,
                residual_add,
                split_k: w4_split_k,
            },
            None,
            &[],
        ),
        ExpertQuant::Nvfp4G16 => xedeek_l0::Nvfp4Kernels::new(catalog).moe_nvfp4_down_accum(
            sink,
            &xedeek_l0::MoeNvfp4DownAccumArgs {
                x_mid,
                experts_qw: qw,
                experts_sc: sc,
                experts_global_scales: gs_addr,
                active_expert_ids: active_ids,
                active_expert_weights: active_wts,
                y,
                num_active,
                hidden,
                inter,
                residual_add,
                split_k: 0,
            },
            None,
            &[],
        ),
    }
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
                &xedeek_l0::MoeNvfp4GateUpGroupedArgs {
                    x,
                    experts_qw: qw,
                    experts_sc: sc,
                    experts_global_scales: gs_addr,
                    groups: xedeek_l0::MoeGroupBufs {
                        slots,
                        tok_cnt: cnt,
                        tok_ids: tids,
                        pair_ids: pids,
                        tok_wts: 0,
                    },
                    out_mid,
                    num_groups,
                    group_stride: 8,
                    inter,
                    hidden,
                    gate_cap,
                    up_cap,
                },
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
                &xedeek_l0::MoeNvfp4DownGroupedStage1Args {
                    x_mid,
                    experts_qw: qw,
                    experts_sc: sc,
                    experts_global_scales: gs_addr,
                    groups: xedeek_l0::MoeGroupBufs {
                        slots,
                        tok_cnt: cnt,
                        tok_ids: 0,
                        pair_ids: pids,
                        tok_wts: wts,
                    },
                    pair_out_half: pair_out,
                    num_groups,
                    group_stride: 8,
                    hidden,
                    inter,
                },
                &xedeek_l0::MoeDownReduceArgs {
                    pair_out_half: pair_out,
                    tok_hot_cnt: hcnt,
                    tok_hot_pair_ids: hpids,
                    y,
                    m,
                    top_k,
                    hidden,
                    residual_add,
                },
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

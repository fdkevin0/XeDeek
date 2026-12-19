//! Shared LM head (`W4A16G128`, `Q8_0`, `NVFP4_G16`) execution for single-token decode and `M<=16` Top-64 verify.

use xedeek_core::TensorDType;
use xedeek_hf::PackedLinear;
use xedeek_l0::{
    dispatch_kernel, ComputeSink, DeviceBuffer, HotKernel, ImmediateList, KernelCatalog, L0Context,
    L0Result, PinnedHostBuffer,
};

use crate::causal_target::{argmax_tie_smallest, with_upload_ring};
use crate::linear_dispatch::{dispatch_linear_f16, LinearWeight, WeightQuant};
use crate::EngineError;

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
pub(crate) fn gpu_topk64_logits_f32<S: ComputeSink + ?Sized>(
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

//! Shared LM head (`F16`, `W4A16G128`, `W4A16G32Asym`, `Q8_0`, `NVFP4_G16`) execution for
//! single-token decode and `M<=16` Top-64 verify, with `-inf` masking for 64-padded vocabularies.

use xedeek_core::TensorDType;
use xedeek_gpu::{
    ArgmaxTop1ProbResult, ComputeSink, DenseQuantKernels, DenseQuantLinearArgs, DevBufMut,
    DevBufRef, DeviceArena, DeviceBuffer, GpuArgmaxTop1ProbParams, ImmediateList, KernelCatalog,
    L0Context, L0Result, LowBitKernels, MiscKernels, PinnedHostBuffer, TypedResidual, W4a16Kernels,
};
use xedeek_model_io::PackedLinear;

use crate::causal_target::{argmax_tie_smallest, upload_buf, with_upload_ring, DevSlice};
use crate::linear_dispatch::{
    dense_quant_format, lowbit_dense_format, LinearWeight, LinearWeightRef, WeightQuant,
};
use crate::telemetry::op_profiler::OP_TAG_LM_HEAD_ARGMAX;
use crate::EngineError;

pub use crate::causal_target::LM_VERIFY_TOPK;
const F16_NEG_INF_BITS: u16 = 0xFC00;

/// Lazily allocated pinned-host + device bitmask staging buffers (`0 B` VRAM/RAM until
/// constrained decoding executes on GPU).
pub struct GpuBitmaskStaging {
    ctx: L0Context,
    d_mask: Option<DeviceBuffer>,
    h_mask: Option<PinnedHostBuffer>,
    scratch_words: Vec<u32>,
}

impl GpuBitmaskStaging {
    /// Creates an empty [`GpuBitmaskStaging`] bound to `ctx`, consuming `0 B` until first upload.
    #[must_use]
    pub fn new(ctx: &L0Context) -> Self {
        Self {
            ctx: ctx.clone(),
            d_mask: None,
            h_mask: None,
            scratch_words: Vec::new(),
        }
    }

    /// Invokes `prepare_mask` on CPU into internal scratch and, if active, packs `[m, gpu_stride]`
    /// into pinned memory (zero-padding tail words and clearing bits `>= active_vocab`) and
    /// enqueues an async H2D copy onto `list`.
    ///
    /// Returns `Ok(Some((device_addr, gpu_row_stride_u32)))` when constrained, or `Ok(None)`.
    pub fn prepare_and_upload(
        &mut self,
        list: &mut ImmediateList,
        m: usize,
        (lm_vocab, active_vocab): (usize, usize),
        prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
    ) -> Result<Option<(u64, i32)>, EngineError> {
        let Some(src_stride_u32) = prepare_mask(&mut self.scratch_words) else {
            return Ok(None);
        };
        let gpu_stride = lm_vocab.div_ceil(32).max(src_stride_u32);
        let need_src = m.saturating_mul(src_stride_u32);
        if m == 0 || src_stride_u32 == 0 || self.scratch_words.len() < need_src {
            return Err(EngineError::Runtime(format!(
                "GpuBitmaskStaging invalid shape: m={m}, src_stride={src_stride_u32}, len={}",
                self.scratch_words.len()
            )));
        }
        let n_bytes = m * gpu_stride * 4;
        let alloc_bytes = n_bytes.max(64);
        if self.d_mask.as_ref().is_none_or(|b| b.len() < alloc_bytes) {
            self.d_mask = Some(DeviceBuffer::alloc_aligned(&self.ctx, alloc_bytes)?);
        }
        if self.h_mask.as_ref().is_none_or(|b| b.len() < alloc_bytes) {
            self.h_mask = Some(PinnedHostBuffer::alloc_aligned(&self.ctx, alloc_bytes)?);
        }
        let d_mask = self
            .d_mask
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing d_mask".into()))?;
        let h_mask = self
            .h_mask
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing h_mask".into()))?;

        let dst_words: &mut [u32] = bytemuck::cast_slice_mut(&mut h_mask.as_bytes_mut()[..n_bytes]);
        let active_full = (active_vocab / 32).min(gpu_stride);
        let active_rem = active_vocab % 32;
        for r in 0..m {
            let src = &self.scratch_words[r * src_stride_u32..(r + 1) * src_stride_u32];
            let dst = &mut dst_words[r * gpu_stride..(r + 1) * gpu_stride];
            let copy_n = src.len().min(gpu_stride);
            dst[..copy_n].copy_from_slice(&src[..copy_n]);
            if copy_n < gpu_stride {
                dst[copy_n..].fill(0);
            }
            if active_full < gpu_stride {
                if active_rem > 0 {
                    dst[active_full] &= (1u32 << active_rem) - 1;
                    if active_full + 1 < gpu_stride {
                        dst[active_full + 1..].fill(0);
                    }
                } else {
                    dst[active_full..].fill(0);
                }
            }
        }
        list.copy_h2d(d_mask, h_mask, n_bytes, None, &[])?;
        Ok(Some((d_mask.device_addr(), gpu_stride as i32)))
    }
}

const fn is_supported_lm_head_dtype(dtype: TensorDType) -> bool {
    matches!(
        dtype,
        TensorDType::F16
            | TensorDType::W4A16G128
            | TensorDType::W4A16G32Asym
            | TensorDType::Q8_0
            | TensorDType::Nvfp4G16
            | TensorDType::Mxfp8G32
            | TensorDType::Fp8E4M3
            | TensorDType::Q6K
            | TensorDType::Q5K
            | TensorDType::Iq4Xs
            | TensorDType::Q3K
            | TensorDType::Iq3Xxs
            | TensorDType::Iq3S
    )
}

const fn is_f16_logits_dtype(dtype: TensorDType) -> bool {
    matches!(
        dtype,
        TensorDType::W4A16G128 | TensorDType::W4A16G32Asym | TensorDType::Nvfp4G16
    )
}

/// Shared GPU LM head supporting `F16`, `W4A16G128`, `W4A16G32Asym`, `Q8_0`, and `NVFP4_G16`
/// weights, single-token argmax/logits, and batched `M=1..=16` Top-64 verification extraction.
pub struct LmHeadDevice {
    dtype: TensorDType,
    global_scale: f32,
    vocab: usize,
    active_vocab: usize,
    hidden: usize,
    max_batch: usize,
    d_w: DeviceBuffer,
    d_s: Option<DeviceBuffer>,
    d_pad_neg_inf: Option<DeviceBuffer>,
    d_logits_f16: Option<DeviceBuffer>,
    d_logits_f32: DeviceBuffer,
    d_out_token: DeviceBuffer,
    d_topk_vals: DeviceBuffer,
    d_topk_ids: DeviceBuffer,
    d_argmax_sums: DeviceBuffer,
    d_top1_out: DeviceBuffer,
    h_logits_f32: PinnedHostBuffer,
    h_out_token: PinnedHostBuffer,
    h_topk_vals: PinnedHostBuffer,
    h_topk_ids: PinnedHostBuffer,
    h_top1_out: PinnedHostBuffer,
    bitmask_staging: GpuBitmaskStaging,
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
        Self::load_from_packed_with_active_vocab(ctx, list, packed, packed.rows(), max_batch)
    }

    /// Loads packed LM head weights into GPU VRAM while locking `active_vocab <= packed.rows()`
    /// so `0.0` padded rows (e.g. GGUF `lm_head` padded to a multiple of `64`) are masked to `-inf`
    /// and can never win greedy argmax or enter Top-64.
    pub fn load_from_packed_with_active_vocab(
        ctx: &L0Context,
        list: &mut ImmediateList,
        packed: &PackedLinear,
        active_vocab: usize,
        max_batch: usize,
    ) -> Result<Self, EngineError> {
        let dtype = packed.dtype();
        if !is_supported_lm_head_dtype(dtype) {
            return Err(EngineError::Runtime(format!(
                "unsupported LM head dtype {dtype:?}"
            )));
        }
        let global_scale = packed.global_scale();
        let vocab = packed.rows();
        let hidden = packed.cols();
        let qw_bytes = packed.qweight_bytes();
        let sc_bytes = packed.scale_bytes();

        if vocab == 0 || active_vocab == 0 || active_vocab > vocab || hidden == 0 || max_batch == 0
        {
            return Err(EngineError::Runtime(format!(
                "LmHeadDevice invalid dims: vocab={vocab}, active_vocab={active_vocab}, hidden={hidden}, max_batch={max_batch}"
            )));
        }
        let mut d_w = DeviceBuffer::alloc_aligned(ctx, qw_bytes.len())?;
        let mut d_s = (!sc_bytes.is_empty())
            .then(|| DeviceBuffer::alloc_aligned(ctx, sc_bytes.len()))
            .transpose()?;
        with_upload_ring(ctx, list, |ring, list| {
            ring.enqueue_device_buffer(list, &mut d_w, qw_bytes)?;
            if let Some(scales) = &mut d_s {
                ring.enqueue_device_buffer(list, scales, sc_bytes)?;
            }
            Ok(())
        })?;
        let d_pad_neg_inf = if active_vocab < vocab {
            let pad_cols = vocab - active_vocab;
            Some(if is_f16_logits_dtype(dtype) {
                let words = vec![F16_NEG_INF_BITS; pad_cols];
                upload_buf(ctx, list, bytemuck::cast_slice(&words))?
            } else {
                let vals = vec![f32::NEG_INFINITY; pad_cols];
                upload_buf(ctx, list, bytemuck::cast_slice(&vals))?
            })
        } else {
            None
        };
        let d_logits_f16 = is_f16_logits_dtype(dtype)
            .then(|| DeviceBuffer::alloc_aligned(ctx, max_batch * vocab * 2))
            .transpose()?;
        let d_logits_f32 = DeviceBuffer::alloc_aligned(ctx, max_batch * vocab * 4)?;
        let d_out_token = DeviceBuffer::alloc_aligned(ctx, 4)?;
        let topk_bytes = max_batch * LM_VERIFY_TOPK * 4;
        let d_topk_vals = DeviceBuffer::alloc_aligned(ctx, topk_bytes)?;
        let d_topk_ids = DeviceBuffer::alloc_aligned(ctx, topk_bytes)?;
        let d_argmax_sums = DeviceBuffer::alloc_aligned(ctx, max_batch * 32 * 4)?;
        let top1_out_bytes = max_batch * ArgmaxTop1ProbResult::BYTE_SIZE;
        let d_top1_out = DeviceBuffer::alloc_aligned(ctx, top1_out_bytes)?;
        let vram_bytes = (d_w.len()
            + d_s.as_ref().map_or(0, DeviceBuffer::len)
            + d_pad_neg_inf.as_ref().map_or(0, DeviceBuffer::len)
            + d_logits_f16.as_ref().map_or(0, DeviceBuffer::len)
            + d_logits_f32.len()
            + d_out_token.len()
            + 2 * topk_bytes
            + d_argmax_sums.len()
            + d_top1_out.len()) as u64;

        Ok(Self {
            dtype,
            global_scale,
            vocab,
            active_vocab,
            hidden,
            max_batch,
            d_w,
            d_s,
            d_pad_neg_inf,
            d_logits_f16,
            d_logits_f32,
            d_out_token,
            d_topk_vals,
            d_topk_ids,
            d_argmax_sums,
            d_top1_out,
            h_logits_f32: PinnedHostBuffer::alloc_aligned(ctx, vocab * 4)?,
            h_out_token: PinnedHostBuffer::alloc_aligned(ctx, 4)?,
            h_topk_vals: PinnedHostBuffer::alloc_aligned(ctx, topk_bytes)?,
            h_topk_ids: PinnedHostBuffer::alloc_aligned(ctx, topk_bytes)?,
            h_top1_out: PinnedHostBuffer::alloc_aligned(ctx, top1_out_bytes)?,
            bitmask_staging: GpuBitmaskStaging::new(ctx),
            vram_bytes,
        })
    }

    /// Weight format (`F16`, `W4A16G128`, `Q8_0`, or `Nvfp4G16`).
    #[inline]
    #[must_use]
    pub const fn dtype(&self) -> TensorDType {
        self.dtype
    }
    /// Device address of LM head group scales, zero for FP16.
    #[inline]
    #[must_use]
    pub fn scale_addr(&self) -> u64 {
        self.d_s.as_ref().map_or(0, DeviceBuffer::device_addr)
    }
    /// Device address of FP32 logits scratch buffer (`max_batch * vocab * 4` bytes).
    #[inline]
    #[must_use]
    pub fn logits_f32_addr(&self) -> u64 {
        self.d_logits_f32.device_addr()
    }
    /// Borrows this LM head's weight/scale buffers as a typed [`LinearWeightRef`].
    pub fn weight_ref(&self) -> Result<LinearWeightRef<'_>, EngineError> {
        let quant = WeightQuant::from_tensor_dtype(self.dtype)?;
        LinearWeightRef::from_device_buffers(
            quant,
            &self.d_w,
            self.d_s.as_ref(),
            self.global_scale,
            self.vocab as i32,
            self.hidden as i32,
        )
        .map_err(EngineError::from)
    }

    /// Total VRAM consumed by weights and logit buffers in bytes.
    #[inline]
    #[must_use]
    pub const fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    fn dispatch_logits(
        &mut self,
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        norm_hidden: DevBufRef<'_, u16>,
        m: i32,
    ) -> Result<Option<u64>, EngineError> {
        list.set_profile_tag(OP_TAG_LM_HEAD_ARGMAX);
        debug_assert!(self.active_vocab == self.vocab || self.d_pad_neg_inf.is_some());
        let (v_i32, h_i32, m_u) = (self.vocab as i32, self.hidden as i32, m as usize);
        match self.dtype {
            TensorDType::W4A16G128 | TensorDType::W4A16G32Asym | TensorDType::Nvfp4G16 => {
                let quant = WeightQuant::from_tensor_dtype(self.dtype)?;
                let weights = LinearWeightRef::from_device_buffers(
                    quant,
                    &self.d_w,
                    self.d_s.as_ref(),
                    self.global_scale,
                    v_i32,
                    h_i32,
                )?;
                let logits_f16 = self
                    .d_logits_f16
                    .as_mut()
                    .ok_or_else(|| EngineError::Runtime("missing d_logits_f16".into()))?;
                let f16_addr = logits_f16.device_addr();
                let out_buf = logits_f16.typed_subslice_mut::<u16>(0, m_u * self.vocab)?;
                weights.dispatch(catalog, list, norm_hidden, out_buf, TypedResidual::None, m)?;
                if let Some(pad_buf) = self.d_pad_neg_inf.as_ref() {
                    let pad_bytes = (self.vocab - self.active_vocab) * 2;
                    for r in 0..m_u {
                        let dst_off = (r * self.vocab + self.active_vocab) * 2;
                        list.copy_d2d_at(logits_f16, dst_off, pad_buf, 0, pad_bytes, None, &[])?;
                    }
                }
                Ok(Some(f16_addr))
            }
            TensorDType::F16
            | TensorDType::Q8_0
            | TensorDType::Mxfp8G32
            | TensorDType::Fp8E4M3
            | TensorDType::Q6K
            | TensorDType::Q5K
            | TensorDType::Iq4Xs
            | TensorDType::Q3K
            | TensorDType::Iq3Xxs
            | TensorDType::Iq3S => {
                dispatch_lm_head_f32(
                    catalog,
                    list,
                    WeightQuant::from_tensor_dtype(self.dtype)?,
                    norm_hidden.device_addr(),
                    self.d_w.device_addr(),
                    self.scale_addr(),
                    self.d_logits_f32.device_addr(),
                    (m, v_i32, h_i32),
                )?;
                if let Some(pad_buf) = self.d_pad_neg_inf.as_ref() {
                    let pad_bytes = (self.vocab - self.active_vocab) * 4;
                    for r in 0..m_u {
                        let dst_off = (r * self.vocab + self.active_vocab) * 4;
                        list.copy_d2d_at(
                            &mut self.d_logits_f32,
                            dst_off,
                            pad_buf,
                            0,
                            pad_bytes,
                            None,
                            &[],
                        )?;
                    }
                }
                Ok(None)
            }
            other => Err(EngineError::Runtime(format!(
                "unsupported LM head dtype {other:?}"
            ))),
        }
    }

    /// Evaluates single-token LM head on `norm_hidden` and returns `(argmax_id, optional_logits)`.
    pub fn forward_last_token(
        &mut self,
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        norm_hidden: DevBufRef<'_, u16>,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let v_i32 = self.vocab as i32;
        let gpu_fast_ok = !want_logits
            && (self.active_vocab == self.vocab || self.d_pad_neg_inf.is_some())
            && self.vocab >= 64;
        if let Some(f16_addr) = self.dispatch_logits(catalog, list, norm_hidden, 1)? {
            if gpu_fast_ok && self.vocab.is_multiple_of(64) {
                let logits_buf = self
                    .d_logits_f16
                    .as_ref()
                    .expect("f16 logits buffer allocated when dispatch_logits returns Some")
                    .typed_subslice_ref::<u16>(0, self.vocab)?;
                let out_tok_buf = self.d_out_token.as_typed_mut::<i32>()?;
                MiscKernels::new(catalog).gpu_argmax_f16_single(
                    list,
                    logits_buf,
                    out_tok_buf,
                    None,
                    1,
                    v_i32,
                    None,
                    &[],
                )?;
                return read_single_i32(list, &self.d_out_token, &mut self.h_out_token)
                    .map(|t| (t.min(self.active_vocab.saturating_sub(1) as i32), None));
            }
            MiscKernels::new(catalog).f16_to_f32(
                list,
                f16_addr,
                self.d_logits_f32.device_addr(),
                self.active_vocab as u64,
                None,
                &[],
            )?;
        } else if gpu_fast_ok {
            let misc = MiscKernels::new(catalog);
            if self.vocab >= 32_768 {
                misc.gpu_argmax_f32_2stage(
                    list,
                    self.d_logits_f32.device_addr(),
                    self.d_out_token.device_addr(),
                    None,
                    self.d_topk_vals.device_addr(),
                    self.d_topk_ids.device_addr(),
                    1,
                    v_i32,
                    None,
                    &[],
                )?;
            } else {
                misc.gpu_argmax_f32_single(
                    list,
                    self.d_logits_f32.device_addr(),
                    self.d_out_token.device_addr(),
                    None,
                    1,
                    v_i32,
                    None,
                    &[],
                )?;
            }
            return read_single_i32(list, &self.d_out_token, &mut self.h_out_token)
                .map(|t| (t.min(self.active_vocab.saturating_sub(1) as i32), None));
        }
        let n_bytes = self.active_vocab * 4;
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

    /// Evaluates single-token LM head on `norm_hidden` and returns exact
    /// `(argmax_id, top1_softmax_prob, max_logit)` using the 32-WG 2-stage readout kernel.
    pub fn forward_last_token_argmax_top1_prob(
        &mut self,
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        norm_hidden: DevBufRef<'_, u16>,
    ) -> Result<(i32, f32, f32), EngineError> {
        let misc = MiscKernels::new(catalog);
        if let Some(f16_addr) = self.dispatch_logits(catalog, list, norm_hidden, 1)? {
            misc.f16_to_f32(
                list,
                f16_addr,
                self.d_logits_f32.device_addr(),
                self.vocab as u64,
                None,
                &[],
            )?;
        }
        let params = GpuArgmaxTop1ProbParams {
            logits: self.d_logits_f32.device_addr(),
            scratch_vals: self.d_topk_vals.device_addr(),
            scratch_idxs: self.d_topk_ids.device_addr(),
            scratch_sums: self.d_argmax_sums.device_addr(),
            out_results: self.d_top1_out.device_addr(),
            m: 1,
            vocab: self.vocab as i32,
        };
        misc.gpu_argmax_top1_prob_f32(list, &params, None, &[])?;
        let n_bytes = ArgmaxTop1ProbResult::BYTE_SIZE;
        list.copy_d2h(&mut self.h_top1_out, &self.d_top1_out, n_bytes, None, &[])?;
        list.synchronize()?;
        let raw = &self.h_top1_out.as_bytes()[..n_bytes];
        let argmax_id = u32::from_le_bytes(
            raw[0..4]
                .try_into()
                .map_err(|_| EngineError::Runtime("invalid argmax_id D2H bytes".into()))?,
        ) as i32;
        let top1_prob = f32::from_le_bytes(
            raw[4..8]
                .try_into()
                .map_err(|_| EngineError::Runtime("invalid top1_prob D2H bytes".into()))?,
        );
        let max_logit = f32::from_le_bytes(
            raw[8..12]
                .try_into()
                .map_err(|_| EngineError::Runtime("invalid max_logit D2H bytes".into()))?,
        );
        Ok((
            argmax_id.min(self.active_vocab.saturating_sub(1) as i32),
            top1_prob,
            max_logit,
        ))
    }

    /// Evaluates batched LM head (`1 <= m <= max_batch`) and extracts Top-64 logits/IDs.
    pub fn forward_verify_topk64(
        &mut self,
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        norm_hidden: DevBufRef<'_, u16>,
        m: usize,
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        self.forward_verify_topk64_masked(
            catalog,
            list,
            norm_hidden,
            m,
            &mut |_| None,
            out_vals,
            out_ids,
        )
    }

    /// Evaluates batched LM head (`1 <= m <= max_batch`), invokes `prepare_mask` on CPU while
    /// GPU executes the trunk + LM head GEMV, uploads the compact bitmask H2D if present, and
    /// extracts GPU-masked Top-64 logits/IDs.
    #[expect(
        clippy::too_many_arguments,
        reason = "batched masked Top-64 LM-head dispatch with overlapped CPU bitmask callback"
    )]
    pub fn forward_verify_topk64_masked(
        &mut self,
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        norm_hidden: DevBufRef<'_, u16>,
        m: usize,
        prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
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
        let f16_opt = self.dispatch_logits(catalog, list, norm_hidden, m_i32)?;
        let gpu_mask = self.bitmask_staging.prepare_and_upload(
            list,
            m,
            (self.vocab, self.active_vocab),
            prepare_mask,
        )?;
        if let Some(f16_addr) = f16_opt {
            MiscKernels::new(catalog).gpu_topk64_logits_f16(
                list,
                f16_addr,
                self.d_topk_vals.device_addr(),
                self.d_topk_ids.device_addr(),
                m_i32,
                v_i32,
                gpu_mask,
                None,
                &[],
            )?;
        } else {
            MiscKernels::new(catalog).gpu_topk64_logits_f32(
                list,
                self.d_logits_f32.device_addr(),
                self.d_topk_vals.device_addr(),
                self.d_topk_ids.device_addr(),
                m_i32,
                v_i32,
                gpu_mask,
                None,
                &[],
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
        if self.active_vocab < self.vocab {
            let limit = self.active_vocab as i32;
            let pad_id = if gpu_mask.is_some() { -1 } else { 0 };
            for (val, id) in out_vals[..need].iter_mut().zip(&mut out_ids[..need]) {
                if *id >= limit {
                    *val = f32::NEG_INFINITY;
                    *id = pad_id;
                }
            }
        }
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
    logits_f16: DevBufRef<'_, u16>,
    out_token: DevBufMut<'_, i32>,
    vocab_map: Option<DevBufRef<'_, i32>>,
    scratch_vals: u64,
    scratch_idxs: u64,
    m: i32,
    vocab: i32,
    force_2stage: bool,
) -> L0Result<()> {
    let misc = MiscKernels::new(catalog);
    let two_stage = force_2stage
        || (vocab >= 32_768 && (vocab % 64) == 0 && logits_f16.device_addr().is_multiple_of(64));
    if two_stage {
        misc.gpu_argmax_f16_2stage(
            list,
            logits_f16.device_addr(),
            out_token.device_addr(),
            vocab_map.map(|v| v.device_addr()),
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

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat LM head projection operands across F16 and Q8G128 formats"
)]
pub(crate) fn dispatch_lm_head_f32<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    quant: WeightQuant,
    x: u64,
    weight: u64,
    scales: u64,
    out: u64,
    (m, n, k): (i32, i32, i32),
) -> L0Result<()> {
    if let Some(format) = lowbit_dense_format(quant) {
        return LowBitKernels::new(catalog).linear(
            sink,
            format,
            &DenseQuantLinearArgs {
                x,
                qweight: weight,
                scales,
                bias: None,
                residual_add: None,
                y: out,
                m,
                n,
                k,
                fp32_out: true,
            },
            None,
            &[],
        );
    }
    if let Some(format) = dense_quant_format(quant) {
        return DenseQuantKernels::new(catalog).linear(
            sink,
            format,
            &DenseQuantLinearArgs {
                x,
                qweight: weight,
                scales,
                bias: None,
                residual_add: None,
                y: out,
                m,
                n,
                k,
                fp32_out: true,
            },
            None,
            &[],
        );
    }
    let w4 = W4a16Kernels::new(catalog);
    if quant == WeightQuant::F16 {
        let args = xedeek_gpu::F16LinearArgs {
            x,
            weight,
            out,
            m,
            n,
            k,
            epilogue: xedeek_gpu::F16Epilogue::Logits,
        };
        w4.f16_linear(sink, &args, None, &[])
    } else {
        w4.q8_lm_head(sink, x, weight, scales, out, m, n, k)
    }
}

/// Workspace device slices required by arena-backed target LM-head dispatch and readout.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LmHeadWsSlices {
    pub(crate) norm: DevSlice,
    pub(crate) logits_f16: DevSlice,
    pub(crate) logits_f32: DevSlice,
    pub(crate) out_token: DevSlice,
    pub(crate) argmax_vals: DevSlice,
    pub(crate) argmax_idxs: DevSlice,
}

#[derive(Clone, Copy)]
pub(crate) enum TargetReadout {
    Argmax,
    TopK64(Option<(u64, i32)>),
    Logits,
}

/// Output destination for [`TargetLmCtx::readout_batch`].
pub(crate) enum BatchLmOut<'a> {
    TopK64(&'a mut [f32], &'a mut [i32]),
    Argmax(&'a mut [i32]),
}

/// Borrowed execution context for arena-backed target LM-head dispatch and D2H readout.
pub(crate) struct TargetLmCtx<'a> {
    pub(crate) cat: &'a KernelCatalog,
    pub(crate) list: &'a mut ImmediateList,
    pub(crate) weight_arena: &'a DeviceArena,
    pub(crate) ws_arena: &'a mut DeviceArena,
    pub(crate) lm: LinearWeight,
    pub(crate) ws: LmHeadWsSlices,
}

const fn is_f32_logits_quant(quant: WeightQuant) -> bool {
    matches!(
        quant,
        WeightQuant::F16
            | WeightQuant::Q8G128
            | WeightQuant::Mxfp8G32
            | WeightQuant::Fp8E4M3
            | WeightQuant::Q6K
            | WeightQuant::Q5K
            | WeightQuant::Iq4Xs
            | WeightQuant::Q3K
            | WeightQuant::Iq3Xxs
            | WeightQuant::Iq3S
    )
}

fn dispatch_f32_readout(
    misc: MiscKernels<'_>,
    list: &mut ImmediateList,
    ws: &LmHeadWsSlices,
    (m, v): (i32, i32),
    readout: TargetReadout,
) -> L0Result<()> {
    let (f32_out, out, vals, ids) = (
        ws.logits_f32.addr(),
        ws.out_token.addr(),
        ws.argmax_vals.addr(),
        ws.argmax_idxs.addr(),
    );
    match readout {
        TargetReadout::Argmax if v >= 32_768 => {
            misc.gpu_argmax_f32_2stage(list, f32_out, out, None, vals, ids, m, v, None, &[])
        }
        TargetReadout::Argmax => {
            misc.gpu_argmax_f32_single(list, f32_out, out, None, m, v, None, &[])
        }
        TargetReadout::TopK64(bitmask) => {
            misc.gpu_topk64_logits_f32(list, f32_out, vals, ids, m, v, bitmask, None, &[])
        }
        TargetReadout::Logits => Ok(()),
    }
}

impl TargetLmCtx<'_> {
    /// Submits only the LM-head projection GEMV to `list`, returning `true` when outputs live in
    /// `ws.logits_f32` (and `false` for `ws.logits_f16`).
    pub(crate) fn dispatch_logits(&mut self, m: i32) -> Result<bool, EngineError> {
        let Self {
            cat,
            list,
            weight_arena,
            ws_arena,
            lm,
            ws,
        } = self;
        let list: &mut ImmediateList = list;
        let v = lm.out_features;
        list.set_profile_tag(OP_TAG_LM_HEAD_ARGMAX);
        if is_f32_logits_quant(lm.quant) {
            dispatch_lm_head_f32(
                cat,
                list,
                lm.quant,
                ws.norm.addr(),
                lm.w.addr(),
                lm.s.addr(),
                ws.logits_f32.addr(),
                (m, v, lm.in_features),
            )?;
            Ok(true)
        } else {
            lm.linear_f16(
                cat,
                list,
                weight_arena,
                ws_arena,
                (ws.norm, ws.logits_f16),
                m,
            )?;
            Ok(false)
        }
    }

    /// Dispatches the readout kernel (`Argmax`, `TopK64`, or `f16_to_f32` conversion) matching
    /// `is_f32` returned by [`Self::dispatch_logits`].
    pub(crate) fn dispatch_readout(
        &mut self,
        m: i32,
        is_f32: bool,
        readout: TargetReadout,
    ) -> Result<(), EngineError> {
        let Self {
            cat,
            list,
            ws_arena,
            lm,
            ws,
            ..
        } = self;
        let list: &mut ImmediateList = list;
        let (v, f32_out, vals, ids) = (
            lm.out_features,
            ws.logits_f32.addr(),
            ws.argmax_vals.addr(),
            ws.argmax_idxs.addr(),
        );
        let misc = MiscKernels::new(cat);
        if is_f32 {
            dispatch_f32_readout(misc, list, ws, (m, v), readout)?;
        } else {
            match readout {
                TargetReadout::TopK64(bitmask) => {
                    misc.gpu_topk64_logits_f16(
                        list,
                        ws.logits_f16.addr(),
                        vals,
                        ids,
                        m,
                        v,
                        bitmask,
                        None,
                        &[],
                    )?;
                }
                TargetReadout::Argmax => {
                    let mut scope = ws_arena.disjoint_scope();
                    let logits = ws
                        .logits_f16
                        .borrow_ref::<u16>(&mut scope, (m * v) as usize)?;
                    let out_buf = ws.out_token.borrow_mut::<i32>(&mut scope, m as usize)?;
                    dispatch_f16_argmax(cat, list, logits, out_buf, None, vals, ids, m, v, false)?;
                }
                TargetReadout::Logits => {
                    misc.f16_to_f32(
                        list,
                        ws.logits_f16.addr(),
                        f32_out,
                        m as u64 * v as u64,
                        None,
                        &[],
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Dispatches arena-backed target LM head (`F16`/`Q8G128`/`MXFP8`/`Q6_K`/`Q5_K` FP32 path or
    /// `W4`/`NVFP4` FP16 path) followed by argmax, Top-64 extraction, or FP32 logit conversion.
    pub(crate) fn dispatch(&mut self, m: i32, readout: TargetReadout) -> Result<(), EngineError> {
        let is_f32 = self.dispatch_logits(m)?;
        self.dispatch_readout(m, is_f32, readout)
    }

    /// Runs target LM head + D2H copy + sync into `out` (shared by batch decode & verify).
    pub(crate) fn readout_batch(
        &mut self,
        (h_vals, h_ids): (&mut PinnedHostBuffer, &mut PinnedHostBuffer),
        m: usize,
        out: BatchLmOut<'_>,
    ) -> Result<(), EngineError> {
        let readout = match out {
            BatchLmOut::TopK64(..) => TargetReadout::TopK64(None),
            BatchLmOut::Argmax(_) => TargetReadout::Argmax,
        };
        self.dispatch(m as i32, readout)?;
        self.finish_batch_d2h((h_vals, h_ids), m, out)
    }

    /// Runs target LM head GEMV, invokes `prepare_mask` on CPU overlapped with GPU execution,
    /// uploads the compact bitmask H2D if active, and extracts masked Top-64 D2H into `out`.
    #[expect(
        clippy::too_many_arguments,
        reason = "arena-backed masked Top-64 readout with overlapped CPU bitmask upload"
    )]
    pub(crate) fn readout_batch_masked(
        &mut self,
        bitmask_staging: &mut GpuBitmaskStaging,
        (h_vals, h_ids): (&mut PinnedHostBuffer, &mut PinnedHostBuffer),
        m: usize,
        active_vocab: usize,
        prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        let is_f32 = self.dispatch_logits(m as i32)?;
        let lm_vocab = self.lm.out_features as usize;
        let gpu_mask = bitmask_staging.prepare_and_upload(
            self.list,
            m,
            (lm_vocab, active_vocab),
            prepare_mask,
        )?;
        self.dispatch_readout(m as i32, is_f32, TargetReadout::TopK64(gpu_mask))?;
        self.finish_batch_d2h((h_vals, h_ids), m, BatchLmOut::TopK64(out_vals, out_ids))
    }

    fn finish_batch_d2h(
        &mut self,
        (h_vals, h_ids): (&mut PinnedHostBuffer, &mut PinnedHostBuffer),
        m: usize,
        out: BatchLmOut<'_>,
    ) -> Result<(), EngineError> {
        let (arena, list, ws) = (&*self.ws_arena, &mut *self.list, self.ws);
        match &out {
            BatchLmOut::TopK64(..) => {
                let nb = m * LM_VERIFY_TOPK * 4;
                ws.argmax_vals
                    .copy_d2h(arena, list, h_vals, 0, nb, None, &[])?;
                ws.argmax_idxs
                    .copy_d2h(arena, list, h_ids, 0, nb, None, &[])?;
            }
            BatchLmOut::Argmax(_) => {
                ws.out_token
                    .copy_d2h(arena, list, h_ids, 0, m * 4, None, &[])?;
            }
        }
        list.synchronize()?;
        match out {
            BatchLmOut::TopK64(vals, ids) => {
                let (n, nb) = (m * LM_VERIFY_TOPK, m * LM_VERIFY_TOPK * 4);
                vals[..n].copy_from_slice(bytemuck::cast_slice(&h_vals.as_bytes()[..nb]));
                ids[..n].copy_from_slice(bytemuck::cast_slice(&h_ids.as_bytes()[..nb]));
            }
            BatchLmOut::Argmax(ids) => {
                ids[..m].copy_from_slice(bytemuck::cast_slice(&h_ids.as_bytes()[..m * 4]));
            }
        }
        Ok(())
    }

    /// Runs single-token target LM head + D2H copy + sync for argmax or full FP32 logits.
    pub(crate) fn readout_last_token(
        &mut self,
        (h_out_tok, h_logits): (&mut PinnedHostBuffer, &mut PinnedHostBuffer),
        active_vocab: usize,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        if !want_logits {
            let mut tok = [0i32; 1];
            self.readout_batch((h_logits, h_out_tok), 1, BatchLmOut::Argmax(&mut tok))?;
            return Ok((tok[0], None));
        }
        self.dispatch(1, TargetReadout::Logits)?;
        let nb = active_vocab * 4;
        self.ws
            .logits_f32
            .copy_d2h(self.ws_arena, self.list, h_logits, 0, nb, None, &[])?;
        self.list.synchronize()?;
        let logits: Vec<f32> = bytemuck::cast_slice(&h_logits.as_bytes()[..nb]).to_vec();
        Ok((argmax_tie_smallest(&logits), Some(logits)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mask_padded_row_f32(row: &mut [f32], active_vocab: usize) {
        row[active_vocab..].fill(f32::NEG_INFINITY);
    }

    #[test]
    fn padded_vocab_32001_to_32064_with_all_negative_real_logits_never_selects_pad_rows() {
        let (real_vocab, padded_vocab) = (32_001usize, 32_064usize);
        let mut padded_logits = vec![-5.0f32; padded_vocab];
        // Padded rows `[32001..32064)` come out of zero-padded matmul as `0.0` (> `-0.125`!).
        padded_logits[real_vocab..].fill(0.0);
        padded_logits[32_000] = -0.125;

        // Without masking or active_vocab truncation, `0.0` at 32001 would wrongly beat `-0.125`.
        assert_eq!(argmax_tie_smallest(&padded_logits), 32_001);

        // Host D2H slice `[..active_vocab]` and GPU `-inf` tail mask both lock winner to `32000`.
        assert_eq!(argmax_tie_smallest(&padded_logits[..real_vocab]), 32_000);
        mask_padded_row_f32(&mut padded_logits, real_vocab);
        assert_eq!(argmax_tie_smallest(&padded_logits), 32_000);
        assert!(is_supported_lm_head_dtype(TensorDType::W4A16G32Asym));
        assert!(is_f16_logits_dtype(TensorDType::W4A16G32Asym));
    }
}

//! Shared LM head (`F16`, `W4A16G128`, `W4A16G32Asym`, `Q8_0`, `NVFP4_G16`) execution for
//! single-token decode and `M<=16` Top-64 verify, with `-inf` masking for 64-padded vocabularies.

use xedeek_core::TensorDType;
use xedeek_hf::PackedLinear;
use xedeek_l0::{
    ComputeSink, DevBufMut, DevBufRef, DeviceArena, DeviceBuffer, ImmediateList, KernelCatalog,
    L0Context, L0Result, MiscKernels, PinnedHostBuffer, TypedResidual, W4a16Kernels,
};

use crate::causal_target::{argmax_tie_smallest, upload_buf, with_upload_ring, DevSlice};
use crate::linear_dispatch::{LinearWeight, LinearWeightRef, WeightQuant};
use crate::EngineError;

/// Top-K candidates returned per verified token by [`LmHeadDevice::forward_verify_topk64`].
pub const LM_VERIFY_TOPK: usize = 64;
const F16_NEG_INF_BITS: u16 = 0xFC00;

const fn is_supported_lm_head_dtype(dtype: TensorDType) -> bool {
    matches!(
        dtype,
        TensorDType::F16
            | TensorDType::W4A16G128
            | TensorDType::W4A16G32Asym
            | TensorDType::Q8_0
            | TensorDType::Nvfp4G16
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
        let vram_bytes = (d_w.len()
            + d_s.as_ref().map_or(0, DeviceBuffer::len)
            + d_pad_neg_inf.as_ref().map_or(0, DeviceBuffer::len)
            + d_logits_f16.as_ref().map_or(0, DeviceBuffer::len)
            + d_logits_f32.len()
            + d_out_token.len()
            + 2 * topk_bytes) as u64;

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
            h_logits_f32: PinnedHostBuffer::alloc_aligned(ctx, vocab * 4)?,
            h_out_token: PinnedHostBuffer::alloc_aligned(ctx, 4)?,
            h_topk_vals: PinnedHostBuffer::alloc_aligned(ctx, topk_bytes)?,
            h_topk_ids: PinnedHostBuffer::alloc_aligned(ctx, topk_bytes)?,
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
            TensorDType::F16 | TensorDType::Q8_0 => {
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
            MiscKernels::new(catalog).gpu_topk64_logits_f32(
                list,
                self.d_logits_f32.device_addr(),
                self.d_topk_vals.device_addr(),
                self.d_topk_ids.device_addr(),
                1,
                v_i32,
                None,
                &[],
            )?;
            return read_single_i32(list, &self.d_topk_ids, &mut self.h_out_token)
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
        if let Some(f16_addr) = self.dispatch_logits(catalog, list, norm_hidden, m_i32)? {
            MiscKernels::new(catalog).gpu_topk64_logits_f16(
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
            MiscKernels::new(catalog).gpu_topk64_logits_f32(
                list,
                self.d_logits_f32.device_addr(),
                self.d_topk_vals.device_addr(),
                self.d_topk_ids.device_addr(),
                m_i32,
                v_i32,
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
            for (val, id) in out_vals[..need].iter_mut().zip(&mut out_ids[..need]) {
                if *id >= limit {
                    *val = f32::NEG_INFINITY;
                    *id = 0;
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

/// Dispatches FP16 LM head projection followed by Top-64 logit/ID extraction.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors LM head linear projection + Top-64 kernel operands"
)]
pub(crate) fn dispatch_lm_head_topk64_f16(
    catalog: &KernelCatalog,
    list: &mut ImmediateList,
    lm: LinearWeightRef<'_>,
    norm_hidden: DevBufRef<'_, u16>,
    logits_f16: DevBufMut<'_, u16>,
    topk_vals: u64,
    topk_ids: u64,
    m: i32,
    vocab: i32,
) -> L0Result<()> {
    let logits_addr = logits_f16.device_addr();
    lm.dispatch(
        catalog,
        list,
        norm_hidden,
        logits_f16,
        TypedResidual::None,
        m,
    )?;
    MiscKernels::new(catalog).gpu_topk64_logits_f16(
        list,
        logits_addr,
        topk_vals,
        topk_ids,
        m,
        vocab,
        None,
        &[],
    )
}

/// Convenience wrapper for [`dispatch_lm_head_topk64_f16`] when both `norm_hidden` and `logits_f16`
/// live in `ws_arena` and `lm` lives in `weight_arena`.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors arena-backed LM head projection + Top-64 operands"
)]
pub(crate) fn dispatch_lm_head_topk64_f16_arena(
    catalog: &KernelCatalog,
    list: &mut ImmediateList,
    weight_arena: &DeviceArena,
    ws_arena: &mut DeviceArena,
    lm: &LinearWeight,
    norm_hidden: DevSlice,
    logits_f16: DevSlice,
    topk_vals: u64,
    topk_ids: u64,
    m: i32,
) -> L0Result<()> {
    let (m_u, v_u, h_u) = (
        m as usize,
        lm.out_features as usize,
        lm.in_features as usize,
    );
    let mut scope = ws_arena.disjoint_scope();
    let x_buf = norm_hidden.borrow_ref::<u16>(&mut scope, m_u * h_u)?;
    let out_buf = logits_f16.borrow_mut::<u16>(&mut scope, m_u * v_u)?;
    dispatch_lm_head_topk64_f16(
        catalog,
        list,
        lm.borrow(weight_arena)?,
        x_buf,
        out_buf,
        topk_vals,
        topk_ids,
        m,
        lm.out_features,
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
    let w4 = W4a16Kernels::new(catalog);
    if quant == WeightQuant::F16 {
        let args = xedeek_l0::F16LinearArgs {
            x,
            weight,
            out,
            m,
            n,
            k,
            epilogue: xedeek_l0::F16Epilogue::Logits,
        };
        w4.f16_linear(sink, &args, None, &[])
    } else {
        w4.q8_lm_head(sink, x, weight, scales, out, m, n, k)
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

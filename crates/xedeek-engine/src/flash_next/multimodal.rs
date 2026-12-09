//! Per-request multimodal embedding injection and exact interleaved M-RoPE tables
//! for `qwen4_moe_vision` (`mrope_section = [11, 11, 10]`, `mrope_interleaved = true`).

use xedeek_hf::vision::{
    build_mrope_position_ids, interleaved_mrope_axis_map, MropeAxis, MropeSegment,
    QWEN4_MROPE_SECTION,
};
use xedeek_l0::{DeviceBuffer, ImmediateList, L0Context};
use xedeek_runtime::api::MultimodalEmbedding;

use crate::causal_target::upload_buf;
use crate::EngineError;

const SPATIAL_MERGE_SIZE: u32 = 2;

/// Active per-request multimodal state attached to [`LoadedModel`](super::model_types::LoadedModel).
pub(crate) struct ActiveMultimodalState {
    pub(crate) inputs: Vec<MultimodalEmbedding>,
    d_rope_cos: DeviceBuffer,
    d_rope_sin: DeviceBuffer,
    cos_bytes: Vec<u8>,
    sin_bytes: Vec<u8>,
    pub(crate) cap_tokens: usize,
    pub(crate) rope_delta: i32,
    half_rot: usize,
    rope_theta: f32,
}

fn rope_inv_freqs(half_rot: usize, theta: f32) -> Vec<f64> {
    let rot_d = (2 * half_rot) as f64;
    (0..half_rot)
        .map(|i| 1.0_f64 / f64::from(theta).powf(((2 * i) as f64) / rot_d))
        .collect()
}

#[inline]
fn push_cos_sin(cos: &mut Vec<u8>, sin: &mut Vec<u8>, ang: f64) {
    cos.extend_from_slice(&(ang.cos() as f32).to_le_bytes());
    sin.extend_from_slice(&(ang.sin() as f32).to_le_bytes());
}

fn append_1d_rows(
    cos: &mut Vec<u8>,
    sin: &mut Vec<u8>,
    range: std::ops::Range<usize>,
    delta: i32,
    freqs: &[f64],
) {
    for pos in range {
        let p = f64::from((pos as i32) + delta);
        for &f in freqs {
            push_cos_sin(cos, sin, p * f);
        }
    }
}

/// Builds 1D partial-RoPE `(cos_bytes, sin_bytes)` tables for `0..max_ctx`.
pub(crate) fn build_1d_rope_cos_sin(
    max_ctx: usize,
    half_rot: usize,
    theta: f32,
) -> (Vec<u8>, Vec<u8>) {
    let (freqs, cap) = (rope_inv_freqs(half_rot, theta), max_ctx * half_rot * 4);
    let (mut cos, mut sin) = (Vec::with_capacity(cap), Vec::with_capacity(cap));
    append_1d_rows(&mut cos, &mut sin, 0..max_ctx, 0, &freqs);
    (cos, sin)
}

/// Validates multimodal inputs, builds `(cos_bytes, sin_bytes)` for `0..cap_tokens`,
/// and returns `(cos_bytes, sin_bytes, rope_delta)`.
pub(crate) fn build_mrope_cos_sin_tables(
    prompt_len: usize,
    cap_tokens: usize,
    half_rot: usize,
    rope_theta: f32,
    hidden_size: usize,
    inputs: &[MultimodalEmbedding],
) -> Result<(Vec<u8>, Vec<u8>, i32), EngineError> {
    let axis_map = interleaved_mrope_axis_map(QWEN4_MROPE_SECTION);
    let err = |m: String| Err(EngineError::Runtime(m));
    if half_rot != axis_map.len() {
        return err(format!(
            "interleaved M-RoPE requires half_rot={} (got {half_rot})",
            axis_map.len()
        ));
    }
    if cap_tokens < prompt_len {
        return err(format!(
            "M-RoPE cap_tokens ({cap_tokens}) < prompt_len ({prompt_len})"
        ));
    }

    let (mut segs, mut cursor) = (Vec::with_capacity(inputs.len() * 2 + 1), 0usize);
    for mm in inputs {
        let ([gt, gh, gw], off) = (mm.grid_thw, mm.token_offset);
        if gt == 0
            || gh == 0
            || gw == 0
            || !gh.is_multiple_of(SPATIAL_MERGE_SIZE)
            || !gw.is_multiple_of(SPATIAL_MERGE_SIZE)
        {
            return err(format!("invalid multimodal grid_thw {:?}", mm.grid_thw));
        }
        let n_tok = (gt * (gh / SPATIAL_MERGE_SIZE) * (gw / SPATIAL_MERGE_SIZE)) as usize;
        let exp = n_tok * hidden_size;
        if mm.embeddings_f16.len() != exp {
            return err(format!(
                "multimodal embeddings_f16 len {} != expected {exp}",
                mm.embeddings_f16.len()
            ));
        }
        if off < cursor || off + n_tok > prompt_len {
            return err(format!(
                "multimodal span [{off}..{}] out of bounds (cursor={cursor}, prompt={prompt_len})",
                off + n_tok
            ));
        }
        if off > cursor {
            segs.push(MropeSegment::Text {
                count: off - cursor,
            });
        }
        segs.push(MropeSegment::Vision {
            grid_thw: mm.grid_thw,
        });
        cursor = off + n_tok;
    }
    if cursor < prompt_len {
        segs.push(MropeSegment::Text {
            count: prompt_len - cursor,
        });
    }

    let pos_ids = build_mrope_position_ids(&segs, SPATIAL_MERGE_SIZE)
        .map_err(|e| EngineError::Runtime(format!("M-RoPE position ID build failed: {e}")))?;
    if pos_ids.len() != prompt_len {
        return err(format!(
            "M-RoPE position IDs len {} != prompt_len {prompt_len}",
            pos_ids.len()
        ));
    }

    let (freqs, cap) = (
        rope_inv_freqs(half_rot, rope_theta),
        cap_tokens * half_rot * 4,
    );
    let (mut cos, mut sin) = (Vec::with_capacity(cap), Vec::with_capacity(cap));
    for pos in 0..prompt_len {
        let (pt, ph, pw) = (pos_ids.t[pos], pos_ids.h[pos], pos_ids.w[pos]);
        for (&axis, &f) in axis_map.iter().zip(&freqs) {
            let p = match axis {
                MropeAxis::Temporal => pt,
                MropeAxis::Height => ph,
                MropeAxis::Width => pw,
            };
            push_cos_sin(&mut cos, &mut sin, f64::from(p) * f);
        }
    }
    append_1d_rows(
        &mut cos,
        &mut sin,
        prompt_len..cap_tokens,
        pos_ids.rope_delta,
        &freqs,
    );
    Ok((cos, sin, pos_ids.rope_delta))
}

/// Overwrites the 4 replicated Hyper-Connection streams in `dst_hc_bytes` for any token
/// in `[pos_start .. pos_start + m)` that falls inside a multimodal image span.
pub(crate) fn overlay_multimodal_embeddings(
    inputs: &[MultimodalEmbedding],
    pos_start: usize,
    m: usize,
    hidden: usize,
    dst_hc_bytes: &mut [u8],
) {
    let (emb_b, chunk_end) = (hidden * 2, pos_start.saturating_add(m));
    for mm in inputs {
        let ov_s = pos_start.max(mm.token_offset);
        let ov_e = chunk_end.min(mm.token_offset + mm.embeddings_f16.len() / hidden);
        if ov_s >= ov_e {
            continue;
        }
        let raw: &[u8] = bytemuck::cast_slice(&mm.embeddings_f16);
        for gpos in ov_s..ov_e {
            let (ti, vi) = (gpos - pos_start, gpos - mm.token_offset);
            let src = &raw[vi * emb_b..(vi + 1) * emb_b];
            for s in 0..4 {
                let b = (ti * 4 + s) * emb_b;
                dst_hc_bytes[b..b + emb_b].copy_from_slice(src);
            }
        }
    }
}

impl ActiveMultimodalState {
    #[inline]
    #[must_use]
    pub(crate) fn rope_addrs(&self) -> (u64, u64) {
        (self.d_rope_cos.device_addr(), self.d_rope_sin.device_addr())
    }

    pub(crate) fn build(
        ctx: &L0Context,
        list: &mut ImmediateList,
        prompt_len: usize,
        cap_tokens: usize,
        half_rot: usize,
        rope_theta: f32,
        hidden_size: usize,
        mut inputs: Vec<MultimodalEmbedding>,
    ) -> Result<Self, EngineError> {
        inputs.sort_by_key(|m| m.token_offset);
        let (cos_bytes, sin_bytes, rope_delta) = build_mrope_cos_sin_tables(
            prompt_len,
            cap_tokens,
            half_rot,
            rope_theta,
            hidden_size,
            &inputs,
        )?;
        let (d_rope_cos, d_rope_sin) = (
            upload_buf(ctx, list, &cos_bytes)?,
            upload_buf(ctx, list, &sin_bytes)?,
        );
        Ok(Self {
            inputs,
            d_rope_cos,
            d_rope_sin,
            cos_bytes,
            sin_bytes,
            cap_tokens,
            rope_delta,
            half_rot,
            rope_theta,
        })
    }

    pub(crate) fn ensure_capacity(
        &mut self,
        ctx: &L0Context,
        list: &mut ImmediateList,
        needed: usize,
    ) -> Result<(), EngineError> {
        if needed <= self.cap_tokens {
            return Ok(());
        }
        let new_cap = needed.max(self.cap_tokens + 1024);
        let freqs = rope_inv_freqs(self.half_rot, self.rope_theta);
        append_1d_rows(
            &mut self.cos_bytes,
            &mut self.sin_bytes,
            self.cap_tokens..new_cap,
            self.rope_delta,
            &freqs,
        );
        self.d_rope_cos = upload_buf(ctx, list, &self.cos_bytes)?;
        self.d_rope_sin = upload_buf(ctx, list, &self.sin_bytes)?;
        self.cap_tokens = new_cap;
        Ok(())
    }

    pub(crate) fn overlay_embeddings(
        &self,
        pos_start: usize,
        m: usize,
        hidden: usize,
        dst: &mut [u8],
    ) {
        overlay_multimodal_embeddings(&self.inputs, pos_start, m, hidden, dst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mrope_tables_match_interleaved_axes_and_decode_delta() {
        let mm = MultimodalEmbedding {
            token_offset: 2,
            grid_thw: [1, 4, 6],
            embeddings_f16: vec![0u16; 24],
        };
        let theta = 10_000_000.0_f32;
        let (cos_b, sin_b, delta) =
            build_mrope_cos_sin_tables(10, 13, 32, theta, 4, &[mm]).expect("build");
        assert_eq!(delta, -3);
        let (cos, sin): (&[f32], &[f32]) =
            (bytemuck::cast_slice(&cos_b), bytemuck::cast_slice(&sin_b));
        assert_eq!((cos.len(), sin.len()), (13 * 32, 13 * 32));
        let f1 = 1.0_f64 / f64::from(theta).powf(2.0 / 64.0);
        let f2 = 1.0_f64 / f64::from(theta).powf(4.0 / 64.0);
        assert!((cos[6 * 32] - 2.0_f64.cos() as f32).abs() < 1e-6);
        assert!((cos[6 * 32 + 1] - (3.0 * f1).cos() as f32).abs() < 1e-6);
        assert!((cos[6 * 32 + 2] - (3.0 * f2).cos() as f32).abs() < 1e-6);
        assert!((cos[10 * 32] - 7.0_f64.cos() as f32).abs() < 1e-6);
        assert!((sin[10 * 32 + 1] - (7.0 * f1).sin() as f32).abs() < 1e-6);
    }

    #[test]
    fn overlay_embeddings_overwrites_exact_hc_streams_across_chunk_boundary() {
        let mm = MultimodalEmbedding {
            token_offset: 1,
            grid_thw: [1, 2, 4],
            embeddings_f16: vec![11, 12, 21, 22],
        };
        let mut buf = vec![0u16; 16];
        overlay_multimodal_embeddings(&[mm], 2, 2, 2, bytemuck::cast_slice_mut(&mut buf));
        assert_eq!(&buf[0..8], &[21, 22, 21, 22, 21, 22, 21, 22]);
        assert_eq!(&buf[8..16], &[0; 8]);
    }

    #[test]
    fn overlay_embeddings_handles_usize_max_pos_without_overflow() {
        let mm = MultimodalEmbedding {
            token_offset: 0,
            grid_thw: [1, 2, 2],
            embeddings_f16: vec![7, 8],
        };
        let mut buf = vec![0u16; 16];
        overlay_multimodal_embeddings(&[mm], usize::MAX, 2, 2, bytemuck::cast_slice_mut(&mut buf));
        assert_eq!(buf, vec![0u16; 16]);
    }
}

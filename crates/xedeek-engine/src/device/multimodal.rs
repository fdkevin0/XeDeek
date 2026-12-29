//! Per-slot residual-agnostic multimodal embedding injection and parameterized M-RoPE tables
//! supporting both multi-stream HC models (e.g. Qwen4 `[11, 11, 10]` interleaved, 4 streams)
//! and 1-stream standard models (e.g. Qwen3-VL / Qwen3.5-VL contiguous or interleaved).

use xedeek_core::mrope::{build_mrope_position_ids, mrope_axis_map, MropeAxis, MropeSegment};
use xedeek_core::rope::compute_rope_inv_freq;
use xedeek_core::ModelConfig;
use xedeek_gpu::{DeviceArena, DeviceBuffer, ImmediateList, L0Context, PinnedHostBuffer};
use xedeek_runtime::api::{MultimodalEmbedding, MultimodalPayload};

use crate::causal_target::{upload_buf, DevSlice};
use crate::EngineError;

const SPATIAL_MERGE_SIZE: u32 = 2;

/// Residual-stream and M-RoPE axis layout geometry for a multimodal model family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MultimodalGeometry {
    /// 3-axis `[T, H, W]` rotary pair counts whose sum must equal `half_rot`.
    pub(crate) mrope_section: [usize; 3],
    /// `true` for interleaved `(T, H, W, ...)` pairs (Qwen4 / Qwen3.5-VL); `false` for contiguous blocks.
    pub(crate) mrope_interleaved: bool,
    /// Parallel residual streams per token (`4` for HC-4, `1` for standard single-stream residual).
    pub(crate) residual_streams: usize,
}

impl MultimodalGeometry {
    /// Builds [`MultimodalGeometry`] from `cfg.mixer` M-RoPE settings and `residual_streams`.
    #[must_use]
    pub(crate) const fn from_config(cfg: &ModelConfig, residual_streams: usize) -> Self {
        let [t, h, w] = cfg.mixer.mrope_section;
        Self {
            mrope_section: [t as usize, h as usize, w as usize],
            mrope_interleaved: cfg.mixer.mrope_interleaved,
            residual_streams: if residual_streams == 0 {
                1
            } else {
                residual_streams
            },
        }
    }
}

/// Active per-slot multimodal state for M-RoPE cos/sin tables and visual embedding overlay.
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
    residual_streams: usize,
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

/// Returns the minimum restored prefix length (in tokens) required to cover every
/// [`MultimodalPayload::CachedPrefixSkip`] span in `inputs`.
#[must_use]
pub(crate) fn required_cached_prefix_len(inputs: &[MultimodalEmbedding]) -> usize {
    inputs
        .iter()
        .filter(|mm| matches!(mm.payload, MultimodalPayload::CachedPrefixSkip))
        .map(|mm| mm.token_offset.saturating_add(mm.num_tokens()))
        .max()
        .unwrap_or(0)
}

/// Validates multimodal inputs, builds `(cos_bytes, sin_bytes)` for `0..shape.cap_tokens`,
/// and returns `(cos_bytes, sin_bytes, rope_delta)`.
pub(crate) fn build_mrope_cos_sin_tables(
    shape: MropeShape,
    inputs: &[MultimodalEmbedding],
) -> Result<(Vec<u8>, Vec<u8>, i32), EngineError> {
    let MropeShape {
        prompt_len,
        cap_tokens,
        half_rot,
        rope_theta,
        hidden_size,
        geom,
    } = shape;
    let err = |m: String| Err(EngineError::Runtime(m));
    if geom.residual_streams == 0 {
        return err("M-RoPE residual_streams must be >= 1".into());
    }
    let axis_map = mrope_axis_map(geom.mrope_section, geom.mrope_interleaved);
    if half_rot != axis_map.len() {
        return err(format!(
            "M-RoPE section {:?} (interleaved={}) requires half_rot={} (got {half_rot})",
            geom.mrope_section,
            geom.mrope_interleaved,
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
        let n_tok = mm.num_tokens();
        if let MultimodalPayload::Encoded(ref embs) = mm.payload {
            let exp = n_tok * hidden_size;
            if embs.len() != exp {
                return err(format!(
                    "multimodal embeddings_f16 len {} != expected {exp}",
                    embs.len()
                ));
            }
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

    let ((freqs, _), cap) = (
        compute_rope_inv_freq(half_rot * 2, rope_theta, None),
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

/// Overwrites `residual_streams` replicated streams in `dst_bytes` (`[m, residual_streams, hidden]`
/// FP16) for any token in `[pos_start .. pos_start + m)` that falls inside a multimodal image span.
///
/// Rejects any chunk that overlaps a [`MultimodalPayload::CachedPrefixSkip`] span as
/// defense-in-depth against unprefilled skipped images.
pub(crate) fn overlay_multimodal_embeddings(
    inputs: &[MultimodalEmbedding],
    pos_start: usize,
    m: usize,
    hidden: usize,
    residual_streams: usize,
    dst_bytes: &mut [u8],
) -> Result<(), EngineError> {
    if residual_streams == 0 {
        return Err(EngineError::Runtime(
            "overlay_multimodal_embeddings requires residual_streams >= 1".into(),
        ));
    }
    let (emb_b, chunk_end) = (hidden * 2, pos_start.saturating_add(m));
    for mm in inputs {
        let span_end = mm.token_offset.saturating_add(mm.num_tokens());
        let ov_s = pos_start.max(mm.token_offset);
        let ov_e = chunk_end.min(span_end);
        if ov_s >= ov_e {
            continue;
        }
        let MultimodalPayload::Encoded(ref embs) = mm.payload else {
            return Err(EngineError::Runtime(format!(
                "prefill chunk [{pos_start}..{chunk_end}) overlaps CachedPrefixSkip span [{}..{span_end})",
                mm.token_offset
            )));
        };
        let raw: &[u8] = bytemuck::cast_slice(embs);
        for gpos in ov_s..ov_e {
            let (ti, vi) = (gpos - pos_start, gpos - mm.token_offset);
            let src = &raw[vi * emb_b..(vi + 1) * emb_b];
            for s in 0..residual_streams {
                let b = (ti * residual_streams + s) * emb_b;
                dst_bytes[b..b + emb_b].copy_from_slice(src);
            }
        }
    }
    Ok(())
}

/// Geometry required to build M-RoPE cos/sin tables for a multimodal request.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MropeShape {
    pub(crate) prompt_len: usize,
    pub(crate) cap_tokens: usize,
    pub(crate) half_rot: usize,
    pub(crate) rope_theta: f32,
    pub(crate) hidden_size: usize,
    pub(crate) geom: MultimodalGeometry,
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
        shape: MropeShape,
        mut inputs: Vec<MultimodalEmbedding>,
    ) -> Result<Self, EngineError> {
        inputs.sort_by_key(|m| m.token_offset);
        let (cos_bytes, sin_bytes, rope_delta) = build_mrope_cos_sin_tables(shape, &inputs)?;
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
            cap_tokens: shape.cap_tokens,
            rope_delta,
            half_rot: shape.half_rot,
            rope_theta: shape.rope_theta,
            residual_streams: shape.geom.residual_streams,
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
        let (freqs, _) = compute_rope_inv_freq(self.half_rot * 2, self.rope_theta, None);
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
    ) -> Result<(), EngineError> {
        overlay_multimodal_embeddings(
            &self.inputs,
            pos_start,
            m,
            hidden,
            self.residual_streams,
            dst,
        )
    }

    /// Stages 1-stream FP16 token embeddings, overlays active visual embeddings at `pos_start`,
    /// and uploads `[toks.len(), hidden]` FP16 directly to `d_residual`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors stage_embed_to_dev arguments for 1-stream multimodal upload"
    )]
    pub(crate) fn stage_1stream_to_dev(
        &self,
        embed_mmap: &[u8],
        vocab_size: u32,
        hidden: usize,
        toks: &[i32],
        pos_start: usize,
        stage: &mut PinnedHostBuffer,
        ws_arena: &mut DeviceArena,
        list: &mut ImmediateList,
        d_residual: DevSlice,
    ) -> Result<(), EngineError> {
        let (row_b, vmax) = (hidden * 2, vocab_size.saturating_sub(1) as i32);
        let bytes = toks.len() * row_b;
        let dst = &mut stage.as_bytes_mut()[..bytes];
        for (ti, &tok) in toks.iter().enumerate() {
            let off = (tok.clamp(0, vmax) as usize) * row_b;
            let src = embed_mmap
                .get(off..off + row_b)
                .ok_or_else(|| EngineError::Runtime("embed_tokens slice out of bounds".into()))?;
            dst[ti * row_b..(ti + 1) * row_b].copy_from_slice(src);
        }
        self.overlay_embeddings(pos_start, toks.len(), hidden, dst)?;
        d_residual.copy_h2d(ws_arena, list, stage, 0, bytes, None, &[])?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use xedeek_core::mrope::QWEN4_MROPE_SECTION;

    use super::*;

    const QWEN4_GEOM: MultimodalGeometry = MultimodalGeometry {
        mrope_section: QWEN4_MROPE_SECTION,
        mrope_interleaved: true,
        residual_streams: 4,
    };

    const QWEN3_VL_GEOM: MultimodalGeometry = MultimodalGeometry {
        mrope_section: [16, 24, 24],
        mrope_interleaved: false,
        residual_streams: 1,
    };

    fn shape(
        prompt_len: usize,
        cap_tokens: usize,
        half_rot: usize,
        rope_theta: f32,
        hidden_size: usize,
        geom: MultimodalGeometry,
    ) -> MropeShape {
        MropeShape {
            prompt_len,
            cap_tokens,
            half_rot,
            rope_theta,
            hidden_size,
            geom,
        }
    }

    fn encoded_mm(offset: usize, grid_thw: [u32; 3], data: Vec<u16>) -> MultimodalEmbedding {
        MultimodalEmbedding {
            token_offset: offset,
            grid_thw,
            content_hash: [0xAB; 16],
            payload: MultimodalPayload::Encoded(Arc::from(data)),
        }
    }

    fn skipped_mm(offset: usize, grid_thw: [u32; 3]) -> MultimodalEmbedding {
        MultimodalEmbedding {
            token_offset: offset,
            grid_thw,
            content_hash: [0xAB; 16],
            payload: MultimodalPayload::CachedPrefixSkip,
        }
    }

    #[test]
    fn mrope_tables_match_interleaved_axes_and_decode_delta() {
        let mm = encoded_mm(2, [1, 4, 6], vec![0u16; 24]);
        let theta = 10_000_000.0_f32;
        let (cos_b, sin_b, delta) =
            build_mrope_cos_sin_tables(shape(10, 13, 32, theta, 4, QWEN4_GEOM), &[mm])
                .expect("build");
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
    fn mrope_tables_support_contiguous_qwen3_vl_and_1_stream_overlay() {
        let mm = encoded_mm(
            2,
            [1, 4, 6],
            vec![101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112],
        );
        let theta = 1_000_000.0_f32;
        let (cos_b, sin_b, delta) = build_mrope_cos_sin_tables(
            shape(10, 12, 64, theta, 2, QWEN3_VL_GEOM),
            std::slice::from_ref(&mm),
        )
        .expect("build contiguous 1-stream");
        assert_eq!(delta, -3);
        let (cos, sin): (&[f32], &[f32]) =
            (bytemuck::cast_slice(&cos_b), bytemuck::cast_slice(&sin_b));
        assert_eq!((cos.len(), sin.len()), (12 * 64, 12 * 64));
        // Token 6 is vision (t=0, h=1, w=1) -> pos=(2, 3, 3): pair 0 is T, pair 16 is H, pair 40 is W.
        let f16 = 1.0_f64 / f64::from(theta).powf(32.0 / 128.0);
        let f40 = 1.0_f64 / f64::from(theta).powf(80.0 / 128.0);
        assert!((cos[6 * 64] - 2.0_f64.cos() as f32).abs() < 1e-6);
        assert!((cos[6 * 64 + 16] - (3.0 * f16).cos() as f32).abs() < 1e-6);
        assert!((cos[6 * 64 + 40] - (3.0 * f40).cos() as f32).abs() < 1e-6);
        assert!((sin[10 * 64 + 16] - (7.0 * f16).sin() as f32).abs() < 1e-6);

        // 1-stream overlay writes only the exact overlapping rows [pos 2..4) inside chunk [1..5).
        let mut buf = vec![9u16; 8];
        overlay_multimodal_embeddings(&[mm], 1, 4, 2, 1, bytemuck::cast_slice_mut(&mut buf))
            .expect("1-stream overlay");
        assert_eq!(&buf[0..2], &[9, 9]);
        assert_eq!(&buf[2..8], &[101, 102, 103, 104, 105, 106]);
    }

    #[test]
    fn cached_prefix_skip_produces_bitwise_identical_mrope_tables_and_delta() {
        let theta = 10_000_000.0_f32;
        let sh = shape(18, 24, 32, theta, 4, QWEN4_GEOM);
        let full_encoded = [
            encoded_mm(2, [1, 4, 6], vec![1u16; 24]),
            encoded_mm(12, [1, 2, 4], vec![2u16; 8]),
        ];
        let mixed_skip = [
            skipped_mm(2, [1, 4, 6]),
            encoded_mm(12, [1, 2, 4], vec![2u16; 8]),
        ];
        let all_skip = [skipped_mm(2, [1, 4, 6]), skipped_mm(12, [1, 2, 4])];

        let ref_out = build_mrope_cos_sin_tables(sh, &full_encoded).unwrap();
        let mixed_out = build_mrope_cos_sin_tables(sh, &mixed_skip).unwrap();
        let skip_out = build_mrope_cos_sin_tables(sh, &all_skip).unwrap();

        assert_eq!(mixed_out, ref_out);
        assert_eq!(skip_out, ref_out);
        assert_eq!(required_cached_prefix_len(&full_encoded), 0);
        assert_eq!(required_cached_prefix_len(&mixed_skip), 8);
        assert_eq!(required_cached_prefix_len(&all_skip), 14);
    }

    #[test]
    fn overlay_embeddings_overwrites_exact_hc_streams_across_chunk_boundary() {
        let mm = encoded_mm(1, [1, 2, 4], vec![11, 12, 21, 22]);
        let mut buf = vec![0u16; 16];
        overlay_multimodal_embeddings(&[mm], 2, 2, 2, 4, bytemuck::cast_slice_mut(&mut buf))
            .expect("encoded overlay succeeds");
        assert_eq!(&buf[0..8], &[21, 22, 21, 22, 21, 22, 21, 22]);
        assert_eq!(&buf[8..16], &[0; 8]);
    }

    #[test]
    fn overlay_embeddings_rejects_overlapping_cached_prefix_skip_and_allows_disjoint() {
        let skip = skipped_mm(2, [1, 2, 4]);
        let enc = encoded_mm(6, [1, 2, 2], vec![55, 66]);
        let mut buf = vec![0u16; 16];

        // Prefill starting after the skipped span [2..4) succeeds and overlays the encoded span [6..7).
        overlay_multimodal_embeddings(
            &[skip.clone(), enc.clone()],
            5,
            2,
            2,
            4,
            bytemuck::cast_slice_mut(&mut buf),
        )
        .expect("disjoint chunk succeeds");
        assert_eq!(&buf[0..8], &[0; 8]);
        assert_eq!(&buf[8..16], &[55, 66, 55, 66, 55, 66, 55, 66]);

        // Prefill overlapping the skipped span [2..4) MUST fail instead of writing garbage.
        let err = overlay_multimodal_embeddings(
            &[skip, enc],
            3,
            2,
            2,
            4,
            bytemuck::cast_slice_mut(&mut buf),
        )
        .unwrap_err();
        assert!(matches!(err, EngineError::Runtime(_)));
    }

    #[test]
    fn overlay_embeddings_handles_usize_max_pos_without_overflow() {
        let mm = encoded_mm(0, [1, 2, 2], vec![7, 8]);
        let mut buf = vec![0u16; 16];
        overlay_multimodal_embeddings(
            &[mm],
            usize::MAX,
            2,
            2,
            4,
            bytemuck::cast_slice_mut(&mut buf),
        )
        .expect("non-overlapping max pos");
        assert_eq!(buf, vec![0u16; 16]);
    }
}

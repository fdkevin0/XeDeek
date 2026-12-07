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

/// Spatial merge factor for Qwen4-VL (`2x2` patches merged per LLM visual token).
const SPATIAL_MERGE_SIZE: u32 = 2;

/// Active per-request multimodal state attached to [`LoadedModel`](super::model_types::LoadedModel).
///
/// Allocated only while a multimodal request is executing and dropped immediately on completion,
/// keeping steady-state and text-only VRAM overhead at `0 B`.
pub(crate) struct ActiveMultimodalState {
    /// Visual embeddings sorted by `token_offset`.
    pub(crate) inputs: Vec<MultimodalEmbedding>,
    /// Precomputed interleaved M-RoPE `cos` table on device (`[cap_tokens, half_rot]` f32).
    d_rope_cos: DeviceBuffer,
    /// Precomputed interleaved M-RoPE `sin` table on device (`[cap_tokens, half_rot]` f32).
    d_rope_sin: DeviceBuffer,
    /// Host mirror of `cos` bytes (`[cap_tokens, half_rot]` f32) for seamless growth on long decodes.
    cos_bytes: Vec<u8>,
    /// Host mirror of `sin` bytes (`[cap_tokens, half_rot]` f32) for seamless growth on long decodes.
    sin_bytes: Vec<u8>,
    /// Number of positions currently populated in `d_rope_cos` / `d_rope_sin`.
    pub(crate) cap_tokens: usize,
    /// Post-prefill M-RoPE offset (`cur_pos - prompt_len`) for decode positions `>= prompt_len`.
    pub(crate) rope_delta: i32,
    /// Rotary half-dimension (`32` for Qwen4-35B-A3B 25% partial RoPE).
    half_rot: usize,
    /// Base RoPE frequency (`rope_theta`).
    rope_theta: f32,
}

impl ActiveMultimodalState {
    /// Returns device virtual addresses `(cos_addr, sin_addr)` for interleaved M-RoPE tables.
    #[inline]
    #[must_use]
    pub(crate) fn rope_addrs(&self) -> (u64, u64) {
        (self.d_rope_cos.device_addr(), self.d_rope_sin.device_addr())
    }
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
    if half_rot != axis_map.len() {
        return Err(EngineError::Runtime(format!(
            "interleaved M-RoPE requires half_rot={} (got {half_rot})",
            axis_map.len()
        )));
    }
    if cap_tokens < prompt_len {
        return Err(EngineError::Runtime(format!(
            "M-RoPE cap_tokens ({cap_tokens}) < prompt_len ({prompt_len})"
        )));
    }

    let mut segments = Vec::with_capacity(inputs.len() * 2 + 1);
    let mut cursor = 0usize;
    for mm in inputs {
        let [gt, gh, gw] = mm.grid_thw;
        if gt == 0
            || gh == 0
            || gw == 0
            || !gh.is_multiple_of(SPATIAL_MERGE_SIZE)
            || !gw.is_multiple_of(SPATIAL_MERGE_SIZE)
        {
            return Err(EngineError::Runtime(format!(
                "invalid multimodal grid_thw {:?}",
                mm.grid_thw
            )));
        }
        let num_tokens = (gt as usize)
            * ((gh / SPATIAL_MERGE_SIZE) as usize)
            * ((gw / SPATIAL_MERGE_SIZE) as usize);
        let expected_f16 = num_tokens * hidden_size;
        if mm.embeddings_f16.len() != expected_f16 {
            return Err(EngineError::Runtime(format!(
                "multimodal embeddings_f16 len {} != expected {} ({num_tokens} tokens * hidden {hidden_size})",
                mm.embeddings_f16.len(),
                expected_f16
            )));
        }
        if mm.token_offset < cursor {
            return Err(EngineError::Runtime(format!(
                "multimodal token_offset {} overlaps or is unsorted (cursor={cursor})",
                mm.token_offset
            )));
        }
        if mm.token_offset + num_tokens > prompt_len {
            return Err(EngineError::Runtime(format!(
                "multimodal span [{}..{}] exceeds prompt_len {prompt_len}",
                mm.token_offset,
                mm.token_offset + num_tokens
            )));
        }
        if mm.token_offset > cursor {
            segments.push(MropeSegment::Text {
                count: mm.token_offset - cursor,
            });
        }
        segments.push(MropeSegment::Vision {
            grid_thw: mm.grid_thw,
        });
        cursor = mm.token_offset + num_tokens;
    }
    if cursor < prompt_len {
        segments.push(MropeSegment::Text {
            count: prompt_len - cursor,
        });
    }

    let pos_ids = build_mrope_position_ids(&segments, SPATIAL_MERGE_SIZE)
        .map_err(|e| EngineError::Runtime(format!("M-RoPE position ID build failed: {e}")))?;
    if pos_ids.len() != prompt_len {
        return Err(EngineError::Runtime(format!(
            "M-RoPE position IDs len {} != prompt_len {prompt_len}",
            pos_ids.len()
        )));
    }

    let rot_dim = (2 * half_rot) as f64;
    let freqs: Vec<f64> = (0..half_rot)
        .map(|i| 1.0_f64 / f64::from(rope_theta).powf(((2 * i) as f64) / rot_dim))
        .collect();

    let mut cos_bytes = Vec::with_capacity(cap_tokens * half_rot * 4);
    let mut sin_bytes = Vec::with_capacity(cap_tokens * half_rot * 4);

    // Prefill rows: exact interleaved [T, H, W] M-RoPE per rotary frequency pair.
    for pos in 0..prompt_len {
        let pt = pos_ids.t[pos];
        let ph = pos_ids.h[pos];
        let pw = pos_ids.w[pos];
        for (i, (&axis, &freq)) in axis_map.iter().zip(freqs.iter()).enumerate() {
            let _ = i;
            let p = match axis {
                MropeAxis::Temporal => pt,
                MropeAxis::Height => ph,
                MropeAxis::Width => pw,
            };
            let angle = f64::from(p) * freq;
            cos_bytes.extend_from_slice(&(angle.cos() as f32).to_le_bytes());
            sin_bytes.extend_from_slice(&(angle.sin() as f32).to_le_bytes());
        }
    }

    // Decode rows: 1D text positions shifted by `rope_delta` (`pos + rope_delta`).
    append_decode_mrope_rows(
        &mut cos_bytes,
        &mut sin_bytes,
        prompt_len,
        cap_tokens,
        pos_ids.rope_delta,
        half_rot,
        rope_theta,
    );

    Ok((cos_bytes, sin_bytes, pos_ids.rope_delta))
}

fn append_decode_mrope_rows(
    cos_bytes: &mut Vec<u8>,
    sin_bytes: &mut Vec<u8>,
    start_pos: usize,
    end_pos: usize,
    rope_delta: i32,
    half_rot: usize,
    rope_theta: f32,
) {
    if end_pos <= start_pos {
        return;
    }
    let rot_dim = (2 * half_rot) as f64;
    let freqs: Vec<f64> = (0..half_rot)
        .map(|i| 1.0_f64 / f64::from(rope_theta).powf(((2 * i) as f64) / rot_dim))
        .collect();
    for pos in start_pos..end_pos {
        let p = (pos as i32) + rope_delta;
        for &freq in &freqs {
            let angle = f64::from(p) * freq;
            cos_bytes.extend_from_slice(&(angle.cos() as f32).to_le_bytes());
            sin_bytes.extend_from_slice(&(angle.sin() as f32).to_le_bytes());
        }
    }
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
    let emb_bytes = hidden * 2;
    let chunk_end = pos_start.saturating_add(m);
    for mm in inputs {
        let num_tokens = mm.embeddings_f16.len() / hidden;
        let mm_start = mm.token_offset;
        let mm_end = mm_start + num_tokens;
        let ov_start = pos_start.max(mm_start);
        let ov_end = chunk_end.min(mm_end);
        if ov_start >= ov_end {
            continue;
        }
        let raw_vis: &[u8] = bytemuck::cast_slice(&mm.embeddings_f16);
        for global_pos in ov_start..ov_end {
            let ti = global_pos - pos_start;
            let vis_idx = global_pos - mm_start;
            let src = &raw_vis[vis_idx * emb_bytes..(vis_idx + 1) * emb_bytes];
            let base = ti * 4 * emb_bytes;
            for s in 0..4 {
                dst_hc_bytes[base + s * emb_bytes..base + (s + 1) * emb_bytes].copy_from_slice(src);
            }
        }
    }
}

impl ActiveMultimodalState {
    /// Builds and uploads the per-request interleaved M-RoPE tables for `inputs`.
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
        let d_rope_cos = upload_buf(ctx, list, &cos_bytes)?;
        let d_rope_sin = upload_buf(ctx, list, &sin_bytes)?;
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

    /// Ensures the device M-RoPE tables cover at least `needed_tokens` positions.
    pub(crate) fn ensure_capacity(
        &mut self,
        ctx: &L0Context,
        list: &mut ImmediateList,
        needed_tokens: usize,
    ) -> Result<(), EngineError> {
        if needed_tokens <= self.cap_tokens {
            return Ok(());
        }
        let new_cap = needed_tokens.max(self.cap_tokens + 1024);
        append_decode_mrope_rows(
            &mut self.cos_bytes,
            &mut self.sin_bytes,
            self.cap_tokens,
            new_cap,
            self.rope_delta,
            self.half_rot,
            self.rope_theta,
        );
        self.d_rope_cos = upload_buf(ctx, list, &self.cos_bytes)?;
        self.d_rope_sin = upload_buf(ctx, list, &self.sin_bytes)?;
        self.cap_tokens = new_cap;
        Ok(())
    }

    /// Overwrites visual token rows in a staged `[m, 4, hidden]` FP16 host buffer.
    pub(crate) fn overlay_embeddings(
        &self,
        pos_start: usize,
        m: usize,
        hidden: usize,
        dst_hc_bytes: &mut [u8],
    ) {
        overlay_multimodal_embeddings(&self.inputs, pos_start, m, hidden, dst_hc_bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mrope_tables_match_interleaved_axes_and_decode_delta() {
        // 2 prefix text tokens, 1 image (grid_thw=[1, 4, 6] -> 2x3 = 6 tokens), 2 suffix tokens.
        let hidden = 4;
        let mm = MultimodalEmbedding {
            token_offset: 2,
            grid_thw: [1, 4, 6],
            embeddings_f16: vec![0u16; 6 * hidden],
        };
        let prompt_len = 2 + 6 + 2;
        let cap_tokens = prompt_len + 3;
        let theta = 10_000_000.0_f32;
        let (cos_b, sin_b, delta) =
            build_mrope_cos_sin_tables(prompt_len, cap_tokens, 32, theta, hidden, &[mm])
                .expect("build tables");

        // cur_pos after image = 2 + max(1, 2, 3) = 5; suffix = 5, 6; next = 7 -> delta = 7 - 10 = -3.
        assert_eq!(delta, -3);
        let cos: &[f32] = bytemuck::cast_slice(&cos_b);
        let sin: &[f32] = bytemuck::cast_slice(&sin_b);
        assert_eq!(cos.len(), cap_tokens * 32);
        assert_eq!(sin.len(), cap_tokens * 32);

        // Image token at index 2 + 4 = 6 corresponds to (t=0, h=1, w=1) -> (t=2, h=3, w=3).
        // Pair 0 is T (pos=2), pair 1 is H (pos=3), pair 2 is W (pos=3).
        let freq0 = 1.0_f64;
        let freq1 = 1.0_f64 / f64::from(theta).powf(2.0 / 64.0);
        let freq2 = 1.0_f64 / f64::from(theta).powf(4.0 / 64.0);
        assert!((cos[6 * 32] - (2.0 * freq0).cos() as f32).abs() < 1e-6);
        assert!((cos[6 * 32 + 1] - (3.0 * freq1).cos() as f32).abs() < 1e-6);
        assert!((cos[6 * 32 + 2] - (3.0 * freq2).cos() as f32).abs() < 1e-6);

        // First decode token at seq_pos=10 uses pos = 10 + (-3) = 7 across all 32 pairs.
        assert!((cos[10 * 32] - (7.0 * freq0).cos() as f32).abs() < 1e-6);
        assert!((sin[10 * 32 + 1] - (7.0 * freq1).sin() as f32).abs() < 1e-6);
    }

    #[test]
    fn overlay_embeddings_overwrites_exact_hc_streams_across_chunk_boundary() {
        let hidden = 2;
        let mm = MultimodalEmbedding {
            token_offset: 1,
            grid_thw: [1, 2, 4], // 1x2 = 2 visual tokens
            embeddings_f16: vec![11, 12, 21, 22],
        };
        // Chunk covers global positions [2..4), overlapping only the 2nd visual token (global pos 2).
        let mut buf = vec![0u16; 2 * 4 * hidden];
        overlay_multimodal_embeddings(&[mm], 2, 2, hidden, bytemuck::cast_slice_mut(&mut buf));
        // ti=0 (global pos 2 -> vis_idx=1 -> [21, 22]) replicated across 4 HC streams.
        assert_eq!(&buf[0..8], &[21, 22, 21, 22, 21, 22, 21, 22]);
        // ti=1 (global pos 3 -> text token) untouched.
        assert_eq!(&buf[8..16], &[0; 8]);
    }

    #[test]
    fn overlay_embeddings_handles_usize_max_pos_without_overflow() {
        let hidden = 2;
        let mm = MultimodalEmbedding {
            token_offset: 0,
            grid_thw: [1, 2, 2],
            embeddings_f16: vec![7, 8],
        };
        let mut buf = vec![0u16; 2 * 4 * hidden];
        overlay_multimodal_embeddings(
            &[mm],
            usize::MAX,
            2,
            hidden,
            bytemuck::cast_slice_mut(&mut buf),
        );
        assert_eq!(buf, vec![0u16; 2 * 4 * hidden]);
    }
}

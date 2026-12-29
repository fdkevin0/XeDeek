//! Interleaved and contiguous 3-axis M-RoPE position ID and axis map builders, plus shared
//! multimodal [`VisionEmbedding`] POD payload.

use std::sync::Arc;

use crate::CoreError;

/// Merged visual token embeddings emitted by a vision encoder for multimodal prefill.
#[derive(Debug, Clone, PartialEq)]
pub struct VisionEmbedding {
    /// Merged visual token embeddings in IEEE-754 FP16 (`[num_tokens, out_hidden_size]`).
    pub embeddings_f16: Arc<[u16]>,
    /// Number of visual tokens emitted to the LLM (`grid_t * (grid_h / 2) * (grid_w / 2)`).
    pub num_tokens: usize,
    /// Raw pre-merge ViT patch grid `[grid_t, grid_h, grid_w]`.
    pub grid_thw: [u32; 3],
    /// End-to-end CPU encode latency in milliseconds.
    pub encode_ms: f64,
}

impl VisionEmbedding {
    /// Approximate heap byte size of the FP16 embedding payload (`embeddings_f16.len() * 2`).
    #[must_use]
    pub fn approx_bytes(&self) -> usize {
        self.embeddings_f16
            .len()
            .saturating_mul(std::mem::size_of::<u16>())
    }
}

/// Qwen4-35B-A3B text `mrope_section` (`[T=11, H=11, W=10]`, total = 32 rotary pairs = 64 dims).
pub const QWEN4_MROPE_SECTION: [usize; 3] = [11, 11, 10];

/// Axis selector for interleaved M-RoPE rotary frequency pairs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MropeAxis {
    /// Temporal / text sequence axis (`t`).
    Temporal = 0,
    /// Spatial height axis (`h`).
    Height = 1,
    /// Spatial width axis (`w`).
    Width = 2,
}

/// A contiguous segment in a multimodal prompt sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MropeSegment {
    /// `count` plain text tokens (including `<|vision_start|>` and `<|vision_end|>` delimiters).
    Text {
        /// Number of text tokens in this segment.
        count: usize,
    },
    /// Visual tokens produced by an image or video with raw ViT patch grid `[T, H, W]`.
    Vision {
        /// ViT patch grid `[grid_t, grid_h, grid_w]` before spatial merge.
        grid_thw: [u32; 3],
    },
}

/// 3-axis `(T, H, W)` M-RoPE position IDs and post-prefill `rope_delta`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MropePositionIds {
    /// Temporal position IDs, length `seq_len`.
    pub t: Vec<i32>,
    /// Spatial height position IDs, length `seq_len`.
    pub h: Vec<i32>,
    /// Spatial width position IDs, length `seq_len`.
    pub w: Vec<i32>,
    /// Offset to add to decode step indices (`max_pos + 1 - seq_len`).
    /// For text-only sequences `rope_delta == 0`; after an image it is typically negative.
    pub rope_delta: i32,
}

impl MropePositionIds {
    /// Total sequence length (`t.len()`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.t.len()
    }

    /// Returns `true` when the sequence is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.t.is_empty()
    }

    /// Returns the decode position ID for a generated text token at `seq_pos` (`seq_pos >= len()`).
    #[must_use]
    pub fn decode_position_for(&self, seq_pos: usize) -> i32 {
        seq_pos as i32 + self.rope_delta
    }
}

/// Builds 3-axis `(T, H, W)` M-RoPE position IDs for a sequence of text and vision segments.
///
/// Matches Qwen3-VL / Qwen4-VL `get_rope_index`:
/// - Text tokens advance all three axes identically: `t == h == w == cur_pos`.
/// - A vision segment with `grid_thw = [T, H, W]` emits `(T) * (H / merge) * (W / merge)` tokens
///   in row-major `(t, h, w)` order starting at `cur_pos`, then advances `cur_pos` by
///   `max(T, H / merge, W / merge)`.
/// - `rope_delta = cur_pos - seq_len`, so decode tokens at index `seq_pos` use
///   `pos = seq_pos + rope_delta`.
pub fn build_mrope_position_ids(
    segments: &[MropeSegment],
    spatial_merge_size: u32,
) -> Result<MropePositionIds, CoreError> {
    if spatial_merge_size == 0 {
        return Err(CoreError::InvalidConfig(
            "spatial_merge_size must be non-zero",
        ));
    }

    let mut total_tokens = 0usize;
    for seg in segments {
        match *seg {
            MropeSegment::Text { count } => total_tokens += count,
            MropeSegment::Vision {
                grid_thw: [t, h, w],
            } => {
                if t == 0
                    || h == 0
                    || w == 0
                    || !h.is_multiple_of(spatial_merge_size)
                    || !w.is_multiple_of(spatial_merge_size)
                {
                    return Err(CoreError::InvalidConfig(
                        "invalid vision grid_thw for spatial_merge_size",
                    ));
                }
                let llm_h = (h / spatial_merge_size) as usize;
                let llm_w = (w / spatial_merge_size) as usize;
                total_tokens += (t as usize) * llm_h * llm_w;
            }
        }
    }

    let mut t_ids = Vec::with_capacity(total_tokens);
    let mut h_ids = Vec::with_capacity(total_tokens);
    let mut w_ids = Vec::with_capacity(total_tokens);
    let mut cur_pos: i32 = 0;

    for seg in segments {
        match *seg {
            MropeSegment::Text { count } => {
                for offset in 0..count {
                    let p = cur_pos + offset as i32;
                    t_ids.push(p);
                    h_ids.push(p);
                    w_ids.push(p);
                }
                cur_pos += count as i32;
            }
            MropeSegment::Vision {
                grid_thw: [gt, gh, gw],
            } => {
                let llm_t = gt as i32;
                let llm_h = (gh / spatial_merge_size) as i32;
                let llm_w = (gw / spatial_merge_size) as i32;
                for ti in 0..llm_t {
                    for hi in 0..llm_h {
                        for wi in 0..llm_w {
                            t_ids.push(cur_pos + ti);
                            h_ids.push(cur_pos + hi);
                            w_ids.push(cur_pos + wi);
                        }
                    }
                }
                cur_pos += llm_t.max(llm_h).max(llm_w);
            }
        }
    }

    let rope_delta = cur_pos - total_tokens as i32;
    Ok(MropePositionIds {
        t: t_ids,
        h: h_ids,
        w: w_ids,
        rope_delta,
    })
}

/// Computes the interleaved M-RoPE axis assignment for each rotary frequency pair.
///
/// Matches Qwen3-VL / Qwen4-VL `apply_interleaved_mrope`: starting from `T` across all
/// `sum(mrope_section)` pairs, height (`H`) takes slots `1, 4, 7, ..., 3 * section[1] - 2`,
/// and width (`W`) takes slots `2, 5, 8, ..., 3 * section[2] - 1`. For `[11, 11, 10]` this
/// yields 32 pairs (`11 T, 11 H, 10 W`).
#[must_use]
pub fn interleaved_mrope_axis_map(mrope_section: [usize; 3]) -> Vec<MropeAxis> {
    let total = mrope_section[0] + mrope_section[1] + mrope_section[2];
    let mut axes = vec![MropeAxis::Temporal; total];
    for i in 0..mrope_section[1] {
        let idx = 1 + i * 3;
        if idx < total {
            axes[idx] = MropeAxis::Height;
        }
    }
    for i in 0..mrope_section[2] {
        let idx = 2 + i * 3;
        if idx < total {
            axes[idx] = MropeAxis::Width;
        }
    }
    axes
}

/// Computes the contiguous M-RoPE axis assignment (`[T; s0] ++ [H; s1] ++ [W; s2]`)
/// used by Qwen2.5-VL / Qwen3-VL models with `mrope_interleaved = false`.
#[must_use]
pub fn contiguous_mrope_axis_map(mrope_section: [usize; 3]) -> Vec<MropeAxis> {
    let total = mrope_section[0] + mrope_section[1] + mrope_section[2];
    let mut axes = Vec::with_capacity(total);
    axes.resize(mrope_section[0], MropeAxis::Temporal);
    axes.resize(mrope_section[0] + mrope_section[1], MropeAxis::Height);
    axes.resize(total, MropeAxis::Width);
    axes
}

/// Computes the M-RoPE axis assignment for `mrope_section` in either interleaved or contiguous layout.
#[must_use]
pub fn mrope_axis_map(mrope_section: [usize; 3], interleaved: bool) -> Vec<MropeAxis> {
    if interleaved {
        interleaved_mrope_axis_map(mrope_section)
    } else {
        contiguous_mrope_axis_map(mrope_section)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_only_degenerates_to_standard_1d_positions() {
        let pos = build_mrope_position_ids(&[MropeSegment::Text { count: 8 }], 2).expect("valid");
        assert_eq!(pos.len(), 8);
        assert_eq!(pos.t, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(pos.h, pos.t);
        assert_eq!(pos.w, pos.t);
        assert_eq!(pos.rope_delta, 0);
        assert_eq!(pos.decode_position_for(8), 8);
    }

    #[test]
    fn single_image_2d_layout_and_post_image_rope_delta() {
        // 3 prefix tokens (incl. <|vision_start|>), 224x224 image (grid_thw=[1, 14, 14] -> 7x7 = 49 tokens),
        // 4 suffix tokens (incl. <|vision_end|> + prompt).
        let pos = build_mrope_position_ids(
            &[
                MropeSegment::Text { count: 3 },
                MropeSegment::Vision {
                    grid_thw: [1, 14, 14],
                },
                MropeSegment::Text { count: 4 },
            ],
            2,
        )
        .expect("valid");

        assert_eq!(pos.len(), 3 + 49 + 4);
        // Prefix text: 0, 1, 2
        assert_eq!(&pos.t[..3], &[0, 1, 2]);
        assert_eq!(&pos.h[..3], &[0, 1, 2]);
        assert_eq!(&pos.w[..3], &[0, 1, 2]);

        // First image token (t=0, h=0, w=0) + offset 3
        assert_eq!((pos.t[3], pos.h[3], pos.w[3]), (3, 3, 3));
        // Row 0, col 6 (index 3 + 6 = 9)
        assert_eq!((pos.t[9], pos.h[9], pos.w[9]), (3, 3, 9));
        // Row 6, col 6 (last image token, index 3 + 48 = 51)
        assert_eq!((pos.t[51], pos.h[51], pos.w[51]), (3, 9, 9));

        // Post-image text starts at 3 + max(1, 7, 7) = 10
        assert_eq!(&pos.t[52..], &[10, 11, 12, 13]);
        assert_eq!(&pos.h[52..], &[10, 11, 12, 13]);
        assert_eq!(&pos.w[52..], &[10, 11, 12, 13]);

        // Next decode position is 14, total seq_len is 56 -> rope_delta = 14 - 56 = -42
        assert_eq!(pos.rope_delta, -42);
        assert_eq!(pos.decode_position_for(56), 14);
    }

    #[test]
    fn interleaved_mrope_axis_map_matches_qwen4_section_11_11_10() {
        let axes = interleaved_mrope_axis_map(QWEN4_MROPE_SECTION);
        assert_eq!(axes.len(), 32);
        assert_eq!(
            axes.iter().filter(|&&a| a == MropeAxis::Temporal).count(),
            11
        );
        assert_eq!(axes.iter().filter(|&&a| a == MropeAxis::Height).count(), 11);
        assert_eq!(axes.iter().filter(|&&a| a == MropeAxis::Width).count(), 10);
        // First 6 pairs: T, H, W, T, H, W
        assert_eq!(
            &axes[..6],
            &[
                MropeAxis::Temporal,
                MropeAxis::Height,
                MropeAxis::Width,
                MropeAxis::Temporal,
                MropeAxis::Height,
                MropeAxis::Width,
            ]
        );
        // Last 2 pairs (indices 30, 31): T, H (since W only has 10 entries: 2, 5, ..., 29)
        assert_eq!(&axes[30..32], &[MropeAxis::Temporal, MropeAxis::Height]);
    }

    #[test]
    fn contiguous_mrope_axis_map_builds_qwen3_vl_blocks() {
        let axes = mrope_axis_map([16, 24, 24], false);
        assert_eq!(axes.len(), 64);
        assert_eq!(&axes[..16], &[MropeAxis::Temporal; 16]);
        assert_eq!(&axes[16..40], &[MropeAxis::Height; 24]);
        assert_eq!(&axes[40..64], &[MropeAxis::Width; 24]);
        assert_eq!(
            mrope_axis_map(QWEN4_MROPE_SECTION, true),
            interleaved_mrope_axis_map(QWEN4_MROPE_SECTION)
        );
    }
}

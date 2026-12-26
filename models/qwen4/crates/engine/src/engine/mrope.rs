//! Official Qwen4 Interleaved MRoPE 3D position generation (`get_rope_index`),
//! 4-tap bilinear `pos_embed` interpolation, and 2D axial vision coordinates
//! (`clade:DES-508`).
//!
//! Matches HuggingFace `transformers` `Qwen4MoeModel::get_rope_index` and `vision_utils.py`
//! (`get_vision_interpolation_indices_and_weights`, `get_vision_position_ids`,
//! `get_vision_attention_seqlens`) bit-for-bit.

use crate::{
    core::ImageSpanMeta,
    engine::error::{EngineError, Result},
};

/// Precomputed 3D `(T, H, W)` MRoPE position IDs for a prompt sequence together with the
/// scalar `rope_delta` carried into subsequent text/decode steps (`clade:DES-508`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MropePositions {
    /// Flattened `[3, seq_len]` i32 positions:
    /// - `positions[0..seq_len]` = temporal (`T`)
    /// - `positions[seq_len..2*seq_len]` = height (`H`)
    /// - `positions[2*seq_len..3*seq_len]` = width (`W`)
    pub positions_3d: Vec<i32>,
    /// Sequence length `S`.
    pub seq_len: usize,
    /// `max_pos + 1 - seq_len` (0 for pure text; typically negative when images are present).
    /// Subsequent 1D decode token at KV slot `kv_pos` uses `rope_pos = kv_pos as i32 +
    /// rope_delta`.
    pub rope_delta: i32,
}

impl MropePositions {
    /// Returns the `[T, H, W]` triple at token index `idx`.
    #[must_use]
    pub fn at(&self, idx: usize) -> Option<[i32; 3]> {
        if idx >= self.seq_len {
            return None;
        }
        Some([
            self.positions_3d[idx],
            self.positions_3d[self.seq_len + idx],
            self.positions_3d[2 * self.seq_len + idx],
        ])
    }

    /// Slices the sub-range `[start..end]` into a compact `[3, end - start]` buffer suitable for
    /// a chunked prefill kernel launch.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] if `start > end` or `end > self.seq_len`.
    pub fn slice_chunk(&self, start: usize, end: usize) -> Result<Vec<i32>> {
        if start > end || end > self.seq_len {
            return Err(EngineError::InvalidInput(format!(
                "invalid mrope chunk range [{start}..{end}) for seq_len={}",
                self.seq_len
            )));
        }
        let len = end - start;
        let mut out = Vec::with_capacity(len * 3);
        out.extend_from_slice(&self.positions_3d[start..end]);
        out.extend_from_slice(&self.positions_3d[self.seq_len + start..self.seq_len + end]);
        out.extend_from_slice(&self.positions_3d[2 * self.seq_len + start..2 * self.seq_len + end]);
        Ok(out)
    }

    /// Returns `true` if every token in `[start..end)` has `t == h == w` and matches contiguous
    /// `start_pos + local_idx` (meaning the chunk can safely take the 1D RoPE fast path).
    #[must_use]
    pub fn is_1d_contiguous(&self, start: usize, end: usize) -> Option<i32> {
        if start >= end || end > self.seq_len {
            return None;
        }
        let base = self.positions_3d[start];
        for i in start..end {
            let expected = base + i32::try_from(i - start).ok()?;
            if self.positions_3d[i] != expected
                || self.positions_3d[self.seq_len + i] != expected
                || self.positions_3d[2 * self.seq_len + i] != expected
            {
                return None;
            }
        }
        Some(base)
    }
}

/// Computes exact 3D Interleaved MRoPE `(T, H, W)` position IDs and `rope_delta` matching
/// `Qwen4MoeModel::get_rope_index` (`clade:DES-508`).
///
/// `spans` must be sorted in strictly ascending `token_start` order and non-overlapping.
/// `start_pos` is the starting logical RoPE position (usually `0` for a fresh prompt, or
/// `prefix_len as i32 + prev_rope_delta` for an incremental continuation).
///
/// # Errors
///
/// Returns [`EngineError::InvalidInput`] on out-of-bounds, overlapping, or grid-mismatched spans.
pub fn compute_mrope_positions(
    seq_len: usize,
    spans: &[ImageSpanMeta],
    spatial_merge_size: u32,
    start_pos: i32,
) -> Result<MropePositions> {
    if spatial_merge_size == 0 {
        return Err(EngineError::InvalidConfig(
            "spatial_merge_size must be >= 1".to_owned(),
        ));
    }
    let mut pos_t = vec![0_i32; seq_len];
    let mut pos_h = vec![0_i32; seq_len];
    let mut pos_w = vec![0_i32; seq_len];

    let mut cursor = 0_usize;
    let mut cur_pos = start_pos;
    let mut max_pos = start_pos - 1;

    for sp in spans {
        if sp.token_start < cursor || sp.token_start + sp.num_tokens > seq_len {
            return Err(EngineError::InvalidInput(format!(
                "image span [{}..{}) out of bounds or overlapping (cursor={cursor}, \
                 seq_len={seq_len})",
                sp.token_start,
                sp.token_start + sp.num_tokens
            )));
        }
        if sp.grid_h % spatial_merge_size != 0 || sp.grid_w % spatial_merge_size != 0 {
            return Err(EngineError::InvalidInput(format!(
                "image grid ({}, {}) not divisible by spatial_merge_size={spatial_merge_size}",
                sp.grid_h, sp.grid_w
            )));
        }
        let llm_t = sp.grid_t as usize;
        let llm_h = (sp.grid_h / spatial_merge_size) as usize;
        let llm_w = (sp.grid_w / spatial_merge_size) as usize;
        if llm_t * llm_h * llm_w != sp.num_tokens {
            return Err(EngineError::InvalidInput(format!(
                "image span num_tokens={} != grid ({llm_t}*{llm_h}*{llm_w})",
                sp.num_tokens
            )));
        }

        // Leading text tokens `[cursor..sp.token_start)`.
        for i in cursor..sp.token_start {
            pos_t[i] = cur_pos;
            pos_h[i] = cur_pos;
            pos_w[i] = cur_pos;
            max_pos = max_pos.max(cur_pos);
            cur_pos += 1;
        }

        // Vision tokens in row-major `(t, h, w)` order (`torch.meshgrid(..., indexing="ij")`).
        let mut idx = sp.token_start;
        let mut span_max = cur_pos;
        for t in 0..llm_t {
            let pt = cur_pos + i32::try_from(t).unwrap_or(0);
            for h in 0..llm_h {
                let ph = cur_pos + i32::try_from(h).unwrap_or(0);
                for w in 0..llm_w {
                    let pw = cur_pos + i32::try_from(w).unwrap_or(0);
                    pos_t[idx] = pt;
                    pos_h[idx] = ph;
                    pos_w[idx] = pw;
                    span_max = span_max.max(pt).max(ph).max(pw);
                    idx += 1;
                }
            }
        }
        max_pos = max_pos.max(span_max);
        cur_pos = span_max + 1;
        cursor = sp.token_start + sp.num_tokens;
    }

    // Trailing text tokens `[cursor..seq_len)`.
    for i in cursor..seq_len {
        pos_t[i] = cur_pos;
        pos_h[i] = cur_pos;
        pos_w[i] = cur_pos;
        max_pos = max_pos.max(cur_pos);
        cur_pos += 1;
    }

    let mut positions_3d = Vec::with_capacity(seq_len * 3);
    positions_3d.extend_from_slice(&pos_t);
    positions_3d.extend_from_slice(&pos_h);
    positions_3d.extend_from_slice(&pos_w);

    // Official formula: `rope_delta = max_pos + 1 - (start_kv + seq_len)` -> relative to
    // `start_pos` when `start_pos == 0`, `max_pos + 1 - seq_len`.
    let seq_i32 = i32::try_from(seq_len)
        .map_err(|_| EngineError::InvalidInput("seq_len exceeds i32::MAX".to_owned()))?;
    let rope_delta = if seq_len == 0 {
        0
    } else {
        (max_pos + 1) - (start_pos + seq_i32)
    };

    Ok(MropePositions {
        positions_3d,
        seq_len,
        rope_delta,
    })
}

/// Packed metadata precomputed on CPU for a batch of one or more images entering
/// `Qwen4VisionModel` (`clade:DES-508`).
#[derive(Debug, Clone)]
pub struct VisionGridMetadata {
    /// Total patches across all images (`sum(t_i * h_i * w_i)`).
    pub total_patches: usize,
    /// Total merged visual tokens (`total_patches / merge^2`).
    pub total_merged_tokens: usize,
    /// Per-patch 4-tap bilinear `pos_embed` table indices `[total_patches * 4]` (`u32`).
    pub interp_indices: Vec<u32>,
    /// Per-patch 4-tap bilinear `pos_embed` weights `[total_patches * 4]` (`f32`).
    pub interp_weights: Vec<f32>,
    /// Per-patch 2D axial `(h, w)` coordinates in spatial-merge-block order `[total_patches * 2]`.
    pub pos_hw: Vec<u32>,
    /// Cumulative per-frame sequence lengths `[num_frames + 1]` for packed bidirectional
    /// FlashAttention (`cu_seqlens[0] = 0`, `cu_seqlens.last() = total_patches`).
    pub cu_seqlens: Vec<u32>,
}

/// Computes exact 4-tap bilinear (`align_corners=True`, `padding="border"`) interpolation taps,
/// block-major 2D `(h, w)` vision RoPE coordinates, and `cu_seqlens` matching HuggingFace
/// `transformers/vision_utils.py` (`clade:DES-508`).
///
/// # Errors
///
/// Returns [`EngineError::InvalidInput`] if any grid dimension is zero or not divisible by
/// `spatial_merge_size`.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn compute_vision_grid_metadata(
    grids_thw: &[[u32; 3]],
    num_grid_per_side: usize,
    spatial_merge_size: u32,
) -> Result<VisionGridMetadata> {
    if num_grid_per_side == 0 || spatial_merge_size == 0 {
        return Err(EngineError::InvalidConfig(
            "num_grid_per_side and spatial_merge_size must be >= 1".to_owned(),
        ));
    }
    let merge = spatial_merge_size as usize;
    let merge_sq = merge * merge;

    let mut total_patches = 0_usize;
    let mut num_frames = 0_usize;
    for &[t, h, w] in grids_thw {
        if t == 0
            || h == 0
            || w == 0
            || !(h as usize).is_multiple_of(merge)
            || !(w as usize).is_multiple_of(merge)
        {
            return Err(EngineError::InvalidInput(format!(
                "invalid vision grid_thw=[{t}, {h}, {w}] for spatial_merge_size={merge}"
            )));
        }
        let patches = (t as usize)
            .checked_mul(h as usize)
            .and_then(|v| v.checked_mul(w as usize))
            .ok_or_else(|| EngineError::InvalidInput("vision patch count overflow".to_owned()))?;
        total_patches = total_patches
            .checked_add(patches)
            .ok_or_else(|| EngineError::InvalidInput("total vision patches overflow".to_owned()))?;
        num_frames += t as usize;
    }

    let mut interp_indices = Vec::with_capacity(total_patches * 4);
    let mut interp_weights = Vec::with_capacity(total_patches * 4);
    let mut pos_hw = Vec::with_capacity(total_patches * 2);
    let mut cu_seqlens = Vec::with_capacity(num_frames + 1);
    cu_seqlens.push(0_u32);

    let side = num_grid_per_side;
    let side_minus_1 = (side - 1) as f32;
    let side_max = (side - 1) as isize;

    let axis_taps = |idx: usize, size: usize| -> ([usize; 2], [f32; 2]) {
        let denom = size.saturating_sub(1).max(1) as f32;
        let src = (idx as f32) * side_minus_1 / denom;
        let fl = src.floor();
        let fl_i = fl as isize;
        let raw0 = fl_i;
        let raw1 = fl_i + 1;
        let t0 = raw0.clamp(0, side_max) as usize;
        let t1 = raw1.clamp(0, side_max) as usize;
        let d0 = (src - fl).abs();
        let d1 = (src - fl - 1.0).abs();
        let mut w0 = (1.0 - d0).max(0.0);
        let mut w1 = (1.0 - d1).max(0.0);
        if raw0 < 0 || raw0 > side_max {
            w0 = 0.0;
        }
        if raw1 < 0 || raw1 > side_max {
            w1 = 0.0;
        }
        ([t0, t1], [w0, w1])
    };

    let mut running_seq = 0_u32;
    for &[t, h_u32, w_u32] in grids_thw {
        let h = h_u32 as usize;
        let w = w_u32 as usize;
        let blocks_h = h / merge;
        let blocks_w = w / merge;
        let frame_len = u32::try_from(h * w)
            .map_err(|_| EngineError::InvalidInput("vision frame length exceeds u32".to_owned()))?;

        for _frame in 0..t {
            for br in 0..blocks_h {
                for bc in 0..blocks_w {
                    for ir in 0..merge {
                        for ic in 0..merge {
                            let row = br * merge + ir;
                            let col = bc * merge + ic;
                            pos_hw.push(row as u32);
                            pos_hw.push(col as u32);

                            let (ht, hw) = axis_taps(row, h);
                            let (wt, ww) = axis_taps(col, w);
                            // 2D separable outer product: (ht[a] * side + wt[b], hw[a] * ww[b]).
                            for a in 0..2 {
                                for b in 0..2 {
                                    interp_indices.push((ht[a] * side + wt[b]) as u32);
                                    interp_weights.push(hw[a] * ww[b]);
                                }
                            }
                        }
                    }
                }
            }
            running_seq = running_seq
                .checked_add(frame_len)
                .ok_or_else(|| EngineError::InvalidInput("cu_seqlens overflow".to_owned()))?;
            cu_seqlens.push(running_seq);
        }
    }

    Ok(VisionGridMetadata {
        total_patches,
        total_merged_tokens: total_patches / merge_sq,
        interp_indices,
        interp_weights,
        pos_hw,
        cu_seqlens,
    })
}

/// Resolves which MRoPE axis (`0 = T`, `1 = H`, `2 = W`) owns frequency pair `j` under Qwen4's
/// `recomposition_frequencies` interleaved layout (`clade:DES-508`).
#[inline]
#[must_use]
pub const fn interleaved_mrope_axis(j: u32, mrope_section: [u32; 3]) -> u32 {
    if j % 3 == 1 && j < mrope_section[1] * 3 {
        1
    } else if j % 3 == 2 && j < mrope_section[2] * 3 {
        2
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::{compute_mrope_positions, compute_vision_grid_metadata, interleaved_mrope_axis};
    use crate::core::ImageSpanMeta;

    #[test]
    fn test_should_degenerate_to_1d_for_text_only() {
        let p = compute_mrope_positions(8, &[], 2, 0).expect("text-only mrope");
        assert_eq!(p.rope_delta, 0);
        assert_eq!(p.is_1d_contiguous(0, 8), Some(0));
        for i in 0..8 {
            assert_eq!(p.at(i), Some([i as i32, i as i32, i as i32]));
        }
    }

    #[test]
    fn test_should_match_hf_get_rope_index_for_single_and_multi_image() {
        // Text(3) + Img1(grid 1x4x6 -> merged 2x3 = 6 tokens) + Text(2) + Img2(grid 1x4x4 -> 4
        // tokens) + Text(1) Total seq_len = 3 + 6 + 2 + 4 + 1 = 16.
        let spans = vec![
            ImageSpanMeta {
                token_start: 3,
                num_tokens: 6,
                grid_t: 1,
                grid_h: 4,
                grid_w: 6,
                digest: [1; 32],
            },
            ImageSpanMeta {
                token_start: 11,
                num_tokens: 4,
                grid_t: 1,
                grid_h: 4,
                grid_w: 4,
                digest: [2; 32],
            },
        ];
        let p = compute_mrope_positions(16, &spans, 2, 0).expect("multimodal mrope");
        // Leading text: 0, 1, 2
        assert_eq!(p.at(0), Some([0, 0, 0]));
        assert_eq!(p.at(2), Some([2, 2, 2]));
        // Img1 starts at cur_pos=3, llm_h=2, llm_w=3:
        // (3,3,3), (3,3,4), (3,3,5), (3,4,3), (3,4,4), (3,4,5) -> max=5 -> next cur_pos=6
        assert_eq!(p.at(3), Some([3, 3, 3]));
        assert_eq!(p.at(5), Some([3, 3, 5]));
        assert_eq!(p.at(6), Some([3, 4, 3]));
        assert_eq!(p.at(8), Some([3, 4, 5]));
        // Middle text: 6, 7
        assert_eq!(p.at(9), Some([6, 6, 6]));
        assert_eq!(p.at(10), Some([7, 7, 7]));
        // Img2 starts at cur_pos=8, llm_h=2, llm_w=2:
        // (8,8,8), (8,8,9), (8,9,8), (8,9,9) -> max=9 -> next cur_pos=10
        assert_eq!(p.at(11), Some([8, 8, 8]));
        assert_eq!(p.at(14), Some([8, 9, 9]));
        // Trailing text: 10
        assert_eq!(p.at(15), Some([10, 10, 10]));
        // max_pos = 10 -> rope_delta = 10 + 1 - 16 = -5.
        assert_eq!(p.rope_delta, -5);
        // Decode step at kv_pos = 16 -> 16 + (-5) = 11!
        assert_eq!(16 + p.rope_delta, 11);
        assert_eq!(p.is_1d_contiguous(0, 3), Some(0));
        assert_eq!(p.is_1d_contiguous(3, 9), None);
        assert_eq!(p.is_1d_contiguous(9, 11), Some(6));
    }

    #[test]
    fn test_should_match_interleaved_mrope_section_11_11_10() {
        let sec = [11, 11, 10];
        let mut counts = [0_u32; 3];
        for j in 0..32 {
            let ax = interleaved_mrope_axis(j, sec);
            counts[ax as usize] += 1;
            assert_eq!(ax, j % 3, "for [11, 11, 10], axis(j) == j % 3");
        }
        assert_eq!(counts, [11, 11, 10]);
    }

    #[test]
    fn test_should_compute_exact_4tap_bilinear_and_block_major_pos() {
        // 48x48 exact match should produce identity weights (1.0 on exact grid point).
        let meta = compute_vision_grid_metadata(&[[1, 48, 48]], 48, 2).expect("48x48 grid");
        assert_eq!(meta.total_patches, 2304);
        assert_eq!(meta.total_merged_tokens, 576);
        assert_eq!(meta.cu_seqlens, vec![0, 2304]);
        // First 4 patches are block (0,0): (0,0), (0,1), (1,0), (1,1).
        assert_eq!(&meta.pos_hw[0..8], &[0, 0, 0, 1, 1, 0, 1, 1]);
        // Weight sum for every patch must equal 1.0.
        for p in 0..meta.total_patches {
            let s: f32 = meta.interp_weights[p * 4..(p + 1) * 4].iter().sum();
            assert!((s - 1.0).abs() < 1e-6, "patch {p} weight sum = {s}");
        }
        // Patch 0 is (0,0) -> top-left index 0 with weight 1.0.
        assert_eq!(meta.interp_indices[0], 0);
        assert!((meta.interp_weights[0] - 1.0).abs() < 1e-6);

        // Multi-image packed cu_seqlens check.
        let multi =
            compute_vision_grid_metadata(&[[1, 4, 6], [1, 8, 8]], 48, 2).expect("multi grid");
        assert_eq!(multi.cu_seqlens, vec![0, 24, 88]);
        assert_eq!(multi.total_merged_tokens, 6 + 16);
    }
}

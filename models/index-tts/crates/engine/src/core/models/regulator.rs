//! Length Regulator (`raw/length_regulator.safetensors`) for nearest-neighbor duration
//! interpolation and 4-block Conv1d + `GroupNorm(1)` + Mish refinement on native Apple Metal.
//!
//! Converts `w2v-bert-2.0` or `SemanticCodec` `[B, T_in, 1024]` features into `[B, T_out, 512]`
//! frame-aligned conditioning tensors for the CFM `DiT` estimator.

use std::{path::Path, sync::Arc};

use crate::{
    core::{
        error::{IndexTtsError, Result},
        models::{
            CoreMetal, FilteredWeights, ModelWeightKind, SafeTensorsLoader, Tensor,
            metal::metal_err,
        },
    },
    metal_runtime::{MetalBuffer, ScratchArena},
};

/// Input feature dimension (`1024`).
pub const LR_IN_CHANNELS: usize = 1_024;
/// Regulated conditioning feature dimension (`512`).
pub const LR_CHANNELS: usize = 512;
/// Number of `Conv1d + GroupNorm + Mish` blocks (`4`).
pub const LR_NUM_BLOCKS: usize = 4;
/// `GroupNorm` epsilon (`1e-5`).
pub const LR_NORM_EPS: f32 = 1e-5;

const BLOCK_POSITIONS: [usize; LR_NUM_BLOCKS] = [0, 3, 6, 9];

/// Computes nearest-neighbor interpolation source indices mapping `t_in` frames to `t_out` frames.
///
/// Matches `torch.nn.functional.interpolate(..., size=t_out, mode="nearest")` using `f64`
/// precision: `src_idx[dst] = min(floor(dst * (t_in / t_out)), t_in - 1)`.
///
/// # Examples
///
/// ```
/// use tensa_index_tts::core::models::nearest_expand_indices;
///
/// let idx = nearest_expand_indices(3, 6);
/// assert_eq!(idx, vec![0, 0, 1, 1, 2, 2]);
/// ```
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
pub fn nearest_expand_indices(t_in: usize, t_out: usize) -> Vec<i32> {
    if t_in == 0 || t_out == 0 {
        return Vec::new();
    }
    let scale = (t_in as f64) / (t_out as f64);
    let max_src = (t_in.saturating_sub(1)) as f64;
    let mut indices = Vec::with_capacity(t_out);
    for dst in 0..t_out {
        let src = ((dst as f64) * scale).floor().min(max_src) as i32;
        indices.push(src);
    }
    indices
}

#[derive(Debug, Clone)]
struct RegulatorBlock {
    conv_weight: Arc<MetalBuffer>,
    conv_bias: Arc<MetalBuffer>,
    norm_weight: Arc<MetalBuffer>,
    norm_bias: Arc<MetalBuffer>,
}

/// Native Metal Length Regulator model (`raw/length_regulator.safetensors`).
#[derive(Debug, Clone)]
pub struct LengthRegulator {
    rt: Arc<CoreMetal>,
    content_in_weight: Arc<MetalBuffer>,
    content_in_bias: Arc<MetalBuffer>,
    blocks: Vec<RegulatorBlock>,
    final_conv_weight: Arc<MetalBuffer>,
    final_conv_bias: Arc<MetalBuffer>,
}

impl LengthRegulator {
    /// Constructs a [`LengthRegulator`] from pre-filtered weights.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::WeightLoad`] if any required tensor is missing or has an
    /// unexpected shape.
    pub fn from_weights(weights: &FilteredWeights) -> Result<Self> {
        let rt = CoreMetal::shared()?;
        let content_in_weight = weights.tensor_metal_shaped(
            "content_in_proj.weight",
            &[LR_CHANNELS, LR_IN_CHANNELS],
            &rt,
        )?;
        let content_in_bias =
            weights.tensor_metal_shaped("content_in_proj.bias", &[LR_CHANNELS], &rt)?;

        let mut blocks = Vec::with_capacity(LR_NUM_BLOCKS);
        for pos in BLOCK_POSITIONS {
            let conv_weight = weights.tensor_metal_shaped(
                &format!("model.layers.{pos}.weight"),
                &[LR_CHANNELS, 3, LR_CHANNELS],
                &rt,
            )?;
            let conv_bias = weights.tensor_metal_shaped(
                &format!("model.layers.{pos}.bias"),
                &[LR_CHANNELS],
                &rt,
            )?;
            let norm_pos = pos + 1;
            let norm_weight = weights.tensor_metal_shaped(
                &format!("model.layers.{norm_pos}.weight"),
                &[LR_CHANNELS],
                &rt,
            )?;
            let norm_bias = weights.tensor_metal_shaped(
                &format!("model.layers.{norm_pos}.bias"),
                &[LR_CHANNELS],
                &rt,
            )?;
            blocks.push(RegulatorBlock {
                conv_weight,
                conv_bias,
                norm_weight,
                norm_bias,
            });
        }

        let final_conv_weight = weights.tensor_metal_shaped(
            "model.layers.12.weight",
            &[LR_CHANNELS, 1, LR_CHANNELS],
            &rt,
        )?;
        let final_conv_bias =
            weights.tensor_metal_shaped("model.layers.12.bias", &[LR_CHANNELS], &rt)?;

        Ok(Self {
            rt,
            content_in_weight,
            content_in_bias,
            blocks,
            final_conv_weight,
            final_conv_bias,
        })
    }

    /// Loads [`LengthRegulator`] weights directly from `raw/length_regulator.safetensors` on disk.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError`] if the file cannot be read or tensors fail validation.
    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self> {
        let weights = SafeTensorsLoader::load_from_path(ModelWeightKind::LengthRegulator, path)?;
        Self::from_weights(&weights)
    }

    /// Returns the number of convolutional refinement blocks (`4`).
    #[must_use]
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Projects and interpolates `[B, T_in, 1024]` features to `[B, target_len, 512]` in one
    /// native Metal `CommandBatch`.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::Validation`] if `x` is not 3D `[B, T_in, 1024]` or `target_len ==
    /// 0`, or [`IndexTtsError::Mlx`] if GPU execution fails.
    #[allow(clippy::too_many_lines)]
    pub fn forward(&self, x: &Tensor, target_len: usize) -> Result<Tensor> {
        if x.ndim() != 3 {
            return Err(IndexTtsError::validation(
                "x",
                format!(
                    "expected 3D tensor [B, T_in, 1024], got shape {:?}",
                    x.shape()
                ),
            ));
        }
        let b = x.dim(0);
        let t_in = x.dim(1);
        let c_in = x.dim(2);
        if b == 0 || t_in == 0 {
            return Err(IndexTtsError::validation(
                "x",
                format!("batch and input sequence length must be positive, got [{b}, {t_in}]"),
            ));
        }
        if c_in != LR_IN_CHANNELS {
            return Err(IndexTtsError::validation(
                "x",
                format!("expected {LR_IN_CHANNELS} input channels, got {c_in}"),
            ));
        }
        if target_len == 0 {
            return Err(IndexTtsError::validation(
                "target_len",
                "target_len must be >= 1",
            ));
        }

        let max_rows = b * t_in.max(target_len);
        let arena_bytes = (max_rows * LR_CHANNELS * 3 * 4).saturating_add(16 * 1024);
        let arena = ScratchArena::new(&self.rt.ctx, arena_bytes).map_err(metal_err)?;
        let proj = arena.alloc_f32(b * t_in * LR_CHANNELS)?;
        let buf_a = arena.alloc_f32(b * target_len * LR_CHANNELS)?;
        let buf_b = arena.alloc_f32(b * target_len * LR_CHANNELS)?;
        let out_buf = self
            .rt
            .ctx
            .alloc_buffer(b * target_len * LR_CHANNELS * 4)
            .map_err(metal_err)?;

        let idx_buf = if t_in == target_len {
            None
        } else {
            let base = nearest_expand_indices(t_in, target_len);
            let mut full_idx = Vec::with_capacity(b * target_len);
            for bi in 0..b {
                let offset = i32::try_from(bi * t_in).unwrap_or(0);
                full_idx.extend(base.iter().map(|&idx| idx + offset));
            }
            Some(
                self.rt
                    .ctx
                    .buffer_from_slice(&full_idx)
                    .map_err(metal_err)?,
            )
        };

        let batch = self.rt.ctx.begin_batch().map_err(metal_err)?;
        let cur_in = if let Some(ref idx_b) = idx_buf {
            self.rt.ops.matmul_f32(
                &batch,
                x.as_slice(),
                self.content_in_weight.as_slice(),
                Some(self.content_in_bias.as_slice()),
                proj,
                b * t_in,
                LR_IN_CHANNELS,
                LR_CHANNELS,
            );
            self.rt.ops.embedding_gather_f32(
                &batch,
                proj,
                idx_b.as_slice(),
                buf_a,
                b * target_len,
                LR_CHANNELS,
                b * t_in,
            );
            buf_a
        } else {
            self.rt.ops.matmul_f32(
                &batch,
                x.as_slice(),
                self.content_in_weight.as_slice(),
                Some(self.content_in_bias.as_slice()),
                buf_a,
                b * target_len,
                LR_IN_CHANNELS,
                LR_CHANNELS,
            );
            buf_a
        };

        let h = cur_in;
        for block in &self.blocks {
            // Conv1d(k=3, pad=1) -> GroupNorm(1) + Mish
            let tmp = if h.offset() == buf_a.offset() {
                buf_b
            } else {
                buf_a
            };
            self.rt.audio.conv1d_f32(
                &batch,
                h,
                block.conv_weight.as_slice(),
                Some(block.conv_bias.as_slice()),
                tmp,
                b,
                target_len,
                target_len,
                LR_CHANNELS,
                LR_CHANNELS,
                3,
                1,
                1,
                1,
                1,
            );
            self.rt.ops.groupnorm1_f32(
                &batch,
                tmp,
                block.norm_weight.as_slice(),
                block.norm_bias.as_slice(),
                h,
                b,
                target_len,
                LR_CHANNELS,
                LR_NORM_EPS,
                true,
            );
        }

        // Final Conv1d(k=1) == Matmul
        self.rt.ops.matmul_f32(
            &batch,
            h,
            self.final_conv_weight.as_slice(),
            Some(self.final_conv_bias.as_slice()),
            out_buf.as_slice(),
            b * target_len,
            LR_CHANNELS,
            LR_CHANNELS,
        );

        batch.commit_and_wait().map_err(metal_err)?;
        Ok(Tensor::from_f32_buffer(
            out_buf,
            vec![b, target_len, LR_CHANNELS],
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::{fs, path::PathBuf};

    use proptest::prelude::*;
    use safetensors::SafeTensors;

    use super::*;
    use crate::core::{
        config::DEFAULT_MODEL_REPO, dsp::cosine_similarity_and_max_diff, models::resolve_model_dir,
    };

    #[test]
    fn test_should_compute_nearest_expand_indices_correctly() {
        assert_eq!(nearest_expand_indices(0, 5), Vec::<i32>::new());
        assert_eq!(nearest_expand_indices(5, 0), Vec::<i32>::new());
        assert_eq!(nearest_expand_indices(4, 4), vec![0, 1, 2, 3]);
        assert_eq!(nearest_expand_indices(2, 5), vec![0, 0, 0, 1, 1]);
    }

    proptest! {
        #[test]
        fn proptest_nearest_expand_indices_monotonic_and_in_bounds(
            t_in in 1_usize..=500,
            t_out in 1_usize..=1000,
        ) {
            let idx = nearest_expand_indices(t_in, t_out);
            prop_assert_eq!(idx.len(), t_out);
            let t_in_i32 = i32::try_from(t_in).unwrap_or(1);
            for (pos, &val) in idx.iter().enumerate() {
                prop_assert!(val >= 0 && val < t_in_i32);
                if pos > 0 {
                    let prev = idx.get(pos - 1).copied().unwrap_or(0);
                    prop_assert!(val >= prev, "indices must be monotonically non-decreasing");
                }
            }
        }
    }

    #[test]
    fn test_should_match_python_reference_cp09_length_regulator() {
        let Ok(model_dir) = resolve_model_dir(None, DEFAULT_MODEL_REPO) else {
            return;
        };
        let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures")
            .join("golden_ref.safetensors");
        #[allow(clippy::disallowed_methods)]
        let Ok(bytes) = fs::read(&fixture_path) else {
            return;
        };
        let Ok(st) = SafeTensors::deserialize(&bytes) else {
            return;
        };

        let lr_res =
            LengthRegulator::load_from_path(model_dir.join("raw/length_regulator.safetensors"));
        assert!(lr_res.is_ok());
        let Ok(lr) = lr_res else {
            return;
        };

        let (spk_shape, spk_data) = extract_f32(&st, "spk_cond_emb");
        let (expected_shape, expected_prompt) = extract_f32(&st, "prompt_condition");
        let target_len = expected_shape.get(1).copied().unwrap_or(172);

        let Ok(rt) = CoreMetal::shared() else {
            return;
        };
        let Ok(x) = Tensor::from_f32_slice(&rt, &spk_data, &spk_shape) else {
            return;
        };

        let out_res = lr.forward(&x, target_len);
        assert!(out_res.is_ok());
        if let Ok(out) = out_res {
            assert_eq!(out.shape(), &[1, target_len, LR_CHANNELS]);
            let rust_vals = out.to_f32_vec().unwrap_or_default();
            assert_eq!(rust_vals.len(), expected_prompt.len());
            let (cos, max_diff) = cosine_similarity_and_max_diff(&rust_vals, &expected_prompt);
            assert!(
                cos >= 0.999_9,
                "CP-09 prompt_condition cosine similarity {cos} < 0.9999"
            );
            assert!(
                max_diff < 1e-3,
                "CP-09 prompt_condition max_abs_diff {max_diff} >= 1e-3"
            );
        }
    }

    fn extract_f32(st: &SafeTensors<'_>, name: &str) -> (Vec<usize>, Vec<f32>) {
        let Ok(view) = st.tensor(name) else {
            return (Vec::new(), Vec::new());
        };
        let mut out = Vec::with_capacity(view.data().len() / 4);
        for &b in view.data().as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(b));
        }
        (view.shape().to_vec(), out)
    }
}

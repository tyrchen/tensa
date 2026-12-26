//! `RepCodec` (`raw/semantic_codec.safetensors`) native Apple Metal implementation.
//!
//! [`SemanticEncoder`] quantizes `w2v-BERT` features into semantic codes (used to align external
//! recordings); [`SemanticCodec`] decodes discrete semantic tokens `[B, T]` (`0..8192`) into `[B,
//! 2*T, 1024]` continuous representations via factorized vector dequantization (`8 -> 1024`), a
//! 12-layer Vocos `ConvNeXt` backbone (`384` channels), linear projection (`384 -> 1024`), 2x
//! nearest-neighbor repetition, and a final `Conv1d(1024 -> 1024, k=3)` smoothing layer.

use std::{path::Path, sync::Arc};

use crate::{
    core::{
        error::{IndexTtsError, Result},
        models::{
            CoreMetal, FilteredWeights, ModelWeightKind, SafeTensorsLoader, Tensor,
            convnext::ConvNeXtBlock, metal::metal_err,
        },
    },
    metal_runtime::{BufferSlice, CommandBatch, MetalBuffer, ScratchArena, ops::UnaryAct},
};

/// Output feature dimension of the semantic codec (`1024`).
pub const CODEC_HIDDEN: usize = 1_024;
/// Codebook vocabulary size (`8192`).
pub const CODEC_CODEBOOK_SIZE: usize = 8_192;
/// Factorized codebook embedding dimension (`8`).
pub const CODEC_CODEBOOK_DIM: usize = 8;
/// Vocos `ConvNeXt` backbone hidden dimension (`384`).
pub const CODEC_VOCOS_DIM: usize = 384;
/// Vocos `ConvNeXt` pointwise intermediate dimension (`2048`).
pub const CODEC_INTERMEDIATE: usize = 2_048;
/// Number of `ConvNeXt` blocks in the Vocos backbone (`12`).
pub const CODEC_NUM_LAYERS: usize = 12;
/// `LayerNorm` epsilon for the Vocos backbone (`1e-6`).
pub const CODEC_NORM_EPS: f32 = 1e-6;
/// Temporal upsampling repetition factor (`2`).
pub const CODEC_UPSAMPLE_FACTOR: i32 = 2;

/// Vocos backbone shared by the codec encoder (`encoder.0`) and decoder (`decoder.0`):
/// `Conv1d(1024 -> 384, k=7)` → `LayerNorm` → 12 × `ConvNeXt` → `LayerNorm`.
#[derive(Debug, Clone)]
struct VocosBackbone {
    embed_weight: Arc<MetalBuffer>,
    embed_bias: Arc<MetalBuffer>,
    norm_weight: Arc<MetalBuffer>,
    norm_bias: Arc<MetalBuffer>,
    convnext: Vec<ConvNeXtBlock>,
    final_norm_weight: Arc<MetalBuffer>,
    final_norm_bias: Arc<MetalBuffer>,
}

impl VocosBackbone {
    fn from_weights(weights: &FilteredWeights, prefix: &str, rt: &CoreMetal) -> Result<Self> {
        let tensor = |name: &str, shape: &[usize]| {
            weights.tensor_metal_shaped(&format!("{prefix}.{name}"), shape, rt)
        };
        let convnext = (0..CODEC_NUM_LAYERS)
            .map(|i| {
                ConvNeXtBlock::from_weights(
                    weights,
                    &format!("{prefix}.convnext.{i}"),
                    CODEC_VOCOS_DIM,
                    CODEC_INTERMEDIATE,
                    rt,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            embed_weight: tensor("embed.weight", &[CODEC_VOCOS_DIM, 7, CODEC_HIDDEN])?,
            embed_bias: tensor("embed.bias", &[CODEC_VOCOS_DIM])?,
            norm_weight: tensor("norm.weight", &[CODEC_VOCOS_DIM])?,
            norm_bias: tensor("norm.bias", &[CODEC_VOCOS_DIM])?,
            convnext,
            final_norm_weight: tensor("final_layer_norm.weight", &[CODEC_VOCOS_DIM])?,
            final_norm_bias: tensor("final_layer_norm.bias", &[CODEC_VOCOS_DIM])?,
        })
    }

    /// Encodes `[B, T, 1024] -> [B, T, 384]` into `batch`, writing to `dst`.
    #[allow(clippy::too_many_arguments)]
    fn encode(
        &self,
        rt: &CoreMetal,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        b: usize,
        t: usize,
    ) -> Result<()> {
        let mark = arena.mark();
        let rows = b * t;
        let h_a = arena.alloc_f32(rows * CODEC_VOCOS_DIM)?;
        let h_b = arena.alloc_f32(rows * CODEC_VOCOS_DIM)?;

        rt.audio.conv1d_f32(
            batch,
            x,
            self.embed_weight.as_slice(),
            Some(self.embed_bias.as_slice()),
            h_a,
            b,
            t,
            t,
            CODEC_HIDDEN,
            CODEC_VOCOS_DIM,
            7,
            1,
            1,
            3,
            1,
        );
        rt.ops.layernorm_f32(
            batch,
            h_a,
            Some(self.norm_weight.as_slice()),
            Some(self.norm_bias.as_slice()),
            h_b,
            rows,
            CODEC_VOCOS_DIM,
            CODEC_NORM_EPS,
        );

        let mut cur_is_b = true;
        for block in &self.convnext {
            let (src, out) = if cur_is_b { (h_b, h_a) } else { (h_a, h_b) };
            block.encode(rt, batch, arena, src, out, b, t)?;
            cur_is_b = !cur_is_b;
        }
        let final_src = if cur_is_b { h_b } else { h_a };
        rt.ops.layernorm_f32(
            batch,
            final_src,
            Some(self.final_norm_weight.as_slice()),
            Some(self.final_norm_bias.as_slice()),
            dst,
            rows,
            CODEC_VOCOS_DIM,
            CODEC_NORM_EPS,
        );
        arena.restore(mark);
        Ok(())
    }
}

/// Decoder-only `SemanticCodec` (`raw/semantic_codec.safetensors`) on native Apple Metal.
#[derive(Debug, Clone)]
pub struct SemanticCodec {
    rt: Arc<CoreMetal>,
    codebook_weight: Arc<MetalBuffer>,
    out_proj_weight: Arc<MetalBuffer>,
    out_proj_bias: Arc<MetalBuffer>,
    backbone: VocosBackbone,
    proj_out_weight: Arc<MetalBuffer>,
    proj_out_bias: Arc<MetalBuffer>,
    up_weight: Arc<MetalBuffer>,
    up_bias: Arc<MetalBuffer>,
}

impl SemanticCodec {
    /// Constructs a [`SemanticCodec`] from pre-filtered weights.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::WeightLoad`] if any required parameter tensor is missing or has
    /// an unexpected shape.
    pub fn from_weights(weights: &FilteredWeights) -> Result<Self> {
        let rt = CoreMetal::shared()?;
        Ok(Self {
            codebook_weight: weights.tensor_metal_shaped(
                "quantizer.quantizers.0.codebook.weight",
                &[CODEC_CODEBOOK_SIZE, CODEC_CODEBOOK_DIM],
                &rt,
            )?,
            out_proj_weight: weights.tensor_metal_shaped(
                "quantizer.quantizers.0.out_project.weight",
                &[CODEC_HIDDEN, 1, CODEC_CODEBOOK_DIM],
                &rt,
            )?,
            out_proj_bias: weights.tensor_metal_shaped(
                "quantizer.quantizers.0.out_project.bias",
                &[CODEC_HIDDEN],
                &rt,
            )?,
            backbone: VocosBackbone::from_weights(weights, "decoder.0", &rt)?,
            proj_out_weight: weights.tensor_metal_shaped(
                "decoder.1.weight",
                &[CODEC_HIDDEN, CODEC_VOCOS_DIM],
                &rt,
            )?,
            proj_out_bias: weights.tensor_metal_shaped("decoder.1.bias", &[CODEC_HIDDEN], &rt)?,
            up_weight: weights.tensor_metal_shaped(
                "up.weight",
                &[CODEC_HIDDEN, 3, CODEC_HIDDEN],
                &rt,
            )?,
            up_bias: weights.tensor_metal_shaped("up.bias", &[CODEC_HIDDEN], &rt)?,
            rt,
        })
    }

    /// Loads [`SemanticCodec`] weights from `raw/semantic_codec.safetensors` on disk.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError`] if the file cannot be read or tensors fail validation.
    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self> {
        let weights = SafeTensorsLoader::load_from_path(ModelWeightKind::SemanticCodec, path)?;
        Self::from_weights(&weights)
    }

    /// Returns the number of `ConvNeXt` layers (`12`).
    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.backbone.convnext.len()
    }

    /// Decodes a `[B, T]` integer token tensor (`0..8192`) into `[B, 2*T, 1024]` continuous
    /// features in a single native Metal `CommandBatch`.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::Validation`] if `codes` is not 2D `[B, T]` with `T > 0`, or
    /// [`IndexTtsError::Mlx`] if GPU execution fails.
    pub fn decode(&self, codes: &Tensor) -> Result<Tensor> {
        if codes.ndim() != 2 {
            return Err(IndexTtsError::validation(
                "codes",
                format!(
                    "expected 2D token tensor [B, T], got shape {:?}",
                    codes.shape()
                ),
            ));
        }
        let b = codes.dim(0);
        let t = codes.dim(1);
        if b == 0 || t == 0 {
            return Err(IndexTtsError::validation(
                "codes",
                "token sequence length T must be >= 1",
            ));
        }

        let rows = b * t;
        let arena_bytes = (rows
            * (CODEC_CODEBOOK_DIM
                + CODEC_HIDDEN * 6
                + CODEC_VOCOS_DIM * 6
                + CODEC_INTERMEDIATE * 2)
            * 4)
        .saturating_add(64 * 1024);
        let arena = ScratchArena::new(&self.rt.ctx, arena_bytes).map_err(metal_err)?;
        let z_q = arena.alloc_f32(rows * CODEC_CODEBOOK_DIM)?;
        let x = arena.alloc_f32(rows * CODEC_HIDDEN)?;
        let h_vocos = arena.alloc_f32(rows * CODEC_VOCOS_DIM)?;
        let h_proj = arena.alloc_f32(rows * CODEC_HIDDEN)?;
        let h_up = arena.alloc_f32(rows * 2 * CODEC_HIDDEN)?;
        let out_buf = self
            .rt
            .ctx
            .alloc_buffer(rows * 2 * CODEC_HIDDEN * 4)
            .map_err(metal_err)?;

        let batch = self.rt.ctx.begin_batch().map_err(metal_err)?;
        self.rt.ops.embedding_gather_f32(
            &batch,
            self.codebook_weight.as_slice(),
            codes.as_slice(),
            z_q,
            rows,
            CODEC_CODEBOOK_DIM,
            CODEC_CODEBOOK_SIZE,
        );
        self.rt.ops.matmul_f32(
            &batch,
            z_q,
            self.out_proj_weight.as_slice(),
            Some(self.out_proj_bias.as_slice()),
            x,
            rows,
            CODEC_CODEBOOK_DIM,
            CODEC_HIDDEN,
        );
        self.backbone
            .encode(&self.rt, &batch, &arena, x, h_vocos, b, t)?;
        self.rt.ops.matmul_f32(
            &batch,
            h_vocos,
            self.proj_out_weight.as_slice(),
            Some(self.proj_out_bias.as_slice()),
            h_proj,
            rows,
            CODEC_VOCOS_DIM,
            CODEC_HIDDEN,
        );
        self.rt
            .ops
            .repeat_2x_f32(&batch, h_proj, h_up, rows, CODEC_HIDDEN, true);
        self.rt.audio.conv1d_f32(
            &batch,
            h_up,
            self.up_weight.as_slice(),
            Some(self.up_bias.as_slice()),
            out_buf.as_slice(),
            b,
            2 * t,
            2 * t,
            CODEC_HIDDEN,
            CODEC_HIDDEN,
            3,
            1,
            1,
            1,
            1,
        );
        batch.commit_and_wait().map_err(metal_err)?;
        Ok(Tensor::from_f32_buffer(
            out_buf,
            vec![b, 2 * t, CODEC_HIDDEN],
        ))
    }
}

/// Encoder half of the `SemanticCodec` (`EnhancedCodec.quantize` upstream) on native Metal.
#[derive(Debug, Clone)]
pub struct SemanticEncoder {
    rt: Arc<CoreMetal>,
    down_weight: Arc<MetalBuffer>,
    down_bias: Arc<MetalBuffer>,
    backbone: VocosBackbone,
    proj_weight: Arc<MetalBuffer>,
    proj_bias: Arc<MetalBuffer>,
    in_proj_weight: Arc<MetalBuffer>,
    in_proj_bias: Arc<MetalBuffer>,
    /// Codebook rows L2-normalized once at load time, `[8192, 8]`.
    unit_codebook: Arc<MetalBuffer>,
}

impl SemanticEncoder {
    /// Constructs a [`SemanticEncoder`] from weights filtered with
    /// [`ModelWeightKind::SemanticCodecEncoder`].
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::WeightLoad`] if a tensor is missing or has an unexpected shape.
    pub fn from_weights(weights: &FilteredWeights) -> Result<Self> {
        let rt = CoreMetal::shared()?;
        let codebook_t = weights
            .tensors
            .get("quantizer.quantizers.0.codebook.weight")
            .ok_or_else(|| {
                IndexTtsError::weight_load(
                    "quantizer.quantizers.0.codebook.weight",
                    "missing codebook tensor",
                )
            })?;
        if codebook_t.shape != [CODEC_CODEBOOK_SIZE, CODEC_CODEBOOK_DIM] {
            return Err(IndexTtsError::weight_load(
                "quantizer.quantizers.0.codebook.weight",
                format!(
                    "expected [{CODEC_CODEBOOK_SIZE}, {CODEC_CODEBOOK_DIM}], got {:?}",
                    codebook_t.shape
                ),
            ));
        }
        let cb_vals = codebook_t.as_f32()?;
        let mut unit = vec![0.0_f32; CODEC_CODEBOOK_SIZE * CODEC_CODEBOOK_DIM];
        for r in 0..CODEC_CODEBOOK_SIZE {
            let row = cb_vals
                .get(r * CODEC_CODEBOOK_DIM..(r + 1) * CODEC_CODEBOOK_DIM)
                .unwrap_or_default();
            let norm = row
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt()
                .max(1e-12);
            for (c, &v) in row.iter().enumerate() {
                if let Some(slot) = unit.get_mut(r * CODEC_CODEBOOK_DIM + c) {
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        *slot = (f64::from(v) / norm) as f32;
                    }
                }
            }
        }
        let unit_codebook = Arc::new(rt.ctx.buffer_from_slice(&unit).map_err(metal_err)?);

        Ok(Self {
            down_weight: weights.tensor_metal_shaped(
                "down.weight",
                &[CODEC_HIDDEN, 3, CODEC_HIDDEN],
                &rt,
            )?,
            down_bias: weights.tensor_metal_shaped("down.bias", &[CODEC_HIDDEN], &rt)?,
            backbone: VocosBackbone::from_weights(weights, "encoder.0", &rt)?,
            proj_weight: weights.tensor_metal_shaped(
                "encoder.1.weight",
                &[CODEC_HIDDEN, CODEC_VOCOS_DIM],
                &rt,
            )?,
            proj_bias: weights.tensor_metal_shaped("encoder.1.bias", &[CODEC_HIDDEN], &rt)?,
            in_proj_weight: weights.tensor_metal_shaped(
                "quantizer.quantizers.0.in_project.weight",
                &[CODEC_CODEBOOK_DIM, 1, CODEC_HIDDEN],
                &rt,
            )?,
            in_proj_bias: weights.tensor_metal_shaped(
                "quantizer.quantizers.0.in_project.bias",
                &[CODEC_CODEBOOK_DIM],
                &rt,
            )?,
            unit_codebook,
            rt,
        })
    }

    /// Loads the encoder tensors of `raw/semantic_codec.safetensors`.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError`] if the file cannot be read or tensors fail validation.
    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self> {
        let weights =
            SafeTensorsLoader::load_from_path(ModelWeightKind::SemanticCodecEncoder, path)?;
        Self::from_weights(&weights)
    }

    /// Quantizes `[1, T, 1024]` normalized semantic features into `ceil(T / 2)` codes
    /// (`0..8192`).
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::Validation`] for a non-`[1, T, 1024]` input with `T > 0`, or
    /// [`IndexTtsError::Mlx`] if GPU execution fails.
    pub fn quantize(&self, features: &Tensor) -> Result<Vec<i32>> {
        let shape = features.shape();
        if shape.len() != 3 || shape.first() != Some(&1) || shape.get(1).is_none_or(|&t| t == 0) {
            return Err(IndexTtsError::validation(
                "features",
                format!("expected [1, T, {CODEC_HIDDEN}] semantic features, got {shape:?}"),
            ));
        }
        let t_in = features.dim(1);
        let t_out = t_in.div_ceil(2);

        let arena_bytes = (t_out
            * (CODEC_HIDDEN * 4
                + CODEC_VOCOS_DIM * 6
                + CODEC_INTERMEDIATE * 2
                + CODEC_CODEBOOK_DIM * 2
                + CODEC_CODEBOOK_SIZE
                + 2)
            * 4)
        .saturating_add(64 * 1024);
        let arena = ScratchArena::new(&self.rt.ctx, arena_bytes).map_err(metal_err)?;
        let x = arena.alloc_f32(t_out * CODEC_HIDDEN)?;
        let h_vocos = arena.alloc_f32(t_out * CODEC_VOCOS_DIM)?;
        let h_proj = arena.alloc_f32(t_out * CODEC_HIDDEN)?;
        let z_e = arena.alloc_f32(t_out * CODEC_CODEBOOK_DIM)?;
        let z_norm = arena.alloc_f32(t_out * CODEC_CODEBOOK_DIM)?;
        let scores = arena.alloc_f32(t_out * CODEC_CODEBOOK_SIZE)?;
        let out_idx = arena.alloc_slice(t_out * 4)?;

        let batch = self.rt.ctx.begin_batch().map_err(metal_err)?;
        self.rt.audio.conv1d_f32(
            &batch,
            features.as_slice(),
            self.down_weight.as_slice(),
            Some(self.down_bias.as_slice()),
            x,
            1,
            t_in,
            t_out,
            CODEC_HIDDEN,
            CODEC_HIDDEN,
            3,
            2,
            1,
            1,
            1,
        );
        self.rt
            .ops
            .unary_act_f32(&batch, x, x, t_out * CODEC_HIDDEN, UnaryAct::GeluExact);
        self.backbone
            .encode(&self.rt, &batch, &arena, x, h_vocos, 1, t_out)?;
        self.rt.ops.matmul_f32(
            &batch,
            h_vocos,
            self.proj_weight.as_slice(),
            Some(self.proj_bias.as_slice()),
            h_proj,
            t_out,
            CODEC_VOCOS_DIM,
            CODEC_HIDDEN,
        );
        self.rt.ops.matmul_f32(
            &batch,
            h_proj,
            self.in_proj_weight.as_slice(),
            Some(self.in_proj_bias.as_slice()),
            z_e,
            t_out,
            CODEC_HIDDEN,
            CODEC_CODEBOOK_DIM,
        );
        self.rt
            .ops
            .l2_norm_f32(&batch, z_e, z_norm, t_out, CODEC_CODEBOOK_DIM, 1e-12);
        self.rt.ops.matmul_f32(
            &batch,
            z_norm,
            self.unit_codebook.as_slice(),
            None,
            scores,
            t_out,
            CODEC_CODEBOOK_DIM,
            CODEC_CODEBOOK_SIZE,
        );
        self.rt
            .ops
            .argmax_f32(&batch, scores, out_idx, t_out, CODEC_CODEBOOK_SIZE);
        batch.commit_and_wait().map_err(metal_err)?;

        let raw_u32: Vec<u32> = out_idx.read_vec(t_out).map_err(metal_err)?;
        Ok(raw_u32
            .into_iter()
            .map(|v| i32::try_from(v).unwrap_or(0))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use std::{fs, path::PathBuf};

    use safetensors::SafeTensors;

    use super::*;
    use crate::core::{
        config::DEFAULT_MODEL_REPO,
        dsp::cosine_similarity_and_max_diff,
        models::{LengthRegulator, resolve_model_dir},
    };

    #[test]
    fn test_should_reject_invalid_codec_input_shapes() {
        let Ok(model_dir) = resolve_model_dir(None, DEFAULT_MODEL_REPO) else {
            return;
        };
        let Ok(codec) =
            SemanticCodec::load_from_path(model_dir.join("raw/semantic_codec.safetensors"))
        else {
            return;
        };
        let Ok(rt) = CoreMetal::shared() else {
            return;
        };
        let Ok(bad_1d) = Tensor::from_i32_slice(&rt, &[1_i32, 2, 3], &[3]) else {
            return;
        };
        assert!(codec.decode(&bad_1d).is_err());
    }

    #[test]
    fn test_should_match_python_reference_cp12_semantic_codec_and_length_regulator() {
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

        let Ok(codec) =
            SemanticCodec::load_from_path(model_dir.join("raw/semantic_codec.safetensors"))
        else {
            return;
        };
        let Ok(lr) =
            LengthRegulator::load_from_path(model_dir.join("raw/length_regulator.safetensors"))
        else {
            return;
        };
        let Ok(rt) = CoreMetal::shared() else {
            return;
        };

        let (_, codes_i32) = extract_i32(&st, "greedy_codes");
        let (expected_s_shape, expected_s) = extract_f32(&st, "s_infer");
        let (_, prompt_data) = extract_f32(&st, "prompt_condition");
        let (_, expected_cat) = extract_f32(&st, "cat_condition");

        let Ok(codes_tensor) = Tensor::from_i32_slice(&rt, &codes_i32, &[1, codes_i32.len()])
        else {
            return;
        };
        let s_infer_res = codec.decode(&codes_tensor);
        assert!(s_infer_res.is_ok(), "codec.decode failed: {s_infer_res:?}");
        let Ok(s_infer) = s_infer_res else {
            return;
        };
        assert_eq!(s_infer.shape(), expected_s_shape.as_slice());

        let s_vals = s_infer.to_f32_vec().unwrap_or_default();
        let (cos_s, max_s) = cosine_similarity_and_max_diff(&s_vals, &expected_s);
        // `golden_ref.safetensors` was generated with MLX TF32 truncation on Apple M5; exact
        // IEEE-754 FP32 (matching `MLX_ENABLE_TF32=0` and CPU FP64 to < 1e-5) yields
        // cos ~0.999997 and max_diff ~0.0192 against the TF32 fixture.
        assert!(
            cos_s >= 0.999_9,
            "CP-12 s_infer cosine similarity {cos_s} < 0.9999"
        );
        assert!(
            max_s < 2.5e-2,
            "CP-12 s_infer max_abs_diff {max_s} >= 2.5e-2"
        );

        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss
        )]
        let target_len = ((s_infer.dim(1) as f64) * 1.72).floor() as usize;
        let cond_res = lr.forward(&s_infer, target_len);
        assert!(cond_res.is_ok(), "lr.forward failed: {cond_res:?}");
        if let Ok(cond) = cond_res {
            let mut rust_cat = prompt_data;
            rust_cat.extend_from_slice(&cond.to_f32_vec().unwrap_or_default());
            let (cat_cos, cat_diff) = cosine_similarity_and_max_diff(&rust_cat, &expected_cat);
            assert!(
                cat_cos >= 0.999_9,
                "CP-12 cat_condition cosine similarity {cat_cos} < 0.9999"
            );
            assert!(
                cat_diff < 1e-3,
                "CP-12 cat_condition max_abs_diff {cat_diff} >= 1e-3"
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

    fn extract_i32(st: &SafeTensors<'_>, name: &str) -> (Vec<usize>, Vec<i32>) {
        let Ok(view) = st.tensor(name) else {
            return (Vec::new(), Vec::new());
        };
        let mut out = Vec::with_capacity(view.data().len() / 4);
        for &b in view.data().as_chunks::<4>().0 {
            out.push(i32::from_le_bytes(b));
        }
        (view.shape().to_vec(), out)
    }
}

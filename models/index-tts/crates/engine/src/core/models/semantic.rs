//! Stage 0 Semantic Encoder (`facebook/w2v-bert-2.0`, `raw/semantic_model.safetensors`) on
//! native Apple Metal.
//!
//! Runs `FeatureProjection(160 -> 1024)` and the first 17 Conformer encoder layers (`0..=16`)
//! using fused online-softmax relative-key attention (`rel_key_attn_f32`, zero `[T, T, 64]` or
//! `[B, 16, T, T]` intermediate tensors), followed by pre-folded `(h - _mean) / _std`.

use std::{path::Path, sync::Arc};

use crate::{
    core::{
        error::{IndexTtsError, Result},
        models::{
            CoreMetal, FilteredWeights, ModelWeightKind, SEMANTIC_ACTIVE_LAYERS, SafeTensorsLoader,
            Tensor, metal::metal_err,
        },
    },
    metal_runtime::{
        BufferSlice, CommandBatch, MetalBuffer, ScratchArena,
        ops::{BinaryOp, GatedSplitMode, UnaryAct},
    },
};

/// Input acoustic feature dimension (`160`, from `w2v_features`).
pub const SEMANTIC_FEAT_DIM: usize = 160;
/// Hidden dimension of the `w2v-bert-2.0` encoder (`1024`).
pub const SEMANTIC_DIM: usize = 1_024;
/// Number of self-attention heads (`16`).
pub const SEMANTIC_NUM_HEADS: usize = 16;
/// Per-head dimension (`64`).
pub const SEMANTIC_HEAD_DIM: usize = SEMANTIC_DIM / SEMANTIC_NUM_HEADS;
/// Macaron feed-forward intermediate dimension (`4096`).
pub const SEMANTIC_INTERMEDIATE: usize = 4_096;
/// Causal depthwise convolution kernel size (`31`).
pub const SEMANTIC_CONV_KERNEL: usize = 31;
/// Left causal padding for the `k=31` depthwise convolution (`30`).
pub const SEMANTIC_CONV_PAD_LEFT: i32 = 30;
/// Maximum left relative distance (`64`).
pub const SEMANTIC_LEFT_POS: i32 = 64;
/// Maximum right relative distance (`8`).
pub const SEMANTIC_RIGHT_POS: i32 = 8;
/// Relative distance embedding table rows (`64 + 8 + 1 = 73`).
pub const SEMANTIC_DIST_TABLE_SIZE: usize = 73;
/// `LayerNorm` epsilon (`1e-5`).
pub const SEMANTIC_NORM_EPS: f32 = 1e-5;
/// Scaled dot-product attention scale (`64^-0.5 = 0.125`).
const ATTN_SCALE: f32 = 0.125;

#[derive(Debug, Clone)]
struct FeatureProjection {
    ln_weight: Arc<MetalBuffer>,
    ln_bias: Arc<MetalBuffer>,
    proj_weight: Arc<MetalBuffer>,
    proj_bias: Arc<MetalBuffer>,
}

impl FeatureProjection {
    fn from_weights(weights: &FilteredWeights, rt: &CoreMetal) -> Result<Self> {
        Ok(Self {
            ln_weight: weights.tensor_metal_shaped(
                "feature_projection.layer_norm.weight",
                &[SEMANTIC_FEAT_DIM],
                rt,
            )?,
            ln_bias: weights.tensor_metal_shaped(
                "feature_projection.layer_norm.bias",
                &[SEMANTIC_FEAT_DIM],
                rt,
            )?,
            proj_weight: weights.tensor_metal_shaped(
                "feature_projection.projection.weight",
                &[SEMANTIC_DIM, SEMANTIC_FEAT_DIM],
                rt,
            )?,
            proj_bias: weights.tensor_metal_shaped(
                "feature_projection.projection.bias",
                &[SEMANTIC_DIM],
                rt,
            )?,
        })
    }

    fn encode(
        &self,
        rt: &CoreMetal,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        rows: usize,
    ) -> Result<()> {
        let mark = arena.mark();
        let normed = arena.alloc_f32(rows * SEMANTIC_FEAT_DIM)?;
        rt.ops.layernorm_f32(
            batch,
            x,
            Some(self.ln_weight.as_slice()),
            Some(self.ln_bias.as_slice()),
            normed,
            rows,
            SEMANTIC_FEAT_DIM,
            SEMANTIC_NORM_EPS,
        );
        rt.ops.matmul_f32(
            batch,
            normed,
            self.proj_weight.as_slice(),
            Some(self.proj_bias.as_slice()),
            dst,
            rows,
            SEMANTIC_FEAT_DIM,
            SEMANTIC_DIM,
        );
        arena.restore(mark);
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct FeedForward {
    inter_weight: Arc<MetalBuffer>,
    inter_bias: Arc<MetalBuffer>,
    out_weight: Arc<MetalBuffer>,
    out_bias: Arc<MetalBuffer>,
}

impl FeedForward {
    fn from_weights(weights: &FilteredWeights, prefix: &str, rt: &CoreMetal) -> Result<Self> {
        Ok(Self {
            inter_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.intermediate_dense.weight"),
                &[SEMANTIC_INTERMEDIATE, SEMANTIC_DIM],
                rt,
            )?,
            inter_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.intermediate_dense.bias"),
                &[SEMANTIC_INTERMEDIATE],
                rt,
            )?,
            out_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.output_dense.weight"),
                &[SEMANTIC_DIM, SEMANTIC_INTERMEDIATE],
                rt,
            )?,
            out_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.output_dense.bias"),
                &[SEMANTIC_DIM],
                rt,
            )?,
        })
    }

    fn encode(
        &self,
        rt: &CoreMetal,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        rows: usize,
    ) -> Result<()> {
        let mark = arena.mark();
        let h = arena.alloc_f32(rows * SEMANTIC_INTERMEDIATE)?;
        rt.ops.matmul_f32(
            batch,
            x,
            self.inter_weight.as_slice(),
            Some(self.inter_bias.as_slice()),
            h,
            rows,
            SEMANTIC_DIM,
            SEMANTIC_INTERMEDIATE,
        );
        rt.ops
            .unary_act_f32(batch, h, h, rows * SEMANTIC_INTERMEDIATE, UnaryAct::Silu);
        rt.ops.matmul_f32(
            batch,
            h,
            self.out_weight.as_slice(),
            Some(self.out_bias.as_slice()),
            dst,
            rows,
            SEMANTIC_INTERMEDIATE,
            SEMANTIC_DIM,
        );
        arena.restore(mark);
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct RelativeKeySelfAttention {
    q_weight: Arc<MetalBuffer>,
    q_bias: Arc<MetalBuffer>,
    k_weight: Arc<MetalBuffer>,
    k_bias: Arc<MetalBuffer>,
    v_weight: Arc<MetalBuffer>,
    v_bias: Arc<MetalBuffer>,
    out_weight: Arc<MetalBuffer>,
    out_bias: Arc<MetalBuffer>,
    distance_embedding: Arc<MetalBuffer>,
}

impl RelativeKeySelfAttention {
    fn from_weights(weights: &FilteredWeights, prefix: &str, rt: &CoreMetal) -> Result<Self> {
        Ok(Self {
            q_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.linear_q.weight"),
                &[SEMANTIC_DIM, SEMANTIC_DIM],
                rt,
            )?,
            q_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.linear_q.bias"),
                &[SEMANTIC_DIM],
                rt,
            )?,
            k_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.linear_k.weight"),
                &[SEMANTIC_DIM, SEMANTIC_DIM],
                rt,
            )?,
            k_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.linear_k.bias"),
                &[SEMANTIC_DIM],
                rt,
            )?,
            v_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.linear_v.weight"),
                &[SEMANTIC_DIM, SEMANTIC_DIM],
                rt,
            )?,
            v_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.linear_v.bias"),
                &[SEMANTIC_DIM],
                rt,
            )?,
            out_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.linear_out.weight"),
                &[SEMANTIC_DIM, SEMANTIC_DIM],
                rt,
            )?,
            out_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.linear_out.bias"),
                &[SEMANTIC_DIM],
                rt,
            )?,
            distance_embedding: weights.tensor_metal_shaped(
                &format!("{prefix}.distance_embedding.weight"),
                &[SEMANTIC_DIST_TABLE_SIZE, SEMANTIC_HEAD_DIM],
                rt,
            )?,
        })
    }

    #[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
    fn encode(
        &self,
        rt: &CoreMetal,
        batch: &CommandBatch,
        arena: &ScratchArena,
        h: BufferSlice<'_>,
        attn_bias: Option<BufferSlice<'_>>,
        dst: BufferSlice<'_>,
        b: usize,
        t: usize,
    ) -> Result<()> {
        let mark = arena.mark();
        let rows = b * t;
        let q = arena.alloc_f32(rows * SEMANTIC_DIM)?;
        let k = arena.alloc_f32(rows * SEMANTIC_DIM)?;
        let v = arena.alloc_f32(rows * SEMANTIC_DIM)?;
        let attn = arena.alloc_f32(rows * SEMANTIC_DIM)?;

        rt.ops.matmul_f32(
            batch,
            h,
            self.q_weight.as_slice(),
            Some(self.q_bias.as_slice()),
            q,
            rows,
            SEMANTIC_DIM,
            SEMANTIC_DIM,
        );
        rt.ops.matmul_f32(
            batch,
            h,
            self.k_weight.as_slice(),
            Some(self.k_bias.as_slice()),
            k,
            rows,
            SEMANTIC_DIM,
            SEMANTIC_DIM,
        );
        rt.ops.matmul_f32(
            batch,
            h,
            self.v_weight.as_slice(),
            Some(self.v_bias.as_slice()),
            v,
            rows,
            SEMANTIC_DIM,
            SEMANTIC_DIM,
        );
        rt.ops.rel_key_attn_f32(
            batch,
            q,
            k,
            v,
            self.distance_embedding.as_slice(),
            attn_bias,
            attn,
            b,
            t,
            SEMANTIC_NUM_HEADS,
            SEMANTIC_HEAD_DIM,
            SEMANTIC_LEFT_POS,
            SEMANTIC_RIGHT_POS,
            ATTN_SCALE,
        );
        rt.ops.matmul_f32(
            batch,
            attn,
            self.out_weight.as_slice(),
            Some(self.out_bias.as_slice()),
            dst,
            rows,
            SEMANTIC_DIM,
            SEMANTIC_DIM,
        );
        arena.restore(mark);
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct ConvolutionModule {
    ln_weight: Arc<MetalBuffer>,
    ln_bias: Arc<MetalBuffer>,
    pw_conv1_weight: Arc<MetalBuffer>,
    dw_conv_weight: Arc<MetalBuffer>,
    dw_ln_weight: Arc<MetalBuffer>,
    dw_ln_bias: Arc<MetalBuffer>,
    pw_conv2_weight: Arc<MetalBuffer>,
}

impl ConvolutionModule {
    fn from_weights(weights: &FilteredWeights, prefix: &str, rt: &CoreMetal) -> Result<Self> {
        Ok(Self {
            ln_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.layer_norm.weight"),
                &[SEMANTIC_DIM],
                rt,
            )?,
            ln_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.layer_norm.bias"),
                &[SEMANTIC_DIM],
                rt,
            )?,
            pw_conv1_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.pointwise_conv1.weight"),
                &[2 * SEMANTIC_DIM, 1, SEMANTIC_DIM],
                rt,
            )?,
            dw_conv_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.depthwise_conv.weight"),
                &[SEMANTIC_DIM, SEMANTIC_CONV_KERNEL, 1],
                rt,
            )?,
            dw_ln_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.depthwise_layer_norm.weight"),
                &[SEMANTIC_DIM],
                rt,
            )?,
            dw_ln_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.depthwise_layer_norm.bias"),
                &[SEMANTIC_DIM],
                rt,
            )?,
            pw_conv2_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.pointwise_conv2.weight"),
                &[SEMANTIC_DIM, 1, SEMANTIC_DIM],
                rt,
            )?,
        })
    }

    #[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
    fn encode(
        &self,
        rt: &CoreMetal,
        batch: &CommandBatch,
        arena: &ScratchArena,
        h: BufferSlice<'_>,
        conv_mask: Option<BufferSlice<'_>>,
        dst: BufferSlice<'_>,
        b: usize,
        t: usize,
    ) -> Result<()> {
        let mark = arena.mark();
        let rows = b * t;
        let x = arena.alloc_f32(rows * SEMANTIC_DIM)?;
        let pw1 = arena.alloc_f32(rows * 2 * SEMANTIC_DIM)?;
        let glu = arena.alloc_f32(rows * SEMANTIC_DIM)?;
        let dw = arena.alloc_f32(rows * SEMANTIC_DIM)?;

        rt.ops.layernorm_f32(
            batch,
            h,
            Some(self.ln_weight.as_slice()),
            Some(self.ln_bias.as_slice()),
            x,
            rows,
            SEMANTIC_DIM,
            SEMANTIC_NORM_EPS,
        );
        if let Some(mask) = conv_mask {
            rt.ops
                .broadcast_row_mul_f32(batch, x, mask, x, rows, SEMANTIC_DIM);
        }
        rt.ops.matmul_f32(
            batch,
            x,
            self.pw_conv1_weight.as_slice(),
            None,
            pw1,
            rows,
            SEMANTIC_DIM,
            2 * SEMANTIC_DIM,
        );
        rt.ops.gated_split_f32(
            batch,
            pw1,
            glu,
            rows,
            SEMANTIC_DIM,
            GatedSplitMode::GluSigmoid,
        );
        rt.audio.dw_conv1d_f32(
            batch,
            glu,
            self.dw_conv_weight.as_slice(),
            None,
            dw,
            b,
            t,
            t,
            SEMANTIC_DIM,
            SEMANTIC_CONV_KERNEL,
            1,
            1,
            SEMANTIC_CONV_PAD_LEFT,
        );
        rt.ops.layernorm_f32(
            batch,
            dw,
            Some(self.dw_ln_weight.as_slice()),
            Some(self.dw_ln_bias.as_slice()),
            glu,
            rows,
            SEMANTIC_DIM,
            SEMANTIC_NORM_EPS,
        );
        rt.ops
            .unary_act_f32(batch, glu, glu, rows * SEMANTIC_DIM, UnaryAct::Silu);
        rt.ops.matmul_f32(
            batch,
            glu,
            self.pw_conv2_weight.as_slice(),
            None,
            dst,
            rows,
            SEMANTIC_DIM,
            SEMANTIC_DIM,
        );
        arena.restore(mark);
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct EncoderLayer {
    ffn1_ln_weight: Arc<MetalBuffer>,
    ffn1_ln_bias: Arc<MetalBuffer>,
    ffn1: FeedForward,
    attn_ln_weight: Arc<MetalBuffer>,
    attn_ln_bias: Arc<MetalBuffer>,
    self_attn: RelativeKeySelfAttention,
    conv_module: ConvolutionModule,
    ffn2_ln_weight: Arc<MetalBuffer>,
    ffn2_ln_bias: Arc<MetalBuffer>,
    ffn2: FeedForward,
    final_ln_weight: Arc<MetalBuffer>,
    final_ln_bias: Arc<MetalBuffer>,
}

impl EncoderLayer {
    fn from_weights(weights: &FilteredWeights, layer_idx: usize, rt: &CoreMetal) -> Result<Self> {
        let prefix = format!("encoder.layers.{layer_idx}");
        Ok(Self {
            ffn1_ln_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.ffn1_layer_norm.weight"),
                &[SEMANTIC_DIM],
                rt,
            )?,
            ffn1_ln_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.ffn1_layer_norm.bias"),
                &[SEMANTIC_DIM],
                rt,
            )?,
            ffn1: FeedForward::from_weights(weights, &format!("{prefix}.ffn1"), rt)?,
            attn_ln_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.self_attn_layer_norm.weight"),
                &[SEMANTIC_DIM],
                rt,
            )?,
            attn_ln_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.self_attn_layer_norm.bias"),
                &[SEMANTIC_DIM],
                rt,
            )?,
            self_attn: RelativeKeySelfAttention::from_weights(
                weights,
                &format!("{prefix}.self_attn"),
                rt,
            )?,
            conv_module: ConvolutionModule::from_weights(
                weights,
                &format!("{prefix}.conv_module"),
                rt,
            )?,
            ffn2_ln_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.ffn2_layer_norm.weight"),
                &[SEMANTIC_DIM],
                rt,
            )?,
            ffn2_ln_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.ffn2_layer_norm.bias"),
                &[SEMANTIC_DIM],
                rt,
            )?,
            ffn2: FeedForward::from_weights(weights, &format!("{prefix}.ffn2"), rt)?,
            final_ln_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.final_layer_norm.weight"),
                &[SEMANTIC_DIM],
                rt,
            )?,
            final_ln_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.final_layer_norm.bias"),
                &[SEMANTIC_DIM],
                rt,
            )?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn encode(
        &self,
        rt: &CoreMetal,
        batch: &CommandBatch,
        arena: &ScratchArena,
        h_in: BufferSlice<'_>,
        attn_bias: Option<BufferSlice<'_>>,
        conv_mask: Option<BufferSlice<'_>>,
        dst: BufferSlice<'_>,
        b: usize,
        t: usize,
    ) -> Result<()> {
        let mark = arena.mark();
        let rows = b * t;
        let count = rows * SEMANTIC_DIM;
        let norm_buf = arena.alloc_f32(count)?;
        let sub_out = arena.alloc_f32(count)?;
        let cur = arena.alloc_f32(count)?;

        // 1. Macaron FFN1 (0.5 residual)
        rt.ops.layernorm_f32(
            batch,
            h_in,
            Some(self.ffn1_ln_weight.as_slice()),
            Some(self.ffn1_ln_bias.as_slice()),
            norm_buf,
            rows,
            SEMANTIC_DIM,
            SEMANTIC_NORM_EPS,
        );
        self.ffn1
            .encode(rt, batch, arena, norm_buf, sub_out, rows)?;
        rt.ops
            .binary_f32(batch, h_in, sub_out, cur, count, BinaryOp::AddScaled, 0.5);

        // 2. Relative-key self-attention
        rt.ops.layernorm_f32(
            batch,
            cur,
            Some(self.attn_ln_weight.as_slice()),
            Some(self.attn_ln_bias.as_slice()),
            norm_buf,
            rows,
            SEMANTIC_DIM,
            SEMANTIC_NORM_EPS,
        );
        self.self_attn
            .encode(rt, batch, arena, norm_buf, attn_bias, sub_out, b, t)?;
        rt.ops
            .binary_f32(batch, cur, sub_out, cur, count, BinaryOp::Add, 1.0);

        // 3. Causal Conv module
        self.conv_module
            .encode(rt, batch, arena, cur, conv_mask, sub_out, b, t)?;
        rt.ops
            .binary_f32(batch, cur, sub_out, cur, count, BinaryOp::Add, 1.0);

        // 4. Macaron FFN2 (0.5 residual) + Final LayerNorm
        rt.ops.layernorm_f32(
            batch,
            cur,
            Some(self.ffn2_ln_weight.as_slice()),
            Some(self.ffn2_ln_bias.as_slice()),
            norm_buf,
            rows,
            SEMANTIC_DIM,
            SEMANTIC_NORM_EPS,
        );
        self.ffn2
            .encode(rt, batch, arena, norm_buf, sub_out, rows)?;
        rt.ops
            .binary_f32(batch, cur, sub_out, cur, count, BinaryOp::AddScaled, 0.5);

        rt.ops.layernorm_f32(
            batch,
            cur,
            Some(self.final_ln_weight.as_slice()),
            Some(self.final_ln_bias.as_slice()),
            dst,
            rows,
            SEMANTIC_DIM,
            SEMANTIC_NORM_EPS,
        );
        arena.restore(mark);
        Ok(())
    }
}

/// Stage 0 `w2v-bert-2.0` Semantic Encoder (`raw/semantic_model.safetensors`, layers `0..17`)
/// running on native Apple Metal.
#[derive(Debug, Clone)]
pub struct SemanticModel {
    rt: Arc<CoreMetal>,
    feature_projection: FeatureProjection,
    layers: Vec<EncoderLayer>,
    /// Pre-folded `1.0 / _std` (`[1024]`).
    inv_std: Arc<MetalBuffer>,
    /// Pre-folded `-_mean / _std` (`[1024]`).
    neg_mean_div_std: Arc<MetalBuffer>,
}

impl SemanticModel {
    /// Constructs a [`SemanticModel`] from pre-filtered weights.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::WeightLoad`] if any required tensor or buffer is missing or has
    /// an unexpected shape.
    pub fn from_weights(weights: &FilteredWeights) -> Result<Self> {
        let rt = CoreMetal::shared()?;
        let feature_projection = FeatureProjection::from_weights(weights, &rt)?;
        let mut layers = Vec::with_capacity(SEMANTIC_ACTIVE_LAYERS);
        for idx in 0..SEMANTIC_ACTIVE_LAYERS {
            layers.push(EncoderLayer::from_weights(weights, idx, &rt)?);
        }

        let mean_t = weights
            .buffers
            .get("_mean")
            .ok_or_else(|| IndexTtsError::weight_load("_mean", "missing _mean buffer"))?;
        let std_t = weights
            .buffers
            .get("_std")
            .ok_or_else(|| IndexTtsError::weight_load("_std", "missing _std buffer"))?;
        let mean_vals = mean_t.as_f32()?;
        let std_vals = std_t.as_f32()?;
        let mut inv_std = Vec::with_capacity(SEMANTIC_DIM);
        let mut neg_mean_div_std = Vec::with_capacity(SEMANTIC_DIM);
        for c in 0..SEMANTIC_DIM {
            let m = f64::from(mean_vals.get(c).copied().unwrap_or(0.0));
            let s = f64::from(std_vals.get(c).copied().unwrap_or(1.0));
            let inv = 1.0 / s;
            #[allow(clippy::cast_possible_truncation)]
            {
                inv_std.push(inv as f32);
                neg_mean_div_std.push((-m * inv) as f32);
            }
        }

        Ok(Self {
            feature_projection,
            layers,
            inv_std: Arc::new(rt.ctx.buffer_from_slice(&inv_std).map_err(metal_err)?),
            neg_mean_div_std: Arc::new(
                rt.ctx
                    .buffer_from_slice(&neg_mean_div_std)
                    .map_err(metal_err)?,
            ),
            rt,
        })
    }

    /// Loads [`SemanticModel`] weights directly from `raw/semantic_model.safetensors` on disk.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError`] if the file cannot be read or tensors fail validation.
    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self> {
        let weights = SafeTensorsLoader::load_from_path(ModelWeightKind::SemanticModel, path)?;
        Self::from_weights(&weights)
    }

    /// Returns the number of active Conformer encoder layers (`17`).
    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Encodes `[B, T, 160]` `w2v_features` and optional `[B, T]` `attention_mask` (`1` = keep,
    /// `0` = pad) into normalized `[B, T, 1024]` semantic features (`spk_cond_emb`) in one native
    /// Metal `CommandBatch`.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::Validation`] if shapes are invalid or [`IndexTtsError::Mlx`] if
    /// GPU execution fails.
    #[allow(clippy::too_many_lines)]
    pub fn forward(
        &self,
        input_features: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        if input_features.ndim() != 3 {
            return Err(IndexTtsError::validation(
                "input_features",
                format!(
                    "expected 3D tensor [B, T, 160], got {:?}",
                    input_features.shape()
                ),
            ));
        }
        let (b, t, c) = (
            input_features.dim(0),
            input_features.dim(1),
            input_features.dim(2),
        );
        if b == 0 || t == 0 {
            return Err(IndexTtsError::validation(
                "input_features",
                "batch and sequence dimensions must be positive",
            ));
        }
        if c != SEMANTIC_FEAT_DIM {
            return Err(IndexTtsError::validation(
                "input_features",
                format!("expected {SEMANTIC_FEAT_DIM} feature channels, got {c}"),
            ));
        }

        let rows = b * t;
        let (attn_bias_buf, conv_mask_buf) = if let Some(mask) = attention_mask {
            if mask.shape() != [b, t] {
                return Err(IndexTtsError::validation(
                    "attention_mask",
                    format!("expected shape [{b}, {t}], got {:?}", mask.shape()),
                ));
            }
            let raw_mask = mask.to_i32_vec()?;
            let mut bias = Vec::with_capacity(rows);
            let mut cmask = Vec::with_capacity(rows);
            for &m in &raw_mask {
                if m != 0 {
                    bias.push(0.0_f32);
                    cmask.push(1.0_f32);
                } else {
                    bias.push(-1e30_f32);
                    cmask.push(0.0_f32);
                }
            }
            (
                Some(self.rt.ctx.buffer_from_slice(&bias).map_err(metal_err)?),
                Some(self.rt.ctx.buffer_from_slice(&cmask).map_err(metal_err)?),
            )
        } else {
            (None, None)
        };

        let arena_floats = rows * (SEMANTIC_DIM * 14 + SEMANTIC_INTERMEDIATE + SEMANTIC_FEAT_DIM);
        let arena =
            ScratchArena::new(&self.rt.ctx, arena_floats * 4 + 128 * 1024).map_err(metal_err)?;
        let h_a = arena.alloc_f32(rows * SEMANTIC_DIM)?;
        let h_b = arena.alloc_f32(rows * SEMANTIC_DIM)?;
        let out_buf = self
            .rt
            .ctx
            .alloc_buffer(rows * SEMANTIC_DIM * 4)
            .map_err(metal_err)?;

        let batch = self.rt.ctx.begin_batch().map_err(metal_err)?;
        self.feature_projection.encode(
            &self.rt,
            &batch,
            &arena,
            input_features.as_slice(),
            h_a,
            rows,
        )?;
        if let Some(ref cm) = conv_mask_buf {
            self.rt
                .ops
                .broadcast_row_mul_f32(&batch, h_a, cm.as_slice(), h_a, rows, SEMANTIC_DIM);
        }

        let mut cur_is_a = true;
        for layer in &self.layers {
            let (src, dst) = if cur_is_a { (h_a, h_b) } else { (h_b, h_a) };
            layer.encode(
                &self.rt,
                &batch,
                &arena,
                src,
                attn_bias_buf.as_ref().map(MetalBuffer::as_slice),
                conv_mask_buf.as_ref().map(MetalBuffer::as_slice),
                dst,
                b,
                t,
            )?;
            cur_is_a = !cur_is_a;
        }
        let final_h = if cur_is_a { h_a } else { h_b };
        self.rt.ops.eval_batchnorm_f32(
            &batch,
            final_h,
            self.inv_std.as_slice(),
            self.neg_mean_div_std.as_slice(),
            out_buf.as_slice(),
            rows,
            SEMANTIC_DIM,
            false,
        );
        batch.commit_and_wait().map_err(metal_err)?;

        Ok(Tensor::from_f32_buffer(out_buf, vec![b, t, SEMANTIC_DIM]))
    }
}

#[cfg(test)]
mod tests {
    use std::{fs, path::PathBuf};

    use safetensors::SafeTensors;

    use super::*;
    use crate::core::{
        config::DEFAULT_MODEL_REPO, dsp::cosine_similarity_and_max_diff, models::resolve_model_dir,
    };

    #[test]
    fn test_should_match_python_reference_cp06_semantic_model() {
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

        let model_res =
            SemanticModel::load_from_path(model_dir.join("raw/semantic_model.safetensors"));
        assert!(
            model_res.is_ok(),
            "failed to load SemanticModel: {model_res:?}"
        );
        let Ok(model) = model_res else {
            return;
        };
        let Ok(rt) = CoreMetal::shared() else {
            return;
        };

        let (feat_shape, feat_data) = extract_f32(&st, "w2v_input_features");
        let (mask_shape, mask_data) = extract_i32(&st, "w2v_attention_mask");
        let (expected_shape, expected_spk) = extract_f32(&st, "spk_cond_emb");

        let Ok(feat_arr) = Tensor::from_f32_slice(&rt, &feat_data, &feat_shape) else {
            return;
        };
        let Ok(mask_arr) = Tensor::from_i32_slice(&rt, &mask_data, &mask_shape) else {
            return;
        };

        let out_res = model.forward(&feat_arr, Some(&mask_arr));
        assert!(out_res.is_ok(), "SemanticModel forward failed: {out_res:?}");
        let Ok(out) = out_res else {
            return;
        };

        assert_eq!(out.shape(), expected_shape.as_slice());

        let rust_vals = out.to_f32_vec().unwrap_or_default();
        assert_eq!(rust_vals.len(), expected_spk.len());
        let (cos, max_diff) = cosine_similarity_and_max_diff(&rust_vals, &expected_spk);
        let rel_rmse = relative_rmse(&rust_vals, &expected_spk);
        // `golden_ref.safetensors` was generated with MLX on Apple M5 (`MLX_ENABLE_TF32=1`),
        // which truncates FP32 matmul mantissas to 10 bits; native Metal executes exact IEEE-754
        // FP32 (matching `MLX_ENABLE_TF32=0` and CPU FP64 to < 1e-5).
        assert!(
            cos >= 0.999_9,
            "CP-06 spk_cond_emb cosine similarity {cos} < 0.9999"
        );
        assert!(
            rel_rmse < 1e-2,
            "CP-06 spk_cond_emb relative RMSE {rel_rmse} >= 1e-2"
        );
        assert!(
            max_diff < 1e-1,
            "CP-06 spk_cond_emb max_abs_diff {max_diff} >= 1e-1"
        );
    }

    #[test]
    fn test_should_run_relative_key_attention_at_t128() {
        let Ok(rt) = CoreMetal::shared() else {
            return;
        };
        let z_mat = Arc::new(
            rt.ctx
                .alloc_buffer(SEMANTIC_DIM * SEMANTIC_DIM * 4)
                .unwrap_or_else(|_| unreachable!()),
        );
        let z_vec = Arc::new(
            rt.ctx
                .alloc_buffer(SEMANTIC_DIM * 4)
                .unwrap_or_else(|_| unreachable!()),
        );
        let ones_vec = Arc::new(
            rt.ctx
                .buffer_from_slice(&vec![1.0_f32; SEMANTIC_DIM])
                .unwrap_or_else(|_| unreachable!()),
        );
        let dist = Arc::new(
            rt.ctx
                .alloc_buffer(SEMANTIC_DIST_TABLE_SIZE * SEMANTIC_HEAD_DIM * 4)
                .unwrap_or_else(|_| unreachable!()),
        );
        let attn = RelativeKeySelfAttention {
            q_weight: Arc::clone(&z_mat),
            q_bias: Arc::clone(&z_vec),
            k_weight: Arc::clone(&z_mat),
            k_bias: Arc::clone(&z_vec),
            v_weight: Arc::clone(&z_mat),
            v_bias: ones_vec,
            out_weight: z_mat,
            out_bias: z_vec,
            distance_embedding: dist,
        };

        let t = 128_usize;
        let Ok(h) = rt.ctx.alloc_buffer(t * SEMANTIC_DIM * 4) else {
            return;
        };
        let Ok(bias) = rt.ctx.alloc_buffer(t * 4) else {
            return;
        };
        let Ok(out) = rt.ctx.alloc_buffer(t * SEMANTIC_DIM * 4) else {
            return;
        };
        let Ok(arena) = ScratchArena::new(&rt.ctx, t * SEMANTIC_DIM * 8 * 4) else {
            return;
        };
        let Ok(batch) = rt.ctx.begin_batch() else {
            return;
        };
        assert!(
            attn.encode(
                &rt,
                &batch,
                &arena,
                h.as_slice(),
                Some(bias.as_slice()),
                out.as_slice(),
                1,
                t
            )
            .is_ok()
        );
        assert!(batch.commit_and_wait().is_ok());
    }

    #[allow(clippy::cast_possible_truncation)]
    fn relative_rmse(actual: &[f32], expected: &[f32]) -> f32 {
        let mut diff_sq = 0.0_f64;
        let mut ref_sq = 0.0_f64;
        for (&a, &b) in actual.iter().zip(expected.iter()) {
            let d = f64::from(a) - f64::from(b);
            diff_sq += d * d;
            ref_sq += f64::from(b) * f64::from(b);
        }
        if ref_sq <= 0.0 {
            return 0.0;
        }
        (diff_sq.sqrt() / ref_sq.sqrt()) as f32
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

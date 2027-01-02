//! Typed SafeTensors / GGUF weight loaders for [`super::VisionTower`] (`SigLIP2`, `Qwen-NaViT`,
//! `Pixtral-ViT`) and [`super::VisionProjector`] built on [`ModelWeightLoader<B>`] and
//! [`SharedLinearWeight<B>`].
#![forbid(unsafe_code)]

use std::fmt;

use half::bf16;
use tensa_core::{Backend, DeviceBuffer};
use tensa_ops::{LoadTimeQuantBits, SharedLinearWeight};

use super::config::{
    VisionArchitecture, VisionMlpKind, VisionNormKind, VisionProjectorActivation,
    VisionProjectorKind, VisionTowerConfig, integer_sqrt,
};
use crate::{
    error::{ModelKitError, Result},
    weight_loader::ModelWeightLoader,
};

/// Pre-encoded normalization parameters for zero-overhead GPU dispatch via `adaln_modulate_bf16`
/// (LayerNorm or biased RMSNorm) and `rmsnorm_bf16` (bias-free RMSNorm).
pub(crate) struct VisionNormWeights<B: Backend> {
    pub(crate) weight: B::Buffer,
    pub(crate) scale_minus_one: B::Buffer,
    pub(crate) bias: B::Buffer,
    pub(crate) has_bias: bool,
    pub(crate) dim: usize,
    pub(crate) memory_bytes: usize,
}

impl<B: Backend> fmt::Debug for VisionNormWeights<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VisionNormWeights")
            .field("dim", &self.dim)
            .field("has_bias", &self.has_bias)
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
    }
}

/// Linear projection weight paired with an optional BF16 bias vector.
pub(crate) struct VisionLinear<B: Backend> {
    pub(crate) weight: SharedLinearWeight<B>,
    pub(crate) bias: Option<B::Buffer>,
}

impl<B: Backend> fmt::Debug for VisionLinear<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VisionLinear")
            .field("weight", &self.weight)
            .field("has_bias", &self.bias.is_some())
            .finish()
    }
}

impl<B: Backend> VisionLinear<B> {
    pub(crate) fn memory_bytes(&self) -> usize {
        self.weight.memory_bytes() + self.bias.as_ref().map_or(0, DeviceBuffer::len_bytes)
    }
}

/// Feed-forward MLP weights inside a vision transformer block.
#[derive(Debug)]
pub(crate) enum VisionMlpWeights<B: Backend> {
    /// Two-projection GELU MLP (`fc1 -> GELU -> fc2`).
    Gelu {
        fc1: VisionLinear<B>,
        fc2: VisionLinear<B>,
    },
    /// Gated SwiGLU MLP (`silu(gate_proj) * up_proj -> down_proj`).
    SwiGlu {
        gate_proj: VisionLinear<B>,
        up_proj: VisionLinear<B>,
        down_proj: VisionLinear<B>,
    },
}

impl<B: Backend> VisionMlpWeights<B> {
    pub(crate) fn memory_bytes(&self) -> usize {
        match self {
            Self::Gelu { fc1, fc2 } => fc1.memory_bytes() + fc2.memory_bytes(),
            Self::SwiGlu {
                gate_proj,
                up_proj,
                down_proj,
            } => gate_proj.memory_bytes() + up_proj.memory_bytes() + down_proj.memory_bytes(),
        }
    }
}

/// Device-resident weights for a single vision transformer block.
#[derive(Debug)]
pub(crate) struct VisionBlockWeights<B: Backend> {
    pub(crate) norm1: VisionNormWeights<B>,
    pub(crate) q_proj: VisionLinear<B>,
    pub(crate) k_proj: VisionLinear<B>,
    pub(crate) v_proj: VisionLinear<B>,
    pub(crate) o_proj: VisionLinear<B>,
    pub(crate) norm2: VisionNormWeights<B>,
    pub(crate) mlp: VisionMlpWeights<B>,
}

impl<B: Backend> VisionBlockWeights<B> {
    pub(crate) fn memory_bytes(&self) -> usize {
        self.norm1.memory_bytes
            + self.q_proj.memory_bytes()
            + self.k_proj.memory_bytes()
            + self.v_proj.memory_bytes()
            + self.o_proj.memory_bytes()
            + self.norm2.memory_bytes
            + self.mlp.memory_bytes()
    }
}

/// Learned 2D positional embedding table supporting both zero-copy native-size addition and
/// 4-tap bilinear interpolation for arbitrary dynamic resolutions.
pub(crate) struct PosEmbedTable<B: Backend> {
    pub(crate) device_bf16: B::Buffer,
    pub(crate) host_f32: Vec<f32>,
    pub(crate) base_side: usize,
    pub(crate) hidden_size: usize,
}

impl<B: Backend> fmt::Debug for PosEmbedTable<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PosEmbedTable")
            .field("base_side", &self.base_side)
            .field("hidden_size", &self.hidden_size)
            .finish_non_exhaustive()
    }
}

/// Complete device-resident weights for a Vision Transformer tower.
pub(crate) struct VisionTowerWeights<B: Backend> {
    pub(crate) patch_embed: VisionLinear<B>,
    pub(crate) pos_embed: Option<PosEmbedTable<B>>,
    pub(crate) pre_norm: Option<VisionNormWeights<B>>,
    pub(crate) blocks: Vec<VisionBlockWeights<B>>,
    pub(crate) post_norm: Option<VisionNormWeights<B>>,
    pub(crate) memory_bytes: usize,
}

impl<B: Backend> fmt::Debug for VisionTowerWeights<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VisionTowerWeights")
            .field("blocks", &self.blocks.len())
            .field("has_pos_embed", &self.pos_embed.is_some())
            .field("has_pre_norm", &self.pre_norm.is_some())
            .field("has_post_norm", &self.post_norm.is_some())
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
    }
}

/// Complete device-resident weights for a multimodal [`super::VisionProjector`].
#[derive(Debug)]
pub(crate) enum VisionProjectorWeights<B: Backend> {
    Linear {
        proj: VisionLinear<B>,
    },
    Mlp2Layer {
        fc1: VisionLinear<B>,
        fc2: VisionLinear<B>,
        activation: VisionProjectorActivation,
    },
    SpatialMergeMlp {
        norm: Option<VisionNormWeights<B>>,
        norm_kind: VisionNormKind,
        /// `true` when `norm.dim == in_dim * spatial_merge_size^2` (applied after reshape).
        post_shuffle_norm: bool,
        fc1: VisionLinear<B>,
        fc2: VisionLinear<B>,
        spatial_merge_size: usize,
        activation: VisionProjectorActivation,
    },
}

impl<B: Backend> VisionProjectorWeights<B> {
    pub(crate) fn memory_bytes(&self) -> usize {
        match self {
            Self::Linear { proj } => proj.memory_bytes(),
            Self::Mlp2Layer { fc1, fc2, .. } => fc1.memory_bytes() + fc2.memory_bytes(),
            Self::SpatialMergeMlp { norm, fc1, fc2, .. } => {
                norm.as_ref().map_or(0, |n| n.memory_bytes)
                    + fc1.memory_bytes()
                    + fc2.memory_bytes()
            }
        }
    }

    pub(crate) fn in_hidden_size(&self) -> usize {
        match self {
            Self::Linear { proj } => proj.weight.dims().1,
            Self::Mlp2Layer { fc1, .. } => fc1.weight.dims().1,
            Self::SpatialMergeMlp {
                fc1,
                spatial_merge_size,
                ..
            } => fc1.weight.dims().1 / (spatial_merge_size * spatial_merge_size),
        }
    }

    pub(crate) fn out_hidden_size(&self) -> usize {
        match self {
            Self::Linear { proj } => proj.weight.dims().0,
            Self::Mlp2Layer { fc2, .. } | Self::SpatialMergeMlp { fc2, .. } => fc2.weight.dims().0,
        }
    }

    pub(crate) fn mid_hidden_size(&self) -> usize {
        match self {
            Self::Linear { proj } => proj.weight.dims().0,
            Self::Mlp2Layer { fc1, .. } | Self::SpatialMergeMlp { fc1, .. } => fc1.weight.dims().0,
        }
    }
}

impl<B: Backend> VisionTowerWeights<B> {
    /// Loads all vision tower weights from `loader` according to `cfg`.
    pub(crate) fn load(
        loader: &ModelWeightLoader<B>,
        cfg: &VisionTowerConfig,
        default_quant: LoadTimeQuantBits,
    ) -> Result<Self> {
        let pfx = detect_vision_prefix(loader, cfg.architecture);
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let patch_dim = cfg.patch_dim();

        let patch_candidates = match cfg.architecture {
            VisionArchitecture::Siglip2 => vec![
                format!("{pfx}embeddings.patch_embedding"),
                format!("{pfx}patch_embed.proj"),
                format!("{pfx}patch_embedding"),
            ],
            VisionArchitecture::QwenNaViT => vec![
                format!("{pfx}patch_embed.proj"),
                format!("{pfx}patch_embed"),
                format!("{pfx}embeddings.patch_embedding"),
            ],
            VisionArchitecture::PixtralVit => vec![
                format!("{pfx}patch_conv"),
                format!("{pfx}patch_embed.proj"),
                format!("{pfx}embeddings.patch_embedding"),
            ],
        };
        let patch_embed =
            load_patch_embed_linear(loader, &patch_candidates, h, patch_dim, default_quant)?;

        let pos_embed = load_optional_pos_embed(loader, cfg, pfx)?;

        let pre_norm = load_optional_norm(
            loader,
            &[
                format!("{pfx}ln_pre.weight"),
                format!("{pfx}pre_layrnorm.weight"),
                format!("{pfx}pre_layernorm.weight"),
            ],
            &[
                format!("{pfx}ln_pre.bias"),
                format!("{pfx}pre_layrnorm.bias"),
                format!("{pfx}pre_layernorm.bias"),
            ],
            h,
        )?;

        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            blocks.push(load_block(loader, cfg, pfx, l, h, inter, default_quant)?);
        }

        let post_norm = if cfg.use_post_norm {
            Some(load_norm(
                loader,
                &[
                    format!("{pfx}post_layernorm.weight"),
                    format!("{pfx}post_norm.weight"),
                    format!("{pfx}norm.weight"),
                ],
                &[
                    format!("{pfx}post_layernorm.bias"),
                    format!("{pfx}post_norm.bias"),
                    format!("{pfx}norm.bias"),
                ],
                h,
            )?)
        } else {
            load_optional_norm(
                loader,
                &[
                    format!("{pfx}post_layernorm.weight"),
                    format!("{pfx}post_norm.weight"),
                ],
                &[
                    format!("{pfx}post_layernorm.bias"),
                    format!("{pfx}post_norm.bias"),
                ],
                h,
            )?
        };

        let mut memory_bytes = patch_embed.memory_bytes();
        if let Some(ref pe) = pos_embed {
            memory_bytes += pe.device_bf16.len_bytes();
        }
        if let Some(ref pn) = pre_norm {
            memory_bytes += pn.memory_bytes;
        }
        for b in &blocks {
            memory_bytes += b.memory_bytes();
        }
        if let Some(ref pn) = post_norm {
            memory_bytes += pn.memory_bytes;
        }

        Ok(Self {
            patch_embed,
            pos_embed,
            pre_norm,
            blocks,
            post_norm,
            memory_bytes,
        })
    }
}

impl<B: Backend> VisionProjectorWeights<B> {
    /// Loads projector weights from `loader` for the requested [`VisionProjectorKind`],
    /// `in_hidden_size` (vision hidden dim), and `out_hidden_size` (LLM hidden dim).
    pub(crate) fn load(
        loader: &ModelWeightLoader<B>,
        kind: VisionProjectorKind,
        norm_kind: VisionNormKind,
        in_hidden_size: usize,
        out_hidden_size: usize,
        default_quant: LoadTimeQuantBits,
    ) -> Result<Self> {
        let pfx = detect_projector_prefix(loader);
        match kind {
            VisionProjectorKind::Linear => {
                let proj = load_linear_with_bias(
                    loader,
                    &[
                        format!("{pfx}linear"),
                        format!("{pfx}proj"),
                        format!("{pfx}linear_1"),
                        format!("{pfx}0"),
                    ],
                    out_hidden_size,
                    in_hidden_size,
                    default_quant,
                )?;
                Ok(Self::Linear { proj })
            }
            VisionProjectorKind::Mlp2Layer { activation } => {
                let fc1_candidates = [
                    format!("{pfx}linear_1"),
                    format!("{pfx}linear_fc1"),
                    format!("{pfx}fc1"),
                    format!("{pfx}mlp.0"),
                    format!("{pfx}0"),
                ];
                let fc1_prefix = resolve_linear_prefix(loader, &fc1_candidates)?;
                let fc1_shape = loader
                    .tensor_shape(&format!("{fc1_prefix}.weight"))
                    .ok_or_else(|| ModelKitError::MissingTensor {
                        name: format!("{fc1_prefix}.weight"),
                    })?;
                let mid_dim = fc1_shape.first().copied().unwrap_or(out_hidden_size);
                let fc1 = load_linear_with_bias(
                    loader,
                    &[fc1_prefix],
                    mid_dim,
                    in_hidden_size,
                    default_quant,
                )?;
                let fc2 = load_linear_with_bias(
                    loader,
                    &[
                        format!("{pfx}linear_2"),
                        format!("{pfx}linear_fc2"),
                        format!("{pfx}fc2"),
                        format!("{pfx}mlp.2"),
                        format!("{pfx}2"),
                    ],
                    out_hidden_size,
                    mid_dim,
                    default_quant,
                )?;
                Ok(Self::Mlp2Layer {
                    fc1,
                    fc2,
                    activation,
                })
            }
            VisionProjectorKind::SpatialMergeMlp {
                spatial_merge_size,
                activation,
            } => {
                if spatial_merge_size == 0 {
                    return Err(ModelKitError::InvalidConfig(
                        "spatial_merge_size must be >= 1".to_owned(),
                    ));
                }
                let merged_in = in_hidden_size
                    .checked_mul(spatial_merge_size)
                    .and_then(|v| v.checked_mul(spatial_merge_size))
                    .ok_or_else(|| {
                        ModelKitError::InvalidConfig("spatial merge dim overflow".to_owned())
                    })?;

                let norm_w_cands = [format!("{pfx}ln_q.weight"), format!("{pfx}norm.weight")];
                let norm_b_cands = [format!("{pfx}ln_q.bias"), format!("{pfx}norm.bias")];
                let mut post_shuffle_norm = false;
                let norm = if let Some(found_w) =
                    norm_w_cands.iter().find(|c| loader.contains(c.as_str()))
                {
                    let shape = loader.tensor_shape(found_w).unwrap_or_default();
                    let dim = shape.first().copied().unwrap_or(in_hidden_size);
                    if dim == merged_in {
                        post_shuffle_norm = true;
                    } else if dim != in_hidden_size {
                        return Err(ModelKitError::ShapeMismatch {
                            name: found_w.clone(),
                            expected: vec![in_hidden_size],
                            actual: shape,
                        });
                    }
                    Some(load_norm(loader, &norm_w_cands, &norm_b_cands, dim)?)
                } else {
                    None
                };

                let fc1_candidates = [
                    format!("{pfx}mlp.0"),
                    format!("{pfx}linear_fc1"),
                    format!("{pfx}fc1"),
                    format!("{pfx}linear_1"),
                ];
                let fc1_prefix = resolve_linear_prefix(loader, &fc1_candidates)?;
                let fc1_shape = loader
                    .tensor_shape(&format!("{fc1_prefix}.weight"))
                    .ok_or_else(|| ModelKitError::MissingTensor {
                        name: format!("{fc1_prefix}.weight"),
                    })?;
                let mid_dim = fc1_shape.first().copied().unwrap_or(merged_in);
                let fc1 = load_linear_with_bias(
                    loader,
                    &[fc1_prefix],
                    mid_dim,
                    merged_in,
                    default_quant,
                )?;
                let fc2 = load_linear_with_bias(
                    loader,
                    &[
                        format!("{pfx}mlp.2"),
                        format!("{pfx}linear_fc2"),
                        format!("{pfx}fc2"),
                        format!("{pfx}linear_2"),
                    ],
                    out_hidden_size,
                    mid_dim,
                    default_quant,
                )?;
                Ok(Self::SpatialMergeMlp {
                    norm,
                    norm_kind,
                    post_shuffle_norm,
                    fc1,
                    fc2,
                    spatial_merge_size,
                    activation,
                })
            }
        }
    }
}

fn detect_vision_prefix<B: Backend>(
    loader: &ModelWeightLoader<B>,
    arch: VisionArchitecture,
) -> &'static str {
    let candidates: &[&str] = match arch {
        VisionArchitecture::Siglip2 => &[
            "vision_model.",
            "vision_tower.vision_model.",
            "model.vision_tower.vision_model.",
            "",
        ],
        VisionArchitecture::QwenNaViT => &["visual.", "model.visual.", "vision_tower.", ""],
        VisionArchitecture::PixtralVit => &[
            "vision_tower.",
            "model.vision_tower.",
            "vision_encoder.",
            "",
        ],
    };
    let probes: &[&str] = match arch {
        VisionArchitecture::Siglip2 => &[
            "embeddings.patch_embedding.weight",
            "patch_embed.proj.weight",
        ],
        VisionArchitecture::QwenNaViT => &["patch_embed.proj.weight", "patch_embed.weight"],
        VisionArchitecture::PixtralVit => &["patch_conv.weight", "patch_embed.proj.weight"],
    };
    for &pfx in candidates {
        for &probe in probes {
            if loader.contains(&format!("{pfx}{probe}")) {
                return pfx;
            }
        }
    }
    ""
}

fn detect_projector_prefix<B: Backend>(loader: &ModelWeightLoader<B>) -> &'static str {
    let prefixes = [
        "visual.merger.",
        "model.visual.merger.",
        "vision_tower.merger.",
        "multi_modal_projector.",
        "model.multi_modal_projector.",
        "mm_projector.",
        "projector.",
        "merger.",
        "",
    ];
    let probes = [
        "mlp.0.weight",
        "linear_fc1.weight",
        "linear_1.weight",
        "fc1.weight",
        "linear.weight",
        "proj.weight",
        "0.weight",
    ];
    for &pfx in &prefixes {
        for &probe in &probes {
            if loader.contains(&format!("{pfx}{probe}")) {
                return pfx;
            }
        }
    }
    ""
}

fn load_patch_embed_linear<B: Backend>(
    loader: &ModelWeightLoader<B>,
    candidates: &[String],
    out_dim: usize,
    patch_dim: usize,
    default_quant: LoadTimeQuantBits,
) -> Result<VisionLinear<B>> {
    for p in candidates {
        let w_key = format!("{p}.weight");
        if loader.contains(&w_key) {
            let shape =
                loader
                    .tensor_shape(&w_key)
                    .ok_or_else(|| ModelKitError::MissingTensor {
                        name: w_key.clone(),
                    })?;
            let total_elems: usize = shape
                .iter()
                .try_fold(1_usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| ModelKitError::InvalidConfig("patch_embed shape overflow".into()))?;
            let expected = out_dim.saturating_mul(patch_dim);
            if shape.first().copied() != Some(out_dim) || total_elems != expected {
                return Err(ModelKitError::ShapeMismatch {
                    name: w_key,
                    expected: vec![out_dim, patch_dim],
                    actual: shape,
                });
            }
            let raw_bf16 = loader.load_bf16_bytes(&w_key, expected)?;
            let weight = SharedLinearWeight::from_bf16_bytes(
                loader.dev().as_ref(),
                &raw_bf16,
                out_dim,
                patch_dim,
                default_quant,
                true,
            )?;
            let b_key = format!("{p}.bias");
            let bias = loader.load_optional_bias_bf16(&b_key, out_dim)?;
            return Ok(VisionLinear { weight, bias });
        }
    }
    let first = candidates.first().map_or_else(
        || "patch_embed.weight".to_owned(),
        |s| format!("{s}.weight"),
    );
    Err(ModelKitError::MissingTensor { name: first })
}

fn load_optional_pos_embed<B: Backend>(
    loader: &ModelWeightLoader<B>,
    cfg: &VisionTowerConfig,
    pfx: &str,
) -> Result<Option<PosEmbedTable<B>>> {
    let candidates = [
        format!("{pfx}embeddings.position_embedding.weight"),
        format!("{pfx}pos_embed.weight"),
        format!("{pfx}position_embedding.weight"),
    ];
    let Some(found) = candidates.iter().find(|c| loader.contains(c.as_str())) else {
        if cfg.architecture == VisionArchitecture::Siglip2 && cfg.num_position_embeddings.is_some()
        {
            return Err(ModelKitError::MissingTensor {
                name: candidates[0].clone(),
            });
        }
        return Ok(None);
    };
    let shape = loader
        .tensor_shape(found)
        .ok_or_else(|| ModelKitError::MissingTensor {
            name: found.clone(),
        })?;
    if shape.len() != 2 || shape[1] != cfg.hidden_size {
        return Err(ModelKitError::ShapeMismatch {
            name: found.clone(),
            expected: vec![cfg.num_position_embeddings.unwrap_or(0), cfg.hidden_size],
            actual: shape,
        });
    }
    let num_pos = shape[0];
    let base_side = integer_sqrt(num_pos).ok_or_else(|| {
        ModelKitError::InvalidConfig(format!(
            "position embedding `{found}` rows ({num_pos}) must be a perfect square"
        ))
    })?;
    let host_f32 = loader.load_f32_auto(found, &[num_pos, cfg.hidden_size])?;
    let bits: Vec<u16> = host_f32
        .iter()
        .map(|&v| bf16::from_f32(v).to_bits())
        .collect();
    let device_bf16 = loader.dev().device_buffer_from_slice(&bits)?;
    Ok(Some(PosEmbedTable {
        device_bf16,
        host_f32,
        base_side,
        hidden_size: cfg.hidden_size,
    }))
}

fn load_block<B: Backend>(
    loader: &ModelWeightLoader<B>,
    cfg: &VisionTowerConfig,
    pfx: &str,
    layer_idx: usize,
    h: usize,
    inter: usize,
    default_quant: LoadTimeQuantBits,
) -> Result<VisionBlockWeights<B>> {
    let bp = match cfg.architecture {
        VisionArchitecture::Siglip2 => format!("{pfx}encoder.layers.{layer_idx}"),
        VisionArchitecture::QwenNaViT => format!("{pfx}blocks.{layer_idx}"),
        VisionArchitecture::PixtralVit => format!("{pfx}transformer.layers.{layer_idx}"),
    };

    let norm1 = load_norm(
        loader,
        &[
            format!("{bp}.layer_norm1.weight"),
            format!("{bp}.norm1.weight"),
            format!("{bp}.attention_norm.weight"),
        ],
        &[
            format!("{bp}.layer_norm1.bias"),
            format!("{bp}.norm1.bias"),
            format!("{bp}.attention_norm.bias"),
        ],
        h,
    )?;

    let (q_proj, k_proj, v_proj) = load_qkv(loader, &bp, h, default_quant)?;

    let o_proj = load_linear_with_bias(
        loader,
        &[
            format!("{bp}.self_attn.out_proj"),
            format!("{bp}.attn.proj"),
            format!("{bp}.attention.o_proj"),
            format!("{bp}.self_attn.o_proj"),
        ],
        h,
        h,
        default_quant,
    )?;

    let norm2 = load_norm(
        loader,
        &[
            format!("{bp}.layer_norm2.weight"),
            format!("{bp}.norm2.weight"),
            format!("{bp}.ffn_norm.weight"),
        ],
        &[
            format!("{bp}.layer_norm2.bias"),
            format!("{bp}.norm2.bias"),
            format!("{bp}.ffn_norm.bias"),
        ],
        h,
    )?;

    let mlp = match cfg.mlp {
        VisionMlpKind::Gelu => {
            let fc1 = load_linear_with_bias(
                loader,
                &[format!("{bp}.mlp.fc1"), format!("{bp}.mlp.linear_fc1")],
                inter,
                h,
                default_quant,
            )?;
            let fc2 = load_linear_with_bias(
                loader,
                &[format!("{bp}.mlp.fc2"), format!("{bp}.mlp.linear_fc2")],
                h,
                inter,
                default_quant,
            )?;
            VisionMlpWeights::Gelu { fc1, fc2 }
        }
        VisionMlpKind::SwiGlu => {
            let gate_proj = load_linear_with_bias(
                loader,
                &[
                    format!("{bp}.mlp.gate_proj"),
                    format!("{bp}.feed_forward.gate_proj"),
                ],
                inter,
                h,
                default_quant,
            )?;
            let up_proj = load_linear_with_bias(
                loader,
                &[
                    format!("{bp}.mlp.up_proj"),
                    format!("{bp}.feed_forward.up_proj"),
                ],
                inter,
                h,
                default_quant,
            )?;
            let down_proj = load_linear_with_bias(
                loader,
                &[
                    format!("{bp}.mlp.down_proj"),
                    format!("{bp}.feed_forward.down_proj"),
                ],
                h,
                inter,
                default_quant,
            )?;
            VisionMlpWeights::SwiGlu {
                gate_proj,
                up_proj,
                down_proj,
            }
        }
    };

    Ok(VisionBlockWeights {
        norm1,
        q_proj,
        k_proj,
        v_proj,
        o_proj,
        norm2,
        mlp,
    })
}

fn load_qkv<B: Backend>(
    loader: &ModelWeightLoader<B>,
    bp: &str,
    h: usize,
    default_quant: LoadTimeQuantBits,
) -> Result<(VisionLinear<B>, VisionLinear<B>, VisionLinear<B>)> {
    let fused_candidates = [
        format!("{bp}.attn.qkv"),
        format!("{bp}.self_attn.qkv"),
        format!("{bp}.attention.qkv"),
    ];
    for fp in &fused_candidates {
        if loader.contains(&format!("{fp}.weight")) {
            let mut parts = split_linear_rows(loader, fp, &[h, h, h], h, default_quant)?;
            let v = parts.pop().ok_or_else(|| {
                ModelKitError::InvalidInput("missing V slice from fused QKV".into())
            })?;
            let k = parts.pop().ok_or_else(|| {
                ModelKitError::InvalidInput("missing K slice from fused QKV".into())
            })?;
            let q = parts.pop().ok_or_else(|| {
                ModelKitError::InvalidInput("missing Q slice from fused QKV".into())
            })?;
            return Ok((q, k, v));
        }
    }
    let q = load_linear_with_bias(
        loader,
        &[
            format!("{bp}.self_attn.q_proj"),
            format!("{bp}.attention.q_proj"),
            format!("{bp}.attn.q_proj"),
        ],
        h,
        h,
        default_quant,
    )?;
    let k = load_linear_with_bias(
        loader,
        &[
            format!("{bp}.self_attn.k_proj"),
            format!("{bp}.attention.k_proj"),
            format!("{bp}.attn.k_proj"),
        ],
        h,
        h,
        default_quant,
    )?;
    let v = load_linear_with_bias(
        loader,
        &[
            format!("{bp}.self_attn.v_proj"),
            format!("{bp}.attention.v_proj"),
            format!("{bp}.attn.v_proj"),
        ],
        h,
        h,
        default_quant,
    )?;
    Ok((q, k, v))
}

fn load_optional_norm<B: Backend>(
    loader: &ModelWeightLoader<B>,
    weight_candidates: &[String],
    bias_candidates: &[String],
    dim: usize,
) -> Result<Option<VisionNormWeights<B>>> {
    if weight_candidates.iter().any(|c| loader.contains(c)) {
        Ok(Some(load_norm(
            loader,
            weight_candidates,
            bias_candidates,
            dim,
        )?))
    } else {
        Ok(None)
    }
}

fn load_norm<B: Backend>(
    loader: &ModelWeightLoader<B>,
    weight_candidates: &[String],
    bias_candidates: &[String],
    dim: usize,
) -> Result<VisionNormWeights<B>> {
    let w_refs: Vec<&str> = weight_candidates.iter().map(String::as_str).collect();
    let w_name = loader.resolve_candidate(&w_refs)?;
    let w_f32 = loader.load_f32_auto(w_name, &[dim])?;

    let mut b_f32 = vec![0.0_f32; dim];
    let mut has_bias = false;
    for cand in bias_candidates {
        if loader.contains(cand) {
            b_f32 = loader.load_f32_auto(cand, &[dim])?;
            has_bias = true;
            break;
        }
    }

    let dev = loader.dev().as_ref();
    let w_bits: Vec<u16> = w_f32.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
    let scale_bits: Vec<u16> = w_f32
        .iter()
        .map(|&v| bf16::from_f32(v - 1.0).to_bits())
        .collect();
    let bias_bits: Vec<u16> = b_f32.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();

    let weight = dev.device_buffer_from_slice(&w_bits)?;
    let scale_minus_one = dev.device_buffer_from_slice(&scale_bits)?;
    let bias = dev.device_buffer_from_slice(&bias_bits)?;
    let memory_bytes = weight.len_bytes() + scale_minus_one.len_bytes() + bias.len_bytes();
    Ok(VisionNormWeights {
        weight,
        scale_minus_one,
        bias,
        has_bias,
        dim,
        memory_bytes,
    })
}

fn resolve_linear_prefix<B: Backend>(
    loader: &ModelWeightLoader<B>,
    candidates: &[String],
) -> Result<String> {
    for p in candidates {
        if loader.contains(&format!("{p}.weight"))
            || loader.contains(&format!("{p}.qweight"))
            || loader.contains(p)
        {
            return Ok(p.clone());
        }
    }
    let first = candidates
        .first()
        .map_or_else(|| "<empty>.weight".to_owned(), |s| format!("{s}.weight"));
    Err(ModelKitError::MissingTensor { name: first })
}

fn load_linear_with_bias<B: Backend>(
    loader: &ModelWeightLoader<B>,
    prefix_candidates: &[String],
    out_dim: usize,
    in_dim: usize,
    default_quant: LoadTimeQuantBits,
) -> Result<VisionLinear<B>> {
    for p in prefix_candidates {
        let w_key = format!("{p}.weight");
        let qw_key = format!("{p}.qweight");
        if loader.contains(&w_key) || loader.contains(&qw_key) || loader.contains(p) {
            let weight =
                loader.load_unified_linear(p, out_dim, in_dim, Some(default_quant), None)?;
            let b_key = format!("{p}.bias");
            let bias = loader.load_optional_bias_bf16(&b_key, out_dim)?;
            return Ok(VisionLinear { weight, bias });
        }
    }
    let first = prefix_candidates
        .first()
        .map_or_else(|| "<empty>.weight".to_owned(), |s| format!("{s}.weight"));
    Err(ModelKitError::MissingTensor { name: first })
}

/// Auto-detects the multimodal projector kind present in `loader` for a VLM checkpoint.
pub(crate) fn detect_projector_kind_from_loader<B: Backend>(
    loader: &ModelWeightLoader<B>,
    cfg: &VisionTowerConfig,
) -> VisionProjectorKind {
    let pfx = detect_projector_prefix(loader);
    let has = |suffix: &str| {
        loader.contains(&format!("{pfx}{suffix}.weight"))
            || loader.contains(&format!("{pfx}{suffix}.qweight"))
    };
    if cfg.spatial_merge_size > 1
        && (has("mlp.0") || has("linear_fc1") || has("fc1") || has("linear_1"))
    {
        return VisionProjectorKind::SpatialMergeMlp {
            spatial_merge_size: cfg.spatial_merge_size,
            activation: VisionProjectorActivation::Gelu,
        };
    }
    if (has("linear_1") || has("linear_fc1") || has("fc1") || has("mlp.0") || has("0"))
        && (has("linear_2") || has("linear_fc2") || has("fc2") || has("mlp.2") || has("2"))
    {
        return cfg
            .projector_kind
            .unwrap_or(VisionProjectorKind::Mlp2Layer {
                activation: VisionProjectorActivation::Gelu,
            });
    }
    if has("linear") || has("proj") || has("linear_1") || has("0") {
        return VisionProjectorKind::Linear;
    }
    cfg.projector_kind
        .unwrap_or(VisionProjectorKind::Mlp2Layer {
            activation: VisionProjectorActivation::Gelu,
        })
}

fn split_linear_rows<B: Backend>(
    loader: &ModelWeightLoader<B>,
    fused_prefix: &str,
    slices: &[usize],
    in_dim: usize,
    default_quant: LoadTimeQuantBits,
) -> Result<Vec<VisionLinear<B>>> {
    let total_out: usize = slices.iter().copied().sum();
    let w_key = format!("{fused_prefix}.weight");
    let raw_bytes = loader.load_bf16_bytes(&w_key, total_out.saturating_mul(in_dim))?;
    let b_key = format!("{fused_prefix}.bias");
    let bias_bytes = if loader.contains(&b_key) {
        Some(loader.load_bf16_bytes(&b_key, total_out)?)
    } else {
        None
    };

    let dev = loader.dev().as_ref();
    let row_bytes = in_dim.saturating_mul(2);
    let mut row_off = 0_usize;
    let mut out = Vec::with_capacity(slices.len());
    for &rows in slices {
        let byte_start = row_off.saturating_mul(row_bytes);
        let byte_end = byte_start.saturating_add(rows.saturating_mul(row_bytes));
        let slice_bytes = raw_bytes.get(byte_start..byte_end).ok_or_else(|| {
            ModelKitError::InvalidInput(format!("fused weight `{w_key}` row slice out of bounds"))
        })?;
        let weight = SharedLinearWeight::from_bf16_bytes(
            dev,
            slice_bytes,
            rows,
            in_dim,
            default_quant,
            true,
        )?;
        let bias = if let Some(ref bb) = bias_bytes {
            let b_start = row_off.saturating_mul(2);
            let b_end = b_start.saturating_add(rows.saturating_mul(2));
            let b_slice = bb.get(b_start..b_end).ok_or_else(|| {
                ModelKitError::InvalidInput(format!("fused bias `{b_key}` row slice out of bounds"))
            })?;
            Some(dev.device_buffer_from_slice(b_slice)?)
        } else {
            None
        };
        out.push(VisionLinear { weight, bias });
        row_off = row_off.saturating_add(rows);
    }
    Ok(out)
}

//! Reusable Diffusion Transformer (DiT) architectural configuration, in-process text
//! conditioning traits, and 2D/3D joint text+visual rotary position grid builders
//! (`clade:RFC-176`, `clade:DES-603`).
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use tensa_core::{Backend, DeviceBuffer};

use crate::error::{ModelKitError, Result};

/// Architectural specification for a Diffusion Transformer (DiT / MM-DiT) backbone such as
/// `FLUX.2`, `Z-Image-Turbo`, `Qwen-Image`, `SD3.5`, `Wan`, or `LTX`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiTConfig {
    /// Model hidden dimension (`num_heads * head_dim`).
    pub hidden_size: usize,
    /// Number of attention heads per DiT block.
    pub num_heads: usize,
    /// Per-head dimension (even for RoPE).
    pub head_dim: usize,
    /// Number of dual-stream / joint MM-DiT blocks (or main DiT blocks).
    pub num_layers: usize,
    /// Number of single-stream DiT blocks following dual-stream blocks (`0` for uniform DiTs).
    pub num_single_layers: usize,
    /// Spatial patch size `p` applied to latent grids (`p x p`).
    pub patch_size: usize,
    /// Input latent channel count (e.g. `16` for FLUX / SD3.5 / Wan VAE latents).
    pub in_channels: usize,
    /// Output latent channel count (typically equal to `in_channels`).
    pub out_channels: usize,
    /// Per-axis rotary pair counts `[d0, d1, d2]` for `(t, h, w)` passed directly to
    /// [`tensa_ops::SharedDiffusionOps::rope_nd_bf16`] (`2 * (d0 + d1 + d2) <= head_dim`).
    pub axis_dims: [u32; 3],
    /// RoPE base frequency (`theta > 0`, e.g. `10_000.0`).
    pub rope_theta: f32,
    /// Whether AdaLN pre-normalization uses RMSNorm (`true`, e.g. `Z-Image-Turbo`) or affine-free
    /// LayerNorm (`false`, e.g. `FLUX` / `SD3.5` / `Wan`).
    pub use_rmsnorm: bool,
    /// Whether guidance scale is injected as a learned conditioning embedding (`true` for
    /// guidance-distilled `FLUX.1-dev` / `FLUX.2`).
    pub guidance_embed: bool,
}

impl DiTConfig {
    /// Validates all DiT architectural invariants.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] on invalid dimensions, head geometry mismatch,
    /// rotary axis overflow, or non-positive `rope_theta`.
    pub fn validate(&self) -> Result<()> {
        if self.hidden_size == 0
            || self.num_heads == 0
            || self.head_dim == 0
            || self.patch_size == 0
            || self.in_channels == 0
            || self.out_channels == 0
        {
            return Err(ModelKitError::InvalidConfig(
                "hidden_size, num_heads, head_dim, patch_size, in_channels, and out_channels must \
                 all be > 0"
                    .to_owned(),
            ));
        }
        let total_layers = self
            .num_layers
            .checked_add(self.num_single_layers)
            .ok_or_else(|| {
                ModelKitError::InvalidConfig("num_layers + num_single_layers overflow".to_owned())
            })?;
        if total_layers == 0 {
            return Err(ModelKitError::InvalidConfig(
                "num_layers + num_single_layers must be >= 1".to_owned(),
            ));
        }
        if !self.head_dim.is_multiple_of(2) {
            return Err(ModelKitError::InvalidConfig(format!(
                "head_dim ({}) must be even for RoPE",
                self.head_dim
            )));
        }
        let expected_hidden = self.num_heads.checked_mul(self.head_dim).ok_or_else(|| {
            ModelKitError::InvalidConfig("num_heads * head_dim overflow".to_owned())
        })?;
        if expected_hidden != self.hidden_size {
            return Err(ModelKitError::InvalidConfig(format!(
                "hidden_size ({}) must equal num_heads ({}) * head_dim ({}) = {expected_hidden}",
                self.hidden_size, self.num_heads, self.head_dim
            )));
        }
        let pair_sum = u64::from(self.axis_dims[0])
            .checked_add(u64::from(self.axis_dims[1]))
            .and_then(|s| s.checked_add(u64::from(self.axis_dims[2])))
            .ok_or_else(|| ModelKitError::InvalidConfig("axis_dims sum overflow".to_owned()))?;
        if pair_sum == 0 {
            return Err(ModelKitError::InvalidConfig(
                "axis_dims must allocate at least one rotary pair".to_owned(),
            ));
        }
        let rot_channels = pair_sum.checked_mul(2).ok_or_else(|| {
            ModelKitError::InvalidConfig("axis_dims rotary channel count overflow".to_owned())
        })?;
        if rot_channels > self.head_dim as u64 {
            return Err(ModelKitError::InvalidConfig(format!(
                "2 * sum(axis_dims) ({rot_channels}) exceeds head_dim ({})",
                self.head_dim
            )));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(ModelKitError::InvalidConfig(format!(
                "rope_theta must be finite and > 0, got {}",
                self.rope_theta
            )));
        }
        Ok(())
    }

    /// Total number of transformer blocks (`num_layers + num_single_layers`).
    #[must_use]
    pub const fn total_layers(&self) -> usize {
        self.num_layers.saturating_add(self.num_single_layers)
    }

    /// Flattened input patch vector width (`in_channels * patch_size * patch_size`).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] on arithmetic overflow.
    pub fn patch_in_dim(&self) -> Result<usize> {
        self.in_channels
            .checked_mul(self.patch_size)
            .and_then(|v| v.checked_mul(self.patch_size))
            .ok_or_else(|| {
                ModelKitError::InvalidConfig("patch_in_dim arithmetic overflow".to_owned())
            })
    }

    /// Flattened output patch vector width (`out_channels * patch_size * patch_size`).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] on arithmetic overflow.
    pub fn patch_out_dim(&self) -> Result<usize> {
        self.out_channels
            .checked_mul(self.patch_size)
            .and_then(|v| v.checked_mul(self.patch_size))
            .ok_or_else(|| {
                ModelKitError::InvalidConfig("patch_out_dim arithmetic overflow".to_owned())
            })
    }
}

/// Device-resident text/prompt conditioning tensors produced by an [`InProcessConditioner`].
#[derive(Debug)]
pub struct ConditioningEmbeddings<B: Backend> {
    /// Per-token hidden states `[seq_len, text_dim]` resident on device `B`.
    pub token_embeddings: B::Buffer,
    /// Sequence length of `token_embeddings`.
    pub seq_len: usize,
    /// Feature width of `token_embeddings`.
    pub text_dim: usize,
    /// Optional pooled conditioning vector `[pooled_dim]` (e.g. CLIP-L / pooled text projection
    /// added to the timestep AdaLN embedding).
    pub pooled_embedding: Option<B::Buffer>,
    /// Feature width of `pooled_embedding` (`0` when `pooled_embedding` is `None`).
    pub pooled_dim: usize,
}

impl<B: Backend> ConditioningEmbeddings<B> {
    /// Constructs validated [`ConditioningEmbeddings`] verifying that device buffer byte sizes
    /// cover `seq_len * text_dim * elem_bytes` (and `pooled_dim * elem_bytes` when present).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] on zero dimensions, arithmetic overflow, or
    /// undersized buffers.
    pub fn new(
        token_embeddings: B::Buffer,
        seq_len: usize,
        text_dim: usize,
        pooled_embedding: Option<B::Buffer>,
        pooled_dim: usize,
        elem_bytes: usize,
    ) -> Result<Self> {
        if seq_len == 0 || text_dim == 0 || elem_bytes == 0 {
            return Err(ModelKitError::InvalidInput(
                "seq_len, text_dim, and elem_bytes must be > 0".to_owned(),
            ));
        }
        let req_tok = seq_len
            .checked_mul(text_dim)
            .and_then(|v| v.checked_mul(elem_bytes))
            .ok_or_else(|| {
                ModelKitError::InvalidInput("token_embeddings byte size overflow".to_owned())
            })?;
        if token_embeddings.len_bytes() < req_tok {
            return Err(ModelKitError::InvalidInput(format!(
                "token_embeddings buffer too small: {} < required {req_tok} bytes",
                token_embeddings.len_bytes()
            )));
        }
        match &pooled_embedding {
            Some(buf) => {
                if pooled_dim == 0 {
                    return Err(ModelKitError::InvalidInput(
                        "pooled_dim must be > 0 when pooled_embedding is Some".to_owned(),
                    ));
                }
                let req_pool = pooled_dim.checked_mul(elem_bytes).ok_or_else(|| {
                    ModelKitError::InvalidInput("pooled_embedding byte size overflow".to_owned())
                })?;
                if buf.len_bytes() < req_pool {
                    return Err(ModelKitError::InvalidInput(format!(
                        "pooled_embedding buffer too small: {} < required {req_pool} bytes",
                        buf.len_bytes()
                    )));
                }
            }
            None => {
                if pooled_dim != 0 {
                    return Err(ModelKitError::InvalidInput(
                        "pooled_dim must be 0 when pooled_embedding is None".to_owned(),
                    ));
                }
            }
        }
        Ok(Self {
            token_embeddings,
            seq_len,
            text_dim,
            pooled_embedding,
            pooled_dim,
        })
    }
}

/// Backend-generic in-process prompt encoder for zero-Python DiT inference pipelines
/// (e.g. `Qwen3`, `Gemma`, `T5`, `CLIP`).
pub trait InProcessConditioner<B: Backend>: Send + Sync {
    /// Encodes a prompt string into device-resident [`ConditioningEmbeddings<B>`].
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] on tokenization, backend dispatch, or validation failure.
    fn encode_prompt(&self, prompt: &str) -> Result<ConditioningEmbeddings<B>>;

    /// Encodes a `(prompt, negative_prompt)` pair for two-pass Classifier-Free Guidance.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::encode_prompt`].
    fn encode_prompt_pair(
        &self,
        prompt: &str,
        negative_prompt: Option<&str>,
    ) -> Result<(ConditioningEmbeddings<B>, ConditioningEmbeddings<B>)> {
        let cond = self.encode_prompt(prompt)?;
        let uncond = self.encode_prompt(negative_prompt.unwrap_or(""))?;
        Ok((cond, uncond))
    }
}

/// Checked builder for 3D joint text+video rotary coordinates `[t, h, w]`.
///
/// Places `text_len` text tokens at `[0, 0, 0]`, followed by `grid_t * grid_h * grid_w` visual
/// patch tokens in `(t, h, w)` row-major order (`t in 0..grid_t`, `h in 0..grid_h`,
/// `w in 0..grid_w`), matching FLUX / SD3.5 / Wan / Qwen-Image DiT joint attention grids.
///
/// # Errors
///
/// Returns [`ModelKitError::InvalidInput`] if total token count overflows `usize` or any grid
/// coordinate exceeds `i32::MAX`.
pub fn try_build_3d_video_positions(
    grid_t: usize,
    grid_h: usize,
    grid_w: usize,
    text_len: usize,
) -> Result<Vec<[i32; 3]>> {
    let t_max = i32::try_from(grid_t)
        .map_err(|_| ModelKitError::InvalidInput(format!("grid_t ({grid_t}) exceeds i32::MAX")))?;
    let h_max = i32::try_from(grid_h)
        .map_err(|_| ModelKitError::InvalidInput(format!("grid_h ({grid_h}) exceeds i32::MAX")))?;
    let w_max = i32::try_from(grid_w)
        .map_err(|_| ModelKitError::InvalidInput(format!("grid_w ({grid_w}) exceeds i32::MAX")))?;

    let visual_len = grid_t
        .checked_mul(grid_h)
        .and_then(|v| v.checked_mul(grid_w))
        .ok_or_else(|| {
            ModelKitError::InvalidInput("grid_t * grid_h * grid_w overflow".to_owned())
        })?;
    let total_len = text_len
        .checked_add(visual_len)
        .ok_or_else(|| ModelKitError::InvalidInput("text_len + visual_len overflow".to_owned()))?;

    let mut pos = Vec::with_capacity(total_len);
    pos.resize(text_len, [0_i32, 0, 0]);
    for t in 0..t_max {
        for h in 0..h_max {
            for w in 0..w_max {
                pos.push([t, h, w]);
            }
        }
    }
    Ok(pos)
}

/// Checked builder for 2D joint text+image rotary coordinates `[0, h, w]`.
///
/// Equivalent to [`try_build_3d_video_positions`]`(1, grid_h, grid_w, text_len)` (returning
/// `text_len` `[0, 0, 0]` text prefix entries when `grid_h == 0 || grid_w == 0`).
///
/// # Errors
///
/// Returns [`ModelKitError::InvalidInput`] on coordinate or token-count overflow.
pub fn try_build_2d_patch_positions(
    grid_h: usize,
    grid_w: usize,
    text_len: usize,
) -> Result<Vec<[i32; 3]>> {
    try_build_3d_video_positions(1, grid_h, grid_w, text_len)
}

/// Builds 2D joint text+image rotary coordinates `[0, h, w]` for `text_len` text tokens
/// (`[0, 0, 0]`) followed by `grid_h * grid_w` spatial image patches (`[0, h, w]`).
///
/// Returns an empty vector if the requested dimensions overflow `usize` or `i32::MAX`; prefer
/// [`try_build_2d_patch_positions`] when validating untrusted inputs.
#[must_use]
pub fn build_2d_patch_positions(grid_h: usize, grid_w: usize, text_len: usize) -> Vec<[i32; 3]> {
    try_build_2d_patch_positions(grid_h, grid_w, text_len).unwrap_or_default()
}

/// Builds 3D joint text+video rotary coordinates `[t, h, w]` for `text_len` text tokens
/// (`[0, 0, 0]`) followed by `grid_t * grid_h * grid_w` spatio-temporal patches (`[t, h, w]`).
///
/// Returns an empty vector if the requested dimensions overflow `usize` or `i32::MAX`; prefer
/// [`try_build_3d_video_positions`] when validating untrusted inputs.
#[must_use]
pub fn build_3d_video_positions(
    grid_t: usize,
    grid_h: usize,
    grid_w: usize,
    text_len: usize,
) -> Vec<[i32; 3]> {
    try_build_3d_video_positions(grid_t, grid_h, grid_w, text_len).unwrap_or_default()
}

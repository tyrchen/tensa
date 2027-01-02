//! FLUX.1-schnell architecture constants, generation configuration, and Rectified Flow schedule.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use tensa_model_kit::diffusion::{FlowMatchConfig, FlowMatchEulerScheduler};

use crate::{FluxError, Result};

/// Official FLUX.1-schnell 4-step distilled linear sigma schedule (`t: 1.0 -> 0.0`).
pub const SCHNELL_4STEP_SIGMAS: [f32; 5] = [1.0, 0.75, 0.5, 0.25, 0.0];

/// Architectural hyperparameters for `black-forest-labs/FLUX.1-schnell` (Apache 2.0).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FluxConfig {
    /// Patchified latent input channels (`16 * 2 * 2 = 64`).
    pub in_channels: usize,
    /// Transformer hidden dimension (`3072`).
    pub hidden_size: usize,
    /// Number of attention heads (`24`).
    pub num_heads: usize,
    /// Per-head dimension (`128`).
    pub head_dim: usize,
    /// Number of dual-stream MMDiT blocks (`19`).
    pub num_double_blocks: usize,
    /// Number of single-stream DiT blocks (`38`).
    pub num_single_blocks: usize,
    /// T5-XXL text context embedding dimension (`4096`).
    pub joint_attention_dim: usize,
    /// CLIP-L pooled text embedding dimension (`768`).
    pub pooled_projection_dim: usize,
    /// 3-axis RoPE dimensions `[time, y, x]` (`[16, 56, 56]`, sum = `128`).
    pub axes_dim: [usize; 3],
    /// RoPE base frequency (`10_000`).
    pub rope_theta: u32,
}

impl Default for FluxConfig {
    fn default() -> Self {
        Self {
            in_channels: 64,
            hidden_size: 3072,
            num_heads: 24,
            head_dim: 128,
            num_double_blocks: 19,
            num_single_blocks: 38,
            joint_attention_dim: 4096,
            pooled_projection_dim: 768,
            axes_dim: [16, 56, 56],
            rope_theta: 10_000,
        }
    }
}

/// Runtime LoRA adapter specification applied during image generation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LoraSpec {
    /// Local `.safetensors` LoRA file path.
    pub path: PathBuf,
    /// Adapter weight scale (typically `0.5..=1.2`, allowed `-2.0..=2.0`).
    #[serde(default = "default_lora_scale")]
    pub scale: f32,
}

const fn default_lora_scale() -> f32 {
    1.0
}

impl LoraSpec {
    /// Validates the LoRA scale range.
    ///
    /// # Errors
    /// Returns [`FluxError::InvalidConfig`] if `scale` is non-finite or outside `[-2.0, 2.0]`.
    pub fn validate(&self) -> Result<()> {
        if !self.scale.is_finite() || !(-2.0..=2.0).contains(&self.scale) {
            return Err(FluxError::InvalidConfig(format!(
                "LoRA scale must be within [-2.0, 2.0], got {}",
                self.scale
            )));
        }
        Ok(())
    }
}

/// Per-request image generation configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImageGenConfig {
    /// Output pixel width (multiple of 16, within `256..=2048`).
    pub width: usize,
    /// Output pixel height (multiple of 16, within `256..=2048`).
    pub height: usize,
    /// Number of Rectified Flow denoising steps (`1..=50`, default `4` for FLUX.1-schnell).
    pub steps: usize,
    /// Deterministic RNG seed.
    pub seed: u64,
    /// Optional runtime LoRA adapters (e.g. Style LoRA + Character LoRA).
    #[serde(default)]
    pub loras: Vec<LoraSpec>,
}

impl Default for ImageGenConfig {
    fn default() -> Self {
        Self {
            width: 1024,
            height: 1024,
            steps: 4,
            seed: 42,
            loras: Vec::new(),
        }
    }
}

impl ImageGenConfig {
    /// Validates image dimensions, step count, and LoRA specs.
    ///
    /// # Errors
    /// Returns [`FluxError::InvalidConfig`] if any field is out of bounds.
    pub fn validate(&self) -> Result<()> {
        if !(256..=2048).contains(&self.width) || !self.width.is_multiple_of(16) {
            return Err(FluxError::InvalidConfig(format!(
                "width ({}) must be a multiple of 16 within 256..=2048",
                self.width
            )));
        }
        if !(256..=2048).contains(&self.height) || !self.height.is_multiple_of(16) {
            return Err(FluxError::InvalidConfig(format!(
                "height ({}) must be a multiple of 16 within 256..=2048",
                self.height
            )));
        }
        if !(1..=50).contains(&self.steps) {
            return Err(FluxError::InvalidConfig(format!(
                "steps ({}) must be within 1..=50",
                self.steps
            )));
        }
        if self.loras.len() > 8 {
            return Err(FluxError::InvalidConfig(
                "at most 8 simultaneous LoRA adapters are supported".to_owned(),
            ));
        }
        for l in &self.loras {
            l.validate()?;
        }
        Ok(())
    }

    /// Number of patchified 2×2 latent tokens (`(height / 16) * (width / 16)`).
    #[must_use]
    pub const fn num_latent_tokens(&self) -> usize {
        (self.height / 16) * (self.width / 16)
    }

    /// Builds the linear Rectified Flow sigma schedule `[1.0, ..., 0.0]` of length `steps + 1`
    /// backed by [`FlowMatchEulerScheduler`].
    #[must_use]
    pub fn sigma_schedule(&self) -> Vec<f32> {
        if self.steps == 4 {
            return SCHNELL_4STEP_SIGMAS.to_vec();
        }
        FlowMatchEulerScheduler::new(FlowMatchConfig::default(), self.steps.max(1), None)
            .map_or_else(|_| SCHNELL_4STEP_SIGMAS.to_vec(), |s| s.sigmas().to_vec())
    }
}

/// Performs one deterministic Rectified Flow Euler step:
/// `next = sample + (sigma_next - sigma) * velocity`.
///
/// # Errors
/// Returns [`FluxError::InvalidConfig`] on slice length mismatch.
pub fn flux_euler_step_f32(
    sample: &[f32],
    velocity: &[f32],
    sigma: f32,
    sigma_next: f32,
    out: &mut [f32],
) -> Result<()> {
    if sample.len() != velocity.len() || sample.len() != out.len() {
        return Err(FluxError::InvalidConfig(format!(
            "euler step length mismatch: sample={} velocity={} out={}",
            sample.len(),
            velocity.len(),
            out.len()
        )));
    }
    let dt = sigma_next - sigma;
    for i in 0..sample.len() {
        out[i] = sample[i].mul_add(1.0, dt * velocity[i]);
    }
    Ok(())
}

/// Parses an OpenAI-style `"WxH"` size string (e.g. `"1024x768"`).
///
/// # Errors
/// Returns [`FluxError::InvalidConfig`] on malformed dimensions.
pub fn parse_size_str(raw: &str) -> Result<(usize, usize)> {
    let (w_str, h_str) = raw.trim().split_once('x').ok_or_else(|| {
        FluxError::InvalidConfig(format!("invalid size '{raw}' (expected WxH e.g. 1024x768)"))
    })?;
    let w: usize = w_str
        .parse()
        .map_err(|_| FluxError::InvalidConfig(format!("invalid width in size '{raw}'")))?;
    let h: usize = h_str
        .parse()
        .map_err(|_| FluxError::InvalidConfig(format!("invalid height in size '{raw}'")))?;
    Ok((w, h))
}

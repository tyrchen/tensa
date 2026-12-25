//! Configuration structures for `tensa-fontdiffuser` (`clade:DES-491`).

use serde::{Deserialize, Serialize};

/// Architecture parameters matching Stage 9 FontDiffuser + UniversalBladeSR512.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FontDiffuserConfig {
    /// Diffusion glyph resolution (default `96`).
    pub resolution: usize,
    /// UNet channel schedule across the 4 resolution stages (`[64, 128, 256, 512]`).
    pub unet_channels: [usize; 4],
    /// ResNet layers per UNet down block (default `2`).
    pub layers_per_block: usize,
    /// GroupNorm group count for UNet blocks (default `32`).
    pub norm_num_groups: usize,
    /// GroupNorm epsilon for UNet blocks (default `1e-5`).
    pub norm_eps: f32,
    /// Number of heads in UNet attention (`attention_head_dim=1` in FontDiffuser -> `n_heads=1`).
    pub attn_heads: usize,
    /// Cross-attention style context dimension (`style_start_channel * 16 = 1024`).
    pub cross_attention_dim: usize,
    /// Content encoder base channel width (default `64`).
    pub content_start_channel: usize,
    /// Content encoder downsample stage count (default `3`, resolutions `96 -> 48 -> 24 -> 12`).
    pub content_encoder_downsample_size: usize,
    /// Channel attention SE reduction ratio (default `32`).
    pub se_reduction: usize,
    /// UniversalBladeSR512 base channel width (default `48`).
    pub sr_base_channels: usize,
    /// UniversalBladeSR512 style embedding dimension (default `128`).
    pub sr_style_dim: usize,
}

impl Default for FontDiffuserConfig {
    fn default() -> Self {
        Self {
            resolution: 96,
            unet_channels: [64, 128, 256, 512],
            layers_per_block: 2,
            norm_num_groups: 32,
            norm_eps: 1e-5,
            attn_heads: 1,
            cross_attention_dim: 1024,
            content_start_channel: 64,
            content_encoder_downsample_size: 3,
            se_reduction: 32,
            sr_base_channels: 48,
            sr_style_dim: 128,
        }
    }
}

/// Inference hyperparameters for 12-step `FastCachedDPMPipeline`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GenerateConfig {
    /// Number of DPM-Solver++ steps (default `12`).
    pub num_steps: usize,
    /// Classifier-free guidance scale (default `7.5`).
    pub guidance_scale: f32,
    /// Deterministic shared initial noise seed (default `77`).
    pub seed: u64,
    /// Whether all glyphs in a batch share the identical initial noise map (default `true`).
    pub shared_noise: bool,
}

impl Default for GenerateConfig {
    fn default() -> Self {
        Self {
            num_steps: 12,
            guidance_scale: 7.5,
            seed: 77,
            shared_noise: true,
        }
    }
}

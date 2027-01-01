//! Standard 16-channel 2D `AutoencoderKL` VAE decoder matching Hugging Face Diffusers / FLUX /
//! Z-Image-Turbo checkpoints (`clade:RFC-176`).
//!
//! Runs natively on Apple Metal and NVIDIA CUDA using only [`tensa_ops::SharedVisionOps`]
//! primitives (zero custom shaders, zero intermediate CPU-GPU syncs), with optional feathered
//! tiled decoding (`tile_sample_min_size` / `tile_overlap`) for high-resolution single-GPU
//! VRAM safety.
#![forbid(unsafe_code)]

#[cfg(test)]
mod tests;
mod tiling;
mod weights;

use std::{fmt, path::Path, sync::Arc};

use serde::{Deserialize, Deserializer, Serialize};
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{Conv2dSpec, SharedVisionOps, VisionActivation, VisionBackend};

use self::weights::{
    Conv2dWeights, GroupNormWeights, MidAttentionWeights, ResnetBlockWeights, UpBlockWeights,
    load_conv2d, load_group_norm, load_mid_attention, load_resnet,
};
use crate::{
    error::{ModelKitError, Result},
    weight_loader::ModelWeightLoader,
};

/// Official FLUX.1 / Z-Image-Turbo 16-channel AutoencoderKL scaling factor.
pub const DEFAULT_VAE_SCALING_FACTOR: f32 = 0.3611;
/// Official FLUX.1 / Z-Image-Turbo 16-channel AutoencoderKL shift factor.
pub const DEFAULT_VAE_SHIFT_FACTOR: f32 = 0.1159;

const VAE_GROUP_NORM_EPS: f32 = 1e-6;
const fn default_latent_channels() -> usize {
    16
}
const fn default_out_channels() -> usize {
    3
}
fn default_block_out_channels() -> Vec<usize> {
    vec![128, 256, 512, 512]
}
const fn default_layers_per_block() -> usize {
    2
}
const fn default_norm_num_groups() -> usize {
    32
}
const fn default_scaling_factor() -> f32 {
    DEFAULT_VAE_SCALING_FACTOR
}
const fn default_true() -> bool {
    true
}

fn deserialize_nullable_f32<'de, D>(de: D) -> std::result::Result<f32, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<f32>::deserialize(de)?.unwrap_or(0.0))
}

/// Diffusers-compatible `vae/config.json` configuration for 2D [`AutoencoderKlDecoder`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutoencoderKlConfig {
    /// Latent channel count (16 for FLUX / Z-Image-Turbo / SD3.5, 4 for SD1.5 / SDXL).
    #[serde(default = "default_latent_channels")]
    pub latent_channels: usize,
    /// Output image channels (3 for RGB).
    #[serde(default = "default_out_channels")]
    pub out_channels: usize,
    /// Channel progression from finest (last `up_block`) to coarsest (first `up_block`).
    #[serde(default = "default_block_out_channels")]
    pub block_out_channels: Vec<usize>,
    /// ResNet layers per encoder block (each decoder `up_block` has `layers_per_block + 1`).
    #[serde(default = "default_layers_per_block")]
    pub layers_per_block: usize,
    /// GroupNorm group count (typically `32`).
    #[serde(default = "default_norm_num_groups")]
    pub norm_num_groups: usize,
    /// Latent scaling factor (`z_unscaled = z / scaling_factor + shift_factor`).
    #[serde(default = "default_scaling_factor")]
    pub scaling_factor: f32,
    /// Latent shift factor (`0.1159` for FLUX / Z-Image, `0.0` when `null` / absent).
    #[serde(default, deserialize_with = "deserialize_nullable_f32")]
    pub shift_factor: f32,
    /// Whether `decoder.mid_block.attentions.0` is enabled.
    #[serde(default = "default_true")]
    pub mid_block_add_attention: bool,
    /// Whether a 1×1 `post_quant_conv` precedes `decoder.conv_in`.
    #[serde(default)]
    pub use_post_quant_conv: bool,
}

impl Default for AutoencoderKlConfig {
    fn default() -> Self {
        Self::flux_16ch()
    }
}

impl AutoencoderKlConfig {
    /// Standard FLUX.1 / Z-Image-Turbo 16-channel AutoencoderKL configuration (`8×` upsampling).
    #[must_use]
    pub fn flux_16ch() -> Self {
        Self {
            latent_channels: 16,
            out_channels: 3,
            block_out_channels: vec![128, 256, 512, 512],
            layers_per_block: 2,
            norm_num_groups: 32,
            scaling_factor: DEFAULT_VAE_SCALING_FACTOR,
            shift_factor: DEFAULT_VAE_SHIFT_FACTOR,
            mid_block_add_attention: true,
            use_post_quant_conv: false,
        }
    }

    /// Parses Diffusers `vae/config.json` from JSON and validates all invariants.
    ///
    /// # Errors
    /// Returns [`ModelKitError::InvalidInput`] on malformed JSON or invalid geometry.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let cfg: Self = serde_json::from_str(json).map_err(|e| {
            ModelKitError::InvalidInput(format!("failed to parse AutoencoderKL config JSON: {e}"))
        })?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Reads and validates Diffusers `vae/config.json` from disk.
    ///
    /// # Errors
    /// Returns [`ModelKitError::InvalidInput`] if reading, parsing, or validation fails.
    #[allow(clippy::disallowed_methods)]
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| {
            ModelKitError::InvalidInput(format!(
                "failed to read AutoencoderKL config {}: {e}",
                path.display()
            ))
        })?;
        Self::from_json_str(&text)
    }

    /// Spatial upsampling factor (`2^(block_out_channels.len() - 1)`, e.g. `8` for 4 blocks).
    #[must_use]
    pub fn spatial_scale_factor(&self) -> usize {
        1_usize << self.block_out_channels.len().saturating_sub(1)
    }

    /// Validates all structural and numerical invariants of this VAE configuration.
    ///
    /// # Errors
    /// Returns [`ModelKitError::InvalidInput`] if any dimension, group count, or scale is invalid.
    pub fn validate(&self) -> Result<()> {
        if self.latent_channels == 0 || self.out_channels == 0 || self.norm_num_groups == 0 {
            return Err(ModelKitError::InvalidInput(
                "latent_channels, out_channels, and norm_num_groups must be > 0".to_owned(),
            ));
        }
        if self.block_out_channels.is_empty() || self.block_out_channels.len() > 8 {
            return Err(ModelKitError::InvalidInput(format!(
                "block_out_channels length {} must be in 1..=8",
                self.block_out_channels.len()
            )));
        }
        for (i, &ch) in self.block_out_channels.iter().enumerate() {
            if ch == 0 || !ch.is_multiple_of(self.norm_num_groups) {
                return Err(ModelKitError::InvalidInput(format!(
                    "block_out_channels[{i}]={ch} must be a positive multiple of \
                     norm_num_groups={}",
                    self.norm_num_groups
                )));
            }
        }
        if !self.scaling_factor.is_finite()
            || self.scaling_factor <= 0.0
            || !self.shift_factor.is_finite()
        {
            return Err(ModelKitError::InvalidInput(format!(
                "invalid scaling_factor={} / shift_factor={}",
                self.scaling_factor, self.shift_factor
            )));
        }
        Ok(())
    }
}

/// Optional spatial tiling parameters for low-VRAM high-resolution VAE decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VaeTileConfig {
    /// Output pixel threshold & tile edge length (e.g. `512` or `1024`).
    pub tile_sample_min_size: usize,
    /// Overlap between adjacent tiles in output pixels (e.g. `64`).
    pub tile_overlap: usize,
}

struct DecodeWorkspace<B: Backend> {
    act_a: B::Buffer,
    act_b: B::Buffer,
    norm: B::Buffer,
    res: B::Buffer,
    skip: B::Buffer,
    col: B::Buffer,
    gemm: B::Buffer,
    attn: Option<[B::Buffer; 5]>,
}

/// Backend-generic 2D `AutoencoderKL` decoder (16-channel FLUX / Z-Image-Turbo / SD3.5 or
/// 4-channel SDXL / SD1.5) powered exclusively by [`SharedVisionOps<B>`].
pub struct AutoencoderKlDecoder<B: Backend> {
    dev: Arc<B>,
    ops: SharedVisionOps<B>,
    config: AutoencoderKlConfig,
    post_quant_conv: Option<Conv2dWeights<B>>,
    conv_in: Conv2dWeights<B>,
    mid_resnet_0: ResnetBlockWeights<B>,
    mid_attention: Option<MidAttentionWeights<B>>,
    mid_resnet_1: ResnetBlockWeights<B>,
    up_blocks: Vec<UpBlockWeights<B>>,
    conv_norm_out: GroupNormWeights<B>,
    conv_out: Conv2dWeights<B>,
    tiling: Option<VaeTileConfig>,
    total_memory_bytes: usize,
}

impl<B: Backend> fmt::Debug for AutoencoderKlDecoder<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutoencoderKlDecoder")
            .field("device", &self.dev.device_name())
            .field("config", &self.config)
            .field("has_mid_attention", &self.mid_attention.is_some())
            .field("tiling", &self.tiling)
            .field("total_memory_bytes", &self.total_memory_bytes)
            .finish_non_exhaustive()
    }
}

impl<B: VisionBackend> AutoencoderKlDecoder<B> {
    /// Loads a Diffusers `vae/` directory containing `config.json` and
    /// `diffusion_pytorch_model.safetensors` (single-file or sharded).
    ///
    /// # Errors
    /// Returns [`ModelKitError`] if `config.json`, weights, or GPU vision pipelines fail to load.
    pub fn load_from_dir(dev: Arc<B>, vae_dir: &Path) -> Result<Self> {
        let cfg_path = vae_dir.join("config.json");
        let config = if cfg_path.is_file() {
            AutoencoderKlConfig::from_file(&cfg_path)?
        } else {
            AutoencoderKlConfig::flux_16ch()
        };
        let loader = ModelWeightLoader::open_vae_weights(Arc::clone(&dev), vae_dir)?;
        let ops = dev.load_vision_ops()?;
        Self::load_with_ops(dev, ops, &loader, config)
    }
}

impl<B: Backend> AutoencoderKlDecoder<B> {
    /// Loads an [`AutoencoderKlDecoder<B>`] from an opened [`ModelWeightLoader<B>`] and
    /// pre-compiled [`SharedVisionOps<B>`].
    ///
    /// # Errors
    /// Returns [`ModelKitError`] on invalid config, missing tensors, shape mismatch, or upload
    /// error.
    pub fn load_with_ops(
        dev: Arc<B>,
        ops: SharedVisionOps<B>,
        loader: &ModelWeightLoader<B>,
        config: AutoencoderKlConfig,
    ) -> Result<Self> {
        config.validate()?;
        let mut bytes = 0usize;
        let post_quant_conv =
            if config.use_post_quant_conv || loader.contains("post_quant_conv.weight") {
                let lc = config.latent_channels;
                Some(load_conv2d(
                    loader,
                    "post_quant_conv",
                    lc,
                    lc,
                    1,
                    0,
                    &mut bytes,
                )?)
            } else {
                None
            };
        let c_top = *config
            .block_out_channels
            .last()
            .ok_or_else(|| ModelKitError::InvalidInput("empty block_out_channels".to_owned()))?;
        let c_bot = config.block_out_channels[0];
        let conv_in = load_conv2d(
            loader,
            "decoder.conv_in",
            config.latent_channels,
            c_top,
            3,
            1,
            &mut bytes,
        )?;
        let mid_resnet_0 = load_resnet(
            loader,
            "decoder.mid_block.resnets.0",
            c_top,
            c_top,
            &mut bytes,
        )?;
        let mid_attention = if config.mid_block_add_attention
            && loader.contains("decoder.mid_block.attentions.0.group_norm.weight")
        {
            Some(load_mid_attention(
                loader,
                "decoder.mid_block.attentions.0",
                c_top,
                &mut bytes,
            )?)
        } else {
            None
        };
        let mid_resnet_1 = load_resnet(
            loader,
            "decoder.mid_block.resnets.1",
            c_top,
            c_top,
            &mut bytes,
        )?;

        let nb = config.block_out_channels.len();
        let mut up_blocks = Vec::with_capacity(nb);
        let mut prev_ch = c_top;
        for (i, &out_ch) in config.block_out_channels.iter().rev().enumerate() {
            let mut resnets = Vec::with_capacity(config.layers_per_block + 1);
            for r in 0..=config.layers_per_block {
                let p = format!("decoder.up_blocks.{i}.resnets.{r}");
                resnets.push(load_resnet(loader, &p, prev_ch, out_ch, &mut bytes)?);
                prev_ch = out_ch;
            }
            let upsample_conv = if i + 1 < nb {
                let p = format!("decoder.up_blocks.{i}.upsamplers.0.conv");
                Some(load_conv2d(loader, &p, out_ch, out_ch, 3, 1, &mut bytes)?)
            } else {
                None
            };
            up_blocks.push(UpBlockWeights {
                resnets,
                upsample_conv,
            });
        }
        let conv_norm_out = load_group_norm(loader, "decoder.conv_norm_out", c_bot, &mut bytes)?;
        let conv_out = load_conv2d(
            loader,
            "decoder.conv_out",
            c_bot,
            config.out_channels,
            3,
            1,
            &mut bytes,
        )?;

        Ok(Self {
            dev,
            ops,
            config,
            post_quant_conv,
            conv_in,
            mid_resnet_0,
            mid_attention,
            mid_resnet_1,
            up_blocks,
            conv_norm_out,
            conv_out,
            tiling: None,
            total_memory_bytes: bytes,
        })
    }

    /// Enables optional spatial tiled decoding for high-resolution single-GPU low-VRAM safety.
    ///
    /// # Errors
    /// Returns [`ModelKitError::InvalidInput`] on invalid tile size or overlap.
    pub fn with_tiling(mut self, tile_sample_min_size: usize, tile_overlap: usize) -> Result<Self> {
        let min_tile = self.config.spatial_scale_factor() * 2;
        if tile_sample_min_size < min_tile || tile_overlap >= tile_sample_min_size {
            return Err(ModelKitError::InvalidInput(format!(
                "invalid VAE tiling: tile_sample_min_size={tile_sample_min_size} (min \
                 {min_tile}), tile_overlap={tile_overlap}"
            )));
        }
        self.tiling = Some(VaeTileConfig {
            tile_sample_min_size,
            tile_overlap,
        });
        Ok(self)
    }

    /// Active [`AutoencoderKlConfig`].
    #[must_use]
    pub const fn config(&self) -> &AutoencoderKlConfig {
        &self.config
    }

    /// Total GPU memory bytes occupied by decoder weights.
    #[must_use]
    pub const fn total_memory_bytes(&self) -> usize {
        self.total_memory_bytes
    }

    /// Decodes a channels-first `[latent_channels, lat_h, lat_w]` FP32 latent into channels-first
    /// `[out_channels, lat_h * scale, lat_w * scale]` FP32 pixels.
    ///
    /// # Errors
    /// Returns [`ModelKitError`] on shape mismatch, non-finite inputs, or GPU execution error.
    pub fn decode_latent_to_nchw_f32(
        &self,
        latent_chw: &[f32],
        lat_h: usize,
        lat_w: usize,
    ) -> Result<Vec<f32>> {
        let expected = lat_h
            .checked_mul(lat_w)
            .and_then(|hw| hw.checked_mul(self.config.latent_channels))
            .ok_or_else(|| ModelKitError::InvalidInput("latent size overflow".to_owned()))?;
        if lat_h == 0 || lat_w == 0 || latent_chw.len() != expected {
            return Err(ModelKitError::InvalidInput(format!(
                "expected {expected} floats for [{}, {lat_h}, {lat_w}], got {}",
                self.config.latent_channels,
                latent_chw.len()
            )));
        }
        if let Some(bad) = latent_chw.iter().position(|v| !v.is_finite()) {
            return Err(ModelKitError::InvalidInput(format!(
                "non-finite latent value at index {bad}"
            )));
        }
        let scale = self.config.spatial_scale_factor();
        if let Some(tile) = self.tiling
            && (lat_h * scale > tile.tile_sample_min_size
                || lat_w * scale > tile.tile_sample_min_size)
        {
            return self.decode_tiled_nchw_f32(latent_chw, lat_h, lat_w, tile);
        }
        self.decode_single_nchw_f32(latent_chw, lat_h, lat_w)
    }

    /// Decodes a channels-first `[latent_channels, lat_h, lat_w]` FP32 latent directly into
    /// packed RGB24 bytes `(width, height, pixels_rgb)` in `[0, 255]`.
    ///
    /// # Errors
    /// Returns [`ModelKitError`] if `out_channels != 3` or decoding fails.
    pub fn decode_latent_to_rgb8(
        &self,
        latent_chw: &[f32],
        lat_h: usize,
        lat_w: usize,
    ) -> Result<(usize, usize, Vec<u8>)> {
        if self.config.out_channels != 3 {
            return Err(ModelKitError::InvalidInput(format!(
                "decode_latent_to_rgb8 requires out_channels == 3, got {}",
                self.config.out_channels
            )));
        }
        let nchw = self.decode_latent_to_nchw_f32(latent_chw, lat_h, lat_w)?;
        let scale = self.config.spatial_scale_factor();
        let (height, width) = (lat_h * scale, lat_w * scale);
        let hw = height * width;
        let mut pixels_rgb = vec![0_u8; hw * 3];
        for idx in 0..hw {
            let dst = idx * 3;
            for c in 0..3 {
                let s = ((nchw[c * hw + idx] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round();
                pixels_rgb[dst + c] = s as u8;
            }
        }
        Ok((width, height, pixels_rgb))
    }

    fn alloc_workspace(&self, lat_h: usize, lat_w: usize) -> Result<DecodeWorkspace<B>> {
        let (max_act, max_col, max_gemm) = self.peak_scratch_lens(lat_h, lat_w);
        let alloc = |n: usize| self.dev.alloc_buffer(n.max(1) * 4, Placement::Device);
        let attn = match &self.mid_attention {
            Some(a) => {
                let n = lat_h * lat_w * a.channels;
                Some([alloc(n)?, alloc(n)?, alloc(n)?, alloc(n)?, alloc(n)?])
            }
            None => None,
        };
        Ok(DecodeWorkspace {
            act_a: alloc(max_act)?,
            act_b: alloc(max_act)?,
            norm: alloc(max_act)?,
            res: alloc(max_act)?,
            skip: alloc(max_act)?,
            col: alloc(max_col)?,
            gemm: alloc(max_gemm)?,
            attn,
        })
    }

    fn decode_single_nchw_f32(
        &self,
        latent_chw: &[f32],
        lat_h: usize,
        lat_w: usize,
    ) -> Result<Vec<f32>> {
        let inv_scale = 1.0_f32 / self.config.scaling_factor;
        let shift = self.config.shift_factor;
        let unscaled: Vec<f32> = latent_chw
            .iter()
            .map(|&v| v.mul_add(inv_scale, shift))
            .collect();
        let scale = self.config.spatial_scale_factor();
        let out_elems = self.config.out_channels * (lat_h * scale) * (lat_w * scale);
        let z_in = self.dev.device_buffer_from_slice(&unscaled)?;
        let ws = self.alloc_workspace(lat_h, lat_w)?;
        let final_buf = self.dev.alloc_buffer(out_elems * 4, Placement::Host)?;

        let mut batch = self.dev.begin_batch()?;
        let (mut h, mut w) = (lat_h, lat_w);

        if let Some(ref pqc) = self.post_quant_conv {
            self.encode_conv(&mut batch, z_in.view(), pqc, ws.act_b.view(), &ws, h, w)?;
            self.encode_conv(
                &mut batch,
                ws.act_b.view(),
                &self.conv_in,
                ws.act_a.view(),
                &ws,
                h,
                w,
            )?;
        } else {
            self.encode_conv(
                &mut batch,
                z_in.view(),
                &self.conv_in,
                ws.act_a.view(),
                &ws,
                h,
                w,
            )?;
        }

        self.encode_resnet(
            &mut batch,
            ws.act_a.view(),
            &self.mid_resnet_0,
            ws.act_b.view(),
            &ws,
            h,
            w,
        )?;
        let mut cur_in_a = false;

        if let (Some(attn), Some(ab)) = (&self.mid_attention, &ws.attn) {
            let (src, dst) = ping_pong(&ws, cur_in_a);
            self.encode_mid_attention(&mut batch, src, attn, dst, &ws, ab, h, w)?;
            cur_in_a = !cur_in_a;
        }
        {
            let (src, dst) = ping_pong(&ws, cur_in_a);
            self.encode_resnet(&mut batch, src, &self.mid_resnet_1, dst, &ws, h, w)?;
            cur_in_a = !cur_in_a;
        }

        for block in &self.up_blocks {
            for resnet in &block.resnets {
                let (src, dst) = ping_pong(&ws, cur_in_a);
                self.encode_resnet(&mut batch, src, resnet, dst, &ws, h, w)?;
                cur_in_a = !cur_in_a;
            }
            if let Some(ref up_conv) = block.upsample_conv {
                let (src, dst) = ping_pong(&ws, cur_in_a);
                let (h2, w2) = (h * 2, w * 2);
                self.ops.upsample_nearest_f32(
                    &mut batch,
                    src,
                    ws.res.view(),
                    up_conv.c_in,
                    h,
                    w,
                    h2,
                    w2,
                )?;
                self.encode_conv(&mut batch, ws.res.view(), up_conv, dst, &ws, h2, w2)?;
                (h, w) = (h2, w2);
                cur_in_a = !cur_in_a;
            }
        }

        let (cur_view, _) = ping_pong(&ws, cur_in_a);
        self.ops.group_norm_f32(
            &mut batch,
            cur_view,
            Some(self.conv_norm_out.weight.view()),
            Some(self.conv_norm_out.bias.view()),
            ws.norm.view(),
            1,
            self.conv_norm_out.channels,
            h * w,
            self.config.norm_num_groups,
            VAE_GROUP_NORM_EPS,
            VisionActivation::Silu,
        )?;
        self.encode_conv(
            &mut batch,
            ws.norm.view(),
            &self.conv_out,
            final_buf.view(),
            &ws,
            h,
            w,
        )?;
        batch.commit_and_wait()?;

        let raw = final_buf.to_vec()?;
        Ok(raw[..out_elems * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_conv(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        conv: &Conv2dWeights<B>,
        y: B::View<'_>,
        ws: &DecodeWorkspace<B>,
        h: usize,
        w: usize,
    ) -> Result<()> {
        let spec = Conv2dSpec {
            batch: 1,
            c_in: conv.c_in,
            c_out: conv.c_out,
            h_in: h,
            w_in: w,
            kh: conv.k,
            kw: conv.k,
            sh: 1,
            sw: 1,
            ph: conv.pad,
            pw: conv.pad,
        };
        self.ops.conv2d_nchw_f32(
            batch,
            x,
            conv.weight.view(),
            conv.bias.as_ref().map(DeviceBuffer::view),
            y,
            ws.col.view(),
            ws.gemm.view(),
            spec,
            VisionActivation::None,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_resnet(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        block: &ResnetBlockWeights<B>,
        out: B::View<'_>,
        ws: &DecodeWorkspace<B>,
        h: usize,
        w: usize,
    ) -> Result<()> {
        let hw = h * w;
        self.ops.group_norm_f32(
            batch,
            B::reborrow(x),
            Some(block.norm1.weight.view()),
            Some(block.norm1.bias.view()),
            ws.norm.view(),
            1,
            block.norm1.channels,
            hw,
            self.config.norm_num_groups,
            VAE_GROUP_NORM_EPS,
            VisionActivation::Silu,
        )?;
        self.encode_conv(batch, ws.norm.view(), &block.conv1, ws.res.view(), ws, h, w)?;
        self.ops.group_norm_f32(
            batch,
            ws.res.view(),
            Some(block.norm2.weight.view()),
            Some(block.norm2.bias.view()),
            ws.norm.view(),
            1,
            block.norm2.channels,
            hw,
            self.config.norm_num_groups,
            VAE_GROUP_NORM_EPS,
            VisionActivation::Silu,
        )?;
        self.encode_conv(batch, ws.norm.view(), &block.conv2, ws.res.view(), ws, h, w)?;
        let out_count = block.conv2.c_out * hw;
        if let Some(ref sc) = block.shortcut {
            self.encode_conv(batch, x, sc, ws.skip.view(), ws, h, w)?;
            self.ops.add_scaled_f32(
                batch,
                ws.skip.view(),
                ws.res.view(),
                out,
                out_count,
                1.0,
                1.0,
            )?;
        } else {
            self.ops
                .add_scaled_f32(batch, x, ws.res.view(), out, out_count, 1.0, 1.0)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_mid_attention(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        attn: &MidAttentionWeights<B>,
        out: B::View<'_>,
        ws: &DecodeWorkspace<B>,
        ab: &[B::Buffer; 5],
        h: usize,
        w: usize,
    ) -> Result<()> {
        let (hw, c) = (h * w, attn.channels);
        let head_dim = c / attn.num_heads;
        let scale = (head_dim as f32).sqrt().recip();
        let (nhwc, q, k, v, sdpa) = (&ab[0], &ab[1], &ab[2], &ab[3], &ab[4]);

        self.ops.group_norm_f32(
            batch,
            B::reborrow(x),
            Some(attn.group_norm.weight.view()),
            Some(attn.group_norm.bias.view()),
            ws.norm.view(),
            1,
            c,
            hw,
            self.config.norm_num_groups,
            VAE_GROUP_NORM_EPS,
            VisionActivation::None,
        )?;
        self.ops
            .nchw_to_nhwc_f32(batch, ws.norm.view(), nhwc.view(), 1, c, hw)?;
        for (proj, dst) in [(&attn.to_q, q), (&attn.to_k, k), (&attn.to_v, v)] {
            self.ops.linear_f32(
                batch,
                nhwc.view(),
                proj.0.view(),
                proj.1.as_ref().map(DeviceBuffer::view),
                dst.view(),
                hw,
                c,
                c,
            )?;
        }
        self.ops.mha_sdpa_f32(
            batch,
            q.view(),
            k.view(),
            v.view(),
            sdpa.view(),
            1,
            attn.num_heads,
            hw,
            hw,
            head_dim,
            scale,
        )?;
        self.ops.linear_f32(
            batch,
            sdpa.view(),
            attn.to_out.0.view(),
            attn.to_out.1.as_ref().map(DeviceBuffer::view),
            nhwc.view(),
            hw,
            c,
            c,
        )?;
        self.ops.nhwc_to_nchw_f32(
            batch,
            nhwc.view(),
            ws.norm.view(),
            1,
            c,
            hw,
            VisionActivation::None,
        )?;
        self.ops
            .add_scaled_f32(batch, x, ws.norm.view(), out, c * hw, 1.0, 1.0)?;
        Ok(())
    }

    fn peak_scratch_lens(&self, lat_h: usize, lat_w: usize) -> (usize, usize, usize) {
        let (mut max_act, mut max_col, mut max_gemm) =
            (self.config.latent_channels * lat_h * lat_w, 1usize, 1usize);
        let mut acc = |c: &Conv2dWeights<B>, h: usize, w: usize| {
            let hw = h * w;
            max_act = max_act.max(c.c_in * hw).max(c.c_out * hw);
            max_col = max_col.max(hw * c.c_in * c.k * c.k);
            max_gemm = max_gemm.max(hw * c.c_out);
        };
        if let Some(ref pqc) = self.post_quant_conv {
            acc(pqc, lat_h, lat_w);
        }
        acc(&self.conv_in, lat_h, lat_w);
        let (mut h, mut w) = (lat_h, lat_w);
        for block in &self.up_blocks {
            for r in &block.resnets {
                acc(&r.conv1, h, w);
                acc(&r.conv2, h, w);
            }
            if let Some(ref up) = block.upsample_conv {
                (h, w) = (h * 2, w * 2);
                acc(up, h, w);
            }
        }
        acc(&self.conv_out, h, w);
        (max_act, max_col, max_gemm)
    }
}

fn ping_pong<B: Backend>(ws: &DecodeWorkspace<B>, cur_in_a: bool) -> (B::View<'_>, B::View<'_>) {
    if cur_in_a {
        (ws.act_a.view(), ws.act_b.view())
    } else {
        (ws.act_b.view(), ws.act_a.view())
    }
}

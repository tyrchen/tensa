//! Production HunyuanVideo-1.5 `AutoencoderKLConv3D` (`16x16x4`, `32ch`, `scaling_factor=1.03682`)
//! streaming 3D Causal VAE running on [`MovieRollGpu`] (`clade:DES-578` §5).
//!
//! Optimized for single-batch asynchronous GPU execution:
//! - Reusable 3-buffer ping-pong `VaeDecodeArena` (`act_a`, `act_b`, `tmp`) + reusable `cols`
//!   im2col scratch (`512 MiB` on CUDA / `64 MiB` on Metal).
//! - Single `ScopedBatch` + single `commit_and_wait()` per decoded chunk.
//! - GPU-resident BF16 `ConvTCache` and `AttentionTCache` (zero intermediate D2H/H2D round-trips).
//! - cuBLASLt BF16 Tensor Core / Metal 4 NAX `mid.attn_1` and on-device BF16 -> RGB24 `u8`
//!   conversion (`mr_bf16_to_rgb24_u8` / `mr_vae_conv3d_out3_rgb24_u8`).
#![forbid(unsafe_code)]

mod decode;
mod encode;
mod ops;

use std::{
    path::Path,
    sync::{Arc, Mutex},
};

use tensa_core::SafetensorsRepo;

use crate::{
    core::error::{MovieRollError, Result},
    gpu::{MovieRollGpu, SharedBuffer},
    vae::{
        DEFAULT_STREAMING_EXACT_ATTENTION_FRAMES, DecoderStreamState, RgbFrame, StreamingVae,
        VaeConfig,
        causal_3d::decode::VaeDecodeArena,
        weights::{
            GpuCausalAttnBlock, GpuCausalConv3d, GpuResnetBlock, has_conv_key, has_norm_key,
            load_attn, load_conv3d, load_norm, load_resnet,
        },
    },
};

#[cfg(feature = "cuda")]
pub(super) const MAX_IM2COL_BYTES: usize = 512 * 1024 * 1024;
#[cfg(not(feature = "cuda"))]
pub(super) const MAX_IM2COL_BYTES: usize = 64 * 1024 * 1024;

#[inline]
pub(super) fn im2col_buf_bytes(rows: usize, c_in: usize, max_rows_cap: usize) -> usize {
    let row_b = 27 * c_in * 2;
    let max_rows = (MAX_IM2COL_BYTES / row_b.max(1)).clamp(1, max_rows_cap);
    rows.min(max_rows).max(1) * row_b
}

#[derive(Debug)]
pub(super) struct GpuUpsampleDcae {
    pub(super) c_in: usize,
    pub(super) c_out: usize,
    pub(super) ft: usize,
    pub(super) conv: GpuCausalConv3d,
}

#[derive(Debug)]
pub(super) struct GpuDecoderStage {
    pub(super) blocks: Vec<GpuResnetBlock>,
    pub(super) upsample: Option<GpuUpsampleDcae>,
}

#[derive(Debug)]
pub(super) struct GpuDownsampleDcae {
    pub(super) c_in: usize,
    pub(super) c_out: usize,
    pub(super) conv: GpuCausalConv3d,
}

#[derive(Debug)]
pub(super) struct GpuEncoderStage {
    pub(super) blocks: Vec<GpuResnetBlock>,
    pub(super) downsample: Option<GpuDownsampleDcae>,
}

#[derive(Debug)]
pub(super) struct GpuDecoder {
    pub(super) conv_in: GpuCausalConv3d,
    pub(super) mid_block_1: GpuResnetBlock,
    pub(super) mid_attn_1: GpuCausalAttnBlock,
    pub(super) mid_block_2: GpuResnetBlock,
    pub(super) stages: Vec<GpuDecoderStage>,
    pub(super) norm_out: SharedBuffer,
    pub(super) conv_out: GpuCausalConv3d,
    pub(super) num_conv_caches: usize,
}

#[derive(Debug)]
pub(super) struct GpuEncoder {
    pub(super) conv_in: GpuCausalConv3d,
    pub(super) stages: Vec<GpuEncoderStage>,
    pub(super) mid_block_1: GpuResnetBlock,
    pub(super) mid_attn_1: GpuCausalAttnBlock,
    pub(super) mid_block_2: GpuResnetBlock,
    pub(super) norm_out: SharedBuffer,
    pub(super) conv_out: GpuCausalConv3d,
}

/// GPU-backed HunyuanVideo-1.5 `AutoencoderKLConv3D` implementing [`StreamingVae`].
#[derive(Debug)]
pub struct GpuStreamingCausalVae3d {
    gpu: Arc<MovieRollGpu>,
    config: VaeConfig,
    decoder: GpuDecoder,
    encoder: Option<GpuEncoder>,
    decode_arena: Mutex<Option<VaeDecodeArena>>,
}

fn load_stage_blocks(
    gpu: &MovieRollGpu,
    repo: &SafetensorsRepo,
    stage_prefix: &str,
    count: usize,
    next_cache: &mut dyn FnMut() -> Option<usize>,
) -> Result<Vec<GpuResnetBlock>> {
    let mut blocks = Vec::with_capacity(count);
    for b in 0..count {
        let bp = format!("{stage_prefix}.block.{b}");
        if has_norm_key(repo, &format!("{bp}.norm1")) {
            blocks.push(load_resnet(gpu, repo, &bp, next_cache)?);
        }
    }
    Ok(blocks)
}

impl GpuStreamingCausalVae3d {
    /// Streams `vae/config.json` and `vae/diffusion_pytorch_model.safetensors` (or
    /// `model.safetensors`) onto `gpu` in BF16.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on missing files, malformed shapes, or GPU allocation error.
    pub fn load(gpu: Arc<MovieRollGpu>, vae_dir: &Path) -> Result<Self> {
        let cfg_path = vae_dir.join("config.json");
        let config = if cfg_path.is_file() {
            VaeConfig::from_file(&cfg_path)?
        } else {
            VaeConfig::default()
        };
        let weights_path = ["diffusion_pytorch_model.safetensors", "model.safetensors"]
            .iter()
            .map(|f| vae_dir.join(f))
            .find(|p| p.is_file())
            .ok_or_else(|| {
                MovieRollError::Weight(format!(
                    "no VAE safetensors file found in {}",
                    vae_dir.display()
                ))
            })?;
        let repo = SafetensorsRepo::open_file(&weights_path)?;
        Self::from_repo(gpu, config, &repo)
    }

    /// Loads weights from an already-opened [`SafetensorsRepo`].
    ///
    /// # Errors
    /// Returns [`MovieRollError`] if required decoder tensors are missing or malformed.
    pub fn from_repo(
        gpu: Arc<MovieRollGpu>,
        config: VaeConfig,
        repo: &SafetensorsRepo,
    ) -> Result<Self> {
        let mut cache_counter = 0usize;
        let mut next_cache = || {
            let id = cache_counter;
            cache_counter += 1;
            Some(id)
        };

        let conv_in = load_conv3d(&gpu, repo, "decoder.conv_in", next_cache())?;
        let mid_block_1 = load_resnet(&gpu, repo, "decoder.mid.block_1", &mut next_cache)?;
        let mid_attn_1 = load_attn(&gpu, repo, "decoder.mid.attn_1")?;
        let mid_block_2 = load_resnet(&gpu, repo, "decoder.mid.block_2", &mut next_cache)?;

        let num_res = config.block_out_channels.len();
        let num_temporal_steps = config.ffactor_temporal.trailing_zeros() as usize;
        // Auto-detect `decoder.up` indexing order (upstream 0..num_res vs diffusers reverse).
        let up0_in_ch = [
            "decoder.up.0.block.0.conv1.conv.weight",
            "decoder.up.0.block.0.conv1.weight",
        ]
        .iter()
        .find_map(|k| repo.meta(k).and_then(|m| m.shape.get(1).copied()));
        let up_levels: Vec<usize> = if up0_in_ch == Some(conv_in.c_out) {
            (0..num_res).collect()
        } else {
            (0..num_res).rev().collect()
        };

        let mut stages = Vec::with_capacity(num_res);
        for (stage_idx, i_level) in up_levels.into_iter().enumerate() {
            let up_prefix = format!("decoder.up.{i_level}");
            let blocks = load_stage_blocks(
                &gpu,
                repo,
                &up_prefix,
                config.layers_per_block + 1,
                &mut next_cache,
            )?;
            let upsample = if has_conv_key(repo, &format!("{up_prefix}.upsample.conv")) {
                let conv = load_conv3d(
                    &gpu,
                    repo,
                    &format!("{up_prefix}.upsample.conv"),
                    next_cache(),
                )?;
                let ft = if stage_idx < num_temporal_steps { 2 } else { 1 };
                let factor = ft * 4;
                if !conv.c_out.is_multiple_of(factor) {
                    return Err(MovieRollError::Weight(format!(
                        "upsample conv out channels {} at {up_prefix} not divisible by factor \
                         {factor} (ft={ft})",
                        conv.c_out
                    )));
                }
                Some(GpuUpsampleDcae {
                    c_in: conv.c_in,
                    c_out: conv.c_out / factor,
                    ft,
                    conv,
                })
            } else {
                None
            };
            stages.push(GpuDecoderStage { blocks, upsample });
        }

        let decoder = GpuDecoder {
            conv_in,
            mid_block_1,
            mid_attn_1,
            mid_block_2,
            stages,
            norm_out: load_norm(&gpu, repo, "decoder.norm_out")?,
            conv_out: load_conv3d(&gpu, repo, "decoder.conv_out", next_cache())?,
            num_conv_caches: cache_counter,
        };

        let encoder = if has_conv_key(repo, "encoder.conv_in") {
            let mut no_cache = || None;
            let e_in = load_conv3d(&gpu, repo, "encoder.conv_in", None)?;
            let mut e_stages = Vec::with_capacity(num_res);
            for i_level in 0..num_res {
                let dp = format!("encoder.down.{i_level}");
                let blocks =
                    load_stage_blocks(&gpu, repo, &dp, config.layers_per_block, &mut no_cache)?;
                let downsample = if has_conv_key(repo, &format!("{dp}.downsample.conv")) {
                    let conv = load_conv3d(&gpu, repo, &format!("{dp}.downsample.conv"), None)?;
                    let temporal_down =
                        i_level >= (num_res.saturating_sub(1)).saturating_sub(num_temporal_steps);
                    let factor = if temporal_down { 8 } else { 4 };
                    Some(GpuDownsampleDcae {
                        c_in: conv.c_in,
                        c_out: conv.c_out * factor,
                        conv,
                    })
                } else {
                    None
                };
                e_stages.push(GpuEncoderStage { blocks, downsample });
            }
            Some(GpuEncoder {
                conv_in: e_in,
                stages: e_stages,
                mid_block_1: load_resnet(&gpu, repo, "encoder.mid.block_1", &mut no_cache)?,
                mid_attn_1: load_attn(&gpu, repo, "encoder.mid.attn_1")?,
                mid_block_2: load_resnet(&gpu, repo, "encoder.mid.block_2", &mut no_cache)?,
                norm_out: load_norm(&gpu, repo, "encoder.norm_out")?,
                conv_out: load_conv3d(&gpu, repo, "encoder.conv_out", None)?,
            })
        } else {
            None
        };

        Ok(Self {
            gpu,
            config,
            decoder,
            encoder,
            decode_arena: Mutex::new(None),
        })
    }
}

impl StreamingVae for GpuStreamingCausalVae3d {
    fn config(&self) -> &VaeConfig {
        &self.config
    }

    fn new_stream_state(&self) -> DecoderStreamState {
        DecoderStreamState::new(
            self.decoder.num_conv_caches,
            DEFAULT_STREAMING_EXACT_ATTENTION_FRAMES,
        )
    }

    fn encode_anchor_image_mode(
        &self,
        image: &RgbFrame,
        target_width: usize,
        target_height: usize,
    ) -> Result<Vec<f32>> {
        self.encode_anchor_image_mode_impl(image, target_width, target_height)
    }

    fn decode_chunk_streaming(
        &self,
        latents: &[f32],
        chunk_frames: usize,
        latent_height: usize,
        latent_width: usize,
        state: &mut DecoderStreamState,
    ) -> Result<Vec<RgbFrame>> {
        self.decode_chunk_streaming_impl(latents, chunk_frames, latent_height, latent_width, state)
    }
}

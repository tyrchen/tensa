//! Causal 3D Video VAE for Wan 2.1 (`16ch`, `4x8x8` compression, used by `Wan2.2-I2V-A14B` &
//! `Wan2.2-T2V-A14B`) and Wan 2.2 (`48ch`, `4x16x16` compression with `patch_size=2`, `AvgDown3D`,
//! and `DupUp3D`, used by `Wan2.2-TI2V-5B`) (`clade:DES-460`, §2.2).
//!
//! All activations are stored on GPU in channel-last `[T, H, W, C]` `BF16` layout so:
//! - Temporal causal caches (`CACHE_T = 2`) are zero-copy contiguous slices.
//! - `RMS_norm`, `SiLU`, residual adds, and `1×1` convolutions run directly on GPU without layout
//!   transposes.
//! - `3×3×3`, `3×1×1`, and `3×3` convolutions execute via strip-mined GPU `wan_im2col_3d_bf16` +
//!   tiled `tensa-ops` BF16 GEMM, keeping peak scratch under ~64 MiB even at 720p.
mod layers;
mod tensor;

use std::path::Path;

use tensa_core::SafetensorsRepo;

pub use self::tensor::{patchify_nhwc_f32, unpatchify_nhwc_f32};
use self::{
    layers::{
        AttentionBlock, ConvKind, ResampleBlock, ResampleMode, ResidualBlock, StageShortcut,
        VaeConv, VaeStage,
    },
    tensor::{FeatCacheSlot, VaeScratch, VaeTensor, load_bf16_buf, rmsnorm_silu_in_batch},
};
use crate::core::{Result, RgbFrame, SharedBuffer, WanError, WanGpu, WanVaeConfig, WanVaeVersion};

/// Shared encoder / decoder half of [`WanVae`].
#[derive(Debug)]
struct VaeBranch {
    conv1: VaeConv,
    stages: Vec<VaeStage>,
    mid_0: ResidualBlock,
    mid_1: AttentionBlock,
    mid_2: ResidualBlock,
    head_norm: SharedBuffer,
    head_conv: VaeConv,
    stages_before_mid: bool,
}

impl VaeBranch {
    fn load(
        gpu: &WanGpu,
        repo: &SafetensorsRepo,
        prefix: &str,
        stages: Vec<VaeStage>,
        stages_before_mid: bool,
    ) -> Result<Self> {
        Ok(Self {
            conv1: VaeConv::load(gpu, repo, &format!("{prefix}.conv1"), ConvKind::Causal3x3x3)?,
            stages,
            mid_0: ResidualBlock::load(gpu, repo, &format!("{prefix}.middle.0"))?,
            mid_1: AttentionBlock::load(gpu, repo, &format!("{prefix}.middle.1"))?,
            mid_2: ResidualBlock::load(gpu, repo, &format!("{prefix}.middle.2"))?,
            head_norm: load_bf16_buf(gpu, repo, &format!("{prefix}.head.0.gamma"))?,
            head_conv: VaeConv::load(
                gpu,
                repo,
                &format!("{prefix}.head.2"),
                ConvKind::Causal3x3x3,
            )?,
            stages_before_mid,
        })
    }

    fn memory_bytes(&self) -> usize {
        self.conv1.memory_bytes()
            + self
                .stages
                .iter()
                .map(VaeStage::memory_bytes)
                .sum::<usize>()
            + self.mid_0.memory_bytes()
            + self.mid_1.memory_bytes()
            + self.mid_2.memory_bytes()
            + self.head_norm.byte_len()
            + self.head_conv.memory_bytes()
    }

    fn cache_count(&self) -> usize {
        6 + self
            .stages
            .iter()
            .map(VaeStage::conv_cache_slots)
            .sum::<usize>()
    }

    fn forward_chunk(
        &self,
        gpu: &WanGpu,
        scratch: &mut VaeScratch,
        chunk: &VaeTensor,
        feat_cache: &mut [FeatCacheSlot],
        first_chunk: bool,
    ) -> Result<VaeTensor> {
        let mut feat_idx = 0usize;
        let mut h = self
            .conv1
            .forward_cached(gpu, scratch, chunk, feat_cache, &mut feat_idx)?;

        if self.stages_before_mid {
            for stage in &self.stages {
                h = stage.forward(gpu, scratch, h, feat_cache, &mut feat_idx, first_chunk)?;
            }
        }
        h = self
            .mid_0
            .forward(gpu, scratch, &h, feat_cache, &mut feat_idx)?;
        h = self.mid_1.forward(gpu, &h)?;
        h = self
            .mid_2
            .forward(gpu, scratch, &h, feat_cache, &mut feat_idx)?;
        if !self.stages_before_mid {
            for stage in &self.stages {
                h = stage.forward(gpu, scratch, h, feat_cache, &mut feat_idx, first_chunk)?;
            }
        }

        let mut batch = gpu.begin_batch()?;
        rmsnorm_silu_in_batch(gpu, &batch, &h, &self.head_norm, &h)?;
        let out = self.head_conv.forward_cached_in_batch(
            gpu,
            &mut batch,
            scratch,
            &h,
            feat_cache,
            &mut feat_idx,
        )?;
        scratch.finish_batch(batch)?;
        Ok(out)
    }
}

/// Loads 4 encoder or decoder stages for either flat Wan 2.1 (`{root}.{idx}`) or nested Wan 2.2
/// (`{root}.{s}.{leaf}.{k}`).
fn load_stages(
    gpu: &WanGpu,
    repo: &SafetensorsRepo,
    root: &str,
    nested_leaf: Option<&str>,
    res_per_stage: usize,
    specs: [(Option<ResampleMode>, Option<StageShortcut>); 4],
) -> Result<Vec<VaeStage>> {
    let mut stages = Vec::with_capacity(4);
    let mut flat_idx = 0usize;
    for (s, (resample_mode, shortcut)) in specs.into_iter().enumerate() {
        let mut next_key = |local_k: usize| -> String {
            match nested_leaf {
                Some(leaf) => format!("{root}.{s}.{leaf}.{local_k}"),
                None => {
                    let key = format!("{root}.{flat_idx}");
                    flat_idx += 1;
                    key
                }
            }
        };
        let mut res_blocks = Vec::with_capacity(res_per_stage);
        for k in 0..res_per_stage {
            res_blocks.push(ResidualBlock::load(gpu, repo, &next_key(k))?);
        }
        let resample = match resample_mode {
            Some(mode) => Some(ResampleBlock::load(
                gpu,
                repo,
                &next_key(res_per_stage),
                mode,
            )?),
            None => None,
        };
        stages.push(VaeStage {
            res_blocks,
            resample,
            shortcut,
        });
    }
    Ok(stages)
}

/// Complete Wan 2.1 / Wan 2.2 Causal 3D Video VAE supporting both `encode_frames` (I2V) and
/// `decode_latents` (T2V / I2V).
#[derive(Debug)]
pub struct WanVae {
    cfg: WanVaeConfig,
    encoder: VaeBranch,
    quant_conv: VaeConv,
    post_quant_conv: VaeConv,
    decoder: VaeBranch,
}

impl WanVae {
    /// Loads a Wan 2.1 (`wan_2.1_vae.safetensors`) or Wan 2.2 (`wan2.2_vae.safetensors`) VAE
    /// checkpoint onto `gpu`.
    ///
    /// # Errors
    /// Returns [`WanError::Weight`] on missing tensors or layout mismatch.
    pub fn load(gpu: &WanGpu, cfg: WanVaeConfig, path: &Path) -> Result<Self> {
        let repo = SafetensorsRepo::open_files(&[path.to_path_buf()])?;

        let quant_conv = VaeConv::load(gpu, &repo, "conv1", ConvKind::Pointwise1x1)?;
        let post_quant_conv = VaeConv::load(gpu, &repo, "conv2", ConvKind::Pointwise1x1)?;

        use ResampleMode::{Downsample2d, Downsample3d, Upsample2d, Upsample3d};
        use StageShortcut::{AvgDown, DupUp};

        let (enc_specs, dec_specs, enc_leaf, dec_leaf) = match cfg.version {
            WanVaeVersion::Wan21 => (
                [
                    (Some(Downsample2d), None),
                    (Some(Downsample3d), None),
                    (Some(Downsample3d), None),
                    (None, None),
                ],
                [
                    (Some(Upsample3d), None),
                    (Some(Upsample3d), None),
                    (Some(Upsample2d), None),
                    (None, None),
                ],
                None,
                None,
            ),
            WanVaeVersion::Wan22 => (
                [
                    (Some(Downsample2d), Some(AvgDown(160, 1, 2))),
                    (Some(Downsample3d), Some(AvgDown(320, 2, 2))),
                    (Some(Downsample3d), Some(AvgDown(640, 2, 2))),
                    (None, Some(AvgDown(640, 1, 1))),
                ],
                [
                    (Some(Upsample3d), Some(DupUp(1024, 2, 2))),
                    (Some(Upsample3d), Some(DupUp(1024, 2, 2))),
                    (Some(Upsample2d), Some(DupUp(512, 1, 2))),
                    (None, None),
                ],
                Some("downsamples"),
                Some("upsamples"),
            ),
        };

        let enc_stages = load_stages(gpu, &repo, "encoder.downsamples", enc_leaf, 2, enc_specs)?;
        let dec_stages = load_stages(gpu, &repo, "decoder.upsamples", dec_leaf, 3, dec_specs)?;
        let encoder = VaeBranch::load(gpu, &repo, "encoder", enc_stages, true)?;
        let decoder = VaeBranch::load(gpu, &repo, "decoder", dec_stages, false)?;

        let vae = Self {
            cfg,
            encoder,
            quant_conv,
            post_quant_conv,
            decoder,
        };
        tracing::info!(
            version = ?vae.cfg.version,
            z_dim = vae.cfg.z_dim,
            gpu_mib = vae.memory_bytes() / (1024 * 1024),
            "loaded Wan 3D VAE"
        );
        Ok(vae)
    }

    /// VAE configuration.
    #[must_use]
    pub const fn config(&self) -> &WanVaeConfig {
        &self.cfg
    }

    /// Total GPU weight bytes held by this VAE.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.encoder.memory_bytes()
            + self.quant_conv.memory_bytes()
            + self.post_quant_conv.memory_bytes()
            + self.decoder.memory_bytes()
    }

    /// Encodes a video clip of RGB24 frames (`num_frames == 1 || (num_frames - 1) % 4 == 0`) into
    /// normalized latents `[z_dim, t_lat, h_lat, w_lat]` (`NCTHW` FP32).
    ///
    /// For I2V first-frame conditioning on `Wan2.2-I2V-A14B`, pass a clip of `num_frames` where
    /// frame `0` is the conditioning image and frames `1..num_frames` are zero-filled (or pass
    /// `&[first_frame]` for single-frame TI2V-5B anchor encoding).
    ///
    /// # Errors
    /// Returns [`WanError`] on invalid dimensions or GPU execution error.
    pub fn encode_frames(
        &self,
        gpu: &WanGpu,
        frames: &[RgbFrame],
    ) -> Result<(Vec<f32>, usize, usize, usize)> {
        if frames.is_empty() {
            return Err(WanError::InvalidInput(
                "encode_frames requires >= 1 frame".to_owned(),
            ));
        }
        let num_frames = frames.len();
        if num_frames > 1 && !(num_frames - 1).is_multiple_of(4) {
            return Err(WanError::InvalidInput(format!(
                "Wan VAE requires 4*k+1 frames, got {num_frames}"
            )));
        }
        let (h_px, w_px, sd) = (frames[0].height, frames[0].width, self.cfg.spatial_scale);
        if !h_px.is_multiple_of(sd) || !w_px.is_multiple_of(sd) {
            return Err(WanError::InvalidInput(format!(
                "frame size {w_px}x{h_px} must be divisible by {sd}"
            )));
        }

        // Convert RGB24 [0..255] -> [-1.0, 1.0] in `[T, H, W, 3]`, then patchify for Wan 2.2.
        let px_per_frame = h_px * w_px * 3;
        let mut rgb_f32 = vec![0.0_f32; num_frames * px_per_frame];
        for (ti, frame) in frames.iter().enumerate() {
            if frame.rgb.len() != px_per_frame {
                return Err(WanError::InvalidInput(
                    "RgbFrame data length mismatch".to_owned(),
                ));
            }
            for (d, &u) in rgb_f32[ti * px_per_frame..(ti + 1) * px_per_frame]
                .iter_mut()
                .zip(&frame.rgb)
            {
                *d = (f32::from(u) / 127.5) - 1.0;
            }
        }

        let ps = self.cfg.patch_size;
        let (x_f32, h_in, w_in, c_in) = if ps > 1 {
            (
                patchify_nhwc_f32(&rgb_f32, num_frames, h_px, w_px, 3, ps),
                h_px / ps,
                w_px / ps,
                3 * ps * ps,
            )
        } else {
            (rgb_f32, h_px, w_px, 3)
        };

        let mut scratch = VaeScratch::default();
        let mut feat_cache: Vec<FeatCacheSlot> = (0..self.encoder.cache_count())
            .map(|_| FeatCacheSlot::Empty)
            .collect();

        let iter_count = 1 + (num_frames - 1) / 4;
        let frame_elems = h_in * w_in * c_in;
        let mut enc_out: Option<VaeTensor> = None;

        for i in 0..iter_count {
            let (t_start, t_end) = if i == 0 {
                (0, 1)
            } else {
                (1 + 4 * (i - 1), 1 + 4 * i)
            };
            let chunk = VaeTensor {
                buf: gpu
                    .buffer_from_f32_as_bf16(&x_f32[t_start * frame_elems..t_end * frame_elems])?,
                t: t_end - t_start,
                h: h_in,
                w: w_in,
                c: c_in,
            };
            let out_chunk =
                self.encoder
                    .forward_chunk(gpu, &mut scratch, &chunk, &mut feat_cache, i == 0)?;
            enc_out = Some(match enc_out {
                None => out_chunk,
                Some(prev) => VaeTensor::concat_t(gpu, &prev, &out_chunk)?,
            });
        }

        let enc_tensor =
            enc_out.ok_or_else(|| WanError::InvalidInput("empty encoder output".to_owned()))?;
        let moments = self
            .quant_conv
            .forward(gpu, &mut scratch, &enc_tensor, None)?;
        let (t_lat, h_lat, w_lat, z_dim) = (moments.t, moments.h, moments.w, self.cfg.z_dim);

        // Take deterministic posterior mean `mu = moments[..., 0..z_dim]` and normalize
        // `(mu - mean) / std`, converting `[T, H, W, 2*z_dim]` -> `[z_dim, T, H, W]` FP32.
        let moments_f32 = gpu.read_bf16_as_f32(&moments.buf, t_lat * h_lat * w_lat * 2 * z_dim)?;
        let mut latents = vec![0.0_f32; z_dim * t_lat * h_lat * w_lat];
        for ti in 0..t_lat {
            for hi in 0..h_lat {
                for wi in 0..w_lat {
                    let src_base = ((ti * h_lat + hi) * w_lat + wi) * (2 * z_dim);
                    for c in 0..z_dim {
                        let norm = (moments_f32[src_base + c] - self.cfg.latents_mean[c])
                            / self.cfg.latents_std[c];
                        latents[((c * t_lat + ti) * h_lat + hi) * w_lat + wi] = norm;
                    }
                }
            }
        }
        Ok((latents, t_lat, h_lat, w_lat))
    }

    /// Decodes normalized latents `[z_dim, t_lat, h_lat, w_lat]` (`NCTHW` FP32) into clamped
    /// RGB24 video frames (`num_frames = 1 + (t_lat - 1) * 4`).
    ///
    /// # Errors
    /// Returns [`WanError`] on shape mismatch or GPU execution error.
    pub fn decode_latents(
        &self,
        gpu: &WanGpu,
        latents: &[f32],
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<Vec<RgbFrame>> {
        let z_dim = self.cfg.z_dim;
        let expected = z_dim * t_lat * h_lat * w_lat;
        if latents.len() != expected {
            return Err(WanError::InvalidInput(format!(
                "decode_latents len {} != expected {}",
                latents.len(),
                expected
            )));
        }

        // Denormalize `z = z * std + mean` and transpose `[z_dim, T, H, W]` -> `[T, H, W, z_dim]`.
        let mut z_nhwc = vec![0.0_f32; expected];
        for ti in 0..t_lat {
            for hi in 0..h_lat {
                for wi in 0..w_lat {
                    let dst_base = ((ti * h_lat + hi) * w_lat + wi) * z_dim;
                    for c in 0..z_dim {
                        let val = latents[((c * t_lat + ti) * h_lat + hi) * w_lat + wi];
                        z_nhwc[dst_base + c] =
                            val * self.cfg.latents_std[c] + self.cfg.latents_mean[c];
                    }
                }
            }
        }

        let mut scratch = VaeScratch::default();
        let z_tensor = VaeTensor {
            buf: gpu.buffer_from_f32_as_bf16(&z_nhwc)?,
            t: t_lat,
            h: h_lat,
            w: w_lat,
            c: z_dim,
        };
        let post_z = self
            .post_quant_conv
            .forward(gpu, &mut scratch, &z_tensor, None)?;

        let mut feat_cache: Vec<FeatCacheSlot> = (0..self.decoder.cache_count())
            .map(|_| FeatCacheSlot::Empty)
            .collect();

        let frame_elems = h_lat * w_lat * z_dim;
        let frame_bytes = frame_elems * 2;
        let mut frames = Vec::with_capacity(1 + t_lat.saturating_sub(1) * 4);
        let ps = self.cfg.patch_size;

        for ti in 0..t_lat {
            let chunk = VaeTensor::alloc(gpu, 1, h_lat, w_lat, z_dim)?;
            let batch = gpu.begin_batch()?;
            gpu.copy_u16(
                &batch,
                post_z.buf.subslice(ti * frame_bytes, frame_bytes)?,
                chunk.buf.as_slice(),
                frame_elems,
            )?;
            batch.commit_and_wait()?;

            let dec_chunk =
                self.decoder
                    .forward_chunk(gpu, &mut scratch, &chunk, &mut feat_cache, ti == 0)?;
            let dec_f32 = gpu.read_bf16_as_f32(&dec_chunk.buf, dec_chunk.elems())?;

            let (rgb_f32, h_out, w_out) = if ps > 1 {
                (
                    unpatchify_nhwc_f32(&dec_f32, dec_chunk.t, dec_chunk.h, dec_chunk.w, 3, ps),
                    dec_chunk.h * ps,
                    dec_chunk.w * ps,
                )
            } else {
                (dec_f32, dec_chunk.h, dec_chunk.w)
            };

            let px_per_frame = h_out * w_out * 3;
            for f in 0..dec_chunk.t {
                let rgb = rgb_f32[f * px_per_frame..(f + 1) * px_per_frame]
                    .iter()
                    .map(|&v| {
                        ((v.clamp(-1.0, 1.0) + 1.0) * 127.5)
                            .round()
                            .clamp(0.0, 255.0) as u8
                    })
                    .collect();
                frames.push(RgbFrame {
                    width: w_out,
                    height: h_out,
                    rgb,
                });
            }
        }

        Ok(frames)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_invert_wan22_patchify_and_unpatchify_exactly() {
        let (t, h, w, c) = (3, 8, 12, 3);
        let input: Vec<f32> = (0..(t * h * w * c))
            .map(|i| (i as f32) * 0.125 - 4.0)
            .collect();
        let patched = patchify_nhwc_f32(&input, t, h, w, c, 2);
        assert_eq!(patched.len(), t * (h / 2) * (w / 2) * (c * 4));
        let restored = unpatchify_nhwc_f32(&patched, t, h / 2, w / 2, c, 2);
        assert_eq!(restored, input);
    }

    #[test]
    fn test_should_match_wan22_patchify_channel_order_c_r_q() {
        // Single 1x2x2x3 frame: pixel (q, r) for channel c maps to channel (c*2 + r)*2 + q.
        let mut x = vec![0.0_f32; 2 * 2 * 3];
        for q in 0..2 {
            for r in 0..2 {
                for c in 0..3 {
                    x[(q * 2 + r) * 3 + c] = (c * 100 + q * 10 + r) as f32;
                }
            }
        }
        let p = patchify_nhwc_f32(&x, 1, 2, 2, 3, 2);
        assert_eq!(p.len(), 12);
        // For c=1, r=1, q=0 -> oc = (1*2 + 1)*2 + 0 = 6 -> value = 101.0
        assert!((p[6] - 101.0).abs() < 1e-6);
        // For c=2, r=0, q=1 -> oc = (2*2 + 0)*2 + 1 = 9 -> value = 210.0
        assert!((p[9] - 210.0).abs() < 1e-6);
    }
}

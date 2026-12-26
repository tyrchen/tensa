//! Pure-GPU Channels-Last (`[T, H, W, C]`) BF16 `ConvVideoEncoder` matching
//! `ltx-2.5-video-vae-conv-bf16.safetensors` (`encoder.*`) for Image-to-Video (I2V) and
//! first/last frame conditioning.

use std::{path::Path, sync::Arc};

use half::bf16;

use crate::{
    core::{FrameImage, VideoLatentShape},
    metal_runtime::{
        LinearWeight, MetalBuffer, MetalContext, MetalOps, MetalResidencySet, SafetensorsReader,
        VaeMetalOps,
    },
    vae::VaeError,
};

/// Cap temporary `im2col` matrix at 64 MiB (`32_000_000` BF16 elements).
const MAX_IM2COL_ELEMS: usize = 32_000_000;

#[derive(Debug)]
struct Conv3dWeights {
    weight: LinearWeight,
    c_in: usize,
    c_out: usize,
}

impl Conv3dWeights {
    fn load(
        ctx: &MetalContext,
        reader: &SafetensorsReader,
        res: &mut MetalResidencySet,
        prefix: &str,
    ) -> Result<Self, VaeError> {
        let conv_prefix = format!("{prefix}.conv");
        let w_key = format!("{conv_prefix}.weight");
        let info = reader.tensor_info(&w_key).ok_or_else(|| {
            VaeError::Config(format!("missing video VAE encoder tensor '{w_key}'"))
        })?;
        if info.shape.len() != 5 {
            return Err(VaeError::Config(format!(
                "expected 5D conv3d for '{w_key}', got {:?}",
                info.shape
            )));
        }
        let weight = reader.load_conv3d_nhwc_bf16(ctx, &conv_prefix)?;
        weight.add_to_residency(res);
        Ok(Self {
            weight,
            c_out: info.shape[0],
            c_in: info.shape[1],
        })
    }

    fn try_load(
        ctx: &MetalContext,
        reader: &SafetensorsReader,
        res: &mut MetalResidencySet,
        prefix: &str,
    ) -> Result<Option<Self>, VaeError> {
        let w_key = format!("{prefix}.conv.weight");
        if reader.contains(&w_key) {
            Ok(Some(Self::load(ctx, reader, res, prefix)?))
        } else {
            Ok(None)
        }
    }
}

#[derive(Debug)]
struct EncoderResBlock3d {
    conv1: Conv3dWeights,
    conv2: Conv3dWeights,
    conv_shortcut: Option<Conv3dWeights>,
}

#[derive(Debug)]
enum DownBlock {
    ResBlocks(Vec<EncoderResBlock3d>),
    SpaceToDepth {
        conv: Conv3dWeights,
        stride: (usize, usize, usize),
        residual: bool,
    },
}

/// Convolutional 3D Video VAE Encoder (`CausalVideoAutoencoder` encoder) running Channels-Last
/// `[T, H, W, C]` BF16 on both Apple Metal and NVIDIA CUDA via `ltx-metal-runtime`.
pub struct ConvVideoEncoder {
    ctx: Arc<MetalContext>,
    ops: Arc<MetalOps>,
    vae_ops: Arc<VaeMetalOps>,
    mean: Vec<f32>,
    std: Vec<f32>,
    patch_size: usize,
    latent_channels: usize,
    conv_in: Conv3dWeights,
    down_blocks: Vec<DownBlock>,
    conv_out: Conv3dWeights,
    residency: MetalResidencySet,
}

impl std::fmt::Debug for ConvVideoEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConvVideoEncoder")
            .field("down_blocks", &self.down_blocks.len())
            .field("patch_size", &self.patch_size)
            .field("latent_channels", &self.latent_channels)
            .finish()
    }
}

impl Drop for ConvVideoEncoder {
    fn drop(&mut self) {
        self.ctx.detach_residency_set(&self.residency);
    }
}

impl ConvVideoEncoder {
    /// Loads `encoder.*` weights from `ltx-2.5-video-vae-conv-bf16.safetensors` onto GPU.
    ///
    /// # Errors
    /// Returns [`VaeError`] if checkpoint metadata or encoder tensors are missing/invalid.
    pub fn load(
        ctx: Arc<MetalContext>,
        ops: Arc<MetalOps>,
        vae_ops: Arc<VaeMetalOps>,
        path: &Path,
    ) -> Result<Self, VaeError> {
        let reader = SafetensorsReader::open_file(path)?;
        let mut residency = ctx.new_residency_set(256)?;

        let vae_cfg = parse_vae_cfg(reader.metadata())?;
        let patch_size = vae_cfg
            .get("patch_size")
            .and_then(serde_json::Value::as_u64)
            .map_or(4, |v| v as usize);
        let latent_channels = vae_cfg
            .get("latent_channels")
            .and_then(serde_json::Value::as_u64)
            .map_or(128, |v| v as usize);

        let mean = if reader.contains("per_channel_statistics.mean-of-means") {
            reader.read_f32_vec("per_channel_statistics.mean-of-means")?
        } else {
            vec![0.0_f32; latent_channels]
        };
        let std = if reader.contains("per_channel_statistics.std-of-means") {
            reader.read_f32_vec("per_channel_statistics.std-of-means")?
        } else {
            vec![1.0_f32; latent_channels]
        };

        let conv_in = Conv3dWeights::load(&ctx, &reader, &mut residency, "encoder.conv_in")?;
        let conv_out = Conv3dWeights::load(&ctx, &reader, &mut residency, "encoder.conv_out")?;

        let blocks_json = vae_cfg
            .get("encoder_blocks")
            .and_then(serde_json::Value::as_array)
            .cloned()
            .unwrap_or_default();

        let mut down_blocks = Vec::with_capacity(blocks_json.len());
        for (idx, item) in blocks_json.iter().enumerate() {
            let btype = item
                .get(0)
                .and_then(serde_json::Value::as_str)
                .unwrap_or("res_x");
            let params = item.get(1);
            let down_prefix = format!("encoder.down_blocks.{idx}");

            if btype.starts_with("res") {
                let n_layers = params
                    .and_then(|p| p.get("num_layers"))
                    .and_then(serde_json::Value::as_u64)
                    .map_or(2, |v| v as usize);
                let mut res_vec = Vec::with_capacity(n_layers);
                for r in 0..n_layers {
                    let rp = format!("{down_prefix}.res_blocks.{r}");
                    res_vec.push(EncoderResBlock3d {
                        conv1: Conv3dWeights::load(
                            &ctx,
                            &reader,
                            &mut residency,
                            &format!("{rp}.conv1"),
                        )?,
                        conv2: Conv3dWeights::load(
                            &ctx,
                            &reader,
                            &mut residency,
                            &format!("{rp}.conv2"),
                        )?,
                        conv_shortcut: Conv3dWeights::try_load(
                            &ctx,
                            &reader,
                            &mut residency,
                            &format!("{rp}.conv_shortcut"),
                        )?,
                    });
                }
                down_blocks.push(DownBlock::ResBlocks(res_vec));
            } else {
                let stride = match btype {
                    "compress_space" | "compress_space_res" => (1, 2, 2),
                    "compress_time" | "compress_time_res" => (2, 1, 1),
                    _ => (2, 2, 2),
                };
                let residual = btype.ends_with("_res");
                let conv = Conv3dWeights::load(
                    &ctx,
                    &reader,
                    &mut residency,
                    &format!("{down_prefix}.conv"),
                )?;
                down_blocks.push(DownBlock::SpaceToDepth {
                    conv,
                    stride,
                    residual,
                });
            }
        }

        residency.commit_and_request();
        ctx.attach_residency_set(&residency);

        Ok(Self {
            ctx,
            ops,
            vae_ops,
            mean,
            std,
            patch_size,
            latent_channels,
            conv_in,
            down_blocks,
            conv_out,
            residency,
        })
    }

    /// Encodes a single RGB24 [`FrameImage`] into normalized DiT latent tokens `[H_lat * W_lat *
    /// C]` (FP32) suitable for first-frame / last-frame I2V conditioning.
    ///
    /// # Errors
    /// Returns [`VaeError`] if dimensions are not divisible by 32 or GPU execution fails.
    pub fn encode_frame_tokens(
        &self,
        frame: &FrameImage,
    ) -> Result<(Vec<f32>, VideoLatentShape), VaeError> {
        self.encode_rgb24(&frame.rgb24, 1, frame.height, frame.width)
    }

    /// Encodes RGB24 pixel frames `[num_frames, height, width, 3]` into normalized DiT latent
    /// tokens `[T_lat * H_lat * W_lat * C]` (FP32).
    ///
    /// # Errors
    /// Returns [`VaeError`] on invalid pixel geometry or GPU execution failure.
    #[allow(clippy::too_many_lines)]
    pub fn encode_rgb24(
        &self,
        rgb24: &[u8],
        num_frames: usize,
        height: usize,
        width: usize,
    ) -> Result<(Vec<f32>, VideoLatentShape), VaeError> {
        let expected_bytes = num_frames
            .checked_mul(height)
            .and_then(|n| n.checked_mul(width))
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| VaeError::Config("RGB24 frame dimensions overflow".to_owned()))?;
        if num_frames == 0 || height == 0 || width == 0 || rgb24.len() != expected_bytes {
            return Err(VaeError::Config(format!(
                "expected {expected_bytes} RGB24 bytes for [{num_frames},{height},{width}], got {}",
                rgb24.len()
            )));
        }
        let ps = self.patch_size;
        if !height.is_multiple_of(ps) || !width.is_multiple_of(ps) {
            return Err(VaeError::Config(format!(
                "image resolution ({height}x{width}) must be divisible by patch_size ({ps})"
            )));
        }

        let patched_bf16 = patchify_rgb24_to_bf16(rgb24, num_frames, height, width, ps);
        let mut t = num_frames;
        let mut h = height / ps;
        let mut w = width / ps;

        let in_buf = self.ctx.buffer_from_slice(&patched_bf16)?;
        let col_buf = self.ctx.alloc_buffer(MAX_IM2COL_ELEMS * 2)?;

        let batch = self.ctx.begin_batch()?;
        let temporal_mode = 2u32; // Causal replicate padding for LTX-2.5 encoder.

        let mut cur = self.ctx.alloc_buffer(t * h * w * self.conv_in.c_out * 2)?;
        self.encode_conv3d(
            &batch,
            &in_buf,
            &self.conv_in,
            &cur,
            &col_buf,
            t,
            h,
            w,
            temporal_mode,
        )?;
        let mut c = self.conv_in.c_out;

        let mut keep_alive: Vec<MetalBuffer> = vec![in_buf];
        for block in &self.down_blocks {
            match block {
                DownBlock::ResBlocks(res_vec) => {
                    for rb in res_vec {
                        let spatial = t * h * w;
                        let tmp1 = self.ctx.alloc_buffer(spatial * c * 2)?;
                        let tmp2 = self.ctx.alloc_buffer(spatial * rb.conv1.c_out * 2)?;
                        let tmp3 = self.ctx.alloc_buffer(spatial * rb.conv2.c_out * 2)?;

                        self.vae_ops.pixel_norm_silu_nhwc_bf16(
                            &batch,
                            cur.as_slice(),
                            tmp1.as_slice(),
                            spatial,
                            c,
                            1e-6,
                        )?;
                        self.encode_conv3d(
                            &batch,
                            &tmp1,
                            &rb.conv1,
                            &tmp2,
                            &col_buf,
                            t,
                            h,
                            w,
                            temporal_mode,
                        )?;
                        self.vae_ops.pixel_norm_silu_nhwc_bf16(
                            &batch,
                            tmp2.as_slice(),
                            tmp2.as_slice(),
                            spatial,
                            rb.conv1.c_out,
                            1e-6,
                        )?;
                        self.encode_conv3d(
                            &batch,
                            &tmp2,
                            &rb.conv2,
                            &tmp3,
                            &col_buf,
                            t,
                            h,
                            w,
                            temporal_mode,
                        )?;

                        let out_c = rb.conv2.c_out;
                        let out_elems = spatial * out_c;
                        if let Some(shortcut) = &rb.conv_shortcut {
                            let sc_buf = self.ctx.alloc_buffer(out_elems * 2)?;
                            self.encode_conv3d(
                                &batch,
                                &cur,
                                shortcut,
                                &sc_buf,
                                &col_buf,
                                t,
                                h,
                                w,
                                temporal_mode,
                            )?;
                            self.ops.add_scaled(
                                &batch,
                                tmp3.as_slice(),
                                sc_buf.as_slice(),
                                sc_buf.as_slice(),
                                out_elems,
                                1.0,
                            )?;
                            keep_alive.push(cur);
                            cur = sc_buf;
                        } else if out_c == c {
                            self.ops.add_scaled(
                                &batch,
                                tmp3.as_slice(),
                                cur.as_slice(),
                                cur.as_slice(),
                                out_elems,
                                1.0,
                            )?;
                        } else {
                            keep_alive.push(cur);
                            cur = tmp3;
                            c = out_c;
                            keep_alive.push(tmp1);
                            keep_alive.push(tmp2);
                            continue;
                        }
                        c = out_c;
                        keep_alive.push(tmp1);
                        keep_alive.push(tmp2);
                        keep_alive.push(tmp3);
                    }
                }
                DownBlock::SpaceToDepth {
                    conv,
                    stride,
                    residual,
                } => {
                    // Official LTX-2 `SpaceToDepthDownsample`:
                    // 1) If `st == 2`, duplicate frame 0 (`t_pad = t + 1`).
                    // 2) Main branch: `conv(x_pad)` (`c -> conv.c_out`), then `space_to_depth`
                    //    (`conv.c_out -> conv.c_out * st * sh * sw`).
                    // 3) Residual branch (if `compress_*_res`): `space_to_depth(x_pad)` (`c -> c *
                    //    st * sh * sw`), group-average over `group_size = (c * st * sh * sw) /
                    //    c_out`, and add to main branch.
                    let (st, sh, sw) = *stride;
                    let factor = st * sh * sw;
                    let (t_in, x_in_ref) = if st == 2 {
                        let t_pad = t + 1;
                        let padded = self.ctx.alloc_buffer(t_pad * h * w * c * 2)?;
                        self.vae_ops.dup_first_frame_nhwc_bf16(
                            &batch,
                            cur.as_slice(),
                            padded.as_slice(),
                            t,
                            h * w * c,
                        )?;
                        keep_alive.push(cur);
                        cur = padded;
                        (t_pad, &cur)
                    } else {
                        (t, &cur)
                    };

                    let t_out = t_in / st;
                    let h_out = h / sh;
                    let w_out = w / sw;
                    let c_out = conv.c_out * factor;

                    let conv_buf = self.ctx.alloc_buffer(t_in * h * w * conv.c_out * 2)?;
                    self.encode_conv3d(
                        &batch,
                        x_in_ref,
                        conv,
                        &conv_buf,
                        &col_buf,
                        t_in,
                        h,
                        w,
                        temporal_mode,
                    )?;

                    let next = self.ctx.alloc_buffer(t_out * h_out * w_out * c_out * 2)?;
                    self.vae_ops.space_to_depth_3d_nhwc_bf16(
                        &batch,
                        conv_buf.as_slice(),
                        next.as_slice(),
                        conv.c_out,
                        t_in,
                        h,
                        w,
                        *stride,
                        false,
                    )?;
                    keep_alive.push(conv_buf);

                    if *residual {
                        let s2d_res_c = c * factor;
                        let group_size = s2d_res_c / c_out;
                        let res_s2d = self
                            .ctx
                            .alloc_buffer(t_out * h_out * w_out * s2d_res_c * 2)?;
                        self.vae_ops.space_to_depth_3d_nhwc_bf16(
                            &batch,
                            x_in_ref.as_slice(),
                            res_s2d.as_slice(),
                            c,
                            t_in,
                            h,
                            w,
                            *stride,
                            false,
                        )?;
                        self.vae_ops.channel_group_mean_add_nhwc_bf16(
                            &batch,
                            next.as_slice(),
                            res_s2d.as_slice(),
                            t_out * h_out * w_out,
                            c_out,
                            group_size,
                        )?;
                        keep_alive.push(res_s2d);
                    }

                    keep_alive.push(cur);
                    cur = next;
                    c = c_out;
                    t = t_out;
                    h = h_out;
                    w = w_out;
                }
            }
        }

        // Final PixelNorm + SiLU -> conv_out
        let spatial = t * h * w;
        let norm_buf = self.ctx.alloc_buffer(spatial * c * 2)?;
        let out_c = self.conv_out.c_out;
        let out_buf = self.ctx.alloc_buffer(spatial * out_c * 2)?;
        self.vae_ops.pixel_norm_silu_nhwc_bf16(
            &batch,
            cur.as_slice(),
            norm_buf.as_slice(),
            spatial,
            c,
            1e-6,
        )?;
        self.encode_conv3d(
            &batch,
            &norm_buf,
            &self.conv_out,
            &out_buf,
            &col_buf,
            t,
            h,
            w,
            temporal_mode,
        )?;
        batch.commit_and_wait()?;
        drop(keep_alive);
        drop(norm_buf);
        drop(cur);
        drop(col_buf);

        let raw_bf16: Vec<bf16> = out_buf.read_vec(0, spatial * out_c)?;
        let latent_tokens = normalize_latent_tokens(
            &raw_bf16,
            spatial,
            out_c,
            self.latent_channels,
            &self.mean,
            &self.std,
        )?;

        let shape = VideoLatentShape {
            batch: 1,
            channels: self.latent_channels,
            frames: t,
            height: h,
            width: w,
        };
        Ok((latent_tokens, shape))
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_conv3d(
        &self,
        batch: &crate::metal_runtime::CommandBatch,
        x: &MetalBuffer,
        conv: &Conv3dWeights,
        y: &MetalBuffer,
        col_buf: &MetalBuffer,
        t: usize,
        h: usize,
        w: usize,
        temporal_pad_mode: u32,
    ) -> Result<(), VaeError> {
        let total_m = t * h * w;
        let k_dim = 27 * conv.c_in;
        let max_chunk_m = (MAX_IM2COL_ELEMS / k_dim).max(1);
        let mut m_start = 0;
        while m_start < total_m {
            let m_count = (total_m - m_start).min(max_chunk_m);
            let col_slice = col_buf.subslice(0, m_count * k_dim * 2)?;
            self.vae_ops.im2col_3d_nhwc_bf16(
                batch,
                x.as_slice(),
                col_slice,
                t,
                h,
                w,
                conv.c_in,
                m_start,
                m_count,
                temporal_pad_mode,
            )?;
            let y_slice = y.subslice(m_start * conv.c_out * 2, m_count * conv.c_out * 2)?;
            self.ops
                .linear_pre_rotated(batch, col_slice, &conv.weight, y_slice, m_count)?;
            m_start += m_count;
        }
        Ok(())
    }
}

/// Patchifies packed RGB24 frames `[T, H, W, 3]` into Channels-Last BF16
/// `[T, H / ps, W / ps, 3 * ps * ps]` scaled to `[-1.0, 1.0]`.
#[must_use]
pub fn patchify_rgb24_to_bf16(
    rgb24: &[u8],
    t: usize,
    px_h: usize,
    px_w: usize,
    ps: usize,
) -> Vec<bf16> {
    let h = px_h / ps;
    let w = px_w / ps;
    let out_c = 3 * ps * ps;
    let mut patched = vec![bf16::ZERO; t * h * w * out_c];
    for ft in 0..t {
        for hi in 0..h {
            for wi in 0..w {
                let dst_base = ((ft * h + hi) * w + wi) * out_c;
                for ph in 0..ps {
                    let y_px = hi * ps + ph;
                    for pw in 0..ps {
                        let x_px = wi * ps + pw;
                        let src = ((ft * px_h + y_px) * px_w + x_px) * 3;
                        for ci in 0..3 {
                            let val = (f32::from(rgb24[src + ci]) / 127.5) - 1.0;
                            // Official LTX-2 `video_vae/ops.py::patchify` (exact inverse of
                            // `video_decoder.rs::unpatchify`): `pw` precedes `ph`.
                            let patch_idx = (ci * ps + pw) * ps + ph;
                            patched[dst_base + patch_idx] = bf16::from_f32(val);
                        }
                    }
                }
            }
        }
    }
    patched
}

/// Extracts mean channels `[0..latent_ch]` from encoder output `[spatial, out_c]` BF16 and
/// normalizes with `(x - mean) / std` into FP32 DiT tokens `[spatial * latent_ch]`.
///
/// # Errors
/// Returns [`VaeError::Config`] if `out_c < latent_ch` or buffer length mismatches.
pub fn normalize_latent_tokens(
    raw_bf16: &[bf16],
    spatial: usize,
    out_c: usize,
    latent_ch: usize,
    mean: &[f32],
    std: &[f32],
) -> Result<Vec<f32>, VaeError> {
    if out_c < latent_ch || raw_bf16.len() != spatial * out_c {
        return Err(VaeError::Config(format!(
            "encoder output mismatch: len={} spatial={spatial} out_c={out_c} latent_ch={latent_ch}",
            raw_bf16.len()
        )));
    }
    let mut out = vec![0.0_f32; spatial * latent_ch];
    for s in 0..spatial {
        let src_off = s * out_c;
        let dst_off = s * latent_ch;
        for ci in 0..latent_ch {
            let m = mean.get(ci).copied().unwrap_or(0.0);
            let sd = std.get(ci).copied().unwrap_or(1.0);
            let inv_sd = if sd.abs() > 1e-12 { 1.0 / sd } else { 1.0 };
            out[dst_off + ci] = (raw_bf16[src_off + ci].to_f32() - m) * inv_sd;
        }
    }
    Ok(out)
}

fn parse_vae_cfg(
    metadata: &std::collections::HashMap<String, serde_json::Value>,
) -> Result<serde_json::Value, VaeError> {
    let raw = metadata
        .get("config")
        .ok_or_else(|| VaeError::Config("missing '__metadata__.config' in video VAE".to_owned()))?;
    let root: serde_json::Value = if let Some(s) = raw.as_str() {
        serde_json::from_str(s)
            .map_err(|e| VaeError::Config(format!("invalid video VAE config JSON: {e}")))?
    } else {
        raw.clone()
    };
    Ok(root.get("vae").cloned().unwrap_or(root))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn patchify_maps_black_gray_white_correctly() {
        let mut rgb = vec![0u8; 4 * 4 * 3];
        // Pixel (y=0, x=0) = black (0), pixel (y=0, x=1) = white (255)
        rgb[3] = 255;
        rgb[4] = 255;
        rgb[5] = 255;
        let patched = patchify_rgb24_to_bf16(&rgb, 1, 4, 4, 4);
        assert_eq!(patched.len(), 48);
        // Official LTX-2 patchify: `(ci * ps + pw) * ps + ph`
        // (y=0, x=0) -> idx 0; (y=0, x=1) -> idx 4
        assert!((patched[0].to_f32() - (-1.0)).abs() < 1e-2);
        assert!((patched[4].to_f32() - 1.0).abs() < 1e-2);
    }

    #[test]
    #[ignore = "requires local LTX-2.5 VAE checkpoint"]
    #[allow(clippy::disallowed_methods)]
    fn real_weight_encode_decode_roundtrip_psnr() {
        use std::path::PathBuf;

        use crate::metal_runtime::{MetalContext, MetalOps, VaeMetalOps};

        let vae_path = PathBuf::from(std::env::var("LTX_VAE_PATH").unwrap_or_else(|_| {
            "/Users/tchen/.cache/huggingface/hub/models--Lightricks--LTX-2.5/snapshots/\
             69ecadd4932572caf956135d41cbcdbd697aa442/vae/ltx-2.5-video-vae-conv-bf16.safetensors"
                .to_owned()
        }));
        let ctx = Arc::new(MetalContext::new().unwrap());
        let ops = Arc::new(MetalOps::new(ctx.clone()).unwrap());
        let vae_ops = Arc::new(VaeMetalOps::new(ctx.clone()).unwrap());
        let enc =
            ConvVideoEncoder::load(ctx.clone(), ops.clone(), vae_ops.clone(), &vae_path).unwrap();
        let dec = crate::vae::ConvVideoDecoder::load(ctx, ops, vae_ops, &vae_path).unwrap();

        let (w, h, rgb) = if let Ok(ppm_path) = std::env::var("LTX_TEST_PPM") {
            let bytes = std::fs::read(&ppm_path).unwrap();
            let mut pos = 0usize;
            let mut header_tokens = Vec::new();
            while header_tokens.len() < 4 {
                while bytes[pos].is_ascii_whitespace() {
                    pos += 1;
                }
                let start = pos;
                while !bytes[pos].is_ascii_whitespace() {
                    pos += 1;
                }
                header_tokens.push(std::str::from_utf8(&bytes[start..pos]).unwrap().to_owned());
            }
            pos += 1; // single whitespace byte after maxval
            let w: usize = header_tokens[1].parse().unwrap();
            let h: usize = header_tokens[2].parse().unwrap();
            (w, h, bytes[pos..pos + w * h * 3].to_vec())
        } else {
            let (w, h) = (384usize, 256usize);
            let mut rgb = vec![0u8; w * h * 3];
            for y in 0..h {
                for x in 0..w {
                    let i = (y * w + x) * 3;
                    rgb[i] = ((x * 255) / w) as u8;
                    rgb[i + 1] = ((y * 255) / h) as u8;
                    rgb[i + 2] = 128;
                }
            }
            (w, h, rgb)
        };

        let (tokens, shape) = enc.encode_rgb24(&rgb, 1, h, w).unwrap();
        let min_v = tokens.iter().copied().fold(f32::INFINITY, f32::min);
        let max_v = tokens.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mean_v = tokens.iter().sum::<f32>() / tokens.len() as f32;
        eprintln!("encoded shape={shape:?} latent min={min_v:.3} max={max_v:.3} mean={mean_v:.3}");

        let spatial = shape.frames * shape.height * shape.width;
        let mut cthw = vec![0.0_f32; shape.channels * spatial];
        for s in 0..spatial {
            for ci in 0..shape.channels {
                cthw[ci * spatial + s] = tokens[s * shape.channels + ci];
            }
        }
        let decoded = dec.decode(&cthw, shape).unwrap();
        assert_eq!(decoded.width, w);
        assert_eq!(decoded.height, h);

        let mse: f64 = rgb
            .iter()
            .zip(decoded.rgb24.iter())
            .map(|(&a, &b)| {
                let d = f64::from(a) - f64::from(b);
                d * d
            })
            .sum::<f64>()
            / rgb.len() as f64;
        let psnr = 10.0 * (255.0_f64 * 255.0 / mse.max(1e-12)).log10();
        eprintln!("VAE encode->decode roundtrip MSE={mse:.2} PSNR={psnr:.2} dB");

        if let Ok(out_ppm) = std::env::var("LTX_OUT_PPM") {
            let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
            out.extend_from_slice(&decoded.rgb24);
            std::fs::write(&out_ppm, out).unwrap();
        }
        assert!(psnr > 25.0, "VAE roundtrip PSNR too low: {psnr:.2} dB");
    }

    #[test]
    fn normalize_latent_tokens_extracts_mean_channels() {
        // 2 spatial positions, out_c = 4 (2 mean + 2 logvar), latent_ch = 2
        let raw = vec![
            bf16::from_f32(3.0),
            bf16::from_f32(5.0),
            bf16::from_f32(99.0),
            bf16::from_f32(99.0),
            bf16::from_f32(1.0),
            bf16::from_f32(1.0),
            bf16::from_f32(99.0),
            bf16::from_f32(99.0),
        ];
        let mean = vec![1.0, 1.0];
        let std = vec![2.0, 4.0];
        let out = normalize_latent_tokens(&raw, 2, 4, 2, &mean, &std).unwrap();
        assert_eq!(out.len(), 4);
        assert!((out[0] - 1.0).abs() < 1e-2);
        assert!((out[1] - 1.0).abs() < 1e-2);
        assert!(out[2].abs() < 1e-2);
        assert!(out[3].abs() < 1e-2);
    }
}

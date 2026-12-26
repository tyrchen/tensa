//! Pure-Metal Channels-Last (`[T, H, W, C]`) BF16 + Metal 4 NAX `ConvVideoDecoder`
//! matching `ltx-2.5-video-vae-conv-bf16.safetensors` (`clade:DES-419`, `clade:DES-421`).

use std::{path::Path, sync::Arc};

use half::bf16;

use crate::{
    core::VideoLatentShape,
    metal_runtime::{
        LinearWeight, MetalBuffer, MetalContext, MetalOps, MetalResidencySet, SafetensorsReader,
        VaeMetalOps,
    },
    vae::VaeError,
};

/// Cap temporary `im2col` matrix at 64 MiB (`32_000_000` BF16 elements).
const MAX_IM2COL_ELEMS: usize = 32_000_000;

/// Decoded RGB24 video frame sequence `[num_frames][height * width * 3]`.
#[derive(Debug, Clone)]
pub struct DecodedVideoFrames {
    /// Number of pixel frames (`1 + (latent_frames - 1) * 8`).
    pub num_frames: usize,
    /// Pixel height.
    pub height: usize,
    /// Pixel width.
    pub width: usize,
    /// Packed RGB24 bytes (`num_frames * height * width * 3`).
    pub rgb24: Vec<u8>,
}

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
        let info = reader
            .tensor_info(&w_key)
            .ok_or_else(|| VaeError::Config(format!("missing video VAE tensor '{w_key}'")))?;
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
}

#[derive(Debug)]
struct ResBlock3dPixelNorm {
    conv1: Conv3dWeights,
    conv2: Conv3dWeights,
}

#[derive(Debug)]
enum UpBlock {
    ResBlocks(Vec<ResBlock3dPixelNorm>),
    DepthToSpace {
        conv: Conv3dWeights,
        stride: (usize, usize, usize),
        c_out: usize,
    },
}

/// Convolutional 3D Video VAE Decoder (`CausalVideoAutoencoder`, `patch_size = 4`, `pixel_norm`)
/// running Channels-Last `[T, H, W, C]` BF16 with chunked `im2col` + Metal 4 NAX BF16 GEMM.
pub struct ConvVideoDecoder {
    ctx: Arc<MetalContext>,
    ops: Arc<MetalOps>,
    vae_ops: Arc<VaeMetalOps>,
    mean: Vec<f32>,
    std: Vec<f32>,
    patch_size: usize,
    causal: bool,
    conv_in: Conv3dWeights,
    up_blocks: Vec<UpBlock>,
    conv_out: Conv3dWeights,
    residency: MetalResidencySet,
}

impl std::fmt::Debug for ConvVideoDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConvVideoDecoder")
            .field("up_blocks", &self.up_blocks.len())
            .field("patch_size", &self.patch_size)
            .field("causal", &self.causal)
            .finish()
    }
}

impl Drop for ConvVideoDecoder {
    fn drop(&mut self) {
        self.ctx.detach_residency_set(&self.residency);
    }
}

impl ConvVideoDecoder {
    /// Loads `ltx-2.5-video-vae-conv-bf16.safetensors` onto Metal GPU.
    ///
    /// # Errors
    /// Returns [`VaeError`] if checkpoint metadata or tensors are invalid.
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
        let causal = vae_cfg
            .get("causal_decoder")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let latent_ch = vae_cfg
            .get("latent_channels")
            .and_then(serde_json::Value::as_u64)
            .map_or(128, |v| v as usize);

        let mean = if reader.contains("per_channel_statistics.mean-of-means") {
            reader.read_f32_vec("per_channel_statistics.mean-of-means")?
        } else {
            vec![0.0_f32; latent_ch]
        };
        let std = if reader.contains("per_channel_statistics.std-of-means") {
            reader.read_f32_vec("per_channel_statistics.std-of-means")?
        } else {
            vec![1.0_f32; latent_ch]
        };

        let conv_in = Conv3dWeights::load(&ctx, &reader, &mut residency, "decoder.conv_in")?;
        let conv_out = Conv3dWeights::load(&ctx, &reader, &mut residency, "decoder.conv_out")?;

        // Parse decoder_blocks in reversed order matching `decoder.up_blocks.{0..}`.
        let mut up_blocks = Vec::new();
        let blocks_json = vae_cfg
            .get("decoder_blocks")
            .and_then(serde_json::Value::as_array)
            .cloned()
            .unwrap_or_default();

        for (idx, item) in blocks_json.iter().rev().enumerate() {
            let btype = item
                .get(0)
                .and_then(serde_json::Value::as_str)
                .unwrap_or("res_x");
            let params = item.get(1);
            let up_prefix = format!("decoder.up_blocks.{idx}");

            if btype.starts_with("res") {
                let n_layers = params
                    .and_then(|p| p.get("num_layers"))
                    .and_then(serde_json::Value::as_u64)
                    .map_or(2, |v| v as usize);
                let mut res_vec = Vec::with_capacity(n_layers);
                for r in 0..n_layers {
                    let rp = format!("{up_prefix}.res_blocks.{r}");
                    res_vec.push(ResBlock3dPixelNorm {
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
                    });
                }
                up_blocks.push(UpBlock::ResBlocks(res_vec));
            } else {
                let stride = match btype {
                    "compress_space" | "compress_space_res" => (1, 2, 2),
                    "compress_time" | "compress_time_res" => (2, 1, 1),
                    _ => (2, 2, 2),
                };
                let conv = Conv3dWeights::load(
                    &ctx,
                    &reader,
                    &mut residency,
                    &format!("{up_prefix}.conv"),
                )?;
                let factor = stride.0 * stride.1 * stride.2;
                let c_out = conv.c_out / factor;
                up_blocks.push(UpBlock::DepthToSpace {
                    conv,
                    stride,
                    c_out,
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
            causal,
            conv_in,
            up_blocks,
            conv_out,
            residency,
        })
    }

    /// Total GPU weight bytes pinned in this decoder's residency set.
    #[must_use]
    pub const fn weight_bytes(&self) -> usize {
        self.residency.total_bytes() as usize
    }

    /// Reads `(mean-of-means, std-of-means)` per-channel statistics from a Video VAE checkpoint
    /// without allocating GPU decoder weights (used around `SpatialLatentUpsampler` in Stage 2).
    ///
    /// # Errors
    /// Returns [`VaeError`] if the checkpoint cannot be opened.
    pub fn read_per_channel_stats(path: &Path) -> Result<(Vec<f32>, Vec<f32>), VaeError> {
        let reader = SafetensorsReader::open_file(path)?;
        let mean = if reader.contains("per_channel_statistics.mean-of-means") {
            reader.read_f32_vec("per_channel_statistics.mean-of-means")?
        } else {
            vec![0.0_f32; 128]
        };
        let std = if reader.contains("per_channel_statistics.std-of-means") {
            reader.read_f32_vec("per_channel_statistics.std-of-means")?
        } else {
            vec![1.0_f32; 128]
        };
        Ok((mean, std))
    }

    /// Decodes a video latent `[C, T, H, W]` (FP32) into RGB24 pixel frames.
    /// Automatically applies spatial tiling (`tile_hw = 8`, overlap = 2) when `H > 12 || W > 12`
    /// so peak GPU memory stays under ~3 GiB even at `1024x1536`.
    ///
    /// # Errors
    /// Returns [`VaeError`] on shape mismatch or GPU error.
    pub fn decode(
        &self,
        latent_cthw: &[f32],
        shape: VideoLatentShape,
    ) -> Result<DecodedVideoFrames, VaeError> {
        let (c, t, h, w) = (shape.channels, shape.frames, shape.height, shape.width);
        if latent_cthw.len() != c * t * h * w {
            return Err(VaeError::Config(format!(
                "video VAE input len {} != [{c},{t},{h},{w}]",
                latent_cthw.len()
            )));
        }

        // Denormalize latent channels using per-channel statistics.
        let mut denorm = vec![0.0_f32; latent_cthw.len()];
        let spatial = t * h * w;
        for ci in 0..c {
            let m = self.mean.get(ci).copied().unwrap_or(0.0);
            let s = self.std.get(ci).copied().unwrap_or(1.0);
            let off = ci * spatial;
            for i in 0..spatial {
                denorm[off + i] = latent_cthw[off + i] * s + m;
            }
        }

        // Untiled decode up to 768x768 (24x24 latent -> ~1.8 GiB total GPU footprint on Apple
        // Silicon); larger resolutions (e.g. 1024x1536) automatically use large spatial tiles with
        // feathering.
        if h <= 24 && w <= 24 {
            return self.decode_tile(&denorm, c, t, h, w);
        }

        // Spatial tiling with linear complementary feathering.
        self.decode_tiled_spatial(&denorm, c, t, h, w, 20, 4)
    }

    /// Streams decoded RGB24 pixel frames in temporal windows to `on_chunk` (`clade:DES-421` P2.3),
    /// overlapping Video VAE execution with downstream hardware VideoToolbox encoding and capping
    /// peak frame-buffer memory on long videos (`97f` / `121f+`).
    ///
    /// Returns `(total_pixel_frames, pixel_height, pixel_width)`.
    ///
    /// # Errors
    /// Returns [`VaeError`] on shape mismatch, GPU error, or callback error.
    pub fn decode_streaming<F>(
        &self,
        latent_cthw: &[f32],
        shape: VideoLatentShape,
        mut on_chunk: F,
    ) -> Result<(usize, usize, usize), VaeError>
    where
        F: FnMut(&[u8]) -> Result<(), VaeError>,
    {
        let (c, t, h, w) = (shape.channels, shape.frames, shape.height, shape.width);
        if latent_cthw.len() != c * t * h * w {
            return Err(VaeError::Config(format!(
                "video VAE input len {} != [{c},{t},{h},{w}]",
                latent_cthw.len()
            )));
        }

        // Short videos (<= 49 pixel frames, t <= 7) decode in a single pass with zero temporal
        // seam.
        if t <= 7 {
            let decoded = self.decode(latent_cthw, shape)?;
            on_chunk(&decoded.rgb24)?;
            return Ok((decoded.num_frames, decoded.height, decoded.width));
        }

        let s_t = self.temporal_scale();
        let windows = compute_temporal_windows(t, 4, s_t);
        let mut total_frames = 0usize;
        let mut out_h = 0usize;
        let mut out_w = 0usize;

        for win in windows {
            let win_t = win.lat_end - win.lat_start;
            let mut sub = vec![0.0_f32; c * win_t * h * w];
            let hw = h * w;
            for ci in 0..c {
                for lt in 0..win_t {
                    let src_off = (ci * t + (win.lat_start + lt)) * hw;
                    let dst_off = (ci * win_t + lt) * hw;
                    sub[dst_off..dst_off + hw].copy_from_slice(&latent_cthw[src_off..src_off + hw]);
                }
            }
            let sub_shape = VideoLatentShape {
                batch: shape.batch,
                channels: c,
                frames: win_t,
                height: h,
                width: w,
            };
            let decoded = self.decode(&sub, sub_shape)?;
            out_h = decoded.height;
            out_w = decoded.width;
            let frame_bytes = out_h * out_w * 3;
            let lo = win.px_lo * frame_bytes;
            let hi = win.px_hi * frame_bytes;
            on_chunk(&decoded.rgb24[lo..hi])?;
            total_frames += win.px_hi - win.px_lo;
        }

        Ok((total_frames, out_h, out_w))
    }

    fn temporal_scale(&self) -> usize {
        let mut s_t = 1usize;
        for blk in &self.up_blocks {
            if let UpBlock::DepthToSpace { stride, .. } = blk {
                s_t *= stride.0;
            }
        }
        s_t
    }

    /// Encodes a 3x3x3 Conv3D on Channels-Last `[T, H, W, C_in]` BF16 via chunked
    /// `im2col_3d_nhwc_bf16` + BF16 GEMM (`tensa-ops` Metal 4 NAX / CUDA SM80 TC) into the
    /// caller's serial [`crate::metal_runtime::CommandBatch`] without intermediate GPU waits.
    #[allow(clippy::too_many_arguments)]
    fn encode_conv3d_nax(
        &self,
        batch: &crate::metal_runtime::CommandBatch,
        x: &MetalBuffer,
        conv: &Conv3dWeights,
        y: &MetalBuffer,
        col_buf: &MetalBuffer,
        t: usize,
        h: usize,
        w: usize,
        temporal_mode: u32,
    ) -> Result<(), VaeError> {
        let total_m = t * h * w;
        let k_dim = 27 * conv.c_in;
        let max_m = (col_buf.byte_len() / (2 * k_dim)).max(1);

        let mut m_start = 0usize;
        while m_start < total_m {
            let m_count = (total_m - m_start).min(max_m);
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
                temporal_mode,
            )?;
            let out_slice = y.subslice(m_start * conv.c_out * 2, m_count * conv.c_out * 2)?;
            self.ops
                .linear_pre_rotated(batch, col_slice, &conv.weight, out_slice, m_count)?;
            m_start += m_count;
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn decode_tile(
        &self,
        denorm_cthw: &[f32],
        c_in: usize,
        mut t: usize,
        mut h: usize,
        mut w: usize,
    ) -> Result<DecodedVideoFrames, VaeError> {
        let temporal_mode = if self.causal { 2u32 } else { 1u32 };

        // Keep all intermediate buffers alive until the single unretained command batch finishes.
        let mut keep_alive: Vec<MetalBuffer> = Vec::new();

        // Single reusable 64 MiB im2col scratch buffer for the entire decode pass.
        let col_buf = self.ctx.alloc_buffer(MAX_IM2COL_ELEMS * 2)?;
        let spatial0 = t * h * w;
        let x0_f32 = self.ctx.buffer_from_slice(denorm_cthw)?;
        let x0 = self.ctx.alloc_buffer(spatial0 * c_in * 2)?;

        let mut c = self.conv_in.c_out;
        let mut cur = self.ctx.alloc_buffer(t * h * w * c * 2)?;

        let batch = self.ctx.begin_unretained_batch()?;
        self.vae_ops.cthw_f32_to_thwc_bf16(
            &batch,
            x0_f32.as_slice(),
            x0.as_slice(),
            c_in,
            spatial0,
        )?;
        self.encode_conv3d_nax(
            &batch,
            &x0,
            &self.conv_in,
            &cur,
            &col_buf,
            t,
            h,
            w,
            temporal_mode,
        )?;
        keep_alive.push(x0_f32);
        keep_alive.push(x0);

        for blk in &self.up_blocks {
            match blk {
                UpBlock::ResBlocks(res_vec) => {
                    let spatial = t * h * w;
                    let elems = spatial * c;
                    let tmp1 = self.ctx.alloc_buffer(elems * 2)?;
                    let tmp2 = self.ctx.alloc_buffer(elems * 2)?;
                    for rb in res_vec {
                        self.vae_ops.pixel_norm_silu_nhwc_bf16(
                            &batch,
                            cur.as_slice(),
                            tmp1.as_slice(),
                            spatial,
                            c,
                            1e-6,
                        )?;
                        self.encode_conv3d_nax(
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
                            c,
                            1e-6,
                        )?;
                        self.encode_conv3d_nax(
                            &batch,
                            &tmp2,
                            &rb.conv2,
                            &tmp1,
                            &col_buf,
                            t,
                            h,
                            w,
                            temporal_mode,
                        )?;
                        self.ops.add_scaled(
                            &batch,
                            tmp1.as_slice(),
                            cur.as_slice(),
                            cur.as_slice(),
                            elems,
                            1.0,
                        )?;
                    }
                    keep_alive.push(tmp1);
                    keep_alive.push(tmp2);
                }
                UpBlock::DepthToSpace {
                    conv,
                    stride,
                    c_out,
                } => {
                    let (st, sh, sw) = *stride;
                    let conv_out_buf = self.ctx.alloc_buffer(t * h * w * conv.c_out * 2)?;
                    let t_out = if st > 1 { t * st - (st - 1) } else { t };
                    let h_out = h * sh;
                    let w_out = w * sw;
                    let next = self.ctx.alloc_buffer(t_out * h_out * w_out * *c_out * 2)?;
                    self.encode_conv3d_nax(
                        &batch,
                        &cur,
                        conv,
                        &conv_out_buf,
                        &col_buf,
                        t,
                        h,
                        w,
                        temporal_mode,
                    )?;
                    self.vae_ops.depth_to_space_3d_nhwc_bf16(
                        &batch,
                        conv_out_buf.as_slice(),
                        next.as_slice(),
                        *c_out,
                        t,
                        h,
                        w,
                        *stride,
                        true,
                    )?;
                    keep_alive.push(conv_out_buf);
                    keep_alive.push(cur);
                    cur = next;
                    c = *c_out;
                    t = t_out;
                    h = h_out;
                    w = w_out;
                }
            }
        }

        // Final PixelNorm + SiLU -> conv_out -> unpatchify(patch_size)
        let spatial = t * h * w;
        let norm_buf = self.ctx.alloc_buffer(spatial * c * 2)?;
        let out_c = self.conv_out.c_out;
        let patched_buf = self.ctx.alloc_buffer(spatial * out_c * 2)?;
        self.vae_ops.pixel_norm_silu_nhwc_bf16(
            &batch,
            cur.as_slice(),
            norm_buf.as_slice(),
            spatial,
            c,
            1e-6,
        )?;
        self.encode_conv3d_nax(
            &batch,
            &norm_buf,
            &self.conv_out,
            &patched_buf,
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

        let patched: Vec<bf16> = patched_buf.read_vec(0, spatial * out_c)?;
        let ps = self.patch_size;
        let px_h = h * ps;
        let px_w = w * ps;
        let mut rgb24 = vec![0u8; t * px_h * px_w * 3];

        // Unpatchify Channels-Last `[T, H, W, 3 * ps * ps]` -> `[T, H * ps, W * ps, 3]` RGB24.
        for ft in 0..t {
            for hi in 0..h {
                for wi in 0..w {
                    let pix_base = ((ft * h + hi) * w + wi) * out_c;
                    for ph in 0..ps {
                        let y_px = hi * ps + ph;
                        for pw in 0..ps {
                            let x_px = wi * ps + pw;
                            let dst = ((ft * px_h + y_px) * px_w + x_px) * 3;
                            for ch in 0..3 {
                                // Official LTX-2 `video_vae/ops.py::unpatchify`:
                                // `rearrange(x, "b (c p r q) f h w -> b c (f p) (h q) (w r)")`
                                // where `r` (width `pw`) precedes `q` (height `ph`).
                                let pc = (ch * ps + pw) * ps + ph;
                                let val = (patched[pix_base + pc].to_f32().clamp(-1.0, 1.0) * 0.5
                                    + 0.5)
                                    * 255.0;
                                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                                {
                                    rgb24[dst + ch] = val.round().clamp(0.0, 255.0) as u8;
                                }
                            }
                        }
                    }
                }
            }
        }

        Ok(DecodedVideoFrames {
            num_frames: t,
            height: px_h,
            width: px_w,
            rgb24,
        })
    }

    #[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
    fn decode_tiled_spatial(
        &self,
        denorm: &[f32],
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        tile: usize,
        overlap: usize,
    ) -> Result<DecodedVideoFrames, VaeError> {
        let step = (tile - overlap).max(1);
        let h_starts = tile_starts(h, tile, step);
        let w_starts = tile_starts(w, tile, step);

        // Compute spatial/temporal scale from decoder blocks.
        let mut s_t = 1usize;
        let mut s_h = self.patch_size;
        let mut s_w = self.patch_size;
        for blk in &self.up_blocks {
            if let UpBlock::DepthToSpace { stride, .. } = blk {
                s_t *= stride.0;
                s_h *= stride.1;
                s_w *= stride.2;
            }
        }
        let out_t = if s_t > 1 { 1 + (t - 1) * s_t } else { t };
        let out_h = h * s_h;
        let out_w = w * s_w;
        let mut accum = vec![0.0_f32; out_t * out_h * out_w * 3];
        let mut weights = vec![0.0_f32; out_h * out_w];

        for &hs in &h_starts {
            let he = (hs + tile).min(h);
            let th = he - hs;
            for &ws in &w_starts {
                let we = (ws + tile).min(w);
                let tw = we - ws;

                let mut sub = vec![0.0_f32; c * t * th * tw];
                for ci in 0..c {
                    for ti in 0..t {
                        for hi in 0..th {
                            let src = ((ci * t + ti) * h + (hs + hi)) * w + ws;
                            let dst = ((ci * t + ti) * th + hi) * tw;
                            sub[dst..dst + tw].copy_from_slice(&denorm[src..src + tw]);
                        }
                    }
                }

                let tile_rgb = self.decode_tile(&sub, c, t, th, tw)?;
                let ph0 = hs * s_h;
                let pw0 = ws * s_w;
                let feather_h = (overlap * s_h) as f32;
                let feather_w = (overlap * s_w) as f32;

                for y in 0..tile_rgb.height {
                    let wy = feather_weight(y, tile_rgb.height, hs > 0, he < h, feather_h);
                    for x in 0..tile_rgb.width {
                        let wx = feather_weight(x, tile_rgb.width, ws > 0, we < w, feather_w);
                        let wt = wy * wx;
                        let gy = ph0 + y;
                        let gx = pw0 + x;
                        weights[gy * out_w + gx] += wt;
                        for ft in 0..tile_rgb.num_frames {
                            let src = ((ft * tile_rgb.height + y) * tile_rgb.width + x) * 3;
                            let dst = ((ft * out_h + gy) * out_w + gx) * 3;
                            for ch in 0..3 {
                                accum[dst + ch] += f32::from(tile_rgb.rgb24[src + ch]) * wt;
                            }
                        }
                    }
                }
            }
        }

        let mut rgb24 = vec![0u8; out_t * out_h * out_w * 3];
        for ft in 0..out_t {
            for y in 0..out_h {
                for x in 0..out_w {
                    let wt = weights[y * out_w + x].max(1e-6);
                    let idx = ((ft * out_h + y) * out_w + x) * 3;
                    for ch in 0..3 {
                        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                        {
                            rgb24[idx + ch] =
                                (accum[idx + ch] / wt).round().clamp(0.0, 255.0) as u8;
                        }
                    }
                }
            }
        }

        Ok(DecodedVideoFrames {
            num_frames: out_t,
            height: out_h,
            width: out_w,
            rgb24,
        })
    }
}

fn tile_starts(len: usize, tile: usize, step: usize) -> Vec<usize> {
    let mut starts = Vec::new();
    let mut pos = 0;
    while pos < len {
        let clamped = pos.min(len.saturating_sub(tile));
        if starts.last().copied() != Some(clamped) {
            starts.push(clamped);
        }
        if pos + tile >= len {
            break;
        }
        pos += step;
    }
    starts
}

#[allow(clippy::cast_precision_loss)]
fn feather_weight(i: usize, len: usize, blend_lo: bool, blend_hi: bool, feather: f32) -> f32 {
    if feather <= 0.0 {
        return 1.0;
    }
    let mut w = 1.0_f32;
    if blend_lo && (i as f32) < feather {
        w = w.min((i as f32 + 0.5) / feather);
    }
    let from_hi = (len - 1 - i) as f32;
    if blend_hi && from_hi < feather {
        w = w.min((from_hi + 0.5) / feather);
    }
    w.clamp(1e-4, 1.0)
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TemporalWindow {
    lat_start: usize,
    lat_end: usize,
    px_lo: usize,
    px_hi: usize,
}

/// Partitions `total_lat_frames` into overlapping temporal windows so each window has 1 latent
/// frame of left/right temporal context while emitting exact contiguous pixel frame ranges summing
/// to `1 + (total_lat_frames - 1) * s_t` (or `total_lat_frames` when `s_t == 1`).
fn compute_temporal_windows(
    total_lat_frames: usize,
    max_emit_win: usize,
    s_t: usize,
) -> Vec<TemporalWindow> {
    let win = max_emit_win.max(2);
    let mut windows = Vec::new();
    let mut emit_start = 0usize;
    while emit_start < total_lat_frames {
        let emit_end = (emit_start + win).min(total_lat_frames);
        let lat_start = emit_start.saturating_sub(1);
        let lat_end = if emit_end < total_lat_frames {
            (emit_end + 1).min(total_lat_frames)
        } else {
            emit_end
        };
        let (px_lo, px_hi) = if s_t <= 1 {
            (emit_start - lat_start, emit_end - lat_start)
        } else if emit_start == 0 {
            (0, 1 + (emit_end - 1) * s_t)
        } else {
            let local_lo = emit_start - lat_start;
            let local_hi = emit_end - lat_start;
            (1 + (local_lo - 1) * s_t, 1 + (local_hi - 1) * s_t)
        };
        windows.push(TemporalWindow {
            lat_start,
            lat_end,
            px_lo,
            px_hi,
        });
        emit_start = emit_end;
    }
    windows
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temporal_windows_cover_exact_pixel_frame_count() {
        for &lat_t in &[1usize, 3, 7, 8, 13, 16] {
            let wins = compute_temporal_windows(lat_t, 4, 8);
            let emitted: usize = wins.iter().map(|w| w.px_hi - w.px_lo).sum();
            let expected = 1 + (lat_t - 1) * 8;
            assert_eq!(emitted, expected, "mismatch for lat_t={lat_t}: {wins:?}");
            for w in &wins {
                let win_px = 1 + (w.lat_end - w.lat_start - 1) * 8;
                assert!(w.px_lo < w.px_hi && w.px_hi <= win_px);
            }
        }
    }
}

//! Pure-Rust image preprocessor for shared Vision Transformers (`SigLIP2`, `Qwen-NaViT`,
//! `Pixtral-ViT`): bilinear/bicubic resize, smart dynamic aspect-ratio rounding to
//! `patch_size * spatial_merge_size`, channel normalization `(x / 255 - mean) / std`, and NCHW /
//! patch-sequence packing with exact `grid_thw` and `cu_seqlens`.
#![forbid(unsafe_code)]

use super::config::{VisionArchitecture, VisionTowerConfig};
use crate::error::{ModelKitError, Result};

/// Interpolation kernel used during spatial image resizing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResizeFilter {
    /// Separable 2-tap bilinear interpolation.
    Bilinear,
    /// Separable 4-tap Keys / Catmull-Rom (`a = -0.5`) bicubic interpolation (matching PIL /
    /// PyTorch `BICUBIC`).
    Bicubic,
}

/// Target resolution policy for [`ImagePreprocessor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResizeMode {
    /// Resize every image to an exact `(height, width)` (SigLIP / SigLIP2).
    Fixed {
        /// Target height in pixels (multiple of `patch_size`).
        height: usize,
        /// Target width in pixels (multiple of `patch_size`).
        width: usize,
    },
    /// Preserve aspect ratio, clamp total pixels into `[min_pixels, max_pixels]`, and round both
    /// edges to multiples of `patch_size * spatial_merge_size` (Qwen2.5-VL / Qwen3-VL NaViT).
    SmartDynamic {
        /// Minimum total pixel count.
        min_pixels: usize,
        /// Maximum total pixel count.
        max_pixels: usize,
    },
    /// Downscale only if `max(h, w) > max_edge`, then round both edges up/nearest to multiples of
    /// `patch_size * spatial_merge_size` (Pixtral-ViT).
    MaxEdgeDynamic {
        /// Maximum allowed edge length in pixels.
        max_edge: usize,
    },
}

/// Borrowed packed RGB8 image (`[height, width, 3]` in `0..=255`).
#[derive(Debug, Clone, Copy)]
pub struct RawImage<'a> {
    /// Interleaved RGB byte slice (`width * height * 3` bytes).
    pub rgb_u8: &'a [u8],
    /// Image width in pixels (`> 0`).
    pub width: usize,
    /// Image height in pixels (`> 0`).
    pub height: usize,
}

impl<'a> RawImage<'a> {
    /// Validates geometry and constructs a borrowed [`RawImage`].
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] if dimensions are zero or `rgb_u8.len()` mismatches
    /// `width * height * 3`.
    pub fn new(rgb_u8: &'a [u8], width: usize, height: usize) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(ModelKitError::InvalidInput(format!(
                "image dimensions must be non-zero, got {width}x{height}"
            )));
        }
        let expected = width
            .checked_mul(height)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| ModelKitError::InvalidInput("image byte size overflow".to_owned()))?;
        if rgb_u8.len() != expected {
            return Err(ModelKitError::InvalidInput(format!(
                "RGB buffer length mismatch: got {} bytes, expected {expected} \
                 ({width}x{height}x3)",
                rgb_u8.len()
            )));
        }
        Ok(Self {
            rgb_u8,
            width,
            height,
        })
    }
}

/// Configuration for [`ImagePreprocessor`].
#[derive(Debug, Clone, PartialEq)]
pub struct ImagePreprocessorConfig {
    /// Spatial patch size `P`.
    pub patch_size: usize,
    /// Temporal patch duplication factor (`1` for 2D Conv2d, `2` for Qwen-NaViT Conv3d).
    pub temporal_patch_size: usize,
    /// Spatial merge factor (`1` for SigLIP2/Pixtral, `2` for Qwen-NaViT).
    pub spatial_merge_size: usize,
    /// Per-channel RGB normalization mean.
    pub image_mean: [f32; 3],
    /// Per-channel RGB normalization std.
    pub image_std: [f32; 3],
    /// Target resolution policy.
    pub resize_mode: ResizeMode,
    /// Resampling filter (`Bilinear` or `Bicubic`).
    pub filter: ResizeFilter,
    /// When `true` and `spatial_merge_size > 1`, orders patches in `merge × merge` spatial-merge
    /// block-major order `(br, bc, ir, ic)` instead of raster order `(row, col)`.
    pub block_major_patches: bool,
}

impl ImagePreprocessorConfig {
    /// Derives the canonical [`ImagePreprocessorConfig`] for a parsed [`VisionTowerConfig`].
    #[must_use]
    pub const fn from_vision_config(cfg: &VisionTowerConfig) -> Self {
        let (resize_mode, filter, block_major_patches) = match cfg.architecture {
            VisionArchitecture::Siglip2 => (
                ResizeMode::Fixed {
                    height: cfg.image_size,
                    width: cfg.image_size,
                },
                ResizeFilter::Bilinear,
                false,
            ),
            VisionArchitecture::QwenNaViT => (
                ResizeMode::SmartDynamic {
                    min_pixels: cfg.min_pixels,
                    max_pixels: cfg.max_pixels,
                },
                ResizeFilter::Bicubic,
                cfg.spatial_merge_size > 1,
            ),
            VisionArchitecture::PixtralVit => (
                ResizeMode::MaxEdgeDynamic {
                    max_edge: cfg.image_size,
                },
                ResizeFilter::Bicubic,
                false,
            ),
        };
        Self {
            patch_size: cfg.patch_size,
            temporal_patch_size: cfg.temporal_patch_size,
            spatial_merge_size: cfg.spatial_merge_size,
            image_mean: cfg.image_mean,
            image_std: cfg.image_std,
            resize_mode,
            filter,
            block_major_patches,
        }
    }

    /// Alignment divisor `patch_size * spatial_merge_size`.
    #[must_use]
    pub const fn align_factor(&self) -> usize {
        self.patch_size * self.spatial_merge_size
    }
}

/// Normalized single-image `NCHW` (`[3, height, width]`) FP32 tensor produced by
/// [`ImagePreprocessor::preprocess_nchw`].
#[derive(Debug, Clone)]
pub struct PreprocessedNchwImage {
    /// Flattened `[3, height, width]` FP32 normalized pixel values.
    pub nchw_f32: Vec<f32>,
    /// Target height in pixels.
    pub height: usize,
    /// Target width in pixels.
    pub width: usize,
    /// Patch grid height (`height / patch_size`).
    pub grid_h: usize,
    /// Patch grid width (`width / patch_size`).
    pub grid_w: usize,
}

/// Packed multi-image patch sequence ready for [`super::VisionTower::encode_images`].
#[derive(Debug, Clone)]
pub struct PreprocessedImages {
    /// Flattened `[total_patches, patch_dim]` FP32 normalized patch matrix.
    pub patches_f32: Vec<f32>,
    /// Per-image `[grid_t, grid_h, grid_w]` patch grid descriptors.
    pub grid_thw: Vec<[usize; 3]>,
    /// Cumulative sequence lengths `[num_frames + 1]` (`cu_seqlens[0] = 0`,
    /// `cu_seqlens.last() = total_patches`).
    pub cu_seqlens: Vec<u32>,
    /// Flattened patch feature width `3 * temporal_patch_size * patch_size * patch_size`.
    pub patch_dim: usize,
    /// Total patches across all images (`sum(t * h * w)`).
    pub total_patches: usize,
    /// Spatial merge size used during patch packing (`1` or `2`).
    pub spatial_merge_size: usize,
}

impl PreprocessedImages {
    /// Total visual tokens after spatial merging (`total_patches / spatial_merge_size^2`).
    #[must_use]
    pub const fn total_merged_tokens(&self) -> usize {
        let m2 = self.spatial_merge_size * self.spatial_merge_size;
        match self.total_patches.checked_div(m2) {
            Some(v) => v,
            None => 0,
        }
    }
}

/// Pure-Rust deterministic image preprocessor for Vision Transformers.
#[derive(Debug, Clone)]
pub struct ImagePreprocessor {
    config: ImagePreprocessorConfig,
}

impl ImagePreprocessor {
    /// Creates a new [`ImagePreprocessor`] after validating its configuration.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] on invalid patch/merge/normalization parameters.
    pub fn new(config: ImagePreprocessorConfig) -> Result<Self> {
        if config.patch_size == 0
            || config.temporal_patch_size == 0
            || config.spatial_merge_size == 0
        {
            return Err(ModelKitError::InvalidConfig(
                "patch_size, temporal_patch_size, and spatial_merge_size must be non-zero"
                    .to_owned(),
            ));
        }
        for &s in &config.image_std {
            if !s.is_finite() || s <= 0.0 {
                return Err(ModelKitError::InvalidConfig(format!(
                    "image_std entries must be finite and > 0, got {:?}",
                    config.image_std
                )));
            }
        }
        let factor = config.align_factor();
        if let ResizeMode::Fixed { height, width } = config.resize_mode
            && (height == 0
                || width == 0
                || !height.is_multiple_of(factor)
                || !width.is_multiple_of(factor))
        {
            return Err(ModelKitError::InvalidConfig(format!(
                "Fixed resize ({height}x{width}) must be non-zero multiples of {factor}"
            )));
        }
        Ok(Self { config })
    }

    /// Creates an [`ImagePreprocessor`] directly from a [`VisionTowerConfig`].
    ///
    /// # Errors
    ///
    /// Propagates validation errors from [`Self::new`].
    pub fn from_vision_config(cfg: &VisionTowerConfig) -> Result<Self> {
        Self::new(ImagePreprocessorConfig::from_vision_config(cfg))
    }

    /// Borrows the preprocessor configuration.
    #[must_use]
    pub const fn config(&self) -> &ImagePreprocessorConfig {
        &self.config
    }

    /// Computes the aligned target `(height, width)` for an input `(in_height, in_width)`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] if input dimensions are zero or aspect ratio is
    /// extreme (`> 200:1`).
    pub fn target_hw(&self, in_height: usize, in_width: usize) -> Result<(usize, usize)> {
        if in_height == 0 || in_width == 0 {
            return Err(ModelKitError::InvalidInput(format!(
                "input image dimensions must be non-zero, got {in_height}x{in_width}"
            )));
        }
        let factor = self.config.align_factor();
        match self.config.resize_mode {
            ResizeMode::Fixed { height, width } => Ok((height, width)),
            ResizeMode::SmartDynamic {
                min_pixels,
                max_pixels,
            } => smart_resize(in_height, in_width, factor, min_pixels, max_pixels),
            ResizeMode::MaxEdgeDynamic { max_edge } => {
                max_edge_resize(in_height, in_width, factor, max_edge)
            }
        }
    }

    /// Resizes and normalizes a single RGB image into a `[3, height, width]` NCHW FP32 tensor.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] on invalid image dimensions or buffer lengths.
    pub fn preprocess_nchw(&self, image: RawImage<'_>) -> Result<PreprocessedNchwImage> {
        let img = RawImage::new(image.rgb_u8, image.width, image.height)?;
        let (target_h, target_w) = self.target_hw(img.height, img.width)?;
        let resized_rgb = resize_rgb_f32(img, target_h, target_w, self.config.filter);

        let hw = target_h * target_w;
        let mut nchw = vec![0.0_f32; 3 * hw];
        for c in 0..3 {
            let mean = self.config.image_mean[c];
            let inv_std = 1.0 / self.config.image_std[c];
            let dst = &mut nchw[c * hw..(c + 1) * hw];
            for idx in 0..hw {
                let v = resized_rgb[idx * 3 + c] * (1.0 / 255.0);
                dst[idx] = (v - mean) * inv_std;
            }
        }
        Ok(PreprocessedNchwImage {
            nchw_f32: nchw,
            height: target_h,
            width: target_w,
            grid_h: target_h / self.config.patch_size,
            grid_w: target_w / self.config.patch_size,
        })
    }

    /// Resizes, normalizes, and patchifies a batch of 1 or more RGB images into a single packed
    /// [`PreprocessedImages`] tensor with exact `grid_thw` and `cu_seqlens`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] if `images` is empty or any image is invalid.
    pub fn preprocess(&self, images: &[RawImage<'_>]) -> Result<PreprocessedImages> {
        if images.is_empty() {
            return Err(ModelKitError::InvalidInput(
                "at least one image is required".to_owned(),
            ));
        }
        let p = self.config.patch_size;
        let tp = self.config.temporal_patch_size;
        let merge = self.config.spatial_merge_size;
        let patch_dim = 3 * tp * p * p;

        let mut nchw_list = Vec::with_capacity(images.len());
        let mut grid_thw = Vec::with_capacity(images.len());
        let mut cu_seqlens = Vec::with_capacity(images.len() + 1);
        cu_seqlens.push(0_u32);

        let mut total_patches = 0_usize;
        for &img in images {
            let norm = self.preprocess_nchw(img)?;
            let n = norm.grid_h * norm.grid_w;
            total_patches = total_patches
                .checked_add(n)
                .ok_or_else(|| ModelKitError::InvalidInput("total patch count overflow".into()))?;
            let cu_end = u32::try_from(total_patches)
                .map_err(|_| ModelKitError::InvalidInput("cu_seqlens exceeds u32::MAX".into()))?;
            grid_thw.push([1, norm.grid_h, norm.grid_w]);
            cu_seqlens.push(cu_end);
            nchw_list.push(norm);
        }

        let total_elems = total_patches
            .checked_mul(patch_dim)
            .ok_or_else(|| ModelKitError::InvalidInput("patch tensor size overflow".into()))?;
        let mut patches_f32 = vec![0.0_f32; total_elems];

        let mut patch_cursor = 0_usize;
        for norm in &nchw_list {
            let h = norm.height;
            let w = norm.width;
            let hw = h * w;
            let gh = norm.grid_h;
            let gw = norm.grid_w;

            let write_patch = |dst: &mut [f32], pr: usize, pc: usize| {
                let mut k = 0_usize;
                // Conv3d/Conv2d weight layout: [out_c, in_c, temporal_patch_size, patch_h, patch_w]
                for c in 0..3 {
                    let ch_off = c * hw;
                    for _t in 0..tp {
                        for ky in 0..p {
                            let y = pr * p + ky;
                            let row_off = ch_off + y * w + pc * p;
                            for kx in 0..p {
                                dst[k] = norm.nchw_f32[row_off + kx];
                                k += 1;
                            }
                        }
                    }
                }
            };

            if self.config.block_major_patches && merge > 1 {
                let bh = gh / merge;
                let bw = gw / merge;
                for br in 0..bh {
                    for bc in 0..bw {
                        for ir in 0..merge {
                            for ic in 0..merge {
                                let pr = br * merge + ir;
                                let pc = bc * merge + ic;
                                let dst = &mut patches_f32
                                    [patch_cursor * patch_dim..(patch_cursor + 1) * patch_dim];
                                write_patch(dst, pr, pc);
                                patch_cursor += 1;
                            }
                        }
                    }
                }
            } else {
                for pr in 0..gh {
                    for pc in 0..gw {
                        let dst = &mut patches_f32
                            [patch_cursor * patch_dim..(patch_cursor + 1) * patch_dim];
                        write_patch(dst, pr, pc);
                        patch_cursor += 1;
                    }
                }
            }
        }

        Ok(PreprocessedImages {
            patches_f32,
            grid_thw,
            cu_seqlens,
            patch_dim,
            total_patches,
            spatial_merge_size: merge,
        })
    }
}

/// Computes Qwen2.5-VL / Qwen3-VL smart dynamic resolution `(target_h, target_w)` aligned to
/// `factor = patch_size * spatial_merge_size` with total pixels in `[min_pixels, max_pixels]`.
///
/// # Errors
///
/// Returns [`ModelKitError::InvalidInput`] on zero dimensions, zero `factor`, `min > max`, or
/// extreme aspect ratios (`> 200`).
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize)> {
    if height == 0 || width == 0 || factor == 0 {
        return Err(ModelKitError::InvalidInput(format!(
            "height ({height}), width ({width}), and factor ({factor}) must be non-zero"
        )));
    }
    if min_pixels > max_pixels || max_pixels < factor * factor {
        return Err(ModelKitError::InvalidInput(format!(
            "invalid pixel bounds [{min_pixels}, {max_pixels}] for factor={factor}"
        )));
    }
    let ratio = (height.max(width) as f64) / (height.min(width) as f64);
    if ratio > 200.0 {
        return Err(ModelKitError::InvalidInput(format!(
            "aspect ratio ({ratio:.1}) exceeds maximum 200:1"
        )));
    }

    let f = factor as f64;
    let mut h_bar = ((height as f64 / f).round().max(1.0) as usize) * factor;
    let mut w_bar = ((width as f64 / f).round().max(1.0) as usize) * factor;

    let area = h_bar.saturating_mul(w_bar);
    if area > max_pixels {
        let beta = ((height as f64) * (width as f64) / (max_pixels as f64)).sqrt();
        h_bar = (((height as f64 / beta) / f).floor().max(1.0) as usize) * factor;
        w_bar = (((width as f64 / beta) / f).floor().max(1.0) as usize) * factor;
    } else if area < min_pixels {
        let beta = ((min_pixels as f64) / ((height as f64) * (width as f64))).sqrt();
        h_bar = (((height as f64 * beta) / f).ceil().max(1.0) as usize) * factor;
        w_bar = (((width as f64 * beta) / f).ceil().max(1.0) as usize) * factor;
    }
    Ok((h_bar, w_bar))
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn max_edge_resize(
    height: usize,
    width: usize,
    factor: usize,
    max_edge: usize,
) -> Result<(usize, usize)> {
    if factor == 0 || max_edge < factor {
        return Err(ModelKitError::InvalidInput(format!(
            "invalid max_edge ({max_edge}) for factor ({factor})"
        )));
    }
    let (scaled_h, scaled_w) = if height.max(width) > max_edge {
        let scale = (max_edge as f64) / (height.max(width) as f64);
        (height as f64 * scale, width as f64 * scale)
    } else {
        (height as f64, width as f64)
    };
    let f = factor as f64;
    let max_blocks = (max_edge / factor).max(1);
    let h_blocks = ((scaled_h / f).ceil().max(1.0) as usize).min(max_blocks);
    let w_blocks = ((scaled_w / f).ceil().max(1.0) as usize).min(max_blocks);
    Ok((h_blocks * factor, w_blocks * factor))
}

/// Resizes an RGB8 image into `[dst_h, dst_w, 3]` FP32 in `[0.0, 255.0]` using separable bilinear
/// or Catmull-Rom bicubic interpolation.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn resize_rgb_f32(img: RawImage<'_>, dst_h: usize, dst_w: usize, filter: ResizeFilter) -> Vec<f32> {
    if img.height == dst_h && img.width == dst_w {
        return img.rgb_u8.iter().map(|&b| f32::from(b)).collect();
    }
    // Separable horizontal pass -> [src_h, dst_w, 3]
    let x_taps = build_axis_taps(img.width, dst_w, filter);
    let y_taps = build_axis_taps(img.height, dst_h, filter);

    let mut horiz = vec![0.0_f32; img.height * dst_w * 3];
    for sy in 0..img.height {
        let src_row = sy * img.width * 3;
        let dst_row = sy * dst_w * 3;
        for (dx, tap) in x_taps.iter().enumerate() {
            let mut acc = [0.0_f32; 3];
            for k in 0..tap.len {
                let w = tap.weights[k];
                let off = src_row + tap.indices[k] * 3;
                acc[0] = f32::from(img.rgb_u8[off]).mul_add(w, acc[0]);
                acc[1] = f32::from(img.rgb_u8[off + 1]).mul_add(w, acc[1]);
                acc[2] = f32::from(img.rgb_u8[off + 2]).mul_add(w, acc[2]);
            }
            let out_off = dst_row + dx * 3;
            horiz[out_off] = acc[0];
            horiz[out_off + 1] = acc[1];
            horiz[out_off + 2] = acc[2];
        }
    }

    // Separable vertical pass -> [dst_h, dst_w, 3]
    let mut out = vec![0.0_f32; dst_h * dst_w * 3];
    for (dy, tap) in y_taps.iter().enumerate() {
        let out_row = dy * dst_w * 3;
        for dx in 0..dst_w {
            let mut acc = [0.0_f32; 3];
            for k in 0..tap.len {
                let w = tap.weights[k];
                let off = (tap.indices[k] * dst_w + dx) * 3;
                acc[0] = horiz[off].mul_add(w, acc[0]);
                acc[1] = horiz[off + 1].mul_add(w, acc[1]);
                acc[2] = horiz[off + 2].mul_add(w, acc[2]);
            }
            let out_off = out_row + dx * 3;
            out[out_off] = acc[0].clamp(0.0, 255.0);
            out[out_off + 1] = acc[1].clamp(0.0, 255.0);
            out[out_off + 2] = acc[2].clamp(0.0, 255.0);
        }
    }
    out
}

#[derive(Clone, Copy)]
struct AxisTap {
    indices: [usize; 4],
    weights: [f32; 4],
    len: usize,
}

#[inline]
fn cubic_keys(x: f32) -> f32 {
    const A: f32 = -0.5;
    let ax = x.abs();
    if ax < 1.0 {
        ((A + 2.0) * ax - (A + 3.0)) * ax * ax + 1.0
    } else if ax < 2.0 {
        (((A * ax - 5.0 * A) * ax + 8.0 * A) * ax) - 4.0 * A
    } else {
        0.0
    }
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn build_axis_taps(src_len: usize, dst_len: usize, filter: ResizeFilter) -> Vec<AxisTap> {
    let scale = (src_len as f32) / (dst_len as f32);
    let max_idx = (src_len - 1) as isize;
    let mut taps = Vec::with_capacity(dst_len);
    for d in 0..dst_len {
        let center = (d as f32 + 0.5) * scale - 0.5;
        let base = center.floor() as isize;
        let frac = center - (base as f32);
        match filter {
            ResizeFilter::Bilinear => {
                let i0 = base.clamp(0, max_idx) as usize;
                let i1 = (base + 1).clamp(0, max_idx) as usize;
                taps.push(AxisTap {
                    indices: [i0, i1, 0, 0],
                    weights: [1.0 - frac, frac, 0.0, 0.0],
                    len: 2,
                });
            }
            ResizeFilter::Bicubic => {
                let mut idx = [0_usize; 4];
                let mut w = [0.0_f32; 4];
                let mut sum = 0.0_f32;
                for (k, delta) in (-1_isize..=2_isize).enumerate() {
                    idx[k] = (base + delta).clamp(0, max_idx) as usize;
                    let wk = cubic_keys(frac - (delta as f32));
                    w[k] = wk;
                    sum += wk;
                }
                if sum.abs() > 1e-8 {
                    let inv = 1.0 / sum;
                    for wk in &mut w {
                        *wk *= inv;
                    }
                }
                taps.push(AxisTap {
                    indices: idx,
                    weights: w,
                    len: 4,
                });
            }
        }
    }
    taps
}

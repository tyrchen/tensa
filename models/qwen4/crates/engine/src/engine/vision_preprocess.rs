//! Safe native Rust image decoding, EXIF orientation normalization, `Qwen2VLImageProcessorFast`
//! smart resize, Pillow-aligned bicubic resampling, and `2x2` spatial-merge block-major patchify
//! (`clade:DES-508`).

use std::io::Cursor;

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use half::bf16;
use image::{ImageDecoder, ImageFormat, ImageReader, RgbImage, metadata::Orientation};

use crate::{
    core::{ImageDetail, MAX_IMAGE_BYTES},
    engine::{
        config::VisionConfig,
        error::{EngineError, Result},
    },
};

/// Maximum accepted image dimension per side (`16,384` px) to prevent extreme-aspect resize DoS.
pub const MAX_IMAGE_SIDE: u32 = 16_384;
/// Maximum accepted decoded pixel count (`4096 x 4096 = 16.77M` px) to block decompression bombs.
pub const MAX_IMAGE_PIXELS: u64 = 4096 * 4096;
/// Maximum accepted aspect ratio (`200:1`, matching HuggingFace `Qwen2VLImageProcessorFast`).
pub const MAX_ASPECT_RATIO: f64 = 200.0;

/// Decoded, smart-resized, and block-major patchified image ready for `Qwen4VisionTower`
/// (`clade:DES-508`).
#[derive(Debug, Clone)]
pub struct PreparedQwen4Image {
    /// Patchified BF16 pixels `[total_patches, C * temporal_patch_size * patch_size * patch_size]`
    /// laid out in `2x2` spatial-merge block order with per-patch flattening `[C, T, Ph, Pw]`
    /// (matching PyTorch `Conv3d(3, 1152, kernel=(2,16,16))` and normalized by `(x/255 -
    /// 0.5)/0.5`).
    pub patches_bf16: Vec<bf16>,
    /// Temporal patch grid size (`1` for static images).
    pub grid_t: u32,
    /// Spatial patch grid height (`target_h / patch_size`, divisible by `spatial_merge_size`).
    pub grid_h: u32,
    /// Spatial patch grid width (`target_w / patch_size`, divisible by `spatial_merge_size`).
    pub grid_w: u32,
    /// Number of merged visual tokens `(grid_t * grid_h * grid_w) / spatial_merge_size^2`.
    pub num_vision_tokens: usize,
    /// BLAKE3 digest of the raw decoded image bytes (for collision-free `PrefixCache` & Vision
    /// Embedding LRU cache keys).
    pub digest: [u8; 32],
}

/// Computes `Qwen2VLImageProcessorFast` / `Qwen4VLProcessor` aspect-ratio-preserving
/// `(target_height, target_width)` aligned to `factor = patch_size * spatial_merge_size` (32)
/// within `[min_pixels, max_pixels]` (`clade:DES-508`).
///
/// # Errors
///
/// Returns [`EngineError::InvalidInput`] if dimensions are zero, factor is zero, or the aspect
/// ratio exceeds [`MAX_ASPECT_RATIO`].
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
        return Err(EngineError::InvalidInput(format!(
            "invalid smart_resize dimensions: {width}x{height}, factor={factor}"
        )));
    }
    let ratio = (height.max(width) as f64) / (height.min(width) as f64);
    if ratio > MAX_ASPECT_RATIO {
        return Err(EngineError::InvalidInput(format!(
            "image aspect ratio {ratio:.1} exceeds maximum allowed {MAX_ASPECT_RATIO:.0}"
        )));
    }
    let f = factor as f64;
    let mut h_bar = ((height as f64 / f).round() as usize).max(1) * factor;
    let mut w_bar = ((width as f64 / f).round() as usize).max(1) * factor;

    if h_bar * w_bar > max_pixels {
        let beta = ((height * width) as f64 / (max_pixels as f64)).sqrt();
        h_bar = (((height as f64 / beta / f).floor() as usize).max(1)) * factor;
        w_bar = (((width as f64 / beta / f).floor() as usize).max(1)) * factor;
    } else if h_bar * w_bar < min_pixels {
        let beta = ((min_pixels as f64) / ((height * width) as f64)).sqrt();
        h_bar = (((height as f64 * beta / f).ceil() as usize).max(1)) * factor;
        w_bar = (((width as f64 * beta / f).ceil() as usize).max(1)) * factor;
    }
    Ok((h_bar.max(factor), w_bar.max(factor)))
}

fn strip_data_uri(input: &str) -> &str {
    let trimmed = input.trim();
    if let Some(rest) = trimmed.strip_prefix("data:image/")
        && let Some((subtype, payload)) = rest.split_once(";base64,")
        && !subtype.is_empty()
        && subtype
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'+' | b'-'))
    {
        return payload;
    }
    trimmed
}

/// Keys bicubic kernel (`a = -0.5`), matching Pillow `Image.Resampling.BICUBIC`.
#[inline]
fn pillow_bicubic(mut x: f64) -> f64 {
    const A: f64 = -0.5;
    if x < 0.0 {
        x = -x;
    }
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

struct ResampleTap {
    start: usize,
    weights: Vec<f32>,
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn build_pillow_bicubic_taps(src_len: usize, dst_len: usize) -> Vec<ResampleTap> {
    let scale = src_len as f64 / dst_len as f64;
    let filter_scale = scale.max(1.0);
    let support = 2.0 * filter_scale;
    let mut taps = Vec::with_capacity(dst_len);

    for xx in 0..dst_len {
        let center = (xx as f64 + 0.5) * scale;
        let xmin = (center - support + 0.5).floor().max(0.0) as usize;
        let xmax = ((center + support + 0.5).floor().max(0.0) as usize).min(src_len);
        let mut weights_f64 = Vec::with_capacity(xmax.saturating_sub(xmin));
        let mut w_sum = 0.0_f64;
        for x in xmin..xmax {
            let w = pillow_bicubic((x as f64 + 0.5 - center) / filter_scale);
            weights_f64.push(w);
            w_sum += w;
        }
        let inv = if w_sum != 0.0 { 1.0 / w_sum } else { 0.0 };
        let weights: Vec<f32> = weights_f64.into_iter().map(|w| (w * inv) as f32).collect();
        taps.push(ResampleTap {
            start: xmin,
            weights,
        });
    }
    taps
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn clamp_round_u8(v: f32) -> u8 {
    v.round().clamp(0.0, 255.0) as u8
}

/// Exact two-pass Pillow bicubic RGB resize (`width` first, then `height`).
fn pillow_bicubic_resize_rgb(img: &RgbImage, dst_w: usize, dst_h: usize) -> Vec<u8> {
    let src_w = img.width() as usize;
    let src_h = img.height() as usize;
    let src = img.as_raw();

    let horiz: Vec<u8> = if src_w == dst_w {
        src.clone()
    } else {
        let taps = build_pillow_bicubic_taps(src_w, dst_w);
        let mut out = vec![0_u8; src_h * dst_w * 3];
        for y in 0..src_h {
            let src_row = &src[y * src_w * 3..(y + 1) * src_w * 3];
            let dst_row = &mut out[y * dst_w * 3..(y + 1) * dst_w * 3];
            for (x, tap) in taps.iter().enumerate() {
                let mut r = 0.0_f32;
                let mut g = 0.0_f32;
                let mut b = 0.0_f32;
                for (k, &w) in tap.weights.iter().enumerate() {
                    let off = (tap.start + k) * 3;
                    r += f32::from(src_row[off]) * w;
                    g += f32::from(src_row[off + 1]) * w;
                    b += f32::from(src_row[off + 2]) * w;
                }
                let doff = x * 3;
                dst_row[doff] = clamp_round_u8(r);
                dst_row[doff + 1] = clamp_round_u8(g);
                dst_row[doff + 2] = clamp_round_u8(b);
            }
        }
        out
    };

    if src_h == dst_h {
        return horiz;
    }
    let taps = build_pillow_bicubic_taps(src_h, dst_h);
    let mut out = vec![0_u8; dst_h * dst_w * 3];
    let row_stride = dst_w * 3;
    let mut acc = vec![0.0_f32; row_stride];
    for (y, tap) in taps.iter().enumerate() {
        acc.fill(0.0);
        for (k, &w) in tap.weights.iter().enumerate() {
            let src_row = &horiz[(tap.start + k) * row_stride..(tap.start + k + 1) * row_stride];
            for (dst_v, &src_px) in acc.iter_mut().zip(src_row.iter()) {
                *dst_v += f32::from(src_px) * w;
            }
        }
        let dst_row = &mut out[y * row_stride..(y + 1) * row_stride];
        for (dst_px, &v) in dst_row.iter_mut().zip(acc.iter()) {
            *dst_px = clamp_round_u8(v);
        }
    }
    out
}

/// Decodes one base64 (or `data:image/...;base64,`) image string, validates security bounds,
/// normalizes EXIF orientation, composites transparency onto white, applies `Qwen4VLProcessor`
/// smart resize, and patchifies into `2x2` spatial-merge block-major BF16 patches
/// (`clade:DES-508`).
///
/// # Errors
///
/// Returns [`EngineError::InvalidInput`] on invalid base64, unsupported format, oversized image,
/// extreme aspect ratio, or corrupted pixel data.
pub fn decode_and_prepare_qwen4_image(
    data: &str,
    vcfg: &VisionConfig,
    detail: ImageDetail,
    max_pixels_override: Option<usize>,
) -> Result<PreparedQwen4Image> {
    let payload = strip_data_uri(data);
    if payload.is_empty() {
        return Err(EngineError::InvalidInput("empty image payload".to_owned()));
    }
    if payload.len() > MAX_IMAGE_BYTES.div_ceil(3) * 4 {
        return Err(EngineError::InvalidInput(format!(
            "encoded image exceeds {MAX_IMAGE_BYTES} byte limit"
        )));
    }
    let raw_bytes = BASE64_STANDARD
        .decode(payload)
        .map_err(|e| EngineError::InvalidInput(format!("invalid base64 image payload: {e}")))?;
    prepare_qwen4_image_bytes(&raw_bytes, vcfg, detail, max_pixels_override)
}

/// Decodes raw encoded image bytes (PNG/JPEG/WebP/BMP/GIF/TIFF) and prepares Qwen4 vision patches
/// (`clade:DES-508`).
///
/// # Errors
///
/// Returns [`EngineError::InvalidInput`] on invalid/unsupported format or boundary violation.
pub fn prepare_qwen4_image_bytes(
    raw_bytes: &[u8],
    vcfg: &VisionConfig,
    detail: ImageDetail,
    max_pixels_override: Option<usize>,
) -> Result<PreparedQwen4Image> {
    if raw_bytes.is_empty() {
        return Err(EngineError::InvalidInput("empty image bytes".to_owned()));
    }
    if raw_bytes.len() > MAX_IMAGE_BYTES {
        return Err(EngineError::InvalidInput(format!(
            "image exceeds {MAX_IMAGE_BYTES} byte limit"
        )));
    }
    let digest = *blake3::hash(raw_bytes).as_bytes();

    let reader = ImageReader::new(Cursor::new(raw_bytes))
        .with_guessed_format()
        .map_err(|e| EngineError::InvalidInput(format!("failed to sniff image format: {e}")))?;
    let format = reader.format().ok_or_else(|| {
        EngineError::InvalidInput("unsupported or unrecognized image format".to_owned())
    })?;
    if !matches!(
        format,
        ImageFormat::Png
            | ImageFormat::Jpeg
            | ImageFormat::WebP
            | ImageFormat::Bmp
            | ImageFormat::Gif
            | ImageFormat::Tiff
    ) {
        return Err(EngineError::InvalidInput(format!(
            "unsupported image format: {format:?}"
        )));
    }

    let mut decoder = reader
        .into_decoder()
        .map_err(|e| EngineError::InvalidInput(format!("image decoder init failed: {e}")))?;
    let (w0, h0) = decoder.dimensions();
    if w0 == 0 || h0 == 0 || w0 > MAX_IMAGE_SIDE || h0 > MAX_IMAGE_SIDE {
        return Err(EngineError::InvalidInput(format!(
            "image dimensions {w0}x{h0} exceed safe side limit {MAX_IMAGE_SIDE}"
        )));
    }
    let total_px = u64::from(w0).saturating_mul(u64::from(h0));
    if total_px > MAX_IMAGE_PIXELS {
        return Err(EngineError::InvalidInput(format!(
            "image pixel count {total_px} exceeds safe limit {MAX_IMAGE_PIXELS}"
        )));
    }
    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let mut dyn_img = image::DynamicImage::from_decoder(decoder)
        .map_err(|e| EngineError::InvalidInput(format!("image decode failed: {e}")))?;
    dyn_img.apply_orientation(orientation);

    // Composite alpha channel onto solid white background so transparent PNGs match PIL RGB.
    let rgb: RgbImage = if dyn_img.color().has_alpha() {
        let rgba = dyn_img.to_rgba8();
        let (rw, rh) = rgba.dimensions();
        let mut out = vec![0_u8; (rw as usize) * (rh as usize) * 3];
        for (px_in, px_out) in rgba
            .as_raw()
            .as_chunks::<4>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<3>().0.iter_mut())
        {
            let a = u16::from(px_in[3]);
            let inv = 255_u16 - a;
            px_out[0] = ((u16::from(px_in[0]) * a + 255 * inv + 127) / 255) as u8;
            px_out[1] = ((u16::from(px_in[1]) * a + 255 * inv + 127) / 255) as u8;
            px_out[2] = ((u16::from(px_in[2]) * a + 255 * inv + 127) / 255) as u8;
        }
        RgbImage::from_raw(rw, rh, out).ok_or_else(|| {
            EngineError::InvalidInput("alpha composite produced invalid RGB buffer".to_owned())
        })?
    } else {
        dyn_img.to_rgb8()
    };

    prepare_qwen4_rgb_image(&rgb, digest, vcfg, detail, max_pixels_override)
}

/// Resizes and patchifies an upright [`RgbImage`] into `2x2` block-major BF16 patches matching
/// `Qwen4VLProcessor` (`clade:DES-508`).
///
/// # Errors
///
/// Returns [`EngineError::InvalidInput`] on invalid dimensions or vision config.
#[allow(clippy::cast_possible_truncation)]
pub fn prepare_qwen4_rgb_image(
    rgb: &RgbImage,
    digest: [u8; 32],
    vcfg: &VisionConfig,
    detail: ImageDetail,
    max_pixels_override: Option<usize>,
) -> Result<PreparedQwen4Image> {
    let p = vcfg.patch_size as usize;
    let m = vcfg.spatial_merge_size as usize;
    let t_patch = vcfg.temporal_patch_size as usize;
    let channels = vcfg.in_channels as usize;
    if p == 0 || m == 0 || t_patch == 0 || channels != 3 {
        return Err(EngineError::InvalidConfig(format!(
            "unsupported vision patch config: p={p}, m={m}, t={t_patch}, c={channels}"
        )));
    }
    let factor = p * m;
    let (min_px, max_px) = detail.pixel_budget(max_pixels_override);
    let (dst_h, dst_w) = smart_resize(
        rgb.height() as usize,
        rgb.width() as usize,
        factor,
        min_px,
        max_px,
    )?;

    let resized = pillow_bicubic_resize_rgb(rgb, dst_w, dst_h);
    let grid_h = dst_h / p;
    let grid_w = dst_w / p;
    let blocks_h = grid_h / m;
    let blocks_w = grid_w / m;
    let total_patches = grid_h * grid_w;
    let patch_dim = channels * t_patch * p * p;

    // Normalize with mean=0.5, std=0.5 (`(v/255 - 0.5) / 0.5 = 2*v/255 - 1`) in precomputed LUT.
    let mut norm_lut = [bf16::ZERO; 256];
    for (v, slot) in norm_lut.iter_mut().enumerate() {
        let f = (f32::from(v as u8) * (1.0 / 255.0) - 0.5) * 2.0;
        *slot = bf16::from_f32(f);
    }

    // Emit patches in spatial-merge-block order `(br, bc, ir, ic)` with inner layout
    // `[C=3, T=temporal_patch_size, Ph=p, Pw=p]` matching PyTorch `Conv3d(3, 1152, (2,16,16))`
    // and HuggingFace `Qwen2VLImageProcessorFast` (static image duplicated across T frames).
    let mut patches_bf16 = vec![bf16::ZERO; total_patches * patch_dim];
    let mut patch_idx = 0_usize;
    let tp_stride = p * p;
    let c_stride = t_patch * tp_stride;

    for br in 0..blocks_h {
        for bc in 0..blocks_w {
            for ir in 0..m {
                for ic in 0..m {
                    let py0 = (br * m + ir) * p;
                    let px0 = (bc * m + ic) * p;
                    let dst_patch =
                        &mut patches_bf16[patch_idx * patch_dim..(patch_idx + 1) * patch_dim];
                    for dy in 0..p {
                        let row_off = (py0 + dy) * dst_w;
                        for dx in 0..p {
                            let rgb_off = (row_off + px0 + dx) * 3;
                            let r = norm_lut[usize::from(resized[rgb_off])];
                            let g = norm_lut[usize::from(resized[rgb_off + 1])];
                            let b = norm_lut[usize::from(resized[rgb_off + 2])];
                            let spatial_off = dy * p + dx;
                            for t in 0..t_patch {
                                let t_off = t * tp_stride + spatial_off;
                                dst_patch[t_off] = r;
                                dst_patch[c_stride + t_off] = g;
                                dst_patch[2 * c_stride + t_off] = b;
                            }
                        }
                    }
                    patch_idx += 1;
                }
            }
        }
    }

    Ok(PreparedQwen4Image {
        patches_bf16,
        grid_t: 1,
        grid_h: u32::try_from(grid_h)
            .map_err(|_| EngineError::InvalidInput("grid_h exceeds u32::MAX".to_owned()))?,
        grid_w: u32::try_from(grid_w)
            .map_err(|_| EngineError::InvalidInput("grid_w exceeds u32::MAX".to_owned()))?,
        num_vision_tokens: blocks_h * blocks_w,
        digest,
    })
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use image::{ImageFormat, Rgb, RgbImage};

    use super::{prepare_qwen4_image_bytes, smart_resize};
    use crate::{core::ImageDetail, engine::config::VisionConfig};

    fn default_vcfg() -> VisionConfig {
        serde_json::from_str("{}").expect("default vision config")
    }

    #[test]
    fn test_should_smart_resize_align_to_32_within_budget() {
        // 1024x1024 stays 1024x1024 under Auto budget (1280*1024 = 1.31M px).
        let (h, w) = smart_resize(1024, 1024, 32, 65_536, 1_280 * 32 * 32).expect("1024");
        assert_eq!((h, w), (1024, 1024));

        // 4000x3000 downscales cleanly to factor-32 within max_pixels.
        let (h2, w2) = smart_resize(3000, 4000, 32, 65_536, 1_280 * 32 * 32).expect("4k");
        assert_eq!(h2 % 32, 0);
        assert_eq!(w2 % 32, 0);
        assert!(h2 * w2 <= 1_280 * 32 * 32);

        // Extreme aspect ratio rejected.
        assert!(smart_resize(10, 5000, 32, 65_536, 1_280 * 32 * 32).is_err());
    }

    #[test]
    fn test_should_decode_and_patchify_png_with_exact_layout() {
        // Solid red 256x256 PNG -> RGB=(255, 0, 0) -> normalized (+1, -1, -1).
        let img = RgbImage::from_pixel(256, 256, Rgb([255, 0, 0]));
        let mut png = Vec::new();
        img.write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
            .expect("encode png");

        let vcfg = default_vcfg();
        let prep =
            prepare_qwen4_image_bytes(&png, &vcfg, ImageDetail::Low, None).expect("prepare png");
        assert_eq!(prep.grid_t, 1);
        assert_eq!(prep.grid_h, 16);
        assert_eq!(prep.grid_w, 16);
        assert_eq!(prep.num_vision_tokens, 64);
        assert_eq!(prep.patches_bf16.len(), 256 * 1536);

        // Channel 0 (R) == +1.0, Channel 1 (G) == -1.0, Channel 2 (B) == -1.0 across both T frames.
        let p0 = &prep.patches_bf16[..1536];
        assert!((p0[0].to_f32() - 1.0).abs() < 1e-3);
        assert!((p0[256].to_f32() - 1.0).abs() < 1e-3);
        assert!((p0[512].to_f32() + 1.0).abs() < 1e-3);
        assert!((p0[1024].to_f32() + 1.0).abs() < 1e-3);
    }
}

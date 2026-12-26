//! Image preprocessing matching `baidu/Unlimited-SVG`'s official 2048x2048 pipeline.
//!
//! Steps match `infer_hf.py`:
//! 1. Decode image and honor EXIF orientation metadata when present.
//! 2. Composite transparent pixels onto solid white `(255, 255, 255)` so alpha never turns black.
//! 3. Resize preserving aspect ratio so the long edge equals `2048` using bicubic resampling, then
//!    center-pad onto a `2048 x 2048` neutral gray `(127, 127, 127)` canvas.
//! 4. Convert RGB `u8` pixels to CHW `f32` normalized with `mean = 0.5, std = 0.5` (`(x/255)*2 -
//!    1`).

use std::{io::Cursor, path::Path};

use image::{
    DynamicImage, ImageDecoder, ImageReader, Rgb, RgbImage,
    imageops::{self, FilterType},
};

use crate::core::{
    error::{CoreError, Result},
    types::CANVAS_SIZE,
};

/// Neutral gray padding color used by `baidu/Unlimited-SVG` (`color=(127, 127, 127)`).
const PAD_GRAY: Rgb<u8> = Rgb([127, 127, 127]);

/// Preprocessed 2048x2048 image ready for DeepEncoder.
#[derive(Debug, Clone)]
pub struct PreprocessedImage {
    /// Original decoded image dimensions `(width, height)` after EXIF orientation.
    pub orig_size: (u32, u32),
    /// Canvas dimension (`2048`).
    pub canvas_size: u32,
    /// Planar CHW `[3, canvas_size, canvas_size]` normalized float32 tensor in `[-1.0, 1.0]`.
    pub chw_f32: Vec<f32>,
}

/// Loads an image file from disk and preprocesses it into the 2048x2048 DeepEncoder input tensor.
///
/// # Errors
///
/// Returns [`CoreError::Io`] or [`CoreError::ImageDecode`] on load/decode failure.
#[allow(clippy::disallowed_methods)]
pub fn preprocess_file(path: &Path) -> Result<PreprocessedImage> {
    let bytes = std::fs::read(path)?;
    preprocess_bytes(&bytes)
}

/// Decodes encoded image bytes (PNG, JPEG, WebP, etc.) and preprocesses them for DeepEncoder.
///
/// # Errors
///
/// Returns [`CoreError::ImageDecode`] or [`CoreError::InvalidImageDimensions`].
pub fn preprocess_bytes(bytes: &[u8]) -> Result<PreprocessedImage> {
    let reader = ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
    let mut decoder = reader.into_decoder()?;
    let orientation = decoder.orientation().ok();
    let mut img = DynamicImage::from_decoder(decoder)?;
    if let Some(orient) = orientation {
        img.apply_orientation(orient);
    }
    preprocess_dynamic_image(&img)
}

/// Preprocesses an already-decoded [`DynamicImage`] onto a 2048x2048 gray-padded canvas.
///
/// # Errors
///
/// Returns [`CoreError::InvalidImageDimensions`] if width or height is zero.
pub fn preprocess_dynamic_image(img: &DynamicImage) -> Result<PreprocessedImage> {
    let (w, h) = (img.width(), img.height());
    if w == 0 || h == 0 {
        return Err(CoreError::InvalidImageDimensions {
            width: w,
            height: h,
        });
    }

    let rgb = flatten_alpha_onto_white(img);
    let padded = pad_to_canvas(&rgb, CANVAS_SIZE);
    let chw_f32 = rgb_to_normalized_chw(&padded);

    Ok(PreprocessedImage {
        orig_size: (w, h),
        canvas_size: CANVAS_SIZE,
        chw_f32,
    })
}

/// Composites any transparent pixels over a white `(255, 255, 255)` background.
#[must_use]
pub fn flatten_alpha_onto_white(img: &DynamicImage) -> RgbImage {
    if !img.color().has_alpha() {
        return img.to_rgb8();
    }
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let mut out = RgbImage::new(w, h);
    for (x, y, px) in rgba.enumerate_pixels() {
        let [r, g, b, a] = px.0;
        if a == 255 {
            out.put_pixel(x, y, Rgb([r, g, b]));
        } else if a == 0 {
            out.put_pixel(x, y, Rgb([255, 255, 255]));
        } else {
            let alpha = u32::from(a);
            let inv = 255 - alpha;
            // Match PIL alpha compositing onto white: (c * a + 255 * (255 - a) + 127) / 255.
            let nr = ((u32::from(r) * alpha + 255 * inv + 127) / 255) as u8;
            let ng = ((u32::from(g) * alpha + 255 * inv + 127) / 255) as u8;
            let nb = ((u32::from(b) * alpha + 255 * inv + 127) / 255) as u8;
            out.put_pixel(x, y, Rgb([nr, ng, nb]));
        }
    }
    out
}

/// Resizes `rgb` preserving aspect ratio to fit inside `canvas x canvas` and centers it on
/// `PAD_GRAY`, mirroring `PIL.ImageOps.pad(..., method=BICUBIC, color=(127, 127, 127))`.
#[must_use]
pub fn pad_to_canvas(rgb: &RgbImage, canvas: u32) -> RgbImage {
    let (w, h) = rgb.dimensions();
    let scale = f64::from(canvas) / f64::from(w.max(h));
    let new_w = ((f64::from(w) * scale).round() as u32).clamp(1, canvas);
    let new_h = ((f64::from(h) * scale).round() as u32).clamp(1, canvas);

    let resized = if new_w == w && new_h == h {
        rgb.clone()
    } else {
        imageops::resize(rgb, new_w, new_h, FilterType::CatmullRom)
    };

    let mut out = RgbImage::from_pixel(canvas, canvas, PAD_GRAY);
    let ox = i64::from((canvas - new_w) / 2);
    let oy = i64::from((canvas - new_h) / 2);
    imageops::overlay(&mut out, &resized, ox, oy);
    out
}

/// Converts an `RgbImage` to planar CHW `f32` normalized with `mean = 0.5, std = 0.5`.
#[must_use]
pub fn rgb_to_normalized_chw(rgb: &RgbImage) -> Vec<f32> {
    let (w, h) = rgb.dimensions();
    let plane = (w as usize) * (h as usize);
    let mut out = vec![0.0f32; 3 * plane];
    let (r_plane, rest) = out.split_at_mut(plane);
    let (g_plane, b_plane) = rest.split_at_mut(plane);

    let raw = rgb.as_raw();
    let scale = 2.0f32 / 255.0f32;
    for i in 0..plane {
        let base = i * 3;
        r_plane[i] = f32::from(raw[base]) * scale - 1.0;
        g_plane[i] = f32::from(raw[base + 1]) * scale - 1.0;
        b_plane[i] = f32::from(raw[base + 2]) * scale - 1.0;
    }
    out
}

#[cfg(test)]
mod tests {
    use image::{Rgba, RgbaImage};

    use super::*;

    #[test]
    fn alpha_flattens_to_white() {
        let mut img = RgbaImage::new(2, 1);
        img.put_pixel(0, 0, Rgba([0, 0, 0, 0]));
        img.put_pixel(1, 0, Rgba([10, 20, 30, 255]));
        let flat = flatten_alpha_onto_white(&DynamicImage::ImageRgba8(img));
        assert_eq!(flat.get_pixel(0, 0).0, [255, 255, 255]);
        assert_eq!(flat.get_pixel(1, 0).0, [10, 20, 30]);
    }

    #[test]
    fn pad_preserves_aspect_and_gray_borders() {
        let img = RgbImage::from_pixel(200, 100, Rgb([255, 0, 0]));
        let padded = pad_to_canvas(&img, 64);
        assert_eq!(padded.dimensions(), (64, 64));
        // Top-left border should be neutral gray (127, 127, 127)
        assert_eq!(padded.get_pixel(0, 0).0, [127, 127, 127]);
        // Center pixel should be pure red
        assert_eq!(padded.get_pixel(32, 32).0, [255, 0, 0]);
    }

    #[test]
    fn normalize_maps_0_and_255() {
        let mut img = RgbImage::new(2, 1);
        img.put_pixel(0, 0, Rgb([0, 127, 255]));
        img.put_pixel(1, 0, Rgb([255, 0, 128]));
        let chw = rgb_to_normalized_chw(&img);
        assert_eq!(chw.len(), 6);
        assert!((chw[0] - (-1.0)).abs() < 1e-6);
        assert!((chw[1] - 1.0).abs() < 1e-6);
        assert!((chw[4] - 1.0).abs() < 1e-6);
    }
}

//! Native Rust image preprocessing and GPU Gemma 4 Vision Tower (`vision_tower` + `embed_vision`)
//! matching `strands_decider.core.images` and HuggingFace `Gemma4VisionModel` (`clade:RFC-135`).

use std::io::Cursor;

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use half::bf16;
use image::{ImageDecoder, ImageFormat, ImageReader, RgbImage, metadata::Orientation};
use safetensors::Dtype as StDtype;
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, SafetensorsRepo};

use crate::{
    config::Gemma4VisionConfig,
    error::{Gemma4Error, Result},
    kernels::{Gemma4Backend, Gemma4Kernels},
    params::{
        RmsNormClampedParams, VisionGegluSplitParams, VisionPoolParams, VisionPosAddParams,
        VisionQkvSplitParams, VisionSdpaParams,
    },
};

const CLAMP_LO_NONE: f32 = -1e30;
const CLAMP_HI_NONE: f32 = 1e30;

/// Maximum accepted image dimension per side (`16384` px) to prevent extreme-aspect resize DoS.
pub const MAX_IMAGE_SIDE: u32 = 16_384;
/// Maximum accepted raw image payload size (`16 MiB`, matching `strands_decider.core.images`).
pub const MAX_IMAGE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum accepted decoded pixel count (`4096 x 4096`, matching `strands_decider.core.images`).
pub const MAX_IMAGE_PIXELS: u64 = 4096 * 4096;

/// Decoded, resized, and patchified image ready for `Gemma4VisionModel` encoding on GPU.
#[derive(Debug, Clone)]
pub struct PreparedImage {
    /// Patchified BF16 pixels `[patch_h * patch_w, patch_size * patch_size * 3]`, already scaled
    /// to `[-1.0, 1.0]` (`2 * (pixel / 255 - 0.5)`).
    pub patches_bf16: Vec<bf16>,
    /// Patch grid width (`target_w / patch_size`).
    pub patch_w: usize,
    /// Patch grid height (`target_h / patch_size`).
    pub patch_h: usize,
    /// Number of soft vision tokens (`(patch_w / k) * (patch_h / k)`).
    pub num_soft_tokens: usize,
    /// Starting index of `<|image|>` placeholders inside `state_ids` (populated by
    /// `render_request`).
    pub span_start: usize,
}

/// Computes Gemma 4's aspect-ratio-preserving resized `(target_width, target_height)` matching
/// `strands_decider.core.images.resized_size` / `Gemma4ImageProcessor` operation-for-operation.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn resized_size(
    width: usize,
    height: usize,
    patch_size: usize,
    pooling_kernel_size: usize,
    max_soft_tokens: usize,
) -> (usize, usize) {
    let side = pooling_kernel_size * patch_size;
    let side_f = side as f64;
    let factor = ((max_soft_tokens as f64) * side_f * side_f / ((height * width) as f64)).sqrt();
    let mut target_h = ((factor * height as f64 / side_f).floor() as usize) * side;
    let mut target_w = ((factor * width as f64 / side_f).floor() as usize) * side;

    if target_h == 0 {
        target_h = side;
        let max_side = max_soft_tokens * side;
        target_w = (((width as f64 / height as f64).floor() as usize) * side).min(max_side);
    } else if target_w == 0 {
        target_w = side;
        let max_side = max_soft_tokens * side;
        target_h = (((height as f64 / width as f64).floor() as usize) * side).min(max_side);
    }
    (target_w.max(side), target_h.max(side))
}

/// Computes the exact number of soft vision tokens for an upright `(width, height)` image.
#[must_use]
pub fn soft_tokens(
    width: usize,
    height: usize,
    patch_size: usize,
    pooling_kernel_size: usize,
    max_soft_tokens: usize,
) -> usize {
    let (w, h) = resized_size(
        width,
        height,
        patch_size,
        pooling_kernel_size,
        max_soft_tokens,
    );
    let side = pooling_kernel_size * patch_size;
    (h / side) * (w / side)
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

/// Keys bicubic kernel (`a = -0.5`), matching Pillow `ImagingResample` `BICUBIC`.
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

/// Exact two-pass Pillow bicubic resize (`width` first, then `height`, matching
/// `strands_decider.core.images.resize_image`).
fn pillow_bicubic_resize_rgb(img: &RgbImage, dst_w: usize, dst_h: usize) -> Vec<u8> {
    let src_w = img.width() as usize;
    let src_h = img.height() as usize;
    let src = img.as_raw();

    // Pass 1: horizontal (src_w x src_h -> dst_w x src_h)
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

    // Pass 2: vertical (dst_w x src_h -> dst_w x dst_h), outer-k linear sweep for L1/SIMD.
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

/// Decodes one base64 (or `data:image/...;base64,`) image string, validates format & size limits,
/// applies EXIF orientation, composites transparency onto white, resizes to Gemma 4's
/// aspect-ratio-preserving grid, and patchifies into BF16 `[-1, 1]` patches.
///
/// # Errors
///
/// Returns [`Gemma4Error::InvalidRequest`] on invalid base64, unsupported format,
/// oversized image, or corrupted pixel data.
pub fn decode_and_prepare_image(
    data: &str,
    patch_size: usize,
    pooling_kernel_size: usize,
    max_soft_tokens: usize,
) -> Result<PreparedImage> {
    let payload = strip_data_uri(data);
    if payload.len() > MAX_IMAGE_BYTES.div_ceil(3) * 4 {
        return Err(Gemma4Error::InvalidRequest(format!(
            "base64 image exceeds {MAX_IMAGE_BYTES} byte decoded limit"
        )));
    }
    let raw = BASE64_STANDARD
        .decode(payload)
        .map_err(|e| Gemma4Error::InvalidRequest(format!("image is not valid base64: {e}")))?;
    if raw.len() > MAX_IMAGE_BYTES {
        return Err(Gemma4Error::InvalidRequest(format!(
            "image is {} bytes; at most {MAX_IMAGE_BYTES} bytes are accepted",
            raw.len()
        )));
    }

    let reader = ImageReader::new(Cursor::new(&raw))
        .with_guessed_format()
        .map_err(|e| Gemma4Error::InvalidRequest(format!("image header unreadable: {e}")))?;
    let format = reader.format().ok_or_else(|| {
        Gemma4Error::InvalidRequest("image could not be read as PNG/JPEG/WEBP/GIF".to_owned())
    })?;
    if !matches!(
        format,
        ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP | ImageFormat::Gif
    ) {
        return Err(Gemma4Error::InvalidRequest(format!(
            "unsupported image format {format:?}; expected PNG/JPEG/WEBP/GIF"
        )));
    }

    let mut decoder = reader
        .into_decoder()
        .map_err(|e| Gemma4Error::InvalidRequest(format!("image decoder failed: {e}")))?;
    let (hdr_w, hdr_h) = decoder.dimensions();
    if hdr_w == 0 || hdr_h == 0 {
        return Err(Gemma4Error::InvalidRequest(format!(
            "image header gives invalid size {hdr_w}x{hdr_h}"
        )));
    }
    if hdr_w.max(hdr_h) > MAX_IMAGE_SIDE {
        return Err(Gemma4Error::InvalidRequest(format!(
            "image side {} exceeds {MAX_IMAGE_SIDE} pixel limit",
            hdr_w.max(hdr_h)
        )));
    }
    if u64::from(hdr_w) * u64::from(hdr_h) > MAX_IMAGE_PIXELS {
        return Err(Gemma4Error::InvalidRequest(format!(
            "image is {hdr_w}x{hdr_h}; at most {MAX_IMAGE_PIXELS} pixels are accepted"
        )));
    }

    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let mut dyn_img = image::DynamicImage::from_decoder(decoder)
        .map_err(|e| Gemma4Error::InvalidRequest(format!("image could not be decoded: {e}")))?;
    dyn_img.apply_orientation(orientation);

    // Composite RGBA/LA/transparent images onto opaque white (matching `strands_decider.images`).
    let rgb = if dyn_img.color().has_alpha() {
        let rgba = dyn_img.to_rgba8();
        let (w, h) = rgba.dimensions();
        let mut out = vec![0_u8; (w as usize) * (h as usize) * 3];
        for (px, dst) in rgba.pixels().zip(out.as_chunks_mut::<3>().0) {
            let a = u32::from(px[3]);
            if a == 255 {
                dst[0] = px[0];
                dst[1] = px[1];
                dst[2] = px[2];
            } else if a == 0 {
                dst[0] = 255;
                dst[1] = 255;
                dst[2] = 255;
            } else {
                let inv = 255 - a;
                dst[0] = ((u32::from(px[0]) * a + 255 * inv + 127) / 255) as u8;
                dst[1] = ((u32::from(px[1]) * a + 255 * inv + 127) / 255) as u8;
                dst[2] = ((u32::from(px[2]) * a + 255 * inv + 127) / 255) as u8;
            }
        }
        RgbImage::from_raw(w, h, out).ok_or_else(|| {
            Gemma4Error::InvalidRequest("failed to build composited RGB image".to_owned())
        })?
    } else {
        dyn_img.to_rgb8()
    };

    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    let (target_w, target_h) = resized_size(w, h, patch_size, pooling_kernel_size, max_soft_tokens);
    let resized = pillow_bicubic_resize_rgb(&rgb, target_w, target_h);

    let patch_w = target_w / patch_size;
    let patch_h = target_h / patch_size;
    let num_patches = patch_w * patch_h;
    let patch_elems = patch_size * patch_size * 3;
    let num_soft_tokens = (patch_w / pooling_kernel_size) * (patch_h / pooling_kernel_size);

    // Gemma 4 patch layout: `[num_patches, patch_size, patch_size, 3]` scaled by `2*(p/255 - 0.5)`.
    let scale = 2.0_f32 / 255.0_f32;
    let lut: [bf16; 256] = std::array::from_fn(|p| bf16::from_f32((p as f32) * scale - 1.0_f32));
    let mut patches_bf16 = Vec::with_capacity(num_patches * patch_elems);
    let patch_row_bytes = patch_size * 3;
    let img_row_bytes = target_w * 3;
    for py in 0..patch_h {
        let y0 = py * patch_size;
        for px in 0..patch_w {
            let x0_bytes = px * patch_row_bytes;
            for dy in 0..patch_size {
                let row_off = (y0 + dy) * img_row_bytes + x0_bytes;
                for &px_byte in &resized[row_off..row_off + patch_row_bytes] {
                    patches_bf16.push(lut[usize::from(px_byte)]);
                }
            }
        }
    }

    Ok(PreparedImage {
        patches_bf16,
        patch_w,
        patch_h,
        num_soft_tokens,
        span_start: 0,
    })
}

struct ClampBounds {
    in_lo: f32,
    in_hi: f32,
    out_lo: f32,
    out_hi: f32,
}

impl ClampBounds {
    const fn has_in_clamp(&self) -> bool {
        self.in_lo > CLAMP_LO_NONE * 0.5 || self.in_hi < CLAMP_HI_NONE * 0.5
    }
}

struct VisionLayer<B: Backend> {
    input_layernorm: B::Buffer,
    /// Load-time fused `[q_proj; k_proj; v_proj]` (`[3 * q_dim, dv]`).
    qkv_proj: B::Buffer,
    qkv_in_lo: f32,
    qkv_in_hi: f32,
    q_out_lo: f32,
    q_out_hi: f32,
    k_out_lo: f32,
    k_out_hi: f32,
    v_out_lo: f32,
    v_out_hi: f32,
    o_proj: B::Buffer,
    o_bounds: ClampBounds,
    q_norm: B::Buffer,
    k_norm: B::Buffer,
    post_attention_layernorm: B::Buffer,
    pre_feedforward_layernorm: B::Buffer,
    /// Load-time fused `[gate_proj; up_proj]` (`[2 * iv, dv]`).
    gate_up_proj: B::Buffer,
    mlp_in_lo: f32,
    mlp_in_hi: f32,
    gate_out_lo: f32,
    gate_out_hi: f32,
    up_out_lo: f32,
    up_out_hi: f32,
    down_proj: B::Buffer,
    down_bounds: ClampBounds,
    post_feedforward_layernorm: B::Buffer,
}

impl<B: Backend> VisionLayer<B> {
    fn memory_bytes(&self) -> usize {
        self.input_layernorm.len_bytes()
            + self.qkv_proj.len_bytes()
            + self.o_proj.len_bytes()
            + self.q_norm.len_bytes()
            + self.k_norm.len_bytes()
            + self.post_attention_layernorm.len_bytes()
            + self.pre_feedforward_layernorm.len_bytes()
            + self.gate_up_proj.len_bytes()
            + self.down_proj.len_bytes()
            + self.post_feedforward_layernorm.len_bytes()
    }
}

/// Pre-allocated GPU scratch buffers for [`VisionTower`] encoding.
pub struct VisionScratch<B: Backend> {
    max_patches: usize,
    hidden: B::Buffer,
    norm: B::Buffer,
    qkv: B::Buffer,
    q: B::Buffer,
    k: B::Buffer,
    v: B::Buffer,
    attn_out: B::Buffer,
    proj_out: B::Buffer,
    gate_up: B::Buffer,
    ff_mid: B::Buffer,
    pooled: B::Buffer,
    pooled_norm: B::Buffer,
}

impl<B: Backend> std::fmt::Debug for VisionScratch<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VisionScratch")
            .field("max_patches", &self.max_patches)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> VisionScratch<B> {
    /// Allocates GPU scratch workspace sized for up to `max_patches` patches.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn allocate(dev: &B, cfg: &Gemma4VisionConfig, max_patches: usize) -> Result<Self> {
        let dv = cfg.hidden_size;
        let iv = cfg.intermediate_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let max_soft = max_patches
            .div_ceil(cfg.pooling_kernel_size * cfg.pooling_kernel_size)
            .max(1);

        Ok(Self {
            max_patches,
            hidden: dev.alloc_buffer(max_patches * dv * 2, Placement::Device)?,
            norm: dev.alloc_buffer(max_patches * dv * 2, Placement::Device)?,
            qkv: dev.alloc_buffer(max_patches * (q_dim + 2 * kv_dim) * 2, Placement::Device)?,
            q: dev.alloc_buffer(max_patches * q_dim * 2, Placement::Device)?,
            k: dev.alloc_buffer(max_patches * kv_dim * 2, Placement::Device)?,
            v: dev.alloc_buffer(max_patches * kv_dim * 2, Placement::Device)?,
            attn_out: dev.alloc_buffer(max_patches * q_dim * 2, Placement::Device)?,
            proj_out: dev.alloc_buffer(max_patches * dv * 2, Placement::Device)?,
            gate_up: dev.alloc_buffer(max_patches * iv * 2 * 2, Placement::Device)?,
            ff_mid: dev.alloc_buffer(max_patches * iv * 2, Placement::Device)?,
            pooled: dev.alloc_buffer(max_soft * dv * 2, Placement::Device)?,
            pooled_norm: dev.alloc_buffer(max_soft * dv * 2, Placement::Device)?,
        })
    }

    /// Grows scratch buffers if `needed_patches` exceeds current capacity.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn ensure_capacity(
        &mut self,
        dev: &B,
        cfg: &Gemma4VisionConfig,
        patches: usize,
    ) -> Result<()> {
        if patches > self.max_patches {
            *self = Self::allocate(dev, cfg, patches)?;
        }
        Ok(())
    }
}

/// GPU-resident Gemma 4 Vision Tower (`vision_tower` + `embed_vision`).
pub struct VisionTower<B: Backend> {
    config: Gemma4VisionConfig,
    text_hidden_size: usize,
    input_proj: B::Buffer,
    position_embedding_table: B::Buffer,
    layers: Vec<VisionLayer<B>>,
    std_bias: Option<B::Buffer>,
    std_scale: Option<B::Buffer>,
    embed_vision_proj: B::Buffer,
    inv_freq: B::Buffer,
    memory_bytes: usize,
}

impl<B: Backend> std::fmt::Debug for VisionTower<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VisionTower")
            .field("layers", &self.layers.len())
            .field("text_hidden_size", &self.text_hidden_size)
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
    }
}

impl<B: Gemma4Backend> VisionTower<B> {
    /// Loads `model.vision_tower.*` and `model.embed_vision.*` onto `dev`.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    /// Loads vision tower and multimodal projector weights onto `dev`.
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error`] on missing tensors or GPU upload failures.
    pub fn load(
        dev: &B,
        repo: &SafetensorsRepo,
        vcfg: &Gemma4VisionConfig,
        text_hidden_size: usize,
    ) -> Result<Self> {
        let pfx = if repo.contains("model.vision_tower.patch_embedder.input_proj.weight") {
            "model.vision_tower"
        } else {
            "vision_tower"
        };
        let ev_pfx = if repo.contains("model.embed_vision.embedding_projection.weight") {
            "model.embed_vision"
        } else {
            "embed_vision"
        };

        let input_proj = load_bf16_buf(
            dev,
            repo,
            &format!("{pfx}.patch_embedder.input_proj.weight"),
        )?;
        let position_embedding_table = load_bf16_buf(
            dev,
            repo,
            &format!("{pfx}.patch_embedder.position_embedding_table"),
        )?;
        let embed_vision_proj = load_bf16_or_dequant_mlx_buf(
            dev,
            repo,
            &format!("{ev_pfx}.embedding_projection.weight"),
        )?;

        let (std_bias, std_scale) = if vcfg.standardize {
            (
                Some(load_f32_buf(dev, repo, &format!("{pfx}.std_bias"))?),
                Some(load_f32_buf(dev, repo, &format!("{pfx}.std_scale"))?),
            )
        } else {
            (None, None)
        };

        let mut layers = Vec::with_capacity(vcfg.num_hidden_layers);
        for l in 0..vcfg.num_hidden_layers {
            let lp = format!("{pfx}.encoder.layers.{l}");
            let qp = format!("{lp}.self_attn.q_proj");
            let kp = format!("{lp}.self_attn.k_proj");
            let vp = format!("{lp}.self_attn.v_proj");
            let op = format!("{lp}.self_attn.o_proj");
            let gp = format!("{lp}.mlp.gate_proj");
            let up = format!("{lp}.mlp.up_proj");
            let dp = format!("{lp}.mlp.down_proj");

            let qb = load_clamp_bounds(repo, &qp, vcfg.use_clipped_linears)?;
            let kb = load_clamp_bounds(repo, &kp, vcfg.use_clipped_linears)?;
            let vb = load_clamp_bounds(repo, &vp, vcfg.use_clipped_linears)?;
            let ob = load_clamp_bounds(repo, &op, vcfg.use_clipped_linears)?;
            let gb = load_clamp_bounds(repo, &gp, vcfg.use_clipped_linears)?;
            let ub = load_clamp_bounds(repo, &up, vcfg.use_clipped_linears)?;
            let db = load_clamp_bounds(repo, &dp, vcfg.use_clipped_linears)?;

            let qkv_proj = load_concat_clippable(dev, repo, &[&qp, &kp, &vp])?;
            let o_proj = load_clippable_weight(dev, repo, &op)?;
            let gate_up_proj = load_concat_clippable(dev, repo, &[&gp, &up])?;
            let down_proj = load_clippable_weight(dev, repo, &dp)?;

            layers.push(VisionLayer {
                input_layernorm: load_bf16_buf(dev, repo, &format!("{lp}.input_layernorm.weight"))?,
                qkv_proj,
                qkv_in_lo: qb.in_lo,
                qkv_in_hi: qb.in_hi,
                q_out_lo: qb.out_lo,
                q_out_hi: qb.out_hi,
                k_out_lo: kb.out_lo,
                k_out_hi: kb.out_hi,
                v_out_lo: vb.out_lo,
                v_out_hi: vb.out_hi,
                o_proj,
                o_bounds: ob,
                q_norm: load_bf16_buf(dev, repo, &format!("{lp}.self_attn.q_norm.weight"))?,
                k_norm: load_bf16_buf(dev, repo, &format!("{lp}.self_attn.k_norm.weight"))?,
                post_attention_layernorm: load_bf16_buf(
                    dev,
                    repo,
                    &format!("{lp}.post_attention_layernorm.weight"),
                )?,
                pre_feedforward_layernorm: load_bf16_buf(
                    dev,
                    repo,
                    &format!("{lp}.pre_feedforward_layernorm.weight"),
                )?,
                gate_up_proj,
                mlp_in_lo: gb.in_lo,
                mlp_in_hi: gb.in_hi,
                gate_out_lo: gb.out_lo,
                gate_out_hi: gb.out_hi,
                up_out_lo: ub.out_lo,
                up_out_hi: ub.out_hi,
                down_proj,
                down_bounds: db,
                post_feedforward_layernorm: load_bf16_buf(
                    dev,
                    repo,
                    &format!("{lp}.post_feedforward_layernorm.weight"),
                )?,
            });
        }

        // Precompute 2D axial RoPE inverse frequencies (`spatial_dim = head_dim / 2`).
        let spatial_dim = vcfg.head_dim / 2;
        let quarter = spatial_dim / 2;
        let base = vcfg.rope_parameters.rope_theta;
        let inv_freq_host: Vec<f32> = (0..quarter)
            .map(|j| (1.0 / base.powf((2 * j) as f64 / spatial_dim as f64)) as f32)
            .collect();
        let inv_freq = dev.buffer_from_slice(&inv_freq_host)?;

        let mut memory_bytes = input_proj.len_bytes()
            + position_embedding_table.len_bytes()
            + embed_vision_proj.len_bytes()
            + inv_freq.len_bytes()
            + std_bias.as_ref().map_or(0, DeviceBuffer::len_bytes)
            + std_scale.as_ref().map_or(0, DeviceBuffer::len_bytes);
        for layer in &layers {
            memory_bytes += layer.memory_bytes();
        }

        Ok(Self {
            config: vcfg.clone(),
            text_hidden_size,
            input_proj,
            position_embedding_table,
            layers,
            std_bias,
            std_scale,
            embed_vision_proj,
            inv_freq,
            memory_bytes,
        })
    }

    /// Returns the vision tower configuration.
    #[must_use]
    pub const fn config(&self) -> &Gemma4VisionConfig {
        &self.config
    }

    /// Returns total resident GPU memory in bytes.
    #[must_use]
    pub const fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }

    /// Appends all GPU weight buffers owned by the vision tower & embedder so the parent model can
    /// wire/prefetch them into VRAM (`dev.wire_buffers`) once at load time.
    /// Appends all GPU weight buffers for residency pinning.
    pub fn collect_weight_buffers<'a>(&'a self, out: &mut Vec<&'a B::Buffer>) {
        out.push(&self.input_proj);
        out.push(&self.position_embedding_table);
        out.push(&self.embed_vision_proj);
        out.push(&self.inv_freq);
        if let Some(b) = &self.std_bias {
            out.push(b);
        }
        if let Some(s) = &self.std_scale {
            out.push(s);
        }
        for l in &self.layers {
            out.push(&l.input_layernorm);
            out.push(&l.qkv_proj);
            out.push(&l.o_proj);
            out.push(&l.q_norm);
            out.push(&l.k_norm);
            out.push(&l.post_attention_layernorm);
            out.push(&l.pre_feedforward_layernorm);
            out.push(&l.gate_up_proj);
            out.push(&l.down_proj);
            out.push(&l.post_feedforward_layernorm);
        }
    }

    /// Encodes one [`PreparedImage`] on GPU and writes `[num_soft_tokens, text_hidden_size]`
    /// BF16 embeddings directly into `out_text_embeds`.
    #[allow(
        clippy::too_many_arguments,
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation
    )]
    /// Encodes one prepared image patch tensor into `[num_soft_tokens, text_hidden_size]`.
    ///
    /// # Errors
    ///
    /// Propagates GPU dispatch errors.
    pub fn encode_image(
        &self,
        kernels: &Gemma4Kernels<B>,
        batch: &mut B::Batch,
        scratch: &VisionScratch<B>,
        patches_buf: B::View<'_>,
        patch_w: usize,
        patch_h: usize,
        out_text_embeds: B::View<'_>,
    ) -> Result<()> {
        let cfg = &self.config;
        let n = (patch_w * patch_h) as u32;
        let dv = cfg.hidden_size as u32;
        let iv = cfg.intermediate_size as u32;
        let n_heads = cfg.num_attention_heads as u32;
        let kv_heads = cfg.num_key_value_heads as u32;
        let hd = cfg.head_dim as u32;
        let q_dim = n_heads * hd;
        let kv_dim = kv_heads * hd;
        let patch_dim = (cfg.patch_size * cfg.patch_size * 3) as u32;
        let eps = cfg.rms_norm_eps;
        let k_pool = cfg.pooling_kernel_size as u32;
        let num_soft =
            ((patch_w / cfg.pooling_kernel_size) * (patch_h / cfg.pooling_kernel_size)) as u32;

        // 1. Patch Embedder: `hidden = patches @ input_proj^T + pos_table[0, px] + pos_table[1,
        //    py]`
        kernels.linear_bf16(
            batch,
            patches_buf,
            self.input_proj.view(),
            scratch.hidden.view(),
            n,
            dv,
            patch_dim,
        )?;
        batch.barrier()?;
        kernels.vision_patch_pos_add(
            batch,
            scratch.hidden.view(),
            self.position_embedding_table.view(),
            VisionPosAddParams {
                patch_w: patch_w as u32,
                patch_h: patch_h as u32,
                hidden_size: dv,
                pos_table_len: cfg.position_embedding_size as u32,
            },
        )?;
        batch.barrier()?;

        // 2. Vision Encoder Layers (fused QKV, fused Gate+Up, fused clamped norms, NAX/TC
        //    FlashAttention-2)
        if let Some(first) = self.layers.first() {
            kernels.rmsnorm_clamped(
                batch,
                scratch.hidden.view(),
                first.input_layernorm.view(),
                scratch.norm.view(),
                RmsNormClampedParams {
                    s: n,
                    d: dv,
                    eps,
                    in_lo: CLAMP_LO_NONE,
                    in_hi: CLAMP_HI_NONE,
                    out_lo: first.qkv_in_lo,
                    out_hi: first.qkv_in_hi,
                    _pad: 0,
                },
            )?;
            batch.barrier()?;
        }

        let num_layers = self.layers.len();
        for (l, layer) in self.layers.iter().enumerate() {
            // Fused QKV GEMM (`[N, dv] @ [3*q_dim, dv]^T`)
            kernels.linear_bf16(
                batch,
                scratch.norm.view(),
                layer.qkv_proj.view(),
                scratch.qkv.view(),
                n,
                q_dim + 2 * kv_dim,
                dv,
            )?;
            batch.barrier()?;

            // Fused output-clamp + per-head norm + 2D Axial RoPE + Q/K/V split
            kernels.vision_qkv_clamp_norm_rope_split(
                batch,
                scratch.qkv.view(),
                layer.q_norm.view(),
                layer.k_norm.view(),
                self.inv_freq.view(),
                scratch.q.view(),
                scratch.k.view(),
                scratch.v.view(),
                VisionQkvSplitParams {
                    patch_w: patch_w as u32,
                    patch_h: patch_h as u32,
                    heads: n_heads,
                    head_dim: hd,
                    eps,
                    q_lo: layer.q_out_lo,
                    q_hi: layer.q_out_hi,
                    k_lo: layer.k_out_lo,
                    k_hi: layer.k_out_hi,
                    v_lo: layer.v_out_lo,
                    v_hi: layer.v_out_hi,
                    _pad: 0,
                },
            )?;
            batch.barrier()?;

            // Hardware NAX / Tensor Core FlashAttention-2 bidirectional SDPA
            kernels.vision_bidir_sdpa(
                batch,
                scratch.q.view(),
                scratch.k.view(),
                scratch.v.view(),
                scratch.attn_out.view(),
                VisionSdpaParams {
                    seq_len: n,
                    n_heads,
                    head_dim: hd,
                    scale: 1.0,
                },
            )?;
            batch.barrier()?;

            if layer.o_bounds.has_in_clamp() {
                kernels.clamp_bf16(
                    batch,
                    scratch.attn_out.view(),
                    scratch.attn_out.view(),
                    n * q_dim,
                    layer.o_bounds.in_lo,
                    layer.o_bounds.in_hi,
                )?;
                batch.barrier()?;
            }
            kernels.linear_bf16(
                batch,
                scratch.attn_out.view(),
                layer.o_proj.view(),
                scratch.proj_out.view(),
                n,
                dv,
                q_dim,
            )?;
            batch.barrier()?;
            // Fused o_proj output-clamp + post_attention_layernorm
            kernels.rmsnorm_clamped(
                batch,
                scratch.proj_out.view(),
                layer.post_attention_layernorm.view(),
                scratch.proj_out.view(),
                RmsNormClampedParams {
                    s: n,
                    d: dv,
                    eps,
                    in_lo: layer.o_bounds.out_lo,
                    in_hi: layer.o_bounds.out_hi,
                    out_lo: CLAMP_LO_NONE,
                    out_hi: CLAMP_HI_NONE,
                    _pad: 0,
                },
            )?;
            batch.barrier()?;

            // Fused `hidden += proj_out` + `pre_feedforward_layernorm` + `mlp_in_clamp`
            kernels.residual_add_rmsnorm_clamped(
                batch,
                scratch.hidden.view(),
                scratch.proj_out.view(),
                layer.pre_feedforward_layernorm.view(),
                scratch.norm.view(),
                n,
                dv,
                eps,
                1.0,
                layer.mlp_in_lo,
                layer.mlp_in_hi,
            )?;
            batch.barrier()?;

            // Fused Gate+Up GEMM (`[N, dv] @ [2*iv, dv]^T`)
            kernels.linear_bf16(
                batch,
                scratch.norm.view(),
                layer.gate_up_proj.view(),
                scratch.gate_up.view(),
                n,
                iv * 2,
                dv,
            )?;
            batch.barrier()?;

            // Fused gate_clamp + up_clamp + GeGLU + down_in_clamp
            kernels.vision_geglu_clamped_split(
                batch,
                scratch.gate_up.view(),
                scratch.ff_mid.view(),
                VisionGegluSplitParams {
                    m: n,
                    inter: iv,
                    gate_lo: layer.gate_out_lo,
                    gate_hi: layer.gate_out_hi,
                    up_lo: layer.up_out_lo,
                    up_hi: layer.up_out_hi,
                    out_lo: layer.down_bounds.in_lo,
                    out_hi: layer.down_bounds.in_hi,
                },
            )?;
            batch.barrier()?;

            kernels.linear_bf16(
                batch,
                scratch.ff_mid.view(),
                layer.down_proj.view(),
                scratch.proj_out.view(),
                n,
                dv,
                iv,
            )?;
            batch.barrier()?;

            // Fused down_proj output-clamp + post_feedforward_layernorm
            kernels.rmsnorm_clamped(
                batch,
                scratch.proj_out.view(),
                layer.post_feedforward_layernorm.view(),
                scratch.proj_out.view(),
                RmsNormClampedParams {
                    s: n,
                    d: dv,
                    eps,
                    in_lo: layer.down_bounds.out_lo,
                    in_hi: layer.down_bounds.out_hi,
                    out_lo: CLAMP_LO_NONE,
                    out_hi: CLAMP_HI_NONE,
                    _pad: 0,
                },
            )?;
            batch.barrier()?;

            if l + 1 < num_layers {
                let next = &self.layers[l + 1];
                kernels.residual_add_rmsnorm_clamped(
                    batch,
                    scratch.hidden.view(),
                    scratch.proj_out.view(),
                    next.input_layernorm.view(),
                    scratch.norm.view(),
                    n,
                    dv,
                    eps,
                    1.0,
                    next.qkv_in_lo,
                    next.qkv_in_hi,
                )?;
            } else {
                kernels.residual_add_scaled(
                    batch,
                    scratch.hidden.view(),
                    scratch.proj_out.view(),
                    n * dv,
                    1.0,
                )?;
            }
            batch.barrier()?;
        }

        // 3. Spatial `k x k` average pooler + `sqrt(hidden_size)` (+ optional standardize)
        kernels.vision_pool_scale(
            batch,
            scratch.hidden.view(),
            self.std_bias.as_ref().map(DeviceBuffer::view),
            self.std_scale.as_ref().map(DeviceBuffer::view),
            scratch.pooled.view(),
            VisionPoolParams {
                patch_w: patch_w as u32,
                patch_h: patch_h as u32,
                kernel: k_pool,
                hidden_size: dv,
                root_hidden: (cfg.hidden_size as f32).sqrt(),
                standardize: u32::from(cfg.standardize),
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        batch.barrier()?;

        // 4. `Gemma4MultimodalEmbedder`: parameter-free RMSNorm -> `embedding_projection`
        kernels.rmsnorm(
            batch,
            scratch.pooled.view(),
            None,
            scratch.pooled_norm.view(),
            num_soft,
            dv,
            eps,
        )?;
        batch.barrier()?;
        kernels.linear_bf16(
            batch,
            scratch.pooled_norm.view(),
            self.embed_vision_proj.view(),
            out_text_embeds,
            num_soft,
            self.text_hidden_size as u32,
            dv,
        )?;
        batch.barrier()?;
        Ok(())
    }
}

fn load_clamp_bounds(
    repo: &SafetensorsRepo,
    prefix: &str,
    use_clipped: bool,
) -> Result<ClampBounds> {
    if !use_clipped {
        return Ok(ClampBounds {
            in_lo: CLAMP_LO_NONE,
            in_hi: CLAMP_HI_NONE,
            out_lo: CLAMP_LO_NONE,
            out_hi: CLAMP_HI_NONE,
        });
    }
    let finite_lo = |v: f32| if v.is_finite() { v } else { CLAMP_LO_NONE };
    let finite_hi = |v: f32| if v.is_finite() { v } else { CLAMP_HI_NONE };
    Ok(ClampBounds {
        in_lo: finite_lo(load_scalar_f32(
            repo,
            &format!("{prefix}.input_min"),
            CLAMP_LO_NONE,
        )?),
        in_hi: finite_hi(load_scalar_f32(
            repo,
            &format!("{prefix}.input_max"),
            CLAMP_HI_NONE,
        )?),
        out_lo: finite_lo(load_scalar_f32(
            repo,
            &format!("{prefix}.output_min"),
            CLAMP_LO_NONE,
        )?),
        out_hi: finite_hi(load_scalar_f32(
            repo,
            &format!("{prefix}.output_max"),
            CLAMP_HI_NONE,
        )?),
    })
}

fn resolve_clippable_weight_name(repo: &SafetensorsRepo, prefix: &str) -> String {
    let linear_name = format!("{prefix}.linear.weight");
    if repo.contains(&linear_name) {
        linear_name
    } else {
        format!("{prefix}.weight")
    }
}

fn load_clippable_weight<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    prefix: &str,
) -> Result<B::Buffer> {
    let wname = resolve_clippable_weight_name(repo, prefix);
    load_bf16_buf(dev, repo, &wname)
}

fn load_concat_clippable<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    prefixes: &[&str],
) -> Result<B::Buffer> {
    let names: Vec<String> = prefixes
        .iter()
        .map(|p| resolve_clippable_weight_name(repo, p))
        .collect();
    let mut total_bytes = 0_usize;
    for name in &names {
        let meta = repo.meta(name).ok_or_else(|| Gemma4Error::Weight {
            name: name.clone(),
            reason: "tensor not found".to_owned(),
        })?;
        let elems: usize = meta.shape.iter().product();
        total_bytes += elems * 2;
    }
    let mut combined = Vec::with_capacity(total_bytes);
    for name in &names {
        let (meta, raw) = repo.read_vec(name)?;
        match meta.dtype {
            StDtype::BF16 => combined.extend_from_slice(&raw),
            StDtype::F32 => {
                for &b in raw.as_chunks::<4>().0 {
                    let bits = bf16::from_f32(f32::from_le_bytes(b))
                        .to_bits()
                        .to_le_bytes();
                    combined.extend_from_slice(&bits);
                }
            }
            other => {
                return Err(Gemma4Error::Weight {
                    name: name.clone(),
                    reason: format!("unsupported dtype {other:?} (expected BF16 or F32)"),
                });
            }
        }
    }
    Ok(dev.buffer_from_slice(&combined)?)
}

fn load_bf16_buf<B: Backend>(dev: &B, repo: &SafetensorsRepo, name: &str) -> Result<B::Buffer> {
    let meta = repo.meta(name).ok_or_else(|| Gemma4Error::Weight {
        name: name.to_owned(),
        reason: "tensor not found".to_owned(),
    })?;
    match meta.dtype {
        StDtype::BF16 => Ok(repo.load_buffer(dev, name)?.1),
        StDtype::F32 => {
            let (_, raw) = repo.read_vec(name)?;
            let out: Vec<u16> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| bf16::from_f32(f32::from_le_bytes(b)).to_bits())
                .collect();
            Ok(dev.buffer_from_slice(&out)?)
        }
        other => Err(Gemma4Error::Weight {
            name: name.to_owned(),
            reason: format!("unsupported dtype {other:?} (expected BF16 or F32)"),
        }),
    }
}

fn load_bf16_vec(repo: &SafetensorsRepo, name: &str) -> Result<Vec<bf16>> {
    let (meta, raw) = repo.read_vec(name)?;
    match meta.dtype {
        StDtype::BF16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b))
            .collect()),
        StDtype::F16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_f32(half::f16::from_le_bytes(b).to_f32()))
            .collect()),
        StDtype::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| bf16::from_f32(f32::from_le_bytes(b)))
            .collect()),
        other => Err(Gemma4Error::Weight {
            name: name.to_owned(),
            reason: format!("unsupported dtype {other:?} (expected BF16, F16, or F32)"),
        }),
    }
}

#[allow(clippy::cast_precision_loss)]
fn load_bf16_or_dequant_mlx_buf<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    name: &str,
) -> Result<B::Buffer> {
    let meta = repo.meta(name).ok_or_else(|| Gemma4Error::Weight {
        name: name.to_owned(),
        reason: "tensor not found".to_owned(),
    })?;
    if meta.dtype != StDtype::U32 {
        return load_bf16_buf(dev, repo, name);
    }
    let stem = name.strip_suffix(".weight").unwrap_or(name);
    let scales_key = format!("{stem}.scales");
    let biases_key = format!("{stem}.biases");
    if meta.shape.len() != 2 || !repo.contains(&scales_key) || !repo.contains(&biases_key) {
        return Err(Gemma4Error::Weight {
            name: name.to_owned(),
            reason: "U32 vision projection missing MLX `.scales`/`.biases`".to_owned(),
        });
    }
    let rows = meta.shape[0];
    let packed_cols = meta.shape[1];
    let s_meta = repo.meta(&scales_key).ok_or_else(|| Gemma4Error::Weight {
        name: scales_key.clone(),
        reason: "missing scales".to_owned(),
    })?;
    let n_groups = s_meta.shape.get(1).copied().unwrap_or(0);
    if rows == 0 || packed_cols == 0 || n_groups == 0 {
        return Err(Gemma4Error::Weight {
            name: name.to_owned(),
            reason: "invalid quantized vision projection shape".to_owned(),
        });
    }
    let (_, raw_w) = repo.read_vec(name)?;
    let scales = load_bf16_vec(repo, &scales_key)?;
    let biases = load_bf16_vec(repo, &biases_key)?;
    // Infer 4-bit vs 8-bit from packed U32 words vs group count (MLX default group_size = 64 or
    // 32).
    let (bits, vals_per_u32, group_size) = if (packed_cols * 8).is_multiple_of(n_groups)
        && ((packed_cols * 8) / n_groups == 64 || (packed_cols * 8) / n_groups == 32)
    {
        (4_usize, 8_usize, (packed_cols * 8) / n_groups)
    } else if (packed_cols * 4).is_multiple_of(n_groups) {
        (8_usize, 4_usize, (packed_cols * 4) / n_groups)
    } else {
        return Err(Gemma4Error::Weight {
            name: name.to_owned(),
            reason: format!(
                "cannot infer MLX bit-width for shape {:?} with {n_groups} groups",
                meta.shape
            ),
        });
    };
    let in_dim = packed_cols * vals_per_u32;
    if scales.len() < rows * n_groups || biases.len() < rows * n_groups {
        return Err(Gemma4Error::Weight {
            name: name.to_owned(),
            reason: "MLX scales/biases shorter than rows * n_groups".to_owned(),
        });
    }
    let mask = (1_u32 << bits) - 1;
    let mut out = vec![0_u16; rows * in_dim];
    let words = raw_w.as_chunks::<4>().0;
    if words.len() < rows * packed_cols {
        return Err(Gemma4Error::Weight {
            name: name.to_owned(),
            reason: "MLX quantized weight buffer shorter than rows * packed_cols".to_owned(),
        });
    }
    for r in 0..rows {
        let w_row = &words[r * packed_cols..(r + 1) * packed_cols];
        let s_row = &scales[r * n_groups..(r + 1) * n_groups];
        let b_row = &biases[r * n_groups..(r + 1) * n_groups];
        let dst_row = &mut out[r * in_dim..(r + 1) * in_dim];
        for (wp, &b4) in w_row.iter().enumerate() {
            let packed = u32::from_le_bytes(b4);
            let base_c = wp * vals_per_u32;
            for k in 0..vals_per_u32 {
                let c = base_c + k;
                let g = c / group_size;
                let q = ((packed >> (k * bits)) & mask) as f32;
                let val = q * s_row[g].to_f32() + b_row[g].to_f32();
                dst_row[c] = bf16::from_f32(val).to_bits();
            }
        }
    }
    Ok(dev.buffer_from_slice(&out)?)
}

fn load_f32_buf<B: Backend>(dev: &B, repo: &SafetensorsRepo, name: &str) -> Result<B::Buffer> {
    let (meta, raw) = repo.read_vec(name)?;
    let vals: Vec<f32> = match meta.dtype {
        StDtype::F32 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect(),
        StDtype::BF16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b).to_f32())
            .collect(),
        other => {
            return Err(Gemma4Error::Weight {
                name: name.to_owned(),
                reason: format!("unsupported dtype {other:?} (expected F32 or BF16)"),
            });
        }
    };
    Ok(dev.buffer_from_slice(&vals)?)
}

fn load_scalar_f32(repo: &SafetensorsRepo, name: &str, default_val: f32) -> Result<f32> {
    if !repo.contains(name) {
        return Ok(default_val);
    }
    let (meta, raw) = repo.read_vec(name)?;
    match meta.dtype {
        StDtype::BF16 => {
            if raw.len() < 2 {
                return Ok(default_val);
            }
            Ok(bf16::from_le_bytes([raw[0], raw[1]]).to_f32())
        }
        StDtype::F32 => {
            if raw.len() < 4 {
                return Ok(default_val);
            }
            Ok(f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
        }
        other => Err(Gemma4Error::Weight {
            name: name.to_owned(),
            reason: format!("unsupported scalar dtype {other:?}"),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_compute_aspect_ratio_preserving_soft_tokens_matching_gemma4() {
        assert_eq!(resized_size(1920, 1080, 16, 3, 280), (1056, 576));
        assert_eq!(soft_tokens(1920, 1080, 16, 3, 280), 264);
        assert_eq!(resized_size(1000, 1000, 16, 3, 280), (768, 768));
        assert_eq!(soft_tokens(1000, 1000, 16, 3, 280), 256);
    }
}

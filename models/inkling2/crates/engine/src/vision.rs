//! Multimodal ViT vision tower (`model.visual.*`) for `Inkling2LoopForConditionalGeneration`
//! (`clade:PLAN-121` Phase 5.1, `clade:DES-525` §5.2).
//!
//! Matches official `Inkling2VisionModel` semantics:
//! - Bottom/right `-1.0` padding (on `0..255` scale prior to rescaling/normalization) to multiples
//!   of `native_patch_size * adapter_merge_size`, packed in `HWC` `[P, P, 3]` patch order;
//! - Half-pixel `align_corners = false` bilinear 2D positional embedding interpolation;
//! - 2D axial vision RoPE (`[CLS]` at `(0,0)`, patch `(gy,gx)` at 1-indexed `(gx+1, gy+1)`) applied
//!   to `Q` and `K` in every ViT layer;
//! - Exact `erf`-based GELU and GPU-resident LayerScale residuals;
//! - Single GPU command batch (`1` `commit_and_wait` per image) via `tensa-ops` [`SharedVisionOps`]
//!   + [`Inkling2VisionKernels`].
#![forbid(unsafe_code)]

use std::{path::Path, sync::Arc};

use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, SafetensorsRepo};
use tensa_ops::SharedVisionOps;

pub use crate::vision_io::save_synthetic_vision_safetensors;
use crate::{
    config::{Inkling2TextConfig, Inkling2VisionConfig},
    error::{Inkling2Error, Result},
    kernels::Inkling2Backend,
    model_aux::checked_size,
    vision_io::{LoadedVisionWeights, VisionLayerWeights, load_vision_weights},
    vision_kernels::Inkling2VisionKernels,
};

/// Returns `true` when `repo` contains any `model.visual.*` or `visual.*` tensor.
#[must_use]
pub fn repo_has_vision_weights(repo: &SafetensorsRepo) -> bool {
    repo.tensor_names()
        .any(|name| name.starts_with("model.visual.") || name.starts_with("visual."))
}

/// Checks whether a checkpoint directory contains multimodal vision weights either as a sidecar
/// `vision.safetensors` file or embedded inside `model*.safetensors`.
///
/// # Errors
///
/// Propagates safetensors open/header errors.
pub fn checkpoint_has_vision_weights(dir: &Path) -> Result<bool> {
    if dir.join("vision.safetensors").is_file() {
        return Ok(true);
    }
    Ok(SafetensorsRepo::any_tensor_name(dir, |name| {
        name.starts_with("model.visual.") || name.starts_with("visual.")
    })?)
}

/// Maximum padded image dimension accepted at the preprocessing boundary (`8192` pixels).
pub const MAX_VISION_IMAGE_DIM: usize = 8192;

/// Image normalization constants applied after rescaling (`* 1/255`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Inkling2ImagePreprocessConfig {
    /// Per-channel RGB normalization mean in `[0, 1]` scale (default `[0.5, 0.5, 0.5]`).
    pub mean: [f32; 3],
    /// Per-channel RGB normalization std in `[0, 1]` scale (default `[0.5, 0.5, 0.5]`).
    pub std: [f32; 3],
}

impl Default for Inkling2ImagePreprocessConfig {
    fn default() -> Self {
        Self {
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
        }
    }
}

/// Validates, bottom/right pads (with official `-1.0` fill on the `0..255` scale when unaligned),
/// normalizes, and packs `HWC` `[P, P, 3]` FP32 patch vectors `[grid_h * grid_w, 3 * P * P]` from
/// a packed `HWC` `u8` RGB buffer.
///
/// # Errors
///
/// Returns [`Inkling2Error::InvalidArgs`] on empty/oversized dimensions, invalid normalization
/// constants, or mismatched byte length.
pub fn preprocess_rgb_patches(
    rgb_u8: &[u8],
    width: usize,
    height: usize,
    cfg: &Inkling2VisionConfig,
    norm: Inkling2ImagePreprocessConfig,
) -> Result<(Vec<f32>, usize, usize)> {
    let p = cfg.native_patch_size;
    let m = cfg.adapter_merge_size;
    let align = p
        .checked_mul(m)
        .filter(|&v| v > 0)
        .ok_or_else(|| Inkling2Error::InvalidArgs("invalid patch/merge size".to_owned()))?;
    if width == 0 || height == 0 || width > MAX_VISION_IMAGE_DIM || height > MAX_VISION_IMAGE_DIM {
        return Err(Inkling2Error::InvalidArgs(format!(
            "image dimensions {width}x{height} must be in 1..={MAX_VISION_IMAGE_DIM}"
        )));
    }
    let pad_w = width
        .div_ceil(align)
        .checked_mul(align)
        .ok_or_else(|| Inkling2Error::InvalidArgs("padded image width overflow".to_owned()))?;
    let pad_h = height
        .div_ceil(align)
        .checked_mul(align)
        .ok_or_else(|| Inkling2Error::InvalidArgs("padded image height overflow".to_owned()))?;
    if pad_w > MAX_VISION_IMAGE_DIM || pad_h > MAX_VISION_IMAGE_DIM {
        return Err(Inkling2Error::InvalidArgs(format!(
            "padded image dimensions {pad_w}x{pad_h} exceed MAX_VISION_IMAGE_DIM \
             ({MAX_VISION_IMAGE_DIM})"
        )));
    }
    let expected_bytes = checked_size(&[width, height, 3])?;
    if rgb_u8.len() != expected_bytes {
        return Err(Inkling2Error::InvalidArgs(format!(
            "rgb buffer len {} != expected {expected_bytes} ({width}x{height}x3)",
            rgb_u8.len()
        )));
    }
    if norm.std.iter().any(|&s| !s.is_finite() || s <= 0.0)
        || norm.mean.iter().any(|&v| !v.is_finite())
    {
        return Err(Inkling2Error::InvalidArgs(
            "image normalization mean/std must be finite with std > 0".to_owned(),
        ));
    }

    let grid_h = pad_h / p;
    let grid_w = pad_w / p;
    let p_dim = cfg.patch_dim();
    let total_floats = checked_size(&[grid_h, grid_w, p_dim])?;
    let mut patches = vec![0.0_f32; total_floats];
    let inv_255 = 1.0_f32 / 255.0;
    let inv_std = [
        1.0_f32 / norm.std[0],
        1.0_f32 / norm.std[1],
        1.0_f32 / norm.std[2],
    ];
    let pad_vals = [
        (-inv_255 - norm.mean[0]) * inv_std[0],
        (-inv_255 - norm.mean[1]) * inv_std[1],
        (-inv_255 - norm.mean[2]) * inv_std[2],
    ];

    // Official Inkling-2-Mini patch layout is HWC: (py * P + px) * 3 + c
    for gy in 0..grid_h {
        for gx in 0..grid_w {
            let patch_base = (gy * grid_w + gx) * p_dim;
            for py in 0..p {
                let img_y = gy * p + py;
                let row_in = img_y < height;
                for px in 0..p {
                    let img_x = gx * p + px;
                    let pix_off = patch_base + (py * p + px) * 3;
                    if row_in && img_x < width {
                        let rgb_base = (img_y * width + img_x) * 3;
                        for (c, (&mean_c, &inv_std_c)) in
                            norm.mean.iter().zip(inv_std.iter()).enumerate()
                        {
                            let raw = f32::from(rgb_u8.get(rgb_base + c).copied().unwrap_or(0));
                            let val = (raw * inv_255 - mean_c) * inv_std_c;
                            if let Some(dst) = patches.get_mut(pix_off + c) {
                                *dst = val;
                            }
                        }
                    } else if let Some(dst_rgb) = patches.get_mut(pix_off..pix_off + 3) {
                        dst_rgb.copy_from_slice(&pad_vals);
                    }
                }
            }
        }
    }
    Ok((patches, grid_h, grid_w))
}

/// Bilinearly interpolates a `[src_grid * src_grid, hidden]` 2D positional embedding table to
/// `[dst_h * dst_w, hidden]` using exact PyTorch half-pixel `align_corners = false` semantics
/// (`src = (idx + 0.5) * (src_grid / dst) - 0.5` with signed border clamping).
#[must_use]
pub fn interpolate_pos_embeddings_bilinear(
    pos_emb: &[f32],
    src_grid: usize,
    dst_h: usize,
    dst_w: usize,
    hidden: usize,
) -> Vec<f32> {
    if src_grid == 0 || dst_h == 0 || dst_w == 0 || hidden == 0 {
        return Vec::new();
    }
    if dst_h == src_grid && dst_w == src_grid && pos_emb.len() == src_grid * src_grid * hidden {
        return pos_emb.to_vec();
    }
    let Some(out_len) = dst_h.checked_mul(dst_w).and_then(|v| v.checked_mul(hidden)) else {
        return Vec::new();
    };
    let mut out = vec![0.0_f32; out_len];
    let max_idx = (src_grid - 1) as isize;
    let ratio_y = (src_grid as f32) / (dst_h as f32);
    let ratio_x = (src_grid as f32) / (dst_w as f32);

    for dy in 0..dst_h {
        let sy = ((dy as f32) + 0.5) * ratio_y - 0.5;
        let yf = sy.floor() as isize;
        let y0 = yf.clamp(0, max_idx) as usize;
        let y1 = (yf + 1).clamp(0, max_idx) as usize;
        let wy = sy - (yf as f32);
        let wy0 = 1.0_f32 - wy;

        for dx in 0..dst_w {
            let sx = ((dx as f32) + 0.5) * ratio_x - 0.5;
            let xf = sx.floor() as isize;
            let x0 = xf.clamp(0, max_idx) as usize;
            let x1 = (xf + 1).clamp(0, max_idx) as usize;
            let wx = sx - (xf as f32);
            let wx0 = 1.0_f32 - wx;

            let i00 = (y0 * src_grid + x0) * hidden;
            let i01 = (y0 * src_grid + x1) * hidden;
            let i10 = (y1 * src_grid + x0) * hidden;
            let i11 = (y1 * src_grid + x1) * hidden;
            let dst_base = (dy * dst_w + dx) * hidden;

            let w00 = wy0 * wx0;
            let w01 = wy0 * wx;
            let w10 = wy * wx0;
            let w11 = wy * wx;

            if let (Some(s00), Some(s01), Some(s10), Some(s11), Some(dst)) = (
                pos_emb.get(i00..i00 + hidden),
                pos_emb.get(i01..i01 + hidden),
                pos_emb.get(i10..i10 + hidden),
                pos_emb.get(i11..i11 + hidden),
                out.get_mut(dst_base..dst_base + hidden),
            ) {
                for c in 0..hidden {
                    if let (Some(d_slot), Some(&v00), Some(&v01), Some(&v10), Some(&v11)) = (
                        dst.get_mut(c),
                        s00.get(c),
                        s01.get(c),
                        s10.get(c),
                        s11.get(c),
                    ) {
                        *d_slot = w00 * v00 + w01 * v01 + w10 * v10 + w11 * v11;
                    }
                }
            }
        }
    }
    out
}

/// Precomputes interleaved `(cos, sin)` tables `[1 + grid_h * grid_w, head_dim]` for official
/// `Inkling2VisionRotaryEmbedding` (2D axial RoPE).
///
/// - Token `0` (`[CLS]`): `(pos_w, pos_h) = (0, 0)` (identity `cos = 1, sin = 0`).
/// - Patch `(gy, gx)` at token `1 + gy * grid_w + gx`: 1-indexed `(pos_w = gx + 1, pos_h = gy +
///   1)`.
/// - Channels `0..head_dim/2` carry width frequencies; `head_dim/2..head_dim` carry height
///   frequencies; each pair `(2j, 2j+1)` stores `(cos(theta_j), sin(theta_j))`.
///
/// # Errors
///
/// Returns [`Inkling2Error::InvalidArgs`] on invalid geometry or non-positive `rope_theta`.
pub fn compute_vision_axial_rope_cos_sin(
    grid_h: usize,
    grid_w: usize,
    head_dim: usize,
    rope_theta: f32,
) -> Result<Vec<f32>> {
    if grid_h == 0
        || grid_w == 0
        || head_dim == 0
        || !head_dim.is_multiple_of(4)
        || !rope_theta.is_finite()
        || rope_theta <= 0.0
    {
        return Err(Inkling2Error::InvalidArgs(format!(
            "invalid axial vision RoPE params: grid={grid_h}x{grid_w}, head_dim={head_dim}, \
             theta={rope_theta}"
        )));
    }
    let n_patches = checked_size(&[grid_h, grid_w])?;
    let seq_len = n_patches
        .checked_add(1)
        .ok_or_else(|| Inkling2Error::InvalidArgs("vision seq_len overflow".to_owned()))?;
    let total = checked_size(&[seq_len, head_dim])?;
    let spatial_dim = head_dim / 2;
    let half_spatial = spatial_dim / 2;
    let half_hd = head_dim / 2;

    let theta = f64::from(rope_theta);
    let mut inv_freq = Vec::with_capacity(half_spatial);
    for j in 0..half_spatial {
        let exp = (2 * j) as f64 / (spatial_dim as f64);
        inv_freq.push(1.0_f64 / theta.powf(exp));
    }

    let mut cos_sin = vec![0.0_f32; total];
    // Token 0 ([CLS]): (0, 0) -> cos = 1.0, sin = 0.0
    for pair in 0..half_hd {
        if let Some(c) = cos_sin.get_mut(2 * pair) {
            *c = 1.0_f32;
        }
    }
    // Patch tokens: 1-indexed (gx + 1, gy + 1)
    for gy in 0..grid_h {
        let pos_h = (gy + 1) as f64;
        for gx in 0..grid_w {
            let pos_w = (gx + 1) as f64;
            let tok = 1 + gy * grid_w + gx;
            let base = tok * head_dim;
            for j in 0..half_spatial {
                let aw = pos_w * inv_freq.get(j).copied().unwrap_or(0.0);
                let ah = pos_h * inv_freq.get(j).copied().unwrap_or(0.0);
                let w_off = base + 2 * j;
                let h_off = base + spatial_dim + 2 * j;
                if let Some([cw, sw]) = cos_sin.get_mut(w_off..w_off + 2) {
                    *cw = aw.cos() as f32;
                    *sw = aw.sin() as f32;
                }
                if let Some([ch, sh]) = cos_sin.get_mut(h_off..h_off + 2) {
                    *ch = ah.cos() as f32;
                    *sh = ah.sin() as f32;
                }
            }
        }
    }
    Ok(cos_sin)
}

/// GPU-accelerated multimodal ViT + 2×2 spatial adapter + MLP projector (`model.visual.*`)
/// backed by `tensa-ops` [`SharedVisionOps`] and fused [`Inkling2VisionKernels`].
pub struct Inkling2VisionTower<B: Backend> {
    dev: Arc<B>,
    vops: SharedVisionOps<B>,
    vk: Inkling2VisionKernels<B>,
    cfg: Inkling2VisionConfig,
    class_embedding: Vec<f32>,
    cls_position_embedding: Vec<f32>,
    position_embedding: Vec<f32>,
    patch_embedding_w: B::Buffer,
    ln_pre_w: B::Buffer,
    ln_pre_b: B::Buffer,
    layers: Vec<VisionLayerWeights<B>>,
    proj_in_w: B::Buffer,
    proj_in_b: Option<B::Buffer>,
    proj_out_w: B::Buffer,
    proj_out_b: Option<B::Buffer>,
    resident_bytes: u64,
}

impl<B: Backend> std::fmt::Debug for Inkling2VisionTower<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Inkling2VisionTower")
            .field("layers", &self.layers.len())
            .field("hidden_size", &self.cfg.hidden_size)
            .field("resident_bytes", &self.resident_bytes)
            .finish_non_exhaustive()
    }
}

impl<B: Inkling2Backend> Inkling2VisionTower<B> {
    /// Loads `model.visual.*` weights from a safetensors checkpoint directory `dir`.
    ///
    /// # Errors
    ///
    /// Propagates config validation, safetensors loading, shader compilation, or GPU allocation
    /// errors.
    pub fn load_from_dir(
        dev: Arc<B>,
        dir: &Path,
        tc: &Inkling2TextConfig,
        vcfg: &Inkling2VisionConfig,
    ) -> Result<Self> {
        let repo = SafetensorsRepo::open(dir)?;
        Self::load_from_repo(dev, &repo, tc, vcfg)
    }

    /// Loads `model.visual.*` weights from a single safetensors file `path`.
    ///
    /// # Errors
    ///
    /// Propagates config validation, safetensors loading, or GPU allocation errors.
    pub fn load_from_file(
        dev: Arc<B>,
        path: &Path,
        tc: &Inkling2TextConfig,
        vcfg: &Inkling2VisionConfig,
    ) -> Result<Self> {
        let repo = SafetensorsRepo::open_file(path)?;
        Self::load_from_repo(dev, &repo, tc, vcfg)
    }

    pub(crate) fn load_from_repo(
        dev: Arc<B>,
        repo: &SafetensorsRepo,
        tc: &Inkling2TextConfig,
        vcfg: &Inkling2VisionConfig,
    ) -> Result<Self> {
        let vops = dev.load_vision_ops()?;
        let vk = dev.load_vision_kernels()?;
        let LoadedVisionWeights {
            class_embedding,
            cls_position_embedding,
            position_embedding,
            patch_embedding_w,
            ln_pre_w,
            ln_pre_b,
            layers,
            proj_in_w,
            proj_in_b,
            proj_out_w,
            proj_out_b,
            resident_bytes,
        } = load_vision_weights(dev.as_ref(), repo, tc, vcfg)?;
        Ok(Self {
            dev,
            vops,
            vk,
            cfg: vcfg.clone(),
            class_embedding,
            cls_position_embedding,
            position_embedding,
            patch_embedding_w,
            ln_pre_w,
            ln_pre_b,
            layers,
            proj_in_w,
            proj_in_b,
            proj_out_w,
            proj_out_b,
            resident_bytes,
        })
    }
}

impl<B: Backend> Inkling2VisionTower<B> {
    /// Validated [`Inkling2VisionConfig`].
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &Inkling2VisionConfig {
        &self.cfg
    }

    /// GPU-resident weight bytes held by the vision tower.
    #[inline]
    #[must_use]
    pub const fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    /// End-to-end RGB image encoding: pads/normalizes pixels, extracts `HWC` patches, runs the
    /// entire ViT + 2×2 spatial merger + MLP projector in a **single** GPU command batch, and
    /// returns `[num_image_tokens * text_hidden_size]` FP32 embeddings ready for
    /// [`crate::Inkling2Model::forward_multimodal`].
    ///
    /// # Errors
    ///
    /// Propagates preprocessing validation or GPU dispatch errors.
    pub fn encode_rgb_image(
        &self,
        rgb_u8: &[u8],
        width: usize,
        height: usize,
        norm: Inkling2ImagePreprocessConfig,
    ) -> Result<(Vec<f32>, usize)> {
        let (patches, grid_h, grid_w) =
            preprocess_rgb_patches(rgb_u8, width, height, &self.cfg, norm)?;
        let merged_tokens =
            (grid_h / self.cfg.adapter_merge_size) * (grid_w / self.cfg.adapter_merge_size);
        let embeds = self.encode_patches(&patches, grid_h, grid_w)?;
        Ok((embeds, merged_tokens))
    }

    /// Encodes pre-normalized `HWC` patch vectors `[grid_h * grid_w, patch_dim]` into
    /// `[(grid_h / m) * (grid_w / m), text_hidden_size]` FP32 embeddings in one GPU batch.
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidArgs`] on out-of-range/misaligned grid, non-finite inputs,
    /// or size overflow, or propagates GPU errors.
    pub fn encode_patches(
        &self,
        patches_f32: &[f32],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Vec<f32>> {
        let m = self.cfg.adapter_merge_size;
        let dv = self.cfg.hidden_size;
        let p_dim = self.cfg.patch_dim();
        let max_grid = MAX_VISION_IMAGE_DIM / self.cfg.native_patch_size;
        if grid_h == 0
            || grid_w == 0
            || grid_h > max_grid
            || grid_w > max_grid
            || !grid_h.is_multiple_of(m)
            || !grid_w.is_multiple_of(m)
        {
            return Err(Inkling2Error::InvalidArgs(format!(
                "vision grid {grid_h}x{grid_w} must be positive multiples of merge_size {m} <= \
                 {max_grid}"
            )));
        }
        let n_patches = checked_size(&[grid_h, grid_w])?;
        let expected_patch_elems = checked_size(&[n_patches, p_dim])?;
        if patches_f32.len() != expected_patch_elems {
            return Err(Inkling2Error::InvalidArgs(format!(
                "patches_f32 len {} != expected {expected_patch_elems}",
                patches_f32.len()
            )));
        }
        if !patches_f32.iter().all(|v| v.is_finite()) {
            return Err(Inkling2Error::InvalidArgs(
                "patches_f32 contains non-finite values".to_owned(),
            ));
        }

        let seq_len = n_patches
            .checked_add(1)
            .ok_or_else(|| Inkling2Error::InvalidArgs("vision seq_len overflow".to_owned()))?;
        let mlp_dim = self.cfg.mlp_intermediate_size();
        let merged_n = checked_size(&[grid_h / m, grid_w / m])?;
        let merged_dim = self.cfg.merged_dim();
        let proj_dim = self.cfg.projection_hidden_dim;
        let text_d = self.cfg.text_hidden_size;
        let nh = self.cfg.num_attention_heads;
        let hd = self.cfg.head_dim();
        let attn_scale = 1.0_f32 / (hd as f32).sqrt();

        // Checked scratch sizes & u32 dispatch bounds
        let max_in_elems = expected_patch_elems
            .max(checked_size(&[seq_len, mlp_dim])?)
            .max(checked_size(&[merged_n, merged_dim.max(proj_dim)])?);
        let max_out_elems = checked_size(&[seq_len, mlp_dim])?
            .max(checked_size(&[merged_n, proj_dim.max(text_d)])?)
            .max(checked_size(&[n_patches, dv])?);
        if u32::try_from(max_in_elems.max(max_out_elems)).is_err() {
            return Err(Inkling2Error::InvalidArgs(
                "vision scratch element count exceeds u32::MAX".to_owned(),
            ));
        }

        // Precompute interpolated 2D pos embeddings + [CLS] row and 2D axial RoPE table on host
        let pos_interp = interpolate_pos_embeddings_bilinear(
            &self.position_embedding,
            self.cfg.posemb_grid_size,
            grid_h,
            grid_w,
            dv,
        );
        let mut cls_and_pos = vec![0.0_f32; checked_size(&[seq_len, dv])?];
        for c in 0..dv {
            let v = self.class_embedding.get(c).copied().unwrap_or(0.0)
                + self.cls_position_embedding.get(c).copied().unwrap_or(0.0);
            if let Some(dst) = cls_and_pos.get_mut(c) {
                *dst = v;
            }
        }
        if let Some(dst_tail) = cls_and_pos.get_mut(dv..seq_len * dv) {
            dst_tail.copy_from_slice(&pos_interp);
        }
        let cos_sin = compute_vision_axial_rope_cos_sin(grid_h, grid_w, hd, self.cfg.rope_theta)?;

        // Allocate all Device intermediates once + single Host readback buffer
        let dev = self.dev.as_ref();
        let x_bf16_s =
            dev.alloc_zeroed_buffer(checked_size(&[max_in_elems, 2])?.max(64), Placement::Device)?;
        let y_bf16_s = dev.alloc_zeroed_buffer(
            checked_size(&[max_out_elems, 2])?.max(64),
            Placement::Device,
        )?;
        let patch_in = dev.device_buffer_from_slice(patches_f32)?;
        let cls_pos_buf = dev.device_buffer_from_slice(&cls_and_pos)?;
        let cos_sin_buf = dev.device_buffer_from_slice(&cos_sin)?;

        let seq_bytes = checked_size(&[seq_len, dv, 4])?.max(64);
        let patch_proj_buf = dev.alloc_zeroed_buffer(
            checked_size(&[n_patches, dv, 4])?.max(64),
            Placement::Device,
        )?;
        let init_buf = dev.alloc_zeroed_buffer(seq_bytes, Placement::Device)?;
        let x_buf = dev.alloc_zeroed_buffer(seq_bytes, Placement::Device)?;
        let norm_buf = dev.alloc_zeroed_buffer(seq_bytes, Placement::Device)?;
        let q_buf = dev.alloc_zeroed_buffer(seq_bytes, Placement::Device)?;
        let k_buf = dev.alloc_zeroed_buffer(seq_bytes, Placement::Device)?;
        let v_buf = dev.alloc_zeroed_buffer(seq_bytes, Placement::Device)?;
        let attn_buf = dev.alloc_zeroed_buffer(seq_bytes, Placement::Device)?;
        let delta_buf = dev.alloc_zeroed_buffer(seq_bytes, Placement::Device)?;
        let mlp_buf = dev.alloc_zeroed_buffer(
            checked_size(&[seq_len, mlp_dim, 4])?.max(64),
            Placement::Device,
        )?;
        let merged_buf = dev.alloc_zeroed_buffer(
            checked_size(&[merged_n, merged_dim, 4])?.max(64),
            Placement::Device,
        )?;
        let proj_mid_buf = dev.alloc_zeroed_buffer(
            checked_size(&[merged_n, proj_dim, 4])?.max(64),
            Placement::Device,
        )?;
        let proj_out_elems = checked_size(&[merged_n, text_d])?;
        let proj_out_buf =
            dev.alloc_zeroed_buffer(checked_size(&[proj_out_elems, 4])?.max(64), Placement::Host)?;

        // Single GPU batch: patch_embed -> assemble -> ln_pre -> 23x ViT -> merge -> projector
        let mut batch = dev.begin_batch()?;
        self.vops.linear_f32_bf16_w(
            &mut batch,
            patch_in.view(),
            self.patch_embedding_w.view(),
            None,
            patch_proj_buf.view(),
            x_bf16_s.view(),
            y_bf16_s.view(),
            n_patches,
            p_dim,
            dv,
        )?;
        self.vk.assemble_embed_f32(
            &mut batch,
            patch_proj_buf.view(),
            cls_pos_buf.view(),
            init_buf.view(),
            seq_len,
            dv,
        )?;
        self.vops.layernorm_f32(
            &mut batch,
            init_buf.view(),
            Some(self.ln_pre_w.view()),
            Some(self.ln_pre_b.view()),
            x_buf.view(),
            seq_len,
            dv,
            self.cfg.layer_norm_eps,
        )?;

        for layer in &self.layers {
            // Attention sub-block: ln_1 -> Q/K/V -> 2D Axial RoPE(Q, K) -> FA2 MHA -> out_proj ->
            // ls_1 residual
            self.vops.layernorm_f32(
                &mut batch,
                x_buf.view(),
                Some(layer.ln_1_w.view()),
                Some(layer.ln_1_b.view()),
                norm_buf.view(),
                seq_len,
                dv,
                self.cfg.layer_norm_eps,
            )?;
            self.vops.linear_f32_bf16_w(
                &mut batch,
                norm_buf.view(),
                layer.wq.view(),
                Some(layer.bq.view()),
                q_buf.view(),
                x_bf16_s.view(),
                y_bf16_s.view(),
                seq_len,
                dv,
                dv,
            )?;
            self.vops.linear_f32_bf16_w(
                &mut batch,
                norm_buf.view(),
                layer.wk.view(),
                Some(layer.bk.view()),
                k_buf.view(),
                x_bf16_s.view(),
                y_bf16_s.view(),
                seq_len,
                dv,
                dv,
            )?;
            self.vops.linear_f32_bf16_w(
                &mut batch,
                norm_buf.view(),
                layer.wv.view(),
                Some(layer.bv.view()),
                v_buf.view(),
                x_bf16_s.view(),
                y_bf16_s.view(),
                seq_len,
                dv,
                dv,
            )?;
            self.vk.axial_rope_2d_f32(
                &mut batch,
                q_buf.view(),
                cos_sin_buf.view(),
                seq_len,
                nh,
                hd,
            )?;
            self.vk.axial_rope_2d_f32(
                &mut batch,
                k_buf.view(),
                cos_sin_buf.view(),
                seq_len,
                nh,
                hd,
            )?;
            self.vops.mha_sdpa_f32(
                &mut batch,
                q_buf.view(),
                k_buf.view(),
                v_buf.view(),
                attn_buf.view(),
                1,
                nh,
                seq_len,
                seq_len,
                hd,
                attn_scale,
            )?;
            self.vops.linear_f32_bf16_w(
                &mut batch,
                attn_buf.view(),
                layer.wo.view(),
                Some(layer.bo.view()),
                delta_buf.view(),
                x_bf16_s.view(),
                y_bf16_s.view(),
                seq_len,
                dv,
                dv,
            )?;
            self.vk.layerscale_add_f32(
                &mut batch,
                x_buf.view(),
                delta_buf.view(),
                layer.ls_1_gamma.view(),
                seq_len,
                dv,
            )?;

            // MLP sub-block: ln_2 -> c_fc -> exact GELU(erf) -> c_proj -> ls_2 residual
            self.vops.layernorm_f32(
                &mut batch,
                x_buf.view(),
                Some(layer.ln_2_w.view()),
                Some(layer.ln_2_b.view()),
                norm_buf.view(),
                seq_len,
                dv,
                self.cfg.layer_norm_eps,
            )?;
            self.vops.linear_f32_bf16_w(
                &mut batch,
                norm_buf.view(),
                layer.mlp_fc_w.view(),
                Some(layer.mlp_fc_b.view()),
                mlp_buf.view(),
                x_bf16_s.view(),
                y_bf16_s.view(),
                seq_len,
                dv,
                mlp_dim,
            )?;
            self.vk
                .gelu_erf_f32(&mut batch, mlp_buf.view(), seq_len * mlp_dim)?;
            self.vops.linear_f32_bf16_w(
                &mut batch,
                mlp_buf.view(),
                layer.mlp_proj_w.view(),
                Some(layer.mlp_proj_b.view()),
                delta_buf.view(),
                x_bf16_s.view(),
                y_bf16_s.view(),
                seq_len,
                mlp_dim,
                dv,
            )?;
            self.vk.layerscale_add_f32(
                &mut batch,
                x_buf.view(),
                delta_buf.view(),
                layer.ls_2_gamma.view(),
                seq_len,
                dv,
            )?;
        }

        // Spatial m x m merger (drops [CLS]) + 2-layer MLP projector (exact GELU)
        self.vk.merge_spatial_f32(
            &mut batch,
            x_buf.view(),
            merged_buf.view(),
            grid_h,
            grid_w,
            m,
            dv,
        )?;
        self.vops.linear_f32_bf16_w(
            &mut batch,
            merged_buf.view(),
            self.proj_in_w.view(),
            self.proj_in_b.as_ref().map(DeviceBuffer::view),
            proj_mid_buf.view(),
            x_bf16_s.view(),
            y_bf16_s.view(),
            merged_n,
            merged_dim,
            proj_dim,
        )?;
        self.vk
            .gelu_erf_f32(&mut batch, proj_mid_buf.view(), merged_n * proj_dim)?;
        self.vops.linear_f32_bf16_w(
            &mut batch,
            proj_mid_buf.view(),
            self.proj_out_w.view(),
            self.proj_out_b.as_ref().map(DeviceBuffer::view),
            proj_out_buf.view(),
            x_bf16_s.view(),
            y_bf16_s.view(),
            merged_n,
            proj_dim,
            text_d,
        )?;
        batch.commit_and_wait()?;

        Ok(proj_out_buf.as_typed_slice::<f32>(proj_out_elems)?.to_vec())
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    proptest! {
        #[test]
        fn prop_bilinear_posemb_preserves_constant_field_and_exact_identity(
            src_g in 2usize..=8,
            dst_h in 1usize..=12,
            dst_w in 1usize..=12,
            hidden in 2usize..=8,
            val in -5.0_f32..5.0_f32,
        ) {
            let constant = vec![val; src_g * src_g * hidden];
            let interp = interpolate_pos_embeddings_bilinear(&constant, src_g, dst_h, dst_w, hidden);
            prop_assert_eq!(interp.len(), dst_h * dst_w * hidden);
            for &x in &interp {
                prop_assert!((x - val).abs() < 1e-4, "expected {val}, got {x}");
            }
            let same = interpolate_pos_embeddings_bilinear(&constant, src_g, src_g, src_g, hidden);
            prop_assert_eq!(same, constant);
        }
    }

    #[test]
    fn test_should_match_pytorch_align_corners_false_bilinear_interpolation() {
        // 4x4 grid with values v(y, x) = 10*y + x (single channel).
        let src: Vec<f32> = (0..4)
            .flat_map(|y| (0..4).map(move |x| (10 * y + x) as f32))
            .collect();
        // dst = 1x1: sy = 0.5*4 - 0.5 = 1.5 -> average of (1,1),(1,2),(2,1),(2,2) = 16.5
        let d1 = interpolate_pos_embeddings_bilinear(&src, 4, 1, 1, 1);
        assert!((d1[0] - 16.5).abs() < 1e-5, "dst=1x1 got {:?}", d1);

        // dst = 2x2: coords = [0.5, 2.5] -> means of 2x2 quadrants: [5.5, 7.5, 25.5, 27.5]
        let d2 = interpolate_pos_embeddings_bilinear(&src, 4, 2, 2, 1);
        let expected_d2 = [5.5_f32, 7.5, 25.5, 27.5];
        for (a, b) in d2.iter().zip(expected_d2.iter()) {
            assert!((a - b).abs() < 1e-5, "dst=2x2 got {d2:?}");
        }

        // dst = 6x1: sy = [-1/6, 0.5, 7/6, 11/6, 2.5, 19/6] -> border clamped at 0 and 3
        let d6 = interpolate_pos_embeddings_bilinear(&src, 4, 6, 1, 1);
        assert!((d6[0] - 1.5).abs() < 1e-5, "top border clamp got {}", d6[0]);
        assert!(
            (d6[5] - 31.5).abs() < 1e-5,
            "bottom border clamp got {}",
            d6[5]
        );
    }

    #[test]
    fn test_should_pack_hwc_patches_and_pad_unaligned_images_with_minus_one() {
        let vcfg: Inkling2VisionConfig = serde_json::from_value(serde_json::json!({
            "text_hidden_size": 64,
            "native_patch_size": 4,
            "adapter_merge_size": 2,
            "projection_hidden_dim": 32,
            "hidden_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "posemb_grid_size": 4
        }))
        .expect("vcfg");
        let norm = Inkling2ImagePreprocessConfig::default();

        // 8x8 RGB with distinct (R=255, G=127, B=0) verifies HWC [P, P, 3] ordering
        let mut rgb = Vec::with_capacity(8 * 8 * 3);
        for _ in 0..64 {
            rgb.extend_from_slice(&[255u8, 128u8, 0u8]);
        }
        let (patches, gh, gw) = preprocess_rgb_patches(&rgb, 8, 8, &vcfg, norm).expect("patches");
        assert_eq!((gh, gw), (2, 2));
        assert_eq!(patches.len(), 4 * 3 * 16);
        assert!((patches[0] - 1.0).abs() < 1e-5); // R of pixel (0,0)
        assert!((patches[1] - (128.0 / 255.0 - 0.5) * 2.0).abs() < 1e-5); // G of pixel (0,0)
        assert!((patches[2] - (-1.0)).abs() < 1e-5); // B of pixel (0,0)

        // Unaligned 5x6 image pads bottom/right to 8x8 with raw -1.0 before *1/255 and normalize
        let rgb_unaligned = vec![255u8; 5 * 6 * 3];
        let (p_pad, gh_p, gw_p) =
            preprocess_rgb_patches(&rgb_unaligned, 5, 6, &vcfg, norm).expect("padded");
        assert_eq!((gh_p, gw_p), (2, 2));
        let expected_pad = (-1.0_f32 / 255.0 - 0.5) / 0.5;
        // Patch (0,0) pixel (0,0) is real (255 -> 1.0); patch (1,1) pixel (3,3) is padded (-1.0)
        assert!((p_pad[0] - 1.0).abs() < 1e-5);
        assert!((p_pad[p_pad.len() - 1] - expected_pad).abs() < 1e-5);

        // Truncated buffer still rejected
        assert!(preprocess_rgb_patches(&rgb[..10], 8, 8, &vcfg, norm).is_err());
    }

    #[test]
    fn test_should_compute_2d_axial_vision_rope_with_cls_identity_and_one_indexed_patches() {
        let cs = compute_vision_axial_rope_cos_sin(2, 3, 8, 10_000.0).expect("rope");
        assert_eq!(cs.len(), 7 * 8);
        // [CLS] token 0 must be exact identity: (1, 0, 1, 0, ...)
        for j in 0..4 {
            assert!((cs[2 * j] - 1.0).abs() < 1e-6);
            assert!(cs[2 * j + 1].abs() < 1e-6);
        }
        // Patch (gy=1, gx=2) -> token 1 + 1*3 + 2 = 6 -> pos_w=3, pos_h=2
        let base = 6 * 8;
        // Pair 0 (width, j=0): inv_freq = 1.0 -> angle = 3.0
        assert!((cs[base] - 3.0_f32.cos()).abs() < 1e-5);
        assert!((cs[base + 1] - 3.0_f32.sin()).abs() < 1e-5);
        // Pair 2 (height, j=0): inv_freq = 1.0 -> angle = 2.0
        assert!((cs[base + 4] - 2.0_f32.cos()).abs() < 1e-5);
        assert!((cs[base + 5] - 2.0_f32.sin()).abs() < 1e-5);
        // Unit circle invariant for all pairs
        for pair in 0..(7 * 4) {
            let n2 = cs[2 * pair] * cs[2 * pair] + cs[2 * pair + 1] * cs[2 * pair + 1];
            assert!((n2 - 1.0).abs() < 1e-5);
        }
    }
}

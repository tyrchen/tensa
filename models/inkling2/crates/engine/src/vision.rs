//! Multimodal ViT vision tower (`model.visual.*`) for `Inkling2LoopForConditionalGeneration`
//! (`clade:PLAN-121` Phase 5.1, `clade:DES-525` §5.2).
//!
//! Reuses `tensa-ops` [`SharedVisionOps`] (hardware-accelerated BF16 GEMM / Metal 4 NAX / CUDA
//! Tensor Cores, FP32 LayerNorm, and bidirectional FlashAttention-2 `mha_sdpa_f32`) to encode
//! RGB images into `[num_image_tokens, text_hidden_size]` features that scatter directly into
//! `inputs_embeds`, bypassing `embed_norm` per `clade:RES-289#s7`.
#![forbid(unsafe_code)]

use std::{path::Path, sync::Arc};

use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, SafetensorsRepo};
use tensa_ops::SharedVisionOps;

pub use crate::vision_io::save_synthetic_vision_safetensors;
use crate::{
    config::{Inkling2TextConfig, Inkling2VisionConfig},
    error::{Inkling2Error, Result},
    kernels::Inkling2Backend,
    vision_io::{LoadedVisionWeights, VisionLayerWeights, load_vision_weights},
};

/// Maximum image dimension accepted at the preprocessing boundary (`8192` pixels).
pub const MAX_VISION_IMAGE_DIM: usize = 8192;

/// Image normalization constants applied before patch extraction.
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

/// Validates and extracts normalized `[grid_h * grid_w, 3 * patch * patch]` FP32 patch vectors
/// from a packed `HWC` `u8` RGB buffer.
///
/// Requires `width` and `height` to be non-zero multiples of `native_patch_size *
/// adapter_merge_size` within `MAX_VISION_IMAGE_DIM`.
///
/// # Errors
///
/// Returns [`Inkling2Error::InvalidArgs`] on out-of-bounds dimensions, unaligned sizes, invalid
/// normalization std, or mismatched byte length.
pub fn preprocess_rgb_patches(
    rgb_u8: &[u8],
    width: usize,
    height: usize,
    cfg: &Inkling2VisionConfig,
    norm: Inkling2ImagePreprocessConfig,
) -> Result<(Vec<f32>, usize, usize)> {
    let p = cfg.native_patch_size;
    let m = cfg.adapter_merge_size;
    let align = p.saturating_mul(m);
    if width == 0
        || height == 0
        || width > MAX_VISION_IMAGE_DIM
        || height > MAX_VISION_IMAGE_DIM
        || align == 0
        || !width.is_multiple_of(align)
        || !height.is_multiple_of(align)
    {
        return Err(Inkling2Error::InvalidArgs(format!(
            "image dimensions {width}x{height} must be positive multiples of {align} <= \
             {MAX_VISION_IMAGE_DIM}"
        )));
    }
    let expected_bytes = width
        .checked_mul(height)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| Inkling2Error::InvalidArgs("image byte length overflow".to_owned()))?;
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

    let grid_h = height / p;
    let grid_w = width / p;
    let p_dim = cfg.patch_dim();
    let mut patches = vec![0.0_f32; grid_h * grid_w * p_dim];
    let inv_255 = 1.0_f32 / 255.0;

    for gy in 0..grid_h {
        for gx in 0..grid_w {
            let patch_base = (gy * grid_w + gx) * p_dim;
            for c in 0..3usize {
                let mean_c = norm.mean.get(c).copied().unwrap_or(0.5);
                let inv_std_c = 1.0_f32 / norm.std.get(c).copied().unwrap_or(0.5);
                let c_off = c * p * p;
                for py in 0..p {
                    let img_y = gy * p + py;
                    for px in 0..p {
                        let img_x = gx * p + px;
                        let rgb_idx = (img_y * width + img_x) * 3 + c;
                        let pix = f32::from(rgb_u8.get(rgb_idx).copied().unwrap_or(0)) * inv_255;
                        let val = (pix - mean_c) * inv_std_c;
                        if let Some(dst) = patches.get_mut(patch_base + c_off + py * p + px) {
                            *dst = val;
                        }
                    }
                }
            }
        }
    }
    Ok((patches, grid_h, grid_w))
}

/// Bilinearly interpolates a `[src_grid * src_grid, hidden]` 2D positional embedding table to
/// `[dst_h * dst_w, hidden]` (exact identity when `dst_h == src_grid && dst_w == src_grid`).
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
    let mut out = vec![0.0_f32; dst_h * dst_w * hidden];
    let scale_y = if dst_h > 1 && src_grid > 1 {
        (src_grid - 1) as f32 / (dst_h - 1) as f32
    } else {
        0.0
    };
    let scale_x = if dst_w > 1 && src_grid > 1 {
        (src_grid - 1) as f32 / (dst_w - 1) as f32
    } else {
        0.0
    };

    for dy in 0..dst_h {
        let sy = (dy as f32) * scale_y;
        let y0 = (sy.floor() as usize).min(src_grid - 1);
        let y1 = (y0 + 1).min(src_grid - 1);
        let wy = sy - (y0 as f32);
        let wy0 = 1.0_f32 - wy;

        for dx in 0..dst_w {
            let sx = (dx as f32) * scale_x;
            let x0 = (sx.floor() as usize).min(src_grid - 1);
            let x1 = (x0 + 1).min(src_grid - 1);
            let wx = sx - (x0 as f32);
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

/// GPU-accelerated multimodal ViT + 2×2 spatial adapter + MLP projector (`model.visual.*`)
/// backed by `tensa-ops` [`SharedVisionOps`].
pub struct Inkling2VisionTower<B: Backend> {
    dev: Arc<B>,
    vops: SharedVisionOps<B>,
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

    fn load_from_repo(
        dev: Arc<B>,
        repo: &SafetensorsRepo,
        tc: &Inkling2TextConfig,
        vcfg: &Inkling2VisionConfig,
    ) -> Result<Self> {
        let vops = dev.load_vision_ops()?;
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

    /// End-to-end RGB image encoding: normalizes pixels, extracts patches, runs the ViT encoder,
    /// spatial merger, and projector on GPU, and returns `[num_image_tokens * text_hidden_size]`
    /// FP32 embeddings ready for [`crate::Inkling2Model::forward_multimodal`].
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

    /// Encodes pre-normalized patch vectors `[grid_h * grid_w, patch_dim]` into
    /// `[(grid_h / m) * (grid_w / m), text_hidden_size]` FP32 embeddings on GPU.
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidArgs`] on mismatched shapes or propagates GPU errors.
    pub fn encode_patches(
        &self,
        patches_f32: &[f32],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Vec<f32>> {
        let m = self.cfg.adapter_merge_size;
        let dv = self.cfg.hidden_size;
        let p_dim = self.cfg.patch_dim();
        let n_patches = grid_h
            .checked_mul(grid_w)
            .ok_or_else(|| Inkling2Error::InvalidArgs("vision grid overflow".to_owned()))?;
        if n_patches == 0 || !grid_h.is_multiple_of(m) || !grid_w.is_multiple_of(m) {
            return Err(Inkling2Error::InvalidArgs(format!(
                "vision grid {grid_h}x{grid_w} must be non-zero multiples of merge_size {m}"
            )));
        }
        if patches_f32.len() != n_patches.saturating_mul(p_dim) {
            return Err(Inkling2Error::InvalidArgs(format!(
                "patches_f32 len {} != expected {}",
                patches_f32.len(),
                n_patches * p_dim
            )));
        }

        let dev = self.dev.as_ref();
        let seq_len = n_patches + 1; // +1 for prepended [CLS] token
        let mlp_dim = self.cfg.mlp_intermediate_size();
        let merged_n = (grid_h / m) * (grid_w / m);
        let merged_dim = self.cfg.merged_dim();
        let proj_dim = self.cfg.projection_hidden_dim;
        let text_d = self.cfg.text_hidden_size;

        // Reusable scratch buffers for linear_f32_bf16_w
        let max_in_elems = (n_patches * p_dim)
            .max(seq_len * mlp_dim)
            .max(merged_n * merged_dim.max(proj_dim));
        let max_out_elems = (seq_len * mlp_dim)
            .max(merged_n * proj_dim.max(text_d))
            .max(n_patches * dv);
        let x_bf16_s = dev.alloc_zeroed_buffer((max_in_elems * 2).max(64), Placement::Device)?;
        let y_bf16_s = dev.alloc_zeroed_buffer((max_out_elems * 2).max(64), Placement::Device)?;

        // 1. Patch linear projection on GPU: [n_patches, p_dim] -> [n_patches, dv]
        let patch_in = dev.device_buffer_from_slice(patches_f32)?;
        let patch_out = dev.alloc_zeroed_buffer((n_patches * dv * 4).max(64), Placement::Host)?;
        {
            let mut batch = dev.begin_batch()?;
            self.vops.linear_f32_bf16_w(
                &mut batch,
                patch_in.view(),
                self.patch_embedding_w.view(),
                None,
                patch_out.view(),
                x_bf16_s.view(),
                y_bf16_s.view(),
                n_patches,
                p_dim,
                dv,
            )?;
            batch.commit_and_wait()?;
        }

        // Add interpolated 2D positional embeddings and prepend [CLS] token
        let pos_interp = interpolate_pos_embeddings_bilinear(
            &self.position_embedding,
            self.cfg.posemb_grid_size,
            grid_h,
            grid_w,
            dv,
        );
        let patch_proj = patch_out.as_typed_slice::<f32>(n_patches * dv)?;
        let mut hidden = vec![0.0_f32; seq_len * dv];
        for c in 0..dv {
            let cls = self.class_embedding.get(c).copied().unwrap_or(0.0)
                + self.cls_position_embedding.get(c).copied().unwrap_or(0.0);
            if let Some(dst) = hidden.get_mut(c) {
                *dst = cls;
            }
        }
        for i in 0..n_patches * dv {
            let v = patch_proj.get(i).copied().unwrap_or(0.0)
                + pos_interp.get(i).copied().unwrap_or(0.0);
            if let Some(dst) = hidden.get_mut(dv + i) {
                *dst = v;
            }
        }

        // 2. ln_pre + 23-layer ViT encoder on GPU (SharedVisionOps NAX GEMM + FA2 MHA)
        let mut x_buf = dev.alloc_zeroed_buffer((seq_len * dv * 4).max(64), Placement::Host)?;
        x_buf.write_slice(&hidden)?;
        let norm_buf = dev.alloc_zeroed_buffer((seq_len * dv * 4).max(64), Placement::Device)?;
        let q_buf = dev.alloc_zeroed_buffer((seq_len * dv * 4).max(64), Placement::Device)?;
        let k_buf = dev.alloc_zeroed_buffer((seq_len * dv * 4).max(64), Placement::Device)?;
        let v_buf = dev.alloc_zeroed_buffer((seq_len * dv * 4).max(64), Placement::Device)?;
        let attn_buf = dev.alloc_zeroed_buffer((seq_len * dv * 4).max(64), Placement::Device)?;
        let delta_buf = dev.alloc_zeroed_buffer((seq_len * dv * 4).max(64), Placement::Host)?;
        let mut mlp_buf =
            dev.alloc_zeroed_buffer((seq_len * mlp_dim * 4).max(64), Placement::Host)?;

        // ln_pre
        {
            let mut batch = dev.begin_batch()?;
            self.vops.layernorm_f32(
                &mut batch,
                x_buf.view(),
                Some(self.ln_pre_w.view()),
                Some(self.ln_pre_b.view()),
                delta_buf.view(),
                seq_len,
                dv,
                self.cfg.layer_norm_eps,
            )?;
            batch.commit_and_wait()?;
        }
        let ln_pre_out = delta_buf.as_typed_slice::<f32>(seq_len * dv)?.to_vec();
        x_buf.write_slice(&ln_pre_out)?;

        let nh = self.cfg.num_attention_heads;
        let hd = self.cfg.head_dim();
        let attn_scale = 1.0_f32 / (hd as f32).sqrt();
        let mut host_h = ln_pre_out;
        let mut mlp_act = vec![0.0_f32; seq_len * mlp_dim];

        for layer in &self.layers {
            // Attention sub-block on GPU: ln_1 -> Q/K/V -> FA2 MHA -> out_proj
            {
                let mut batch = dev.begin_batch()?;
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
                batch.commit_and_wait()?;
            }
            apply_layerscale_residual(
                &mut host_h,
                delta_buf.as_typed_slice::<f32>(seq_len * dv)?,
                &layer.ls_1_gamma,
                seq_len,
                dv,
            );
            x_buf.write_slice(&host_h)?;

            // MLP sub-block: ln_2 -> c_fc -> GELU -> c_proj -> ls_2 residual
            {
                let mut batch = dev.begin_batch()?;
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
                batch.commit_and_wait()?;
            }
            {
                let fc_out = mlp_buf.as_typed_slice::<f32>(seq_len * mlp_dim)?;
                for (dst, &v) in mlp_act.iter_mut().zip(fc_out.iter()) {
                    *dst = gelu_tanh_f32(v);
                }
            }
            mlp_buf.write_slice(&mlp_act)?;
            {
                let mut batch = dev.begin_batch()?;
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
                batch.commit_and_wait()?;
            }
            apply_layerscale_residual(
                &mut host_h,
                delta_buf.as_typed_slice::<f32>(seq_len * dv)?,
                &layer.ls_2_gamma,
                seq_len,
                dv,
            );
            x_buf.write_slice(&host_h)?;
        }

        // 3. Drop [CLS] token, perform m x m spatial merge -> [merged_n, merged_dim]
        let out_h = grid_h / m;
        let out_w = grid_w / m;
        let mut merged = vec![0.0_f32; merged_n * merged_dim];
        for oy in 0..out_h {
            for ox in 0..out_w {
                let dst_tok = (oy * out_w + ox) * merged_dim;
                let mut sub = 0usize;
                for dy in 0..m {
                    for dx in 0..m {
                        let py = oy * m + dy;
                        let px = ox * m + dx;
                        // +1 skips the leading [CLS] token
                        let src_off = (1 + py * grid_w + px) * dv;
                        let dst_off = dst_tok + sub * dv;
                        if let (Some(src), Some(dst)) = (
                            host_h.get(src_off..src_off + dv),
                            merged.get_mut(dst_off..dst_off + dv),
                        ) {
                            dst.copy_from_slice(src);
                        }
                        sub += 1;
                    }
                }
            }
        }

        // 4. 2-layer MLP projector on GPU: proj_in -> GELU -> proj_out
        let merged_buf = dev.device_buffer_from_slice(&merged)?;
        let mut proj_mid_buf =
            dev.alloc_zeroed_buffer((merged_n * proj_dim * 4).max(64), Placement::Host)?;
        {
            let mut batch = dev.begin_batch()?;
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
            batch.commit_and_wait()?;
        }
        let proj_act: Vec<f32> = proj_mid_buf
            .as_typed_slice::<f32>(merged_n * proj_dim)?
            .iter()
            .map(|&v| gelu_tanh_f32(v))
            .collect();
        proj_mid_buf.write_slice(&proj_act)?;

        let proj_out_buf =
            dev.alloc_zeroed_buffer((merged_n * text_d * 4).max(64), Placement::Host)?;
        {
            let mut batch = dev.begin_batch()?;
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
        }
        Ok(proj_out_buf
            .as_typed_slice::<f32>(merged_n * text_d)?
            .to_vec())
    }
}

#[inline]
fn gelu_tanh_f32(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)).tanh())
}

fn apply_layerscale_residual(
    h: &mut [f32],
    delta: &[f32],
    gamma: &[f32],
    seq_len: usize,
    dv: usize,
) {
    for t in 0..seq_len {
        let base = t * dv;
        if let (Some(h_row), Some(d_row)) = (h.get_mut(base..base + dv), delta.get(base..base + dv))
        {
            for ((dst, &dv_val), &g) in h_row.iter_mut().zip(d_row.iter()).zip(gamma.iter()) {
                *dst += dv_val * g;
            }
        }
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
    fn test_should_validate_image_dimensions_and_extract_normalized_patches() {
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
        // 8x8 RGB = 2x2 grid of 4x4 patches, aligned to 4*2 = 8
        let rgb = vec![255u8; 8 * 8 * 3];
        let (patches, gh, gw) =
            preprocess_rgb_patches(&rgb, 8, 8, &vcfg, Inkling2ImagePreprocessConfig::default())
                .expect("patches");
        assert_eq!((gh, gw), (2, 2));
        assert_eq!(patches.len(), 4 * 3 * 16);
        assert!(patches.iter().all(|&v| (v - 1.0).abs() < 1e-5));

        // Reject misaligned dimensions & truncated buffers
        assert!(
            preprocess_rgb_patches(&rgb, 6, 8, &vcfg, Inkling2ImagePreprocessConfig::default())
                .is_err()
        );
        assert!(
            preprocess_rgb_patches(
                &rgb[..10],
                8,
                8,
                &vcfg,
                Inkling2ImagePreprocessConfig::default()
            )
            .is_err()
        );
    }
}

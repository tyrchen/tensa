//! Single-Stream Diffusion Transformer (S3-DiT) forward pass and 16-channel latent
//! patchify/unpatchify primitives for `Tongyi-MAI/Z-Image-Turbo` (`clade:RFC-176`,
//! `clade:DES-604`).
//!
//! Zero custom shaders: executes the entire timestep embedding, caption/noise refinement,
//! unified single-stream bidirectional attention (`SharedTrainOps::sdpa_fwd_causal_bf16` with
//! `q_pos_offset = seq_len`), 3D axial RoPE (`SharedDiffusionOps::rope_nd_bf16`), AdaLN modulation
//! (`SharedDiffusionOps::adaln_modulate_bf16`), SwiGLU FFN, gated residuals
//! (`SharedDiffusionOps::gated_residual_add_bf16`), and final unpatchify projection in ONE single
//! command batch submission across CPU, Apple Metal, and NVIDIA CUDA.
#![forbid(unsafe_code)]

use std::{fmt, sync::Arc};

use half::bf16;
use tensa_core::{Backend, CommandList, DeviceBuffer, DeviceView, Placement};
use tensa_model_kit::diffusion::try_build_2d_patch_positions;
use tensa_ops::SdpaFwdParams;

use crate::{
    config::ZImageConfig,
    error::{Result, ZImageError},
    ops::ZImageOps,
    weights::{AdaLnChunks, ZImageBlockWeights, ZImageTransformerWeights},
};

/// Patchifies a channels-first `[channels, lat_h, lat_w]` FP32 latent into row-major patch tokens
/// `[grid_h * grid_w, channels * patch_size * patch_size]` where `grid_h = lat_h / patch_size`
/// and `grid_w = lat_w / patch_size`.
///
/// Channel-major within each patch: `patch_idx = (c * patch_size + py) * patch_size + px`.
///
/// # Errors
///
/// Returns [`ZImageError::InvalidInput`] on zero dimensions, indivisibility by `patch_size`,
/// arithmetic overflow, or length mismatch.
pub fn patchify_latent_f32(
    latent: &[f32],
    channels: usize,
    lat_h: usize,
    lat_w: usize,
    patch_size: usize,
) -> Result<Vec<f32>> {
    if channels == 0 || lat_h == 0 || lat_w == 0 || patch_size == 0 {
        return Err(ZImageError::InvalidInput(
            "channels, lat_h, lat_w, and patch_size must all be > 0".to_owned(),
        ));
    }
    if !lat_h.is_multiple_of(patch_size) || !lat_w.is_multiple_of(patch_size) {
        return Err(ZImageError::InvalidInput(format!(
            "latent spatial dims ({lat_h}x{lat_w}) must be divisible by patch_size ({patch_size})"
        )));
    }
    let hw = lat_h
        .checked_mul(lat_w)
        .ok_or_else(|| ZImageError::InvalidInput("lat_h * lat_w overflow".to_owned()))?;
    let expected = channels
        .checked_mul(hw)
        .ok_or_else(|| ZImageError::InvalidInput("latent element count overflow".to_owned()))?;
    if latent.len() != expected {
        return Err(ZImageError::InvalidInput(format!(
            "expected {expected} floats for [{channels}, {lat_h}, {lat_w}], got {}",
            latent.len()
        )));
    }

    let grid_h = lat_h / patch_size;
    let grid_w = lat_w / patch_size;
    let patch_dim = channels
        .checked_mul(patch_size)
        .and_then(|v| v.checked_mul(patch_size))
        .ok_or_else(|| ZImageError::InvalidInput("patch_dim overflow".to_owned()))?;

    let mut out = vec![0.0_f32; expected];
    for gy in 0..grid_h {
        for gx in 0..grid_w {
            let tok_base = (gy * grid_w + gx) * patch_dim;
            for c in 0..channels {
                let c_off = c * hw;
                for py in 0..patch_size {
                    let y = gy * patch_size + py;
                    for px in 0..patch_size {
                        let x = gx * patch_size + px;
                        let p_idx = (c * patch_size + py) * patch_size + px;
                        out[tok_base + p_idx] = latent[c_off + y * lat_w + x];
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Unpatchifies row-major patch tokens `[grid_h * grid_w, channels * patch_size * patch_size]`
/// back into a channels-first `[channels, lat_h, lat_w]` FP32 latent tensor.
///
/// Exact inverse of [`patchify_latent_f32`].
///
/// # Errors
///
/// Returns [`ZImageError::InvalidInput`] on zero dimensions, indivisibility by `patch_size`,
/// arithmetic overflow, or length mismatch.
pub fn unpatchify_latent_f32(
    patches: &[f32],
    channels: usize,
    lat_h: usize,
    lat_w: usize,
    patch_size: usize,
) -> Result<Vec<f32>> {
    if channels == 0 || lat_h == 0 || lat_w == 0 || patch_size == 0 {
        return Err(ZImageError::InvalidInput(
            "channels, lat_h, lat_w, and patch_size must all be > 0".to_owned(),
        ));
    }
    if !lat_h.is_multiple_of(patch_size) || !lat_w.is_multiple_of(patch_size) {
        return Err(ZImageError::InvalidInput(format!(
            "latent spatial dims ({lat_h}x{lat_w}) must be divisible by patch_size ({patch_size})"
        )));
    }
    let hw = lat_h
        .checked_mul(lat_w)
        .ok_or_else(|| ZImageError::InvalidInput("lat_h * lat_w overflow".to_owned()))?;
    let expected = channels
        .checked_mul(hw)
        .ok_or_else(|| ZImageError::InvalidInput("latent element count overflow".to_owned()))?;
    if patches.len() != expected {
        return Err(ZImageError::InvalidInput(format!(
            "expected {expected} patch floats for [{channels}, {lat_h}, {lat_w}], got {}",
            patches.len()
        )));
    }

    let grid_h = lat_h / patch_size;
    let grid_w = lat_w / patch_size;
    let patch_dim = channels
        .checked_mul(patch_size)
        .and_then(|v| v.checked_mul(patch_size))
        .ok_or_else(|| ZImageError::InvalidInput("patch_dim overflow".to_owned()))?;

    let mut out = vec![0.0_f32; expected];
    for gy in 0..grid_h {
        for gx in 0..grid_w {
            let tok_base = (gy * grid_w + gx) * patch_dim;
            for c in 0..channels {
                let c_off = c * hw;
                for py in 0..patch_size {
                    let y = gy * patch_size + py;
                    for px in 0..patch_size {
                        let x = gx * patch_size + px;
                        let p_idx = (c * patch_size + py) * patch_size + px;
                        out[c_off + y * lat_w + x] = patches[tok_base + p_idx];
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Builds 3-axis Z-Image-Turbo RoPE coordinates `[t, h, w]` for `text_len` caption tokens
/// followed by `grid_h * grid_w` spatial image patches, validated against `axes_lens`.
///
/// Caption tokens occupy `[i, 0, 0]` (`i in 0..text_len`) and image patches occupy
/// `[text_len, h, w]` (`h in 0..grid_h`, `w in 0..grid_w`), leveraging all 3 rotary axes
/// (`axes_dims = [32, 48, 48]`).
///
/// # Errors
///
/// Returns [`ZImageError::InvalidInput`] if any coordinate exceeds `axes_lens` or `i32::MAX`.
pub fn build_z_image_positions(
    grid_h: usize,
    grid_w: usize,
    text_len: usize,
    axes_lens: [usize; 3],
) -> Result<Vec<[i32; 3]>> {
    if grid_h == 0 || grid_w == 0 || text_len == 0 {
        return Err(ZImageError::InvalidInput(
            "grid_h, grid_w, and text_len must all be > 0".to_owned(),
        ));
    }
    let img_t = text_len;
    if img_t >= axes_lens[0] || grid_h > axes_lens[1] || grid_w > axes_lens[2] {
        return Err(ZImageError::InvalidInput(format!(
            "positions (text_len={text_len}, grid={grid_h}x{grid_w}) exceed axes_lens \
             {axes_lens:?}"
        )));
    }
    let mut pos = try_build_2d_patch_positions(grid_h, grid_w, text_len)?;
    let img_t_i32 = i32::try_from(img_t).map_err(|_| {
        ZImageError::InvalidInput(format!("text_len ({text_len}) exceeds i32::MAX"))
    })?;
    for (idx, p) in pos.iter_mut().enumerate() {
        if idx < text_len {
            p[0] = i32::try_from(idx).map_err(|_| {
                ZImageError::InvalidInput(format!("token index ({idx}) exceeds i32::MAX"))
            })?;
        } else {
            p[0] = img_t_i32;
        }
    }
    Ok(pos)
}

struct ZImageScratch<B: Backend> {
    cap_text_len: usize,
    cap_img_len: usize,
    ts_f32: B::Buffer,
    t_freq_f32: B::Buffer,
    t_freq_bf16: B::Buffer,
    t_mid_bf16: B::Buffer,
    t_emb_bf16: B::Buffer,
    t_silu_bf16: B::Buffer,
    adaln_out_bf16: B::Buffer,
    pos_ids: B::Buffer,
    x_patches_in: B::Buffer,
    out_patches_bf16: B::Buffer,
    cap_normed: B::Buffer,
    cap_hidden: B::Buffer,
    img_hidden: B::Buffer,
    unified: B::Buffer,
    norm_x: B::Buffer,
    q_buf: B::Buffer,
    k_buf: B::Buffer,
    v_buf: B::Buffer,
    attn_out: B::Buffer,
    attn_lse: B::Buffer,
    proj_out: B::Buffer,
    ffn_gate: B::Buffer,
    ffn_up: B::Buffer,
    ffn_act: B::Buffer,
}

impl<B: Backend> ZImageScratch<B> {
    fn allocate(dev: &B, config: &ZImageConfig, text_len: usize, img_len: usize) -> Result<Self> {
        let dim = config.dim;
        let head_dim = config.head_dim();
        let q_dim = config
            .n_heads
            .checked_mul(head_dim)
            .ok_or_else(|| ZImageError::InvalidConfig("q_dim overflow".to_owned()))?;
        let kv_dim = config
            .n_kv_heads
            .checked_mul(head_dim)
            .ok_or_else(|| ZImageError::InvalidConfig("kv_dim overflow".to_owned()))?;
        let ffn_dim = config.ffn_hidden_dim()?;
        let patch_dim = config.patch_dim()?;
        let freq_dim = config.timestep_freq_dim();
        let mid_dim = config.timestep_mid_dim();
        let adaln_dim = config.adaln_embed_dim();
        let total_len = text_len
            .checked_add(img_len)
            .ok_or_else(|| ZImageError::InvalidInput("text_len + img_len overflow".to_owned()))?;

        let bf16_bytes = |rows: usize, cols: usize| -> Result<usize> {
            rows.checked_mul(cols)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| ZImageError::InvalidInput("scratch buffer byte overflow".to_owned()))
        };
        let f32_bytes = |elems: usize| -> Result<usize> {
            elems
                .checked_mul(4)
                .ok_or_else(|| ZImageError::InvalidInput("scratch f32 byte overflow".to_owned()))
        };

        let six_dim = dim
            .checked_mul(6)
            .ok_or_else(|| ZImageError::InvalidConfig("6 * dim overflow".to_owned()))?;
        let pos_elems = total_len
            .checked_mul(3)
            .ok_or_else(|| ZImageError::InvalidInput("pos_ids element overflow".to_owned()))?;
        let lse_elems = total_len
            .checked_mul(config.n_heads)
            .ok_or_else(|| ZImageError::InvalidInput("lse element overflow".to_owned()))?;

        Ok(Self {
            cap_text_len: text_len,
            cap_img_len: img_len,
            ts_f32: dev.alloc_zeroed_buffer(4, Placement::Host)?,
            t_freq_f32: dev.alloc_zeroed_buffer(f32_bytes(freq_dim)?, Placement::Device)?,
            t_freq_bf16: dev.alloc_zeroed_buffer(bf16_bytes(1, freq_dim)?, Placement::Device)?,
            t_mid_bf16: dev.alloc_zeroed_buffer(bf16_bytes(1, mid_dim)?, Placement::Device)?,
            t_emb_bf16: dev.alloc_zeroed_buffer(bf16_bytes(1, adaln_dim)?, Placement::Device)?,
            t_silu_bf16: dev.alloc_zeroed_buffer(bf16_bytes(1, adaln_dim)?, Placement::Device)?,
            adaln_out_bf16: dev.alloc_zeroed_buffer(bf16_bytes(1, six_dim)?, Placement::Device)?,
            pos_ids: dev.alloc_zeroed_buffer(f32_bytes(pos_elems)?, Placement::Host)?,
            x_patches_in: dev
                .alloc_zeroed_buffer(bf16_bytes(img_len, patch_dim)?, Placement::Host)?,
            out_patches_bf16: dev
                .alloc_zeroed_buffer(bf16_bytes(img_len, patch_dim)?, Placement::Host)?,
            cap_normed: dev.alloc_zeroed_buffer(
                bf16_bytes(text_len, config.cap_feat_dim)?,
                Placement::Device,
            )?,
            cap_hidden: dev.alloc_zeroed_buffer(bf16_bytes(text_len, dim)?, Placement::Device)?,
            img_hidden: dev.alloc_zeroed_buffer(bf16_bytes(img_len, dim)?, Placement::Device)?,
            unified: dev.alloc_zeroed_buffer(bf16_bytes(total_len, dim)?, Placement::Device)?,
            norm_x: dev.alloc_zeroed_buffer(bf16_bytes(total_len, dim)?, Placement::Device)?,
            q_buf: dev.alloc_zeroed_buffer(bf16_bytes(total_len, q_dim)?, Placement::Device)?,
            k_buf: dev.alloc_zeroed_buffer(bf16_bytes(total_len, kv_dim)?, Placement::Device)?,
            v_buf: dev.alloc_zeroed_buffer(bf16_bytes(total_len, kv_dim)?, Placement::Device)?,
            attn_out: dev.alloc_zeroed_buffer(bf16_bytes(total_len, q_dim)?, Placement::Device)?,
            attn_lse: dev.alloc_zeroed_buffer(f32_bytes(lse_elems)?, Placement::Device)?,
            proj_out: dev.alloc_zeroed_buffer(bf16_bytes(total_len, dim)?, Placement::Device)?,
            ffn_gate: dev
                .alloc_zeroed_buffer(bf16_bytes(total_len, ffn_dim)?, Placement::Device)?,
            ffn_up: dev.alloc_zeroed_buffer(bf16_bytes(total_len, ffn_dim)?, Placement::Device)?,
            ffn_act: dev.alloc_zeroed_buffer(bf16_bytes(total_len, ffn_dim)?, Placement::Device)?,
        })
    }

    fn covers(&self, text_len: usize, img_len: usize) -> bool {
        self.cap_text_len >= text_len && self.cap_img_len >= img_len
    }
}

/// Backend-generic `Tongyi-MAI/Z-Image-Turbo` S3-DiT inference engine.
pub struct ZImageTransformer<B: Backend> {
    dev: Arc<B>,
    ops: ZImageOps<B>,
    weights: ZImageTransformerWeights<B>,
    scratch: Option<ZImageScratch<B>>,
}

impl<B: Backend> fmt::Debug for ZImageTransformer<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ZImageTransformer")
            .field("device", &self.dev.device_name())
            .field("dim", &self.weights.config.dim)
            .field("n_layers", &self.weights.config.n_layers)
            .field("n_refiner_layers", &self.weights.config.n_refiner_layers)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> ZImageTransformer<B> {
    /// Builds a [`ZImageTransformer<B>`] from an existing backend device, shared `tensa-ops`
    /// library, and loaded [`ZImageTransformerWeights<B>`].
    ///
    /// # Errors
    ///
    /// Returns [`ZImageError`] if required `tensa-ops` kernels cannot be resolved.
    pub fn new(
        dev: Arc<B>,
        lib: &B::Library,
        weights: ZImageTransformerWeights<B>,
    ) -> Result<Self> {
        let max_const = weights
            .config
            .dim
            .max(weights.config.timestep_mid_dim())
            .max(weights.config.cap_feat_dim);
        let ops = ZImageOps::from_library(dev.as_ref(), lib, max_const)?;
        Ok(Self {
            dev,
            ops,
            weights,
            scratch: None,
        })
    }

    /// Borrows the underlying backend device context.
    #[must_use]
    pub const fn dev(&self) -> &Arc<B> {
        &self.dev
    }

    /// Borrows the validated S3-DiT configuration.
    #[must_use]
    pub const fn config(&self) -> &ZImageConfig {
        &self.weights.config
    }

    /// Borrows the loaded model weights.
    #[must_use]
    pub const fn weights(&self) -> &ZImageTransformerWeights<B> {
        &self.weights
    }

    /// Releases cached scratch buffers (re-allocated lazily on the next forward pass).
    pub fn trim_scratch(&mut self) {
        self.scratch = None;
    }

    /// Executes one full S3-DiT denoising forward pass over patchified latent tokens
    /// `patches_f32` (`[grid_h * grid_w, patch_dim]`) conditioned on device-resident BF16 caption
    /// embeddings `cond_bf16` (`[text_len, cap_feat_dim]`) at flow noise level `sigma in [0, 1]`.
    ///
    /// Returns predicted velocity patch tokens `[grid_h * grid_w, patch_dim]` in FP32.
    ///
    /// # Errors
    ///
    /// Returns [`ZImageError`] on shape mismatches, non-finite inputs, or backend dispatch errors.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn forward_patches_f32(
        &mut self,
        patches_f32: &[f32],
        cond_bf16: B::View<'_>,
        text_len: usize,
        grid_h: usize,
        grid_w: usize,
        sigma: f32,
    ) -> Result<Vec<f32>> {
        if !sigma.is_finite() {
            return Err(ZImageError::InvalidInput(format!(
                "sigma must be finite, got {sigma}"
            )));
        }
        let cfg = &self.weights.config;
        let dim = cfg.dim;
        let patch_dim = cfg.patch_dim()?;
        let img_len = grid_h
            .checked_mul(grid_w)
            .ok_or_else(|| ZImageError::InvalidInput("grid_h * grid_w overflow".to_owned()))?;
        let total_len = text_len
            .checked_add(img_len)
            .ok_or_else(|| ZImageError::InvalidInput("text_len + img_len overflow".to_owned()))?;
        let expected_patch_elems = img_len
            .checked_mul(patch_dim)
            .ok_or_else(|| ZImageError::InvalidInput("img_len * patch_dim overflow".to_owned()))?;
        if patches_f32.len() != expected_patch_elems {
            return Err(ZImageError::InvalidInput(format!(
                "expected {expected_patch_elems} patch floats, got {}",
                patches_f32.len()
            )));
        }
        let expected_cond_bytes = text_len
            .checked_mul(cfg.cap_feat_dim)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| ZImageError::InvalidInput("cond_bf16 byte size overflow".to_owned()))?;
        if cond_bf16.len_bytes() < expected_cond_bytes {
            return Err(ZImageError::InvalidInput(format!(
                "cond_bf16 buffer too small: {} < {expected_cond_bytes} bytes",
                cond_bf16.len_bytes()
            )));
        }

        let positions = build_z_image_positions(grid_h, grid_w, text_len, cfg.axes_lens)?;
        let pos_flat: Vec<i32> = positions.iter().flat_map(|p| *p).collect();

        if self
            .scratch
            .as_ref()
            .is_none_or(|sc| !sc.covers(text_len, img_len))
        {
            self.scratch = Some(ZImageScratch::allocate(
                self.dev.as_ref(),
                cfg,
                text_len,
                img_len,
            )?);
        }
        let sc = self.scratch.as_mut().ok_or_else(|| {
            ZImageError::InvalidInput("scratch arena failed to initialize".to_owned())
        })?;

        let patches_bf16: Vec<bf16> = patches_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        sc.ts_f32.write_slice(&[sigma])?;
        sc.pos_ids.write_slice(&pos_flat)?;
        sc.x_patches_in.write_slice(&patches_bf16)?;

        let mut batch = self.dev.begin_batch()?;

        // 1. Timestep sinusoidal embedding -> 2-layer MLP -> SiLU(t_emb)
        let te = &self.weights.t_embedder;
        self.ops.diffusion.timestep_sinusoidal_embed_f32(
            &mut batch,
            sc.ts_f32.view(),
            sc.t_freq_f32.view(),
            1,
            te.freq_dim,
            10_000.0,
            cfg.t_scale,
        )?;
        batch.barrier()?;
        self.ops.train.f32_to_bf16(
            &mut batch,
            sc.t_freq_f32.view(),
            sc.t_freq_bf16.view(),
            te.freq_dim,
        )?;
        batch.barrier()?;
        te.mlp0.encode(
            &self.ops,
            &mut batch,
            sc.t_freq_bf16.view(),
            sc.t_mid_bf16.view(),
            1,
        )?;
        batch.barrier()?;
        self.ops.silu_bf16(
            &mut batch,
            sc.t_mid_bf16.view(),
            sc.t_mid_bf16.view(),
            te.mid_dim,
        )?;
        batch.barrier()?;
        te.mlp2.encode(
            &self.ops,
            &mut batch,
            sc.t_mid_bf16.view(),
            sc.t_emb_bf16.view(),
            1,
        )?;
        batch.barrier()?;
        self.ops.silu_bf16(
            &mut batch,
            sc.t_emb_bf16.view(),
            sc.t_silu_bf16.view(),
            te.out_dim,
        )?;
        batch.barrier()?;

        // 2. Caption embedder + context_refiner (unmodulated blocks over text tokens)
        let cap_in_view = if let Some(cap_norm) = &self.weights.cap_embedder.norm {
            let normed_v = sc.cap_normed.slice(0, expected_cond_bytes)?;
            self.ops.train.rmsnorm_bf16(
                &mut batch,
                cond_bf16,
                cap_norm.view(),
                normed_v,
                text_len,
                cfg.cap_feat_dim,
                cfg.norm_eps,
            )?;
            batch.barrier()?;
            B::reborrow(sc.cap_normed.slice(0, expected_cond_bytes)?)
        } else {
            B::reborrow(cond_bf16)
        };
        let cap_hidden_bytes = text_len * dim * 2;
        self.weights.cap_embedder.proj.encode(
            &self.ops,
            &mut batch,
            cap_in_view,
            sc.cap_hidden.slice(0, cap_hidden_bytes)?,
            text_len,
        )?;
        batch.barrier()?;

        let text_pos_bytes = text_len * 3 * 4;
        for blk in &self.weights.context_refiner {
            encode_dit_block(
                &self.ops,
                cfg,
                blk,
                &mut batch,
                sc.cap_hidden.slice(0, cap_hidden_bytes)?,
                sc.pos_ids.slice(0, text_pos_bytes)?,
                None,
                sc,
                text_len,
            )?;
        }

        // 3. Patch embedder + noise_refiner (AdaLN modulated blocks over image patch tokens)
        let img_in_bytes = img_len * patch_dim * 2;
        let img_hidden_bytes = img_len * dim * 2;
        self.weights.x_embedder.encode(
            &self.ops,
            &mut batch,
            sc.x_patches_in.slice(0, img_in_bytes)?,
            sc.img_hidden.slice(0, img_hidden_bytes)?,
            img_len,
        )?;
        batch.barrier()?;

        let img_pos_bytes = img_len * 3 * 4;
        for blk in &self.weights.noise_refiner {
            encode_dit_block(
                &self.ops,
                cfg,
                blk,
                &mut batch,
                sc.img_hidden.slice(0, img_hidden_bytes)?,
                sc.pos_ids.slice(text_pos_bytes, img_pos_bytes)?,
                Some(sc.t_silu_bf16.view()),
                sc,
                img_len,
            )?;
        }

        // 4. Unified single-stream concatenation: [cap_hidden (text_len) ; img_hidden (img_len)]
        self.ops.train.copy_rows_bf16(
            &mut batch,
            sc.cap_hidden.view(),
            sc.unified.view(),
            text_len,
            dim,
            0,
            0,
        )?;
        self.ops.train.copy_rows_bf16(
            &mut batch,
            sc.img_hidden.view(),
            sc.unified.view(),
            img_len,
            dim,
            0,
            text_len,
        )?;
        batch.barrier()?;

        // 5. Main unified single-stream S3-DiT layers
        let unified_bytes = total_len * dim * 2;
        let total_pos_bytes = total_len * 3 * 4;
        for blk in &self.weights.layers {
            encode_dit_block(
                &self.ops,
                cfg,
                blk,
                &mut batch,
                sc.unified.slice(0, unified_bytes)?,
                sc.pos_ids.slice(0, total_pos_bytes)?,
                Some(sc.t_silu_bf16.view()),
                sc,
                total_len,
            )?;
        }

        // 6. Final layer over image tokens: AdaLN modulation -> unpatchify linear
        let fl = &self.weights.final_layer;
        let fl_mod_rows = if fl.has_shift { dim * 2 } else { dim };
        fl.adaln_modulation.encode(
            &self.ops,
            &mut batch,
            sc.t_silu_bf16.view(),
            sc.adaln_out_bf16.slice(0, fl_mod_rows * 2)?,
            1,
        )?;
        batch.barrier()?;

        let dim_bytes = dim * 2;
        let (final_shift, final_scale) = if fl.has_shift {
            (
                B::reborrow(sc.adaln_out_bf16.slice(0, dim_bytes)?),
                B::reborrow(sc.adaln_out_bf16.slice(dim_bytes, dim_bytes)?),
            )
        } else {
            (
                self.ops.zeros_bf16_view(dim)?,
                B::reborrow(sc.adaln_out_bf16.slice(0, dim_bytes)?),
            )
        };
        let img_tail = sc.unified.slice(cap_hidden_bytes, img_hidden_bytes)?;
        let img_normed = sc.norm_x.slice(0, img_hidden_bytes)?;
        self.ops.diffusion.adaln_modulate_bf16(
            &mut batch,
            img_tail,
            final_shift,
            final_scale,
            img_normed,
            img_len,
            dim,
            true,
            true,
            cfg.norm_eps,
        )?;
        batch.barrier()?;
        fl.linear.encode(
            &self.ops,
            &mut batch,
            sc.norm_x.slice(0, img_hidden_bytes)?,
            sc.out_patches_bf16.slice(0, img_in_bytes)?,
            img_len,
        )?;

        batch.commit_and_wait()?;

        let mut out_bf16 = vec![bf16::ZERO; expected_patch_elems];
        sc.out_patches_bf16.read_into(&mut out_bf16)?;
        let out_f32: Vec<f32> = out_bf16.into_iter().map(bf16::to_f32).collect();
        if !out_f32.iter().all(|v| v.is_finite()) {
            return Err(ZImageError::Numerical(
                "S3-DiT forward pass produced non-finite patch velocity".to_owned(),
            ));
        }
        Ok(out_f32)
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn encode_dit_block<B: Backend>(
    ops: &ZImageOps<B>,
    cfg: &ZImageConfig,
    blk: &ZImageBlockWeights<B>,
    batch: &mut B::Batch,
    x_view: B::View<'_>,
    pos_view: B::View<'_>,
    t_silu_view: Option<B::View<'_>>,
    sc: &ZImageScratch<B>,
    seq_len: usize,
) -> Result<()> {
    let dim = cfg.dim;
    let head_dim = cfg.head_dim();
    let q_dim = cfg.n_heads * head_dim;
    let kv_dim = cfg.n_kv_heads * head_dim;
    let ffn_dim = cfg.ffn_hidden_dim()?;
    let dim_bytes = dim * 2;
    let x_bytes = seq_len * dim_bytes;

    // Step A: Pre-attention AdaLN (modulated) or RMSNorm (unmodulated)
    let (has_mod, mod_chunks) = match (&blk.adaln_modulation, t_silu_view) {
        (Some(adaln), Some(t_in)) => {
            let mod_bytes = adaln.chunks.count() * dim_bytes;
            adaln
                .proj
                .encode(ops, batch, t_in, sc.adaln_out_bf16.slice(0, mod_bytes)?, 1)?;
            batch.barrier()?;
            (true, Some(adaln.chunks))
        }
        _ => (false, None),
    };

    let norm_x = sc.norm_x.slice(0, x_bytes)?;
    if let Some(chunks) = mod_chunks {
        let (shift_msa, scale_msa) = match chunks {
            AdaLnChunks::Four => (
                ops.zeros_bf16_view(dim)?,
                B::reborrow(sc.adaln_out_bf16.slice(0, dim_bytes)?),
            ),
            AdaLnChunks::Six => (
                B::reborrow(sc.adaln_out_bf16.slice(0, dim_bytes)?),
                B::reborrow(sc.adaln_out_bf16.slice(dim_bytes, dim_bytes)?),
            ),
        };
        ops.diffusion.adaln_modulate_bf16(
            batch,
            B::reborrow(x_view),
            shift_msa,
            scale_msa,
            norm_x,
            seq_len,
            dim,
            true,
            true,
            cfg.norm_eps,
        )?;
    } else {
        ops.train.rmsnorm_bf16(
            batch,
            B::reborrow(x_view),
            blk.attention_norm1.view(),
            norm_x,
            seq_len,
            dim,
            cfg.norm_eps,
        )?;
    }
    batch.barrier()?;

    // Step B: Q, K, V projections
    let q_bytes = seq_len * q_dim * 2;
    let kv_bytes = seq_len * kv_dim * 2;
    let q_view = sc.q_buf.slice(0, q_bytes)?;
    let k_view = sc.k_buf.slice(0, kv_bytes)?;
    let v_view = sc.v_buf.slice(0, kv_bytes)?;
    blk.to_q
        .encode(ops, batch, sc.norm_x.slice(0, x_bytes)?, q_view, seq_len)?;
    blk.to_k
        .encode(ops, batch, sc.norm_x.slice(0, x_bytes)?, k_view, seq_len)?;
    blk.to_v
        .encode(ops, batch, sc.norm_x.slice(0, x_bytes)?, v_view, seq_len)?;
    batch.barrier()?;

    // Step C: Optional per-head QK-RMSNorm
    if let (Some(nq), Some(nk)) = (&blk.norm_q, &blk.norm_k) {
        ops.train.rmsnorm_bf16(
            batch,
            sc.q_buf.slice(0, q_bytes)?,
            nq.view(),
            sc.q_buf.slice(0, q_bytes)?,
            seq_len * cfg.n_heads,
            head_dim,
            cfg.norm_eps,
        )?;
        ops.train.rmsnorm_bf16(
            batch,
            sc.k_buf.slice(0, kv_bytes)?,
            nk.view(),
            sc.k_buf.slice(0, kv_bytes)?,
            seq_len * cfg.n_kv_heads,
            head_dim,
            cfg.norm_eps,
        )?;
        batch.barrier()?;
    }

    // Step D: 3D Axial RoPE on Q and K in-place
    let axis_pairs = cfg.rope_axis_pairs();
    ops.diffusion.rope_nd_bf16(
        batch,
        sc.q_buf.slice(0, q_bytes)?,
        B::reborrow(pos_view),
        sc.q_buf.slice(0, q_bytes)?,
        seq_len,
        cfg.n_heads,
        head_dim,
        axis_pairs,
        true,
        cfg.rope_theta,
    )?;
    ops.diffusion.rope_nd_bf16(
        batch,
        sc.k_buf.slice(0, kv_bytes)?,
        pos_view,
        sc.k_buf.slice(0, kv_bytes)?,
        seq_len,
        cfg.n_kv_heads,
        head_dim,
        axis_pairs,
        true,
        cfg.rope_theta,
    )?;
    batch.barrier()?;

    // Step E: Full bidirectional FlashAttention-2 SDPA (`q_pos_offset = seq_len` unmasks all keys)
    let seq_u32 = u32::try_from(seq_len)
        .map_err(|_| ZImageError::InvalidInput(format!("seq_len ({seq_len}) exceeds u32::MAX")))?;
    let sdpa_params = SdpaFwdParams {
        q_len: seq_u32,
        kv_len: seq_u32,
        n_heads: u32::try_from(cfg.n_heads).map_err(|_| {
            ZImageError::InvalidConfig(format!("n_heads ({}) exceeds u32", cfg.n_heads))
        })?,
        kv_heads: u32::try_from(cfg.n_kv_heads).map_err(|_| {
            ZImageError::InvalidConfig(format!("n_kv_heads ({}) exceeds u32", cfg.n_kv_heads))
        })?,
        head_dim: u32::try_from(head_dim).map_err(|_| {
            ZImageError::InvalidConfig(format!("head_dim ({head_dim}) exceeds u32"))
        })?,
        q_pos_offset: seq_u32,
        scale: (head_dim as f32).sqrt().recip(),
        _pad: 0,
    };
    ops.train.sdpa_fwd_causal_bf16(
        batch,
        sc.q_buf.slice(0, q_bytes)?,
        sc.k_buf.slice(0, kv_bytes)?,
        sc.v_buf.slice(0, kv_bytes)?,
        sc.attn_out.slice(0, q_bytes)?,
        sc.attn_lse.slice(0, seq_len * cfg.n_heads * 4)?,
        &sdpa_params,
    )?;
    batch.barrier()?;

    // Step F: Output projection + optional Sandwich Norm + gated/standard residual add
    blk.to_out.encode(
        ops,
        batch,
        sc.attn_out.slice(0, q_bytes)?,
        sc.proj_out.slice(0, x_bytes)?,
        seq_len,
    )?;
    batch.barrier()?;
    if let Some(norm2) = &blk.attention_norm2 {
        ops.train.rmsnorm_bf16(
            batch,
            sc.proj_out.slice(0, x_bytes)?,
            norm2.view(),
            sc.proj_out.slice(0, x_bytes)?,
            seq_len,
            dim,
            cfg.norm_eps,
        )?;
        batch.barrier()?;
    }
    if let Some(chunks) = mod_chunks {
        let gate_msa_off = match chunks {
            AdaLnChunks::Four => dim_bytes,
            AdaLnChunks::Six => dim_bytes * 2,
        };
        ops.diffusion.gated_residual_add_bf16(
            batch,
            B::reborrow(x_view),
            sc.proj_out.slice(0, x_bytes)?,
            sc.adaln_out_bf16.slice(gate_msa_off, dim_bytes)?,
            B::reborrow(x_view),
            seq_len,
            dim,
            true,
        )?;
    } else {
        ops.train.add_scaled_bf16(
            batch,
            B::reborrow(x_view),
            sc.proj_out.slice(0, x_bytes)?,
            B::reborrow(x_view),
            1.0,
            seq_len * dim,
        )?;
    }
    batch.barrier()?;

    // Step G: Pre-FFN AdaLN (modulated) or RMSNorm (unmodulated)
    if let Some(chunks) = mod_chunks {
        let (shift_mlp, scale_mlp) = match chunks {
            AdaLnChunks::Four => (
                ops.zeros_bf16_view(dim)?,
                B::reborrow(sc.adaln_out_bf16.slice(dim_bytes * 2, dim_bytes)?),
            ),
            AdaLnChunks::Six => (
                B::reborrow(sc.adaln_out_bf16.slice(dim_bytes * 3, dim_bytes)?),
                B::reborrow(sc.adaln_out_bf16.slice(dim_bytes * 4, dim_bytes)?),
            ),
        };
        ops.diffusion.adaln_modulate_bf16(
            batch,
            B::reborrow(x_view),
            shift_mlp,
            scale_mlp,
            sc.norm_x.slice(0, x_bytes)?,
            seq_len,
            dim,
            true,
            true,
            cfg.norm_eps,
        )?;
    } else {
        ops.train.rmsnorm_bf16(
            batch,
            B::reborrow(x_view),
            blk.ffn_norm1.view(),
            sc.norm_x.slice(0, x_bytes)?,
            seq_len,
            dim,
            cfg.norm_eps,
        )?;
    }
    batch.barrier()?;

    // Step H: SwiGLU FFN (`w2(silu(w1(x)) * w3(x))`) + optional Sandwich Norm + gated/standard
    // residual
    let ffn_bytes = seq_len * ffn_dim * 2;
    blk.ffn_w1.encode(
        ops,
        batch,
        sc.norm_x.slice(0, x_bytes)?,
        sc.ffn_gate.slice(0, ffn_bytes)?,
        seq_len,
    )?;
    blk.ffn_w3.encode(
        ops,
        batch,
        sc.norm_x.slice(0, x_bytes)?,
        sc.ffn_up.slice(0, ffn_bytes)?,
        seq_len,
    )?;
    batch.barrier()?;
    ops.train.swiglu_bf16(
        batch,
        sc.ffn_gate.slice(0, ffn_bytes)?,
        sc.ffn_up.slice(0, ffn_bytes)?,
        sc.ffn_act.slice(0, ffn_bytes)?,
        seq_len * ffn_dim,
    )?;
    batch.barrier()?;
    blk.ffn_w2.encode(
        ops,
        batch,
        sc.ffn_act.slice(0, ffn_bytes)?,
        sc.proj_out.slice(0, x_bytes)?,
        seq_len,
    )?;
    batch.barrier()?;
    if let Some(norm2) = &blk.ffn_norm2 {
        ops.train.rmsnorm_bf16(
            batch,
            sc.proj_out.slice(0, x_bytes)?,
            norm2.view(),
            sc.proj_out.slice(0, x_bytes)?,
            seq_len,
            dim,
            cfg.norm_eps,
        )?;
        batch.barrier()?;
    }
    if has_mod && let Some(chunks) = mod_chunks {
        let gate_mlp_off = match chunks {
            AdaLnChunks::Four => dim_bytes * 3,
            AdaLnChunks::Six => dim_bytes * 5,
        };
        ops.diffusion.gated_residual_add_bf16(
            batch,
            B::reborrow(x_view),
            sc.proj_out.slice(0, x_bytes)?,
            sc.adaln_out_bf16.slice(gate_mlp_off, dim_bytes)?,
            x_view,
            seq_len,
            dim,
            true,
        )?;
    } else {
        ops.train.add_scaled_bf16(
            batch,
            B::reborrow(x_view),
            sc.proj_out.slice(0, x_bytes)?,
            x_view,
            1.0,
            seq_len * dim,
        )?;
    }
    batch.barrier()?;
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn patchify_unpatchify_roundtrip_is_bit_exact() {
        let (c, h, w, p) = (16, 6, 8, 2);
        let latent: Vec<f32> = (0..c * h * w).map(|i| (i as f32) * 0.125 - 3.5).collect();
        let patches = patchify_latent_f32(&latent, c, h, w, p).expect("patchify");
        assert_eq!(patches.len(), (h / p) * (w / p) * (c * p * p));
        let restored = unpatchify_latent_f32(&patches, c, h, w, p).expect("unpatchify");
        assert_eq!(latent, restored);
    }

    #[test]
    fn patchify_rejects_indivisible_dimensions_and_length_mismatch() {
        assert!(patchify_latent_f32(&[0.0; 16 * 3 * 4], 16, 3, 4, 2).is_err());
        assert!(patchify_latent_f32(&[0.0; 10], 16, 4, 4, 2).is_err());
        assert!(unpatchify_latent_f32(&[0.0; 10], 16, 4, 4, 2).is_err());
    }

    #[test]
    fn build_z_image_positions_assigns_three_axes_and_enforces_bounds() {
        let pos = build_z_image_positions(2, 3, 4, [16, 8, 8]).expect("positions");
        assert_eq!(pos.len(), 4 + 6);
        assert_eq!(pos[0], [0, 0, 0]);
        assert_eq!(pos[3], [3, 0, 0]);
        assert_eq!(pos[4], [4, 0, 0]);
        assert_eq!(pos[5], [4, 0, 1]);
        assert_eq!(pos[9], [4, 1, 2]);

        assert!(build_z_image_positions(2, 3, 16, [16, 8, 8]).is_err());
        assert!(build_z_image_positions(9, 3, 4, [16, 8, 8]).is_err());
    }
}

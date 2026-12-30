//! Production HunyuanVideo-1.5 `AutoencoderKLConv3D` (`16x16x4`, `32ch`, `scaling_factor=1.03682`)
//! streaming 3D Causal VAE running on [`MovieRollGpu`] (`clade:DES-578` §5).
//!
//! Implements both:
//! - Streaming causal 3D decoder (`conv_in + repeat_interleave`, `mid.{block_1, attn_1, block_2}`,
//!   `up.{num_res-1..0}` with `ResnetBlock` + `UpsampleDCAE`, `norm_out -> swish -> conv_out`)
//!   driven by [`DecoderStreamState`] (`ConvTCache` + `AttentionTCache`), matching full-sequence
//!   causal decoding chunk-by-chunk.
//! - Deterministic single-frame I2V posterior-mode encoder (`conv_in`, `down.{0..num_res}`,
//!   `mid.{block_1, attn_1, block_2}`, `norm_out -> swish -> conv_out + group_mean shortcut`,
//!   taking the first `latent_channels` mean channels scaled by `scaling_factor`).
#![forbid(unsafe_code)]

use std::{path::Path, sync::Arc};

use half::bf16;
use tensa_core::SafetensorsRepo;

use crate::{
    core::error::{MovieRollError, Result},
    gpu::{BufferSlice, GpuLinear, MovieRollGpu, SharedBuffer},
    vae::{
        DEFAULT_STREAMING_EXACT_ATTENTION_FRAMES, DecoderStreamState, RgbFrame, StreamingVae,
        VaeConfig,
    },
};

/// 3x3x3 causal convolution stored as a BF16 `[c_out, 27 * c_in]` [`GpuLinear`].
#[derive(Debug)]
struct GpuCausalConv3d {
    c_in: usize,
    c_out: usize,
    linear: GpuLinear,
    /// Sequential index into [`DecoderStreamState::conv_caches`] (`None` for encoder convs).
    cache_idx: Option<usize>,
}

/// 1x1x1 pointwise convolution stored as a BF16 `[c_out, c_in]` [`GpuLinear`].
#[derive(Debug)]
struct GpuPointwiseConv3d {
    linear: GpuLinear,
}

#[derive(Debug)]
struct GpuResnetBlock {
    c_in: usize,
    c_out: usize,
    norm1: SharedBuffer,
    conv1: GpuCausalConv3d,
    norm2: SharedBuffer,
    conv2: GpuCausalConv3d,
    nin_shortcut: Option<GpuPointwiseConv3d>,
}

#[derive(Debug)]
struct GpuCausalAttnBlock {
    c_dim: usize,
    norm: SharedBuffer,
    q: GpuPointwiseConv3d,
    k: GpuPointwiseConv3d,
    v: GpuPointwiseConv3d,
    proj_out: GpuPointwiseConv3d,
}

#[derive(Debug)]
struct GpuUpsampleDcae {
    c_in: usize,
    c_out: usize,
    ft: usize,
    conv: GpuCausalConv3d,
}

#[derive(Debug)]
struct GpuDecoderStage {
    blocks: Vec<GpuResnetBlock>,
    upsample: Option<GpuUpsampleDcae>,
}

#[derive(Debug)]
struct GpuDownsampleDcae {
    c_in: usize,
    c_out: usize,
    conv: GpuCausalConv3d,
}

#[derive(Debug)]
struct GpuEncoderStage {
    blocks: Vec<GpuResnetBlock>,
    downsample: Option<GpuDownsampleDcae>,
}

#[derive(Debug)]
struct GpuDecoder {
    conv_in: GpuCausalConv3d,
    mid_block_1: GpuResnetBlock,
    mid_attn_1: GpuCausalAttnBlock,
    mid_block_2: GpuResnetBlock,
    stages: Vec<GpuDecoderStage>,
    norm_out: SharedBuffer,
    conv_out: GpuCausalConv3d,
    num_conv_caches: usize,
}

#[derive(Debug)]
struct GpuEncoder {
    conv_in: GpuCausalConv3d,
    stages: Vec<GpuEncoderStage>,
    mid_block_1: GpuResnetBlock,
    mid_attn_1: GpuCausalAttnBlock,
    mid_block_2: GpuResnetBlock,
    norm_out: SharedBuffer,
    conv_out: GpuCausalConv3d,
}

/// GPU-backed HunyuanVideo-1.5 `AutoencoderKLConv3D` implementing [`StreamingVae`].
#[derive(Debug)]
pub struct GpuStreamingCausalVae3d {
    gpu: Arc<MovieRollGpu>,
    config: VaeConfig,
    decoder: GpuDecoder,
    encoder: Option<GpuEncoder>,
}

impl GpuStreamingCausalVae3d {
    /// Streams `vae/config.json` and `vae/diffusion_pytorch_model.safetensors` (or
    /// `model.safetensors`) onto `gpu` in BF16.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on missing files, malformed shapes, or GPU allocation error.
    pub fn load(gpu: Arc<MovieRollGpu>, vae_dir: &Path) -> Result<Self> {
        let cfg_path = vae_dir.join("config.json");
        let config = if cfg_path.is_file() {
            VaeConfig::from_file(&cfg_path)?
        } else {
            VaeConfig::default()
        };
        let weights_path = ["diffusion_pytorch_model.safetensors", "model.safetensors"]
            .iter()
            .map(|f| vae_dir.join(f))
            .find(|p| p.is_file())
            .ok_or_else(|| {
                MovieRollError::Weight(format!(
                    "no VAE safetensors file found in {}",
                    vae_dir.display()
                ))
            })?;
        let repo = SafetensorsRepo::open_file(&weights_path)?;
        Self::from_repo(gpu, config, &repo)
    }

    /// Loads weights from an already-opened [`SafetensorsRepo`].
    ///
    /// # Errors
    /// Returns [`MovieRollError`] if required decoder tensors are missing or malformed.
    pub fn from_repo(
        gpu: Arc<MovieRollGpu>,
        config: VaeConfig,
        repo: &SafetensorsRepo,
    ) -> Result<Self> {
        let mut cache_counter = 0usize;
        let mut next_cache = || {
            let id = cache_counter;
            cache_counter += 1;
            Some(id)
        };

        let conv_in = load_conv3d(&gpu, repo, "decoder.conv_in", next_cache())?;
        let mid_block_1 = load_resnet(&gpu, repo, "decoder.mid.block_1", &mut next_cache)?;
        let mid_attn_1 = load_attn(&gpu, repo, "decoder.mid.attn_1")?;
        let mid_block_2 = load_resnet(&gpu, repo, "decoder.mid.block_2", &mut next_cache)?;

        let num_res = config.block_out_channels.len();
        let num_temporal_steps = config.ffactor_temporal.trailing_zeros() as usize;
        let mut stages = Vec::with_capacity(num_res);
        // Auto-detect `decoder.up` indexing order: upstream `tencent/HunyuanVideo-1.5` stores
        // `decoder.up.0` (deepest / `conv_in.c_out` channels) -> `decoder.up.{num_res-1}`
        // (shallowest / RGB channels), while diffusers-converted checkpoints index in reverse.
        let up0_in_ch = [
            "decoder.up.0.block.0.conv1.conv.weight",
            "decoder.up.0.block.0.conv1.weight",
        ]
        .iter()
        .find_map(|k| repo.meta(k).and_then(|m| m.shape.get(1).copied()));
        let up_levels: Vec<usize> = if up0_in_ch == Some(conv_in.c_out) {
            (0..num_res).collect()
        } else {
            (0..num_res).rev().collect()
        };
        for (stage_idx, i_level) in up_levels.into_iter().enumerate() {
            let up_prefix = format!("decoder.up.{i_level}");
            let mut blocks = Vec::with_capacity(config.layers_per_block + 1);
            for b in 0..=config.layers_per_block {
                let bp = format!("{up_prefix}.block.{b}");
                if has_norm_key(repo, &format!("{bp}.norm1")) {
                    blocks.push(load_resnet(&gpu, repo, &bp, &mut next_cache)?);
                }
            }
            let upsample = if has_conv_key(repo, &format!("{up_prefix}.upsample.conv")) {
                let conv = load_conv3d(
                    &gpu,
                    repo,
                    &format!("{up_prefix}.upsample.conv"),
                    next_cache(),
                )?;
                let temporal_up = stage_idx < num_temporal_steps;
                let ft = if temporal_up { 2 } else { 1 };
                let factor = ft * 4;
                if !conv.c_out.is_multiple_of(factor) {
                    return Err(MovieRollError::Weight(format!(
                        "upsample conv out channels {} at {up_prefix} not divisible by factor \
                         {factor} (ft={ft})",
                        conv.c_out
                    )));
                }
                let c_out = conv.c_out / factor;
                Some(GpuUpsampleDcae {
                    c_in: conv.c_in,
                    c_out,
                    ft,
                    conv,
                })
            } else {
                None
            };
            stages.push(GpuDecoderStage { blocks, upsample });
        }
        let norm_out = load_norm(&gpu, repo, "decoder.norm_out")?;
        let conv_out = load_conv3d(&gpu, repo, "decoder.conv_out", next_cache())?;

        let decoder = GpuDecoder {
            conv_in,
            mid_block_1,
            mid_attn_1,
            mid_block_2,
            stages,
            norm_out,
            conv_out,
            num_conv_caches: cache_counter,
        };

        let encoder = if has_conv_key(repo, "encoder.conv_in") {
            let mut no_cache = || None;
            let e_in = load_conv3d(&gpu, repo, "encoder.conv_in", None)?;
            let mut e_stages = Vec::with_capacity(num_res);
            for i_level in 0..num_res {
                let dp = format!("encoder.down.{i_level}");
                let mut blocks = Vec::with_capacity(config.layers_per_block);
                for b in 0..config.layers_per_block {
                    let bp = format!("{dp}.block.{b}");
                    if has_norm_key(repo, &format!("{bp}.norm1")) {
                        blocks.push(load_resnet(&gpu, repo, &bp, &mut no_cache)?);
                    }
                }
                let downsample = if has_conv_key(repo, &format!("{dp}.downsample.conv")) {
                    let conv = load_conv3d(&gpu, repo, &format!("{dp}.downsample.conv"), None)?;
                    // Upstream `HunyuanVideo15Downsample`: stride-1 conv outputting
                    // `stage_out / factor` (`factor = 8` for temporal+spatial stages, `4` for
                    // spatial-only stages), followed by `(r1, r2, r3, c)` pixel-unshuffle.
                    let temporal_down =
                        i_level >= (num_res.saturating_sub(1)).saturating_sub(num_temporal_steps);
                    let factor = if temporal_down { 8 } else { 4 };
                    let c_out = conv.c_out * factor;
                    Some(GpuDownsampleDcae {
                        c_in: conv.c_in,
                        c_out,
                        conv,
                    })
                } else {
                    None
                };
                e_stages.push(GpuEncoderStage { blocks, downsample });
            }
            let e_mid1 = load_resnet(&gpu, repo, "encoder.mid.block_1", &mut no_cache)?;
            let e_attn = load_attn(&gpu, repo, "encoder.mid.attn_1")?;
            let e_mid2 = load_resnet(&gpu, repo, "encoder.mid.block_2", &mut no_cache)?;
            let e_norm_out = load_norm(&gpu, repo, "encoder.norm_out")?;
            let e_out = load_conv3d(&gpu, repo, "encoder.conv_out", None)?;
            Some(GpuEncoder {
                conv_in: e_in,
                stages: e_stages,
                mid_block_1: e_mid1,
                mid_attn_1: e_attn,
                mid_block_2: e_mid2,
                norm_out: e_norm_out,
                conv_out: e_out,
            })
        } else {
            None
        };

        Ok(Self {
            gpu,
            config,
            decoder,
            encoder,
        })
    }

    fn run_causal_conv3d(
        &self,
        conv: &GpuCausalConv3d,
        x: &SharedBuffer,
        t: usize,
        h: usize,
        w: usize,
        state: Option<&mut DecoderStreamState>,
    ) -> Result<SharedBuffer> {
        let rows = t * h * w;
        let elems_per_frame = h * w * conv.c_in;

        let (prev_cache_buf, cache_t): (Option<Arc<SharedBuffer>>, usize) =
            if let (Some(idx), Some(st)) = (conv.cache_idx, state.as_deref()) {
                if let Some(Some((buf, nf))) = st.gpu_conv_caches.get(idx)
                    && *nf > 0
                {
                    (Some(Arc::clone(buf)), *nf)
                } else if let Some(c) = st.conv_caches.get(idx)
                    && c.num_frames > 0
                {
                    (
                        Some(Arc::new(self.gpu.buffer_from_f32_as_bf16(&c.frames)?)),
                        c.num_frames,
                    )
                } else {
                    (None, 0)
                }
            } else {
                (None, 0)
            };

        // Tile im2col + GEMM to keep temporary scratch bounded (`256 MiB` on CUDA GPUs, `64 MiB`
        // on Metal unified memory) and thread grid `<< u32::MAX` even at 720p `up.0`.
        #[cfg(feature = "cuda")]
        const MAX_IM2COL_BYTES: usize = 256 * 1024 * 1024;
        #[cfg(not(feature = "cuda"))]
        const MAX_IM2COL_BYTES: usize = 64 * 1024 * 1024;
        let row_bytes = 27usize
            .checked_mul(conv.c_in)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| MovieRollError::Invariant("im2col row_bytes overflow".to_owned()))?;
        let max_tile_rows = (MAX_IM2COL_BYTES / row_bytes.max(1)).clamp(1, 65_536);
        let tile_rows = rows.min(max_tile_rows).max(1);

        let cols = self.gpu.alloc_buffer(tile_rows * row_bytes)?;
        let out = self.gpu.alloc_buffer(rows * conv.c_out * 2)?;
        let batch = self.gpu.begin_batch()?;

        // Update GPU-resident BF16 ConvTCache on-device (zero D2H readback, zero H2D re-upload).
        if let (Some(idx), Some(st)) = (conv.cache_idx, state)
            && idx < st.gpu_conv_caches.len()
        {
            let take = t.min(2);
            let keep_old = if take < 2 { (2 - take).min(cache_t) } else { 0 };
            let new_t = keep_old + take;
            let new_buf = Arc::new(self.gpu.alloc_buffer(new_t * elems_per_frame * 2)?);
            let mut dst_off = 0usize;
            if keep_old > 0
                && let Some(ref prev) = prev_cache_buf
            {
                let old_start = (cache_t - keep_old) * elems_per_frame;
                let old_elems = keep_old * elems_per_frame;
                self.gpu.copy_bf16(
                    &batch,
                    BufferSlice::whole(prev).subslice(old_start * 2, old_elems * 2)?,
                    BufferSlice::whole(&new_buf).subslice(0, old_elems * 2)?,
                    old_elems,
                )?;
                dst_off = old_elems;
            }
            let x_start = (t - take) * elems_per_frame;
            let x_elems = take * elems_per_frame;
            self.gpu.copy_bf16(
                &batch,
                BufferSlice::whole(x).subslice(x_start * 2, x_elems * 2)?,
                BufferSlice::whole(&new_buf).subslice(dst_off * 2, x_elems * 2)?,
                x_elems,
            )?;
            st.gpu_conv_caches[idx] = Some((new_buf, new_t));
            if let Some(hc) = st.conv_caches.get_mut(idx) {
                hc.num_frames = new_t;
            }
        }

        let mut row_start = 0usize;
        while row_start < rows {
            let cur_rows = (rows - row_start).min(tile_rows);
            let cols_slice = BufferSlice::whole(&cols).subslice(0, cur_rows * row_bytes)?;
            let out_slice = BufferSlice::whole(&out)
                .subslice(row_start * conv.c_out * 2, cur_rows * conv.c_out * 2)?;
            self.gpu.vae_im2col_causal_3d_bf16(
                &batch,
                BufferSlice::whole(x),
                prev_cache_buf.as_deref().map(BufferSlice::whole),
                cols_slice,
                t,
                h,
                w,
                conv.c_in,
                cache_t,
                row_start,
                cur_rows,
            )?;
            conv.linear
                .forward(&self.gpu, &batch, cols_slice, out_slice, cur_rows)?;
            row_start += cur_rows;
        }
        batch.commit_and_wait()?;
        Ok(out)
    }

    fn run_resnet(
        &self,
        blk: &GpuResnetBlock,
        x: &SharedBuffer,
        t: usize,
        h: usize,
        w: usize,
        mut state: Option<&mut DecoderStreamState>,
    ) -> Result<SharedBuffer> {
        let rows = t * h * w;
        let norm1_out = self.gpu.alloc_buffer(rows * blk.c_in * 2)?;
        {
            let batch = self.gpu.begin_batch()?;
            self.gpu.vae_rmsnorm_bf16(
                &batch,
                BufferSlice::whole(x),
                BufferSlice::whole(&blk.norm1),
                BufferSlice::whole(&norm1_out),
                rows,
                blk.c_in,
                true,
            )?;
            batch.commit_and_wait()?;
        }
        let h1 = self.run_causal_conv3d(&blk.conv1, &norm1_out, t, h, w, state.as_deref_mut())?;
        let norm2_out = self.gpu.alloc_buffer(rows * blk.c_out * 2)?;
        {
            let batch = self.gpu.begin_batch()?;
            self.gpu.vae_rmsnorm_bf16(
                &batch,
                BufferSlice::whole(&h1),
                BufferSlice::whole(&blk.norm2),
                BufferSlice::whole(&norm2_out),
                rows,
                blk.c_out,
                true,
            )?;
            batch.commit_and_wait()?;
        }
        let h2 = self.run_causal_conv3d(&blk.conv2, &norm2_out, t, h, w, state)?;
        let out = self.gpu.alloc_buffer(rows * blk.c_out * 2)?;
        let batch = self.gpu.begin_batch()?;
        if let Some(ref sc) = blk.nin_shortcut {
            let skip = self.gpu.alloc_buffer(rows * blk.c_out * 2)?;
            sc.linear.forward(
                &self.gpu,
                &batch,
                BufferSlice::whole(x),
                BufferSlice::whole(&skip),
                rows,
            )?;
            self.gpu.add_bf16(
                &batch,
                BufferSlice::whole(&h2),
                BufferSlice::whole(&skip),
                BufferSlice::whole(&out),
                rows * blk.c_out,
            )?;
            batch.commit_and_wait()?;
        } else {
            self.gpu.add_bf16(
                &batch,
                BufferSlice::whole(&h2),
                BufferSlice::whole(x),
                BufferSlice::whole(&out),
                rows * blk.c_out,
            )?;
            batch.commit_and_wait()?;
        }
        Ok(out)
    }

    fn run_attn(
        &self,
        attn: &GpuCausalAttnBlock,
        x: &SharedBuffer,
        t: usize,
        h: usize,
        w: usize,
        state: Option<&mut DecoderStreamState>,
    ) -> Result<SharedBuffer> {
        let hw = h * w;
        let rows = t * hw;
        let c = attn.c_dim;
        let norm_out = self.gpu.alloc_buffer(rows * c * 2)?;
        let q = self.gpu.alloc_buffer(rows * c * 2)?;
        let k = self.gpu.alloc_buffer(rows * c * 2)?;
        let v = self.gpu.alloc_buffer(rows * c * 2)?;
        {
            let batch = self.gpu.begin_batch()?;
            self.gpu.vae_rmsnorm_bf16(
                &batch,
                BufferSlice::whole(x),
                BufferSlice::whole(&attn.norm),
                BufferSlice::whole(&norm_out),
                rows,
                c,
                false,
            )?;
            attn.q.linear.forward(
                &self.gpu,
                &batch,
                BufferSlice::whole(&norm_out),
                BufferSlice::whole(&q),
                rows,
            )?;
            attn.k.linear.forward(
                &self.gpu,
                &batch,
                BufferSlice::whole(&norm_out),
                BufferSlice::whole(&k),
                rows,
            )?;
            attn.v.linear.forward(
                &self.gpu,
                &batch,
                BufferSlice::whole(&norm_out),
                BufferSlice::whole(&v),
                rows,
            )?;
            batch.commit_and_wait()?;
        }

        let (k_all, v_all, t_k) = if let Some(st) = state {
            let k_host = self.gpu.read_bf16_as_f32(&k, rows * c)?;
            let v_host = self.gpu.read_bf16_as_f32(&v, rows * c)?;
            st.attn_cache.append(&k_host, &v_host, t, hw * c);
            let k_rows = st.attn_cache.num_frames * hw;
            let k_pad = k_rows.next_multiple_of(8);
            let ka = if k_pad > k_rows {
                let mut padded = st.attn_cache.key.clone();
                padded.resize(k_pad * c, 0.0);
                self.gpu.buffer_from_f32_as_bf16(&padded)?
            } else {
                self.gpu.buffer_from_f32_as_bf16(&st.attn_cache.key)?
            };
            let va = if k_pad > k_rows {
                let mut padded = st.attn_cache.value.clone();
                padded.resize(k_pad * c, 0.0);
                self.gpu.buffer_from_f32_as_bf16(&padded)?
            } else {
                self.gpu.buffer_from_f32_as_bf16(&st.attn_cache.value)?
            };
            (ka, va, st.attn_cache.num_frames)
        } else {
            let k_pad = rows.next_multiple_of(8);
            if k_pad > rows {
                let ka = self.gpu.alloc_zeroed_buffer(k_pad * c * 2)?;
                let va = self.gpu.alloc_zeroed_buffer(k_pad * c * 2)?;
                let b = self.gpu.begin_batch()?;
                self.gpu.copy_bf16(
                    &b,
                    BufferSlice::whole(&k),
                    BufferSlice::whole(&ka).subslice(0, rows * c * 2)?,
                    rows * c,
                )?;
                self.gpu.copy_bf16(
                    &b,
                    BufferSlice::whole(&v),
                    BufferSlice::whole(&va).subslice(0, rows * c * 2)?,
                    rows * c,
                )?;
                b.commit_and_wait()?;
                (ka, va, t)
            } else {
                (k, v, t)
            }
        };

        let attn_out = self.gpu.alloc_buffer(rows * c * 2)?;
        let proj = self.gpu.alloc_buffer(rows * c * 2)?;
        let out = self.gpu.alloc_buffer(rows * c * 2)?;
        #[cfg(feature = "cuda")]
        let scores_scratch = {
            let max_k_pad = (t_k * hw).next_multiple_of(8);
            self.gpu.alloc_buffer(hw * max_k_pad * 2)?
        };
        let batch = self.gpu.begin_batch()?;
        #[cfg(feature = "cuda")]
        let used_tc = self.gpu.try_vae_causal_attn_tensorcore_cuda(
            &batch,
            BufferSlice::whole(&q),
            BufferSlice::whole(&k_all),
            BufferSlice::whole(&v_all),
            BufferSlice::whole(&attn_out),
            &scores_scratch,
            t,
            t_k,
            hw,
            c,
        )?;
        #[cfg(not(feature = "cuda"))]
        let used_tc = false;
        if !used_tc {
            self.gpu.vae_causal_attn_bf16(
                &batch,
                BufferSlice::whole(&q),
                BufferSlice::whole(&k_all),
                BufferSlice::whole(&v_all),
                BufferSlice::whole(&attn_out),
                t,
                t_k,
                hw,
                c,
            )?;
        }
        attn.proj_out.linear.forward(
            &self.gpu,
            &batch,
            BufferSlice::whole(&attn_out),
            BufferSlice::whole(&proj),
            rows,
        )?;
        self.gpu.add_bf16(
            &batch,
            BufferSlice::whole(x),
            BufferSlice::whole(&proj),
            BufferSlice::whole(&out),
            rows * c,
        )?;
        batch.commit_and_wait()?;
        Ok(out)
    }

    fn run_downsample_2d(
        &self,
        ds: &GpuDownsampleDcae,
        x: &SharedBuffer,
        h_in: usize,
        w_in: usize,
    ) -> Result<SharedBuffer> {
        // Upstream `HunyuanVideo15Downsample`: stride-1 CausalConv3d (`c_in -> stage_out / factor`)
        // followed by fused `(r2, r3, c)` pixel-unshuffle + group-mean residual shortcut on GPU.
        let conv_out = self.run_causal_conv3d(&ds.conv, x, 1, h_in, w_in, None)?;
        let rows_out = (h_in / 2) * (w_in / 2);
        let out = self.gpu.alloc_buffer(rows_out * ds.c_out * 2)?;
        let batch = self.gpu.begin_batch()?;
        self.gpu.vae_downsample_2d_shortcut_bf16(
            &batch,
            BufferSlice::whole(&conv_out),
            BufferSlice::whole(x),
            BufferSlice::whole(&out),
            h_in,
            w_in,
            ds.c_in,
            ds.conv.c_out,
            ds.c_out,
            self.config.downsample_match_channel,
        )?;
        batch.commit_and_wait()?;
        Ok(out)
    }
}

impl StreamingVae for GpuStreamingCausalVae3d {
    fn config(&self) -> &VaeConfig {
        &self.config
    }

    fn new_stream_state(&self) -> DecoderStreamState {
        DecoderStreamState::new(
            self.decoder.num_conv_caches,
            DEFAULT_STREAMING_EXACT_ATTENTION_FRAMES,
        )
    }

    fn encode_anchor_image_mode(
        &self,
        image: &RgbFrame,
        target_width: usize,
        target_height: usize,
    ) -> Result<Vec<f32>> {
        let Some(ref enc) = self.encoder else {
            return Err(MovieRollError::Weight(
                "VAE checkpoint does not contain encoder weights required for I2V".to_owned(),
            ));
        };
        let s = self.config.ffactor_spatial;
        if image.width == 0
            || image.height == 0
            || target_width == 0
            || target_height == 0
            || !target_width.is_multiple_of(s)
            || !target_height.is_multiple_of(s)
        {
            return Err(MovieRollError::InvalidConfig(format!(
                "invalid I2V image ({}x{}) or target resolution ({target_width}x{target_height}) \
                 for spatial factor {s}",
                image.width, image.height
            )));
        }

        // Resize-cover RGB24 into normalized [-1, 1] `[1, target_height, target_width, 3]`.
        let mut rgb_norm = vec![0.0_f32; target_height * target_width * 3];
        for y in 0..target_height {
            let sy = (y * image.height) / target_height;
            for x in 0..target_width {
                let sx = (x * image.width) / target_width;
                let src = (sy.min(image.height - 1) * image.width + sx.min(image.width - 1)) * 3;
                let dst = (y * target_width + x) * 3;
                for ch in 0..3 {
                    let px = image.rgb.get(src + ch).copied().unwrap_or(0);
                    if let Some(slot) = rgb_norm.get_mut(dst + ch) {
                        *slot = f32::from(px) / 127.5 - 1.0;
                    }
                }
            }
        }

        let mut h_cur = target_height;
        let mut w_cur = target_width;
        let x0 = self.gpu.buffer_from_f32_as_bf16(&rgb_norm)?;
        let mut cur = self.run_causal_conv3d(&enc.conv_in, &x0, 1, h_cur, w_cur, None)?;
        for stage in &enc.stages {
            for blk in &stage.blocks {
                cur = self.run_resnet(blk, &cur, 1, h_cur, w_cur, None)?;
            }
            if let Some(ref ds) = stage.downsample {
                cur = self.run_downsample_2d(ds, &cur, h_cur, w_cur)?;
                h_cur /= 2;
                w_cur /= 2;
            }
        }
        cur = self.run_resnet(&enc.mid_block_1, &cur, 1, h_cur, w_cur, None)?;
        cur = self.run_attn(&enc.mid_attn_1, &cur, 1, h_cur, w_cur, None)?;
        cur = self.run_resnet(&enc.mid_block_2, &cur, 1, h_cur, w_cur, None)?;

        let rows = h_cur * w_cur;
        let c_last = enc.conv_out.c_in;
        let norm_out = self.gpu.alloc_buffer(rows * c_last * 2)?;
        {
            let batch = self.gpu.begin_batch()?;
            self.gpu.vae_rmsnorm_bf16(
                &batch,
                BufferSlice::whole(&cur),
                BufferSlice::whole(&enc.norm_out),
                BufferSlice::whole(&norm_out),
                rows,
                c_last,
                true,
            )?;
            batch.commit_and_wait()?;
        }
        let conv_out = self.run_causal_conv3d(&enc.conv_out, &norm_out, 1, h_cur, w_cur, None)?;

        // Add channel-group-mean shortcut from `cur` (`c_last -> 2*z_ch`) and take posterior mode
        // (first `latent_channels`), shifted & scaled by `scaling_factor`.
        let cur_host = self.gpu.read_bf16_as_f32(&cur, rows * c_last)?;
        let out_ch = enc.conv_out.c_out;
        let conv_host = self.gpu.read_bf16_as_f32(&conv_out, rows * out_ch)?;
        let z_ch = self.config.latent_channels;
        let group = (c_last / out_ch.max(1)).max(1);
        let shift = self.config.shift_factor.unwrap_or(0.0);
        let scale = self.config.scaling_factor;

        let mut latents = vec![0.0_f32; rows * z_ch];
        for r in 0..rows {
            for c in 0..z_ch {
                let mut g_sum = 0.0_f32;
                for g in 0..group {
                    g_sum += cur_host
                        .get(r * c_last + c * group + g)
                        .copied()
                        .unwrap_or(0.0);
                }
                let mean =
                    conv_host.get(r * out_ch + c).copied().unwrap_or(0.0) + g_sum / (group as f32);
                if let Some(slot) = latents.get_mut(r * z_ch + c) {
                    *slot = (mean - shift) * scale;
                }
            }
        }
        Ok(latents)
    }

    fn decode_chunk_streaming(
        &self,
        latents: &[f32],
        chunk_frames: usize,
        latent_height: usize,
        latent_width: usize,
        state: &mut DecoderStreamState,
    ) -> Result<Vec<RgbFrame>> {
        let z_ch = self.config.latent_channels;
        let expected = chunk_frames * latent_height * latent_width * z_ch;
        if chunk_frames == 0 || latents.len() != expected {
            return Err(MovieRollError::Invariant(format!(
                "VAE decode shape mismatch: len={}, expected={expected}",
                latents.len()
            )));
        }

        let inv_scale = 1.0 / self.config.scaling_factor.max(1e-6);
        let shift = self.config.shift_factor.unwrap_or(0.0);
        let unscaled: Vec<f32> = latents.iter().map(|&v| v * inv_scale + shift).collect();
        let z_buf = self.gpu.buffer_from_f32_as_bf16(&unscaled)?;

        let is_first = !state.first_chunk_decoded;
        let mut t = chunk_frames;
        let mut h = latent_height;
        let mut w = latent_width;

        // `h = conv_in(z) + z.repeat_interleave(c_out / z_ch)`
        let conv_in_raw =
            self.run_causal_conv3d(&self.decoder.conv_in, &z_buf, t, h, w, Some(state))?;
        let mut cur = self
            .gpu
            .alloc_buffer(t * h * w * self.decoder.conv_in.c_out * 2)?;
        {
            let batch = self.gpu.begin_batch()?;
            self.gpu.vae_repeat_add_bf16(
                &batch,
                BufferSlice::whole(&conv_in_raw),
                BufferSlice::whole(&z_buf),
                BufferSlice::whole(&cur),
                t * h * w,
                self.decoder.conv_in.c_out,
                z_ch,
            )?;
            batch.commit_and_wait()?;
        }

        cur = self.run_resnet(&self.decoder.mid_block_1, &cur, t, h, w, Some(state))?;
        cur = self.run_attn(&self.decoder.mid_attn_1, &cur, t, h, w, Some(state))?;
        cur = self.run_resnet(&self.decoder.mid_block_2, &cur, t, h, w, Some(state))?;

        for stage in &self.decoder.stages {
            for blk in &stage.blocks {
                cur = self.run_resnet(blk, &cur, t, h, w, Some(state))?;
            }
            if let Some(ref up) = stage.upsample {
                let conv_out = self.run_causal_conv3d(&up.conv, &cur, t, h, w, Some(state))?;
                let drop_first = usize::from(is_first && up.ft > 1);
                let t_out = t * up.ft - drop_first;
                let h_out = h * 2;
                let w_out = w * 2;
                let next = self
                    .gpu
                    .alloc_buffer(t_out * h_out * w_out * up.c_out * 2)?;
                let batch = self.gpu.begin_batch()?;
                self.gpu.vae_upsample_dcae_bf16(
                    &batch,
                    BufferSlice::whole(&conv_out),
                    BufferSlice::whole(&cur),
                    BufferSlice::whole(&next),
                    t,
                    h,
                    w,
                    up.c_in,
                    up.c_out,
                    up.ft,
                    drop_first,
                    self.config.upsample_match_channel,
                )?;
                batch.commit_and_wait()?;
                cur = next;
                t = t_out;
                h = h_out;
                w = w_out;
            }
        }

        let rows = t * h * w;
        let c_last = self.decoder.conv_out.c_in;
        let norm_out = self.gpu.alloc_buffer(rows * c_last * 2)?;
        {
            let batch = self.gpu.begin_batch()?;
            self.gpu.vae_rmsnorm_bf16(
                &batch,
                BufferSlice::whole(&cur),
                BufferSlice::whole(&self.decoder.norm_out),
                BufferSlice::whole(&norm_out),
                rows,
                c_last,
                true,
            )?;
            batch.commit_and_wait()?;
        }
        let rgb_buf =
            self.run_causal_conv3d(&self.decoder.conv_out, &norm_out, t, h, w, Some(state))?;
        state.first_chunk_decoded = true;

        let rgb_f32 = self.gpu.read_bf16_as_f32(&rgb_buf, rows * 3)?;
        let frame_elems = h * w * 3;
        let mut frames = Vec::with_capacity(t);
        for f in 0..t {
            let mut bytes = Vec::with_capacity(frame_elems);
            let base = f * frame_elems;
            for i in 0..frame_elems {
                let v = rgb_f32.get(base + i).copied().unwrap_or(0.0);
                let u = ((v.clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).round() as u8;
                bytes.push(u);
            }
            frames.push(RgbFrame::new(w, h, bytes)?);
        }
        Ok(frames)
    }
}

fn has_norm_key(repo: &SafetensorsRepo, prefix: &str) -> bool {
    repo.contains(&format!("{prefix}.gamma")) || repo.contains(&format!("{prefix}.weight"))
}

fn has_conv_key(repo: &SafetensorsRepo, prefix: &str) -> bool {
    repo.contains(&format!("{prefix}.conv.weight")) || repo.contains(&format!("{prefix}.weight"))
}

fn load_norm(gpu: &MovieRollGpu, repo: &SafetensorsRepo, prefix: &str) -> Result<SharedBuffer> {
    let key = if repo.contains(&format!("{prefix}.gamma")) {
        format!("{prefix}.gamma")
    } else {
        format!("{prefix}.weight")
    };
    gpu.load_bf16_tensor(repo, &key)
}

fn load_conv3d(
    gpu: &MovieRollGpu,
    repo: &SafetensorsRepo,
    prefix: &str,
    cache_idx: Option<usize>,
) -> Result<GpuCausalConv3d> {
    let (w_key, b_key) = if repo.contains(&format!("{prefix}.conv.weight")) {
        (
            format!("{prefix}.conv.weight"),
            format!("{prefix}.conv.bias"),
        )
    } else {
        (format!("{prefix}.weight"), format!("{prefix}.bias"))
    };
    let meta = repo
        .meta(&w_key)
        .ok_or_else(|| MovieRollError::Weight(format!("missing VAE conv `{w_key}`")))?;
    if meta.shape.len() != 5 {
        return Err(MovieRollError::Weight(format!(
            "expected 5D Conv3d weight for `{w_key}`, got {:?}",
            meta.shape
        )));
    }
    let c_out = meta.shape[0];
    let c_in = meta.shape[1];
    let kt = meta.shape[2];
    let kh = meta.shape[3];
    let kw = meta.shape[4];
    if (kt, kh, kw) != (3, 3, 3) {
        return Err(MovieRollError::Weight(format!(
            "expected 3x3x3 kernel for `{w_key}`, got ({kt},{kh},{kw})"
        )));
    }

    // Permute PyTorch `[c_out, c_in, 3, 3, 3]` -> `[c_out, 27 * c_in]`
    // (`((kt*3+kh)*3+kw)*c_in+ci`).
    let w_f32 = repo.load_f32_vec(&w_key)?;
    let mut perm = vec![0u16; c_out * 27 * c_in];
    for oc in 0..c_out {
        for ci in 0..c_in {
            for k in 0..27 {
                let src = ((oc * c_in + ci) * 27) + k;
                let dst = (oc * 27 + k) * c_in + ci;
                if let (Some(&v), Some(slot)) = (w_f32.get(src), perm.get_mut(dst)) {
                    *slot = bf16::from_f32(v).to_bits();
                }
            }
        }
    }
    let w_bytes: Vec<u8> = perm.iter().flat_map(|u| u.to_le_bytes()).collect();
    let bias_bytes = if repo.contains(&b_key) {
        let b_f32 = repo.load_f32_vec(&b_key)?;
        let bytes: Vec<u8> = b_f32
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
            .collect();
        Some(bytes)
    } else {
        None
    };
    let linear =
        GpuLinear::from_bf16_bytes(gpu, c_out, 27 * c_in, &w_bytes, bias_bytes.as_deref())?;
    Ok(GpuCausalConv3d {
        c_in,
        c_out,
        linear,
        cache_idx,
    })
}

fn load_pointwise_conv3d(
    gpu: &MovieRollGpu,
    repo: &SafetensorsRepo,
    prefix: &str,
) -> Result<GpuPointwiseConv3d> {
    let base = if repo.contains(&format!("{prefix}.conv.weight")) {
        format!("{prefix}.conv")
    } else {
        prefix.to_owned()
    };
    let w_key = format!("{base}.weight");
    let meta = repo
        .meta(&w_key)
        .ok_or_else(|| MovieRollError::Weight(format!("missing pointwise conv `{w_key}`")))?;
    let c_out = meta.shape.first().copied().unwrap_or(0);
    let c_in = meta.shape.get(1).copied().unwrap_or(0);
    let linear = gpu.load_gpu_linear_from_repo(repo, &base, c_out, c_in, false)?;
    Ok(GpuPointwiseConv3d { linear })
}

fn load_resnet(
    gpu: &MovieRollGpu,
    repo: &SafetensorsRepo,
    prefix: &str,
    next_cache: &mut dyn FnMut() -> Option<usize>,
) -> Result<GpuResnetBlock> {
    let norm1 = load_norm(gpu, repo, &format!("{prefix}.norm1"))?;
    let conv1 = load_conv3d(gpu, repo, &format!("{prefix}.conv1"), next_cache())?;
    let norm2 = load_norm(gpu, repo, &format!("{prefix}.norm2"))?;
    let conv2 = load_conv3d(gpu, repo, &format!("{prefix}.conv2"), next_cache())?;
    let nin_shortcut = if has_conv_key(repo, &format!("{prefix}.nin_shortcut")) {
        Some(load_pointwise_conv3d(
            gpu,
            repo,
            &format!("{prefix}.nin_shortcut"),
        )?)
    } else {
        None
    };
    if nin_shortcut.is_none() && conv1.c_in != conv2.c_out {
        return Err(MovieRollError::Weight(format!(
            "VAE resnet `{prefix}` changes channels ({} -> {}) without `nin_shortcut`",
            conv1.c_in, conv2.c_out
        )));
    }
    Ok(GpuResnetBlock {
        c_in: conv1.c_in,
        c_out: conv2.c_out,
        norm1,
        conv1,
        norm2,
        conv2,
        nin_shortcut,
    })
}

fn load_attn(
    gpu: &MovieRollGpu,
    repo: &SafetensorsRepo,
    prefix: &str,
) -> Result<GpuCausalAttnBlock> {
    let norm = load_norm(gpu, repo, &format!("{prefix}.norm"))?;
    let q = load_pointwise_conv3d(gpu, repo, &format!("{prefix}.q"))?;
    let k = load_pointwise_conv3d(gpu, repo, &format!("{prefix}.k"))?;
    let v = load_pointwise_conv3d(gpu, repo, &format!("{prefix}.v"))?;
    let proj_out = load_pointwise_conv3d(gpu, repo, &format!("{prefix}.proj_out"))?;
    let c_dim = q.linear.in_features;
    if c_dim == 0 || c_dim > 1024 {
        return Err(MovieRollError::InvalidConfig(format!(
            "VAE attention `{prefix}` c_dim ({c_dim}) must be in 1..=1024"
        )));
    }
    Ok(GpuCausalAttnBlock {
        c_dim,
        norm,
        q,
        k,
        v,
        proj_out,
    })
}

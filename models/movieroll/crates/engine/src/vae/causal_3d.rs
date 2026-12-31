//! Production HunyuanVideo-1.5 `AutoencoderKLConv3D` (`16x16x4`, `32ch`, `scaling_factor=1.03682`)
//! streaming 3D Causal VAE running on [`MovieRollGpu`] (`clade:DES-578` §5).
//!
//! Optimized for single-batch asynchronous GPU execution:
//! - Reusable 3-buffer ping-pong [`VaeDecodeArena`] (`act_a`, `act_b`, `tmp`) + reusable `cols`
//!   im2col scratch (`512 MiB` on CUDA / `64 MiB` on Metal) eliminates ~30 GB/chunk of per-layer
//!   `cudaMalloc`/`cudaFree` driver stalls.
//! - Single `ScopedBatch` + single `commit_and_wait()` per decoded chunk (down from ~98 syncs).
//! - GPU-resident BF16 `ConvTCache` and `AttentionTCache` (zero intermediate D2H/H2D round-trips).
//! - cuBLASLt BF16 Tensor Core `mid.attn_1` (`NT -> softmax -> NN`) and on-device BF16 -> RGB24
//!   `u8` conversion (`mr_bf16_to_rgb24_u8`).
#![forbid(unsafe_code)]

use std::{
    path::Path,
    sync::{Arc, Mutex},
};

use tensa_core::SafetensorsRepo;

use crate::{
    core::error::{MovieRollError, Result},
    gpu::{BufferSlice, MovieRollGpu, ScopedBatch, SharedBuffer},
    vae::{
        DEFAULT_STREAMING_EXACT_ATTENTION_FRAMES, DecoderStreamState, RgbFrame, StreamingVae,
        VaeConfig,
        weights::{
            GpuCausalAttnBlock, GpuCausalConv3d, GpuResnetBlock, has_conv_key, has_norm_key,
            load_attn, load_conv3d, load_norm, load_resnet,
        },
    },
};

#[cfg(feature = "cuda")]
const MAX_IM2COL_BYTES: usize = 512 * 1024 * 1024;
#[cfg(not(feature = "cuda"))]
const MAX_IM2COL_BYTES: usize = 64 * 1024 * 1024;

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

/// Reusable GPU activation & im2col arena eliminating per-layer allocations during streaming
/// 3D VAE decoding.
#[derive(Debug)]
struct VaeDecodeArena {
    act_a: SharedBuffer,
    act_b: SharedBuffer,
    tmp: SharedBuffer,
    cols: SharedBuffer,
    mid_q: SharedBuffer,
    mid_k: SharedBuffer,
    mid_v: SharedBuffer,
    mid_scores: SharedBuffer,
    rgb_bf16: SharedBuffer,
    rgb_u8: SharedBuffer,
}

impl VaeDecodeArena {
    #[allow(clippy::too_many_arguments)]
    fn ensure<'a>(
        slot: &'a mut Option<Self>,
        gpu: &MovieRollGpu,
        act_bytes: usize,
        cols_bytes: usize,
        mid_bytes: usize,
        scores_bytes: usize,
        rgb_bf16_bytes: usize,
        rgb_u8_bytes: usize,
    ) -> Result<&'a Self> {
        // Grow each buffer independently so growing a tiny buffer like `mid_scores` (+21 MB)
        // never reallocates the three 1.7 GiB activation buffers (`act_a`, `act_b`, `tmp`).
        if let Some(a) = slot.as_mut() {
            if a.act_a.byte_len() < act_bytes {
                a.act_a = gpu.alloc_buffer(act_bytes)?;
                a.act_b = gpu.alloc_buffer(act_bytes)?;
                a.tmp = gpu.alloc_buffer(act_bytes)?;
            }
            if a.cols.byte_len() < cols_bytes {
                a.cols = gpu.alloc_buffer(cols_bytes)?;
            }
            if a.mid_q.byte_len() < mid_bytes {
                a.mid_q = gpu.alloc_buffer(mid_bytes)?;
                a.mid_k = gpu.alloc_buffer(mid_bytes)?;
                a.mid_v = gpu.alloc_buffer(mid_bytes)?;
            }
            if a.mid_scores.byte_len() < scores_bytes {
                a.mid_scores = gpu.alloc_buffer(scores_bytes)?;
            }
            if a.rgb_bf16.byte_len() < rgb_bf16_bytes {
                a.rgb_bf16 = gpu.alloc_buffer(rgb_bf16_bytes)?;
            }
            if a.rgb_u8.byte_len() < rgb_u8_bytes {
                a.rgb_u8 = gpu.alloc_buffer(rgb_u8_bytes)?;
            }
        } else {
            *slot = Some(Self {
                act_a: gpu.alloc_buffer(act_bytes.max(16))?,
                act_b: gpu.alloc_buffer(act_bytes.max(16))?,
                tmp: gpu.alloc_buffer(act_bytes.max(16))?,
                cols: gpu.alloc_buffer(cols_bytes.max(16))?,
                mid_q: gpu.alloc_buffer(mid_bytes.max(16))?,
                mid_k: gpu.alloc_buffer(mid_bytes.max(16))?,
                mid_v: gpu.alloc_buffer(mid_bytes.max(16))?,
                mid_scores: gpu.alloc_buffer(scores_bytes.max(16))?,
                rgb_bf16: gpu.alloc_buffer(rgb_bf16_bytes.max(16))?,
                rgb_u8: gpu.alloc_buffer(rgb_u8_bytes.max(16))?,
            });
        }
        slot.as_ref()
            .ok_or_else(|| MovieRollError::Invariant("VaeDecodeArena missing".to_owned()))
    }
}

/// GPU-backed HunyuanVideo-1.5 `AutoencoderKLConv3D` implementing [`StreamingVae`].
#[derive(Debug)]
pub struct GpuStreamingCausalVae3d {
    gpu: Arc<MovieRollGpu>,
    config: VaeConfig,
    decoder: GpuDecoder,
    encoder: Option<GpuEncoder>,
    decode_arena: Mutex<Option<VaeDecodeArena>>,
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
            decode_arena: Mutex::new(None),
        })
    }

    /// Computes exact upper-bound byte sizes needed by [`VaeDecodeArena`] for this chunk.
    fn compute_decode_arena_sizes(
        &self,
        chunk_frames: usize,
        latent_height: usize,
        latent_width: usize,
        is_first: bool,
        prev_attn_frames: usize,
    ) -> (usize, usize, usize, usize, usize, usize) {
        let mut t = chunk_frames;
        let mut h = latent_height;
        let mut w = latent_width;
        let mut max_act = t * h * w * self.decoder.conv_in.c_out * 2;
        let mut max_cols = 0usize;
        let use_cuda_tc_conv = self.gpu.supports_cuda_vae_tc_conv();
        let use_metal_nax_conv = self.gpu.supports_metal4_nax();
        let track_cols = |rows: usize, c_in: usize, c_out: usize, cur: &mut usize| {
            if (use_cuda_tc_conv && c_in.is_multiple_of(32) && c_out.is_multiple_of(2))
                || (use_metal_nax_conv && c_in.is_multiple_of(64))
            {
                return;
            }
            let row_b = 27 * c_in * 2;
            let max_rows = (MAX_IM2COL_BYTES / row_b.max(1)).clamp(1, 131_072);
            *cur = (*cur).max(rows.min(max_rows).max(1) * row_b);
        };
        track_cols(
            t * h * w,
            self.decoder.conv_in.c_in,
            self.decoder.conv_in.c_out,
            &mut max_cols,
        );
        track_cols(
            t * h * w,
            self.decoder.mid_block_1.c_in,
            self.decoder.mid_block_1.c_out,
            &mut max_cols,
        );
        track_cols(
            t * h * w,
            self.decoder.mid_block_2.c_in,
            self.decoder.mid_block_2.c_out,
            &mut max_cols,
        );
        let mid_bytes = t * h * w * self.decoder.mid_attn_1.c_dim * 2;
        // Pre-allocate `mid_scores` for the full sliding attention window on chunk 0 (~100 MiB)
        // so chunks 2..7 never trigger repeated pool reallocations / sync stalls (`clade:DES-592`).
        let max_attn_t = DEFAULT_STREAMING_EXACT_ATTENTION_FRAMES.max(prev_attn_frames + t);
        let scores_bytes = (h * w) * (max_attn_t * h * w).next_multiple_of(8) * 2;

        for stage in &self.decoder.stages {
            for blk in &stage.blocks {
                max_act = max_act.max(t * h * w * blk.c_in.max(blk.c_out) * 2);
                track_cols(t * h * w, blk.conv1.c_in, blk.conv1.c_out, &mut max_cols);
                track_cols(t * h * w, blk.conv2.c_in, blk.conv2.c_out, &mut max_cols);
            }
            if let Some(ref up) = stage.upsample {
                max_act = max_act.max(t * h * w * up.conv.c_out * 2);
                track_cols(t * h * w, up.conv.c_in, up.conv.c_out, &mut max_cols);
                let drop_first = usize::from(is_first && up.ft > 1);
                t = t * up.ft - drop_first;
                h *= 2;
                w *= 2;
                max_act = max_act.max(t * h * w * up.c_out * 2);
            }
        }
        let fused_out3 = self.decoder.conv_out.c_out == 3
            && self.decoder.conv_out.c_in <= 128
            && self.decoder.conv_out.c_in.is_multiple_of(8);
        if !fused_out3 {
            track_cols(
                t * h * w,
                self.decoder.conv_out.c_in,
                self.decoder.conv_out.c_out,
                &mut max_cols,
            );
        }
        let rgb_bf16_bytes = if fused_out3 { 16 } else { t * h * w * 3 * 2 };
        let rgb_u8_bytes = t * h * w * 3;
        (
            max_act.max(16),
            max_cols.max(16),
            mid_bytes.max(16),
            scores_bytes.max(16),
            rgb_bf16_bytes.max(16),
            rgb_u8_bytes.max(16),
        )
    }

    /// Fetches the current GPU-resident BF16 `ConvTCache` (or uploads a CPU-hydrated cache on
    /// first use) without mutating it, so the conv3d kernel reads `prev_cache_buf` before
    /// [`Self::update_conv_tcache`] overwrites the fixed 2-frame slot in-place on the same FIFO
    /// command stream.
    fn read_conv_tcache(
        &self,
        conv: &GpuCausalConv3d,
        state: Option<&DecoderStreamState>,
        keep_alive: &mut Vec<Arc<SharedBuffer>>,
    ) -> Result<(Option<Arc<SharedBuffer>>, usize)> {
        let (prev_cache_buf, cache_t): (Option<Arc<SharedBuffer>>, usize) =
            if let (Some(idx), Some(st)) = (conv.cache_idx, state) {
                if let Some(Some((buf, nf))) = st.gpu_conv_caches.get(idx)
                    && *nf > 0
                {
                    (Some(Arc::clone(buf)), *nf)
                } else if let Some(c) = st.conv_caches.get(idx)
                    && c.num_frames > 0
                {
                    let uploaded = Arc::new(self.gpu.buffer_from_f32_as_bf16(&c.frames)?);
                    (Some(uploaded), c.num_frames)
                } else {
                    (None, 0)
                }
            } else {
                (None, 0)
            };

        if let Some(ref prev) = prev_cache_buf {
            keep_alive.push(Arc::clone(prev));
        }
        Ok((prev_cache_buf, cache_t))
    }

    /// Updates `ConvTCache` in-place after the causal conv3d kernel has been enqueued on `batch`.
    ///
    /// Pre-allocates a fixed 2-frame capacity buffer on first use and overwrites it in-place on
    /// every subsequent chunk, eliminating ~2.6 GiB of peak double-buffered VRAM and 26 per-chunk
    /// device allocations during 480p streaming decodes.
    #[allow(clippy::too_many_arguments)]
    fn update_conv_tcache(
        &self,
        batch: &ScopedBatch,
        conv: &GpuCausalConv3d,
        x: BufferSlice<'_>,
        prev_cache_buf: Option<&Arc<SharedBuffer>>,
        cache_t: usize,
        t: usize,
        h: usize,
        w: usize,
        state: Option<&mut DecoderStreamState>,
        keep_alive: &mut Vec<Arc<SharedBuffer>>,
    ) -> Result<()> {
        let (Some(idx), Some(st)) = (conv.cache_idx, state) else {
            return Ok(());
        };
        if idx >= st.gpu_conv_caches.len() {
            return Ok(());
        }
        let elems_per_frame = h * w * conv.c_in;
        let cap_bytes = 2 * elems_per_frame * 2;
        let take = t.min(2);
        let keep_old = if take < 2 { (2 - take).min(cache_t) } else { 0 };
        let new_t = keep_old + take;

        let reuse_buf = st
            .gpu_conv_caches
            .get(idx)
            .and_then(|slot| slot.as_ref())
            .filter(|(buf, _)| buf.byte_len() >= cap_bytes)
            .map(|(buf, _)| Arc::clone(buf));
        let (dst_buf, in_place) = match reuse_buf {
            Some(buf) => (buf, true),
            None => (Arc::new(self.gpu.alloc_buffer(cap_bytes)?), false),
        };

        let mut dst_off = 0usize;
        if keep_old > 0
            && let Some(prev) = prev_cache_buf
        {
            let old_start = (cache_t - keep_old) * elems_per_frame;
            let old_elems = keep_old * elems_per_frame;
            // In-place `old_start == 0` (`cache_t == 1, keep_old == 1`) already has frame 0 at
            // offset 0; `old_start == elems_per_frame` (`cache_t == 2, keep_old == 1`) copies
            // strictly disjoint ranges `[F..2F) -> [0..F)`.
            if !(in_place && old_start == 0) {
                self.gpu.copy_bf16(
                    batch,
                    BufferSlice::whole(prev).subslice(old_start * 2, old_elems * 2)?,
                    BufferSlice::whole(&dst_buf).subslice(0, old_elems * 2)?,
                    old_elems,
                )?;
            }
            dst_off = old_elems;
        }
        let x_start = (t - take) * elems_per_frame;
        let x_elems = take * elems_per_frame;
        self.gpu.copy_bf16(
            batch,
            x.subslice(x_start * 2, x_elems * 2)?,
            BufferSlice::whole(&dst_buf).subslice(dst_off * 2, x_elems * 2)?,
            x_elems,
        )?;
        keep_alive.push(Arc::clone(&dst_buf));
        st.gpu_conv_caches[idx] = Some((dst_buf, new_t));
        if let Some(hc) = st.conv_caches.get_mut(idx) {
            hc.num_frames = new_t;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_causal_conv3d(
        &self,
        batch: &ScopedBatch,
        conv: &GpuCausalConv3d,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        residual: Option<BufferSlice<'_>>,
        cols: &SharedBuffer,
        t: usize,
        h: usize,
        w: usize,
        state: Option<&mut DecoderStreamState>,
        keep_alive: &mut Vec<Arc<SharedBuffer>>,
    ) -> Result<()> {
        let rows = t * h * w;
        let (prev_cache_buf, cache_t) =
            self.read_conv_tcache(conv, state.as_deref(), keep_alive)?;

        #[cfg(feature = "cuda")]
        let used_tc = {
            let used_fp8 = if let Some((ref w_fp8, ref w_sc)) = conv.fp8_weights {
                self.gpu.try_vae_conv3d_tc_fp8_cuda(
                    batch,
                    x,
                    prev_cache_buf.as_deref().map(BufferSlice::whole),
                    w_fp8,
                    w_sc,
                    conv.linear.bias.as_ref(),
                    residual,
                    out,
                    t,
                    h,
                    w,
                    conv.c_in,
                    conv.c_out,
                    cache_t,
                )?
            } else {
                false
            };
            if used_fp8 {
                true
            } else {
                self.gpu.try_vae_conv3d_tc_cuda(
                    batch,
                    x,
                    prev_cache_buf.as_deref().map(BufferSlice::whole),
                    &conv.linear,
                    residual,
                    out,
                    t,
                    h,
                    w,
                    conv.c_in,
                    conv.c_out,
                    cache_t,
                )?
            }
        };
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let used_tc = self.gpu.try_vae_conv3d_nax_metal(
            batch,
            x,
            prev_cache_buf.as_deref().map(BufferSlice::whole),
            &conv.linear,
            residual,
            out,
            t,
            h,
            w,
            conv.c_in,
            conv.c_out,
            cache_t,
        )?;
        #[cfg(not(any(feature = "cuda", target_os = "macos")))]
        let used_tc = false;

        if !used_tc {
            let row_bytes = 27usize
                .checked_mul(conv.c_in)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| MovieRollError::Invariant("im2col row_bytes overflow".to_owned()))?;
            let max_tile_rows = (cols.byte_len() / row_bytes.max(1)).clamp(1, 131_072);
            let tile_rows = rows.min(max_tile_rows).max(1);

            let mut row_start = 0usize;
            while row_start < rows {
                let cur_rows = (rows - row_start).min(tile_rows);
                let cols_slice = BufferSlice::whole(cols).subslice(0, cur_rows * row_bytes)?;
                let out_slice =
                    out.subslice(row_start * conv.c_out * 2, cur_rows * conv.c_out * 2)?;
                self.gpu.vae_im2col_causal_3d_bf16(
                    batch,
                    x,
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
                    .forward(&self.gpu, batch, cols_slice, out_slice, cur_rows)?;
                row_start += cur_rows;
            }
            if let Some(res) = residual {
                self.gpu.add_bf16(batch, out, res, out, rows * conv.c_out)?;
            }
        }
        self.update_conv_tcache(
            batch,
            conv,
            x,
            prev_cache_buf.as_ref(),
            cache_t,
            t,
            h,
            w,
            state,
            keep_alive,
        )
    }

    /// Encodes a ResNet block into `batch` using 3 ping-pong buffers (`cur` -> `out`, scratch
    /// `tmp`) with zero allocations and zero CPU-GPU syncs.
    #[allow(clippy::too_many_arguments)]
    fn encode_resnet(
        &self,
        batch: &ScopedBatch,
        blk: &GpuResnetBlock,
        cur: &SharedBuffer,
        out: &SharedBuffer,
        tmp: &SharedBuffer,
        cols: &SharedBuffer,
        t: usize,
        h: usize,
        w: usize,
        mut state: Option<&mut DecoderStreamState>,
        keep_alive: &mut Vec<Arc<SharedBuffer>>,
    ) -> Result<()> {
        let rows = t * h * w;
        let in_bytes = rows * blk.c_in * 2;
        let out_bytes = rows * blk.c_out * 2;
        let x_s = BufferSlice::whole(cur).subslice(0, in_bytes)?;
        let tmp_in = BufferSlice::whole(tmp).subslice(0, in_bytes)?;
        let out_s = BufferSlice::whole(out).subslice(0, out_bytes)?;
        let tmp_out = BufferSlice::whole(tmp).subslice(0, out_bytes)?;

        self.gpu.vae_rmsnorm_bf16(
            batch,
            x_s,
            BufferSlice::whole(&blk.norm1),
            tmp_in,
            rows,
            blk.c_in,
            true,
        )?;
        self.encode_causal_conv3d(
            batch,
            &blk.conv1,
            tmp_in,
            out_s,
            None,
            cols,
            t,
            h,
            w,
            state.as_deref_mut(),
            keep_alive,
        )?;
        self.gpu.vae_rmsnorm_bf16(
            batch,
            out_s,
            BufferSlice::whole(&blk.norm2),
            tmp_out,
            rows,
            blk.c_out,
            true,
        )?;
        if let Some(ref sc) = blk.nin_shortcut {
            self.encode_causal_conv3d(
                batch, &blk.conv2, tmp_out, out_s, None, cols, t, h, w, state, keep_alive,
            )?;
            sc.linear.forward(&self.gpu, batch, x_s, tmp_out, rows)?;
            self.gpu
                .add_bf16(batch, out_s, tmp_out, out_s, rows * blk.c_out)
        } else {
            self.encode_causal_conv3d(
                batch,
                &blk.conv2,
                tmp_out,
                out_s,
                Some(x_s),
                cols,
                t,
                h,
                w,
                state,
                keep_alive,
            )
        }
    }

    /// Encodes bottleneck causal 3D attention into `batch` using GPU-resident `gpu_attn_cache`
    /// and cuBLASLt BF16 Tensor Cores on CUDA SM80+ (zero D2H/H2D syncs!).
    #[allow(clippy::too_many_arguments)]
    fn encode_attn_decode(
        &self,
        batch: &ScopedBatch,
        attn: &GpuCausalAttnBlock,
        cur: &SharedBuffer,
        out: &SharedBuffer,
        arena: &VaeDecodeArena,
        t: usize,
        h: usize,
        w: usize,
        state: &mut DecoderStreamState,
        keep_alive: &mut Vec<Arc<SharedBuffer>>,
    ) -> Result<()> {
        let hw = h * w;
        let rows = t * hw;
        let c = attn.c_dim;
        let bytes = rows * c * 2;
        let x_s = BufferSlice::whole(cur).subslice(0, bytes)?;
        let tmp_s = BufferSlice::whole(&arena.tmp).subslice(0, bytes)?;
        let q_s = BufferSlice::whole(&arena.mid_q).subslice(0, bytes)?;
        let k_s = BufferSlice::whole(&arena.mid_k).subslice(0, bytes)?;
        let v_s = BufferSlice::whole(&arena.mid_v).subslice(0, bytes)?;
        let out_s = BufferSlice::whole(out).subslice(0, bytes)?;

        self.gpu.vae_rmsnorm_bf16(
            batch,
            x_s,
            BufferSlice::whole(&attn.norm),
            tmp_s,
            rows,
            c,
            false,
        )?;
        attn.q.linear.forward(&self.gpu, batch, tmp_s, q_s, rows)?;
        attn.k.linear.forward(&self.gpu, batch, tmp_s, k_s, rows)?;
        attn.v.linear.forward(&self.gpu, batch, tmp_s, v_s, rows)?;

        // Update GPU-resident BF16 K/V cache on-device (padded to 8-row alignment for cuBLASLt).
        let max_frames = state.attn_cache.max_frames;
        let (prev_k, prev_v, prev_t): (
            Option<Arc<SharedBuffer>>,
            Option<Arc<SharedBuffer>>,
            usize,
        ) = if let Some((ref pk, ref pv, pt)) = state.gpu_attn_cache {
            (Some(Arc::clone(pk)), Some(Arc::clone(pv)), pt)
        } else if state.attn_cache.num_frames > 0 {
            let pk = Arc::new(self.gpu.buffer_from_f32_as_bf16(&state.attn_cache.key)?);
            let pv = Arc::new(self.gpu.buffer_from_f32_as_bf16(&state.attn_cache.value)?);
            (Some(pk), Some(pv), state.attn_cache.num_frames)
        } else {
            (None, None, 0)
        };
        if let (Some(pk), Some(pv)) = (&prev_k, &prev_v) {
            keep_alive.push(Arc::clone(pk));
            keep_alive.push(Arc::clone(pv));
        }

        let total_t = prev_t + t;
        let new_t_k = if max_frames > 0 {
            total_t.min(max_frames)
        } else {
            total_t
        };
        let keep_old = new_t_k.saturating_sub(t).min(prev_t);
        // Pre-pad `k_all`/`v_all` to the full sliding window capacity (`max_frames`, e.g. 32)
        // so `try_vae_causal_attn_tensorcore_cuda` uses a single fixed cuBLASLt GEMM shape across
        // all chunks and never triggers per-chunk heuristic autotune stalls (`clade:DES-592`).
        let cap_t = if max_frames > 0 {
            max_frames.max(new_t_k)
        } else {
            new_t_k
        };
        let k_pad = (cap_t * hw).next_multiple_of(8);
        let k_all = Arc::new(self.gpu.alloc_zeroed_buffer(k_pad * c * 2)?);
        let v_all = Arc::new(self.gpu.alloc_zeroed_buffer(k_pad * c * 2)?);

        let mut dst_elems = 0usize;
        if keep_old > 0
            && let (Some(pk), Some(pv)) = (&prev_k, &prev_v)
        {
            let old_start = (prev_t - keep_old) * hw * c;
            let old_elems = keep_old * hw * c;
            self.gpu.copy_bf16(
                batch,
                BufferSlice::whole(pk).subslice(old_start * 2, old_elems * 2)?,
                BufferSlice::whole(&k_all).subslice(0, old_elems * 2)?,
                old_elems,
            )?;
            self.gpu.copy_bf16(
                batch,
                BufferSlice::whole(pv).subslice(old_start * 2, old_elems * 2)?,
                BufferSlice::whole(&v_all).subslice(0, old_elems * 2)?,
                old_elems,
            )?;
            dst_elems = old_elems;
        }
        let take_new = new_t_k - keep_old;
        let new_start = (t - take_new) * hw * c;
        let new_elems = take_new * hw * c;
        self.gpu.copy_bf16(
            batch,
            k_s.subslice(new_start * 2, new_elems * 2)?,
            BufferSlice::whole(&k_all).subslice(dst_elems * 2, new_elems * 2)?,
            new_elems,
        )?;
        self.gpu.copy_bf16(
            batch,
            v_s.subslice(new_start * 2, new_elems * 2)?,
            BufferSlice::whole(&v_all).subslice(dst_elems * 2, new_elems * 2)?,
            new_elems,
        )?;
        keep_alive.push(Arc::clone(&k_all));
        keep_alive.push(Arc::clone(&v_all));
        state.gpu_attn_cache = Some((Arc::clone(&k_all), Arc::clone(&v_all), new_t_k));
        state.attn_cache.num_frames = new_t_k;

        #[cfg(feature = "cuda")]
        let used_tc = self.gpu.try_vae_causal_attn_tensorcore_cuda(
            batch,
            q_s,
            BufferSlice::whole(&k_all),
            BufferSlice::whole(&v_all),
            tmp_s,
            &arena.mid_scores,
            t,
            new_t_k,
            hw,
            c,
        )?;
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let used_tc = self.gpu.try_vae_causal_attn_nax_metal(
            batch,
            q_s,
            BufferSlice::whole(&k_all),
            BufferSlice::whole(&v_all),
            tmp_s,
            &arena.mid_scores,
            t,
            new_t_k,
            hw,
            c,
        )?;
        #[cfg(not(any(feature = "cuda", target_os = "macos")))]
        let used_tc = false;
        if !used_tc {
            self.gpu.vae_causal_attn_bf16(
                batch,
                q_s,
                BufferSlice::whole(&k_all),
                BufferSlice::whole(&v_all),
                tmp_s,
                t,
                new_t_k,
                hw,
                c,
            )?;
        }
        attn.proj_out
            .linear
            .forward(&self.gpu, batch, tmp_s, out_s, rows)?;
        self.gpu.add_bf16(batch, x_s, out_s, out_s, rows * c)
    }

    fn run_causal_conv3d_sync(
        &self,
        conv: &GpuCausalConv3d,
        x: &SharedBuffer,
        t: usize,
        h: usize,
        w: usize,
    ) -> Result<SharedBuffer> {
        let rows = t * h * w;
        let row_bytes = 27 * conv.c_in * 2;
        let max_tile_rows = (MAX_IM2COL_BYTES / row_bytes.max(1)).clamp(1, 65_536);
        let cols = self
            .gpu
            .alloc_buffer(rows.min(max_tile_rows).max(1) * row_bytes)?;
        let out = self.gpu.alloc_buffer(rows * conv.c_out * 2)?;
        let mut keep = Vec::new();
        let batch = self.gpu.begin_batch()?;
        self.encode_causal_conv3d(
            &batch,
            conv,
            BufferSlice::whole(x),
            BufferSlice::whole(&out),
            None,
            &cols,
            t,
            h,
            w,
            None,
            &mut keep,
        )?;
        batch.commit_and_wait()?;
        Ok(out)
    }

    fn run_resnet_sync(
        &self,
        blk: &GpuResnetBlock,
        x: &SharedBuffer,
        t: usize,
        h: usize,
        w: usize,
    ) -> Result<SharedBuffer> {
        let rows = t * h * w;
        let max_c = blk.c_in.max(blk.c_out);
        let tmp = self.gpu.alloc_buffer(rows * max_c * 2)?;
        let out = self.gpu.alloc_buffer(rows * blk.c_out * 2)?;
        let row_bytes = 27 * max_c * 2;
        let max_tile_rows = (MAX_IM2COL_BYTES / row_bytes.max(1)).clamp(1, 65_536);
        let cols = self
            .gpu
            .alloc_buffer(rows.min(max_tile_rows).max(1) * row_bytes)?;
        let mut keep = Vec::new();
        let batch = self.gpu.begin_batch()?;
        self.encode_resnet(&batch, blk, x, &out, &tmp, &cols, t, h, w, None, &mut keep)?;
        batch.commit_and_wait()?;
        Ok(out)
    }

    fn run_attn_sync(
        &self,
        attn: &GpuCausalAttnBlock,
        x: &SharedBuffer,
        t: usize,
        h: usize,
        w: usize,
    ) -> Result<SharedBuffer> {
        let hw = h * w;
        let rows = t * hw;
        let c = attn.c_dim;
        let norm_out = self.gpu.alloc_buffer(rows * c * 2)?;
        let q = self.gpu.alloc_buffer(rows * c * 2)?;
        let k_pad = rows.next_multiple_of(8);
        let k = self.gpu.alloc_zeroed_buffer(k_pad * c * 2)?;
        let v = self.gpu.alloc_zeroed_buffer(k_pad * c * 2)?;
        let attn_out = self.gpu.alloc_buffer(rows * c * 2)?;
        let proj = self.gpu.alloc_buffer(rows * c * 2)?;
        let out = self.gpu.alloc_buffer(rows * c * 2)?;
        let scores = self.gpu.alloc_buffer(hw * k_pad * 2)?;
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
            BufferSlice::whole(&k).subslice(0, rows * c * 2)?,
            rows,
        )?;
        attn.v.linear.forward(
            &self.gpu,
            &batch,
            BufferSlice::whole(&norm_out),
            BufferSlice::whole(&v).subslice(0, rows * c * 2)?,
            rows,
        )?;
        #[cfg(feature = "cuda")]
        let used_tc = self.gpu.try_vae_causal_attn_tensorcore_cuda(
            &batch,
            BufferSlice::whole(&q),
            BufferSlice::whole(&k),
            BufferSlice::whole(&v),
            BufferSlice::whole(&attn_out),
            &scores,
            t,
            t,
            hw,
            c,
        )?;
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let used_tc = self.gpu.try_vae_causal_attn_nax_metal(
            &batch,
            BufferSlice::whole(&q),
            BufferSlice::whole(&k),
            BufferSlice::whole(&v),
            BufferSlice::whole(&attn_out),
            &scores,
            t,
            t,
            hw,
            c,
        )?;
        #[cfg(not(any(feature = "cuda", target_os = "macos")))]
        let used_tc = false;
        if !used_tc {
            self.gpu.vae_causal_attn_bf16(
                &batch,
                BufferSlice::whole(&q),
                BufferSlice::whole(&k),
                BufferSlice::whole(&v),
                BufferSlice::whole(&attn_out),
                t,
                t,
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
        let conv_out = self.run_causal_conv3d_sync(&ds.conv, x, 1, h_in, w_in)?;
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
        let mut cur = self.run_causal_conv3d_sync(&enc.conv_in, &x0, 1, h_cur, w_cur)?;
        for stage in &enc.stages {
            for blk in &stage.blocks {
                cur = self.run_resnet_sync(blk, &cur, 1, h_cur, w_cur)?;
            }
            if let Some(ref ds) = stage.downsample {
                cur = self.run_downsample_2d(ds, &cur, h_cur, w_cur)?;
                h_cur /= 2;
                w_cur /= 2;
            }
        }
        cur = self.run_resnet_sync(&enc.mid_block_1, &cur, 1, h_cur, w_cur)?;
        cur = self.run_attn_sync(&enc.mid_attn_1, &cur, 1, h_cur, w_cur)?;
        cur = self.run_resnet_sync(&enc.mid_block_2, &cur, 1, h_cur, w_cur)?;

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
        let conv_out = self.run_causal_conv3d_sync(&enc.conv_out, &norm_out, 1, h_cur, w_cur)?;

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
        let prev_attn_t = state
            .gpu_attn_cache
            .as_ref()
            .map_or(state.attn_cache.num_frames, |c| c.2);
        let (act_bytes, cols_bytes, mid_bytes, scores_bytes, rgb_b_bytes, rgb_u_bytes) = self
            .compute_decode_arena_sizes(
                chunk_frames,
                latent_height,
                latent_width,
                is_first,
                prev_attn_t,
            );
        let mut arena_guard = self
            .decode_arena
            .lock()
            .map_err(|_| MovieRollError::Invariant("VaeDecodeArena mutex poisoned".to_owned()))?;
        let arena = VaeDecodeArena::ensure(
            &mut arena_guard,
            &self.gpu,
            act_bytes,
            cols_bytes,
            mid_bytes,
            scores_bytes,
            rgb_b_bytes,
            rgb_u_bytes,
        )?;

        let mut t = chunk_frames;
        let mut h = latent_height;
        let mut w = latent_width;
        let mut keep_alive: Vec<Arc<SharedBuffer>> = Vec::with_capacity(64);

        // Record the ENTIRE 3D Causal VAE decoder in ONE asynchronous ScopedBatch!
        let batch = self.gpu.begin_batch()?;
        let in_out_bytes = t * h * w * self.decoder.conv_in.c_out * 2;
        self.encode_causal_conv3d(
            &batch,
            &self.decoder.conv_in,
            BufferSlice::whole(&z_buf),
            BufferSlice::whole(&arena.tmp).subslice(0, in_out_bytes)?,
            None,
            &arena.cols,
            t,
            h,
            w,
            Some(state),
            &mut keep_alive,
        )?;
        self.gpu.vae_repeat_add_bf16(
            &batch,
            BufferSlice::whole(&arena.tmp).subslice(0, in_out_bytes)?,
            BufferSlice::whole(&z_buf),
            BufferSlice::whole(&arena.act_a).subslice(0, in_out_bytes)?,
            t * h * w,
            self.decoder.conv_in.c_out,
            z_ch,
        )?;

        let mut cur_is_a = true;
        macro_rules! cur_alt {
            () => {
                if cur_is_a {
                    (&arena.act_a, &arena.act_b)
                } else {
                    (&arena.act_b, &arena.act_a)
                }
            };
        }

        let (cur, alt) = cur_alt!();
        self.encode_resnet(
            &batch,
            &self.decoder.mid_block_1,
            cur,
            alt,
            &arena.tmp,
            &arena.cols,
            t,
            h,
            w,
            Some(state),
            &mut keep_alive,
        )?;
        cur_is_a = !cur_is_a;

        let (cur, alt) = cur_alt!();
        self.encode_attn_decode(
            &batch,
            &self.decoder.mid_attn_1,
            cur,
            alt,
            arena,
            t,
            h,
            w,
            state,
            &mut keep_alive,
        )?;
        cur_is_a = !cur_is_a;

        let (cur, alt) = cur_alt!();
        self.encode_resnet(
            &batch,
            &self.decoder.mid_block_2,
            cur,
            alt,
            &arena.tmp,
            &arena.cols,
            t,
            h,
            w,
            Some(state),
            &mut keep_alive,
        )?;
        cur_is_a = !cur_is_a;

        for stage in &self.decoder.stages {
            for blk in &stage.blocks {
                let (cur, alt) = cur_alt!();
                self.encode_resnet(
                    &batch,
                    blk,
                    cur,
                    alt,
                    &arena.tmp,
                    &arena.cols,
                    t,
                    h,
                    w,
                    Some(state),
                    &mut keep_alive,
                )?;
                cur_is_a = !cur_is_a;
            }
            if let Some(ref up) = stage.upsample {
                let (cur, alt) = cur_alt!();
                let up_conv_bytes = t * h * w * up.conv.c_out * 2;
                self.encode_causal_conv3d(
                    &batch,
                    &up.conv,
                    BufferSlice::whole(cur).subslice(0, t * h * w * up.c_in * 2)?,
                    BufferSlice::whole(&arena.tmp).subslice(0, up_conv_bytes)?,
                    None,
                    &arena.cols,
                    t,
                    h,
                    w,
                    Some(state),
                    &mut keep_alive,
                )?;
                let drop_first = usize::from(is_first && up.ft > 1);
                let t_out = t * up.ft - drop_first;
                let h_out = h * 2;
                let w_out = w * 2;
                self.gpu.vae_upsample_dcae_bf16(
                    &batch,
                    BufferSlice::whole(&arena.tmp).subslice(0, up_conv_bytes)?,
                    BufferSlice::whole(cur).subslice(0, t * h * w * up.c_in * 2)?,
                    BufferSlice::whole(alt).subslice(0, t_out * h_out * w_out * up.c_out * 2)?,
                    t,
                    h,
                    w,
                    up.c_in,
                    up.c_out,
                    up.ft,
                    drop_first,
                    self.config.upsample_match_channel,
                )?;
                cur_is_a = !cur_is_a;
                t = t_out;
                h = h_out;
                w = w_out;
            }
        }

        let rows = t * h * w;
        let c_last = self.decoder.conv_out.c_in;
        let (cur, _) = cur_alt!();
        let last_bytes = rows * c_last * 2;
        self.gpu.vae_rmsnorm_bf16(
            &batch,
            BufferSlice::whole(cur).subslice(0, last_bytes)?,
            BufferSlice::whole(&self.decoder.norm_out),
            BufferSlice::whole(&arena.tmp).subslice(0, last_bytes)?,
            rows,
            c_last,
            true,
        )?;
        let conv_out_in = BufferSlice::whole(&arena.tmp).subslice(0, last_bytes)?;
        let rgb_u8_slice = BufferSlice::whole(&arena.rgb_u8).subslice(0, rows * 3)?;
        let fused_out3_done = {
            if self.decoder.conv_out.c_out == 3
                && t > 0
                && t <= 65_535
                && c_last > 0
                && c_last <= 128
                && c_last.is_multiple_of(8)
                && conv_out_in.offset().is_multiple_of(16)
                && matches!(
                    self.decoder.conv_out.linear.storage,
                    crate::gpu::GpuWeightStorage::Bf16(_)
                )
            {
                let (prev_cache_buf, cache_t) =
                    self.read_conv_tcache(&self.decoder.conv_out, Some(state), &mut keep_alive)?;
                let done = self.gpu.try_vae_conv3d_out3_rgb24_u8(
                    &batch,
                    conv_out_in,
                    prev_cache_buf.as_deref().map(BufferSlice::whole),
                    &self.decoder.conv_out.linear,
                    rgb_u8_slice,
                    t,
                    h,
                    w,
                    c_last,
                    cache_t,
                )?;
                if done {
                    self.update_conv_tcache(
                        &batch,
                        &self.decoder.conv_out,
                        conv_out_in,
                        prev_cache_buf.as_ref(),
                        cache_t,
                        t,
                        h,
                        w,
                        Some(state),
                        &mut keep_alive,
                    )?;
                }
                done
            } else {
                false
            }
        };

        if !fused_out3_done {
            self.encode_causal_conv3d(
                &batch,
                &self.decoder.conv_out,
                conv_out_in,
                BufferSlice::whole(&arena.rgb_bf16).subslice(0, rows * 3 * 2)?,
                None,
                &arena.cols,
                t,
                h,
                w,
                Some(state),
                &mut keep_alive,
            )?;
            self.gpu.bf16_to_rgb24_u8(
                &batch,
                BufferSlice::whole(&arena.rgb_bf16).subslice(0, rows * 3 * 2)?,
                rgb_u8_slice,
                rows * 3,
            )?;
        }
        batch.commit_and_wait()?;
        drop(keep_alive);
        state.first_chunk_decoded = true;

        let rgb_bytes = self.gpu.read_u8(&arena.rgb_u8, rows * 3)?;
        // On <= 48 GiB GPUs (e.g. 40 GiB A100), release the ~5.1 GiB VAE activation arena back
        // to the CUDA memory pool between chunks so DiT + HieraKV retain full headroom for
        // 30s–60s multi-event rollouts; >= 48 GiB GPUs keep it permanently resident.
        {
            use tensa_core::Backend as _;
            if self
                .gpu
                .shared_backend()
                .recommended_max_working_set_bytes()
                < 48 * 1024 * 1024 * 1024
            {
                self.gpu.shared_backend().with_autoreleasepool(|| {
                    *arena_guard = None;
                });
            }
        }
        let frame_elems = h * w * 3;
        let mut frames = Vec::with_capacity(t);
        for f in 0..t {
            let start = f * frame_elems;
            let slice = rgb_bytes
                .get(start..start + frame_elems)
                .ok_or_else(|| MovieRollError::Invariant("VAE rgb_u8 readback OOB".to_owned()))?;
            frames.push(RgbFrame::new(w, h, slice.to_vec())?);
        }
        Ok(frames)
    }
}

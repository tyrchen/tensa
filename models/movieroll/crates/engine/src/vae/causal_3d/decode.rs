//! Single-batch streaming 3D Causal VAE decoder and reusable [`VaeDecodeArena`].
#![forbid(unsafe_code)]

use std::sync::Arc;

use crate::{
    core::error::{MovieRollError, Result},
    gpu::{BufferSlice, MovieRollGpu, ScopedBatch, SharedBuffer},
    vae::{
        DEFAULT_STREAMING_EXACT_ATTENTION_FRAMES, DecoderStreamState, RgbFrame,
        causal_3d::{GpuStreamingCausalVae3d, im2col_buf_bytes, ops::AttnScratch},
        weights::GpuResnetBlock,
    },
};

/// Reusable GPU activation & im2col arena eliminating per-layer allocations during streaming
/// 3D VAE decoding.
#[derive(Debug)]
pub(super) struct VaeDecodeArena {
    pub(super) act_a: SharedBuffer,
    pub(super) act_b: SharedBuffer,
    pub(super) tmp: SharedBuffer,
    pub(super) cols: SharedBuffer,
    pub(super) mid_q: SharedBuffer,
    pub(super) mid_k: SharedBuffer,
    pub(super) mid_v: SharedBuffer,
    pub(super) mid_scores: SharedBuffer,
    pub(super) rgb_bf16: SharedBuffer,
    pub(super) rgb_u8: SharedBuffer,
}

#[derive(Clone, Copy)]
struct ArenaSizes {
    act: usize,
    cols: usize,
    mid: usize,
    scores: usize,
    rgb_bf16: usize,
    rgb_u8: usize,
}

fn grow_group(gpu: &MovieRollGpu, bufs: &mut [&mut SharedBuffer], min_bytes: usize) -> Result<()> {
    if bufs.first().is_some_and(|b| b.byte_len() < min_bytes) {
        for b in bufs {
            **b = gpu.alloc_buffer(min_bytes)?;
        }
    }
    Ok(())
}

impl VaeDecodeArena {
    fn ensure<'a>(
        slot: &'a mut Option<Self>,
        gpu: &MovieRollGpu,
        sz: ArenaSizes,
    ) -> Result<&'a Self> {
        // Grow each buffer group independently so growing a tiny buffer like `mid_scores` never
        // reallocates the three large activation buffers (`act_a`, `act_b`, `tmp`).
        if let Some(a) = slot.as_mut() {
            grow_group(gpu, &mut [&mut a.act_a, &mut a.act_b, &mut a.tmp], sz.act)?;
            grow_group(gpu, &mut [&mut a.cols], sz.cols)?;
            grow_group(gpu, &mut [&mut a.mid_q, &mut a.mid_k, &mut a.mid_v], sz.mid)?;
            grow_group(gpu, &mut [&mut a.mid_scores], sz.scores)?;
            grow_group(gpu, &mut [&mut a.rgb_bf16], sz.rgb_bf16)?;
            grow_group(gpu, &mut [&mut a.rgb_u8], sz.rgb_u8)?;
        } else {
            *slot = Some(Self {
                act_a: gpu.alloc_buffer(sz.act)?,
                act_b: gpu.alloc_buffer(sz.act)?,
                tmp: gpu.alloc_buffer(sz.act)?,
                cols: gpu.alloc_buffer(sz.cols)?,
                mid_q: gpu.alloc_buffer(sz.mid)?,
                mid_k: gpu.alloc_buffer(sz.mid)?,
                mid_v: gpu.alloc_buffer(sz.mid)?,
                mid_scores: gpu.alloc_buffer(sz.scores)?,
                rgb_bf16: gpu.alloc_buffer(sz.rgb_bf16)?,
                rgb_u8: gpu.alloc_buffer(sz.rgb_u8)?,
            });
        }
        slot.as_ref()
            .ok_or_else(|| MovieRollError::Invariant("VaeDecodeArena missing".to_owned()))
    }
}

struct DecodeCtx<'a> {
    vae: &'a GpuStreamingCausalVae3d,
    batch: &'a ScopedBatch,
    arena: &'a VaeDecodeArena,
    state: &'a mut DecoderStreamState,
    keep_alive: Vec<Arc<SharedBuffer>>,
    cur_is_a: bool,
}

impl<'a> DecodeCtx<'a> {
    const fn ping_pong(&self) -> (&'a SharedBuffer, &'a SharedBuffer) {
        if self.cur_is_a {
            (&self.arena.act_a, &self.arena.act_b)
        } else {
            (&self.arena.act_b, &self.arena.act_a)
        }
    }

    fn conv3d(
        &mut self,
        conv: &crate::vae::weights::GpuCausalConv3d,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        thw: (usize, usize, usize),
    ) -> Result<()> {
        self.vae.encode_causal_conv3d(
            self.batch,
            conv,
            x,
            out,
            None,
            &self.arena.cols,
            thw,
            Some(self.state),
            &mut self.keep_alive,
        )
    }

    fn resnet(&mut self, blk: &GpuResnetBlock, thw: (usize, usize, usize)) -> Result<()> {
        let (cur, alt) = self.ping_pong();
        self.vae.encode_resnet(
            self.batch,
            blk,
            cur,
            alt,
            &self.arena.tmp,
            &self.arena.cols,
            thw,
            Some(self.state),
            &mut self.keep_alive,
        )?;
        self.cur_is_a = !self.cur_is_a;
        Ok(())
    }
}

impl GpuStreamingCausalVae3d {
    /// Computes exact upper-bound byte sizes needed by [`VaeDecodeArena`] for this chunk.
    fn compute_decode_arena_sizes(
        &self,
        chunk_frames: usize,
        latent_height: usize,
        latent_width: usize,
        is_first: bool,
        prev_attn_frames: usize,
    ) -> ArenaSizes {
        let (mut t, mut h, mut w) = (chunk_frames, latent_height, latent_width);
        let mut max_act = t * h * w * self.decoder.conv_in.c_out * 2;
        let mut max_cols = 0usize;
        let use_cuda_tc = self.gpu.supports_cuda_vae_tc_conv();
        let use_metal_nax = self.gpu.supports_metal4_nax();
        let track_cols = |rows: usize, c_in: usize, c_out: usize, cur: &mut usize| {
            if (use_cuda_tc && c_in.is_multiple_of(32) && c_out.is_multiple_of(2))
                || (use_metal_nax && c_in.is_multiple_of(64))
            {
                return;
            }
            *cur = (*cur).max(im2col_buf_bytes(rows, c_in, 131_072));
        };

        let init_rows = t * h * w;
        track_cols(
            init_rows,
            self.decoder.conv_in.c_in,
            self.decoder.conv_in.c_out,
            &mut max_cols,
        );
        for blk in [&self.decoder.mid_block_1, &self.decoder.mid_block_2] {
            track_cols(init_rows, blk.c_in, blk.c_out, &mut max_cols);
        }
        let mid_bytes = init_rows * self.decoder.mid_attn_1.c_dim * 2;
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
                t = t * up.ft - usize::from(is_first && up.ft > 1);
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
        ArenaSizes {
            act: max_act.max(16),
            cols: max_cols.max(16),
            mid: mid_bytes.max(16),
            scores: scores_bytes.max(16),
            rgb_bf16: if fused_out3 {
                16
            } else {
                (t * h * w * 6).max(16)
            },
            rgb_u8: (t * h * w * 3).max(16),
        }
    }

    pub(super) fn decode_chunk_streaming_impl(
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
        let sizes = self.compute_decode_arena_sizes(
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
        let arena = VaeDecodeArena::ensure(&mut arena_guard, &self.gpu, sizes)?;

        let (mut t, mut h, mut w) = (chunk_frames, latent_height, latent_width);
        let batch = self.gpu.begin_batch()?;
        let mut ctx = DecodeCtx {
            vae: self,
            batch: &batch,
            arena,
            state,
            keep_alive: Vec::with_capacity(64),
            cur_is_a: true,
        };

        let in_out_bytes = t * h * w * self.decoder.conv_in.c_out * 2;
        let tmp_in = BufferSlice::whole(&arena.tmp).subslice(0, in_out_bytes)?;
        ctx.conv3d(
            &self.decoder.conv_in,
            BufferSlice::whole(&z_buf),
            tmp_in,
            (t, h, w),
        )?;
        self.gpu.vae_repeat_add_bf16(
            &batch,
            tmp_in,
            BufferSlice::whole(&z_buf),
            BufferSlice::whole(&arena.act_a).subslice(0, in_out_bytes)?,
            t * h * w,
            self.decoder.conv_in.c_out,
            z_ch,
        )?;

        ctx.resnet(&self.decoder.mid_block_1, (t, h, w))?;
        let (cur, alt) = ctx.ping_pong();
        let attn_scratch = AttnScratch {
            tmp: &arena.tmp,
            q: &arena.mid_q,
            k: &arena.mid_k,
            v: &arena.mid_v,
            scores: &arena.mid_scores,
        };
        self.encode_attn_block(
            &batch,
            &self.decoder.mid_attn_1,
            cur,
            alt,
            &attn_scratch,
            (t, h, w),
            Some(ctx.state),
            &mut ctx.keep_alive,
        )?;
        ctx.cur_is_a = !ctx.cur_is_a;
        ctx.resnet(&self.decoder.mid_block_2, (t, h, w))?;

        for stage in &self.decoder.stages {
            for blk in &stage.blocks {
                ctx.resnet(blk, (t, h, w))?;
            }
            if let Some(ref up) = stage.upsample {
                let (cur, alt) = ctx.ping_pong();
                let up_in_s = BufferSlice::whole(cur).subslice(0, t * h * w * up.c_in * 2)?;
                let up_conv_s =
                    BufferSlice::whole(&arena.tmp).subslice(0, t * h * w * up.conv.c_out * 2)?;
                ctx.conv3d(&up.conv, up_in_s, up_conv_s, (t, h, w))?;
                let drop_first = usize::from(is_first && up.ft > 1);
                let (t_out, h_out, w_out) = (t * up.ft - drop_first, h * 2, w * 2);
                self.gpu.vae_upsample_dcae_bf16(
                    &batch,
                    up_conv_s,
                    up_in_s,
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
                ctx.cur_is_a = !ctx.cur_is_a;
                (t, h, w) = (t_out, h_out, w_out);
            }
        }

        let rows = t * h * w;
        let c_last = self.decoder.conv_out.c_in;
        let (cur, _) = ctx.ping_pong();
        let last_bytes = rows * c_last * 2;
        let conv_out_in = BufferSlice::whole(&arena.tmp).subslice(0, last_bytes)?;
        self.gpu.vae_rmsnorm_bf16(
            &batch,
            BufferSlice::whole(cur).subslice(0, last_bytes)?,
            BufferSlice::whole(&self.decoder.norm_out),
            conv_out_in,
            rows,
            c_last,
            true,
        )?;
        let rgb_u8_slice = BufferSlice::whole(&arena.rgb_u8).subslice(0, rows * 3)?;
        let (prev_cache_buf, cache_t) =
            self.read_conv_tcache(&self.decoder.conv_out, Some(ctx.state), &mut ctx.keep_alive)?;
        if self.gpu.try_vae_conv3d_out3_rgb24_u8(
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
        )? {
            self.update_conv_tcache(
                &batch,
                &self.decoder.conv_out,
                conv_out_in,
                prev_cache_buf.as_ref(),
                cache_t,
                (t, h, w),
                Some(ctx.state),
                &mut ctx.keep_alive,
            )?;
        } else {
            let rgb_bf16_s = BufferSlice::whole(&arena.rgb_bf16).subslice(0, rows * 3 * 2)?;
            ctx.conv3d(&self.decoder.conv_out, conv_out_in, rgb_bf16_s, (t, h, w))?;
            self.gpu
                .bf16_to_rgb24_u8(&batch, rgb_bf16_s, rgb_u8_slice, rows * 3)?;
        }
        let keep_alive = ctx.keep_alive;
        batch.commit_and_wait()?;
        drop(keep_alive);
        state.first_chunk_decoded = true;

        let rgb_bytes = self.gpu.read_u8(&arena.rgb_u8, rows * 3)?;
        // On <= 48 GiB GPUs (e.g. 40 GiB A100), release the VAE arena between chunks so DiT +
        // HieraKV retain full headroom; >= 48 GiB GPUs keep it permanently resident.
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
        (0..t)
            .map(|f| {
                let start = f * frame_elems;
                let slice = rgb_bytes.get(start..start + frame_elems).ok_or_else(|| {
                    MovieRollError::Invariant("VAE rgb_u8 readback OOB".to_owned())
                })?;
                RgbFrame::new(w, h, slice.to_vec())
            })
            .collect()
    }
}
